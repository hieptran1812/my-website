---
title: "ARC-AGI-2 in 2026: how the top teams fit a frontier MoE on four L4s and solved 91% of the puzzles"
date: "2026-12-07"
publishDate: "2026-12-07"
description: "A deep dive into the ARC Prize 2026 ARC-AGI-2 Kaggle track: every top-10 solution taken apart (model surgery, serving stack, agent loop, verification, attempt selection, time management), ranks 11 to 20 in full paragraphs, all 44 published writeups covered, plus worked memory arithmetic, throughput, tokens-per-task and why test-time training faded."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-prize", "arc-agi", "arc-agi-2", "coding-agents", "quantization", "expert-pruning", "speculative-decoding", "test-time-compute", "abstract-reasoning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 38
---

> **TL;DR.** ARC-AGI-2 on Kaggle in 2026 was the same benchmark as in 2025 (exact-grid puzzles, two attempts, four L4 GPUs, 12 hours, no internet), and the winning private score went from 24.03% to **91.25%**. All 16 top-20 writeups ran a coding agent: an open mixture-of-experts model (13 of 16 used Qwen3.8-Flash-Next) writes Python, runs it on the demonstration pairs, and trusts only a program that reproduces all of them. The real contest was underneath: pruning hundreds of experts, pushing weights to 2 to 4 bits, parking KV cache and embedding tables in host RAM, and rewriting inference engines until four PCIe-linked L4s decoded 500 to 1,240 tokens a second. **The one lesson:** with a strong general model, accuracy is a function of tokens per task, and the best second attempt is a fresh, independent one.

This post goes deep on one track. The [ARC Prize 2026 overview](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) covers all three competitions, including the paper track (706 writeups, 11 awards) and the ARC-AGI-3 game track; a sibling post, "ARC-AGI-3 in 2026", goes deep on the games. Here each ARC-AGI-2 top-10 team gets a full section: what happens to one task, how the model was made to fit, how it was served, how answers were verified and the two attempts chosen, how 12 hours were spent, the reported ablations and what failed.

**Coverage.** I found **44 published ARC-AGI-2 writeups** on the final leaderboard (16 in the top 20, 28 below it), all covered: the top 10 in depth, ranks 11 to 20 in a paragraph each, the rest in one sentence each, all linked in References. Two (tascj at rank 14, Nikita Makarov at rank 86) appeared after the overview was written; one earlier writeup (Oscar Ariza, rank 1799) has since been unpublished.

## 1. The task, the metric and the box

![An illustrative ARC-AGI-2 game card: two demonstration pairs, a test input, two attempts where only the exact grid scores, and the 4x L4, 12-hour, 120-private-task budget](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-1.webp)

A task is a handful of demonstration pairs (input and output grids up to 30 by 30, 10 colours) plus one or two test inputs. You must produce each test output exactly; the rule is never stated. The figure's gravity rule is an illustrative toy; real ARC-AGI-2 tasks compose several ideas (objects, counting, symmetry, context-dependent recolouring).

**The metric.** The rules allow "2 attempts ... for every test input". A test output scores 1 if either attempt matches cell for cell, and the score averages over all $N$ test outputs:

$$
\text{score} = \frac{100}{N}\sum_{j=1}^{N}\mathbb{1}\left[\hat{y}^{(1)}_{j} = y_{j} \;\lor\; \hat{y}^{(2)}_{j} = y_{j}\right]
$$

The hidden set has 240 tasks, 120 on the public board and 120 on the private one. One private task is worth about 0.83 points, so ranks 5 to 10 (83.61 down to 82.36) sit within two tasks.

**The box.** Four NVIDIA L4s (24 GB each, 96 GB total, about 22 GiB usable per card by one team's measurement), "GPU Notebook <= 12 hours run-time", no internet, one submission a day, two final picks. The L4 is an inference card with modest memory bandwidth, and the four talk over PCIe, not NVLink.

**Money and rules.** Progress prizes paid USD 75k, 50k, 40k, 35k, 25k, 20k, 15k and 15k for places 1 to 8; a USD 275k Grand Prize went to the best open-sourced entry above 85% (Fields Model); a USD 150k bonus pool was shared by the four teams above 85%. Winners had to open-source code and weights. No model was mandated and no size limit set: "External data, freely & publicly available, is allowed, including pre-trained models." The rules did not change from 2025; the open-model landscape did.

## 2. What changed from 2025: a general open model arrived

![Winning private ARC-AGI-2 scores: 24.03 for the 2025 winner, then 91.25 down to 82.36 for the 2026 top 10, with four teams above the 85% Grand Prize line](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-2.webp)

In [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) the podium pretrained small specialists on synthetic puzzles and fine-tuned them on each test task (test-time training, TTT); the winner scored 24.03%, and reasoning LLMs were "too slow" for the box. In 2026 open mixture-of-experts models became good enough at writing and checking Python that, compressed hard, they fit. Nearly everyone converged on **Qwen3.8-Flash-Next**: 48 layers (36 Gated DeltaNet linear-attention layers, 12 sparse-attention layers), 512 routed experts per layer with 10 active plus a shared expert, and a 51-billion-parameter n-gram embedding table; one team calls it 125B parameters with 6B active.

Tenth place in 2026 (82.36) is more than three times the 2025 winner. ARC-AGI-2 became an inference-engineering contest wearing a reasoning-benchmark costume. okiek (rank 4) said it in five words: "accuracy is a function of tokens." For the general levers, see [fitting big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus) and the [test-time compute playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook).

## 3. The scorecard

Ranks 6 and 7 tie at 83.47; the leaderboard API lists nvbanana first, the ARC Prize prize table pays _hans as 6th. I follow the API order.

| Rank | Team | Private | Public rank (score) | Model in final |
|---|---|---|---|---|
| 1 | Yi-Chia Chen @ Fields Model | 91.25 | 2 (87.22) | Flash-Next, 320 experts, INT3 |
| 2 | Tufa Labs | 90.00 | 1 (88.06) | Flash-Next, 307 experts, NVFP4 |
| 3 | I have an overfitting problem | 87.22 | 10 (77.22) | Flash-Next, 448 experts, INT4 |
| 4 | okiek | 85.56 | 15 (75.69) | Flash-Next, 320 experts, 4/3-bit |
| 5 | Majkel1337 | 83.61 | 8 (78.89) | Flash-Next, 352 experts, NVFP4 |
| 6 | nvbanana | 83.47 | 3 (83.89) | Qwen3.8-27B + Flash-Next blend |
| 7 | _hans | 83.47 | 23 (73.89) | Flash-Next, 320 experts, INT4 |
| 8 | Ravi Teja Chilakala | 83.19 | 7 (80.56) | Flash-Next, 384 experts, NVFP4 |
| 9 | S & M & N & S & Y | 82.50 | 9 (77.36) | Flash-Next, 256 experts, 3-bit |
| 10 | guoqin gu | 82.36 | 12 (76.39) | no writeup |
| 11 | Domdolus Tolus | 81.94 | 4 (83.47) | Flash-Next, 2-bit |
| 12 | rabbithole | 81.81 | 6 (81.39) | post-trained Qwen3.8-27B, FP8 |
| 13 | Datatech Club | 81.39 | 5 (81.81) | DeepSeek-V4.1-Flash, 2.54 bits |
| 14 | tascj | 81.11 | 11 (76.81) | Flash-Next, NVFP4 |
| 15 | ArcVN | 80.69 | 20 (74.31) | Flash-Next, 480 experts, INT4 |
| 16 | この遥かなる旅路に祝福を | 80.00 | 32 (70.14) | no writeup |
| 17 | Youssef Nader | 78.33 | 27 (72.64) | no writeup |
| 18 | 復活の混テキスト | 78.06 | 25 (73.47) | Flash-Next, 256 experts, INT4 |
| 19 | Daniel Franzen | 77.64 | 19 (74.72) | no writeup |
| 20 | V \| A \| M | 76.67 | 13 (76.25) | DeepSeek-V4.1-Flash, 128 experts, 2-bit |

Note the shake-up: rank 3 came from 10th public, rank 7 from 23rd, while the 4th and 5th public teams finished 11th and 13th. With single runs varying by 2 to 3 points, the public order below the top two was mostly noise. And every model in the last column is one that does not fit the box at native precision.

## 4. The top 10, solution by solution

### Rank 1: Yi-Chia Chen @ Fields Model (91.25, Grand Prize)

![Fields Model's pipeline for one task as three lanes: two independent solvers with 200k tokens each, then a refiner that inspects both workspaces; the second solver added 6.11 points and the refiner 4.58, a third candidate nothing](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-3.webp)

**One task, end to end.** The task arrives as numeric grids plus rendered images. Two solvers, each a Codex-CLI coding agent in its own workspace, never see each other's reasoning; each writes Python transformation programs, tests them on the demonstrations and produces candidate outputs, within 200k generated tokens plus a 32k wrap-up. A per-episode proxy enforces the token budget and re-attaches images after compaction (around 100k of a roughly 150k context). A refiner then opens both workspaces, runs and edits their programs, compares the interpretations, may write grids directly, and picks the two attempts (exact rule not stated). Refinement starts per task as soon as its solvers finish.

**Why this shape.** "Spend computation on different initial interpretations and then let another agent inspect concrete work." On ARC-AGI-2 a failure is usually a wrong reading of the rule, not a bug; two readings raise the chance one is right, and a refiner holding two concrete programs judges far better than a model re-reading its own chain. Paired local ablations: the second solver added **6.11 points**, the refiner **4.58**, a third candidate nothing at about 37% more tokens.

**How it fit.** Flash-Next pruned from 512 to 320 experts per layer by a "gEAN" score (router weight times expert-output norm over ARC-AGI-2 and ARC-AGI-3 agent trajectories); routed experts at INT3 (GPTQ, group 128) with FP8 activations; the embedding table in host memory as NVFP4; an 88.98 GB checkpoint. The compressed student was then distilled back toward its FP8 teacher (reverse KL on top-32 logits, codes frozen, scales trained, on its own harness trajectories): local pass@1 81.63% to 85.00%.

**Serving and time.** A modified SGLang fork with 4-way expert parallelism, sparse-attention history in host memory, about 10.3M token slots and 128 concurrent sessions; an 8-layer DFlash drafter accepts about 3.1 of 4 drafted tokens. One run generated 46.06M tokens in 617 minutes, which I recompute as **1,244 tok/s** and about 192k tokens per task, the largest budget in the field. `submission.json` is written before a 700-minute deadline; unfinished tasks fall back to extracted program outputs.

**Numbers and failures.** Five runs of the best notebook read 84.31 to 87.22 public (mean 85.64). RL on ARC tasks cut tokens about 13% but moved pass@1 by -3.8 (plus or minus 1.1) on 513 held-out tasks; the winning notebook does not use it. "Simply extending one trajectory, or repeatedly refining the same candidates, was less consistently useful."

### Rank 2: Tufa Labs (90.00)

![Tufa Labs' ablation forest plot: text-only input cost 6.2 points and pruning context to half cost 4.7, while file tools, the check function and the audit turn were within noise of the submitted configuration](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-4.webp)

Tufa's title is the season's thesis: "General approaches now beat domain-specific tricks." Advice: "get out of the model's way"; recipe: "a powerful base model, and lots and lots of tokens."

**One task, end to end.** The "duck" harness gives a persistent Python REPL with `train_in[i]`, `train_out[i]`, `test_in[i]`, grids also as images, file tools, and an optional `check(fn)` that verifies a transform on the train pairs. The agent writes `test_out[i][0]` and `[1]`, so each pass returns up to two grids. An audit turn then repeats the question and answers; the agent may revise and reports a confidence. At about 49k tokens, context is compacted to system prompt, task, a summary, the last tool call and a resume prompt. Each pass starts fresh.

**Time and selection.** Every task gets two passes; further passes (up to 10) go first to tasks without two-pass agreement on a first grid, then without three-pass agreement, then to the fewest passes, cheapest task first (each earlier pass counted as 150k tokens). In 12-hour simulations 5% of tasks finished zero passes, 32% one, 60% two. With three or more passes, grids are ranked per test output by how many passes returned them, ties broken by confidence.

**Model and serving.** Untrained Flash-Next at xhigh effort, NVFP4 experts ("no noticeable degradation"), REAP-pruned to 307 experts, FP8 KV (INT4 KV was a "drop in quality too high"), a vLLM fork at PP2 by TP2 with CPU offload for queued or tool-executing sequences, and an MTP drafter fine-tuned on agent traces (2.09 to 2.36 accepted of 4). About **900 tok/s**.

**The method is the lesson.** Randomized sweeps on B200s that simulated full 12-hour 4xL4 runs, analysed with OLS and LASSO. Against a baseline of about 89: **text only -6.2**, **prune to half at the context limit -4.7**, one grid per pass -3.2, mandatory `check` -2.6; file tools off +1.6, `check` off +1.2, audit off +0.7, only 2 passes -0.2, all within noise. What the model sees and how much of its reasoning it keeps mattered; most features did not.

**What failed.** RL, their main investment: the best RL-trained 27B scored 58.3 public and the first untrained Flash-Next run beat it by 12.8 points; RL on Flash-Next gave nothing. Telegraphic reasoning (about 10 points on the 27B) could not be triggered on Flash-Next. Distilling Kimi K3.1 Pro produced fewer tokens and more wrong tasks. Confidence predicted difficulty across tasks, not correctness within one.

### Rank 3: I have an overfitting problem (87.22)

![Rank 3's submit gate and slot filling: a candidate that fails the train pairs is refused once, and slots fill first with grids that pass every train pair and three induced-rule checks, then by vote count](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-5.webp)

A solo, training-free entry that rose from 10th public, on about USD 150 of rented 4xL4 time and USD 300 of Claude credits.

**One task, end to end.** One trajectory covers all test inputs, with a stateful Python executor (helpers `objects()`, `diff()`) and a submit tool. After every Python call the harness backtests every `transform` or `solve` on all train pairs and reports failures. A submission that fails the train pairs or repeats attempt 1 is refused once ("on the final turn, we accept it at once"). Temperature 0.7, top-p 0.95, top-k 20, 5-second program limit, 64 concurrent trajectories, a 196,608-token context.

**Verification and selection.** Beyond backtesting, three induced-rule checks: same colours as the train outputs, background kept, plausible non-background count. Slots fill first with verified, rule-passing grids, then by votes; up to 3 extra attempts go to tasks with fewer than two verified answers.

**Time.** All first attempts run before any later one; later attempts go to tasks that hit a limit or produced no grid, then to unverified or rule-breaking answers, then to the rest. Generation stops at 42,000 s with a 300 s reserve.

**Model and serving.** Intel W4A16 Flash-Next, REAP-pruned to 448 experts, with the public AZ-Focus fine-tune overriding 75 tensors, served by the community Merlin engine (a vLLM fork) at TP2 by PP2 with `CUDA_VISIBLE_DEVICES=0,2,1,3` to avoid PCIe-switch contention, sparse-attention KV in 76 GB of CPU memory, and an MTP head drafting 3 tokens. 677 tok/s average.

**Numbers.** 448 experts beat all 512: 73.61 versus 64.86 on first attempts, because freed memory bought concurrency and context. AZ-Focus: 75.28 versus 73.61. Halving context to 65k: 31 to 36 points lower. Four runs of the notebook read 83.89 to 88.06 private: "after 3rd and above 75 is a luck-required fierce battleground." Failures: RL with Miles never ran multi-node; an FR-Spec vocabulary built on the wrong traces was "wrongly directed"; regret: a "too small agent swarm".

### Rank 4: okiek (85.56)

![okiek's MoE layer anatomy: integer expert codes frozen, only the quantization-scale offsets (589.8M parameters) and router rows (39.3M) trained with on-policy REINFORCE, shipped as a 1.3 GB delta for +7.0 pass@2](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-6.webp)

okiek measured that local pass@2 rose 80.6, 83.2, 86.8, 89.9 as tokens per test input went 80k, 100k, 160k, 320k, while perfect selection would add only 0.8. So they built speed, then trained only what compression had damaged.

**One task, end to end.** A REPL agent with a helper library `ak` (objects, symmetries, periodicity, invariants) and one `python` tool, each call a fresh sandboxed process, with an automatic masked diff against train outputs. A program is verified if it reproduces every train output, yields valid test grids and breaks none of 11 invariants. A session ends at its first verified program, 24 calls or 98,304 tokens. New sessions on unverified tasks are seeded with the best earlier program (+0.21 right answers per session, 17% fewer tokens).

**Scheduling and selection.** More sessions go to the least-tried task, about 3 per task; a session is admitted only if fewer than 48 run and all projected contexts fit (about 14% KV reserve); near the deadline a drain lets sessions finish. One vote per verified session, ties to programs that keep symmetries (+0.54); attempt 2 is the most common other grid.

**Model and serving.** 320 of 512 experts by REAP-style saliency plus tool-call routing mass on their own traces; the 160 most-routed at 4 bits, the rest at 3 (8.7 GB per GPU, versus 18.9 GiB for all 512 at 4 bits). A vLLM plugin with two data-parallel engines, int8 collectives through host memory (+8.6%), the n-gram table in shared host memory, server-side sessions (prompt processing 6.1 to 0.2 tokens per generated token): **1,087 to 1,120 tok/s versus 140 to 310 for stock vLLM**.

**The RL that worked.** On-policy REINFORCE with a leave-one-out baseline inside the agent loop, training only quantization-scale log-offsets (589.8M parameters) and router rows (39.3M), shipped as a 1.3 GB delta: **+7.0 pass@2** (interval +3.8 to +10.6) with 12% shorter sessions, for about 2.5 days on up to 24 H200s. The first reward taught giving up until they started "Charging -0.6 for any wrong answer"; ten later variants failed.

**Numbers and failures.** REPL agent 70.9 versus direct answering 45.9 at equal tokens. Of 2,177 sessions, 1,553 were verified, right 75% of the time. Two-hour Kaggle checks solved 110, 122 and 134 of 240 at 1,021, 1,087 and 1,120 tok/s. Pruned DeepSeek lost 7 to 19 points; distillation toward FP8 cost about 4; early aborts of slow sessions cost 3 to 18.

### Rank 5: Majkel1337 (83.61)

![Majkel1337's context compaction: at 64k tokens the model rewrites notes.md and the harness keeps only the newest 38k tokens plus the notes turn, dropping older turns](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-7.webp)

A solo, training-free entry whose public score climbed in measured steps: 42.92 (first Flash-Next agent), 52.50 (MTP), 62.08 (prompt rewrite, temperature 0.6), 68.19 (notes turn), 71.81 (integer KV), 75.56 (352 experts, 24 sessions), 78.89.

**One task, end to end.** The task arrives as digit rows with row and column numbers; scripts preload the pairs and a numpy `gridlib`. Tools include `test_program` (per-pair diff), `run_programs` (compare two programs on test inputs), `notes`, `view_image` and `submit`, which accepts only a program that reproduces every train pair without hard-coding a grid. The first accepted submission ends a session; a second pass of fresh sessions pools "2 independent sessions" as the two attempts.

**The notes turn.** At 64k context the model rewrites `notes.md`; the harness keeps the newest ~38k tokens including that turn and appends a summary. "The notes turn's reasoning was even more important to the model than the actual rewritten notes." Plain drop-oldest compaction scored similarly with about 20% more tokens.

**Pooling.** On 120 local tasks: one run 100.4 at 74k tokens per task; asking for a different reading after the first answer 104.1 at 76k; two pooled fresh runs 110.5 at 148k. Development long assumed a second pass over 240 tasks "would be impossible"; faster serving made it possible.

**Model and serving.** NVIDIA's NVFP4 checkpoint with 160 experts removed per layer by router mass (junk characters appeared at 192), INT8 attention and LM head, integer K5/V6 KV, embeddings in pinned host memory; vLLM with 32 patches at TP2 by PP2, prefix caching via linear-attention state checkpoints every 128 tokens, MTP accepting about 2.8 of 3. About **700 tok/s** across 28 sessions sharing 2.00M KV tokens (71k each). Failures: an NVARC-style path stalled at about 30; the model's own harness suggestions were "often even decreasing" the score.

### Rank 6: nvbanana (83.47)

![nvbanana's per-puzzle LoRA fine-tune split across four L4s: GPU 0 runs the frozen bottom half of the 27B, GPUs 1 to 3 train the top half, then 16 views times 3 samples give 48 voted grids](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-8.webp)

The only top-10 team that kept 2025's recipe, from CPMP (of NVARC) and Darragh: "direct grid prediction and program search solve partly different tasks."

**The direct-grid model.** Qwen3.8-27B, fully fine-tuned to emit output grids with no reasoning, on about **6M verified puzzles**: Gemini turns pages of puzzle and maths books from 1588 to 1949 into specs, and an agentic GPT-OSS-120B writes input generators (88% pass versus about 47% one-shot) plus three independent output programs that must agree on all 30 inputs. Each puzzle becomes 24 samples under dihedral transforms and colour permutations.

**One task, end to end.** A per-puzzle LoRA fine-tune on the puzzle's own augmented demos (rank 16, layers 32 to 63, 48 steps): GPU 0 runs the frozen bottom half and sends layer-31 hidden states over CPU queues to GPUs 1 to 3, which train the top half, 49% less wall time than two lanes of two L4s. SGLang then samples 16 augmented views times 3 = 48 grids per test input, maps them back and **votes by count**; top 2 are submitted. TTT adds roughly 20 to 25 points; the 27B alone scored 81.39 public in about 8 hours, with TTT capped at 9 hours "so sampling always has time left".

**The blend.** In the remaining time Flash-Next re-solves the 27B's least-confident 20% of outputs as a coding agent. A verified Flash answer replaces the 27B's top answer only if it matches a 27B candidate or appears twice; a single one can only replace attempt 2. Result: 83.89 public. Failures: training only on the hardest puzzles (diversity mattered), RL before TTT, and a better text-plus-image model they had no submissions left to ship.

### Rank 7: _hans (83.47)

![_hans's second-answer rescue rates: same-chain retry 20%, explorer proposals 27%, an independent run 39.5%, 44.5% with a one-line doubt list](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-9.webp)

"Spend the Next Token Where Verification Cannot Reach." _hans rose from 23rd public by studying why answers were lost.

**The diagnosis.** 60 of 71 lost test inputs were "train-consistent wrong": the program fit every demonstration and failed the test, which demo verification cannot catch by construction. A first train-passing program found within 10k tokens was right about 90% of the time; after 80k, 17 to 29%. "Self-review can't catch a program that fits training but fails the test."

**The fix.** Rescue rates for a wrong first answer: same-chain retry 20%, explorer proposals 27%, an **independent run 39.5%** (44.5% with a one-line doubt list). Two independent full runs as the two attempts scored 93.2 offline versus 80.6 for one. The budget mechanism gives 86k tokens per task with leftovers pooled, a 160k to 192k floor for doubted tasks, and fresh second chains that stop at their first train-passing program and replace attempt 2. Against the old shared time bank, which cut 41 to 49 hard tasks off at 100k to 115k tokens: 98.5 versus 92.4 offline at equal tokens.

**Model and serving.** W4A16 Flash-Next pruned to 320 experts, an INT4 MTP drafter, vLLM 0.30 with three prefix-cache bugs fixed (hit rate 72% to 96%), INT4 KV with an 84 GiB host tier: from about 120 tok/s (2 lanes) to **713 tok/s** (48 lanes). Thinking capped at 6k per turn (32k scored 90.8 versus 96.7).

**What failed.** Critics, advisors and reviews in the same conversation "never helped"; restarting at 43k scored 79.8 versus 96.7; SFT and GRPO were within noise. Doubling throughput moved the public board only from 69.2 to 70.1: past a point, allocation beats size. Which version produced 83.47 private is not settled; the writeup names v34, whose public score arrived after the deadline.

### Rank 8: Ravi Teja Chilakala (83.19)

![Ravi Teja's trust-by-lateness waffle: programs accepted before 32k tokens were right 26 of 28 times, those accepted after 96k only 1 of 8](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-10.webp)

"Make the Model Fit. Multiply the Attempts. Recheck the Late Answers." Programs accepted before 32k tokens were right 26 of 28 times; after 96k, 1 of 8. "How late a program is accepted says how far to trust it."

**One task, end to end.** The model first looks at the grids as pictures, then works in a Python sandbox and calls `submit`; a program is accepted only if it reproduces every demo and returns a valid grid. After a first acceptance, a review asks for another fitting rule that changes the answer. Later attempts are a "fresh conversation, the full budget, no earlier answer seen". A task stops when two accepted votes agree or after four attempts. Selection: "most accepted votes, then most votes". xhigh effort, temperature 1.0, 163,840 tokens per attempt.

**The scheduler.** A free slot waits if cache would exceed 85%; else starts a second attempt beside a hard first one (past 64k, nothing accepted) if at least 20 minutes remain; else the next first attempt; else a queued later attempt, ordered no program, errors, late acceptances, rival rule found, mid, early. Nothing starts in the last 20 minutes; attempts are cancelled at 11h45m, "keeping what they wrote". First answers were right 76.9% of the time; at least one of four, 92.3%.

**Model and serving.** The NVFP4 export is 135 GB against 96 GB. They removed 128 experts per layer, choosing those whose removal adds least to layer output error under the model's own router, then re-rounded the kept experts; a usage-based list "broke code in a coding probe". An SGLang fork with host-tiered KV and an 8-bit all-reduce summed by 8 CPU threads (505 to 193 microseconds) took concurrency from 12 to 64; a fine-tuned DFlash2 drafter; about **976 tok/s** at full load. Failures: second attempts shown the first answer, transposed attempts, six prompt variants, seven other checkpoints; an offline vote lost 3.8 points versus any-of-four.

### Rank 9: S & M & N & S & Y (82.50)

![Two independently developed harnesses side by side: pass 1 with PNG grids, xhigh effort and a train check, pass 2 with text grids, medium effort and no check; grids both passes agree on rank first](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-11.webp)

One clean idea: **two independently developed harnesses**, one per pass, so attempt 2 does not share attempt 1's blind spots.

**One task, end to end.** Pass 1 shows grids as PNGs (about 64 visual tokens each), xhigh effort, temperature 1.0, an 8,192-token thinking cap per turn, the budget shown, up to 2 candidates and an automatic train-pair check. Pass 2, which always runs after pass 1 and never sees it, shows up to 4 train pairs as text, medium effort, temperature 0.7, 64 turns, 1 candidate, no check. Vote: grids both passes agree on first, then attempt-1 candidates, then pass order. Tasks run FIFO over a shuffled order; admission stops at 11 hours.

**Model and serving.** The most aggressive Flash-Next compression in the top 10: 256 of 512 experts, 3-bit experts, INT4 KV (about 4.7M tokens of capacity), 262k context per conversation, TP4 plus EP4, up to 240 server slots with waiting conversations saved to host, and speculative decoding off. About **700 tok/s**, 25.97M tokens per run. "Throughput increases were driven by having more concurrent conversations decoding at the same time." No training, no ablations reported.

### Rank 10: guoqin gu (82.36)

No writeup found; method unknown.

## 5. Ranks 11 to 20, grouped by approach

**Training-free Flash-Next agents.** **Domdolus Tolus (11, 81.94)** ran 2-bit experts from ISTA-DASLab's GSQ checkpoint, 4-bit KV with Hadamard-rotated keys and decode context parallelism, about 4.4M KV tokens for 70 concurrent tasks (63k each). Built on pivotools' open REPL harness, it shows puzzles as **images only** (66.81 public versus 58.75 as text), accepts only a function passing all training examples, and runs two independent tries of up to 200k tokens; if they agree, a different-answer function fills attempt 2 "to enforce diversity". The final notebook read 72.36 to 83.47 public across five runs; total spend about USD 350, code "almost entirely written by Claude Opus 5.5". **tascj (14, 81.11)** is the newest and bluntest: "I never really started working on the ARC AGI problem itself." Off-the-shelf NVFP4 Flash-Next with MTP scored 83 to 87% pass@2 locally, and over four days Claude Opus 5.5 optimised throughput from seven directions (switching PP4 to TP2 by PP2 because decode is bound by expert-weight reads, host KV, int8 GDN state, FP4 KV) to **110 sessions at 1,000+ tok/s**. Its budget arithmetic is worth copying: at 61k tokens per run and 11 usable hours, one run per task needs 370 tok/s, two need 740. **ArcVN (15, 80.69)** reimplemented the Codex CLI prompt and tool in Python around INT4 Flash-Next pruned to 480 experts, with a stop hook that checks every train pair with up to 3 repairs and an alternative-predictions file as attempt 2. Their key finding: private score tracked the share of workload finished in 12 hours (69% gave 74.58, 95 to 100% gave 80.69), while public-board choices flipped sign on private. **復活の混テキスト (18, 78.06)** added a self-audit: a no-thinking request estimates the probability the answer is wrong, and at 0.3 or more the agent seeks a second rule in the same sandbox (6.8k tokens versus 43.8k for a new conversation), fixing 16 of 137 wrong tasks; with 150 streams and no drafter it reached 560 tok/s, judging compression by "accuracy per token, not accuracy".

**DeepSeek instead of Qwen.** **Datatech Club (13, 81.39)** fit DeepSeek-V4.1-Flash (about 552B backbone, 384 experts per layer, a 196B Engram table) by keeping 6,178 of 15,360 routed experts in three tiers averaging 2.54 bits, scored on harness traces with structural tokens protected (unprotected pass@1 at about 192 experts: 24.2 versus 75.4). A LoRA recovery fine-tune on five layers took pass@2 from 82.1 back to 86.8, above the full model's 86.4. Its harness asks for "the rule by looking, not by programming", with 100k output tokens per task; one attempt takes a median 2.9 hours across 80 lanes, so 240 tasks run in three waves and only 29 get a second pass. **V | A | M (20, 76.67)** started DeepSeek ten days before the deadline, kept **128 of 384** experts per layer at 2 bits with tool-call tokens weighted ten times in the pruning score (pass@2 81.4 versus 85.1 full), and re-ran every program on the train inputs on the host at zero token cost. An SFT-QAT stage cut tool-call errors from 15% to 6.4%, but the scored entry used the pruned model: "we didn't have enough time to beat the pruned model with SFT-QAT".

**A post-trained dense 27B.** **rabbithole (12, 81.81)** distilled an unnamed large internal teacher's multi-turn trajectories over 44,975 distinct tasks into Qwen3.8-27B, then ran RLAIF with a length penalty for about 15% lower inference cost; the student scored 92.44% pass@2 on public eval (the overlap audit is flagged as "open"). SGLang with a KV-pressure admission policy and a domain-trained DFlash2 drafter ran at 420 tok/s average; leaving vLLM took them from 50.42 to 70.42 public.

**No writeup.** この遥かなる旅路に祝福を (16), Youssef Nader (17) and Daniel Franzen (19) published none for this track; several teams above credit Franzen's pruned Flash-Next reshards.

## 6. Every other writeup, one sentence each

The 28 published writeups below rank 20, grouped by approach.

**Flash-Next coding agents.** Enes Kulak (22, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training)) built an untrained agent in twenty days, growing KV cache 24 times. artificialagencylab.com (28, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2)) moved its ARC-AGI-3 scheduler over and found independent tries beat verification. ANKIT VIKAL (40, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t)) reached 760 tok/s with 320 experts and a no-preemption scheduler. Laureano Arcanio (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on)) used 3-bit quantization to grow KV from 300k to 2.3M tokens for 48 agents. Flying Pandas (49, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4)) found in-session refinement never helped while independent sessions did. KaggleARC (63, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution)) forced a submit at 22.5k tokens. ARC Mutants (70, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr)) kept 192 experts and repaired the damage with RL. Nikita Makarov (86, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/lb-86th-speed-for-tokens-qwen3-8-flash-next-on)) scored 2.50 at 47 tok/s and 47.08 at 279 tok/s with the same agent.

**Trained models without tools.** Lashen Learning (25, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get)) trained Qwen3.5 4B and 9B on 17,470 generated tasks with plain chain of thought for 76.1 semi-private. Ichnia (30, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p)) post-trained a 27B agent with SFT, RL and RSFT: 80.97 public, 72.22 private. Mithil A Vakde (104, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained)) trained a looped transformer from scratch with no LLM (37.08% public), which won the paper track's 2nd prize. Richard Freinschlag (168, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch)) trained an 80M masked recurrent model from scratch, 39.17% semi-private.

**NVARC lineage.** Null Hypothesis Enthusiasts (135, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked)) found nine in ten missed outputs were never generated, not misranked. yu_kuo14 (144, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program)) capped TTT at 6.5 hours and gave the rest to verified 27B programs. Chih-Kai Wang (152, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid)) sent unsure tasks to 27B program synthesis. Дворкин Евгений Владимирович (476, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution)) replaced attempt 2 with hand-written symbolic experts. loxigicck (892, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas)) fused TTT with program induction for a 2.49x TTT speedup. Viswa262003 (935, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution)) ran per-puzzle RSLoRA at rank 256 and scored below the baseline. InSociEUP (1327, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n)) ablated NVARC over 25 public reads. Adil Shamim (1788, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2)) added a symbolic gap-filler to per-task LoRA. GoalsAchieved (2076, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ)) found two-pool TTT won locally and lost publicly.

**Program search.** AlexNot (2034, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto)) is a pure-symbolic inductor at 30 CPU-seconds per task. CORA (2309, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r)) built verified operators, useful only as NVARC's checked second attempt. NVARC-Plus (2536, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc)) ranks small-DSL programs with a neural proposer.

**Analyses.** Vignesh A (394, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina)) showed the 2025 NVARC model trained on all 120 public-eval test pairs. Liew Keong Han (604, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores)) showed 120 tasks resolve only about 5.4-point differences. Mark_RowSet (2351, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin)) found TTT's pool holds the right answer for 8% of ARC-AGI-2 tasks versus 77% on ARC-AGI-1. Mason Bradley Gilhool (3524, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)) fit 196 of 240 tasks' demos and solved 0 of 40 test pairs.

Oscar Ariza's "Where test-time training stops" (1799) was later unpublished and is not counted in the 44.

## 7. Fitting a big MoE on four L4s: the memory arithmetic

![Bits per weight decide whether the model fits: a 227B-parameter backbone is 227 GB at 8 bits, 113.5 GB at 4 bits and 72 GB at 2.54 bits against the 96 GB of four L4s, while the giant embedding tables live in host RAM](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-12.webp)

Every top team started from a model that does not fit, and `bytes = parameters x bits / 8` explains most of the engineering. Four L4s hold weights, KV cache for every session, recurrent state, activations and graph buffers. Decode is bound by reading weights, so more concurrent sessions amortise each read; every gigabyte of weights saved becomes KV cache, then sessions, then tokens per hour.

**Flash-Next.** Ravi Teja reports the NVFP4 export at 135 GB against 96 GB, so about 40 GB must go before any KV cache exists. Three levers did it. The 51-billion-parameter n-gram table (51 GB at FP8; okiek's 47.7 GiB is the same number in binary units) moves to host RAM, since each token reads only a few rows. Expert pruning removes 64 to 256 of 512 experts per layer, because routing on ARC agent traces is concentrated: okiek's all-512-at-4-bit experts were 18.9 GiB per GPU, the pruned mixed 4/3-bit set 8.7 GB, roughly 11 GB per GPU freed (my arithmetic, mixing their units). Lower bits: 4-bit by default, INT3 for rank 1, 3-bit for rank 9, 2-bit for rank 11.

**DeepSeek.** Datatech reports per-expert sizes, so the arithmetic checks exactly:

```python
# Memory arithmetic for Datatech Club's DeepSeek-V4.1-Flash on 4x L4,
# using only the per-expert sizes their writeup reports.
MIB_PER_EXPERT = {"FP4": 17.9, "W3": 13.7, "W2": 9.5}   # MiB per routed expert
kept = {"FP4": 350, "W3": 1096, "W2": 4732}              # experts kept per tier
total_experts = 15360                                     # 40 layers x 384

all_fp4 = total_experts * MIB_PER_EXPERT["FP4"] / 1024
mixed = sum(kept[t] * MIB_PER_EXPERT[t] for t in kept) / 1024
print(f"all {total_experts} experts at FP4: {all_fp4:6.1f} GiB")
print(f"kept {sum(kept.values())} experts, mixed tiers: {mixed:6.1f} GiB "
      f"= {mixed/4:4.1f} GiB per L4 (budget ~17.5)")

# KV cache: bytes per token per card, as reported
for name, b in {"DeepSeek (890 B)": 890, "Flash-Next (~6 KB)": 6000}.items():
    print(f"{name:20s} 1M tokens of KV per card: {b*1e6/2**30:5.2f} GiB")
```

```console
all 15360 experts at FP4:  268.5 GiB
kept 6178 experts, mixed tiers:   64.7 GiB = 16.2 GiB per L4 (budget ~17.5)
DeepSeek (890 B)     1M tokens of KV per card:  0.83 GiB
Flash-Next (~6 KB)   1M tokens of KV per card:  5.59 GiB
```

All routed experts at FP4 would be 268.5 GiB, nearly three times the box. Keeping 40% in mixed tiers lands at 16.2 GiB per card, inside their stated budget of about 17.5 GiB. The Engram table (768M rows, 203 GB at FP8) exceeds the 173 GiB host-RAM cap, so they kept hot rows and let the rest fall back to a column mean; V | A | M trimmed the same table from 189 to 64 GiB (34% of rows covering 94% of lookups). The KV line is why DeepSeek was worth trying: 0.83 GiB per million tokens versus 5.59 for Flash-Next, which let Datatech hold 4.75M tokens of KV for 80 sequences. The price was decode speed, about 425 tok/s, half the best Flash-Next stacks.

**Calibrate on the agent's own traces.** Pruning by average router mass deletes experts that fire rarely but matter: those that emit tool-call tags, `</think>`, brackets and word fragments. Four teams found this independently: okiek added tool-call routing mass, Ravi Teja's usage list "broke code", Datatech protected structural-token experts, V | A | M weighted tool-call tokens ten times. **Repair the student toward itself.** Fields (pass@1 81.63 to 85.00) and Datatech (pass@2 82.1 to 86.8) distilled the compressed model toward its uncompressed self and gained; okiek's RL on scales is the same idea with a reward. Distilling a *different* model hurt every time (Tufa with Kimi K3.1 Pro; 復活の混テキスト, 37.2% to 28.3%).

## 8. Throughput: from 47 to 1,240 tokens per second

![Reported decode throughput on four L4s: from about 420 to 1,240 tokens per second across the top 20, versus 140 to 310 for stock vLLM, with most teams using speculative decoding](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-13.webp)

Makarov's numbers show why this section exists: stock Flash-Next on SGLang decoded 47 tok/s on Kaggle's L4s (about 8k tokens per task) and scored 2.50. The top ten sit between 700 and 1,240. What they did:

**Concurrency first.** okiek measured throughput scaling as running sessions to the power 0.95. Sessions per team: 28 (Majkel), 48 (okiek, _hans), 64 (rank 3, Ravi Teja, V | A | M), 80 (Datatech), 110 (tascj), 128 (Fields), 150 (復活の混テキスト), up to 240 slots (rank 9).

**Keep sessions alive across tool calls.** A stock server re-prefills the whole history after each tool call. Teams kept sessions server-side (okiek: prompt processing 6.1 to 0.2 tokens per generated token), fixed prefix caching on the hybrid architecture (_hans 72% to 96% hits, nvbanana 36% to 89%), checkpointed linear-attention state so hits are exact, and parked idle sessions' KV in host RAM.

**Speculative decoding where it pays.** 11 of 16 used a drafter: Fields' DFlash accepted about 3.1 of 4, Majkel's MTP 2.8 of 3, okiek raised MTP acceptance from 2.75 to 3.01 by fine-tuning on rollouts (+6.1%). Three dropped it: rank 9 (more sessions instead), 復活の混テキスト (draft state took 25% of KV), V | A | M (n-gram drafts at 1.16 to 1.27 tokens per step). With KV binding, a drafter is a trade, not a free win; see [speculative decoding](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify).

**Communication through host memory.** PCIe peer-to-peer on these boxes ran 0.8 to 4.6 GB/s versus about 6.6 GB/s to host (okiek), so teams reduced through host memory: Ravi Teja's 8-bit all-reduce on CPU threads, okiek's int8 collectives (+8.6%), Datatech's int6, rabbithole's FP32-accumulated host sum (29 to 42% faster). V | A | M saw int8 lower the score and stayed lossless.

**Layout and startup.** TP2 by PP2, TP4 plus EP4 and data-parallel engines all appear; tascj's measurement explains one choice (PP4 reads expert weights four times per cycle, TP2 by PP2 twice). Engines split vLLM 10, SGLang 6. Compile caches and pre-transformed weights cut boot from 26 to 28 minutes to under 10 for several teams: 15 to 20 minutes of decode returned.

## 9. The coding-agent loop and program verification

![The coding-agent loop: look at the grids, write transform(grid), run it on every train pair, fix from the per-pair diff, and submit only an exact program; the residual failure is a program that fits every demo and fails the test](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-14.webp)

Every top-20 solution runs the same loop: see the grids, write `transform(grid)`, run it on every training input, compare cell by cell, read the diff, edit. Only a program that reproduces all demonstrations may be submitted, and its test output is computed by the interpreter, not retyped (V | A | M's `submit_answer(solve(test_input))` makes this explicit; retyping a 30 by 30 grid is where LLMs slip).

**Why code.** okiek: 70.9 as a REPL agent versus 45.9 answering directly at equal tokens. 復活の混テキスト: 35.4% to 57.7% single-attempt by preloading grids into Python. Ravi Teja: 41% versus 17% on 27 hard outputs. Code is an exact, cheap verifier, and it moves the cell-by-cell work out of the reasoning trace. Datatech: "Stating the rule is cheap; verifying it by hand, cell by cell, inside the thinking is what is expensive."

**What the gate misses.** A train-passing program can be wrong on the test (60 of 71 of _hans's losses). Second-order checks helped a little: rank 3's induced rules, okiek's 11 invariants, 復活の混テキスト's wrongness estimate (AUC 0.90). The most reliable signals were *when* the program was found and whether an independent attempt agreed.

**How the two attempts were chosen.** Three families: independent sessions as the two attempts (_hans, Majkel, Domdolus, rank 9, Datatech); votes across sessions (Tufa, okiek, Ravi Teja, nvbanana, rank 3); a refiner or rival-rule step (Fields, ArcVN, 復活の混テキスト). Selection was near-saturated: okiek put perfect selection at +0.8, 復活の混テキスト at 1.5 to 3.3. Gains came from getting the right answer into the pool, not from picking better.

## 10. Tokens per task versus score

![Tokens per task against local score for okiek, Majkel1337 and Nikita Makarov: every curve rises, steeply at first and then with diminishing returns](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-15.webp)

Three teams measured the curve. Makarov: 2.50, 13.61, 43.19, 47.08 public at 8k, 26k, 36k, 46k tokens per task (26k is a different model). okiek: 80.6 to 89.9 local pass@2 from 80k to 320k per test input. Majkel: 100.4 to 110.5 of 120 from 74k to 148k per task. Different sets and metrics, one shape: steep below about 40k, a few points per doubling after.

Dividing reported totals by 240 tasks (my arithmetic, generated tokens only):

| Team (rank) | Tokens per run | Tokens per task | Private |
|---|---|---|---|
| Fields Model (1) | 46.06M | about 192k | 91.25 |
| okiek (4) | about 40M | about 167k | 85.56 |
| Domdolus Tolus (11) | about 30M (team estimate) | about 125k | 81.94 |
| S & M & N & S & Y (9) | 25.97M | about 108k | 82.50 |
| Datatech Club (13) | 17.78M | about 74k | 81.39 |
| Nikita Makarov (86) | about 11M | about 46k | 42.50 |

The order is not perfect (model, harness and noise matter), but the top of the table is the top of the board. **Where the marginal token goes** matters as much: _hans's doubled throughput moved the public board 0.9 points while reallocating the same tokens was worth +6.1 of 120 offline; Datatech's second pass gained 0.04 to 0.05 tasks after a first pass under 60k tokens and 0.18 to 0.23 after one over 100k. Spend on unfinished, doubted and late-answered tasks.

## 11. Why test-time training faded

![Private scores by approach: every NVARC-lineage test-time-training writeup sits between 21 and 31, the 2025 winner at 24.03, while coding agents span 42 to 91](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-16.webp)

TTT was the backbone of every winning ARC solution in 2024 and 2025. In 2026 it appears in one of 16 top-20 writeups, as half of a blend, and every NVARC-lineage writeup below rank 20 scored 21.25 to 30.69 private.

**Coverage, not selection.** Mark_RowSet found the right answer reaches the TTT candidate pool for 8% of ARC-AGI-2 tasks versus 77% on ARC-AGI-1; Null Hypothesis Enthusiasts found nine in ten misses were never generated. A small model fine-tuned on three demos samples only rules it can already represent; voting cannot fill an empty pool.

**The measurement trap.** Vignesh A showed the public 2025 NVARC checkpoint had trained on all 120 public-eval test pairs, inflating local baselines, and Liew Keong Han showed 120 tasks resolve only about 5.4-point differences. TTT teams steered by an instrument that could not see their changes.

**Where it still worked.** nvbanana's version is a 27B on about 6M verified puzzles, with TTT adding 20 to 25 points to an already strong base: 81.39 public alone, with errors different from the agents', which is why the blend helped. The 2025 small-model recipe hit its ceiling; the budget that bought fine-tuning steps now buys reasoning tokens from a model that writes and checks code.

## 12. The technique matrix

![Technique matrix for the 16 ARC-AGI-2 top-20 writeups: all ran multiple independent attempts, 15 of 16 ran weights at 4 bits or lower, 13 used Flash-Next, 13 pruned experts, 11 used speculative decoding, 5 shipped trained solver weights, 1 used test-time training](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-17.webp)

Columns are the 16 private ranks with a writeup; "?" means not stated. Counts recounted from the cells:

| Technique | N of 16 | Not stated (rank) |
|---|---|---|
| Multiple independent attempts per task | 16 | |
| Python coding agent checked on demonstrations | 15 | 14 |
| Weights at 4 bits or lower | 15 | |
| Host-RAM offload of KV or sessions | 14 | 5, 15 |
| Qwen3.8-Flash-Next in the final | 13 | |
| Expert pruning | 13 | 11, 14 |
| Speculative decoding | 11 | 6, 11 |
| KV cache below 8 bits | 8 | 3, 8, 13, 20 |
| Vote across attempts | 7 | 5, 12, 14 |
| SGLang engine (others vLLM) | 6 | |
| Trained solver weights shipped | 5 | |
| Review or refine stage after a first answer | 5 | 12, 14 |
| Per-task test-time training | 1 | |

The top five rows are table stakes. Below them are real choices (drafter or more KV, vote or trust independence, train or not), and none separates the top four from ranks 5 to 15; the top four share throughput, independent attempts and careful token allocation.

## 13. What did not work

![Run-to-run noise: the same notebook read 72.36 to 83.47 public across five runs for rank 11 and 83.89 to 88.06 private across four runs for rank 3, against 0.83 points per private task](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-18.webp)

- **RL for accuracy on Flash-Next:** Fields (pass@1 -3.8), Tufa (nothing), okiek (ten failed variants), _hans (within noise), Datatech (RFT, GRPO, OPSD), 復活の混テキスト. The RL that helped trained only what compression damaged (okiek) or targeted length (rabbithole, Fields).
- **Same-context review:** critics, audits, "find a different answer" prompts and second attempts that see the first answer, from _hans ("never helped"), okiek, Ravi Teja, ArcVN, Datatech (+3.33 seeing P1 versus +3.83 independent), Domdolus.
- **Stopping or restarting slow sessions:** okiek (-3 to -18), _hans (79.8 versus 96.7), ArcVN.
- **Dropping reasoning to save context:** Tufa (-4.7), ArcVN (-14), rank 3 (halved context: 31 to 36 points lower). More thinking per turn also hurt: _hans's 32k cap, Datatech's native long thinking.
- **The NVARC route as a main solver:** Majkel (about 30), Domdolus (under 35), 復活の混テキスト (30.28), okiek (about 37), ArcVN (retrieval over 1.1M NVARC programs matched no public task).
- **Tuning on the public board:** ArcVN's choices flipped sign on private; Datatech called last-day prompt pushes "almost all noise".

**The meta-failure is noise.** Domdolus resubmitted its final notebook five times and read 83.47, 72.36, 74.58, 79.19 and 78.06 public, an 11.11-point spread; rank 3 read 83.89 to 88.06 private over four runs. With 0.83 points per private task and run-to-run standard deviations of 2 to 3 points, ranks 5 to 15 are statistically a tie. The teams that did best on private (Tufa, _hans, rank 3, ArcVN) built local evaluations that simulated the full 12-hour run and trusted them over the public board.

## 14. Lessons that transfer

1. **Start from the strongest general model you can fit, then cut it down** (V | A | M's phrasing). The winning engineering was compression, not architecture.
2. **Calibrate compression on the deployed workload and measure accuracy per token.** Generic-text pruning broke tool calls for four teams; trace-calibrated pruning sometimes raised the score by freeing memory for concurrency.
3. **Throughput is accuracy until the budget saturates; after that, allocation is.** Compute the needed tok/s from tokens per run first (tascj's 370 and 740), then spend marginal tokens on unfinished and late-answered tasks.
4. **Independence beats reflection.** A fresh session that cannot see the first answer rescued more than any critic or same-chain retry, in at least eight separate measurements.
5. **Trust early answers, distrust late ones.** Acceptance time is a free confidence signal any agent pipeline can log.
6. **Simulate the deployment and stop reading the public board.** Tufa's 12-hour sweeps, Datatech's L4 emulator (validated at 0.995x), ArcVN's workload-finished estimate beat a 120-task board with 2 to 3 points of noise.
7. **Do the bytes-per-token arithmetic before choosing a model.** DeepSeek's tiny KV and Flash-Next's faster decode are a real trade-off, and both reached the top 20.

## References

### Competition

- [ARC Prize 2026: ARC-AGI-2 on Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
- [Final leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard)
- [Competition data](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/data)
- [ARC Prize 2026 results and analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- [ARC Prize 2026 competition page](https://arcprize.org/competitions/2026)
- [ARC Prize 2026 paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track)

### Writeups by rank

- [1, Yi-Chia Chen @ Fields Model](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin), [report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf)
- [2, Tufa Labs](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks), [supplementary](https://tufalabs.github.io/arc-writeups/supplementary/overview.html)
- [3, I have an overfitting problem](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck)
- [4, okiek](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3)
- [5, Majkel1337](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup)
- [6, nvbanana](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution)
- [7, _hans](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea), [paper](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/paper/paper.pdf)
- [8, Ravi Teja Chilakala](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem)
- [9, S & M & N & S & Y](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup)
- [11, Domdolus Tolus](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution)
- [12, rabbithole](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution)
- [13, Datatech Club](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4)
- [14, tascj](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/14th-place-solution)
- [15, ArcVN](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis)
- [18, 復活の混テキスト](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f)
- [20, V | A | M](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash)
- [22, Enes Kulak](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training)
- [25, Lashen Learning](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get)
- [28, artificialagencylab.com](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2)
- [30, Ichnia](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p)
- [40, ANKIT VIKAL](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t)
- [46, Laureano Arcanio](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on)
- [49, Flying Pandas](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4)
- [63, KaggleARC](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution)
- [70, ARC Mutants](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr)
- [86, Nikita Makarov](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/lb-86th-speed-for-tokens-qwen3-8-flash-next-on)
- [104, Mithil A Vakde](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained)
- [135, Null Hypothesis Enthusiasts](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked)
- [144, yu_kuo14](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program)
- [152, Chih-Kai Wang](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid)
- [168, Richard Freinschlag](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch)
- [394, Vignesh A](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina)
- [476, Дворкин Евгений Владимирович](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution)
- [604, Liew Keong Han](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores)
- [892, loxigicck](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas)
- [935, Viswa262003](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution)
- [1327, InSociEUP](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n)
- [1788, Adil Shamim](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2)
- [2034, AlexNot (test team please ignore)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto)
- [2076, GoalsAchieved](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ)
- [2309, CORA (Chimdi)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r)
- [2351, Mark_RowSet](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin)
- [2536, NVARC-Plus (abobakrosman87)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc)
- [3524, Mason Bradley Gilhool](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)

### Code

- [Fields Model code](https://github.com/ycchen-tw/ARC-Forge-2026), [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026), [notebook](https://www.kaggle.com/code/threerabbits/qwen38fn-l4x4-c128-ext300-arcv6)
- [Tufa Labs code](https://github.com/Tufalabs/arc-prize-2026), [vLLM fork](https://github.com/Tufalabs/arc-prize-2026-vllm), [duck harness](https://github.com/Tufalabs/duck-harness), [notebook](https://www.kaggle.com/code/jeroencottaar/tufa-labs-arc2-final-solution)
- [Rank 3 code](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2), [Merlin engine](https://github.com/halt95/merlin-engine), [AZ-Focus weights](https://huggingface.co/AxonZeta/Qwen3.8-Flash-Next-AZ-Focus)
- [okiek code](https://github.com/notnitsuj/arcagi2_flashnext_dots3), [notebook](https://www.kaggle.com/code/notnitsuj/flash-next-arc-eval)
- [Majkel1337 notebook](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission)
- [nvbanana code](https://github.com/darraghdog/nvbanana), [notebook](https://www.kaggle.com/code/darraghdog/blend-v18-27b-text-po358-fnt07cs72)
- [_hans notebook](https://www.kaggle.com/code/deepdreamer/fnext-w4a16-arc-submit)
- [Ravi Teja Chilakala code](https://github.com/raviteja1c/arc-agi-2-2026-solution)
- [S & M & N & S & Y notebook](https://www.kaggle.com/code/shiiin9/arc-agi-2-9th-77-36)
- [Domdolus Tolus notebook](https://www.kaggle.com/code/darrenamadeusmartin/domdolus-tolus-arc-agi-2/), [pivotools harness](https://github.com/gutfeeling/arc-agi-2-submission), [GSQ checkpoint](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- [rabbithole notebook](https://www.kaggle.com/code/yuhuake240506/arc2-s539-c14-m60-s800-local32k-sanity2-1101)
- [Datatech Club notebook](https://www.kaggle.com/code/quarkliu/ds41-l4-sub14e)
- [ArcVN notebook](https://www.kaggle.com/code/andy2709/arc-flash-next-w4a16-inducer-v33)
- [復活の混テキスト notebook](https://www.kaggle.com/code/refv00/arc2-x-pr177-c150-cpu64-submission-12h-t1nfix)
- [V | A | M code](https://github.com/hav4ik/arcprize2026-arcagi2), [fixed NVARC data](https://huggingface.co/datasets/livobereshka/nvarc-fix)

### Papers and other sources

- [ARC Prize 2026 overview on this blog](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions)
- [ARC Prize 2025 on this blog](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Fitting big models in small GPUs](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus)
- [Test-time compute playbook](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook)
- [Speculative decoding, the core idea](https://halleywiki.com/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify)

