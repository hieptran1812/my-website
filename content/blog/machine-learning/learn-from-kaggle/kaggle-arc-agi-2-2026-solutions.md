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
readTime: 122
---

> **TL;DR.** ARC-AGI-2 on Kaggle in 2026 was the same benchmark as in 2025 (exact-grid puzzles, two attempts, four L4 GPUs, 12 hours, no internet), and the winning private score went from 24.03% to **91.25%**. All 17 top-20 writeups (16 on the track's forum, one in the paper track) ran a coding agent: an open mixture-of-experts model (14 of 17 used Qwen3.8-Flash-Next) writes Python, runs it on the demonstration pairs, and trusts only a program that reproduces all of them. The real contest was underneath: pruning hundreds of experts, pushing weights to 2 to 4 bits, parking KV cache and embedding tables in host RAM, and rewriting inference engines until four PCIe-linked L4s decoded 500 to 1,240 tokens a second. **The one lesson:** with a strong general model, accuracy is a function of tokens per task, and the best second attempt is a fresh, independent one.

This post goes deep on one track. The [ARC Prize 2026 overview](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) covers all three competitions, including the paper track (706 writeups, 11 awards) and the ARC-AGI-3 game track; a sibling post, "ARC-AGI-3 in 2026", goes deep on the games. Here each ARC-AGI-2 top-10 team gets a full section: what happens to one task, how the model was made to fit, how it was served, how answers were verified and the two attempts chosen, how 12 hours were spent, the reported ablations and what failed.

**Coverage.** I found **44 published ARC-AGI-2 writeups** on the final leaderboard (16 in the top 20, 28 below it), all covered: the top 10 in depth, ranks 11 to 20 in a paragraph each, the rest in one sentence each, all linked in References. Two (tascj at rank 14, Nikita Makarov at rank 86) appeared after the overview was written; one earlier writeup (Oscar Ariza, rank 1799) has since been unpublished. Rank 10 (guoqin gu) published in the paper track instead, so it is covered in full too. This revision also mines what the teams published outside Kaggle: repositories, technical reports, supplementary sites and their ablation tables, quoted where the licence allows.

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

Ranks 6 and 7 tie at 83.47; the leaderboard API lists nvbanana first, the ARC Prize prize table pays _hans as 6th. I follow the API order. Rank 1 is the final private board and the official award; the Fields Model technical report says "ranking second" because it was written at the close of submissions from the public board, before private scores existed.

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
| 10 | guoqin gu | 82.36 | 12 (76.39) | Flash-Next, 384 experts, INT4, self-distilled |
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

![Fields Model's pipeline for one task as three lanes: two independent solvers with 200k tokens each, then a refiner that inspects both workspaces; the second solver added 6.11 points and the refiner 2.92 (4.58 in a confirmation run), a third candidate nothing](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-3.webp)

**Sources.** [Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin) · [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) · [code, MIT-0](https://github.com/ycchen-tw/ARC-Forge-2026) ([mirror](https://github.com/fieldsmodelorg/ARC-Forge)) · [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026) · [data](https://huggingface.co/datasets/fieldsmodelorg/arc-2026-training-data) · notebooks [57747104](https://www.kaggle.com/code/threerabbits/qwen38fn-l4x4-c128-ext300-arcv6?scriptVersionId=362595216) and [57848658](https://www.kaggle.com/code/threerabbits/qwen38fn-l4x4-c128-v10-rl30p8-x39?scriptVersionId=364318725) · [results](https://arcprize.org/blog/arc-prize-2026-results-analysis).

The winner published the most complete account of any ARC Prize entry so far: a 72-page report by Yi-Chia Chen and Simon Frieder, *No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents*, with 22 tables, the full harness and training code under MIT-0, a 296-commit SGLang fork and the distillation data. The report says "ranking second" because it quotes the public board at the close (87.22, behind Tufa Labs' 88.06) and private results were not yet available; on the final private board the team is first at 91.25 and took the USD 275k Grand Prize.

The title is the thesis: "top-ranked performance comes from many complementary design, inference and training choices, not from any single component." Five choices carry it: "an off-the-shelf backbone LLM compressed to fit the competition hardware; a coding agent that keeps its work in a sandbox and answers by running programs; two independent solvers and a refiner for each ARC-AGI-2 task; long but finite output budgets on ARC-AGI-2; and a serving stack built so that planned work finishes before the deadline." The same stack also topped the public ARC-AGI-3 board; that track belongs to a sister post.

#### One task, end to end

**The workspace.** Each episode is a Codex session in a directory holding the demonstrations and test inputs as JSON, one text file and one image per grid, a brief (`AGENTS.md`) and a checker. A solver maintains `transform()` in `solution.py` and checks it against the demonstrations as often as it likes. When the episode ends or is killed, the harness runs its own checker under the task's unprivileged uid and harvests predictions from "whatever program exists", so solver candidates always come from executed code. Three measurements justify this: executing the model's own `transform()` beat its stated answer by **5.4 points** (27 task wins to 9, p = 0.0039); handing work on as sandbox files instead of a written summary raised pass@2 from **72.78 to 81.11** at equal tokens; and an image-only view scored **51.94** pass@1 against **85.28** with grid values, so the numbers carry the task.

**Two solvers.** The first (`s0`) and second (`s2`) solver work in separate workspaces and never see each other. The second may also write `solution2.py`, an alternative reading that counts only if it passes every demonstration and differs from its primary answer. Each solver gets 200k output tokens, reasoning included; then a wrap-up message asks it "to write its best rule into solution.py and stop", and the session ends 32k tokens later (the response crossing the line "still has 9.8k to go on average"). The first solver alone may get **68k more** (hard stop at 300k, the "ext300" in the notebook name) when the tokens fit before its 9-hour limit and a 75-minute refiner reserve, because "56 to 73% of the points the final submission missed were on tasks where a solver had hit its budget". Codex compacts the history at 100k of its 150k window, so long episodes span several context windows.

**The refiner.** Each task's refiner starts as soon as its two solvers finish. It reads both workspaces (check results, notes, alternative outputs), can execute code, and writes up to two grids per test input in order of preference within 100k tokens. A **second refiner** reads the same solver workspaces without seeing the first refiner's answers; it runs only in slots the required episodes cannot fill, with at least two hours left (one once required work is done), and its answers enter the vote below.

**The scheduler.** At roughly 12 tokens per second per session, "a long solver runs for hours and the deadline decides how much of the pipeline finishes." The scheduler keeps 128 slots full in stage order (first solvers, second solvers, refiners) with no cross-task barrier, writes a valid `submission.json` from the first second and rewrites it after every episode, and harvests at 700 minutes.

#### Choosing the two attempts: the fallback pool and the 2/1 vote

The rule is stated exactly in Section 4.2 and in `rank_all`, `fill` and `vote2` of [run_arc2_seq.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L844-L887):

- **Fallback pool.** Merge identical primary solver outputs; rank by whether any producer passed all demonstrations, then most pairs passed, then number of producers, then solver order; append `solution2.py` outputs after the whole primary pool.
- **One refiner finished.** Its two grids, with a missing or invalid slot filled from the pool.
- **Both finished.** First-ranked answers get two points, second-ranked one; identical grids pool points; top two distinct grids win; ties go first refiner's a1, a2, then second refiner's a1, a2.
- **Neither, or at the deadline.** The pool's first two grids; an interrupted second refiner is discarded and an empty slot gets the test input as a placeholder.

![Two worked examples of the Fields Model selection rule: refiner outputs (A,B) and (C,B) give A, B and C two points each and the tie order submits (A,B); with no refiner result the fallback pool ranks P, then R, then the alternative program Q, and submits (P,R)](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-20.webp)

The toy below reimplements the pool and copies the repo's `vote2` logic, with grids as letters (the real key is `json.dumps(grid)`):

```python
import json

def rank_pool(solvers):
    """Fallback pool: merge identical primary grids, rank them, append alternatives."""
    groups = {}
    for order, s in enumerate(solvers):
        g = groups.setdefault(s["grid"], {"all": False, "passed": 0, "n": 0, "first": order})
        g["all"] |= s["passed"] == s["pairs"]
        g["passed"] = max(g["passed"], s["passed"])
        g["n"] += 1
    pool = sorted(groups, key=lambda k: (not groups[k]["all"], -groups[k]["passed"],
                                         -groups[k]["n"], groups[k]["first"]))
    for s in solvers:  # solution2.py outputs go after the whole primary pool
        if s.get("alt") and s["alt"] not in pool:
            pool.append(s["alt"])
    return pool

def vote2(first, second):
    """Each refiner's first answer gets 2 points, its second 1; ties by (refiner, rank)."""
    score, order = {}, {}
    for o, pair in enumerate((first, second)):
        for k, w in ((0, 2), (1, 1)):
            if pair[k] is not None:
                score[pair[k]] = score.get(pair[k], 0) + w
                order.setdefault(pair[k], (o, k))
    return sorted(score, key=lambda g: (-score[g], order[g]))[:2], score

# grids are named by letters; in the real harness the key is json.dumps(grid)
for r1, r2 in ((("A", "B"), ("C", "B")), (("A", "B"), ("A", "C")),
               (("A", "B"), ("B", "A")), (("A", "B"), ("C", "D"))):
    picked, score = vote2(r1, r2)
    print(f"refiners {r1} and {r2}: points {score} -> submit {tuple(picked)}")

solvers = [
    {"grid": "R", "passed": 2, "pairs": 3},              # first solver fails one demo pair
    {"grid": "P", "passed": 3, "pairs": 3, "alt": "Q"},  # second solver, plus solution2.py
    {"grid": "P", "passed": 3, "pairs": 3},              # an extra solver agrees on P
]
pool = rank_pool(solvers)
print(f"fallback pool {pool} -> no usable refiner result, submit {tuple(pool[:2])}")
```

```console
$ python3 -I vote.py
refiners ('A', 'B') and ('C', 'B'): points {'A': 2, 'B': 2, 'C': 2} -> submit ('A', 'B')
refiners ('A', 'B') and ('A', 'C'): points {'A': 4, 'B': 1, 'C': 1} -> submit ('A', 'B')
refiners ('A', 'B') and ('B', 'A'): points {'A': 3, 'B': 3} -> submit ('A', 'B')
refiners ('A', 'B') and ('C', 'D'): points {'A': 2, 'B': 1, 'C': 2, 'D': 1} -> submit ('A', 'C')
fallback pool ['P', 'R', 'Q'] -> no usable refiner result, submit ('P', 'R')
```

The first line is the report's own example: a three-way tie broken toward the first refiner. The fourth shows that when the two first choices differ, both are submitted over any second choice. The last shows a deliberate bias: an alternative program that passes every demonstration (Q) still ranks behind a primary output that fails one (R). The rule is a weighted vote with a strong prior toward the first refiner, the component Table 6 actually measured.

#### Why two independent solvers and a refiner (Table 6)

The pipeline came from one observation: "114 of 120 first solvers passed all demonstrations, yet their single-candidate score was 82.50." The misses were wrong readings that fit the examples. Paired comparisons on one server (INT3 model, 64 sessions), each sharing the first solver within its experiment:

| Comparison | Δ points [95% CI] | Output tokens |
| --- | --- | --- |
| Independent second solver vs. first only | +6.11 [+2.5, +10.4] | 16.1M vs. 8.1M |
| Sequential (sees first) vs. independent | +0.83 [−2.9, +4.6] | 17.6M vs. 16.1M |
| Verifier session vs. independent | −5.97 [−10.6, −2.1] | 3.8M fewer |
| Refiner over two independent, round 1 | +2.92 [+0.4, +6.3] | 21.5M total |
| Refiner over two independent, round 2 | +4.58 [+1.7, +8.3] | not reported |
| Three-candidate vs. two-candidate refiner | 0.0 [−3.3, +2.9] | 29.6M vs. 21.5M |

Source: Table 6 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf); 120 public tasks, pass@2 partial credit, task-bootstrap CIs.

![Forest plot of the six paired ablations behind the Fields Model pipeline: an independent second solver +6.11 and a refiner +2.92 and +4.58 are kept, while a sequential solver, a verifier and a third candidate sit at or below zero](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-19.webp)

**Reading it.** Independence is what buys accuracy. A solver that saw the first and was told to differ gained +0.83 with an interval across zero; a verifier that reviewed instead of solving was **5.97 points worse** than solving again, because a model asked to check a plausible program mostly agrees with it. Per extra million tokens, the second solver bought about 0.76 points and the refiner 0.54 to 0.85, while a third candidate bought nothing for 37% more tokens. The refiner's headline is **+2.92**; the writeup's 4.58 is the confirmation run, so "about 3 to 5 points" is honest. The pairing is what makes these visible: unpaired, between-round SD is 2.90 points and the minimum detectable effect is 8.4 points for one round (4.1 for five), which only the second solver and the verifier would clear.

#### Stage by stage on a rehearsal roster (Table 7) and the admission rule

The team scored a 240-task roster (two copies of the public set, the size of the hidden run) after each stage. "G4" rows are time-scaled simulations of the 12-hour budget:

| Run | Weights | s0 | s0+s2 | Final |
| --- | --- | --- | --- | --- |
| Kaggle public rehearsal, x34 | RL | 83.26 | 89.24 | 88.82 |
| G4 simulation, x34 | RL | 80.56 | 85.56 | 88.12 |
| G4, x36 run 1 | base | 85.49 | 92.64 | 94.93 |
| G4, x36 run 2 | base | 83.54 | 89.31 | 92.85 |
| G4, x36 at 0.8× time | base | 87.85 | 92.99 | 93.40 |
| G4, x39 | RL | 80.83 | 89.31 | 93.54 |
| G4, x39 at 0.8× time | RL | 80.97 | 87.57 | 89.72 |

Source: Table 7 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf). x39 is submission 57848658; no row uses the 87.22 harness.

**Reading it.** The second solver adds **5.0 to 8.5 points in every row**, confirming Table 6 at deployment scale. Later stages add −0.42 to +4.23, and the one real Kaggle rehearsal is the −0.42. Two runs of x36 differ by 2.1 final points, so late-stage differences sit inside run noise, and x36 with 0.8x time lands between its two full-time runs: time was not binding there.

**Extra solvers and Kaplan-Meier admission (57848658 only).** An extra solver is a further independent solver for a task not yet *decided* (two passing solvers that agree). Triggers include a solver past 80k tokens with no passing program, two passing solvers that disagree (this one reads both hand-off reports), and one capped extra even for decided tasks, "because two agreeing solvers can both be wrong"; at most two per task and 48 at once. One starts only if its budget plus the *estimated remaining output of the required episodes* fits before the deadline. The estimate scales per-stage length priors by "the Kaplan-Meier restricted mean of this run's first- and second-solver lengths relative to the prior, with running solvers right-censored" (shrunk toward the prior with $n_0 = 200$, clipped to [0.8, 2.0], against room = 0.9 x full-load throughput x time to deadline minus 30 minutes). Censoring is the right statistics: a solver still running at 150k says its length is at least 150k, and dropping it would bias the estimate short exactly on hard runs. The estimate landed at 0.77 to 1.25x observed remaining work, against 0.74 to 1.63 for fixed constants. The payoff was small: extra solvers recovered 2.29 and 0.21 points in two runs, "about 0.13 points per million tokens", a fifth of the second solver's rate. The first-solver extension measured +4.63 on 18 budget-limited tasks with an interval of [−7.4, +17.6].

#### The two submissions

| | 57747104 (public 87.22) | 57848658 (public 85.97) |
| --- | --- | --- |
| Weights | compressed base | + RL patch r4@30 (516 tensors, 3.35 GB) |
| Thinking cap; served context | none; 153,600 | 49,152 per response; 179,968 |
| Optional work | re-refiner in spare slots | + up to two extra solvers; re-refiner skipped when all agree |
| Prompts | arc_v6; v3k, v3dualk, v3refine-dual | arc_v10; v4y, v4ydual, v4refine; `REPORT.md` hand-off |
| Image re-attachment after compaction | no | yes |
| Repeated public runs | 5: mean 85.64 (84.31 to 87.22) | 4: mean 85.03 (82.64 to 87.64) |

Source: Tables 2 and 17 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) and the [configs](https://github.com/ycchen-tw/ARC-Forge-2026/tree/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/configs).

Image re-attachment (`reattach_images: true`) is in the x39 configuration only. The RL patch uses a 1/0 correctness reward on 60 public and 30 audited hard tasks, with no token term; the writeup's "length shaping" belongs to earlier runs. "Scores of a single version span up to 5.00 points ... while the two means of a track differ by less than one point", so the runs do not rank the two. The 87.22 notebook is "an unchanged resend of 57677693, which had scored 84.72" plus the idle-timeout fix, and an unselected sibling scored 83.06, 86.81, 69.58 and 87.22. **Which selection produced the private 91.25 is not stated.**

#### Solver-side changes tried, kept and dropped

Against seven baseline rounds (mean pass@1 84.64, SD 3.1), from Section 4.7 and the ARC-AGI-2 rows of Tables 9 and 15:

| Change | Measured | Verdict |
| --- | --- | --- |
| Helper library mined from the model's own code | −0.66 [−3.09, +1.63], tokens −5.3%; successors +0.57 / −0.04 | kept for cost |
| Toolkit and tool cards | −0.04 [−2.19, +2.16], tokens −5.1% | kept in 57848658 |
| Second answer from an alternative reading | +1.81 [−0.12, +3.78] on the second answer | kept in part |
| Codex idle timeout 300 s → 9 h | Kaggle 78.47 → 84.31 (not paired) | kept |
| Re-refining tasks all solvers agree on | 52 to 81% of re-refiner tokens for +0 to +0.25 tasks | skipped in x39 |
| 16k thinking cap; "write now" reminder; early second answer; transposed view | −1.03 to −5.20 | not adopted |
| Effort xhigh / medium / low | 84.03 / 83.79 / 82.55 at about 68k tokens | xhigh |
| Augmentation; chunked rendering; perception fine-tuning | 82.64 vs 83.98 ± 1.91; −10.7; −3.2 / −4.6 | not used |
| Reasoning in Chinese | 25 tasks better, 66 worse, p = 2.0 x 10⁻⁵ | not used |
| ThinkingCap (third-party short-reasoning fine-tune) | 79.2 vs 80.3, output −14% | not used |
| Prompt variants, 11 arms (tool-free) | none above replicate range; RULE/CODE format −4.7 to −6.2 | not used |

Source: Section 4.7 and Tables 9 and 15 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf).

**Reading it.** Against an MDE of 4 to 8 points, almost every tweak is noise; some were kept for cost. The biggest jump in the whole log is a timeout: Codex's 300-second stream-idle default fired while compaction summaries were held 171 to 290 seconds at 128 sessions, causing 2,597 resends; raising it moved the same configuration from **78.47 to 84.31**. Trace reading found that **14 of 22** demo-pass, test-fail sessions "had proposed the correct interpretation before rejecting it on unsupported grounds", the direct motivation for `solution2.py` and an independent second solver. The classic ARC tricks all lost to the plain coding agent. The backbone dwarfs all of it: same protocol, Qwen3.5-35B-A3B 12.92, Qwen3.8-27B about 59, GLM-5.3-Flash 71.25, **Qwen3.8-Flash-Next 88.61**, and a fine-tuned pruned student 42.78.

#### Fitting the model: prune, quantize, self-distil

Flash-Next has 176B parameters: 51B in an n-gram embedding table (PLE), about 6B active per token, 48 layers, each MoE layer routing to 10 of 512 experts plus a shared one. The PLE stays in host RAM, since zeroing it cost **17.5 points**. "The remaining 125B parameters must be compressed."

![The Fields Model compression stack: the 185.5 GB FP8 checkpoint becomes an 88.98 GB package (51.2 GB n-gram table in host RAM, 28.3 GB INT3 experts), pruning 512 to 320 experts triples KV capacity, and self-distillation lifts local pass@1 from 81.63 to 85.00](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-21.webp)

**Why prune.** With 4-bit experts on a 96 GB GPU, 512 experts leave KV room for 1.18M tokens and 320 leave **3.51M**. Pruning did not speed decode (216.0 to 214.0 tok/s); it buys concurrency.

**gEAN.** $S_{\ell j} = \sum_x g_{\ell j}(x)\,\lVert f_{\ell j}(x)\rVert_2$, with $g$ the normalised routing weight and $f$ the expert output. REAP, which Tufa used, divides by the call count; "gEAN retains the frequency contribution", so an often-called expert with modest outputs outranks a rarely-called one with large outputs. The accumulation runs in the serving engine's MoE hook, [reap_runtime.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/training/work/qwen38fn_dflash/reap_runtime.py#L115-L138) (MIT-0):

```python
def after_down(chunk, layer_id, n_local, intermediate_cache2, intermediate_cache3, topk_weights, topk_ids):
    import torch

    t, k = topk_ids.shape
    if t != chunk.n:
        raise RuntimeError(f"layer {layer_id}: the MoE saw {t} tokens, the chunk has {chunk.n} "
                           "(tokens scattered across ranks? padding?)")
    if intermediate_cache3 is None or tuple(intermediate_cache3.shape[:2]) != (t, k):
        got = None if intermediate_cache3 is None else tuple(intermediate_cache3.shape)
        raise RuntimeError(f"layer {layer_id}: intermediate_cache3 {got}, want ({t}, {k}, hidden)")
    acc = chunk.accumulator(layer_id, n_local, intermediate_cache3.device)
    ids = topk_ids.long()
    g = topk_weights.double()
    gf = intermediate_cache3.float().norm(dim=-1).double()  # (t, k) = g * ||f||; garbage where ids == -1
    valid = (ids >= 0) & (ids < n_local)
    if bool((g[valid] <= 0).any()):
        raise RuntimeError(f"layer {layer_id}: a routed (token, expert) with router weight <= 0")
    w = valid.double()
    f = torch.where(valid, gf / torch.where(valid, g, torch.ones_like(g)), torch.zeros_like(g))
    gf = torch.where(valid, gf, torch.zeros_like(gf))
    idx = torch.where(valid, chunk.labels[:, None] * n_local + ids, torch.zeros_like(ids)).reshape(-1)
    for i, v in enumerate((w, g * w, f, f * f, gf)):
        acc[i].index_add_(0, idx, v.reshape(-1))
    if chunk.pairs is not None:
```

The shape checks refuse to accumulate if tokens were scattered across ranks or padded. `intermediate_cache3` already holds router-weighted outputs, so its norm is $g\lVert f \rVert$ and dividing by $g$ recovers $\lVert f \rVert$; `valid` masks padded slots. The loop accumulates five statistics per (label, expert): count, gate sum, $\lVert f \rVert$, $\lVert f \rVert^2$ and $g\lVert f \rVert$. gEAN sums the last; REAP divides it by the count ([reap_mm_select.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/training/work/qwen38fn_eval/reap_mm_select.py#L63-L67)). At 320 experts gEAN's token deviation was **0.022 vs 0.053** nats against the earlier REAP-320 mask (58% lower), following ${0.743\,m^{1.39}}$ in worst-layer lost mass ($R^2 = 0.965$).

**INT3 with FP8 activations.** Experts are stored as $W \approx (C - 4)\,s$ with a 3-bit code and one BF16 scale per 128 weights, quantized one-shot by GPTQ on Hessians from 50 replayed ARC-AGI-2 segments (2.0M tokens, 389 images), and run W3A8 on L4. Attention q/k/v and GDN projections are block FP8; the rest of the dense path stays BF16, because the first package with 4-bit dense layers lost 0.242 nats per token, about 0.18 from dense layers, against 0.016 for GPTQ experts with BF16 dense. The PLE is served as **NVFP4 at 26.8 GiB** for 0.0011 extra KL.

**Compression measurements (Table 10).** A: initial task scores (ARC-AGI-2 public evaluation, pass@2 partial credit, highest effort).

| Configuration | ARC-AGI-2 score |
| --- | --- |
| 512 experts, FP8 | 88.61 |
| n-gram tables zeroed | 71.11 |
| 256 experts (REAP), FP8 | 82.36 |
| 128 experts (REAP), FP8 | 13.19 |

B: a separate eight-arm precision comparison with its own FP8 baseline.

| Configuration | Score | Δ vs. matched FP8 |
| --- | --- | --- |
| 512 experts, FP8 | 89.9 | 0 |
| 512 experts, W4A16 (two-run mean) | 90.5 | 0.6 |
| 512 experts, W4A4 | not reported | −3.6 (p = 0.26) |

C: distillation (approximate teacher top-128 KL on 32 held-out traces; repeated pass@1).

| Configuration | Approx. KL128 | pass@1 |
| --- | --- | --- |
| Teacher rerun (floor) | 0.032 | not measured |
| 320 experts (gEAN), FP8 | 0.071 | not measured |
| INT3 experts, FP8 activations (W3A8) | 0.108 | 80.21 (6 rounds) |
| QAD at fixed codes | 0.079 | 82.20 (6 rounds) |
| QAD on own trajectories, reverse KL (shipped) | not measured | 85.00 (5 rounds) |

Source: Table 10 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf). The last row was measured on a different day; its same-day base is 81.63.

**Reading it.** Removing experts is the dangerous axis, not precision. In A, halving to 256 experts cost 6.25 points and 128 "collapses the output protocol"; in B, 4-bit weights cost nothing measurable (+0.6) and 4-bit activations an insignificant −3.6. So the team stopped at 320 and spent the freed memory on bits and KV. C decomposes the damage and the repair: pruning alone more than doubles the KL over the rerun floor (0.032 to 0.071), INT3 adds about as much again (0.108), and distillation at fixed codes claws back about 78% of the quantization increment (0.079). Pass@1 moves in step, 80.21 to 82.20, and the shipped trajectory-distilled model reaches 85.00, which on its own day was +3.37 over base, comparable to the refiner's gain, from a step most teams skip.

**Self-distillation (QAD).** Training the 3-bit codes through a straight-through estimator flipped none at small learning rates and lost ground at large ones, so the codes are frozen and the scales, router, dense projections and shared expert train (scales alone recover 97.2% of the objective gain, the router alone 52.2%). Round 1, on 70M tokens, cut held-out KL by 24.7% and lifted pass@1 by +2.0 (CI [−0.5, +4.5], higher in 5 of 6 rounds); DFlash acceptance rose 1.6% as a side effect, since a student closer to its teacher is easier to draft for. The loss is a KL over the teacher's top-32 tokens plus one tail bucket (99.83% of the mass). The shipped round trains on the **student's own agent trajectories**: 1.15B tokens (723M supervised), 1,000 steps per arm. Reverse KL reached **85.00** against 82.31 for forward and 81.63 for the same-day base (reverse minus forward +2.69, CI [+0.22, +5.36]). The kernel, from [topk_tail_kl.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/training/work/qwen38fn_qad/topk_tail_kl.py#L73-L87) (MIT-0):

```python
def _reverse_loss_and_grad(z, ids, lse, lq_k, lq_r, t_lp, t_tail):
    g_k = lq_k - t_lp
    g_r = lq_r - t_tail
    q_k = lq_k.exp()
    q_r = lq_r.exp()
    # Q log Q with the Q = 0 limit (a student class underflowing to zero mass contributes 0, gradient q_j * ... = 0)
    head = torch.where(q_k > 0, q_k * g_k, torch.zeros_like(q_k)).sum(-1)
    tail = torch.where(q_r > 0, q_r * g_r, torch.zeros_like(q_r))
    loss = head + tail
    q = (z - lse[:, None]).exp()
    g_r = torch.where(q_r > 0, g_r, torch.zeros_like(g_r))   # -inf - x only where every tail q_j is 0 anyway
    dz = q * (g_r - loss)[:, None]
    dz.scatter_(1, ids, torch.where(q_k > 0, q_k * (g_k - loss[:, None]), torch.zeros_like(q_k)))
    return loss, dz
```

`lq_k` and `lq_r` are the student's log-mass on the teacher's 32 ids and on the tail; `t_lp` and `t_tail` the teacher's. `head + tail` is $\sum_i q_i(\log q_i - \log p_i)$ over 33 classes, the reverse KL, with `torch.where` taking the ${0 \log 0 = 0}$ limit. The gradient is hand-written, $q_j(g_{c(j)} - L)$ per logit: filled with the tail ratio for the whole vocabulary, then overwritten on the 32 teacher ids by `scatter_`, which avoids a vocabulary-sized autograd graph. Reverse KL is mode-seeking: on the student's own trajectories it prunes idiosyncratic continuations rather than spreading mass over the teacher's tail. The authors flag that 20.6% of the supervised tokens come from evaluation-derived pools.

#### Serving on four L4s

![Token budgets and throughput for the Fields Model solver on 4x L4: wrap-up at 200k and stop at 232k, extended to 268k and 300k for the first solver, refiner 100k; DFlash lifts decode from 1,330 to 2,343 tok/s at 128 sessions](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-22.webp)

**Layout.** One SGLang server spans four GPUs. Attention runs as two data-parallel pairs (DP2 x TP2), each with 64 sessions and a host-memory pool of 5,127,616 KV tokens stored as NVFP4 (about 10.3M total); GPUs keep a hot window of 13,568 tokens per request plus the sparse-attention index. Experts are split 80 per GPU. Collectives go through pinned host memory with FP8 payloads, because NCCL peer-to-peer on Kaggle was 6 to 15x slower, and on a rented pod "the driver reported peer access while a GPU-to-GPU read returned all 262,144 test values wrong".

| L4 x4 change (Table 11) | Measured effect |
| --- | --- |
| GPU-side consistency check (was a `.cpu()` sync) | idle 29.5 → 1.9 ms per round, +13% tok/s |
| DFlash K=4 vs none, 16 / 32 / 64 sessions | 407 → 828 (2.04x); 659 → 1,279 (1.94x); 971 → 1,852 (1.91x) |
| DFlash K=4 vs none, 96 / 128 sessions (context 8 to 13k) | 1,241 → 2,107 (1.70x); 1,330 → 2,343 (1.76x) |
| Sparse-attention index on one GPU per pair | 396 → 198 bytes per token per GPU; hot blocks 2,304 → 3,392; decode +2.0% |
| Checkpoint pre-read | weight load 939 to 2,062 s → 30.7 s |

Source: Table 11 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf).

**Reading it.** The largest single fix was a host sync, not a kernel. Speculation still gives 1.76x at 128 sessions, but 71 to 77% of each 139 ms cycle is target verification (MoE 32.6 ms, dense 27.9, communication 21.5, recurrent-state replay 12.7, drafter 15.1), hence the report's heading "acceptance is not throughput". The 8-layer DFlash drafter (K = 4 at T 0.7, 16k vocabulary covering 99.91% of emitted tokens) accepts **2.902 drafts per cycle**; the writeup's "around 3.1" includes the bonus token. K = 5 accepted 10.8% more per cycle but made each cycle 16% longer (decode −5.5%), and greedy drafting lost 6.3% acceptance; an offline +2.3% in expected acceptance became only +0.5 to 1% throughput.

**Throughput and tokens per task.** One full run generated 46.06M tokens in 617 minutes: **1,244 tok/s end to end** by my arithmetic, about 9.7 per session, and about **192k tokens per task** over 240 hidden tasks. An early build at a median 618 tok/s left 85 of 240 tasks unstarted.

**The episode proxy.** Each episode talks to the server through its own proxy, which makes budgets exact. From [model_proxy.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/model_proxy.py#L612-L620) (MIT-0):

```python
                    return
                # after the refusals above: a refused request never reaches the model
                reattached = proxy.reattach.apply(req) if proxy.reattach is not None else None
                asked = req.get("max_output_tokens")
                #: the proxy set (or lowered) the cap itself: only such requests get shrunk and resent when the server
                #: finds the cap too large
                capped = left < proxy.server_context and (asked is None or int(asked) > left)
                if left < proxy.server_context:
                    req["max_output_tokens"] = left if asked is None else min(int(asked), left)
```

`left` is the episode's remaining budget. If Codex asked for no cap or more than is left, the proxy writes what is left and records (`capped`) that it did, so only requests it modified get shrunk and resent if the server rejects the cap. Image re-attachment runs just above, only when enabled (x39). "Budgets are exact rather than enforced by killing a process after an overrun; a single response at ... xhigh can exceed 57k tokens." Below 64 remaining tokens the budget counts as exhausted, since the server reserves two tokens and otherwise returns empty completions Codex resends forever.

**Compaction and the thinking cap.** Codex patch 0003 makes compaction reuse the tool schema (before it, every compaction re-prefilled the whole history); 0006 drops stacked reminders (84 of 87 compactions had kept 1 to 4 copies); 0007 truncates tool output by real token count (bytes/4 had admitted about 10k tokens of hex grid instead of 2.5k); 0008 (x39) stops compaction firing near 92k instead of 100k. The x39 thinking cap (49,152 tokens) closes open reasoning with "exactly the template's own closing bytes" so one response cannot outgrow what compaction can hold; a 1,024-token stress test forced 1,236 closes with 0 cache mismatches. Among four silent server mismatches: Codex sends no sampling parameters, so deployment runs at the Responses default T 0.7, and SGLang dropped images inside tool outputs ("image viewing never worked until patched"). The fork also records the exact token ids, top-32 log-probabilities and routing sampled (Table 12: "text transcripts are not trajectories"), which feeds distillation and RL and raised next-turn cache hits from 62.5% to 99.7%.

#### The RL attempt

Table 13 lists nineteen ARC-AGI-2 runs in date order; condensed (some rows merged):

| Run (2026) | Setup | Result |
| --- | --- | --- |
| toy, rounds and streaming (Oct 7 to 8) | unpruned FP8, LoRA r8, 467 easy training tasks, 8k budget | streaming mean +5.9 held-out (up to +10.2, z = 7.2): it learns |
| hard269 (Oct 10) | 936 training tasks, 32k budget | held-out 89.5 → 87.9: −1.56 [−4.30, +1.17] |
| eval120 (Oct 10) | the 120 public eval tasks, 32k | reward 44.2 → 43.3; budget exhaustion 63% → 65% |
| INT3 toy (Oct 11) | streaming toy on INT3 | lr 10⁻⁴ +3.1, unstable; lr 5x10⁻⁵ at T 1.0 loops in 52% of sessions by @30 |
| eval28 (Oct 15) | 28 mid-difficulty tasks, 64k | reward +0.7 ± 3.0; weights moved 0.04% |
| overfit10 (Oct 15 to 16) | 10 tasks, lr 2x10⁻⁴ | trained 49.7 → 71.9; 90 unseen −10.2 at 64k, −6.0 at 128k |
| train60 (Oct 17 to 18) | 60 tasks + efficiency term | flat or worse; −7.2 on 51 held-out tasks |
| clean15 (Oct 24 to 26) | distilled INT3, MIS objective, 150k | +0.4 ± 2.0; lr 5x10⁻⁴ collapses (reward 49 to 54 → 29) |
| tool-use (Oct 28) | 488 synthetic hard tasks, tool and efficiency rewards | +7.4 at 44k then collapse; 110k: −3.8 ± 3.2 |
| **r4 (Oct 29), shipped @30** | 90 tasks, 1/0 reward, 40k output, 64k context, 576 episodes/step | training conditions +4.2 ± 1.7; at 200k −2.5 ± 2.6, 20 to 25% fewer tokens; @35 −6.7 |
| r4, deployed solver (Nov 1) | 513 tasks outside the pool, 4 runs | pass@1 −2.2 / −2.2 / −3.8 (± 1.1) at @20/25/30; pass@2 +0.1 / +0.4 / −0.9; output −9 to −13% |
| direct-update runs (Oct 29 to Nov 1) | 372 projections, hard and half-budget pools | up to −13.3 at deployment budget; r5half@10 +0.4 with 15% fewer tokens |
| schedule simulation (Nov 1) | full Kaggle schedule, 240 tasks | base 94.7 / 93.3; r4@30 95.0 / 93.5 / 93.4; r5half@10 vs r4@30 −0.4 [−2.0, +1.4] |

Source: Table 13 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf).

The objective ("MIS") is group-relative without variance normalisation, with a masked importance weight and no KL penalty:

$$A_i = R_i - \bar R_g,\qquad w_{it} = \rho_{it}\,\mathbf{1}[0.2 \le \rho_{it} \le 5],\qquad \mathcal{L} = -\frac{1}{G}\sum_g \frac{1}{N_g}\sum_{i\in g}\sum_{t\in i} A_i\,\mathrm{sg}(w_{it})\,\ell_{it}$$

LoRA rank 8 on 372 modules, AdamW with $\epsilon = 10^{-12}$ (at ${10^{-8}}$ it scaled the effective learning rate by 0.58 to 0.74x), routing replay on (without it only 44.9% of positions picked the same top-10 experts in trainer and server).

**Reading it.** "The toy learned; the 32k runs did not." Learning training tasks made unseen tasks worse: in overfit10 the loss sat in 27 tasks whose budget exhaustion rose (−33 points there, −0.4 on the other 63). Efficiency terms failed for a dose reason, too few mixed-outcome groups per step (0.41 against 1.64 in overfit10), and instability was the default: "the the the" loops appeared 2 to 3 steps after the train-rollout KL left its floor. The schedule simulation is the quiet punchline: base, r4@30 and r5half@10 all land at 93 to 95, so no RL variant moved the full pipeline. r4@30 cut output 9 to 13% and turned budget exhaustion into "finished but wrong". It shipped anyway because its shorter episodes made it "the only one of the three with which the late refinement stages had time to start": RL here is a throughput lever, not a reasoning lever.

#### Retracted conclusions

A section most reports do not have (Table 16, all rows):

| Original claim | Actual cause |
| --- | --- |
| 4-bit weights cost 10 to 15 points (RTX 4090) | a speculative-decoding state flag stopped long chains finishing (finish rate 12.6% → 41.9% without it); mechanism unresolved |
| PLE row pruning costs 12 points | the null control (identity rewrite) cut MTP acceptance 2.71 → 1.10; all scores withdrawn |
| Dense attention costs 27 points (75.0 → 47.9) | token count read as `len(BatchEncoding)` = 2; at equal 64k context 55.9 vs 52.0, within noise |
| MoE is 4% of decode time | analyzer filed grouped-expert kernels under "other"; true share about 50% |
| Indexer patches give 1.54 to 1.61x and 1.20x | microbenchmark shrank the page table; production 1.25 to 1.57x, second patch a regression, reverted |
| Checkpoint prefetch removes cold-start load | only the prefetch was timed; load still 985 s |
| Re-tokenization divergences grow with RL | the counter was cumulative per server instance |

Source: Table 16 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf).

**Reading it.** "In every case the first number was real and its attribution was wrong"; the common fix was "a control that should have shown nothing". Three of the seven would have steered the model surgery (4-bit weights, PLE pruning, dense attention), and each looked like a large, clean effect. The lesson for any team running fast agent-driven experiments: a big effect from a change that should be neutral is a bug report, and an identity-rewrite control is the cheapest test there is. This table is the best argument for trusting the rest of the report.

#### Compute, evolution and what is not stated

**Compute.** Two 8x B200 nodes plus an RTX PRO 6000 for rehearsals, over two months: trajectory collection about 19 h, drafter 31.2 h, r4 RL about 17.6 h on six B200s, failure analysis USD 163.62 of LLM calls. **Total GPU-hours and cost are not stated.**

| Milestone | Public |
| --- | --- |
| Agentic harness on Qwen3.6 | 48.89 |
| First Flash-Next (throughput-limited) → host-memory collectives on L4 | 55.28 → 77.22 |
| Codex, two independent solvers + refiner | 82.64 |
| Idle timeout 300 s → 9 h, same configuration | 78.47 → 84.31 |
| Distilled model + agent-trace drafter | 84.72 |
| Selected: 57747104 / 57848658 | 87.22 / 85.97 |
| Private leaderboard | 91.25 (1st) |

Source: Section 6.4, Table 2 and Appendix A.1 of the [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf).

**Not stated:** which selection scored 91.25, total compute, private-set tokens per task (192k is my recomputation from one public run), the QAD optimizer settings. The authors' own limits: single public runs, confounded submissions, MDEs of 4.1 to 8.4 points, possible pretraining exposure, and no evaluation on ARC-AGI-1 or non-ARC tasks.

#### Assessment, and why it beat Tufa

**Where the points come from.** The backbone (88.61 against 71.25 for the next open model); fitting it without breaking it (PLE kept, 320 experts, INT3, self-distillation +3.4 pass@1); the second independent solver (+6.11 paired, 5.0 to 8.5 in every rehearsal); the refiner (+2.92, confirmed at +4.58); and enough throughput for the pipeline to finish. Everything else is inside run noise and was kept, when kept, for cost. "No silver bullets" is what the ablations show.

**Fragility.** High at the infrastructure layer (one timeout moved 6 points, one resend 2.5, five runs span 84.31 to 87.22), low at the method layer: independent sampling plus an execution-checked refiner degrades gracefully, with a valid file at every second and a deterministic fallback.

**Transfer.** Two independent solvers plus a refiner transfers to any agentic task with a cheap verifier (code with tests, data transforms, proofs): independence beats sequential critique, and a reviewer is worse than a second solver. The exact-budget proxy and censored-deadline admission transfer to any batch agent system on a fixed clock; frequency-aware pruning plus frozen-code self-distillation is a reusable recipe for fitting a big MoE onto small GPUs.

**Against Tufa Labs.** Same backbone, same four L4s; Tufa led the public board by 0.84, Fields the private one by 1.25.

| | Fields Model (91.25) | Tufa Labs (90.00) |
| --- | --- | --- |
| Experts, precision | gEAN 320, INT3 W3A8, self-distilled | REAP 307, NVFP4 W4A16 |
| Serving | SGLang, DP2 x TP2 + EP4, 128 sessions | vLLM, PP2 x TP2, 64 slots |
| Throughput | about 1,244 tok/s (one run) | about 1,000 as submitted, about 900 over 12 h |
| Tokens per task | about 192k (recomputed) | 57,936 mean in one 12-h run |
| Diversity lever | independent solvers + refiner: +6.11, +2.92/+4.58 | up to 10 takes + vote: takes 3 to 10 at −0.2 ± 1.3 |

Two readings of the gap are defensible, neither proven. *Structured diversity*: Fields spent extra tokens on an independent second reading and an execution-capable judge, with paired gains behind both, while Tufa's lever, more takes, measured at zero. *Raw budget*: Fields ran twice the concurrency at 25 to 40% higher throughput and spent about three times the tokens per task. Both teams' run-to-run spread exceeds the gap. What the evidence supports: with the same model, independent sampling plus a refiner that reads both workspaces is the best-measured way to turn extra tokens into ARC-AGI-2 points, and a serving stack that doubles concurrency is what makes it affordable in 12 hours.

### Rank 2: Tufa Labs (90.00)

![Tufa Labs' ablation forest plot: text-only input cost 6.2 points and pruning context to half cost 4.7, while file tools, the check function and the audit turn were within noise of the submitted configuration](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-4.webp)

Tufa's title is the season's thesis: "General approaches now beat domain-specific tricks." Advice: "get out of the model's way"; recipe: "a powerful base model, and lots and lots of tokens." Tufa published more measurement than any other team, and most of it says the features engineers like to add did not matter.

**Sources.** [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks) · [supplementary site](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) · [code, MIT-0](https://github.com/Tufalabs/arc-prize-2026) · [vLLM fork, Apache-2.0](https://github.com/Tufalabs/arc-prize-2026-vllm) · [final notebook](https://www.kaggle.com/code/jeroencottaar/tufa-labs-arc2-final-solution). Note: [Tufalabs/duck-harness](https://github.com/Tufalabs/duck-harness) is the **ARC-AGI-3 Milestone-1** Duck; the ARC-AGI-2 duck (with `check(fn)`, the audit turn and compaction) is `arc2/packages/duck` in the main repo.

#### Pipeline: one task, end to end

Each attempt at a task is a **take** (a pass). A take opens a persistent Python kernel holding `train_in[i]`, `train_out[i]` and `test_in[i]` as read-only int8 arrays. The model sees the grids as images only, at scale 4, no gridlines, no colour legend. Tools: `python` (90 s per call, output capped at 2,425 tokens), `show(grid)`, file tools, and an optional `check(fn)`.

"There is no submit tool and no terminal move: the take ends when the model stops asking for tools, and whatever stands is the answer." After every Python call the harness reads `test_out` back and submits it, so the standing answer is always current when the clock cuts a run off. The model never sees a score: that "is an oracle it could iterate against."

A typical solve is short: task 7b5033c1 took "seven Python calls and about 9k generated tokens" (inspect, write `candidate.py`, `check(candidate.fn)`, apply to `test_in`). Then comes the **audit turn**: once per take, when the model would stop, the harness re-sends the puzzle, the answer slots and the model's last reply with four questions: what supports the rule, what is new in the test input, your answer (likeliest reading in slot 0, the strongest alternative in slot 1), and confidence 0 to 100 in `\boxed{}`. On aa4ec2a5 the audit enumerated eight connectivity variants, all giving the same output, and answered `\boxed{95}`, correctly. Hard tasks are long: 20270e3b took 152k tokens and three compactions.

**Sampling, as submitted.** `xhigh` effort, temperature 0.8, top-p 1.0, top-k 194, no presence or repetition penalty, up to 10 takes, 64 concurrent slots, no per-game token budget. (Tufa's ARC-AGI-2 code calls each task a "game", a holdover from its ARC-AGI-3 stack; "game" below means one ARC-AGI-2 task.)

#### Compaction: summarize the live request

![Compaction in the 73,728-token window: history fills to the 48,640-token prompt budget, then is rebuilt from the task, a summary of about 4,608 tokens, the newest tool round and candidate.py, while the kernel and files survive](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-25.webp)

The prompt budget is window minus reply cap minus a margin: 73,728 - 24,576 - 512 = 48,640 tokens of prompt. When history reaches it, the duck asks the model for a summary with a target of window // 16 = 4,608 tokens (allowed to run to twice that). The summary holds hypotheses with check tallies, the best function's source, observations with exact coordinates, open doubts and the next step. The rebuilt history is the task prompt, the summary, the newest tool round without its reasoning, a list of files and Python objects, and `candidate.py` if under 16,000 characters. The kernel and files survive every compaction.

Two details keep it cheap. The summary request is the **live request plus one instruction**, so its prefill is a cache hit. And it is written without thinking by injecting `"\n</think>\n\n"` after the generation prompt (`_SUMMARY_THINK_CLOSE` in [agent.py](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/src/duck/agent.py)), because the template's `enable_thinking=False` "would also drop the effort line that opens the system block, and with it the cached prefix."

The measured alternative, "prune to half" (drop the oldest rounds to about 24,000 tokens), lost 11.4 sweep points in sweep 6 and 4.7 points in the final ablation; it keeps pace for about four hours, while easy tasks finish without compacting, then falls behind.

#### Pass allocation and the vote

![How Tufa spends up to 10 passes per task: queue categories separated by a billion-token handicap, then a four-pass vote in which two grids tie on first votes and the second-vote count decides](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-26.webp)

Which game gets the next free slot is decided by a category computed from its finished takes' answers, in [multi_take.py](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/platypus/src/platypus/multi_take.py#L605-L627) (MIT-0; the docstring's dashes rendered as parentheses):

```python
CATEGORY_HANDICAP_TOKENS = 1_000_000_000


def category(ended: Sequence[TakeAnswer | None], n_questions: int) -> int:
    """Where a game queues for its next take, from the answers its ended takes
    stood on (``None``: a take that ended without one); lower plays first.

    0 and 1 are its first and second takes. After those, every test output
    needs a grid 1 two takes produced first (2 until it has one), and then
    one three takes did, or the first two takes agreeing on it there (3 until
    it has). A game past both queues a category a take, 4 for its third take.
    """
    played = len(ended)
    if played < 2:
        return played
    firsts = [[_first_grid(answer, question) for answer in ended] for question in range(n_questions)]
    most = [max(Counter(grid for grid in grids if grid is not None).values(), default=0) for grids in firsts]
    if min(most, default=0) < 2:
        return 2
    agreed = [grids[0] is not None and grids[0] == grids[1] for grids in firsts]
    if any(votes < 3 and not pair for votes, pair in zip(most, agreed, strict=True)):
        return 3
    return 2 + played
```

- `played < 2` returns 0 or 1: all first takes, then all second takes, before anything else.
- `most` is, per test output, the largest bloc of takes agreeing on a first grid. Any output without a two-take bloc makes the game category 2: unconverged.
- Category 3 wants a three-take bloc, unless takes 1 and 2 agreed (`agreed`). `min` and `any` require every output of a multi-test task to be settled.
- Past that, `2 + played`: one category per extra take.

The slot key is `rank * CATEGORY_HANDICAP_TOKENS` plus generated tokens plus 150,000 per earlier take: categories are strict, and cheap games play first within one. Nothing preempts a running take. Per the writeup, in 12-hour simulations 5% of tasks finished zero takes, 32% one and 60% two.

With two takes, attempt 1 is take 1's first grid and attempt 2 is the first of (take 2's first grid, take 1's second, take 2's second) that differs. The two takes' first grids were identical 62.5% of the time in sweeps 5 to 7. With three or more takes, the vote ([L699-L727](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/platypus/src/platypus/multi_take.py#L699-L727)):

```python
    for question_index, question in enumerate(questions):
        tally: dict[Grid, _Tally] = {}
        first_take_order: dict[Grid, int] = {}
        for take_index, answer in answers:
            confidence = -1 if confidences is None else confidences.get(take_index, -1)
            # A take votes once for a grid, however many of its slots hold it.
            named: dict[Grid, str] = {}
            for grid, source in answer.grids(question_index, take_index):
                named.setdefault(grid, source)
            for position, (grid, source) in enumerate(list(named.items())[:2]):
                if take_index == 0:
                    first_take_order[grid] = position
                entry = tally.setdefault(grid, _Tally(first=0, second=0, source=source))
                if position == 0:
                    entry.first += 1
                    entry.first_confidence = max(entry.first_confidence, confidence)
                else:
                    entry.second += 1
                    entry.second_confidence = max(entry.second_confidence, confidence)
        ranked = sorted(
            tally.items(),
            key=lambda item: (
                -item[1].first,
                -item[1].second,
                -item[1].confidence,
                first_take_order.get(item[0], 2),
                _tiebreak(item[0]),
            ),
        )
```

- `named` deduplicates within a take: the same grid in both slots votes once, in its first position.
- Each grid counts first-position and second-position votes separately, plus the best audit confidence behind it (a take without one counts -1).
- The sort is lexicographic: first votes, second votes, confidence, take 1's order, then `_tiebreak`, an 8-byte blake2b hash for determinism. Confidence is a third-level tie-break, never a weight, which matches what the team measured about it (below).

#### The experimental method

Tufa ignored the 120-task public board (2 to 3 points of run-to-run noise) and ran randomized sweeps on B200s against a **simulated 12-hour 4xL4 clock**, fitted on a real Kaggle run and 4xL4 traffic replays, so a B200 run stops where the L4s would have. Each arm draws every knob at random; all knobs are fitted jointly by OLS with robust (HC3) standard errors and Benjamini-Hochberg q-values (LASSO in earlier sweeps). Calibration: a sweep point is worth about 0.33 of a Kaggle point, 1% of throughput about +0.086.

**The final combined ablation** (4 to 5 November): 45 usable runs of 240 games each (120 eval tasks, 47 hard training tasks, 73 hard repeats), read at 12 simulated hours. One OLS on all seven parameters: 35 residual df, R² 0.86, 95% CI = ±2.03 SE.

| Parameter | Submitted | Alternative | Δ score at 12 h (95% CI) | Runs (submitted / alternative) |
|---|---|---|---|---|
| Passes per task | up to 10 | up to 2 | -0.2 ± 1.3 | 21 / 24 |
| Grids per pass ¹ | two, the second optional | one | -3.2 ± 1.4 | 6 / 21 |
| File tools | on | off | +1.6 ± 1.2 | 21 / 24 |
| The check function | optional | off | +1.2 ± 1.8 | 18 / 9 |
| | | mandatory | -2.6 ± 1.4 | 18 / 18 |
| How the grids are shown | images | images and text | -2.6 ± 1.5 | 13 / 13 |
| | | text | -6.2 ± 1.6 | 13 / 19 |
| At the context limit | summary | prune to half | -4.7 ± 1.4 | 21 / 24 |
| Audit turn ¹ | on | off | +0.7 ± 1.4 | 14 / 13 |

¹ Read on the 27 runs where the check is optional or off. Source: [Tufa ARC2 ablations](https://tufalabs.github.io/arc-writeups/supplementary/arc2_ablations/arc2_ablations.html).

Reading the effects against their standard errors (half-width / 2.03): text-only grids sit about 8 SE below the submitted setting, pruning about 7 SE, one grid per pass about 4.6, mandatory check about 3.8, images plus text about 3.5. **File tools off is +1.6 at about 2.7 SE, an interval just clear of zero**: the team's own reading is "the file tools cost a little", so the submitted build carried a feature that its final ablation says it should have dropped. Check off (1.3 SE), audit off (1.0 SE) and two passes instead of ten (0.3 SE) are genuinely indistinguishable. The fit puts the all-submitted configuration at about 89; the 45 runs averaged 81.2 at 12 hours (SD 4.2, range 71.3 to 90.0) and were still gaining 0.76 points per hour at the deadline.

The team's caveats: the one-grid row rests on 6 runs ("read this row with more caution than its interval suggests"); the passes row measures passes 3 to 10, not the second pass; the clock was not refitted for the final throughput stack. The reading that survives: **what the model sees and how much of its own reasoning it keeps** carry the effects; every tool the team added is a wash or a small loss.

**Sweeps 4 to 9: how the defaults got there.** The final table is the end of a long series documented in [evidence.md](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/evidence.md). Sweep 4 (100 arms, 26 knobs) found one knob clearing the BH screen, `reasoning_effort=xhigh` +3.23 ± 1.04, against a single-arm SE of about 4.3 points. Sweeps 5 to 7 (514 read arms on the 105 hard tasks) changed these defaults (selected rows, sweep points):

| default | reading | sweep |
|---|---|---|
| `presence_penalty` 1.5 → 0.0 | -10.7 over 0 to 1.45 (p = 0.003, q = 0.022), monotone, no token saving; the shipped end was the worst | 5 |
| `reasoning_effort` xhigh (confirmed) | medium -11.4 (q = 0.001), -8.0 at an equal spend for 8% fewer tokens | 5 |
| `repetition_penalty` 1.0 (confirmed) | -23.6 over 1.0 to 1.15 (p = 3e-12): it counts prompt tokens and bites as the context grows | 5 |
| `check_mode` enabled (confirmed) | mandatory -7.4 (q = 0.027), then -6.8 (p = 8e-11): reach, not accuracy; -0.3 at an equal spend | 5, 6 |
| `images` on (confirmed) | off -4.0 (q = 0.042); every picture mode +4.5 to +5.0 over off, the three not separated | 6 |
| `image_gridlines` on → off | +1.6 (p = 0.001); +2.8 in sweep 6 (q = 0.093) | 6, 7 |

Source: [evidence.md](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/evidence.md). Divide by three for Kaggle points.

Three are counter-intuitive. Presence penalty 1.5, the upstream advice against rumination, was the worst value on its axis. Repetition penalty is catastrophic for agents because it counts the prompt, which grows every turn. Mandatory `check` loses through **reach**, not accuracy: at equal spend it is -0.3, so the loss is games that ran out of budget. Sweeps 8 and 9 (524 read arms) then added the audit turn: +2.99 Kaggle points on one take for 20.8k more tokens (56.7k to 77.5k), +2.01 on two takes, and only +0.58 (se 0.04) when added to two takes in the 12-hour simulation. They also moved temperature from 0.6 to 0.8 (-9.5 and worse above 1.0).

Note the **sign flip on file tools**: sweep 9, scored on a per-token objective, read them +1.27 (p below 0.001) for 8.7k more tokens; the final 12-hour ablation read them as a 1.6-point loss. A feature whose sign depends on the objective is a feature to remove.

**The reasoning register A/B (27B).** Serving "We need solve" as the first response's opening token ids, and "We need" on every later call, put the 27B into a terse, telegraphic register:

| arm | score at a matched budget | at its own endpoint | tokens/game |
|---|---|---|---|
| control (no injection) | 36.25 ± 2.22 | 43.33 | 45,352 |
| injected | 51.67 ± 1.25 | 51.67 | 40,547 |

Source: [evidence.md](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/evidence.md).

That is +15.4 points at a common budget of 40,547 tokens per game. "Asking does not work": requesting the register in the prompt moved 0 of 100 lanes, serving it as the model's own opening 100 of 100. The submitted Flash-Next build serves no opening; the gain was the 27B's.

**Per-game cap rescoring.** Should a runaway game be cut off? Tufa rescored a real 12-hour Kaggle run (240 games) under each cap ([source](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/ullm/flash_optimization_arc2.md)):

![Rescoring a real 12-hour Kaggle run under per-game token caps from 40k to 200k: every cap lost score, from 19.86 points at 40k to 1.04 at 200k](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-23.webp)

| cap | mean score | against no cap | tokens | freed | games cut |
|---|---|---|---|---|---|
| 40k | 56.81 | -19.86 | 6.53 M | 53% | 88 |
| 80k | 68.33 | -8.33 | 9.03 M | 35% | 43 |
| 130k | 72.92 | -3.75 | 10.71 M | 23% | 27 |
| 160k | 74.38 | -2.29 | 11.40 M | 18% | 21 |
| 200k | 75.62 | -1.04 | 12.13 M | 13% | 16 |
| none | 76.67 | n/a | 13.90 M | n/a | n/a |

Mean game 57,936 tokens, median 24,722. Even the loosest cap, 200k, cuts only 16 games and frees 13% of tokens, yet costs a point, because some of those 16 long games would have ended right. "34% of all tokens were spent after the game's best score was reached, and 42 games (28% of tokens) never scored at all", yet every cap lost score: the waste cannot be identified in advance. One game, 8b7bacbf, was right at 92.5k tokens, overwritten wrong twice, and right again at 294.2k: "The harness keeps what the model last wrote, not the best it ever wrote." That run's queue drained after about 6.5 hours and the engine idled: spare hours belong to more takes, not to caps.

**Harness comparison.** The same e307 model on the 120 eval puzzles (167 test outputs) under three harnesses:

| Harness / configuration | Output-weighted score | Puzzle mean | Allowance and repeats |
|---|---|---|---|
| Duck | 90.2% | 90.5% | 1M tokens/task, up to 12 h; 10 passes |
| Qwen Code | 76.6% | 76.9% | 90K mean recorded tokens/puzzle; 270K per-puzzle ceiling; 1 seed |
| ARC Prize (adapted), 32K reply | 12.0% | 13.3% | 90K mean recorded tokens/puzzle; 1 seed |
| ARC Prize (adapted), same run at full length | 15.6% | 18.3% | 45 min/puzzle, ending at 123K mean recorded tokens/puzzle; 1 seed |

Source: [harness comparisons](https://tufalabs.github.io/arc-writeups/supplementary/harness_comparisons/harness_comparisons.html).

The duck row has far more budget, so the fair reading is the team's matched-token one: at 82K tokens per attempt Qwen Code trails by 17.8 points (72.5% against 90.2%), single seeds on both sides, so well outside the 2 to 3 points of run noise. The adapted ARC Prize harness, a plain chat loop without a kernel, barely registers. "Get out of the model's way" does not mean "any harness will do": the REPL-plus-images-plus-summary shape is worth most of 18 points, while the features inside it are each worth about zero.

#### The check function, in code

[kernel_code.py](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/src/duck/kernel_code.py#L237-L272) (MIT-0; the `entry` dict initialisation and the failure report at the end are elided):

```python
        if checked:
            raise RuntimeError("check() may be called only once per Python tool call.")
        checked = True
        pairs = []
        got_by_index = {}
        for index, (candidate_input, expected) in enumerate(zip(_inputs, _outputs)):
            # ... entry = dict(index=index, ok=False, error=None, ...)
            try:
                got = _checked_grid(
                    fn(candidate_input.copy()),
                    "fn(train_in[%d])" % index,
                    max_side,
                    n_colors,
                )
            except Exception as exc:
                entry["error"] = "%s: %s" % (exc.__class__.__name__, exc)
                pairs.append(PairCheck(**entry))
                continue
            got_by_index[index] = got
            entry["got_shape"] = tuple(int(v) for v in got.shape)
            if got.shape != expected.shape:
                pairs.append(PairCheck(**entry))
                continue
            mismatches = _np.argwhere(got != expected)
            entry["mismatch_count"] = int(len(mismatches))
            entry["first_mismatches"] = [
                (int(row), int(col), int(expected[row, col]), int(got[row, col]))
                for row, col in mismatches[:5]
            ]
```

- One check per Python call: "It is the final validation for that call, not a search loop." The model cannot brute-force variants against the train pairs.
- `_inputs`/`_outputs` are private read-only int8 snapshots and `fn` gets a copy, so a buggy candidate cannot corrupt the task. `_checked_grid` enforces 2-D, at most 30x30, values 0 to 9; exceptions become a per-pair error string.
- The report is diagnostic, not a bit: shapes, mismatch count, the first five `(row, col, expected, got)` cells. Failed pairs' full outputs go out as digit rows plus an image in a separate message, outside the output cap.

The ablations put a price on all this care: optional `check` is +1.2 ± 1.8 over no `check` at all. In a REPL the model already diffs against `train_out` with numpy itself.

#### Model and serving

![The REAP checkpoint ladder on one B200: the unpruned 512-expert model scored lowest at 61.94 per run, e358 and e307 tied near 73 and 72, and e256 fell to 65.76](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-24.webp)

Untrained Qwen3.8-Flash-Next (48 layers, 512 routed experts per layer, top-10 plus a shared expert). Routed experts stay NVFP4, run W4A16 on Marlin ("no noticeable degradation"); KV cache FP8, recurrent state bf16, the 47.7 GiB per-layer-embedding table in host memory. Per the writeup, INT4 KV was a "drop in quality too high" for ARC-AGI-2 (it shipped on ARC-AGI-3).

**REAP pruning to 307 experts.** The unpruned model played 334 games (120 eval plus 47 hard training tasks, two takes each); every game was replayed through the model with images, recording each expert's mean gate times output norm, and the top 307 per layer were kept. The ladder:

| checkpoint | weights on one B200 | per-run mean | pass@2 per output | tokens a run | paired vs e307 over 120 tasks |
|---|---|---|---|---|---|
| unpruned (512), 120 slots | 74.33 GiB | 61.94 | 73.65 | 31.4k | e307 better on 38, worse on 10; p = 0.0004 |
| e358 (70%) | 55.38 | 73.68 | 83.83 | 44.4k | e358 better on 24, worse on 20; p = 0.60 |
| **e307 (60%)** | 48.98 | 72.29 | 81.44 | 42.7k | n/a |
| e256 (50%) | 42.70 | 65.76 | 77.84 | 35.9k | e307 better on 30, worse on 15; p = 0.03 |

Source: [flash_optimization_arc2.md](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/ullm/flash_optimization_arc2.md) (pool and throughput columns omitted).

The surprise is the top row: the unpruned model is **worse**, by 10 points per run, at p = 0.0004. "The unpruned checkpoint plays shorter games and submits wrong more often": it spends 31.4k tokens a run against 42.7k. e358 and e307 tie; e307 won on memory. For scale, e307 scored 72.29 per run against the 27B's 51.67.

**The vLLM fork.** Upstream v0.29.0 plus one commit. Pipeline 2 by tensor 2 over four L4s (2x2 "generated about 20% more than four stages"), 512-token steps, 64 slots, and a 45 GiB host KV tier where queued or tool-executing sequences park their KV: "the GPU pool served only 2.5 to 16% of prompt tokens and the host tier 86 to 90% of the rest. Without a tier ... about 20 times slower." A scheduler patch stops parked threads from being "evicted, then re-prefilled whole contexts" when the step budget is spent. The largest single win was an environment variable: `CUDA_DEVICE_MAX_CONNECTIONS=32` unblocked the shared-expert branch from an NCCL receive (+14.5%).

**MTP drafter.** Fine-tuned on the team's own play (34.3M tokens, about 95 minutes on 8 B200s): accepted tokens per four drafts 2.09 to 2.36 (+12.8%).

**Throughput.** On one recorded ARC2 workload: 536 tokens per second in late September before speculative decoding, 803 with drafting and pipeline fixes, "about 1,000 as submitted". The writeup's "about 900 tok/s" is the 12-hour average; different bases.

#### Evolution

Tufa's own submission history (public leaderboard):

| Submission | Model and configuration | Public | Interpretation |
|---|---|---|---|
| 56212012 | Base Qwen3.8-27B | 48.6% | Best of three matched baselines (45.0, 43.8 on repeats) |
| 56259162 | Further-trained 27B LoRA; per-game cap removed; malformed outputs accepted | 58.3% | Stronger checkpoint, with inference changes |
| 56273663 | First Flash-Next submission | 71.1% | New base model beats both trained 27Bs |
| 57121439 | Flash-Next + merged GRPO LoRA | 85.3% | Inside the 81.8 to 88.1% of untrained Flash-Next, 7 to 18 October |
| 57245657 | Flash-Next e307 + GRPO LoRA (iteration 5) | 84.3% | Same range |

Source: [Tufa RL training](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html).

Final: 88.06 public (rank 1), 90.00 private (rank 2). On a fixed model the September defaults moved a Kaggle-like B200 run from 84.7 to 91.6.

#### What failed

- **RL, their main investment.** On the 27B, GRPO (LoRA r16, no KL) moved held-out hard puzzles from 46.3 to 51.9% (p = 0.003) and the leaderboard from 48.61 to 58.33, a 9.72-point gain that includes inference changes; the first untrained Flash-Next run beat it by 12.8. On Flash-Next about 20 runs "either saturated or collapsed"; the best read +2.5 ± 3.0 locally and nothing in simulated Kaggle evals. Replaying from successful versus failed first responses gave 49.8% versus 46.9% success, +2.91 [-2.01, +7.88]. "Different actions from the same state lead to nearly the same chance of winning, which suggests little signal for RL to reward."
- **Telegraphic register** (+15.4 on the 27B at matched budget) could not be served usefully on Flash-Next. (The "about 10 points" figure is ARC-AGI-3's.)
- **Distilling Kimi K3.1 Pro.** Per the writeup the student spent fewer tokens and got more tasks wrong.
- **Confidence.** Spearman 0.56 with win rate across tasks, but within one task it ranks a won game above a lost one only 59% of the time, hence a third-level tie-break.
- **Dead ends with numbers:** intermediate summaries -1.72, FP8 dense GEMMs -3.5, quantization-aware distillation -2.4. A blocked stdout pipe and an allocation failure each killed a 12-hour run.
- **Near misses.** 95% of outputs wrong on both attempts have the right shape, with a median of 14 cells (3.9%) wrong.

**Assessment.** By Tufa's own numbers, the gain decomposes into three layers. The **model** is the bulk: the switch from the RL-trained 27B to untrained Flash-Next was worth 12.8 public points in one submission. The **harness as a whole** is the second layer, about 18 points over a general coding agent at matched tokens. The **defaults** (no penalties, xhigh, temperature 0.8, images, summaries) are the third, worth several Kaggle points collectively and found only because the sweeps were big enough to see 1-point effects; the individual features (file tools, check, audit, passes beyond two) net to roughly zero. Fragility is low in the settings, each tested under simulated deployment rather than on public-board luck, and higher in the clock: the simulator was not refitted for the final throughput stack, and whole 12-hour runs died to infrastructure. Against the winner: Fields spent its extra tokens on structured diversity (two independent solvers plus a refiner, +6.11 and +4.58 in its paired ablations), while Tufa measured its own diversity lever, takes 3 to 10, at -0.2 ± 1.3. That contrast, not the model, is the most plausible reading of the 1.25-point gap, though the gap is inside the 2 to 3 points of run-to-run noise either way. Tufa's lesson transfers almost verbatim to any agent product: build a faithful simulator of the deployment budget, randomize every knob at once, fit jointly, and believe the standard errors over your intuitions.

### Rank 3: I have an overfitting problem (87.22)

![Rank 3's submit gate and slot filling: a candidate that fails the train pairs is refused once, and slots fill first with grids that pass every train pair and three induced-rule checks, then by vote count](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-5.webp)

A solo, training-free entry (nisshokuitsuki on Kaggle) that rose from 10th public (77.22) to 3rd private (87.22, USD 40k) on about USD 150 of rented 4xL4 time and USD 300 of Claude credits.

#### Sources

[Writeup](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/main/WRITEUP.md) · [repo, CC BY 4.0](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2) · [notebook](https://www.kaggle.com/code/nisshokuitsuki/arc-prize-2026-solution?scriptVersionId=365659112) · [Merlin engine](https://github.com/halt95/merlin-engine) · [AZ-Focus card](https://huggingface.co/AxonZeta/Qwen3.8-Flash-Next-AZ-Focus)

#### Pipeline: one task end to end

**Model.** Qwen3.8-Flash-Next (48 layers, 10 of 512 experts per token plus a shared one; every fourth layer sparse attention (QSA), the rest Gated DeltaNet (GDN); a 51B-parameter n-gram table at layer 2) in Intel's W4A16 AutoRound build, REAP-pruned to 448 experts per layer, with a public fine-tune on top, served by Merlin, a vLLM fork, plus 13 patches.

**One trajectory per task** sees all test inputs and has two tools. `arc_python_executor` is a stateful sandbox (numpy, scipy.ndimage, no filesystem or network, 5 s per run, 4,000 printed characters). Any function named `transform`, `solve`, `transformN` or `solveN` is run on every training pair; once it passes all, the test outputs are shown. `arc_submit_answer` takes a function name, a variable or a literal grid per test input.

**Submit gate.** A submission whose function fails a training pair, or that repeats the previous attempt's grids, is refused once; resubmitting identical arguments goes through, and the final turn is accepted at once.

**Induced-rule checks.** Three rules, each kept only if it holds on every training pair: the output uses exactly its input's colours; a same-shape output keeps every background cell of its input; the output has as many non-background cells as its input. Breaking a kept rule demotes an answer.

**Attempts.** 2 per task plus up to 3 extra, 64 concurrent, T 0.7, top-p 0.95, top-k 20, 196,608-token context. Later attempts are told to differ from the previous answer or to restart "from a different hypothesis rather than patching this program". All first attempts run first; later ones go to capped, then unverified, then running, then verified tasks; extras only to tasks with fewer than 2 verified, rule-passing answers. Generation stops at 42,000 s (300 s reserve).

**Slots.** With 3 or more distinct candidates, order by (verified, verified count, votes, earliest attempt), else attempt order; pad with `[[0]]`.

#### Ablations

Source: [WRITEUP.md §6 "Comparison"](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/main/WRITEUP.md#6-comparison), 120 public evaluation tasks.

| Setting | Comparison on the same machine | Public evaluation performance |
| --- | --- | --- |
| Experts per layer | 448 against 512 without AZ-Focus, first attempts | 73.61 against 64.86 |
| AZ-Focus | with against without at 448 experts, first attempts | 75.28 against 73.61 |
| Context | recorded first attempts of an earlier configuration, scored as if cut at 65536 instead of 131072 tokens | 31 to 36 points lower (37.5 to 43.5 of 120 tasks) |
| Temperature | 0.7 against 1.0 at 448 experts with AZ-Focus and first attempts for 105 tasks | 82.70 against 81.90 (standard error 3.75) |

Repeated runs of one version:

| Task set | Version and hardware | Scores |
| --- | --- | --- |
| Public evaluation tasks | final configuration, two seeds, on 4 RTX 6000 Ada GPUs limited to the L4's memory | 89.17 and 83.89 with two attempts; 79.17 and 76.94 with first attempts |
| Public leaderboard | final configuration, submitted 4 times on Kaggle's 4xL4 | 77.22, 78.06, 77.64 and 83.06 |
| Private leaderboard | the same 4 submissions | 87.22, 88.06, 84.31 and 83.89 |

![Rank 3 ablations: pruning 512 to 448 experts adds 8.75 points and AZ-Focus 1.67 on first attempts, while four submissions of the same notebook spread 4.17 points on the private leaderboard](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-27.webp)

**What carries the gain.** Pruning to 448 experts: +8.75 on first attempts, the one large effect. The writeup gives no mechanism; freed memory for KV and concurrency is our inference, not their claim. The context row is the other side of the same coin: long thinking is not optional for this model.

**What is noise.** AZ-Focus (+1.67, one comparison, no interval) and temperature (0.8 against an SE of 3.75). Two seeds of the final configuration read 89.17 and 83.89, and four submissions span 83.89 to 88.06 private: any single-run difference under about 5 points is inside run-to-run spread. Only 77.22/87.22 was the competition submission; the other three ran after the deadline.

**The surprise**, in the author's words: "after 3rd and above 75 is a luck-required fierce battleground." okiek found the opposite temperature preference on the same model (T=0.7 cost them 1.9); both effects sit inside noise.

#### Code

From [`submission.ipynb`](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/submission.ipynb) (cells 22 and 26) and `scripts/`, licence CC BY 4.0.

**The submit gate** (`submit_answer`, cell 22):

```python
            return refuse("; ".join(problems))
        for (index, _, _), entry in zip(named, result["entries"]):
            grids[index] = entry["grid"]
        failing = {name: pairs for name, pairs in result["failing"].items() if pairs}
    if failing and not final and value != pending:
        lines = [f"{name} fails training pair{'s' if len(pairs) > 1 else ''} {', '.join(map(str, pairs))} of "
                 f"{len(task['train'])}." for name, pairs in failing.items()]
        return {**record, "confirm": True}, "\n".join(lines + [
            "To submit it anyway, call arc_submit_answer again with identical arguments; otherwise fix it first."])
    if previous is not None and grids == [normalize_grid(grid) for grid in previous] and not final and value != pending:
        return {**record, "confirm": True}, ("These outputs are the previous attempt's answer, and your final answer must differ "
                                             "from it. To submit it anyway, call arc_submit_answer again with identical "
                                             "arguments; otherwise change it first.")
    sources = ["grid" if kind == "grid" else f"{kind}:{name}" for kind, name in (next(iter(e.items())) for e in entries)]
    return {**record, "grids": grids, "sources": sources, "failing": failing}, None
```

- Lines 1 to 4: named functions' grids fill the answer; `failing` keeps functions with a failing pair.
- Line 5: refuse only if something fails, the turn is not final, and this is not the submission already pending confirmation; resubmitting identical arguments matches `pending` and passes, so the refusal fires once.
- Lines 6 to 9: the message names failing pairs, doubling as debugging feedback.
- Lines 10 to 13: the same refuse-once rule for repeating the previous attempt.
- Lines 14 to 15: record each grid's source, which the scheduler reads as "verified".

A soft gate: a right answer whose function misses one training quirk is never lost, but a careless submit costs a turn of thought.

**The later-attempt scheduler** (`JobQueue.take`, cell 26):

```python
CAPPED, UNVERIFIED, RUNNING, VERIFIED = range(4)  # JobQueue's order of later attempts, by how the first attempt ended

# [excerpt gap: module constant above, JobQueue.take below]
    def take(self) -> dict | None:
        with self.lock:
            if self.first:
                job = self.first.pop(0)
            elif self.later:
                job = min(self.later, key=lambda job: self.rank.get(job["task_id"], RUNNING))
                self.later.remove(job)
            else:
                self.extra = [job for job in self.extra if self.verified_count.get(job["task_id"], 0) < 2]
                if not self.extra:
                    return None
                # an output with no job in flight first, then the one with the fewest verified attempts
                job = min(self.extra, key=lambda job: (self.inflight.get(job["task_id"], 0) > 0, self.verified_count.get(job["task_id"], 0)))
                self.extra.remove(job)
                self.extra_taken += 1
            self.inflight[job["task_id"]] = self.inflight.get(job["task_id"], 0) + 1
            self.taken += 1
            return job
```

- Line 1: outcome classes as integers, so `min` picks the worst-off task first.
- Lines 6 to 10: first attempts drain first; second attempts go to the worst-ended task (running counts as class 2).
- Lines 11 to 15: extras are re-filtered each call (2 verified answers drops a task), then a task with nothing in flight and fewer verified answers wins.

**REAP saliency** ([`scripts/src/qwen/reap.py` L32 to L50](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/scripts/src/qwen/reap.py#L32-L50)):

```python
def saliency(stats_files: list[Path], target_layers: int) -> dict[tuple[str, int], "torch.Tensor"]:
    """(prefix, layer) -> REAP saliency per expert, averaged over the ranks' files."""
    import torch

    per_rank = [torch.load(path) for path in stats_files]
    scores = {}
    for index in per_rank[0]:
        layer_id, _ = per_rank[0][index]
        key = (TARGET, layer_id) if index < target_layers else (DRAFT, index - target_layers)
        rank_scores = []
        for stats in per_rank:
            table = stats[index][1].double()
            rank_scores.append(torch.where(table[0] > 0, table[2] / table[0].clamp(min=1), torch.zeros_like(table[0])))
        scores[key] = torch.stack(rank_scores).mean(0)
    return scores


def keep_sets(scores: dict, keep: int) -> dict[tuple[str, int], list[int]]:
    return {key: sorted(score.argsort(descending=True)[:keep].tolist()) for key, score in scores.items()}
```

- Line 5: one statistics file per TP rank, recorded on 64 calibration tasks (thinking budget 4,096).
- Line 9: indices past the main model belong to the MTP drafter, which gets its own keep set.
- Lines 12 to 14: routed-token count (row 0) and summed gate weight times output norm (row 2) give REAP's mean `g_j(x)·||f_j(x)||`, averaged over ranks.
- Line 19: the top 448 per layer become `reap448_keep.json`.

Calibration used short (4,096-token) thinking, not full ARC trajectories; okiek found this kind of cut can silently break tool-call formatting.

#### Configs and budgets

| Item | Value |
| --- | --- |
| Model | Qwen3.8-Flash-Next, Intel W4A16 AutoRound (INT4 g128 routed experts, bf16 rest) |
| Experts kept | 448 of 512 per layer (REAP), MTP layer pruned too |
| Fine-tune | AZ-Focus: 75 tensors in layers 20 to 44 differ; 50 bf16 tensors loaded (shared-expert down projections and output projections of 19 GDN and 6 QSA layers); 25 routed-expert down projections left out ("mostly lost in INT4 rounding") |
| KV | fp8_e4m3; QSA K/V on host, 19e9 bytes per GPU (76 GB total), 5,344 recent tokens on GPU; GDN states bf16, idle ones parked in CPU memory |
| Parallelism | TP2 x PP2, expert parallel, layer split 25/23, `CUDA_VISIBLE_DEVICES=0,2,1,3` |
| Spec decoding | own MTP head (INT4 g32), 3 drafts, probabilistic, 16,340-token draft vocabulary (full 248,320 for verification) |
| Context / concurrency | 196,608 / 64; fallback ladder 48, 36, 20 sequences at 131,072 |
| Sampling | T 0.7, top-p 0.95, top-k 20 |
| Throughput | 345 tok/s at 12 concurrent (first test) to 797 tok/s at 64; commit run (earlier config, 131,072 context): 677 tok/s average, 1,081 peak, 5.37 h for 120 tasks |
| Program limit / deadline | 5 s per run / stop at 42,000 s |
| Training compute | none |

The AZ-Focus card (a third-party "less second-guessing" fine-tune) reports 39% fewer thinking tokens for 109 versus 112 of 128 answers on general benchmarks and never measured ARC; the +1.67 is rank 3's own number.

Two serving lessons generalize: GPUs behind one Kaggle PCIe switch reading host memory together drop to "about an abnormally low 5.5 GB/s" each (hence the device reorder), and bf16 GDN states lifted concurrency 20 to 32 (471 to 617 tok/s).

#### What failed

- Evolution: the picks are versions 43 and 47 of a private `arc-qwen-transductive` notebook; an earlier direct-answer, Qwen3.8-27B phase left no scores.
- RL with Miles never ran multi-node (MPI issues); other training attempts are mentioned without details.
- FR-Spec: a draft vocabulary built from the wrong model's traces, "wrongly directed", with "unexpectedly low effect".
- Regrets include "Too small agent swarm" and "Craving for variants more than sampling one version many times", which the repeat-run table proves.

#### Assessment

Rank 3 shows that on this box the model plus serving stack is most of the score and the harness only has to be disciplined. The measured gains are pruning (+8.75) and long context (31 to 36 points at stake); AZ-Focus and temperature are noise. The harness ideas transfer to any agentic code-synthesis setting: refuse-once keeps recall while forcing a second look, three induced invariants are a free task-local verifier, and later attempts go to the worst-off tasks. Against okiek, who trained quantization scales with RL and wrote custom collectives, rank 3 trained nothing and scored higher, which says more about the 4-to-5-point seed spread both teams document than about technique: ranks 3 to 6 are close to a draw.

### Rank 4: okiek (85.56)

![okiek's MoE layer anatomy: integer expert codes frozen, only the quantization-scale offsets (589.8M parameters) and router rows (39.3M) trained with on-policy REINFORCE, shipped as a 1.3 GB delta for +7.0 pass@2](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-6.webp)

okiek (notnitsuj on Kaggle) measured local pass@2 rising 80.6, 83.2, 86.8, 89.9 as tokens per test input went 80k, 100k, 160k, 320k, while perfect selection would add only 0.8. So they built speed, then trained only what compression had damaged. Public 75.69 (15th) became private 85.56 (4th, USD 35k). The +7.0 in the figure above is RL round 1; the shipped model carries the round-3 delta.

#### Sources

[Writeup](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/main/docs/writeup.md) · [appendix](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/main/docs/appendix.pdf) · [repo, Apache-2.0](https://github.com/notnitsuj/arcagi2_flashnext_dots3) · [notebook](https://kaggle.com/code/notnitsuj/flash-next-arc-eval) · [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3)

#### Pipeline: one task end to end

**Prompt.** Grids as digit rows; the model writes a general `def transform(grid)`, a full program per call, then a JSON answer per test input. Highest reasoning effort (medium scored 2 to 4 lower), T=1.0.

**`ak` library**: objects, diffs, D8 symmetries, scaling and tiling, periodicity, symmetry completion, 16 size rules, colour maps, invariants, leave-one-out checks. Pre-registered A/B: +2.6 [+0.2, +5.2], verified precision 0.82 against 0.72.

**Sandbox.** Each call is a fresh `python -I` process (2 GiB, 25 s wall, audit hook blocking processes and sockets); feedback is stdout, the traceback tail, `transform() check: n/m` and a masked diff of the first two failing examples.

**Verification.** A program must reproduce every training output, return valid test grids and break none of 11 invariants that hold on all training pairs (palette subsets, output different from input, monotone colour counts), calibrated to at most 1.1% false alarms. A session ends at its first verified program, 24 calls, or 98,304 generated tokens.

**Sessions.** About 3 per task, at most 2 at once after the first, 48 running. New sessions on unverified tasks are seeded with the best earlier program (+0.21 right answers per session, 17% fewer tokens). Admission is KV-aware and "settled" tasks go last (code below; settle-last +0.82 [+0.20, +1.44] in replay).

**Selection.** One vote per verified session; ties go to programs that keep the task's symmetries and contain no test-only code (line coverage via `sys.settrace`): +0.54 [+0.28, +0.84]. Attempt 2 is the most common other grid (+0.22).

#### Ablations

From the [writeup](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/main/docs/writeup.md) (W) and [appendix](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/main/docs/appendix.pdf) (A).

**Model choice** (W §2, 40 held-out public eval tasks):

| Approach | pass@2 at 100k tokens/input |
| --- | --- |
| **Flash-Next as a REPL agent** | **70.9** |
| Dots3-Note answering directly (our model at the time) | 57.1 |
| Flash-Next answering directly | 45.9 |

The same model gains 25 points from the agent loop.

**Cost of each build against the FP8 model, REPL pass@2 at 80k tokens** (A, Table A.2):

| Build | Δ (points) |
| --- | --- |
| 320 experts, all 4-bit | −5.0 |
| **Shipped: 320 experts, 160 at 4-bit and 160 at 3-bit** | **−5.9** |
| 384 experts, FP8 (pruning only) | −6.5 |
| 512 experts, 3-bit (quantization only) | −6.6 |
| 384 experts, 3-bit | −8.3 |
| 256 experts, 3-bit | −12.1 |

![okiek compression: routing mass kept falls slowly with fewer experts, but in the agent loop every build costs 5 to 12 points against FP8, and pruning and quantization damage does not add](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-28.webp)

Figure 28's left panel is the point: a plain usage cut at K=256 still keeps 89.4% of routing weight, yet a fifth of tool calls lost their `<parameter=code>` header and verified sessions fell from 0.78 to 0.34. "In direct-answer mode, compressed builds were indistinguishable from FP8. In REPL mode, the same builds lost 5–12 points." So the keep score adds call- and response-routing terms to REAP's `Σ g·||y||`, which at K=256 raised header coverage 0.76 to 0.94. The surprise is non-additivity: pruning alone and quantization alone each cost 5 to 6.6, the shipped combination 5.9. Its verified-program precision fell 0.82 to 0.73: as many verified programs, more of them wrong.

**Reward per session outcome** (A, Table B.2):

| Outcome | First round-1 reward | Corrected |
| --- | --- | --- |
| Verified, right | +1 | +1 |
| Verified, wrong | −1 | −0.6 |
| Unverified, right | +0.5 | +0.5 |
| Unverified, wrong | −0.2 | −0.6 |

**The shipped RL rounds** (A, Table B.3; Δ pass@2 at 100k tokens, ×8 samples, against a same-time control):

| Round | What changed | Δ pass@2 |
| --- | --- | --- |
| 1 | Corrected reward (1,346 samples) | **+7.0 [+3.8, +10.6]** |
| 2 | Positive rewards × max(0.2, 1 − tokens/98,304), only on groups that disagree on correctness | +1.7 [−0.8, +4.2] |
| 3 | A = +1 for each task's 2 shortest right samples (903 samples) | +2.1 [−1.1, +5.4] |

![okiek RL: round 1 adds 7.0 points with an interval clear of zero, rounds 2 and 3 have intervals that cross zero, and the first reward made an unverified wrong answer cheaper than a verified wrong one](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-29.webp)

Round 1 is the only interval clear of zero ("The first round does the work", with 12% shorter sessions); rounds 2 and 3 are length shaping within noise and tie at ×79 (−0.18 [−0.99, +0.64]), yet the shipped RC8 and RC9 carry the round-3 delta. Rejected: augmentation −3.7, PPO clip −0.4, credit to 64k tokens −1.9, fresh RE-ARC relabelling −1.7. The first reward was a reward hole: unverified-wrong (−0.2) cheaper than verified-wrong (−1) taught abstention, "the verified rate fell from 0.814 to 0.772"; charging −0.6 for any wrong answer fixed it.

**Local versus leaderboard** (W §8), plus harness changes that tested negative (A, Table D.1): review turn −0.5 [−1.1, −0.1], alternative programs −1.0, nudge toward code −1.0, early abort at 30k to 60k tokens −18.4 to −2.9.

| Release | Local | Leaderboard |
| --- | --- | --- |
| v3 | 79.6% | 72.64 |
| v7 | 84.7% | 70.42 |
| RC8 | 86.6% | 75.69 |

"All 120 tasks were used for selection, so local scores are optimistic": v7 beat v3 by 5.1 locally and lost 2.2 publicly, and "a release that looked +14.5 better locally had used 51% more tokens. At equal tokens it was +4.8, within noise."

Smaller: an `import ak` fix +2.25 [+0.60, +3.85] over about 4,400 sessions per arm; perfect selection +0.8 ("Selection is nearly saturated"); verified-first scheduling −3.3.

#### Code

Apache-2.0 (model parts under the Qwen Community License).

**Gradients into quantization scales through frozen codes** ([`flashnext/training/student/student_fn.py` L110 to L131](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/training/student/student_fn.py#L110-L131)):

```python
class LowbitLinear(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, s, z, bits, *planes):
        ctx.bits = bits
        ctx.save_for_backward(x, s, z, *[p for p in planes if p is not None])
        ctx.has_p1 = len(planes) > 1 and planes[1] is not None
        return x @ deq(planes, bits, z, s, x.dtype).t()

    @staticmethod
    def backward(ctx, dy):
        x, s, z, *pl = ctx.saved_tensors
        if ctx.bits == 4:
            planes = (pl[0],)
        else:
            planes = (pl[0], pl[1] if ctx.has_p1 else None)
        dx = dy @ deq(planes, ctx.bits, z, s, dy.dtype) if ctx.needs_input_grad[0] else None
        ds = None
        if ctx.needs_input_grad[1]:
            dW = (dy.t() @ x).float()
            ds = (dW.view(*s.shape, G) * _qz(planes, ctx.bits, z, s.shape[1])).sum(-1).to(s.dtype)
        n = 4 + (1 if ctx.bits == 4 else 2)
```

- Line 4: activation `x`, per-group scale `s`, zero point `z`, bit width, packed integer code planes (two for planar 3-bit).
- Lines 6 to 8: the dequantized weight `W = s(q − z)` is rebuilt in `deq`, never stored, so a 125B model trains on one H200 per replica (about 118 GB at 32k tokens).
- Lines 11 to 17: integer codes get no gradient; the input gradient flows through the rebuilt weight.
- Lines 20 to 21: since `W = s·(q − z)`, a group scale's gradient is the group sum of `dW · (q − z)`: `_qz` returns `q − z`, the view reshapes to (rows, groups, G), `.sum(-1)` collapses each group.
- Line 22: counts arguments so backward returns the right number of `None` gradients.

Scales are `s0 · exp(t)` (L505), so RL learns a log-offset per group (589.8M) plus kept router rows (39.3M), 629M of 125B, shipped as a 1.3 GB delta; the exponential keeps scales positive and steps relative.

**Reward and leave-one-out advantage** ([`flashnext/training/rl/prep_rl.py` L38 to L46 and L116 to L118](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/training/rl/prep_rl.py#L38-L46)):

```python
def reward(r, R):
    vr, vw, ur, uw = R
    ver = [p for p in r.get('progs', []) if p.get('verified')]
    if ver:
        return (vr if all(ver[0].get('tests_correct') or [False]) else vw, 'v' + ('r' if all(ver[0].get('tests_correct') or [False]) else 'w'))
    ok = r.get('answer_correct') or []
    good = bool(ok) and all(ok) and (len(ok) == r.get('n_test', len(ok)))
    return (ur if good else uw, 'u' + ('r' if good else 'w'))

# [excerpt gap]
        rs = np.array([x[0] for x in rw], np.float64)
        n = len(rs)
        adv = rs - (rs.sum() - rs) / (n - 1)
```

- Line 2: the four rewards; the default `1,-1,0.5,-0.2` is the abstention-inducing first reward, the shipped rounds pass `1,-0.6,0.5,-0.6`.
- Lines 3 to 8: the first verified program is graded on the test outputs; otherwise the final answer, which must cover every test input.
- Lines 10 to 12: RLOO: reward minus the mean of the task's other samples, no std scaling; then clipped to [−2, 2] and used in a token-normalized REINFORCE loss (÷16,384), one on-policy pass per round, no KL, PPO clip or entropy bonus.

**KV-aware admission and "settled"** ([`flashnext/kaggle/code_dataset/repl_solve.py` L893 to L903 and L544 to L551](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/kaggle/code_dataset/repl_solve.py#L893-L903)):

```python
    def ctx_projection(self):
        fin = self.final_ctx[-50:]
        typ = max(self.a.ctx_typ, int(0.6 * sum(fin) / len(fin)) if fin else 0)
        return (typ, sum((max(s.ctx, typ) for s in self.running.values())))

    def ctx_room(self):
        if not self.a.ctx_frac or len(self.running) < self.a.min_running:
            return True
        if not self.kv_tokens:
            return time.time() - self.T0 > 180
        typ, proj = self.ctx_projection()
# [excerpt gap]
def settled(recs, n_test):
    if not recs:
        return False
    for x in repl_vote.rank(recs, n_test):
        vv = x['n_verified_votes']
        if not vv or vv[0] < 2 or (len(vv) > 1 and vv[0] - vv[1] < 1):
            return False
    return True
```

- Lines 2 to 4: typical final context τ is 0.6 times the mean of the last 50 finished sessions (floor 32,768 in code); projected demand sums `max(current, τ)` over running sessions, and a newcomer needs room for τ more, avoiding preemption storms when long sessions coincide.
- Lines 13 to 20: settled means every test input's leader has at least 2 verified votes and strictly leads the runner-up.

Also worth reading: the [host all-reduce kernel](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/kaggle/code_dataset/fnext/base/host_ar.py#L70-L99), one Triton kernel over pinned shared host memory with system-scope flags and fp32 sums, because Kaggle's L4s have no P2P; it cut a decode step from 133 to 117 ms.

#### Configs and budgets

| Item | Value |
| --- | --- |
| Model | Qwen3.8-Flash-Next (125B MoE) from the FP8 release |
| Experts | 320 of 512 per layer incl. MTP; top-10 renormalized over kept experts |
| Bits | 160 most-routed experts 4-bit, 160 3-bit, GPTQ g128 asymmetric with MSE clip search; GDN projections, shared experts, LM head FP8 W8A8; rest BF16 |
| Expert memory | 8.7 GB per GPU (18.9 GiB for 512 at 4 bits) |
| Calibration | 1,040 FP8 sequences on 480 ARC-AGI-2 training tasks, routing over 12.6M tokens per layer |
| Engines | two TP2 engines with 4-way expert parallelism; KV 974k tokens per engine, 1.71M total (1.17M with TP4) |
| n-gram table | 47.7 GiB in shared host memory, each rank loads a quarter |
| Spec decoding | MTP head fine-tuned for acceptance, 3 drafts, int8 hot-vocab head of 32,768 tokens |
| Sessions | 48 at once, about 3 per task, 24 calls, 98,304 generated tokens in 122,880 context |
| Throughput | 1,087 to 1,120 tok/s on Kaggle versus 140 to 310 for stock vLLM; about 40M tokens per 12 h |
| RL compute | October 28 to 30 on up to 24 H200; GPU-hours not stated |
| Draft-head training | 1.5 h on one GPU, 100.7M trainable parameters |

Measured engine deltas: custom all-gather/reduce-scatter +8.6% tok/s over NCCL; decode CUDA graphs +5.6%; fine-tuned draft head 2.75 to 3.01 tokens per step (+6.1%); int8 hot-vocab head +19%; server-side sessions cut prompt processing 6.1 to 0.2 tokens per generated token.

TTT baseline about 37; Dots3-Note (280B MoE, direct answers, October 6 to 26) 63.47 local, 58.89 public; Flash-Next agent from October 27: v3 72.64, v7 70.42, RC8 75.69, RC9 73.89 public. Which of RC8 or RC9 scored 85.56 private is not stated.

#### What failed

Pruned DeepSeek-V4.1-Flash lost 7 to 19 points in every build that fit; Qwen3.8-27B as an agent scored 33.75 on 40 tasks; distillation toward FP8 lost 3.9 to 4.5 ("Lower KL is not more solved tasks"); and "one +8% 'win' turned out to be a collective that never engaged", so every flag now logs that it is active.

#### Assessment

Four things carry okiek's score, by measured size: the agent loop (+25 for the same model); tokens (6.2 points per doubling from 80k to 160k, from an engine 3.5 to 8 times stock vLLM); agent-aware compression costing 5.9 instead of 12; and RL round 1 (+7.0), which roughly buys back the compression loss. Everything else is under 1 point or inside its interval, honestly reported.

The most transferable ideas are methodological: measure compression in the agent loop, not on routing mass or KL; compare releases at equal tokens; pre-register A/Bs; and log that every optimization actually engaged. Training only quantization log-scales with REINFORCE is the novel technique here, and it transfers to any quantized model where the codes are fixed but the deployment metric is an agentic success rate. It is fragile in the usual RL way (one reward hole flipped the policy into abstention). Against rank 3, the contrast is stark: okiek trained, wrote kernels and documented 50-odd ablations, rank 3 trained nothing, and both land within one seed spread of each other (85.56 versus 87.22, with rank 3's own reruns spanning 83.89 to 88.06). Against Tufa Labs (90.00) and the winner (91.25), okiek's gap of 4.4 to 5.7 points is just above that spread, and rank 3's gap of 2.8 to 4.0 is inside it.

### Rank 5: Majkel1337 (83.61)

![Majkel1337's context compaction: at 64k tokens the model rewrites notes.md and the harness keeps only the newest 38k tokens plus the notes turn, dropping older turns](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-7.webp)

**Sources:** [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup) · [scored notebook](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission?scriptVersionId=363638327) · [serving patches](https://www.kaggle.com/datasets/majkel1337/flashnext-serving-patches-v13). No public harness repo. Public: 8th, 78.89.

A solo, training-free entry with the best engineering log in the competition: the scored notebook (version 28 of 32) carries a docstring changelog from v4 to v27, each change next to the score that justified it.

**One task, end to end.** Grids arrive as digit rows with row and column numbers; under any grid at least 75% one colour, each row's runs of other colours are listed (`r10: 6-9:4`), which took a grid-reading bench from 97.0% to 100% with 73% fewer reasoning tokens. Tools: `run_python`, `notes`, `test_program` (per-pair diff), `run_programs` (compare programs on the test inputs), `view_image` and `submit`, which accepts only a program that reproduces every train pair without embedding grid literals. The first accepted program ends the session. Sampling: temperature 0.6, top-p 0.95, top-k 20, effort xhigh.

**The two-attempt rule.** The writeup says only that "2 independent sessions" were pooled; the changelog (v25, shipped) gives the rule. Sessions are single-submit. Once the first-session queue drains, idle slots run a *fresh* second session per finished task, with nothing of the first in its prompt, ordered by points per token: first sessions that used 50k to 250k tokens go first (79% of a full second pass's offline gain for 64% of its tokens), then 0 to 25k, 25k to 50k, over 250k. A repeat that cannot finish before the deadline is not started. Its answer becomes **attempt 2 only where it differs from attempt 1**. Free slots go to unstarted tasks, else to the waiting task with the fewest generated tokens; in a replay this gate solved 130 tasks against 112 for fair sharing.

**Ablations.**

| Configuration | Score (of 120) | Tokens per task |
|---|---|---|
| 1-submit, one run (n=2) | 100.4 | 74k |
| 2-submit, one run (n=19) | 104.1 | 76k |
| Two 1-submit runs pooled (n=1) | 110.5 | 148k |

Source: [writeup §2.4](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup).

![Majkel1337's three attempt schemes on 120 local tasks: 100.4 at 74k tokens for one single-submit run, 104.1 at 76k when the same session offers a second reading, and 110.5 at 148k for two pooled fresh runs](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-30.webp)

A second reading in the same session buys 3.7 points for 2k tokens; a second independent session buys 10.1 for double the tokens. Run-to-run spread is about 3 points (107.50, 109.00, 105.67 for one harness), so the pooled gain is three times the noise, though from one run. He developed with 2-submit "believing that a 2nd pass over all 240 tasks would be impossible"; faster serving made it possible.

| Change (offline eval-120) | Result |
|---|---|
| Temperature 0.6 vs 1.0 | 103.83 vs 101.17 / 97.00 |
| Experts kept: 352 / 336 / 320 | 106.75 / 101.92 / 97.50 |
| Unpruned vs 64 experts pruned | 99.50 / 102.00 vs 100.00 / 101.50 |
| Indexer logits capped at 32 MB | -5 to -8 in 7 of 7 runs; public 73.06 / 72.64 vs 75.56 / 74.31 / 76.81 uncapped |
| Harness v18 vs v12 | 107.39 vs 105.08 mean, 7% fewer tokens |

Source: [kernel changelog](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission?scriptVersionId=363638327).

Against the 3-point noise, expert count (9 points across the sweep) and the indexer cap (a loss in all seven runs, cause never found) are real; temperature is real but small; the first 64 experts are free; harness rewrites pay in tokens, which become more second sessions. He also surveyed the model on how the harness could help (top request, spaced column numbers, 75 of 117 answers): implementing requests was "often even decreasing" the score (that one cost 3 points), yet `run_programs` came from it.

**Code.** The patch dataset has no licence, so these are paraphrased as pseudocode.

*Exact top-k without the logits all-gather* (`topk_logits_patch.py`). The vocabulary-parallel gather costs about 2.5 ms of a 46 ms L4 decode step.

```python
# pseudocode, paraphrased from topk_logits_patch.py (no licence on the dataset)
def sparse_logits(hidden, k):
    ids, vals = per_rank_topk_then_merge(lm_head, hidden, k + 32)  # (id, value) pairs only
    out = full((rows, vocab), -inf)
    return out.scatter(ids, vals)  # sampler sees -inf everywhere else
```

Each rank sends only (value, id) pairs; the 32 extra keep bf16 ties at the k-th value. With top-k 20 sampling, tokens outside the top 20 have probability zero anyway, so samples are unchanged (80,188 rows checked, zero mismatches) and decode is 8.7% faster.

*Load-time expert pruning* (`expert_prune_patch.py`).

```python
# pseudocode, paraphrased from expert_prune_patch.py
spec = load_json(ARC_EXPERT_PRUNE)          # {layer: [dropped expert ids]}
for layer, dropped in spec.layers:
    kept = [e for e in range(total) if e not in dropped]
    remap[layer] = {old: new for new, old in enumerate(kept)}
def rename(tensor_name):                     # called per checkpoint tensor
    layer, old = parse(tensor_name)
    return None if old not in remap[layer] else with_id(tensor_name, remap[layer][old])
```

Dropped experts are never loaded, kept ones are renumbered densely, and the router picks its top-k among survivors. The shipped mask keeps 352 of 512 per layer by routing mass on his own traces ("mass beat EAN / freq / REAP at every budget"); junk characters appeared at 192 pruned.

*Pipeline decode balance* (`pp_cohort_patch.py`). Under pipeline parallelism decodes split into alternating groups sized by arrival accident (13 + 3); the patch caps each step at ceil(decodes / pp_size), evening the stages: +4.6% session throughput.

**Configs and budgets.** NVIDIA NVFP4 Flash-Next, 352 of 512 experts; INT8 projections and LM head (cut to 96k tokens); integer K5/V6 KV (K7/V4 for the MTP layer), pool 2.00M tokens; TP2 by PP2; 28 sessions of about 71k KV each, compaction at 64k; MTP 3 drafts, ~2.81 accepted; "about 700 tok/s" (final probe 664.7); 10 min setup, 11 h 50 min solving; no training.

**Evolution.**

| Change | Public LB |
|---|---|
| Fine-tuned Qwen3.5 with test-time training | 29.58 |
| First Flash-Next agent | 42.92 |
| MTP under pipeline parallelism | 52.50 |
| New prompt, temperature 0.6, pipeline decode balance | 62.08 |
| Notes turn before compaction | 68.19 |
| Prompt rewrite, integer KV | 71.81 |
| 352 experts, INT8 projections, 24 sessions | 75.56 |
| Fresh second sessions, NVIDIA checkpoint, cross-turn prefix caching, 28 sessions | 78.89 |

Source: [writeup §4](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup). Every step after the first agent includes a serving change.

**What failed.** The NVARC-style trained path stalled at 29.58. Drop-oldest compaction matched the notes turn at about 20% more tokens. v12 and v13 scored 10.00 when vLLM died two hours in; v19 scored 0.00 on an out-of-memory cold boot. He then turned the watchdog *off*: "a vLLM crash must show as a lower score."

**Assessment.** Switching to the Flash-Next agent was worth 13 public points; every later step bundles serving speed, and the last turns it into second fresh sessions worth about 10 of 120 local points. The notes turn's surprise, "the notes turn's reasoning was even more important to the model than the actual rewritten notes," says compaction works by forcing a re-plan. Fragility is high: one indexer cap costs 5 to 8 points and 32 vLLM patches pin him to a nightly. What transfers is the method: paired runs per change, noise known. Unlike okiek or Fields Model, his score came from no new weights, only more independent attempts per hour, the bet rank 9 also made.

### Rank 6: nvbanana (83.47)

![nvbanana's per-puzzle LoRA fine-tune split across four L4s: GPU 0 runs the frozen bottom half of the 27B, GPUs 1 to 3 train the top half, then 16 views times 3 samples give 48 voted grids](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-8.webp)

**Sources:** [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) · [repo, CC BY 4.0](https://github.com/darraghdog/nvbanana) · [final notebook](https://www.kaggle.com/code/darraghdog/nvbanana-qwen-27b-flashnext-po358-fnt07cs72?scriptVersionId=363120157) · ["The curse of good start"](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755217). Public: 3rd.

CPMP (of 2025's NVARC) and Darragh Hanley were the only top-10 team to keep direct grid prediction, because "direct grid prediction and program search solve partly different tasks." They tie _hans at 83.47; this post follows Kaggle's order, while ARC Prize's prize table places _hans 6th and nvbanana 7th.

**Synthetic data from old books.** About **6M verified puzzles** in NVARC's stages. Gemini screens pages of puzzle, maths, games and engineering books from 1588 to 1949 and extracts rule specs (Dudeney's "Six Sheep-Pens" becomes "merge hollow squares into one shared-wall grid"); books supply ideas, never content. Each spec is mixed with 20 to 46 ARC task summaries, then an agentic GPT-OSS-120B writes an input generator that must yield 30 valid grids: 88% pass, against "~47% for NVARC's one-shot code." Three independent output programs must agree on all 30 inputs. Each puzzle becomes 24 augmented samples (the public builder makes only four).

The agreement filter (CC BY 4.0, [build_puzzles.py L148-166](https://github.com/darraghdog/nvbanana/blob/main/sdg/generation/build_puzzles.py#L148-L166)):

```python
            for seed, run in zip(OUTPUT_SEEDS, runs):
                candidate = run.get(pair)
                if candidate is None:
                    raise ValueError(f"Missing output sample for seed {seed}")
                if any(candidate[key] != row[key] for key in (*PROVENANCE, "PUZZLE", "INPUT_CODE", "validation_grids")):
                    raise ValueError("Stale Stage 4 result")
                match = re.fullmatch(CODE_BLOCK, final_answer(candidate["generation"]), re.DOTALL)
                if match is None:
                    raise ValueError("Expected one standalone Python block")
                code = match.group(1)
                outputs_by_run.append(run_generated(code, "generate_puzzle_output", grids))
                codes.append(code)
            outputs = outputs_by_run[0]
            if any(other != outputs for other in outputs_by_run[1:]):
                raise ValueError("Output programs disagree")
            if len({grid_key(grid) for grid in outputs}) < 10:
                raise ValueError("Fewer than 10 unique outputs")
            if all(input_grid == output_grid for input_grid, output_grid in zip(grids, outputs)):
                raise ValueError("Identity transformation")
```

Per seed, the provenance check rejects a generation written against an older puzzle version; each must be one Python block, run on the same grids. Then: all three outputs identical (agreement replaces a missing ground truth), at least 10 distinct outputs, not the identity. Exceptions make a puzzle fully valid or absent.

**Training record.** The 27B's vocabulary was cut to 16 tokens; one run of **188,222 steps** at batch 1,024: BF16 phase to step 72,333, MXFP8 phase to 154,800, then linear decay stopped 569 updates early "to avoid queuing another job." GPU hours not stated. Shipped as 16.2 GB GPTQ.

**The contamination caveat.** The repo's `production.md` states that "ARC evaluation tasks" were "a source for some of the synthetic data" (the raw `_075` mix, INSP16, INSP16A). These are public evaluation tasks, not the hidden set, so the private 83.47 is not leaked. But any CV on evaluation tasks overstates generalisation (the Flash "~70 to 75%" and the ~5-point blend lift were measured there), and those tasks are the closest public proxy for the hidden set, so "diversity from old books" explains less of the gain than the writeup implies. No ablation separates the sources; the disclosure deserves credit, the CV numbers should not be cited as clean.

**One task, end to end.** Test-time fine-tuning (TTFT) trains a rank-16 LoRA on layers 32 to 63 for 48 steps on the puzzle's augmented demos. GPU 0 runs the frozen bottom half for GPUs 1 to 3, 49% less wall time than two lanes of two L4s. The feeder (CC BY 4.0, [blend notebook, cell 10](https://github.com/darraghdog/nvbanana/blob/main/inference/notebooks/blend/blend-v18-27b-text-po358-fnt07cs72.ipynb), excerpt):

```python
    last = layers[len(layers)-1]; box = {}
    orig = last.forward
    def stop_forward(*x, **k):
        box['out'] = orig(*x, **k); raise _Stop
    last.forward = stop_forward
    ...
        _, _, (w, key, step, batch) = heapq.heappop(heap)
        s = time.perf_counter()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            try:
                model(**{k: v.to('cuda:0') for k, v in batch.items()}, use_cache=False)
            except _Stop:
                pass
        out = box.pop('out'); out = out if torch.is_tensor(out) else out[0]
        hidden = out.detach().to('cpu')
        busy += time.perf_counter()-s; served += 1
        res_qs[w].put((key, step, hidden))
```

Patching layer 31 to stash its output and raise stops a stock forward call halfway, with no model surgery. Requests come off a heap "earliest step first," keeping trainers even; `no_grad` keeps no activations, so one L4 serves three trainers, whose embedding output is replaced by this hidden state.

Two SGLang servers then sample 16 views times 3 = 48 grids per test input, invert the augmentations and **vote by count**. TTFT is capped at 9 hours; the 27B finished in 8h04m at 81.39 public, TTFT adding "roughly 20 to 25 points."

**The blend.** In the last ~4 hours a 352-expert Flash-Next coding agent re-solves the 27B's least-confident 20% of test outputs (by top-1 votes; tasks with more than two test inputs excluded), re-attempting up to 16 times until a verified answer matches a 27B candidate or repeats three times. The merge (CC BY 4.0, [blend notebook, cell 20](https://github.com/darraghdog/nvbanana/blob/main/inference/notebooks/blend/blend-v18-27b-text-po358-fnt07cs72.ipynb), core of `merge_rule_a`):

```python
            pool = [text_of(g) for g, _ in pools.get(f"{t}_{i}", [])]
            rank = {g: r for r, g in enumerate(pool)}
            votes = collections.Counter(g for g in (norm_text(x.get("answer")) for x in answers.get(t, {}).get(str(i), []) if x.get("auto"))
                                        if g is not None)
            matched = sorted((g for g in votes if g in rank), key=lambda g: (-votes[g], rank[g]))
            multi = sorted((g for g in votes if votes[g] >= 2 and g not in matched), key=lambda g: -votes[g])
            single = sorted((g for g in votes if g not in matched and g not in multi), key=lambda g: -votes[g])
            final = []
            for g in matched + multi + pool[:1] + single + pool[1:]:
                if g not in final:
                    final.append(g)
                if len(final) == 2:
                    break
```

`votes` counts only `auto` Flash answers, programs that passed every train pair. `matched` are those the 27B also produced; `multi` those seen twice; `single` the rest. The priority line is the policy: agreement between unlike solvers, then a repeated Flash answer, outranks the 27B's top-1; a lone Flash answer can only beat its top-2.

![Rule A on one test output, illustrative counts: the 27B's top-voted grid A is displaced because Flash-Next independently produced the 27B's second candidate B and repeated a new grid D twice, so the attempts become B and D](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-31.webp)

**Ablations.** No ablation tables; the stated comparisons:

| Comparison | Result |
|---|---|
| Regenerating NVARC 2025 puzzles with the agent | ~28% to 38% |
| Qwen3-4B, same pipeline | 77.08 public |
| Qwen3.8-27B + TTFT | 81.39 public |
| + Flash-Next blend | 83.89 public; "~5%" CV |
| TTFT on vs off | "roughly 20 to 25 points" |

Source: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) and comments.

TTFT carries the 27B. The 4B-to-27B step is 4.3 points; the blend's 2.5 public points come from one submission, inside the 4 to 11 point run-to-run spread other teams measured, so only the contaminated CV argues it is real. The cleanest result is the data agent's 10 points on NVARC's own puzzle ideas. Unresolved: the writeup gives Flash temperature 0.7, the code 1.0; and 64 GB of KV spill versus `--offload-gib 32` in the blend.

**What failed.** Training on only the hardest puzzles "did not help": rule diversity beat difficulty. RL before TTFT raised top-1 accuracy but lowered the post-TTFT score, since TTFT "works best when the base model still spreads probability over several plausible rules." A text-plus-image 27B never shipped ("Kaggle Error after Kaggle Error").

**Assessment.** "We led the competition for months, but what looked good was our weakness." The 2025 recipe scaled to 27B reached 81.39; coding agents started late passed it. Their forecast that a trained Flash-Next "would probably move it above 90" is plausible given okiek's +7. What transfers: the data machine (agentic generators, three-program agreement, provenance checks) and Rule A, combining an uncalibrated sampler with a verifier through agreement between unlike solvers. What is fragile: a 9-hour TTFT that leaves Flash four hours, and the unmeasured share of gain owed to evaluation-task seeds.

### Rank 7: _hans (83.47)

![_hans's second-answer rescue rates: same-chain retry 20%, explorer proposals 27%, an independent run 39.5%, 44.5% with a one-line doubt list](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-9.webp)

**Sources.** [Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea) (also in the [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-the-next-token-where-verification-cannot-rea)), [repo with a 26-page report and code](https://github.com/sdmhans/arc-agi-2-flash-next-agent) (CC BY 4.0), [notebook](https://www.kaggle.com/code/deepdreamer/fnext-w4a16-arc-submit).

"Spend the Next Token Where Verification Cannot Reach." _hans (solo) was 23rd public at 73.89 and 83.47 private; ARC Prize lists them 6th (USD 20k score prize; no paper-track award) because of the tie with nvbanana. The report is the season's most complete research log: one month of runs, every change measured, every null result kept. Untrained Flash-Next on four L4s; the exchange rate behind every choice: "every extra 100 generated tokens per second gives each task about 18k more tokens over the run."

**One task, end to end.** Tufa Labs' Duck harness, one persistent Python interpreter per task. Every new `transform` runs on all training pairs and failures come back as cell diffs. `submit(id, issues)` accepts only a train-passing candidate, and the model must list doubts in a fixed line: `P1: <what may be wrong> | alt: <the other reading the training pairs also allow> | changes test: yes/no`. Thinking is capped at 6,144 tokens per turn (8,192 in reviews), temperature 0.7, 86k generated tokens per task. Then: a train-passing attempt 1 with no issues ends the task (right 97.7% of the time on 130 such tasks); a P0/P1 doubt, or no train-passing program by 60k, flags the task hard (160k floor, an alternative-reading attempt 2 in the same conversation); spare tokens later fund a fresh "tail chain" of up to 160k that stops at its first train-passing program, which replaces attempt 2.

**The diagnosis.** Two runs, 344 test inputs, 71 lost:

| Class of lost test input | Count |
| --- | --- |
| First attempt doubted (P0/P1), attempt 2 also wrong | 36 (51%) |
| Confident wrong, attempt 2 also wrong | 12 (17%) |
| Wrong output size, attempt 2 also wrong | 9 (13%) |
| No train-passing program | 8 (11%) |
| Confident wrong with no attempt 2, or other | 6 |

Source: [report, loss anatomy](https://github.com/sdmhans/arc-agi-2-flash-next-agent). The report calls "60 of 71" train-consistent wrong (TCW): a program fits every demonstration and fails the test, which demo verification cannot catch by construction (the printed rows do not reconcile exactly with 60, but every reading gives a majority). TCW costs 15 to 23 points per run, against about 1.2 for selection and 2 to 3.5 for budget cuts. The model half-knows: a P1-doubted attempt 1 was right 37% of the time, an undoubted one 92%, yet "routing extra budget by review was no better than random per token." The second signal is timing, accuracy of the first train-passing program by tokens spent before it:

| Tokens at first fit | under 10k | 10-20k | 20-40k | 40-80k | 80k and up |
| --- | --- | --- | --- | --- | --- |
| Right (352 fits) | 31/33 (94%) | 38/54 (70%) | 80/105 (76%) | 65/118 (55%) | 12/42 (29%) |
| 95% Wilson interval | 80-98 | 57-81 | 67-83 | 46-64 | 17-44 |

Source: report, table "tab:ff". Ravi Teja found the same curve independently. Adjacent intervals overlap, so only the ends are firm, and the team names the confound: late fits come from hard tasks.

**Rescue: which second opinion is worth tokens.** Replays of 168 doubted wrong first attempts, attempt 1 held fixed:

| Second-phase strategy | Rescues of 168 |
| --- | --- |
| Same-chain attempt 2 (production) | 34 (20%) |
| Explorers that must propose concrete cells (v3) | 46 (27%); +0.070 per state, 90% CI +0.022 to +0.125 |
| Independent run of the same configuration | 39.5% |
| Symmetry and invariant audits | flag only 8 to 13% |

Source: report §4.1. The explorers are real (CI excludes zero) but cost about 75k tokens per flagged task, and both explorer versions "stayed wrong in the same way 70% of the time": "the bottleneck was exploration, not merging." An independent run doubles the rescue rate because "the shared conversation carries much of the correlation, and the shared model carries the rest." Two independent full runs as the two attempts scored 93.2 offline against 80.6 for one.

**The budget allocator.** Independence is the fix; the problem becomes paying for it.

![_hans's token bank as horizontal token bars: easy tasks finish under the 86k base and return the rest to a shared pool, which raises flagged hard tasks to a 160k floor and lazily to a 192k cap](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-33.webp)

The old shared *time* bank depended on queue order ("early tasks got about 1.1x the base and late ones about 3x"). Budget v2 pools savings and spends them only on flagged tasks. The flag ([`duck_eval50.py`, lines 35-50](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/code/src/duck/duck_eval50.py#L35-L50), CC BY 4.0, Copyright (c) 2026 Kaggle team _hans):

```python
def _budget_v2(tbank, tid, ag):
    """The agent's live token budget under ARC_BUDGET=v2: flags the task hard once (attempt 1 with a P0/P1 doubt, or no
    train-passing program by BUDGET_HARD_AT tokens), afterwards asks the bank for the lazy extension to the cap."""
    used = (sum(((c.get('usage') or {}).get('completion_tokens') or 0) for c in (getattr(ag, 'calls', None) or []))
            + (getattr(ag, '_token_used_offset', 0) or 0))
    if tid in tbank.hard_log:
        tbank.extend(tid, used)
    else:
        cands = list(getattr(ag, 'candidates', None) or [])
        passing = any(c.get('n_train') and str(c.get('hits')) == str(c.get('n_train')) for c in cands)
        a1 = next((c for c in cands if str(c.get('attempt')) == '0'), None)
        doubt = bool(a1 and re.search(r'\bP[01]\b', str(a1.get('issues') or '')))
        if doubt or (used >= BUDGET_HARD_AT and not passing):
            tbank.flag_hard(tid, 'a1_doubt' if doubt else 'no_pass', used)
    return tbank.allotment(tid)
```

`used` counts completion tokens only, so the budget is a token clock, not wall time. A flagged task only asks for an extension; otherwise a P0/P1 line in attempt 1's issues, or no train-passing candidate by `BUDGET_HARD_AT` (60,000), flags it once. The bank ([`token_bank.py`](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/code/src/duck/token_bank.py#L45-L100), same licence):

```python
    def extend(self, task_id, used):
        """v2: a hard task within _EXT_MARGIN of its allotment gets up to the cap, from the pool beyond the other
        flagged tasks' missing floors."""
        with self._lock:
            a = self.running.get(task_id)
            if task_id not in self.hard or a is None or a >= _HARD_CAP or used < a - _EXT_MARGIN:
                return
            spare = self.free - sum(max(0.0, _HARD_FLOOR - self.running.get(t, 0.0)) for t in self.hard if t != task_id)
            give = min(_HARD_CAP - a, spare)
            if give > 0:
                self.running[task_id] += give
                self.free -= give
                self.hard_log[task_id]['extended'] = self.hard_log[task_id].get('extended', 0) + give

    def _floors(self):
        """v2 (lock held): raise the flagged running tasks to the floor, in flag order."""
        for tid in sorted(self.hard, key=self.hard.get):
            need = _HARD_FLOOR - self.running.get(tid, _HARD_FLOOR)
            if need > 0 and self.free > 0:
                give = min(need, self.free)
                self.running[tid] += give
                self.free -= give
```

`_floors` runs when a finished task returns its savings to `self.free`, topping flagged tasks up to 160k in flag order. `extend` fires only when a flagged task is within 10k of its allotment, and takes only the pool beyond what other flagged tasks still need to reach their floors, up to 192k. Floors are a promise to every hard task; the cap is a bonus for the one that is close.

| Multi-wave run, 120 tasks, 86k per task | augD1 | augD2 |
| --- | --- | --- |
| Time bank, runs 1 and 2 | 94.17, 91.00 | 91.33, 93.17 |
| Budget v2 (v32 harness; exact v33 build) | 98.83, 99.50 | 97.17, 98.67 |
| Budget v2, v33 build, repeat | 93.50 | 94.83 |

Source: report, budget appendix. Four-run means 98.54 vs 92.42 (+6.1), but the repeat of the same build moved 6 points and same-seed runs show SD 5.1 to 5.5, so the gap is under two standard errors; the leaderboard agrees in direction (v33 73.89 vs a v32 mean of 70.14). Tail-chain rules came from a 175-chain study: tasks with no train-passing attempt 1 got 0 rescues from 8 chains, doubted tasks with a long primary chain returned 1.33 points per million tokens, and a chain cut at 60k kept only 18 to 26% of its value, hence the 100k minimum.

**Thinking cap and serving.** A 32k cap at the same 86k budget scored 90.83 vs 96.67 (tasks with no train-passing program 12 vs 2); 8k and 12k were within noise. "At fixed budgets, more Python tries beat longer thinking." The model is pruned to 320 experts ("swap32-cut320": REAP's 384, 32 swapped toward ARC-heavy experts, then cut; 512 down to 320 within noise, 256 scored 62.0). On the hybrid model "the server can reuse a conversation's cache only if the new request extends the old one exactly", and three bugs broke that: the harness dropped blank lines from stored replies, the drafter released an 800-token block per hit, and vLLM never cached decoded linear-attention states with MTP on. Early replays reused 2.7% of the prompt; fixes took it to 84.6%, then about 96%. Throughput went from 120 tok/s (2 lanes) to 639 (scored v33 stack, 32 lanes); 713 is a probe of the later v34 stack. Then it flattened: "doubling serving throughput moved the public leaderboard from 69.2 to 70.1."

**Evolution.** Public 22.92 (unpruned, 2 lanes), 46.39 (REAP-384, 8 lanes), 60.42 (cut320), 71.81 (v13), 70.97 / 72.64 / 66.81 (v32 repeats), **73.89 (v33, budget v2)**, then 77.64 for v34 after the deadline. Kaggle auto-selected v33 and the v32 run at 72.64; one scored 83.47, the team does not say which. The writeup's "version 34" is the notebook version, which is v33 in the report.

**What failed.**

| Change | Result |
| --- | --- |
| Fresh restart when no near-pass by 43k tokens | 79.8 vs 96.7; 0 of 33 restarts rescued |
| Model chooses when to stop iterating | 94.3 vs 96.7 |
| Critic at attempt 1 (35-task subset) | called 16 to 19 right outputs wrong |
| Helper card in the system prompt | +2.3 offline, leaderboard 65.00 vs 69.31 (a helper bug) |
| SFT and GRPO on evaluation-derived tasks | leaderboard 63.5 to 71.4 vs base mean 69.2 |

Source: report, null-results appendix. Fine-tuning did not merely tie: GRPO-6 (63.89) and one SFT model (63.47) sat well below the base.

**Assessment.** The gain is allocation, not intelligence: the same untrained model rose from about 70 to 73.89 public through a budget rule aimed at likely-wrong first answers and decorrelated second attempts. The size is soft (+6.1 offline is about two standard errors, +3.75 public is one submission against an SD near 3), but the direction is backed by three independent signals: loss anatomy, rescue replays, the first-fit curve. It transfers to any coding agent, since TCW is "code that passes the visible tests and fails the hidden ones." Fields Model and Tufa Labs bought decorrelation with parallel solvers from the start; _hans reached the same place by measurement, and the measurement is the part worth copying.

### Rank 8: Ravi Teja Chilakala (83.19)

![Ravi Teja's trust-by-lateness waffle: programs accepted before 32k tokens were right 26 of 28 times, those accepted after 96k only 1 of 8](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-10.webp)

**Sources.** [Writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem), [repo](https://github.com/raviteja1c/arc-agi-2-2026-solution) (MIT-0, notebooks, SGLang diffs, a 44 KB `OPTIMIZATIONS.md`), [submission 20 notebook](https://www.kaggle.com/code/carriem7/1101-sub20-qwen38-flashnext-s64b-par2fix?scriptVersionId=364353181).

"Make the Model Fit. Multiply the Attempts. Recheck the Late Answers." Public 7th (80.56), private 8th (83.19, USD 15k). Where _hans studied allocation, Ravi Teja studied the machine: "attempts are bought with memory, not arithmetic."

**One task, end to end.** ARC Prize's own task prompt plus tools and a skills index. Each attempt first describes the puzzle drawn as pictures (mean 2,348 tokens), then works in a sandbox (60 s per call, 4 GB) with a toolkit whose `summary()` it calls first "in nearly every attempt". A program is accepted only if it reproduces every demo; after the first acceptance a review asks for a different rule that changes the test output. xhigh effort, temperature 1.0, 163,840 tokens per attempt, no per-turn thinking cap. Later attempts are fresh conversations that never see earlier answers, end at their first accepted program and get no review ("bought nothing for 0.14-0.26x of a first pass's tokens"). An output is settled when two accepted attempts agree; at most four.

**Trust by lateness.** Programs accepted before 32k tokens were right 26 of 28 times, after 96k 1 of 8 ("an association with hard tasks, not evidence that longer reasoning causes errors"). First answers were right 76.9% of the time, at least one of four 92.3%. But later attempts rescued 9 of 44 first-attempt misses against 16.6 to 17.3 expected if independent: "Wrong grids repeated at similar rates within and across runs."

**The scheduler** ([sub 20 notebook](https://github.com/raviteja1c/arc-agi-2-2026-solution/blob/main/inference/sub20/1101-sub20-qwen38-flashnext-s64b-par2fix.v2.source.ipynb), MIT-0):

```python
def pick2(o):
    """(4x) attempt_1 and attempt_2 by vote: most accepted attempt-1 votes, then most attempt-1 votes, then first seen
    (attempt order). A rival has no vote, so it fills attempt_2 behind one agreed answer."""
    ranked = sorted(votes_of(o).values(), key=lambda v: (-v[0], -v[1], v[2]))
    return ([v[3] for v in ranked] + [None, None])[:2]


def next_tier(t):
    """(4x) The tier of task t's next attempt, or None once it is settled (every output AGREE: two accepted attempts
    gave it the same grid). Per output: PARTIAL (fewer than two accepted attempts) ranks after the U, L and R second
    attempts (2, G6: every risky task gets its second attempt before any task gets a third); three or more
    candidates (DISTINCT3) with P (3); two disagreeing answers that already fill the two slots (DISTINCT2) last (5)."""
    tiers = []
    for m in range(len(todo[t]['test'])):
        table = list(votes_of((t, m)).values())
        if any(v[0] >= 2 for v in table):
            continue
        if sum(v[0] for v in table) < 2:
            tiers.append(2)   # PARTIAL: after every U, L and R second attempt (G6), before P
        else:
            tiers.append(3 if len(table) >= 3 else 5)
    return min(tiers) if tiers else None
```

`pick2` ranks an output's grids by accepted votes, then all votes, then first appearance; a review's rival rule has no vote, so it lands in slot 2. `next_tier` skips outputs already agreed by two accepted votes, ranks those with fewer than two accepted votes as PARTIAL (2), disagreements as 3 (three or more grids) or 5 (two grids filling both slots), and the task takes its most urgent tier. Second attempts get tiers U (nothing accepted; an errored attempt retries as U), L (accepted after 98,304 tokens), R (rival rule), P (after 32,768), E (earlier): the lateness table turned into a queue. PAR2, the change behind submission 20:

```python
        if (PAR2 and FRUGAL[0] == 0 and time.time() < WRAP_AT and STOP - time.time() >= tail_min_left
                and time.time() - par2_scan[0] >= 5):
            par2_scan[0] = time.time()   # (PAR2) a task's first attempt past PAR2_AT tokens, nothing accepted, alone:
            hard = []                    # its second attempt starts now, beside it, ahead of any new task
            for nm in list(running):
                tid = nm[:-len('_0_harness')] if nm.endswith('_0_harness') else None
                if (tid is None or tid in tail_state or active[tid] != 1 or att_n[tid] >= MAX_ATTEMPTS
                        or cands.get((tid, 0), {}).get('accepted')):
                    continue
                tok = live_calls(nm)[1]
                if tok >= PAR2_AT:
                    hard.append((tok, tid))
            if hard:
                tid = max(hard)[1]               # the longest-running one first
                att_n[tid] = max(att_n[tid], 1)   # its running first attempt is attempt 1; this one is attempt 2
                tail_cls[tid] = 'X'
                par2_scan[0] = 0.0               # the next free worker looks again at once
                await run_tail(http_long, tid)   # (no await before it marks the task running: no double start)
                continue
```

Every 5 seconds a free worker looks for a first attempt running alone with nothing accepted past 65,536 tokens ("about the hardest third") and starts attempt 2 beside it, longest-running first, unless the run is frugal or under 20 minutes remain. A KV gate parks conversations above 90% pool use and admits new ones under 85%; first attempts may start until the last 6 minutes; everything stops at 11 h 45 min. On 249 outputs (single trials) submission 19's schedule scored 215, two-at-once 220, with vote fixes 223: +3.2 points against a run variation of about 2.25, suggestive rather than proven.

**Removing experts by output error.** The NVFP4 export is 135 GB against 96 GB of VRAM, so 128 experts per layer had to go.

![Grouped bar chart: relative output error of a usage-census expert list against an output-error-selected list at 384 experts, about three to six times lower for the selected list on calibration, late tokens and held-out histories](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-34.webp)

| List (384 experts) | Calibration | Late 16k-32k | Held-out |
| --- | --- | --- | --- |
| Usage census | 0.0376 | 0.0404 | 0.0335 |
| Output-error selection | 0.0119 | 0.0072 | 0.0104 |

Source: [`training/keep_c512/README.md`](https://github.com/raviteja1c/arc-agi-2-2026-solution/blob/main/training/keep_c512/README.md), relative squared output error against all 512 BF16 experts. Top-20 KL fell 0.3404 to 0.2475 though the lists share 334 of 384 experts on average. The core ([`fn_expert_choose512.py`](https://github.com/raviteja1c/arc-agi-2-2026-solution/blob/main/training/keep_c512/fn_expert_choose512.py#L130-L207), lines 130-147, MIT-0):

```python
def marginal(p, kept, x, y_full, G, U, D, cost, scale):
    """Add each kept expert's marginal cost (error to y_full when it is also dropped) for this chunk into cost[512]."""
    pv, ids = top_kept(p, kept, TOP + 1)                        # [c, 11]
    Fx = expert_outputs(x, ids, G, U, D)                        # [c, 11, H]
    pF = pv[:, :TOP, None] * Fx[:, :TOP]
    pz = pv[:, :TOP]
    S10, Z10 = pF.sum(1), pz.sum(-1, keepdim=True)
    base = ((S10 / Z10 - y_full) ** 2).sum(-1)                  # [c]
    pre, suf = torch.cumsum(pF, 1), torch.flip(torch.cumsum(torch.flip(pF, [1]), 1), [1])
    prez, sufz = torch.cumsum(pz, 1), torch.flip(torch.cumsum(torch.flip(pz, [1]), 1), [1])
    zero = torch.zeros_like(pF[:, 0])
    p11, F11 = pv[:, TOP:TOP + 1], Fx[:, TOP]
    for k in range(TOP):
        Sk = (pre[:, k - 1] if k > 0 else zero) + (suf[:, k + 1] if k + 1 < TOP else zero) + p11 * F11
        Zk = (prez[:, k - 1:k] if k > 0 else 0.0) + (sufz[:, k + 1:k + 2] if k + 1 < TOP else 0.0) + p11
        d = ((Sk / Zk - y_full) ** 2).sum(-1) - base
        cost.index_add_(0, ids[:, k], d.double() * scale)
```

Per token, the top 11 kept experts are taken; `base` is the error of the renormalized top-10 output against the full 512-expert output `y_full`. Prefix and suffix sums give, for each winner k in one pass, the output with k removed and the 11th expert promoted (`Sk / Zk`); the extra error is charged to k. The cheapest experts are dropped in rounds of 32, 32, 32, 16, 16, recomputing after each. Usage is the wrong proxy because a rare expert can be the one that writes code: the prose-only census list produced 16 broken answers on a 24-puzzle tool-call probe against 3 for the full model. GPTQ re-rounding of the kept experts then cut MoE output error 63.5% and top-20 KL from 0.258 to 0.194: the pruned model sits closer to full precision than the unpruned export, without training.

**Host all-reduce and drafter.** Two L4s share each PCIe Gen3 uplink, so NCCL stages all-reduces through host memory anyway. Ravi's `sm_reduce` has GPUs store int8 partial sums to pinned host memory, CPU threads add them in rank order, and GPUs read back: 193.3 µs against NCCL's 505.3 at 144 rows, and 8 threads instead of 4 cut it to about 34 ms of a 145 ms step at 64 conversations. It is lossy (drift 1.12-1.14x an exact reordering) and fragile ("One busy Python loop on a reducer core doubled a call"); the code sits in a 1 MB diff, so it is not excerpted. A fine-tuned DFlash2 drafter added +2.3% tokens per verify step (2.775 to 2.840), with more draft data worth only +0.0126. Concurrency climbed 1, 12, 16, 24, 48, 64 ("compute never set the count; the index did"); the notebook's public-eval bench decoded 975.8 tok/s with 63 running, not a scored-run figure. The finals were submission 18 (census list, 48 conversations, 78.19 public) and 20 (selected list, 64, 80.56); which scored 83.19 is not stated.

**What failed.** Forced peer-to-peer (about 3x slower), SGLang's host offload (-23 to -25%), an FP8 output head (15 of 19 hard tasks vs 16), 352 experts (57 of 78 vs 61), 80 conversations (slower per step), second attempts shown the first answer, transposed attempts, six prompt variants. An offline vote lost 3.8 points against any-of-four.

**Assessment.** Most of the score came from serving more attempts per hour; the clean single changes (+18.47 for one conversation per task, +20.69 for the move to Flash-Next) dwarf the scheduler's +3.2. Pruning by layer output error rather than routing counts transfers beyond Kaggle, and the host all-reduce fits exactly the cheap PCIe boxes without peer-to-peer. The weak spot is the one the author names: later attempts are correlated with first ones and deliver about half their independent value. _hans (stop at first fit, replace attempt 2) and Ravi Teja (start attempt 2 early beside a stuck attempt 1) answer the same correlation problem two ways.

### Rank 9: S & M & N & S & Y (82.50)

![Two independently developed harnesses side by side: pass 1 with PNG grids, xhigh effort and a train check, pass 2 with text grids, medium effort and no check; grids both passes agree on rank first](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-11.webp)

**Sources:** [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup) · [repo, MIT](https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2) · [notebook](https://www.kaggle.com/code/shiiin9/arc-agi-2-9th-77-36?scriptVersionId=364168456). Public: 9th, 77.36.

One clean idea: **two independently developed harnesses**, one per pass, so attempt 2 does not share attempt 1's blind spots. The repo is a post-competition rebuild (one commit) with harnesses, prompts, scheduler and vote; the custom vLLM server (task slots, INT4 KV, 3-bit kernels) is **not** in it.

**One task, end to end.** Pass 1 shows grids as PNGs only (about 64 visual tokens each), xhigh effort, temperature 1.0, an 8,192-token thinking cap per turn, the remaining budget shown each turn, and up to 2 candidates; writing `transform1.py` auto-runs it on every train pair. Pass 2 never sees pass 1: up to 4 train pairs as text, medium effort, temperature 0.7, 64 turns, one candidate, no check, and a prompt demanding one `solve(grid)` applied unchanged to every raw input. The submission is rewritten after every tool call, so a cut conversation still scores.

![Rank 9's two-pass schedule over 12 hours, illustrative: every task's pass-1 vision conversation is admitted first in shuffled order, its pass-2 text conversation queues behind in pass-1 completion order and never overlaps it, admission stops at 11 hours and solving at 11 h 59 min](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-32.webp)

The scheduler (MIT, [scheduler.py L51-93](https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2/blob/main/src/arc2_solver/scheduler.py#L51-L93), abridged):

```python
    def __init__(self, task_ids: list[str], *, shuffle_seed: int = 201) -> None:
        ordered = sorted(task_ids)
        random.Random(shuffle_seed).shuffle(ordered)
        self._pass1_queue: deque[ScheduledJob] = deque(
            ScheduledJob(job_id=f"{tid}__pass1", task_id=tid, pass_number=1) for tid in ordered
        )
        self._pass2_queue: deque[ScheduledJob] = deque()
        ...
    def next_job(self) -> ScheduledJob | None:
        """Pop the next admissible job (Pass 1 priority, then Pass 2 in Pass 1 completion order)."""
        for queue in (self._pass1_queue, self._pass2_queue):
            for _ in range(len(queue)):
                candidate = queue.popleft()
                if candidate.task_id not in self._active_tasks:
                    self._active_tasks.add(candidate.task_id)
                    return candidate
                queue.append(candidate)
        return None

    def mark_complete(self, job_id: str) -> None:
        """Record completion of `job_id`; if it was Pass 1, enqueue the task's Pass 2."""
        task_id, pass_number = split_job_id(job_id)
        self._active_tasks.discard(task_id)
        self._completed_jobs.add(job_id)
        if pass_number == 1:
            self._pass2_queue.append(
                ScheduledJob(job_id=f"{task_id}__pass2", task_id=task_id, pass_number=2)
            )
```

A seeded shuffle makes order reproducible but blind to difficulty. `next_job` drains pass 1 first and skips tasks with a live conversation, so passes never overlap. Pass-2 jobs are born only in `mark_complete`, so easy tasks get their second opinion earliest. No per-task budget: unlike Majkel1337's points-per-token repeats or _hans's doubt-based allocation.

The vote (MIT, [voting.py L147-182](https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2/blob/main/src/arc2_solver/voting.py#L147-L182)):

```python
            pool = votes.setdefault((task_id, index), {})
            for slot in (1, 2):
                grid = query.get("candidates", {}).get(f"attempt_{slot}", {}).get("grid")
                if not valid_grid(grid):
                    continue
                key = json.dumps(grid, separators=(",", ":"))
                entry = pool.setdefault(
                    key,
                    {
                        "grid": grid,
                        "passes": set(),
                        "finished": set(),
                        "first": set(),
                        "order": (pass_num, slot),
                    },
                )
                entry["passes"].add(pass_num)
                if is_finished(record):
                    entry["finished"].add(pass_num)
                if slot == 1:
                    entry["first"].add(pass_num)
                entry["order"] = min(entry["order"], (pass_num, slot))
    ...
            ranking = sorted(
                pool.values(),
                key=lambda e: (-len(e["passes"]), -len(e["first"]), e["order"]),
            )
            selected: list[Grid] = [entry["grid"] for entry in ranking[:2]]
            if len(selected) == 1:
                selected.append(selected[0])
```

Grids keyed by compact JSON merge across passes. The sort key is the policy: passes agreeing, then passes ranking it first, then earliest (pass, slot), so pass 1's first candidate breaks ties. `finished` is recorded but unused; a lone candidate is duplicated.

**Ablations.** No numbers published. In comments the team says ablations on most harness differences left "both close to their own local optima," with no task group favouring either; context helped steadily "up to around 192k tokens"; image size made no difference. Their two submissions (77.36 vs 74.72 public) differ by a tool-import fix, within leaderboard noise.

**Configs and budgets.** REAP50 Flash-Next (256 of 512 experts), W4 on disk converted to 3-bit at load; INT4 KV, about 4.7M tokens; prefix caching off, each conversation keeping a retained slot; TP4 plus EP4; up to 240 slots, 100 active steady; speculative decoding off; about 700 tok/s, 25.97M tokens per run; admission stops at 11 h; no training. Evolution: an earlier 100k-context setting raised to 256k. Nothing is reported as failed.

**Assessment.** Two unablated gains: the most aggressive compression in the top 10 bought a 4.7M-token pool and 262k conversations ("Throughput increases were driven by having more concurrent conversations decoding at the same time"), and the second harness bought an attempt 2 with different failure modes, with no second model or training. Its weakness is the one _hans measured: two harnesses on one model share its train-consistent errors, a weaker signal than nvbanana's grid model against a coding agent. Turning off speculative decoding and prefix caching bet that concurrency, not per-stream speed, binds at 240 conversations; 82.50 says the bet was close to right.

### Rank 10: guoqin gu (82.36)

![guoqin gu's data engine as a funnel: about 0.96B rollout tokens over 26,103 episodes pass hard gates and a twice-run rubric judge to leave 275 traces of 9.8M tokens, while the public score climbs 72.64, 74.72, 75.69, 76.39 along the distillation chain](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-36.webp)

**Sources.** A paper-track writeup, ["Rollout at scale, then judge"](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794191757972) ("ARC-AGI-2 Public LB 12th Solution"), and the public [notebook](https://www.kaggle.com/code/guoqingu/arc-agi-2-submission-qwen3-8-flash-next-harness) (76.39 public). No repo. The writeup sits in the paper track, which is why the ARC-AGI-2 writeup list shows none.

**What.** A REPL agent ("the model writes Python against the train pairs, runs it, verifies, submits") on Flash-Next pruned to 384 experts with INT4 (W4A16, group 128, AutoRound) routed experts: 13.5 GB of weights per GPU, room for 12 concurrent agents. Compression cost 5 points (0.749 pass@2 on public eval vs 0.799 for the full model through an API), and the entry buys them back by distilling the BF16 512-expert model into the compressed one in its deployed format. The data engine: 28 rollout runs over a 5,724-task pool (about 0.96B tokens, 26,103 episodes), hard gates (attempt 1 exactly right, clean submit, context at most 96K), then a Claude Haiku/Sonnet rubric judge run twice per trace (rule induction and code generality weighted highest, six vetoes such as hard-coded answers or guessing between candidates; accept only if both runs score at least 85). Yield: 275 traces, 9.8M tokens, "a 1:100 yield by tokens". Loss: forward KL to the teacher's top-20 plus 0.1 x CE, through a rank-8 LoRA on layers 12-35 that dequantizes, adds the delta and rounds back to INT4 with the checkpoint's own scales; only `qweight` is rewritten, so inference has no LoRA branch.

| Model | Data | Validation KL | Kaggle (120) | Unseen-93 | Public LB |
| --- | --- | --- | --- | --- | --- |
| pruned + INT4 (start) | none | 0.0352 | 0.749 | 0.762 | 72.64 |
| kd-v1 | 49 traces | 0.0319 | 0.761 | 0.762 | not submitted |
| kd-v2 | +102 | 0.0309 | not stated | not stated | 74.72 |
| kd-v3 | 275 (9.8M tok) | 0.0302 | 0.782 | 0.791 | 75.69 |
| **kd-v4e** | +38 in-format | 0.0301 | **0.807** | **0.810** | **76.39** |
| full model via API | none | not stated | 0.799 | 0.794 | not submitted |

Source: the writeup, §4 (two seeds on public eval).

**Why it worked.** The defect is narrow: "we are correcting a quantization defect in a known subspace, not teaching a new skill." The teacher supplies a full distribution at every position ("filtered traces are states to visit, not labels to copy"), so 275 traces suffice. The judge vetoed 19.5% of correct, gate-passing traces, 17.6% for lucky guessing between candidates: "the agent does not cheat, it gambles." The alternatives failed: CE fine-tuning on correct traces dropped 0.713 to 0.65-0.68, and a BF16 LoRA re-quantized afterwards was erased (delta about 0.008 of the weight norm against re-rounding shifts of about 0.097).

**Assessment.** The chain is monotone in KL and on four consecutive leaderboard days (+3.75 public), but each step is within one or two leaderboard SDs and the harness changed slightly each day, so per-step attribution is soft; the strong claim is the endpoint matching the uncompressed model on 93 unseen tasks (0.810 vs 0.794, "within noise"). The judge's own value is untested ("the missing ablation"), and harness details (attempts, budgets, tok/s) are not stated. It is the only top-10 gain that comes from training, and the opposite bet to _hans, whose SFT and GRPO all landed below base: distilling toward the uncompressed teacher repairs compression, learning from the model's own successes did not. The reusable piece, as the author says, is "the engine that produces its data."

## 5. Ranks 11 to 20, grouped by approach

Below the prize line the field splits three ways: training-free Flash-Next agents, DeepSeek-V4.1-Flash squeezed onto four L4s, and one post-trained dense model. Two teams published real code, Domdolus Tolus (11) and V | A | M (20); three published nothing.

### Training-free Flash-Next agents

#### Domdolus Tolus (11, 81.94)

**Sources:** [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution), [notebook](https://www.kaggle.com/code/darrenamadeusmartin/domdolus-tolus-arc-agi-2/), the [pivotools harness](https://github.com/gutfeeling/arc-agi-2-submission) (MIT) and its [blog post](https://pivotools.github.io/pivotools-quarto-blog/posts/agentic_coding_arc_agi/), the [GSQ-RCO checkpoint](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).

**What pivotools is, and what Domdolus added.** Upstream pivotools is a **text-only, single-attempt** API harness ("The solver only produces one attempt"): grids as text, the puzzle preloaded into a stateful IPython session as `puzzle`, a final `solution(grid)` re-run on the training pairs. The images-only input, the re-ask and recovery messages, the two-try scheduler and the diverse attempt 2 are all Domdolus's own, patched in inside the notebook and dated by "session" comments (13 to 22).

**Pipeline, one task.** The first message gives grid sizes only, then one PNG per training pair (input left, output right, 16 pixels per cell) and one per test input: "Use the images for overall shape, symmetry and layout, and code (`puzzle`) for exact values." Flash-Next at `xhigh` works in the REPL, nudged by a thinking-cap note, budget notes and the rule "Never verify a rule cell by cell in your thinking: check() does that exactly and costs far fewer tokens." Every function passed through `check()` is recorded with its test output. A review note precedes acceptance; recovery messages fire if the final program fails a fresh-session check. Each task gets two independent tries of up to 200k tokens, 70 runs at a time, the context cut back to 49,152 tokens once it reaches 65,536.

**The model fit.** Domdolus kept **all 512 experts** and paid in bits: GSQ Q2_0 (2.40 bits per weight on average), chosen over IQ2_XS because it "avoids the quantization formats that rely on large lookup tables" and maps to a plain 2-bit kernel. On the card, Q2_0 keeps zero-shot accuracy (101.4% recovery) but loses about 4 points of task average (89.07 versus 93.12 BF16) and 6.3 on LiveCodeBench v6, the column that matters for a coding agent. KV went to 4 bits with Hadamard-rotated keys, decode context parallelism 2 and 30 GiB host offload: about 4.4M KV tokens for 70 tasks. vLLM 0.31.0 at TP 4, `MTP_TOKENS = 0` (**no speculative decoding**), an 11 h 55 min budget, about 30M tokens per run (team estimate), about USD 350 spent, code "almost entirely written by Claude Opus 5.5".

**Why a REPL: the pivotools ablation** (ARC-AGI-2 public eval):

| Model | Plain CoT | Agentic Coding |
|---|---|---|
| GPT OSS 120B (high), 120 puzzles | 6.11 % | 26.38 % |
| Minimax M2.1, 120 puzzles | 3.06% | 10.56 % |
| GPT 5.2 (xhigh), 107-puzzle subset | 59.81 % | 73.36 % |

*Source: [pivotools blog](https://pivotools.github.io/pivotools-quarto-blog/posts/agentic_coding_arc_agi/); cost per puzzle roughly doubles or more.*

The weaker the model, the larger the multiplier (4.3x for GPT-OSS, +13.5 points for GPT-5.2): "agentic coding exposes additional fluid intelligence already present in these models".

**Evolution: the public-board log** (single runs, from the [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution)):

| Change | Public LB |
|---|---|
| First submission; transposed and mirrored reruns | 51.67; 65.14 |
| Grids as text versus images only | 58.75 versus 66.81 / 65.42 |
| 4-bit KV; harness fixes | 66.25; 71.53 |
| Informed try 2 + RAM offload off | 59.72 |
| 64k window + 3 plain tries; 2 tries of 150k | 78.47; 82.08 / 80.00 |
| Final submission, five runs | 83.47 / 72.36 / 74.58 / 79.19 / 78.06 |

Read the last row first: identical code spans **72.36 to 83.47**, an 11.1-point range (mean 77.5). Images over text (about 8 points) sits inside it and is believable mainly because Tufa's controlled sweep found the same sign (text only -6.2). The informed-try-2 row is confounded with RAM offload; the notebook's verdict on that variant is "RTX: no measurable effect".

**Code: the pivotools loop Domdolus kept** ([`solver.py`](https://github.com/gutfeeling/arc-agi-2-submission/blob/main/src/arcagi2/solver/solver.py#L138-L173), MIT). The agentic turn:

```python
            logger.info("Running interleaved thinking solver")
            code_solution_result = await code_solution_turn.run(
                prompt_template_vars={
                    "puzzle": puzzle_to_text(
                        puzzle_json,
                        markdown_level=2,
                        separator="\n\n",
                        include_test=True,
                        include_all_tests=True,
                        include_solutions=False
                    ),
                },
                save_to_dir=output_folder,
                initial_code=[f"puzzle={repr(get_copy_without_solutions(puzzle_json))}"],
            )
```

- `puzzle_to_text(...)` writes every grid into the prompt as text; Domdolus replaced this with sizes plus images.
- `initial_code` preloads `puzzle` as a Python dict, so the model indexes exact values instead of copying them from context. `REPLToolWithProtection` rejects any cell that reassigns or prints the whole dict; Domdolus tightened its regexes.

The gate:

```python
            solution = code_solution_result.solution

            score_on_training_examples = await solution_works_on_training_examples(
                sandbox_cls=config.sandbox_cls,
                puzzle=puzzle_json,
                solution=solution,
                max_retries=config.max_retries,
                base_delay=config.base_delay,
                delay_multiplier=config.delay_multiplier,
                max_delay=config.max_delay,
                max_backoff_retries=config.max_backoff_retries,
                timeout=config.code_timeout,
                **config.sandbox_kwargs,
            )

            save_json(score_on_training_examples, output_folder / "score.json")

            if not all(score == 1 for score in score_on_training_examples):
                logger.info(f"Solution does not work on all training examples. Returning submission data with None for attempt_1.")
                return {puzzle_id: submission_data}
```

- The `solution` is re-run on every training pair in a **fresh sandbox**, so state the model set by hand cannot make it pass; the retry arguments cover sandbox failures, not a re-ask.
- One failing pair and the task gets no answer. Domdolus kept the train-all rule but replaced "no answer" with a recovery message and filled slot 2 from other candidates.

**Attempt 2, as pseudocode** (the notebook has no licence, so this paraphrases `write_submission` rather than copying it):

```python
# pseudocode, paraphrased from the Domdolus notebook (no licence stated)
for task in test_tasks:
    for i, test_input in enumerate(task.tests):
        cands = [final answers of try 1 and try 2, in round order, malformed grids dropped]
        cands += [test output i of every check()-recorded function,
                  ranked by training pairs right, then share of training cells right]
        attempt_1 = cands[0] if cands else None
        attempt_2 = first c in cands whose grid != attempt_1
        write attempt_1, attempt_2 (an empty slot becomes [[0]])
```

An abandoned function that fits some training data is still a hypothesis, reusable at zero tokens; when both tries agree, it fills attempt 2 "to enforce diversity".

**Assessment.** The gain comes, in decreasing order of evidence, from the stateful REPL, images instead of text, and two long tries with a free diverse attempt 2. The model fit is the instructive contrast: ranks 1 and 2 pruned to 320 and 307 experts at 3 to 4 bits, Domdolus kept 512 at 2 bits, and V | A | M below found on DeepSeek that "expert count matters more than bits"; Domdolus is the Flash-Next data point that agrees. The fragility is the 11-point run spread, larger than most logged changes, so the log shows what was tried, not what worked. Transferability is high: an open MIT harness plus a few hundred lines of prompt and scheduling.

**tascj (14, 81.11)**: "I never really started working on the ARC AGI problem itself." Off-the-shelf NVFP4 Flash-Next with MTP scored 83 to 87% pass@2 locally, and over four days Claude Opus 5.5 optimised throughput (PP4 to TP2 by PP2 because decode is bound by expert-weight reads, host KV, int8 GDN state, FP4 KV) to **110 sessions at 1,000+ tok/s**. Its budget arithmetic is worth copying: at 61k tokens per run and 11 usable hours, one run per task needs 370 tok/s, two need 740. Only the [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/14th-place-solution) is public.

**ArcVN (15, 80.69)** reimplemented the Codex CLI prompt and tool in Python around INT4 Flash-Next pruned to 480 experts, with a stop hook checking every train pair (up to 3 repairs) and an alternative-predictions file as attempt 2. Private score tracked the share of workload finished in 12 hours (69% gave 74.58, 95 to 100% gave 80.69), while public-board choices flipped sign on private. Only the [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis) and notebooks are public.

**復活の混テキスト (18, 78.06)** added a self-audit: a no-thinking request estimates the probability the answer is wrong, and at 0.3 or more the agent seeks a second rule in the same sandbox (6.8k tokens versus 43.8k for a new conversation), fixing 16 of 137 wrong tasks; 150 streams without a drafter reached 560 tok/s, judging compression by "accuracy per token, not accuracy". Their paper-track entry, [Tokens Are Progress](https://github.com/pomcho555/arc-prize-2026-tokens-are-progress) (no licence file; [writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793937077113)), reports 73.47 on ARC-AGI-2 and 46.20 on ARC-AGI-3; [pseudorca](https://github.com/pomcho555/pseudorca), "an experiment ledger ... whether a change beats the noise", is probably their tracking tool (my inference).

### DeepSeek instead of Qwen

**Datatech Club (13, 81.39)** fit DeepSeek-V4.1-Flash (about 552B backbone plus a 196B Engram table, 748B in all; 384 experts per layer) by keeping 6,178 of 15,360 routed experts in three tiers averaging 2.54 bits, scored on harness traces with structural tokens protected (unprotected pass@1 at about 192 experts: 24.2 versus 75.4). A LoRA recovery fine-tune on five layers took pass@2 from 82.1 to 86.8, above the full model's 86.4. The harness asks for "the rule by looking, not by programming", with 100k output tokens per task; one attempt takes a median 2.9 hours across 80 lanes, so only 29 of 240 tasks get a second pass. Also written up for the paper track as [Fit the Whale In](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794102342077); no repo beyond the [notebook](https://www.kaggle.com/code/quarkliu/ds41-l4-sub14e).

#### V | A | M (20, 76.67)

**Sources:** [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash), [repo](https://github.com/hav4ik/arcprize2026-arcagi2) (Apache-2.0, 81 experiments), [fixed NVARC data](https://huggingface.co/datasets/livobereshka/nvarc-fix).

**Evolution.** The [README](https://github.com/hav4ik/arcprize2026-arcagi2#results) logs the season on the public board: NVARC Qwen3-4B as released 28.47, retrained on fixed synthetic data 35.97, a LLaDA-8B router 36.94, Qwen3.8-27B chain of thought behind the router 50.14, then the **pruned DeepSeek-V4.1-Flash tool agent 76.25**. The whole trained-model line bought 22 points; ten days on DeepSeek bought 26 more.

**Pipeline, one task.** DeepSeek-V4.1-Flash-1017 (748B parameters) pruned to **128 of 384** experts in each of 40 MoE layers, 2-bit GPTQ, Engram trimmed to 64 GiB of host RAM, 131 GB in all. Each attempt gets 80k output tokens (40k soft, 64k per turn), two attempts per task. The model hands its answer over with `submit_answer(expr)`, "93% of answers arrive that way"; without it "116/668 attempts end without a parsable grid and burn 34% of all output tokens". The host then re-runs the program on the training inputs and submits the top two distinct grids.

**Ablation: how far can you prune?**

| tool harness, 120 tasks / 167 pairs x 2 attempts | pass@1 | pass@2 | mean out tokens | Python-error calls |
|---|---:|---:|---:|---:|
| full model (DeepSeek API, E030) | 74.5% | 84.9% | 27.4K | 2.3% |
| **tool E128 2-bit GPTQ** | **72.8%** | **82.5%** | 35.2K | 14.2% |
| tool E96 2/3-bit GPTQ, 40-turn cap | 64.9% | 75.8% | 30.5K | 37.4% |

*Source: [E043 README](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/experiments/E043_dsv41_real_pruning/README.md).*

"E128 is within the 2-3 pp noise band of the full model ... It costs +28% output tokens." What moves is Python errors, and "Pruning causes the remaining tool errors; quantization doesn't": typos like "coms for comps, scpy for scipy". On dev NLL, 72 experts at native precision (+22.2%) are worse than 128 at 2 bits (+12.1%): "Expert count matters more than bits."

**Reconciling pass@2.** The post previously gave "81.4 versus 85.1 full". The repo's E043 (above) gives **82.5 versus 84.9**: shipped E128 self-hosted against the full model via API, 120 public-eval tasks. The 81.4 is E066, a same-box rerun of the submitted model; the 85.1 is not in the repo and comes from the writeup. Both pairs mean 2.4 to 3.7 points lost, inside the team's noise band (2 to 3 points in E043, about 7 "across setups" in E069).

**Why weight tool-call tokens.** They are "~6% of generated positions", so a plain contribution score spends its keep budget on thinking tokens. At 128 experts, weight 10 cost overall NLL (5.9% to 7.9% above full) and raised valid first-turn calls from 20 to 22 of 25; at 72 experts it decides whether the agent works at all (figure 35).

![Bar chart of valid first-turn tool calls out of 10 for pruned DeepSeek-V4.1-Flash: the full model 9, 72 experts with a plain score 0, protecting 16 tool experts 8, tool-token weight 10 gives 2, weight 30 gives 10, 64 experts at weight 30 gives 10, 48 experts at weight 30 gives 0](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-35.webp)

**Code: the pruning score** ([`special_stats.py`](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/experiments/E043_dsv41_real_pruning/scripts/special_stats.py#L84-L105), Apache-2.0):

```python
def cmd_select(a):
    from reap_aggregate import scores
    z = np.load(a.stats)
    base = scores(z, a.score, a.decoder_gen_only)
    sp = np.load(a.special)["A"]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.weight:  # smooth alternative: contribution total + (w - 1) x tool-block contribution
        assert a.score == "contrib"
        base = base + (a.weight - 1.0) * sp
    for e in a.experts:
        keep = np.zeros((L, E), bool)
        for li in range(L):
            prot = np.lexsort((np.arange(E), -sp[li]))[: a.protect]
            keep[li, prot] = True
            rest = np.lexsort((np.arange(E), -np.where(keep[li], -np.inf, base[li])))
            keep[li, rest[: e - a.protect]] = True
        assert (keep.sum(1) == e).all()
        tag = f"{a.score}{'_dec' if a.decoder_gen_only else ''}_sp{a.protect}{f'_w{a.weight:g}' if a.weight else ''}_e{e}"
        np.save(out / f"keep_{tag}.npy", keep)
        cov = float((sp * keep).sum() / sp.sum())
        print(json.dumps({"mask": tag, "special_contrib_kept": round(cov, 3)}))
```

- `base` is a REAP-style contribution score per (layer, expert) on the model's own tool rollouts on ARC training tasks ("never the 120 eval tasks for pruning"); `sp` is the same score on tool-call-block targets only.
- `base + (w - 1) * sp` makes tool tokens count `w` times: smooth up-weighting. `a.protect` is the hard alternative, reserving the top tool experts outright (figure 35's "protect 16" row); `rest` fills the remaining slots by `base`.
- The assert enforces exactly `e` experts in every layer, a uniform budget unlike Datatech's three tiers; `special_contrib_kept` is the screening diagnostic.

**Code: the host-side re-run** ([`train_check.py`](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/evals/train_check.py#L221-L237), Apache-2.0), zero model tokens:

```python
    t0 = time.monotonic()
    outs = [grid_hash(p["output"]) for p in session.train]
    n, ph = len(outs), grid_hash(pred)
    paths = []  # (train_ok, priority, name)

    def score(preds):
        return sum(a == b for a, b in zip(preds[:-1], outs))

    def constant(preds):
        return reject_constant and all(p == ph for p in preds[:-1]) and ph not in outs

    def done():
        return any(k == n for k, _, _ in paths)

    data = probe(session, code, ph)
    if data.get("expr") is not None and data["expr"][-1] == ph and not constant(data["expr"]):
        paths.append((score(data["expr"]), 3, "expr"))
```

- `outs` and `ph` are hashes: "Only hashes of outputs leave the sandbox; the test output never enters it (the host compares)."
- `probe` re-evaluates the submitted expression in the attempt's own sandbox with `test_input` rebound to each training input, and the path counts only if its last prediction reproduces the submitted grid, so the check tests the program that produced the answer. Failing that, it falls through to the last answer-assigning cell, any one-argument function, then a full transcript replay.

The ranking that consumes the labels ([`ranked_answers`](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/evals/train_check.py#L289-L300)):

```python
def ranked_answers(recs, k=2):
    """Kaggle answer selection for one test pair: attempts ranked by train_pass (True first), then attempt
    order; the top-k distinct non-empty predictions."""
    order = sorted((r for r in recs if r.get("pred") is not None),
                   key=lambda r: (r.get("train_pass") is not True, r["attempt"]))
    out = []
    for r in order:
        if r["pred"] not in [o["pred"] for o in out]:
            out.append(r)
        if len(out) == k:
            break
    return out
```

- Train-passing attempts first, then earlier attempts; untraceable answers are ranked behind, not dropped; distinct grids only. The report's verdict: the check "is a good ranker but a poor gate: P(correct | train pass) = 84% (217/259)", and "coverage, not selection, is the limit".

**What failed.** Below 128 experts the tool harness collapsed: "pass@1 29% (E72), 18% (E64) and 0% (E48), vs 66% for the full model", even where figure 35's probe looked healthy. A 64k hard cap cost 7.0 points; thinking-off turns lost "26-45 pp on dev"; a "time is up, submit now" turn rescued 0 of 22 answers. Images lost 5.4 to 5.8 points, but those runs had a bug making image attention bidirectional. Engram MXFP4 versus FP8: "No measurable effect." SFT-QAT: the writeup reports tool-call errors falling from 15% to 6.4%, yet repo E069 scored it 80.0 pass@2 against 81.4, "A tie"; "we didn't have enough time to beat the pruned model with SFT-QAT".

**Assessment.** The gain is the model swap, and pruning made it fit at a 2.4 to 3.7 point cost. The transferable idea is the scoring: when pruning a model to run an agent, score experts on the agent's own traces and up-weight the few tokens whose failure breaks the loop; okiek and Datatech reached the same idea independently. The rank is explained by throughput: about 320 tok/s on a 4xL4 replay against roughly 700 to 1,240 for the Flash-Next leaders, plus 28% more tokens per attempt, so fewer attempts finish, which is ArcVN's lesson exactly. The repo is the most honest artefact in the band: confidence intervals on comparisons, a stated noise band, negative results kept.

### A post-trained dense 27B

**rabbithole (12, 81.81)** distilled an unnamed large internal teacher's multi-turn trajectories over 44,975 tasks into Qwen3.8-27B, then ran RLAIF with a length penalty for about 15% lower inference cost; the student scored 92.44% pass@2 on public eval (the overlap audit is flagged "open"). SGLang with a KV-pressure admission policy and a domain-trained DFlash2 drafter ran at 420 tok/s; leaving vLLM took them from 50.42 to 70.42 public. Beyond the [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution) and [notebook](https://www.kaggle.com/code/yuhuake240506/arc2-s539-c14-m60-s800-local32k-sanity2-1101) nothing is public, so teacher and data stay unverifiable.

### No writeup

この遥かなる旅路に祝福を (16) and Youssef Nader (17) published nothing for this track.

**Daniel Franzen (19, 77.64)** published no ARC-AGI-2 code or writeup, but his artefacts sit under several entries above. They are **reshards of unpruned checkpoints**, not pruned ones: [Intel's W4A16 Flash-Next](https://www.kaggle.com/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround) (181 GB; rank 3's notice: "resharded, weights unchanged"), albucino's [INT4 MTP drafter](https://www.kaggle.com/models/dfranzen/albucino-qwen3-8-flash-next-drafter) and [W4A16-FP8PLE](https://www.kaggle.com/models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple). Teams pruned them themselves: _hans (7) to 320 experts, using the drafter for 3-token speculation; rank 3 loaded the same two models; nvbanana (6) adapted his [ARChitects 2024](https://github.com/da-fr/arc-prize-2024) loader and decoder. The same models power his [ARC-AGI-3 Milestone 2 notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution) ([code](https://github.com/da-fr/arc-agi-3-solution), Apache-2.0), which his [site](https://da-fr.github.io/) says he won solo; that his ARC-AGI-2 entry used them is plausible but not stated.

**Assessment.** His rank-19 score is the least informative number in this band and his reshards among its most used artefacts: an early, loadable full checkpoint plus matching drafter shaped the top 10 more than his own entry did.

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

**Concurrency first.** okiek measured throughput scaling as running sessions to the power 0.95. Sessions per team: 28 (Majkel), 32 (_hans's scored stack), 48 (okiek), 64 (rank 3, Ravi Teja, V | A | M), 80 (Datatech), 110 (tascj), 128 (Fields), 150 (復活の混テキスト), up to 240 slots (rank 9).

**Keep sessions alive across tool calls.** A stock server re-prefills the whole history after each tool call. Teams kept sessions server-side (okiek: prompt processing 6.1 to 0.2 tokens per generated token), fixed prefix caching on the hybrid architecture (_hans from 2.7% replay reuse to about 96%, nvbanana 36% to 89%), checkpointed linear-attention state so hits are exact, and parked idle sessions' KV in host RAM.

**Speculative decoding where it pays.** 11 of 16 used a drafter: Fields' DFlash about 2.9 accepted drafts per cycle of 4, Majkel's MTP 2.8 of 3, okiek raised MTP acceptance from 2.75 to 3.01 by fine-tuning on rollouts (+6.1%). Three dropped it: rank 9 (more sessions instead), 復活の混テキスト (draft state took 25% of KV), V | A | M (n-gram drafts at 1.16 to 1.27 tokens per step). With KV binding, a drafter is a trade, not a free win; see [speculative decoding](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify).

**Communication through host memory.** PCIe peer-to-peer on these boxes ran 0.8 to 4.6 GB/s versus about 6.6 GB/s to host (okiek), so teams reduced through host memory: Ravi Teja's 8-bit all-reduce on CPU threads, okiek's custom host-memory all-gather and reduce-scatter (+8.6% over NCCL), Datatech's int6, rabbithole's FP32-accumulated host sum (29 to 42% faster). V | A | M saw int8 lower the score and stayed lossless.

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

Columns are the 16 private ranks with a writeup on the track's forum (rank 10's paper-track entry came to light later and is not in the figure); "?" means not stated. Counts recounted from the cells:

| Technique | N of 16 | Not stated (rank) |
|---|---|---|
| Multiple independent attempts per task | 16 | |
| Python coding agent checked on demonstrations | 15 | 14 |
| Weights at 4 bits or lower | 15 | |
| Host-RAM offload of KV or sessions | 14 | 5, 15 |
| Qwen3.8-Flash-Next in the final | 13 | |
| Expert pruning | 13 | 14 (rank 11 kept all 512) |
| Speculative decoding | 11 | 6 (rank 11 ran none) |
| KV cache below 8 bits | 8 | 3, 8, 13, 20 |
| Vote across attempts | 7 | 5, 12, 14 |
| SGLang engine (others vLLM) | 6 | |
| Trained solver weights shipped | 5 | |
| Review or refine stage after a first answer | 5 | 12, 14 |
| Per-task test-time training | 1 | |

The top five rows are table stakes. Below them are real choices (drafter or more KV, vote or trust independence, train or not), and none separates the top four from ranks 5 to 15; the top four share throughput, independent attempts and careful token allocation.

## 13. What did not work

![Run-to-run noise: the same notebook read 72.36 to 83.47 public across five runs for rank 11 and 83.89 to 88.06 private across four runs for rank 3, against 0.83 points per private task](/imgs/blogs/kaggle-arc-agi-2-2026-solutions-18.webp)

- **RL for accuracy on Flash-Next:** Fields (pass@1 -3.8), Tufa (nothing), okiek (ten failed variants), _hans (GRPO and SFT models 63.89 and 63.47 public against a base mean of 69.2), Datatech (RFT, GRPO, OPSD), 復活の混テキスト. The RL that helped trained only what compression damaged (okiek) or targeted length (rabbithole, Fields).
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

Ranks and private scores are from the final Kaggle private leaderboard (published 2026-12-04) and the ARC Prize prize table; method numbers are as reported in each team's writeup, repository or report.

**Competition**

- [Overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
- [Final leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard)
- [Competition data](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/data)
- [ARC Prize 2026 results and analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- [ARC Prize 2026 competition page](https://arcprize.org/competitions/2026)
- [ARC Prize 2026 paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Yi-Chia Chen @ Fields Model | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin) | [repo](https://github.com/ycchen-tw/ARC-Forge-2026) · [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026) | [PDF](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) |
| 2nd | Tufa Labs | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks) | [repo](https://github.com/Tufalabs/arc-prize-2026) · [vLLM fork](https://github.com/Tufalabs/arc-prize-2026-vllm) | [supplementary site](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) |
| 3rd | I have an overfitting problem | [writeup](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/main/WRITEUP.md) | [repo](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2) | none |
| 4th | okiek | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3) | [repo](https://github.com/notnitsuj/arcagi2_flashnext_dots3) | [PDF](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/main/docs/appendix.pdf) |
| 5th | Majkel1337 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup) | [notebook](https://www.kaggle.com/code/majkel1337/arc-flashnext-submission?scriptVersionId=363638327) | none |
| 6th | nvbanana | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) | [repo](https://github.com/darraghdog/nvbanana) | none |
| 7th | _hans | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea) | [repo](https://github.com/sdmhans/arc-agi-2-flash-next-agent) | [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-the-next-token-where-verification-cannot-rea) |
| 8th | Ravi Teja Chilakala | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem) | [repo](https://github.com/raviteja1c/arc-agi-2-2026-solution) | none |
| 9th | S & M & N & S & Y | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup) | [repo](https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2) | none |
| 10th | guoqin gu | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794191757972) | [notebook](https://www.kaggle.com/code/guoqingu/arc-agi-2-submission-qwen3-8-flash-next-harness) | none |
| 11th | Domdolus Tolus | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution) | [notebook](https://www.kaggle.com/code/darrenamadeusmartin/domdolus-tolus-arc-agi-2/) · [pivotools harness](https://github.com/gutfeeling/arc-agi-2-submission) | none |
| 12th | rabbithole | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution) | [notebook](https://www.kaggle.com/code/yuhuake240506/arc2-s539-c14-m60-s800-local32k-sanity2-1101) | none |
| 13th | Datatech Club | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4) | [notebook](https://www.kaggle.com/code/quarkliu/ds41-l4-sub14e) | [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794102342077) |
| 14th | tascj | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/14th-place-solution) | none | none |
| 15th | ArcVN | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis) | none | none |
| 18th | 復活の混テキスト | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f) | [repo](https://github.com/pomcho555/arc-prize-2026-tokens-are-progress) | [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793937077113) |
| 20th | V \| A \| M | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash) | [repo](https://github.com/hav4ik/arcprize2026-arcagi2) | none |
| 22nd | Enes Kulak | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training) | none | none |
| 25th | Lashen Learning | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get) | none | none |
| 28th | artificialagencylab.com | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2) | none | none |
| 30th | Ichnia | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p) | none | none |
| 40th | ANKIT VIKAL | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t) | none | none |
| 46th | Laureano Arcanio | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on) | none | none |
| 49th | Flying Pandas | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4) | none | none |
| 63rd | KaggleARC | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution) | none | none |
| 70th | ARC Mutants | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr) | none | none |
| 86th | Nikita Makarov | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/lb-86th-speed-for-tokens-qwen3-8-flash-next-on) | none | none |
| 104th | Mithil A Vakde | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained) | none | none |
| 135th | Null Hypothesis Enthusiasts | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked) | none | none |
| 144th | yu_kuo14 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program) | none | none |
| 152nd | Chih-Kai Wang | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid) | none | none |
| 168th | Richard Freinschlag | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch) | none | none |
| 394th | Vignesh A | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina) | none | none |
| 476th | Дворкин Евгений Владимирович | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution) | none | none |
| 604th | Liew Keong Han | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores) | none | none |
| 892nd | loxigicck | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas) | none | none |
| 935th | Viswa262003 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution) | none | none |
| 1327th | InSociEUP | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n) | none | none |
| 1788th | Adil Shamim | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2) | none | none |
| 2034th | AlexNot | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto) | none | none |
| 2076th | GoalsAchieved | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ) | none | none |
| 2309th | CORA | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r) | none | none |
| 2351st | Mark_RowSet | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin) | none | none |
| 2536th | NVARC-Plus | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc) | none | none |
| 3524th | Mason Bradley Gilhool | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun) | none | none |

**Code and earlier work**

- [Fields Model code mirror](https://github.com/fieldsmodelorg/ARC-Forge)
- [Fields Model training data](https://huggingface.co/datasets/fieldsmodelorg/arc-2026-training-data)
- [qwen38fn-l4x4-c128-ext300-arcv6 (notebook)](https://www.kaggle.com/code/threerabbits/qwen38fn-l4x4-c128-ext300-arcv6?scriptVersionId=362595216)
- [qwen38fn-l4x4-c128-v10-rl30p8-x39 (notebook)](https://www.kaggle.com/code/threerabbits/qwen38fn-l4x4-c128-v10-rl30p8-x39?scriptVersionId=364318725)
- [ARC-Forge-2026: run_arc2_seq.py (L844-L887)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L844-L887)
- [ARC-Forge-2026: configs](https://github.com/ycchen-tw/ARC-Forge-2026/tree/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/configs)
- [ARC-Forge-2026: reap_runtime.py (L115-L138)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/training/work/qwen38fn_dflash/reap_runtime.py#L115-L138)
- [ARC-Forge-2026: reap_mm_select.py (L63-L67)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/training/work/qwen38fn_eval/reap_mm_select.py#L63-L67)
- [ARC-Forge-2026: topk_tail_kl.py (L73-L87)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/training/work/qwen38fn_qad/topk_tail_kl.py#L73-L87)
- [ARC-Forge-2026: model_proxy.py (L612-L620)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/model_proxy.py#L612-L620)
- [tufa-labs-arc2-final-solution (notebook)](https://www.kaggle.com/code/jeroencottaar/tufa-labs-arc2-final-solution)
- [Tufa duck harness (ARC-AGI-3 Milestone 1)](https://github.com/Tufalabs/duck-harness)
- [arc-prize-2026: agent.py](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/src/duck/agent.py)
- [arc-prize-2026: multi_take.py (L605-L627)](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/platypus/src/platypus/multi_take.py#L605-L627)
- [arc-prize-2026: multi_take.py (L699-L727)](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/platypus/src/platypus/multi_take.py#L699-L727)
- [Tufa supplementary: ARC-AGI-2 ablations](https://tufalabs.github.io/arc-writeups/supplementary/arc2_ablations/arc2_ablations.html)
- [arc-prize-2026: evidence.md](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/evidence.md)
- [arc-prize-2026: flash_optimization_arc2.md](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc3/packages/ullm/flash_optimization_arc2.md)
- [Tufa supplementary: harness comparisons](https://tufalabs.github.io/arc-writeups/supplementary/harness_comparisons/harness_comparisons.html)
- [arc-prize-2026: kernel_code.py (L237-L272)](https://github.com/Tufalabs/arc-prize-2026/blob/main/arc2/packages/duck/src/duck/kernel_code.py#L237-L272)
- [Tufa supplementary: RL training](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html)
- [arc-prize-2026-solution (notebook)](https://www.kaggle.com/code/nisshokuitsuki/arc-prize-2026-solution?scriptVersionId=365659112)
- [Merlin engine](https://github.com/halt95/merlin-engine)
- [AZ-Focus weights](https://huggingface.co/AxonZeta/Qwen3.8-Flash-Next-AZ-Focus)
- [arc-prize-2026-arc-agi-2: WRITEUP.md#6-comparison](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/main/WRITEUP.md#6-comparison)
- [arc-prize-2026-arc-agi-2: submission.ipynb](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/submission.ipynb)
- [arc-prize-2026-arc-agi-2: reap.py (L32-L50)](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2/blob/b2c59947a17d5ade262018153a75016242d2c09d/scripts/src/qwen/reap.py#L32-L50)
- [arcagi2_flashnext_dots3: writeup.md](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/main/docs/writeup.md)
- [flash-next-arc-eval (notebook)](https://kaggle.com/code/notnitsuj/flash-next-arc-eval)
- [arcagi2_flashnext_dots3: student_fn.py (L110-L131)](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/training/student/student_fn.py#L110-L131)
- [arcagi2_flashnext_dots3: prep_rl.py (L38-L46)](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/training/rl/prep_rl.py#L38-L46)
- [arcagi2_flashnext_dots3: repl_solve.py (L893-L903)](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/kaggle/code_dataset/repl_solve.py#L893-L903)
- [arcagi2_flashnext_dots3: host_ar.py (L70-L99)](https://github.com/notnitsuj/arcagi2_flashnext_dots3/blob/630eaa42c78e9dec1bafa1ec39a14b9ecc86ceab/flashnext/kaggle/code_dataset/fnext/base/host_ar.py#L70-L99)
- [flashnext-serving-patches-v13 (dataset)](https://www.kaggle.com/datasets/majkel1337/flashnext-serving-patches-v13)
- [nvbanana-qwen-27b-flashnext-po358-fnt07cs72 (notebook)](https://www.kaggle.com/code/darraghdog/nvbanana-qwen-27b-flashnext-po358-fnt07cs72?scriptVersionId=363120157)
- [nvbanana discussion thread](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/755217)
- [nvbanana: build_puzzles.py (L148-L166)](https://github.com/darraghdog/nvbanana/blob/main/sdg/generation/build_puzzles.py#L148-L166)
- [nvbanana: blend-v18-27b-text-po358-fnt07cs72.ipynb](https://github.com/darraghdog/nvbanana/blob/main/inference/notebooks/blend/blend-v18-27b-text-po358-fnt07cs72.ipynb)
- [fnext-w4a16-arc-submit (notebook)](https://www.kaggle.com/code/deepdreamer/fnext-w4a16-arc-submit)
- [arc-agi-2-flash-next-agent: duck_eval50.py (L35-L50)](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/code/src/duck/duck_eval50.py#L35-L50)
- [arc-agi-2-flash-next-agent: token_bank.py (L45-L100)](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/code/src/duck/token_bank.py#L45-L100)
- [1101-sub20-qwen38-flashnext-s64b-par2fix (notebook)](https://www.kaggle.com/code/carriem7/1101-sub20-qwen38-flashnext-s64b-par2fix?scriptVersionId=364353181)
- [arc-agi-2-2026-solution: 1101-sub20-qwen38-flashnext-s64b-par2fix.v2.source.ipynb](https://github.com/raviteja1c/arc-agi-2-2026-solution/blob/main/inference/sub20/1101-sub20-qwen38-flashnext-s64b-par2fix.v2.source.ipynb)
- [arc-agi-2-2026-solution: README.md](https://github.com/raviteja1c/arc-agi-2-2026-solution/blob/main/training/keep_c512/README.md)
- [arc-agi-2-2026-solution: fn_expert_choose512.py (L130-L207)](https://github.com/raviteja1c/arc-agi-2-2026-solution/blob/main/training/keep_c512/fn_expert_choose512.py#L130-L207)
- [arc-agi-2-9th-77-36 (notebook)](https://www.kaggle.com/code/shiiin9/arc-agi-2-9th-77-36?scriptVersionId=364168456)
- [arc-prize-2026-arc-agi-2: scheduler.py (L51-L93)](https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2/blob/main/src/arc2_solver/scheduler.py#L51-L93)
- [arc-prize-2026-arc-agi-2: voting.py (L147-L182)](https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-2/blob/main/src/arc2_solver/voting.py#L147-L182)
- [pivotools blog post](https://pivotools.github.io/pivotools-quarto-blog/posts/agentic_coding_arc_agi/)
- [ISTA-DASLab GSQ checkpoint](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- [arc-agi-2-submission: solver.py (L138-L173)](https://github.com/gutfeeling/arc-agi-2-submission/blob/main/src/arcagi2/solver/solver.py#L138-L173)
- [pseudorca](https://github.com/pomcho555/pseudorca)
- [Fixed NVARC data](https://huggingface.co/datasets/livobereshka/nvarc-fix)
- [arcprize2026-arcagi2: results](https://github.com/hav4ik/arcprize2026-arcagi2#results)
- [arcprize2026-arcagi2: README.md](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/experiments/E043_dsv41_real_pruning/README.md)
- [arcprize2026-arcagi2: special_stats.py (L84-L105)](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/experiments/E043_dsv41_real_pruning/scripts/special_stats.py#L84-L105)
- [arcprize2026-arcagi2: train_check.py (L221-L237)](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/evals/train_check.py#L221-L237)
- [arcprize2026-arcagi2: train_check.py (L289-L300)](https://github.com/hav4ik/arcprize2026-arcagi2/blob/main/harness/evals/train_check.py#L289-L300)
- [intel-qwen3.8-flash-next-w4a16-autoround (model)](https://www.kaggle.com/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround)
- [albucino-qwen3-8-flash-next-drafter (model)](https://www.kaggle.com/models/dfranzen/albucino-qwen3-8-flash-next-drafter)
- [albucino-qwen3.8-flash-next-w4a16-fp8ple (model)](https://www.kaggle.com/models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple)
- [Daniel Franzen, ARC Prize 2024 code](https://github.com/da-fr/arc-prize-2024)
- [arc-agi-3-milestone-2-solution (notebook)](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution)
- [Daniel Franzen, ARC-AGI-3 solution](https://github.com/da-fr/arc-agi-3-solution)
- [Daniel Franzen site](https://da-fr.github.io/)

**Related posts on this blog**

- [ARC Prize 2026 overview](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions)
- [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Fitting big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus)
- [Test-time compute playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook)
- [Speculative decoding, the core idea](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify)
