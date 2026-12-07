---
title: "ARC Prize 2025: what ARC-AGI-2 changed, and the fork-of-a-fork leaderboard"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "ARC-AGI-2 cut the winning Kaggle score from 53.5% to 24.03%. Only the top 3 teams pretrained their own model; most of the rest of the top 20 ran lightly tuned forks of one 2024 notebook inside a two-task noise band. This is what every documented top-20 entry did, and what transfers."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-prize", "arc-agi", "test-time-training", "synthetic-data", "diffusion-language-models", "abstract-reasoning", "evaluation-noise"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 41
---

> **TL;DR.** ARC Prize 2025 ran the 2024 format (predict an exact output grid, two attempts) on a new, harder benchmark, ARC-AGI-2, with twice the compute: four L4 GPUs for 12 hours. NVARC (Ivan Sorokin and Jean-François Puget of NVIDIA) won with 24.03% private, ahead of the ARChitects (16.53%) and MindsAI & Tufa Labs (12.64%). Those three were the only teams that pretrained their own model, and they were the only teams above 7%. Ranks 4 to 20 all scored between 5.00 and 6.67, a band two tasks wide, and every documented one of them is a lightly tuned fork of the ARChitects' 2024 public notebook. **Decisive lever: data, specifically off-Kaggle pretraining on synthetic puzzles.** **The one lesson:** when a benchmark gets harder, the recipe that won last year still runs, but it becomes the floor, and the rank order above that floor is mostly seed noise.

![The lever strip: ARC Prize 2025 was decided by data and off-Kaggle pretraining](/imgs/blogs/kaggle-arc-prize-2025-solutions-1.webp)

The strip above is the mental model for this post. In [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) the decisive lever was test-time compute: the ARChitects showed that fine-tuning a language model on each puzzle's own demonstrations, then searching and rescoring its answers, could reach 53.5% on ARC-AGI-1. In 2025 that idea became table stakes. What separated the podium from everyone else happened before the notebook started: weeks of H100 or TPU time building a model that already knew what ARC puzzles look like.

So this post has two stories: what ARC-AGI-2 changed and what the podium added to beat it, and a leaderboard where six of nine documented top-20 entries share one ancestor notebook and a seed change moved a team from 343rd public to 4th private. The series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), explains the notebook format this post assumes.

## 1. The task in 60 seconds

![2024 and 2025 budget cards: four L4s, 120 private tasks, winning score 53.5% to 24.03%](/imgs/blogs/kaggle-arc-prize-2025-solutions-2.webp)

An ARC task is a tiny visual puzzle: a few demonstration pairs of input and output grids (up to 30 by 30 cells, 10 colours) and one or more test inputs. You infer the rule and produce each test output exactly, right shape and every cell right. No text, no instructions, no partial credit.

ARC Prize 2025 ran on Kaggle from late March to 2025-11-03, with winners announced on 2025-12-05. The host changed four things from 2024. The benchmark moved from ARC-AGI-1 to ARC-AGI-2, a new set of human-calibrated tasks, each solved by at least two humans in testing; at launch the overview said humans had collectively scored 100% while "the best AI systems only score 4%". Compute doubled: Kaggle's L4x4 machines (four L4s, 96 GB in total, roughly USD 50 per submission) were made available only to this competition, with internet off and a 12-hour runtime. The leaderboard was split: about 240 hidden tasks, 120 scored on the public board and 120 on the private (Lonnie's writeup; the API reports a 50% public share). Winners had to open-source before final standings. The card compares both years: 1,427 teams in 2024 and 1,455 in 2025, one submission a day instead of three.

The USD 1,000,000 pool paid USD 25k, 10k, 5k, 5k and 5k for places 1 to 5, USD 50k, 20k and 5k in paper awards, and held a USD 700k Grand Prize for 85% that nobody came close to.

## 2. The metric, with a worked toy score

![Illustrative toy task: attempt 1 misses one cell, attempt 2 matches; four toy tasks score 2.5 of 4](/imgs/blogs/kaggle-arc-prize-2025-solutions-3.webp)

Each test output gets two attempts. If either attempt matches the true grid exactly, that test output counts as solved. A task's score is the fraction of its test outputs solved, and the competition score is the mean task score across the hidden tasks, reported as a percentage:

$$
\text{score} = \frac{100}{T}\sum_{t=1}^{T}\frac{1}{K_t}\sum_{k=1}^{K_t}\mathbb{1}\left[\hat{y}^{(1)}_{t,k} = y_{t,k} \;\lor\; \hat{y}^{(2)}_{t,k} = y_{t,k}\right]
$$

Here $T$ is the number of tasks, $K_t$ the number of test outputs in task $t$, $y_{t,k}$ the true grid and $\hat{y}^{(1)}, \hat{y}^{(2)}$ the two attempts. Equality means same shape and every cell equal.

The figure works the rule on an illustrative toy task (not an ARC-AGI-2 task): extend each coloured seed diagonally down-right to the edge. Attempt 1 stops one cell short, 24 of 25 cells right, and scores zero. Attempt 2 is exact. The toy below scores four such tasks:

```python
# Illustrative toy, not any team's code: the ARC Prize scoring rule.
# Each task has one or more test outputs; each test output gets 2 attempts.
# A test output counts only on an exact match of shape and every cell.

def exact(a, b):
    return a == b  # lists of lists: same shape and same cells

def task_score(attempts, truths):
    """attempts: one [attempt_1, attempt_2] pair per test output."""
    hits = [any(exact(t, y) for t in pair) for pair, y in zip(attempts, truths)]
    return sum(hits) / len(truths)

G = 3  # green
truth = [[0]*5 for _ in range(5)]
for r, c in [(1, 0), (2, 1), (3, 2), (4, 3)]:
    truth[r][c] = G
almost = [row[:] for row in truth]
almost[4][3] = 0                     # one cell short of the diagonal

scores = {
    "A": task_score([[almost, truth]], [truth]),                 # attempt 2 hits
    "B": task_score([[almost, almost]], [truth]),                # 24 of 25 cells is still 0
    "C": task_score([[truth, almost], [almost, almost]], [truth, truth]),  # 1 of 2 outputs
    "D": task_score([[truth, almost]], [truth]),                 # attempt 1 hits
}
print(scores)
print(f"total = {sum(scores.values())} / {len(scores)} = {100*sum(scores.values())/len(scores):.1f}%")
print(f"one task on a 120-task split = {100/120:.2f} points")
```

```console
{'A': 1.0, 'B': 0.0, 'C': 0.5, 'D': 1.0}
total = 2.5 / 4 = 62.5%
one task on a 120-task split = 0.83 points
```

The last line explains half of this post. On a 120-task split, one solved single-output task is worth ${0.83}$ points. Ranks 4 to 20 spanned 5.00 to 6.67, a difference of 1.67 points: exactly two tasks. No partial credit on a set that small turns the leaderboard into a coarse staircase, and one lucky sample is a whole step.

## 3. What made it hard: what ARC-AGI-2 changed

ARC-AGI-2 was built to defeat the 2024 recipe, and it did, unevenly:

| Place | 2024 (ARC-AGI-1) | 2025 (ARC-AGI-2) | Ratio |
|---|---|---|---|
| 1st | the ARChitects 53.5 | NVARC 24.03 | 2.2x |
| 2nd | Barbadillo 40.0 | the ARChitects 16.53 | 2.4x |
| 3rd | alijs 40.0 | MindsAI & Tufa Labs 12.64 | 3.2x |
| 4th | William Wu 37.0 | Lonnie 6.67 | 5.5x |
| 5th | PoohAI 37.0 | Barbadillo 6.53 | 5.7x |

The podium lost a factor of two to three; places 4 and 5 lost five to six. Teams that invested in new pretraining recovered part of the gap. Teams that carried the 2024 recipe over did not, even with twice the GPUs.

Why did the old recipe break? The writeups give three mechanisms.

**The tasks need global edits.** The ARChitects named their 2024 pipeline's weakness: tasks needing global restructuring, such as diagonals and simulations, defeat a model that writes one token at a time and cannot revise an emitted cell.

**Test-time training stopped compounding.** MindsAI, who pioneered test-time training (TTT) and augmentation voting for ARC in 2023, wrote that "ARC-AGI-2 appears partially adversarial to the current TTT/AIRV paradigm".

**Search and code generation got too expensive.** NVARC found reasoning models and test-time code generation too slow for 12 hours on four L4s (topic 652927). Barbadillo's replication of a published induction model reached about 22% on ARC-AGI-1 evaluation and 0.8% on ARC-AGI-2.

The [ARC-AGI-2 paper](https://arxiv.org/abs/2505.11831) explains where those mechanisms come from: the benchmark was designed against them.

![Illustrative mini-tasks for symbolic interpretation, composition and contextual rules](/imgs/blogs/kaggle-arc-prize-2025-solutions-14.webp)

**Built to resist brute force.** By 2020, 49% of the ARC-AGI-1 private set had been solved by at least one team, mostly by brute-force program search. ARC-AGI-2 removed every task solved in 2020, dropped test pairs a single program would probably solve, and made tasks larger and denser.

**Built around three concepts.** The host names the targets symbolic interpretation, compositional reasoning and contextual rule application; the figure draws one illustrative mini-task for each. In the paper's symbolic example (task e3721c99), coloured rectangles with holes are a key: a shape with the same number of holes takes that rectangle's colour. Compositional tasks apply several rules at once or chain them, so step N depends on where step N-1 put things. Contextual tasks change how a rule applies depending on a cue: in task b5ca7ac4 shapes stack to one side, and the side depends on the colour of their outline. Each defeats a shortcut: matching pixels, one-step primitive libraries, or applying a rule the same way everywhere.

**Calibrated on people.** 407 members of the public made 13,405 attempts; the median took 2.3 minutes. A task was kept only if at least two people solved it in two attempts or fewer. The evaluation sets grew from 100 tasks to 120 each: public evaluation, semi-private (the Kaggle live board) and private (the final board).

**Scores now come with a price.** Every reported score has a cost per task beside it. At launch the ARChitects' 2024 winner scored 3% at about USD 0.25 per task, and the paper warns that scores below 5% are generally not meaningful: the 2024 champion started near zero.

Off Kaggle, the host called 2025 "the Year of the Refinement Loop", defined as "a per-task iterative program optimization loop guided by a feedback signal". Gemini 3 Pro with Poetiq's refinement harness went from 31% at USD 0.81 per task to 54% at about USD 30; Claude Opus 4.5 (Thinking 64k) reached 37.6% at USD 2.20. NVARC spent roughly USD 0.20 per task, under a hundredth of the Poetiq run, so the reasoning had to be paid for somewhere else. The [technical report](https://arxiv.org/abs/2601.10904) adds a caution: frontier performance "remains fundamentally constrained to knowledge coverage", and overfitting to public ARC data is happening "accidentally or intentionally, although we cannot determine which".

## 4. The top-20 scorecard

Private percentages from the Kaggle API (2026-10-28). Seven of the 20 published a writeup (rxe's lives in his notebook); ranks 18 and 20 left public notebooks with change logs. Four more writeups came from teams outside the top 20; section 7 covers all 11.

| Rank | Team | Private | Public rank (score) | Key idea | Source |
|---|---|---|---|---|---|
| 1 | NVARC | 24.03 | 1 (27.64) | gpt-oss-120b synthetic puzzles, Qwen3-4B full SFT, ARChitects-style TTT, DFS, rescoring | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc) |
| 2 | the ARChitects | 16.53 | 2 (21.67) | Masked-diffusion LLaDA-8B, 2D RoPE, recursive soft-mask refinement, shape predictor | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025) |
| 3 | MindsAI & Tufa Labs | 12.64 | 3 (15.42) | Pruned 660M CodeT5 trained on >100M examples, TTT + AIRV | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution) |
| 4 | Lonnie | 6.67 | 343 (4.17) | Fork of a fork of the ARChitects-2024 notebook; changed the seed | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/arc-prize-2025-competition-writeup-5th-place) |
| 5 | Guillermo Barbadillo @ Veridas | 6.53 | 5 (11.94) | ARChitects-2024 with per-task TTT on 4 GPUs; research on search-and-learn | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/exploring-the-combination-of-search-and-learn-for) |
| 6 | ippeiogawa | 6.25 | 7 (10.28) | ARChitects-2024, 24 TTT epochs, DFS top_k 4, picked consistent subs | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb10-00-with-small-change-to-2024architects) |
| 7 | Ggmam1 | 6.25 | 55 (7.08) | unknown | no writeup |
| 8 | rxe | 6.11 | 6 (10.42) | ARChitects-2024 as master/worker per-task TTT, tweaked DFS | no writeup; [notebook](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked) |
| 9 | Abdelmoneim Desouki | 5.83 | 33 (7.50) | unknown | no writeup |
| 10 | Boiled-Sweet-Potato | 5.69 | 48 (7.08) | unknown | no writeup |
| 11 | MenghaoZhao | 5.42 | 18 (7.92) | unknown | no writeup |
| 12 | Ttkuma | 5.42 | 113 (6.25) | unknown | no writeup |
| 13 | yarkhom | 5.28 | 144 (5.83) | unknown | no writeup |
| 14 | Hira Norm | 5.28 | 38 (7.08) | unknown | no writeup |
| 15 | PoerMP | 5.28 | 31 (7.50) | unknown | no writeup |
| 16 | vldmrc | 5.00 | 132 (5.83) | unknown | no writeup |
| 17 | The Unforgiven7 | 5.00 | 100 (6.25) | unknown | no writeup |
| 18 | sanyul | 5.00 | 23 (7.50) | ARChitects-2024 fork with "active layer" freezing | no writeup; [notebook](https://www.kaggle.com/code/sanyul/lb-5-83-baseline-from-1st-place-of-2024) |
| 19 | Hestu | 5.00 | 54 (7.08) | unknown | no writeup |
| 20 | 暗黑AGI (boristown team) | 5.00 | 184 (5.42) | Root 4-GPU public baseline of 2025 | no writeup; [notebook](https://www.kaggle.com/code/boristown/baseline-from-1st-place-of-2024) |

Two source conflicts. MindsAI's writeup calls 15.42% its private score; the API and arcprize.org give 12.64 private, 15.42 public, used here. Lonnie's writeup says "5th place" and 344th public; the API says 4th and 343rd, used here.

![Public versus private for the top 20: ranks 4 to 20 sit inside a two-task band](/imgs/blogs/kaggle-arc-prize-2025-solutions-5.webp)

The podium held its order but lost 3.61 (NVARC), 5.14 (the ARChitects) and 2.78 (MindsAI) points. 3rd to 4th is 5.97 points, over three times the whole spread of ranks 4 to 20. Inside that band public order barely predicts private: Lonnie climbed from 343rd while Barbadillo, rxe and ippeiogawa, the public leaders among the forks at 10 to 12, fell back to about 6.

One team is missing entirely. Giotto.ai led the public board "till the last minute" per the NVARC team (topic 614436); a mid-competition arcprize.org snapshot listed it at 27.08% (unverified). It is on neither final board in the API, and nothing we found explains why.

## 5. The top-20 landscape

![Top-20 technique matrix: everyone trained per task; only ranks 1 to 3 pretrained their own model](/imgs/blogs/kaggle-arc-prize-2025-solutions-4.webp)

The matrix counts what nine documented scored entries did (ranks 1, 2, 3, 4, 5, 6, 8, 18 and 20). Eleven columns are question marks: ranks 7, 9 to 17 and 19 published nothing we could find, including rank 7's four-person team. Those columns stay unknown; nothing in this post assigns them a method.

**Table stakes.** Per-task test-time training: 9 of 9, each entry fine-tuning on every hidden task's own augmented demonstrations before predicting. Augmentation-based rescoring or voting: 8 of 9, with the ARChitects' candidate selection for their diffusion model not described in enough detail to count. LoRA at test time and depth-first search (DFS) decoding: 7 of 9 each, everyone in the 2024 lineage plus NVARC.

**The single line between the top 3 and ranks 4 to 20** is off-Kaggle pretraining on ARC-specific data: 3 of 9, and those 3 are exactly the only entries above 7%. NVARC used 32 H100s for 27 hours on 3.26 million samples. The ARChitects ran about 175k pretraining steps on eight H100s. MindsAI trained on Google TPUs over many months. Everyone else, as far as the writeups show, reused the 2024 ARChitects checkpoint.

Every count in this section is recounted from the cells of the matrix, row by row: per-task TTT has 9 filled cells, augmentation rescoring 8 filled and 1 question mark (rank 2), LoRA and DFS 7 filled each, off-Kaggle pretraining 3 filled (ranks 1 to 3) and 6 empty.

**What nobody did:** program synthesis in a scored submission, 0 of 9. Barbadillo researched it all year; NVARC moved code generation out of the notebook and into its training-data pipeline.

**Contradictions worth knowing.**

| Question | One side | Other side |
|---|---|---|
| Pick the best public sub or the most stable? | ippeiogawa (6th) picked the two most consistent subs and gained a place | the ARChitects (2nd) picked the higher-public sub and left an unselected 19.17 private on the table |
| Is seed variance noise or a hyperparameter? | Lonnie (4th): the seed is a first-class hyperparameter at 120 tasks | sanyul (18th notebook): 4.17 to 5.83 across five identical runs, "reason remains unknown" |
| Reasoning and code at test time? | Barbadillo (5th): search-and-learn adds ~5 points on ARC-AGI-1 | NVARC (1st): too slow under Kaggle limits, belongs in pretraining data |

## 6. The winning solution, explained: NVARC

![NVARC: a gpt-oss-120b funnel to 103,253 verified puzzles, then Qwen3-4B with per-puzzle TTT, DFS and rescoring](/imgs/blogs/kaggle-arc-prize-2025-solutions-6.webp)

NVARC is Ivan Sorokin and Jean-François Puget (CPMP), both at NVIDIA. Their summary: "Kaggle compute limits forces us to focus on efficiency." Reasoning models were too slow, so "the heavy lifting (generative LLM for puzzle understanding + code gen)" moved out of the notebook and into synthetic data built before the competition clock mattered. The pipeline has three stages.

### Stage 1: synthetic puzzles that a program can vouch for

Asking an LLM for "new ARC puzzles" produces noise, because nothing checks that a puzzle has one consistent rule. NVARC built a funnel checked by code at each stage, using gpt-oss-120b through NVIDIA NeMo-Skills on an eight-H100 node at about 15k tokens per second.

1. **Descriptions.** From H-ARC (natural-language solution descriptions by more than 1,700 humans, "surprisingly underestimated") plus 160 BARC descriptions, the LLM described and summarised 716 ARC-AGI-2 training puzzles. The seed pool reached 3,268 summaries, including 29 evaluation puzzles summarised by hand at 20 to 30 minutes each.
2. **Mixing.** Two summaries are mixed into a new, harder puzzle summary: 266,593 of them.
3. **Inputs.** The LLM writes an input-grid generator in Python plus a unit test; a generator passes only if it yields at least 30 unique grids that all pass the tests. About 70% passed for mixes of training puzzles, about 50% for mixes of evaluation puzzles. 126,901 survived.
4. **Outputs by agreement.** The LLM writes the transformation program several times independently (the paper's example: 20 programs, 15 producing identical outputs); a puzzle survives only if they agree. 103,253 did, each with about 30 input and output pairs.

Step 4 is the clever part. In the illustrative toy below (not NVARC's code), two independently written correct programs agree on every random input; an off-by-one version disagrees, so the puzzle is dropped rather than taught with a wrong answer.

```python
# Illustrative toy, not NVARC's code: the agreement filter behind synthetic puzzles.
# An LLM writes one input generator and several independent output programs
# for the same puzzle description. Keep the puzzle only if every output program
# returns the same grid on every generated input.
import random

def gen_input(rng, n=6):
    g = [[0]*n for _ in range(n)]
    r, c = rng.randrange(n), rng.randrange(n)
    g[r][c] = rng.randint(1, 9)
    return g

def diag_a(g):                       # correct reading of "extend diagonally down-right"
    n = len(g); out = [row[:] for row in g]
    for r in range(n):
        for c in range(n):
            if g[r][c]:
                k = 1
                while r+k < n and c+k < n:
                    out[r+k][c+k] = g[r][c]; k += 1
    return out

def diag_b(g):                       # a second, independently written correct version
    n = len(g); out = [row[:] for row in g]
    seeds = [(r, c, g[r][c]) for r in range(n) for c in range(n) if g[r][c]]
    for r, c, v in seeds:
        for k in range(n):
            if r+k < n and c+k < n:
                out[r+k][c+k] = v
    return out

def diag_buggy(g):                   # off by one: stops one cell early
    n = len(g); out = [row[:] for row in g]
    for r in range(n):
        for c in range(n):
            if g[r][c]:
                k = 1
                while r+k < n-1 and c+k < n-1:
                    out[r+k][c+k] = g[r][c]; k += 1
    return out

def keep(programs, n_inputs=20, seed=0):
    rng = random.Random(seed)
    for _ in range(n_inputs):
        x = gen_input(rng)
        outs = [p(x) for p in programs]
        if any(o != outs[0] for o in outs):
            return False
    return True

print("two correct programs agree   ->", keep([diag_a, diag_b]))
print("one buggy program disagrees  ->", keep([diag_a, diag_b, diag_buggy]))
```

```console
two correct programs agree   -> True
one buggy program disagrees  -> False
```

Agreement is not proof (two programs can share a misreading), but it cheaply removes the commonest failure, a wrong answer key. The [synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation) post covers this verify-before-train pattern in general. In 2024 Barbadillo had found that more BARC puzzles did not help; quality, not volume, made the difference.

### Stage 2: compress the puzzles into a 4B model

The puzzles were expanded into 3,255,481 augmented training samples of up to 7 pairs each. NVARC's own puzzles dominate the mix: 47,337 puzzles at 24 augmentations each (34.8% of samples) and 55,886 at 32 each (54.9%, a set that also used evaluation-puzzle descriptions). The public sets (MINI-ARC, ConceptARC, RE-ARC and the ARC-AGI-2 training puzzles) each contributed 256 augmentations per puzzle.

The format is minimal. Grids are written row by row inside the Qwen3 chat template, input as the user turn and output as the assistant turn, so the model needs only 16 tokens: ten digits, newline, "user", "assistant", two special tokens and padding. Qwen3-4B (the `Qwen3-4B-Thinking-2507` checkpoint) was trained with full supervised fine-tuning using NVIDIA NeMo RL on the Megatron backend: 4 nodes of 8 H100s for 27 hours, one epoch of 12,716 steps at global batch 256. Local validation was loss on the augmented 120 evaluation puzzles, which tracked the public board.

Why 4B? Twelve hours on four L4s for 240 hidden tasks caps the model there once every puzzle needs its own fine-tune and search. NVARC's two sizes show the trade: the 2B model solved 25 of 120 evaluation puzzles and scored 22.22 public, finishing in 6 hours 10 minutes; the 4B solved 30 and scored 29.72, using the full 12 hours. Re-runs moved scores by 1 to 2 points.

### Stage 3: on Kaggle, adapt and search per puzzle

At test time NVARC ran the ARChitects' 2024 playbook on its own model. Per puzzle: a LoRA adapter of rank 256 (alpha 32, bf16, no 4-bit, no gradient checkpointing, FlashAttention-2 through Unsloth) is fine-tuned on that puzzle's demonstrations. Batched DFS then enumerates candidate grids whose probability stays above a cutoff, which was their main optimisation. Every candidate is rescored under exactly the same 8 augmentations, so scores are comparable across candidates, and the top two become the attempts. Batch-invariant kernels from Thinking Machines fixed run-to-run nondeterminism but cost about 17% speed, so NVARC left them out. (If LoRA at this rank is new to you, the [LoRA and PEFT debugging](/blog/machine-learning/debugging-training/debugging-lora-and-peft) post covers the failure modes.)

### The TRM side bet, and the deadline that went wrong

In the last ten days NVARC also trained a Tiny Recursive Model (TRM, about 7M parameters, the 2025 paper-award winner) inside about two hours of Kaggle time. Tuned, it reached 7.5% on its own, and its 10 attempts were added to the Qwen candidate pool and rescored by Qwen. It lifted a Qwen3-2B run from 21.53 to 22.50 and a 10-hour Qwen3-4B run not at all (27.22 to 27.22). TRM got "2 hours or so" of the 12. Its ceiling was a puzzle-embedding table of 512 parameters per puzzle (about 51B parameters for the full synthetic set), so it pretrained on 4,073 puzzles and scored only 2.08% before test-time tuning. In the ensemble it solved 2 or 3 puzzles Qwen missed, and Qwen's rescoring kept about one. After the deadline the team also switched to a better selection rule: a candidate's score became the number of times DFS found it plus its mean log-probability across the 8 augmentations. Ten more days of TRM training reached 18.05% pass@2 on public evaluation, which CPMP estimated would have meant roughly 15% public and 8% private on Kaggle.

The final submission was not the one the team wanted: their preferred version was stuck 10 hours in the queue, and the selected one ran out of time on the last ~5% of tasks. A post-deadline late submission by Ivan scored 29.72 public. NVARC still won by 7.5 points.

## 7. Ranks 2 to 10 in depth, then everyone else

### 2nd: the ARChitects (16.53)

![Autoregressive decoding locks an early wrong cell; masked diffusion revises it later](/imgs/blogs/kaggle-arc-prize-2025-solutions-7.webp)

The 2024 winners (Daniel Franzen, Jan Disselhoff, David Hartmann) first upgraded their autoregressive pipeline: per-task TTT, speculative decoding (guessing 16 to 32 tokens at once, 4.7 times faster DFS) that paid for a cutoff lowered from 17% to 7%, and prefix KV caching (5.8 times faster scoring) that paid for 32 scoring augmentations instead of 8. It peaked at 16.94% public on August 11. Then they replaced it.

The final system is a masked-diffusion language model, LLaDA-8B, which starts from a grid of masked positions and fills them over many steps. Two additions make it work for ARC. "Soft masking" adds the mask embedding to every token, so the model treats its own previous guesses as revisable, and recursive latent sampling feeds outputs back in until they stop changing. A 2D positional encoding (based on "Golden Gate RoPE") replaces the 1D one, so the model knows which cells are vertical neighbours. The figure shows why on a diagonal: the autoregressive decoder lives with an early wrong cell, the diffusion decoder fixes it later. The [diffusion language models](/blog/machine-learning/large-language-model/diffusion-language-models-architecture-training-finetuning) post explains the training objective in depth.

Pretraining took about 175k steps at batch 8 on eight H100s (a rank-512 LoRA, 39 hours) over ReARC, ARC-GEN-100K, ARC-AGI-1 and 2, ARC-Heavy and ConceptARC. At test time each task got 128 TTT steps on one L4 with a rank-32 LoRA at batch 1, each step on a different augmentation. Inference runs two rounds of 51 refinement steps, each under a fresh augmentation, and the two grids visited most often become the attempts. Because a diffusion model fills a fixed canvas, a second LLaDA predicted the output shape first, correctly about 85% of the time. With a known shape the model solved about 30.5% of held-out evaluation tasks after 102 inference steps, so the team expected about 26% combined. They got 21.67 public and 16.53 private. An unselected submission scored 19.17 on both boards; they passed on it because its public score was lower. That is 2.64 private points lost to the selection rule alone. The timing explains some of it: the soft-masking trick was found five days before the end, and only 17 of their 60 submissions used the diffusion model. A GRPO-trained task generator (one usable output in 50 to 100), Canon layers, H-Net-style architectures and reasoning tokens did not work.

### 3rd: MindsAI & Tufa Labs (12.64)

![AIRV on a toy grid, and TTT plus AIRV gains over zero-shot](/imgs/blogs/kaggle-arc-prize-2025-solutions-9.webp)

Jack Cole's team (with Dries Smit, Isaiah Pressman, Mohamed Osman and Michael Hodel, who built RE-ARC) went the other way on model size. They pruned Salesforce's CodeT5-Large encoder-decoder to 660M parameters, keeping all 24 encoder layers and cutting the decoder to 16, and trained it on more than 100M examples (about 70M ARC-style) on TPUs over many months. Training used span corruption, prompt and answer reversals, and BPE dropout.

The pruning was slow surgery: a year into training they cut the decoder from 24 to 16 layers over a month (770M to 660M parameters); cutting encoder layers "hurt badly". The data mixed Reasoning Gym, 27 synthetic ARC-2-style task types, verifier-checked concepts and Hodel's ARC 1.5, with span corruption and reversal augmentations that broke a four-month plateau with about a 100% zero-shot gain.

At test time: full fine-tuning (LoRA worked but was "slightly less performant") on around 45k training examples built from all test tasks together, then AIRV (augment, infer, reverse, vote) over about 10k augmented tasks, two checkpoints ensembled, about 11 hours on the four L4s. Voting is on whole boards, which beat row-wise, pixel-wise and logit-averaged voting.

Their ablations are the most transferable numbers of the competition. TTT and AIRV compose almost perfectly: about 812% gain over zero-shot combined, against roughly 410 to 430% each. At equal compute, ensembling seeds beat doubling the TTT and AIRV samples by 6.2%. New mixup and combine augmentations added 6.3% top-2 on their ARC 1.5 set. Encoder depth mattered far more than decoder depth. A simplified recipe keeps 90 to 95% of the gain on one consumer GPU. The PDF's own ladder, on a 77M CodeT5 scored on ARC 1.5 over five repetitions, starts at 4% zero-shot and climbs through beam search, TTT, AIRV and self-ensembles to 54%; the full 660M model reaches 75% on that set.

### 4th: Lonnie (6.67), the seed as a hyperparameter

![One seed solves 4 of 120 private tasks, seed 19920627 solves 8](/imgs/blogs/kaggle-arc-prize-2025-solutions-10.webp)

**What.** Lonnie ran a fork of a fork: the ARChitects' 2024 notebook, extended to four GPUs by boristown, then trimmed by sanyul. The model is the ARChitects' 2024 Mistral-NeMo-Minitron checkpoint loaded in 4-bit, with LoRA rank 32 and only the first 32 layers trainable "to reduce overfitting". Each hidden task gets a short "priming" run on its own augmented demonstrations (transposes, rotations, colour permutations, shuffled example order), then Turbo DFS and augmented scoring pick two answers. Priming runs at learning rate 1e-4 for 4 epochs, and each L4 simply takes a quarter of the tasks, trains on all, then infers on all. His one change was the random seed, set to 19920627.

**Why it worked here.** It did not make the model better. He reports the same notebook scoring from 3.33% to 6.67% across seeds, which is 4 versus 8 tasks out of 120. On a board where one task is 0.83 points, a lucky seed is worth as much as most engineering. His argument is that the seed is a first-class hyperparameter when 120 tasks decide ranks.

**What it bought.** 343rd public (4.17) to 4th private (6.67) and USD 5k. The writeup is titled "5th place"; the final API board says 4th. The lesson is uncomfortable but real: below the podium, the leaderboard measured the draw.

### 5th: Guillermo Barbadillo (6.53), search and learn

![Search and learn at 512 predictions: 23.3% pure search to 28.3% with relabelling rounds](/imgs/blogs/kaggle-arc-prize-2025-solutions-11.webp)

**What was scored.** The 2024 runner-up submitted ARChitects-2024 with three changes: TTT per task instead of over a group of tasks, efficient use of all four GPUs, and hyperparameter tuning. It was the first entry over 10% (11.94 in April), and it lost 5.41 points to the private split. His budget arithmetic is the clearest on record: 12 hours over 240 tasks with four runs in parallel is 12 minutes per task. Two training and three inference slots per GPU saved about 6%, the best TTT learning rate was about 2e-4, and 8 predictions per task was the sweet spot. Repeated runs varied by 1.3 to 1.7 points on the test board, so local gains did not carry across.

**What he researched.** His real project was "search and learn": sample Python programs for a task, take the ones that fail, and relabel each with the output it actually produced (hindsight relabelling). A wrong program for the task is a correct program for that (input, produced output) pair, so every failure becomes a training example. Fine-tune on those at test time and sample again. At a fixed 512-prediction budget on ARC-AGI-1 evaluation, pure search scored 23.3%, 256 samples plus one relabel epoch 26.0%, and four rounds of 128 scored 28.3%, about +5 points. On a toy drawing DSL, a model trained on up to five drawing calls solved tasks with over 100 drawn elements after relabel TTT.

**Why it did not score.** On ARC-AGI-2 the base program models were too weak to have anything to relabel: his BARC induction replication reached about 22% on ARC-AGI-1 evaluation but 0.8% on ARC-AGI-2, and RL raised ARC-AGI-1 from 22.3% to 27% before training repeatedly collapsed. None of it solved a private ARC-AGI-2 task. His [solution site](https://ironbar.github.io/arc25/05_Solution_Summary/) is the best negative-results document of the competition.

### 6th: ippeiogawa (6.25), pick for consistency

![Illustrative runs of two submissions: best single run versus tight cluster](/imgs/blogs/kaggle-arc-prize-2025-solutions-12.webp)

**What.** A lightly modified ARChitects-2024 notebook; "none of my other experiments managed to beat it." Training is per-task TTT with 24 epochs, three training examples, batch 4 and gradient accumulation 2; one of his two finals removed background lines to train faster. Inference runs two subprocesses, one prediction per augmentation over two training examples, with DFS top_k of 4 to cut search time.

**Why it worked here.** The clock was the binding constraint. With these settings not every task finishes in 12 hours, yet lowering the epoch count to fit "dropped a lot", so he kept 24 and accepted the tail loss. Then he chose his two final submissions not by best public score but by which behaved most consistently across runs.

**What it bought.** 10.28 public (7th) to 6.25 private (6th). The three forks that led the public board (Barbadillo, rxe, ippeiogawa) all fell to about 6 points; ippeiogawa alone gained a place. Set beside Lonnie, it is the other half of the same lesson: on a noisy split, either pick for stability or accept that you are picking a draw.

### 7th, 9th and 10th: no writeup

Ggmam1 (a four-person team that climbed from 55th public to 7th), Abdelmoneim Desouki (9th, 5.83) and Boiled-Sweet-Potato (10th, 5.69) published no writeup, notebook or forum post that we could find. Their methods are unknown and the matrix leaves them blank.

### 8th: rxe, Richard Emslie (6.11), a task queue instead of a split

![Four L4s pull tasks from one queue; a tweaked DFS skips low-probability tokens](/imgs/blogs/kaggle-arc-prize-2025-solutions-13.webp)

**What.** rxe restructured the 2024 notebook as a master and workers: the master hands tasks out one at a time, and each worker on an L4 runs TTT and inference for that task alone. Settings: 10 training epochs, one inference epoch, LoRA rank 32 and alpha 32, a DFS probability cutoff (`min_prob`) of 0.17, training length 6,144 tokens. Inference ran directly on the LoRA adapters rather than merged weights, slower than the ARChitects' merge path.

**Why it worked here.** ARC tasks vary wildly in size, so a fixed split leaves one GPU grinding a giant task while the others idle; a queue packs them. Two smaller tweaks did the rest: a collator that skipped examples in training ("not sure that was even working") and a DFS change that may skip one or two low-probability tokens and extends the probability budget for longer grids, aimed at ambiguous tasks. Those two took him from 8 to 10.4 public.

**What it bought.** 10.42 public (6th) and 6.11 private (8th). A later full rewrite dropped him to 6 to 7 public ("I obviously broke something"), so the final is the restored mid-May notebook.

### Ranks 11 to 20: the public roots of the lineage

![Six forks of one 2024 notebook fit inside the run-to-run noise of a single fork](/imgs/blogs/kaggle-arc-prize-2025-solutions-8.webp)

Two entries further down wrote no writeup but published the notebooks everyone else forked. **暗黑AGI, the boristown team (20th, 5.00)** built the root public baseline of 2025: the 2024 notebook on four GPUs instead of two (twice the throughput), global seed 42 and deterministic per-GPU seeding. **sanyul (18th, 5.00)** forked it and added `num_active_layers`, training only the first N layers. His notebook records five runs on the semi-private set of 4.17, 5, 5, 5.42 and 5.83, and says "the reason for this significant discrepancy remains unknown." Lonnie forked sanyul.

Plotted on private score, the family (ranks 4, 5, 6, 8, 18, 20) occupies one band from 5.00 to 6.67, while one fork's own runs span 4.17 to 5.83 and Lonnie's seeds 3.33 to 6.67. The noise inside a single fork is as wide as the differences between all of them. Ranks 11 to 17 and 19 (MenghaoZhao, Ttkuma, yarkhom, Hira Norm, PoerMP, vldmrc, The Unforgiven7, Hestu) published nothing; it is plausible, not verified, that they belong to the same lineage.

### Every other writeup, by approach

The writeups tab holds 10 writeups; with rxe's notebook write-up that is **11 writeups found, all covered**. Seven are above; the other four, all outside the top 200 private, group by approach:

- **Smaller model, same recipe.** Amelia Pastry Shop (jojobagel's team, 13th public at 8.33, 250th private at 1.94) fine-tuned Qwen2.5-0.5B with the ARChitects' open scripts on ARC-AGI-2 data, then ran per-task TTT (560 augmented samples, 140 steps) and greedy decoding over 16 augmentations, finishing in about 5 hours; TTT over 60 tasks together never beat 4.
- **Program search without a learned prior.** VishnuDharma (1,201st, 0.00) cascaded heuristic detectors, an optional local LLM guessing the transformation type, and beam search over a DSL, with fallbacks so no task is left blank. Lyubomir Klyambarski (1,427th, 0.00) ran MAP-Elites-style evolutionary search over chains of 15 grid primitives, with a fine-tuned LLM proposing new programs.
- **Code plus RL.** Tong Hui Kang (1,026th, 0.00) wrote "golden" Python solutions to guide RL fine-tuning of an LLM, betting that ARC programs are LeetCode-easy; he reports it was "much harder than expected".

## 8. How the key techniques work, one task at a time

This section follows one ARC-style task through each shared technique. All grids in these figures are illustrative.

### Synthetic task generation: one description becomes thousands of samples

![One illustrative puzzle through NVARC's generator: summary, mix, inputs, agreeing programs, augmentation](/imgs/blogs/kaggle-arc-prize-2025-solutions-15.webp)

A model that infers a rule from three examples needs to have seen many rules before, and ARC's training set is far too small, so every podium team manufactured more: RE-ARC's hand-written generators (one per ARC-AGI-1 training task), LLM-written generators (BARC, NVARC), and task families from outside ARC (Reasoning Gym, ARC-Heavy, ARC-GEN-100K).

The figure follows one puzzle through NVARC's version. "Extend each coloured cell diagonally to the edge" is summarised in words, mixed with a second summary into a harder rule, handed to an LLM that writes an input generator (kept only if it yields at least 30 unique grids that pass its tests), and then to several independent output programs. If one program stops a cell short, the outputs disagree and the whole puzzle is dropped. Survivors are expanded by rotations, reflections and colour permutations into training samples. The quality lever is the agreement check, the volume lever is augmentation, and only the first one is hard.

### Test-time training: the task's own examples become a training set

![Per-task TTT: demonstration pairs become augmented leave-one-out training copies](/imgs/blogs/kaggle-arc-prize-2025-solutions-16.webp)

Every documented scored entry did this, 9 of 9. Hold out each of a task's three demonstration pairs in turn as the target, with the others as context, and you have three examples of this task's rule; rotations, reflections and colour permutations make them dozens. A few adapter steps later, the model is a specialist in one puzzle.

The figure carries the budgets that made this the real constraint. NVARC fine-tuned a rank-256 LoRA per puzzle; the ARChitects gave each task 128 steps on one L4; Barbadillo's arithmetic leaves 12 minutes per task once 240 tasks share four GPUs for 12 hours. MindsAI is the exception: it fine-tunes the full model once on all test tasks together, around 45k examples, instead of once per task. NVARC's 4B ceiling and ippeiogawa's epoch trade-off come from the same 12-minute slot.

### Scoring and voting: judge a candidate from eight viewpoints

![Three candidates scored under 8 augmented views; row totals pick the two attempts](/imgs/blogs/kaggle-arc-prize-2025-solutions-17.webp)

DFS proposes a handful of grids whose probability stays above a cutoff; then each candidate is scored by the same model under several transformed views of the task (rotate the whole task, ask how likely the rotated candidate is, rotate back). A correct answer looks right from every angle; a lucky sample usually from one. The ARChitects named this "product of experts" in their 2024 paper; NVARC rescored every candidate under exactly the same 8 augmentations so totals are comparable, and after the deadline added how often DFS had found each candidate.

MindsAI's AIRV is the sampling cousin: augment the task, infer an answer, reverse the augmentation on the answer, and vote; whole-board voting beat every finer-grained variant they tried. Across the scored field, 8 of 9 documented entries rescored or voted over augmentations.

### Recursive tiny models: depth from repetition, not size

Networks of a few million parameters that apply one small block many times, refining a latent state and an answer. TRM won the top paper award and joined NVARC's scored ensemble; its mechanics are in section 9.

### Program search: write code, run it, learn from the misses

Dominant in 2020, absent from the 2025 Kaggle board (0 of 9), and strongest in the paper track: SOAR, Berman, Pang and ArcMemo all search over programs. SOAR's figure in section 9 follows one task through search, run, relabel, fine-tune; Barbadillo's figure 11 is the same loop inside Kaggle limits.

## 9. The paper track: 16 recognised papers

**What was asked.** The award went to the paper that "best advances our understanding of how to achieve strong performance on ARC-AGI", tied to a real Kaggle submission. Judges scored six criteria from 0 to 5: accuracy, universality, progress toward 85%, theory, completeness and novelty. Ninety papers were submitted (47 in 2024), and the host added five runners-up at USD 2.5k each and eight honourable mentions "due to the exceptional quality". No per-paper scores or reasons were published.

The tally across all 16, as each paper describes itself: 9 update weights on each task at test time (SOAR, CompressARC, ARC-NCA, VARC, McGovern, the ARChitects, MindsAI, NVARC, Barbadillo); 6 search over programs in code or English (SOAR, Joffe and Eliasmith, Berman, Pang, ArcMemo, Barbadillo); 5 train a small network from scratch rather than adapting a pretrained LLM (TRM, CompressARC, ARC-NCA, VARC, McGovern); 4 rely on a frontier model at test time (Berman, Pang, ArcMemo, CoreThink). Frontier-model papers are the one group the offline Kaggle box could not run.

### 1st, USD 50k: TRM, "Less is More: Recursive Reasoning with Tiny Networks"

![TRM: latent z updated six times, then answer y once, repeated over supervision steps](/imgs/blogs/kaggle-arc-prize-2025-solutions-18.webp)

Alexia Jolicoeur-Martineau (Samsung SAIL Montréal) asked how small a reasoning model can be if it reuses itself. TRM is one 2-layer network with hidden size 512, about 7M parameters in its attention version. It carries three things: the embedded input x, its current answer y, and a latent scratchpad z. One cycle updates z six times from (x, y, z), then updates y once from (y, z). Three cycles make one supervision step, and only the last cycle is backpropagated. Up to 16 supervision steps carry (y, z) forward, a halting head learns when to stop, and the most common answer across 1,000 augmentations per task is submitted.

Results: 44.6% on ARC-AGI-1 and 7.8% on ARC-AGI-2, against 40.3% and 5.0% for the 27M-parameter HRM it simplifies; the host rounds to 45% and 8%. **Why it stands out** (the host published no per-paper reasons): it isolates one variable, recursion depth, and shows a 7M model approaching ARC-AGI-1 numbers the 2024 podium reached with 8B-parameter LLMs, with ablations for each design choice. **Link to the scored track:** NVARC ran it in its notebook and McGovern built a submission on it (below).

### 2nd, USD 20k: SOAR, self-improving language models for evolutionary program synthesis

![SOAR on ARC-AGI-1 evaluation: 36.25% at 7B to 52.00% for the ensemble](/imgs/blogs/kaggle-arc-prize-2025-solutions-19.webp)

Julien Pourcel, Cédric Colas and Pierre-Yves Oudeyer (ICML 2025) make the searcher improve. SOAR samples 6,000 attempts per task, 3,000 initial Python programs and 3,000 refinements chosen by a Thompson-sampling bandit (REX). Every program is a correct program for whatever it outputs, so the search trace becomes a fine-tuning set (hindsight learning). Four iterations run on training tasks, two more at test time.

On the 400 ARC-AGI-1 public evaluation tasks, the 7B Qwen-2.5-Coder reaches 36.25%, the 32B 44.38%, Mistral-Large 45.50%, and an ensemble across sizes 52.00%; one-shot GPT-4.1 scores 8.00%. It turns search into its own data engine: NVARC's offline idea, done online. **Link to the scored track:** Barbadillo's honourable-mention paper replicated the loop under Kaggle limits and found the ARC-AGI-2 base rate too low to bootstrap from (0.8%).

### 3rd, USD 5k: CompressARC, "ARC-AGI Without Pretraining"

![CompressARC: a 76K-parameter net trained on one puzzle finds the answer by compression](/imgs/blogs/kaggle-arc-prize-2025-solutions-20.webp)

Isaac Liao and Albert Gu removed everything but the puzzle. CompressARC is a 76K-parameter network, randomly initialised for each puzzle, never pretrained, never shown another task. It is symmetric to example order, colour and rotation, and trained for 2,000 steps on a minimum-description-length loss over the known grids. The answer grid is never in the loss; it falls out because the shortest description of the examples also determines the test output.

It takes about 20 minutes per puzzle on one RTX 4070 and scores 20% on ARC-AGI-1 evaluation (34.75% on training), with the host reporting about 4% on ARC-AGI-2. **Why it stands out:** it shows that some ARC solving needs no prior knowledge at all, which matters for a benchmark worried about contamination. **Link to the scored track:** it is test-time training taken to the limit, the same move every scored entry made, with the pretraining step deleted.

### Runners-up, USD 2.5k each

![Grid objects as vectors binding shape, colour and position](/imgs/blogs/kaggle-arc-prize-2025-solutions-21.webp)

**Joffe and Eliasmith, "Vector Symbolic Algebras for the Abstraction and Reasoning Corpus".** A neurosymbolic solver: segment the grid into objects, encode each object as a vector that binds shape, colour and position, and search over object-level programs guided by those vectors. It scores 94.5% on Sort-of-ARC and 83.1% on 1D-ARC but 3.0% on ARC-AGI-1 evaluation: symbolic structure that pays on easier variants, not yet on the real one.

![Plain-English instructions evolved against the training pairs](/imgs/blogs/kaggle-arc-prize-2025-solutions-22.webp)

**Jeremy Berman, "From Parrots to Von Neumanns".** Evolutionary test-time compute where the candidates are plain-English instructions instead of Python. Grok-4 writes 30 instructions, each is scored on the training pairs with partial credit per cell, and the top five are revised one by one and together, up to 40 candidates. It reports 79.6% on ARC-AGI-1 at USD 8.42 per task and 29.4% on ARC-AGI-2, higher than NVARC's Kaggle score but measured outside the Kaggle box, with a frontier API model the offline notebook could not call.

![Each solved task adds a program to a library used by the next task](/imgs/blogs/kaggle-arc-prize-2025-solutions-23.webp)

**Pang, "Efficient Evolutionary Program Synthesis".** A DreamCoder-style library: Grok-4 writes Python programs, solved programs accumulate, and the best one found so far goes into the prompt for the next task, so later tasks start from earlier solutions. 77.1% on ARC-AGI-1 at about USD 2.56 per task and 26.0% on the ARC-AGI-2 semi-private set.

![A neural cellular automaton grows the output from the input](/imgs/blogs/kaggle-arc-prize-2025-solutions-24.webp)

**Guichard, Reimers, Kvalsund, Lepperød and Nichele, "ARC-NCA".** A neural cellular automaton trained from scratch on each task's two or three demonstration pairs (3,000 AdamW steps): every cell updates from its neighbours with the same small learned rule, and the output grows out of the input. On the 262 ARC-AGI-1 evaluation tasks that keep their grid size, the best single variant solves about 13%, the union of two variants 15.3%, and a larger padded variant 27%, at a claimed cost about 1,000 times below GPT-4.5.

![A solved task's lesson becomes a memory note retrieved for a new task](/imgs/blogs/kaggle-arc-prize-2025-solutions-25.webp)

**Ho et al., "ArcMemo".** Learning at test time without changing weights: after solving a task, distil the reasoning into a concept-level note in natural language, store it, and retrieve relevant notes into the prompt for later tasks, where o4-mini writes the program. On 100 ARC-AGI-1 evaluation tasks: 55.17 to 59.33, and 70.83 with retries. What carries over between tasks need not be weights.

### Honourable mentions

![VARC: the grid as an image for an 18M vision transformer, voting over 510 views](/imgs/blogs/kaggle-arc-prize-2025-solutions-26.webp)

**Hu, Cy, Qiu, Ding, Wang, Zhu, Andreas and He, "ARC-AGI is a Vision Problem!" (VARC).** An 18M vision transformer trained from scratch on the 400 ARC-AGI-1 training tasks plus RE-ARC, with each grid drawn on a 64 by 64 canvas. At test time it trains on 51 augmented copies of the task for 100 epochs and votes over 510 views. 54.5% on ARC-AGI-1 and 8.3% on ARC-AGI-2 alone; ensembled with a U-Net (73M parameters total), 60.4% and 11.1%.

![CoreThink on ARC-AGI-2 public evaluation: 24.4%, ensemble 30.8%](/imgs/blogs/kaggle-arc-prize-2025-solutions-27.webp)

**Das, Ghugarkar, Bhat and McAuley, "Beyond Brute Force" (CoreThink).** A neurosymbolic reasoning layer on top of an LLM for compositional reasoning; 24.4% on ARC-AGI-2 public evaluation, and 30.8% when a meta-classifier chooses between it and the ARC Lang Solver (26.6%).

![McGovern: TRM pretrained off Kaggle, then fine-tuned inside the box to 6.67%](/imgs/blogs/kaggle-arc-prize-2025-solutions-28.webp)

**McGovern (Trelis), "Test-time Adaptation of Tiny Recursive Models".** The bridge between TRM and the Kaggle box: pretrain a TRM off Kaggle for 48 hours on four H100s (700k+ steps over 1,280 public tasks, 10% on ARC-AGI-2 public evaluation), then fully fine-tune it for 12,500 steps on the hidden tasks inside the notebook. It scored 6.67% semi-private, the same number Lonnie's fork scored on the private split, with a model about a thousand times smaller than the 8B Minitron.

![Example pairs as videos: CogVideoX 16.75% versus Qwen3-4B 8.00% on ARC-AGI-1](/imgs/blogs/kaggle-arc-prize-2025-solutions-29.webp)

**Acuaviva et al., "Rethinking Visual Intelligence: Insights from Video Pretraining".** Each example pair becomes a video that starts at the input and ends at the output. Fine-tuned with LoRA, CogVideoX1.5-5B solves 16.75% of ARC-AGI-1 with two attempts against 8.00% for Qwen3-4B fine-tuned the same way: video pretraining carried more useful prior than text pretraining at this size.

**Four honourable mentions are scored-track teams with figures above.** Franzen, Disselhoff and Hartmann's "Product of Experts with LLMs" is the ARChitects' 2024 method (71.6% on ARC-AGI-1 public evaluation) that most of the 2025 board forked; its scoring idea is figure 17. Barbadillo's search-and-learn paper is section 7 and figure 11. Cole and Osman's "Don't throw the baby out with the bathwater" is MindsAI's case for deep learning on ARC, with TTT and AIRV (figure 9). Sorokin and Puget's NVARC paper is section 6 and figure 6.

**What the paper track says about the scored track.** The host grouped TRM, CompressARC, Berman, Pang and SOAR under one theme, refinement loops, and noted that the zero-pretraining methods do "all the material task-specific training" at test time. Both tracks agree on the mechanism (adapt per task, check against the examples, iterate) and disagree on where the prior comes from: NVARC and MindsAI pretrained it from millions of synthetic examples, TRM and VARC learned it from about a thousand tasks, CompressARC did without it, and Berman and Pang rented it from a frontier model.

## 10. What the forum taught everyone

**The public notebook became the floor.** The ARChitects' 2024 notebook was the base of most 2025 entries (ippeiogawa and Lonnie both say so). boristown's four-GPU version scored 5.00 private, and every documented fork landed within two tasks of it.

**Seed variance is the size of the field.** The toy below is illustrative, not anyone's notebook: assume a fork that always solves 4 private tasks and solves each of 8 borderline tasks with probability 0.3.

```python
# Illustrative toy, not any team's notebook: how much can a seed move a score
# when 120 tasks decide the board? Assume a forked notebook that always solves
# 4 private tasks and solves each of 8 "borderline" tasks with probability 0.3.
import random

N_TASKS, SURE, BORDER, P = 120, 4, 8, 0.3

def run(seed):
    rng = random.Random(seed)
    solved = SURE + sum(rng.random() < P for _ in range(BORDER))
    return 100 * solved / N_TASKS

scores = sorted(run(s) for s in range(20))
print("20 seeds:", [round(s, 2) for s in scores])
print(f"min {scores[0]:.2f}  median {scores[10]:.2f}  max {scores[-1]:.2f}")
print(f"expected {100*(SURE + BORDER*P)/N_TASKS:.2f}")
```

```console
20 seeds: [4.17, 4.17, 4.17, 4.17, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.83, 5.83, 5.83, 5.83, 5.83, 5.83, 6.67, 7.5, 7.5]
min 4.17  median 5.00  max 7.50
expected 5.33
```

Twenty identical notebooks with expected score 5.33 spread from 4.17 to 7.50, wider than the whole 5.00 to 6.67 band of ranks 4 to 20; fourteen land inside it. The assumptions are invented, but the shape matches what sanyul and Lonnie measured, and the [AIMO 3 post](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) found the same on 50 problems: when the field shares a backbone, the order measures noise.

**Submission choice cost real points, in both directions** (the ARChitects' 2.64, NVARC's queue, ippeiogawa's gained place). With one submission a day, pick on stability, not on a public score drawn from 120 tasks.

**The test set itself moved.** Greg Kamradt's "Test Set Edits" thread (discussion 573301) records task fixes after community reports; one corrected task is 0.83 points.

## 11. What did not work

| What | Result | Who reported it |
|---|---|---|
| Reasoning models and test-time code generation | Too slow for 12 h on 4x L4 | NVARC (1st) |
| Autoregressive decoding on global-edit tasks | Cannot revise earlier cells; replaced by diffusion | the ARChitects (2nd) |
| Refinement, DPO on beam pairs, targeted ARC-2 data | Not additive | MindsAI (3rd) |
| Own DSL with ~40 primitives and synthetic generators | No real ARC task solved | Barbadillo (5th) |
| BARC induction model on ARC-AGI-2 | 0.8% on evaluation (vs ~22% on ARC-AGI-1) | Barbadillo (5th) |
| Diversity prompting; execution-feedback refinement | Worse than plain prompting; no gain over independent samples | Barbadillo (5th) |
| RL for program synthesis | 22.3% to 27% at 480 predictions, but training repeatedly collapsed | Barbadillo (5th) |
| Lowering TTT epochs to fit the clock | Score "dropped a lot" | ippeiogawa (6th) |
| Full rewrite of the public notebook | 10.4 dropped to 6 to 7 public | rxe (8th) |
| Batch-invariant kernels for determinism | Worked, but ~17% slower | NVARC (1st) |
| Picking the higher-public submission | 2.64 private points left unselected | the ARChitects (2nd) |

Almost every negative result spends test-time compute on reasoning (code generation, refinement, RL-tuned search), and lost because it could not pay for itself inside a 12-hour box.

## 12. Lessons that transfer

1. **When the benchmark hardens, last year's winning recipe becomes the floor, not the ceiling.** The 2024 notebook still scored 5 to 6.67 on ARC-AGI-2, enough for 4th to 20th, and no documented fork got above that. (The 2025 scorecard; Lonnie, ippeiogawa, rxe.)
2. **Move expensive reasoning out of the notebook and into the data.** NVARC used a 120B model to write and cross-check programs offline, then compressed the result into a 4B model the Kaggle box could adapt per puzzle. (NVARC writeup; CPMP, topic 652927.)
3. **Verify synthetic data with independent agreement, not volume.** Keep a generated example only when several independently generated solutions agree. (NVARC's output-program filter; Barbadillo's 2024 finding that more BARC data did not help.)
4. **Match the decoder to the edit pattern of the task.** Tasks with global structure favour a decoder that can revise, and the ARChitects gained by switching to masked diffusion with 2D positions. (ARChitects writeup and report.)
5. **Test-time methods compose; seeds are cheap ensembles.** TTT plus voting was nearly additive, and seed ensembles beat doubling the sample budget. (MindsAI writeup.)
6. **On a small hidden split, treat rank differences under two tasks as noise.** Pick final submissions for stability. (Lonnie; sanyul's notebook; ippeiogawa; the ARChitects' 19.17.)
7. **Adapt per task, whatever the model size.** Both tracks converge on training on each task's own examples at test time, from NVARC's 4B LLM down to CompressARC's 76K network; the open question is only where the prior comes from. (Section 9; the host's refinement-loop theme.)

### If you enter a competition like this

- Compute the value of one item on the hidden split (here ${100/120 = 0.83}$ points) before reading any leaderboard gap.
- Run your best notebook at least three times with different seeds before believing any change smaller than the spread.
- Budget wall-clock per task with a margin for the slowest 5%; a timeout loses the tail tasks entirely.
- Submit final candidates days before the deadline; a queue can decide which version counts.

Sibling posts cover the other ARC-shaped competitions: [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) (shortest program per ARC task) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) (smallest network). [ARC Prize 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) continues the story on ARC-AGI-2 and the interactive ARC-AGI-3.

## References

**Competition**

- [ARC Prize 2025 competition page](https://www.kaggle.com/competitions/arc-prize-2025)
- [Test set edits announcement](https://www.kaggle.com/competitions/arc-prize-2025/discussion/573301)
- [ARC-AGI-2 changelog](https://github.com/arcprize/ARC-AGI-2/blob/main/changelog.md)

**Writeups by rank**

- 1st, NVARC: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc); forum topics [614436](https://www.kaggle.com/competitions/arc-prize-2025/discussion/614436), [615018](https://www.kaggle.com/competitions/arc-prize-2025/discussion/615018), [652927](https://www.kaggle.com/competitions/arc-prize-2025/discussion/652927)
- 2nd, the ARChitects: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025); [report](https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/)
- 3rd, MindsAI & Tufa Labs: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution); [solution PDF](https://github.com/jcole75/arc_2025_mindsai/blob/main/MindsAI_Tufa_Labs_2025_Solution.pdf)
- 4th, Lonnie: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/arc-prize-2025-competition-writeup-5th-place)
- 5th, Guillermo Barbadillo: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/exploring-the-combination-of-search-and-learn-for); [solution summary](https://ironbar.github.io/arc25/05_Solution_Summary/)
- 6th, ippeiogawa: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb10-00-with-small-change-to-2024architects)
- 8th, rxe: write-up in the [notebook](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked); forum topic [614586](https://www.kaggle.com/competitions/arc-prize-2025/discussion/614586)
- Ranks 7, 9 to 20: no writeup found (18th and 20th published notebooks, listed under Code).
- 250th private (13th public), Amelia Pastry Shop: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb-8-33-with-architects-approach-and-a-0-5b-model)
- 1,026th, Tong Hui Kang: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/my-attempt-at-arc-agi-2); [blog post](https://blog.huikang.dev/2025/11/04/arc-agi-2-attempt.html)
- 1,201st, VishnuDharma: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/vishnudharma-arc-solver-a-hybrid-ai-framework)
- 1,427th, Lyubomir Klyambarski: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/llm-guided-evolutionary-visual-transformation-0-s)
- [All writeups tab](https://www.kaggle.com/competitions/arc-prize-2025/writeups) (10 writeups; 11 with rxe's notebook)

**Code**

- 1st, NVARC: [1ytic/NVARC](https://github.com/1ytic/NVARC)
- 4th, Lonnie: [notebook](https://www.kaggle.com/code/lonnieqin/lb-5-83-baseline-from-1st-place-of-2024)
- 8th, rxe: [notebook](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked)
- 18th, sanyul: [notebook](https://www.kaggle.com/code/sanyul/lb-5-83-baseline-from-1st-place-of-2024)
- 20th, boristown team: [notebook](https://www.kaggle.com/code/boristown/baseline-from-1st-place-of-2024)
- Root public notebook, the ARChitects 2024: [notebook](https://www.kaggle.com/code/dfranzen/arc-prize-2024-solution-by-the-architects)

**Papers and other sources**

- [ARC Prize 2025 results analysis](https://arcprize.org/blog/arc-prize-2025-results-analysis), host blog
- [ARC Prize 2025 technical report, arXiv 2601.10904](https://arxiv.org/abs/2601.10904)
- [MindsAI ARC paper, arXiv 2506.14276](https://arxiv.org/abs/2506.14276)
- [mindware/arc-agi-mega](https://huggingface.co/datasets/mindware/arc-agi-mega), MindsAI dataset

**ARC-AGI-2 and the host**

- [ARC-AGI-2 paper, arXiv 2505.11831](https://arxiv.org/abs/2505.11831)
- [ARC-AGI-2 overview](https://arcprize.org/arc-agi/2)
- [Announcing ARC-AGI-2 and ARC Prize 2025](https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025), launch blog with baseline costs
- [ARC Prize 2025 competition archive](https://arcprize.org/competitions/2025/archive), rules and paper-award rubric

**Paper awards 2025**

- 1st, Jolicoeur-Martineau, TRM: [arXiv 2510.04871](https://arxiv.org/abs/2510.04871); [code](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)
- 2nd, Pourcel, Colas and Oudeyer, SOAR: [arXiv 2507.14172](https://arxiv.org/abs/2507.14172); [code](https://github.com/flowersteam/SOAR)
- 3rd, Liao and Gu, CompressARC: [arXiv 2512.06104](https://arxiv.org/abs/2512.06104); [blog post](https://iliao2345.github.io/blog_posts/arc_agi_without_pretraining/arc_agi_without_pretraining.html); [code](https://github.com/iliao2345/CompressARC)
- Runner-up, Joffe and Eliasmith: [arXiv 2511.08747](https://arxiv.org/abs/2511.08747); [code](https://github.com/ijoffe/ARC-VSA-2025)
- Runner-up, Berman: [write-up](https://jeremyberman.substack.com/p/how-i-got-the-highest-score-on-arc-agi-again); [code](https://github.com/jerber/arc-lang-public)
- Runner-up, Pang: [write-up](https://ctpang.substack.com/p/arc-agi-2-sota-efficient-evolutionary)
- Runner-up, Guichard et al., ARC-NCA: [arXiv 2505.08778](https://arxiv.org/abs/2505.08778); [project page](https://etimush.github.io/ARC_NCA/)
- Runner-up, Ho et al., ArcMemo: [arXiv 2509.04439](https://arxiv.org/abs/2509.04439); [code](https://github.com/matt-seb-ho/arc_memo)
- Honourable mention, Hu et al., VARC: [arXiv 2511.14761](https://arxiv.org/abs/2511.14761); [code](https://github.com/lillian039/VARC)
- Honourable mention, Franzen, Disselhoff and Hartmann, Product of Experts: [arXiv 2505.07859](https://arxiv.org/abs/2505.07859)
- Honourable mention, Barbadillo: [solution summary](https://ironbar.github.io/arc25/05_Solution_Summary/)
- Honourable mention, Das, Ghugarkar, Bhat and McAuley, CoreThink: [code and paper](https://github.com/CoreThink-AI/arc-agi-2-reasoner)
- Honourable mention, McGovern, TTA of TRM: [paper PDF](https://trelis.com/wp-content/uploads/2025/11/mcgovern_test_time_adaptation_trm.pdf)
- Honourable mention, Acuaviva et al.: [arXiv 2510.24448](https://arxiv.org/abs/2510.24448); [code](https://github.com/PabloAcuaviva/visual-intelligence)
- Honourable mention, Cole and Osman (MindsAI): [arXiv 2506.14276](https://arxiv.org/abs/2506.14276)
- Honourable mention, Sorokin and Puget (NVARC): [paper in the repo](https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf)
