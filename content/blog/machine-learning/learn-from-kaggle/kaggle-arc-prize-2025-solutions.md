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
readTime: 75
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
| 4 | Lonnie | 6.67 | 343 (4.17) | Fork of a fork of the ARChitects-2024 notebook; changed seeds, reverted to the original checkpoint | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/arc-prize-2025-competition-writeup-5th-place) |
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

The podium held its order but lost 3.61 (NVARC), 5.14 (the ARChitects) and 2.78 (MindsAI) points. 3rd to 4th is 5.97 points, over three times the whole spread of ranks 4 to 20. Inside that band public order barely predicts private: Lonnie climbed from 343rd with the same submission, while Barbadillo, rxe and ippeiogawa, the public leaders among the forks at 10 to 12, finished at about 6 (for rxe and ippeiogawa the best public and the scored private are different submissions, so this compares notebooks, not one notebook's drop).

One team is missing entirely. Giotto.ai led the public board "till the last minute" per the NVARC team (topic 614436); a mid-competition arcprize.org snapshot listed it at 27.08% (unverified). It is on neither final board in the API, and nothing we found explains why.

## 5. The top-20 landscape

![Top-20 technique matrix: everyone trained on the hidden tasks at test time; only ranks 1 to 3 pretrained their own model](/imgs/blogs/kaggle-arc-prize-2025-solutions-4.webp)

The matrix counts what nine documented scored entries did (ranks 1, 2, 3, 4, 5, 6, 8, 18 and 20). Eleven columns are question marks: ranks 7, 9 to 17 and 19 published nothing we could find, including rank 7's four-person team. Those columns stay unknown; nothing in this post assigns them a method.

**Table stakes.** Test-time training on the hidden tasks' own augmented demonstrations: 9 of 9. Seven of them train per task; MindsAI fine-tunes once on all test tasks together, and boristown's root baseline trains one adapter per GPU over its share of the tasks. Augmentation-based rescoring or voting: 8 of 9, with the ARChitects' candidate selection for their diffusion model not described in enough detail to count. LoRA at test time and depth-first search (DFS) decoding: 7 of 9 each, everyone in the 2024 lineage plus NVARC.

**The single line between the top 3 and ranks 4 to 20** is off-Kaggle pretraining on ARC-specific data: 3 of 9, and those 3 are exactly the only entries above 7%. NVARC used 32 H100s for 27 hours on 3.26 million samples. The ARChitects ran about 175k pretraining steps on eight H100s. MindsAI trained on Google TPUs over many months. Everyone else, as far as the writeups show, reused the 2024 ARChitects checkpoint.

Every count in this section is recounted from the cells of the matrix, row by row: test-time training has 9 filled cells, augmentation rescoring 8 filled and 1 question mark (rank 2), LoRA and DFS 7 filled each, off-Kaggle pretraining 3 filled (ranks 1 to 3) and 6 empty.

**What nobody did:** program synthesis in a scored submission, 0 of 9. Barbadillo researched it all year; NVARC moved code generation out of the notebook and into its training-data pipeline.

**Contradictions worth knowing.**

| Question | One side | Other side |
|---|---|---|
| Pick the best public sub or the most stable? | ippeiogawa (6th) picked the two most consistent subs and gained a place | the ARChitects (2nd) picked the higher-public sub and left an unselected 19.17 private on the table |
| Is seed variance noise or a hyperparameter? | Lonnie (4th): the seed is a first-class hyperparameter at 120 tasks | sanyul (18th notebook): 4.17 to 5.83 across five identical runs, "reason remains unknown" |
| Reasoning and code at test time? | Barbadillo (5th): search-and-learn adds ~5 points on ARC-AGI-1 | NVARC (1st): too slow under Kaggle limits, belongs in pretraining data |

## 6. The winning solution, explained: NVARC

![NVARC: a gpt-oss-120b funnel to 103,253 verified puzzles, then Qwen3-4B with per-puzzle TTT, DFS and rescoring](/imgs/blogs/kaggle-arc-prize-2025-solutions-6.webp)

NVARC is Ivan Sorokin and Jean-François Puget (CPMP), both at NVIDIA. Their summary: "Kaggle compute limits forces us to focus on efficiency." Reasoning models were too slow, so "the heavy lifting (generative LLM for puzzle understanding + code gen)" moved out of the notebook and into synthetic data built before the competition clock mattered. The team published far more than the Kaggle writeup: an eight-page paper ([nvarc_2025.pdf](https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf)), the full [1ytic/NVARC](https://github.com/1ytic/NVARC) repository with the data-generation scripts, the pretraining launch files, the winning notebook and the TRM experiments, and four forum threads ([614436](https://www.kaggle.com/competitions/arc-prize-2025/discussion/614436), [615018](https://www.kaggle.com/competitions/arc-prize-2025/discussion/615018), [651671](https://www.kaggle.com/competitions/arc-prize-2025/discussion/651671), [652927](https://www.kaggle.com/competitions/arc-prize-2025/discussion/652927)). Everything below is checked against those sources. The repository carries no licence file, so its code is shown here as paraphrased pseudocode with file and line references, not copied.

The pipeline has three stages, and the paper is explicit about why it took this shape: early in the competition every approach "quickly overfit" the 1,000 public training puzzles, so the team "decided to shift full focus on creating good synthetic puzzles."

### Stage 1: synthetic puzzles that a program can vouch for

Asking an LLM for "new ARC puzzles" produces noise, because nothing checks that a puzzle has one consistent rule. NVARC built a four-step funnel. The first two steps are LLM text; the last two are checked by executing code.

1. **Descriptions.** The seeds are H-ARC (natural-language solution descriptions written by more than 1,700 humans, a source the paper calls "surprisingly underestimated") plus 160 human descriptions from BARC. From these, 716 ARC-AGI-2 training puzzles were summarised three times each, once by claude-opus-4 and twice by gpt-oss-120b. Later the team hand-labelled 29 evaluation puzzles (20 to 30 minutes each) and used them as few-shot examples for claude-sonnet-4.5 to summarise 91 more evaluation puzzles and 1,000 training puzzles. The total is ${716 \times 3 + 29 + 91 + 1000 = 3268}$ summaries, each in five sections: input generation, solution steps, rules summary, key insight, puzzle concepts.
2. **Mixing.** gpt-oss-120b, served through NVIDIA NeMo-Skills on one eight-H100 node at about 15k tokens per second, mixes two summaries into a new, harder one: 266,593 of them.
3. **Inputs.** The LLM writes a Python input-grid generator plus unit tests; a generator passes only if it yields at least 30 unique grids that all pass the tests (`--num-grids 30` in `SDG/scripts/generate_input_grids.py`). About 70% passed for mixes of training puzzles, about 50% for mixes of evaluation puzzles. 126,901 survived.
4. **Outputs by majority.** The LLM writes the transformation program many times independently, and each program is run on every generated input. The paper's example: 20 programs, 15 producing identical outputs. 103,253 puzzles survived, each with about 30 input and output pairs.

![NVARC's real filter: per input grid the majority output becomes the label; programs that disagree are dropped, not the puzzle](/imgs/blogs/kaggle-arc-prize-2025-solutions-30.webp)

Step 4 is the clever part, and the code is more forgiving than "keep it only if every program agrees". In `SDG/scripts/make_pairs.py` (lines 82 to 114), the rule is a vote per input grid. Paraphrased:

```python
# Paraphrase of NVARC's SDG/scripts/make_pairs.py, lines 82-114 and 145-147
# (the repo has no licence, so this is pseudocode, not a copy).
for puzzle in puzzles:
    pairs, agreeing_programs = [], None
    for grid in puzzle.generated_inputs:
        outputs = {program: run(program, grid) for program in puzzle.programs}
        label, votes = most_common(outputs.values())
        if label == "none" or votes < 8:          # min_majority_per_grid = 8
            continue                              # this grid has no trustworthy label
        pairs.append((grid, label))
        winners = {p for p, out in outputs.items() if out == label}
        agreeing_programs = winners if agreeing_programs is None else agreeing_programs & winners
    if len(pairs) < 12:                           # min_pairs_per_puzzle = 12
        continue
    if len(agreeing_programs) < 4:                # min_correct_solutions = 4
        continue
    keep(puzzle, pairs)                           # then reject all-identical or one-colour grids
```

Line by line: each input grid gets the most common output across all programs as its label, but only if at least 8 programs produced it, so a grid where the programs scatter is dropped rather than labelled. The set of "correct" programs is intersected across grids, so a program that disagrees with the majority even once leaves the set; the puzzle stays. A puzzle needs at least 12 labelled grids and at least 4 programs that matched the majority on every one of them. In the paper's example, the 5 disagreeing programs are discarded and the puzzle is kept with the 15 that agree.

The toy below (illustrative, not NVARC's code, with thresholds scaled down to six programs) shows the behaviour: two correct implementations written twice, one that stops a cell short, and one that crashes. The puzzle survives; the two bad programs do not.

```python
# Illustrative toy, not NVARC's code: the majority-vote filter behind synthetic puzzles.
# An LLM writes one input generator and several independent output programs for the
# same puzzle summary. Per input grid, the most common output becomes the label;
# programs that disagree with the label are dropped. The puzzle survives if enough
# grids have a clear majority and enough programs agree on all of them.
import random
from collections import Counter

def gen_input(rng, n=6):
    g = [[0]*n for _ in range(n)]
    r, c = rng.randrange(n), rng.randrange(n)
    g[r][c] = rng.randint(1, 9)
    return g

def diag(g, stop_short=0):           # "extend each coloured cell diagonally down-right"
    n = len(g); out = [row[:] for row in g]
    for r in range(n):
        for c in range(n):
            if g[r][c]:
                k = 1
                while r+k < n-stop_short and c+k < n-stop_short:
                    out[r+k][c+k] = g[r][c]; k += 1
    return out

def diag_v2(g):                      # independently written, same rule
    n = len(g); out = [row[:] for row in g]
    for r, c, v in [(r, c, g[r][c]) for r in range(n) for c in range(n) if g[r][c]]:
        for k in range(n):
            if r+k < n and c+k < n:
                out[r+k][c+k] = v
    return out

def crashes(g):
    raise ValueError("LLM bug")

programs = {"P1": diag, "P2": diag_v2, "P3": diag, "P4": diag_v2,
            "P5": lambda g: diag(g, stop_short=1), "P6": crashes}

def filter_puzzle(programs, n_grids=20, min_majority=3, min_pairs=12, min_correct=3, seed=0):
    rng = random.Random(seed)
    pairs, correct = [], set(programs)
    for _ in range(n_grids):
        x = gen_input(rng)
        outs = {}
        for name, p in programs.items():
            try:
                outs[name] = str(p(x))
            except Exception:
                outs[name] = "none"
        label, votes = Counter(outs.values()).most_common(1)[0]
        if label == "none" or votes < min_majority:
            continue
        pairs.append((x, label))
        correct &= {k for k, v in outs.items() if v == label}
    kept = len(pairs) >= min_pairs and len(correct) >= min_correct
    return kept, len(pairs), sorted(correct)

kept, n_pairs, agreeing = filter_puzzle(programs)
print("puzzle kept:", kept, "| grids with a clear majority:", n_pairs)
print("programs that matched the majority on every kept grid:", agreeing)
```

```console
puzzle kept: True | grids with a clear majority: 20
programs that matched the majority on every kept grid: ['P1', 'P2', 'P3', 'P4']
```

Agreement is not proof (several programs can share a misreading of the summary), but it cheaply removes the commonest failure, a wrong answer key, without throwing away a puzzle because one sample was sloppy. The [synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation) post covers this verify-before-train pattern in general. NVARC also tested BARC's 100k-scale LLM-generated puzzles as training data and removed them; Puget had already found in 2024 that BARC "was not useful" for his 2D transformer. Quality, not volume, made the difference.

### Stage 2: compress the puzzles into a 4B model

The 104,539 unique puzzles were expanded into 3,255,481 augmented training samples of up to 7 pairs each (paper Table 1):

| Source | Unique puzzles | Augmentations each | Samples | Share |
| --- | ---: | ---: | ---: | ---: |
| MINI-ARC | 147 | 256 | 37,632 | 1.2% |
| ConceptARC | 160 | 256 | 40,960 | 1.3% |
| RE-ARC | 400 | 256 | 102,392 | 3.2% |
| ARC-AGI-2 training | 609 | 256 | 155,904 | 4.8% |
| NVARC training subset | 47,337 | 24 | 1,132,633 | 34.8% |
| NVARC full subset | 55,886 | 32 | 1,785,960 | 54.9% |

The "full" subset is the one built with the evaluation-puzzle summaries; together NVARC's own puzzles are 89.7% of the samples. The format is minimal. Grids are written row by row inside the Qwen3 chat template, input as the user turn and output as the assistant turn, and the tokenizer is cut down (`cut_tokenizer.ipynb`) to 16 tokens: ten digits, newline, "user", "assistant", two special tokens and padding. Qwen3-4B (the `Qwen3-4B-Thinking-2507` checkpoint, its thinking ability irrelevant here) was trained with full supervised fine-tuning using NVIDIA NeMo RL on the Megatron backend: 4 nodes of 8 H100s for 27 hours, 864 H100-hours. The launch script `ARChitects/run_sft_4b.sh` gives the rest: one epoch of 12,716 steps at global batch 256 (${12716 \times 256 = 3{,}255{,}296}$, the whole sample set once), learning rate 1e-4 decaying linearly to 1e-7 after 200 warmup steps, gradient clipping 0.5, tensor parallel 8, context parallel 2, and sequence packing up to 256,000 tokens per micro-batch. Local validation was loss on the augmented 120 evaluation puzzles, which tracked the public board even though those puzzles' descriptions had fed the generator.

Why 4B? Twelve hours on four L4s for 240 hidden tasks caps the model there once every puzzle needs its own fine-tune and search. The paper's post-deadline comparison shows the trade (the "evaluation score" column is out of 120 puzzles):

| Model (same 3.2M samples) | Evaluation score | Kaggle run time | Public score |
| --- | ---: | ---: | ---: |
| Qwen3-VL-2B (LLM part only) | 25 | 6 h 10 min | 22.22 |
| Qwen3-4B-Thinking-2507 | 30 | 12 h | 29.72 |

Re-runs of the same notebook moved scores by 1 to 2 points. The 4B fills the whole box; the 2B leaves half of it idle and is still 7.5 points behind.

### Stage 3: on Kaggle, adapt and search per puzzle

At test time NVARC ran the ARChitects' 2024 playbook on its own model, rebuilt for four GPUs. The winning notebook's solver (cell 4 of `ARC-AGI1/002_ivan_arc1.ipynb`, identical to the scored Kaggle notebook) spawns one worker per L4, and each worker pulls puzzles from a shared queue.

**Per-puzzle fine-tuning.** For each puzzle the worker reloads a freshly initialised LoRA adapter saved at start-up, so no puzzle inherits another's weights. The adapter is rank 256, alpha 32, rank-stabilised (rsLoRA), with no dropout, on every attention and MLP projection plus the embedding and output layers. Its training set is 16 augmented copies of that puzzle's demonstrations (dihedral transforms, colour permutations, shuffled example order). One epoch at learning rate 5e-5, cosine schedule, 10% warmup, batch 1, bf16, no 4-bit quantisation, no gradient checkpointing, FlashAttention-2 through Unsloth. A stored log shows 128 steps in about 28 seconds and 60 to 86 seconds per puzzle end to end. Ivan dropped 4-bit for "accuracy and speed", noting that quantisation slows inference, and spent about three days making Unsloth work at all.

**Batched DFS.** The solver runs depth-first search on 16 augmented views of each test input, four at a time. A branch survives while its cumulative negative log-probability stays below `-log(0.2)`, so every completion whose total probability is at least 20% is returned. Each DFS call is capped at 540 seconds and each puzzle at 1,200. Batching made DFS "scale almost linearly with batch size" but nondeterministic; Thinking Machines' batch-invariant kernels fixed that and improved local scores, but cost about 17% speed, so NVARC left them out.

![Illustrative: DFS keeps every path above 20% probability; candidates are ranked by DFS hits plus mean log-prob under 8 shared augmentations](/imgs/blogs/kaggle-arc-prize-2025-solutions-32.webp)

**Rescoring.** Every distinct candidate grid is scored under exactly the same 8 augmentations (seeded by a hash of the puzzle key), so totals are comparable across candidates. After the deadline the team settled on a better rule, `getter_kgmon` in the notebook's `arc_decoder.py`: a candidate's score is the number of times DFS found it across views plus its mean log-probability over the 8 augmentations. A grid found under 11 of 16 views with a mean log-prob of -0.9 scores 10.1 and beats one found 9 times at -0.6 (8.4): agreement across viewpoints dominates, likelihood breaks ties. The top two become the attempts. (If LoRA at this rank is new to you, the [LoRA and PEFT debugging](/blog/machine-learning/debugging-training/debugging-lora-and-peft) post covers the failure modes.)

### The TRM side bet, and the deadline that went wrong

![Public-board scores from NVARC's paper: TRM improved fast on its own, but moved the 2B by under a point and the 4B not at all](/imgs/blogs/kaggle-arc-prize-2025-solutions-31.webp)

In the last ten days NVARC also tried a Tiny Recursive Model (TRM, the 2025 paper-award winner, section 9). The paper's section 4 is a compact ablation in prose:

| Configuration | Public score | When |
| --- | ---: | --- |
| TRM, original data recipe (batch 3,072, lr 3e-4, 24 h on 8 H100s) | 2.08 | in competition |
| TRM, pretrained on 4,073 puzzles (3k synthetic + original), 2,000 test-time epochs, about 2 h | 7.5 | in competition |
| Same, 4,000 test-time epochs, under 4 h | 10.0 | after deadline |
| Qwen3-2B alone | 21.53 | in competition |
| Qwen3-2B + TRM, first untuned ensemble | 20.28 | in competition |
| Qwen3-2B + TRM | 22.50 | late submission |
| Qwen3-4B, 10-hour run | 27.22 | late submission |
| Qwen3-4B, 10-hour run + TRM | 27.22 | late submission |
| Qwen3-4B, selected final | 27.64 (24.03 private) | in competition |
| Qwen3-4B, full run with hit-count rescoring | 29.72 | after deadline |

The obstacle was TRM's puzzle-embedding table: 512 parameters per puzzle and augmentation, which for 100k synthetic puzzles at 1,000 augmentations each is about 51B extra parameters. "TRM is claimed to be tiny because it contains 7M parameters. This is misleading," the paper says. So the team pretrained on a 4,073-puzzle subset (256 augmentations each, 1,041,207 samples; `H_cycles=3`, `L_cycles=4`, two layers, EMA) and, at test time on Kaggle, reset every embedding to the mean of the pretrained ones, raised `H_cycles` to 4, cut `halt_max_steps` to 10, and fine-tuned for 2,000 epochs. TRM emitted 10 attempts, Qwen rescored them with its own candidates, and the ensemble solved 2 or 3 puzzles Qwen missed, of which Qwen's rescoring kept about one. On the 4B it added nothing.

The leaderboard API settles which entry won: the 24.03 private score belongs to the same submission as the 27.64 public, the Qwen3-4B run without TRM. TRM was the other selected final (the 2B ensemble). Ten more days of TRM training after the competition reached 18.05% pass@2 on public evaluation, which CPMP estimated would have meant roughly 15% public and 8% private on Kaggle: a real model, still far behind the 4B. As CPMP put it in topic 651671, "Ensembling is about having one great model (here Qwen 4B) and other models that can add a bit to it."

The final day did not go to plan either. The preferred version sat 10 hours in the submission queue; the selected one ran out of time on the last ~5% of tasks. Ivan later reported that the unpicked code scored exactly the same public score as a late submission, and a post-deadline run with the better rescoring rule scored 29.72 public. NVARC still won by 7.5 points.

### How the solution evolved

| When | Milestone | Source |
| --- | --- | --- |
| March to spring 2025 | Direct training on the public puzzles overfits; switch all effort to synthetic data; adopt the ARChitects pipeline "because it perfectly scales with data size" | paper §2, §3 |
| Mid competition | Summaries v1 (opus-4 + gpt-oss), mixes, input and output programs; BARC tested and removed | paper §2, §3.5; `SDG/prompts` |
| Late September | claude-sonnet-4.5 summaries of evaluation puzzles become the "NVARC full" subset (54.9% of samples) | paper §2.1 |
| From about 24 October | TRM experiments; 2B + TRM ensemble working the day before the last | paper §4 |
| 3 November | Deadline: 4B alone 27.64 public, 24.03 private | leaderboard API |
| 8 November | Late submission 29.72 with the hit-count rescoring | topic 615018 |
| 6 December | TRM after ten more days: 18.05% pass@2 on public evaluation | topic 652927 |

**What they tried that failed.** Training directly on the public puzzles (overfit), BARC data (no gain), batch-invariant inference (17% slower), 4-bit loading and gradient checkpointing (slower, less accurate), reasoning models and test-time code generation ("too slow"), TRM on the full synthetic set (the embedding table explodes), and the TRM ensemble on the 4B (no gain). CPMP on recurrence over the main model: "Recurring over the main model is expensive. We used all the 12 hours we got."

**Assessment.** The source of the gain is the data, and the ablation that says so is the cleanest one in the competition: NVARC's Kaggle-time machinery is the ARChitects' 2024 recipe almost unchanged (per-task LoRA, DFS, augmented rescoring), and the 2024 recipe on the 2024 checkpoint is what ranks 4 to 20 ran, at 5 to 6.67 private. Same test-time pipeline, different pretrained model, four times the score. Inside NVARC's own ablations, the 2B versus 4B row says model capacity carries a further 7.5 public points, the post-deadline fixes (a run that finishes, plus the hit-count rescoring) about 2, and TRM nothing at the 4B. The costs are front-loaded and large: hundreds of thousands of LLM calls for the generator, 864 H100-hours for one SFT run, and a human labelling 29 evaluation puzzles, which also means the generator has seen descriptions of the evaluation set; the 3.61-point public-to-private drop is consistent with mild overfitting to it. It transfers well. "Use an expensive model offline to write and cross-check training data, then distil into a model small enough to adapt per instance" is a pattern that works anywhere inference is budgeted, and majority-vote labelling across independent programs is a reusable data-quality gate. Compared with the ARChitects' bet on a better decoder and MindsAI's bet on years of pretraining a small encoder-decoder, NVARC's bet on synthetic data won by 7.5 points, and it is the one that scales with money rather than with insight.

## 7. Ranks 2 to 10 in depth, then everyone else

### 2nd: the ARChitects (16.53)

![Autoregressive decoding locks an early wrong cell; masked diffusion revises it later](/imgs/blogs/kaggle-arc-prize-2025-solutions-7.webp)

The 2024 winners (Daniel Franzen, Jan Disselhoff, David Hartmann) published a short [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025), a long [technical report](https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/) hosted by their compute sponsor Lambda, the pretraining code in [LambdaLabsML/ARC2025_Solution_by_the_ARChitects](https://github.com/LambdaLabsML/ARC2025_Solution_by_the_ARChitects) (Apache-2.0), and the scored [Kaggle notebook](https://www.kaggle.com/code/dfranzen/arc-prize-2025-by-the-architects) unchanged. Their 2024 method has its own paper, [Product of Experts with LLMs](https://arxiv.org/abs/2505.07859), whose ablations explain why the whole 2025 board forked them.

**The autoregressive half.** For the first half of the competition they upgraded the 2024 pipeline on Mistral-NeMo-Minitron-8B, trained longer on more data (including ARC-Heavy) and with per-task TTT. The report quantifies each change:

| Component | 2024 | 2025 | Stated effect |
| --- | --- | --- | --- |
| Test-time training | all tasks together | one task at a time | not quantified |
| DFS decoding | one token per step | speculative: guess 16 to 32 tokens per step | about 4.7x faster search |
| DFS probability cutoff | 17% | 7% | more candidates, paid for by the speed-up |
| Scoring | full forward per augmentation | prefix KV cache for examples and test input | about 5.8x faster scoring |
| Scoring augmentations | 8 | 32 | "more stable selection" |

That pipeline briefly topped the public board on 21 July and reached 16.94% public on 11 August. Then they replaced it.

**Why diffusion.** After ICML 2025 the team concluded that an autoregressive model could not handle tasks that require understanding and altering the global structure of the answer (they cite task 16b78196, unsolved by anyone they knew of, and 5dbc8537, which their final model solved). An autoregressive decoder is never trained to revise its first guess; revision happened only implicitly through product-of-experts rescoring, and dihedral and colour augmentations were not enough to fix its failures on "puzzle and simulation tasks" and diagonal lines. The figure above shows the failure on a diagonal.

**The model.** The final system is a masked-diffusion language model, LLaDA-8B-Base, which starts from a grid of masked positions and fills them over many steps. Every grid gets a delimiter row and column and is padded to a fixed 32 by 32 canvas, and the 1D RoPE is replaced by a 2D variant based on Golden Gate RoPE: a fraction (0.381) of each head's rotary frequency pairs encode position along many directions spaced by the golden angle, not only rows and columns, so the model can "look across the grid from multiple angles". The [diffusion language models](/blog/machine-learning/large-language-model/diffusion-language-models-architecture-training-finetuning) post explains the training objective in depth.

![Training the diffusion model: several output grids are masked at once, each at its own random rate, while at least one stays visible](/imgs/blogs/kaggle-arc-prize-2025-solutions-35.webp)

**Pretraining.** About 175,000 steps at effective batch 8 on eight H100s, 39 hours, as a rank-512 rsLoRA that also adapts the embeddings and output head. The data is ReARC (the easiest half of each generator dropped), ARC-GEN-100K, ARC-AGI-1 and the ARC-AGI-2 training set, ARC-Heavy and ConceptARC; the ARC-AGI-2 evaluation line is commented out of the training script, which is why their evaluation numbers count as held out. One change sped training up "without harming performance": instead of masking a single output grid per task, the loss function (`llada_calculate_loss`) masks a random number of output grids, each at its own random rate, always leaving at least one fully visible, and divides each grid's loss by its masked-token count. Compute came from Lambda: one to three GH200 machines throughout, 16 H100s for the last two weeks, and about three weeks of eight A100s early on for a synthetic-data effort that was never used.

**Test time.** Each task gets 128 TTT steps on one L4 at batch 1, each step on a different random augmentation, with the last output grid always masked and a mask rate of `rand()**0.5`, biased toward heavy masking. The report says a rank-32 LoRA; the scored notebook sets `r=64, lora_alpha=16`, rsLoRA. Then comes the trick the team calls its "most impactful addition".

![Illustrative: soft masking lets LLaDA revise its own guess; over 2 x 51 steps the two most-visited grids become the attempts](/imgs/blogs/kaggle-arc-prize-2025-solutions-33.webp)

**Soft-masked recursive sampling.** A diffusion model outputs a probability distribution per cell, which has the same form as its input if inputs are allowed to be continuous mixtures of token embeddings. So the ARChitects feed the model's own normalised output back in, and add the mask embedding to every output position, which tells the model "this still needs improvement". The inference loop in the notebook (cell 15, Apache-2.0):

```python
    for step, T_mask in enumerate(T_mask_schedule):
        if step % steps == 0: current[..., :10] = 0
        ds = single_task_ds.augment(n=1, seed=seed+step, tp=True, rt=True, perm=True, shfl_ex=True)  # single random aug
        # ... transform `current` into this augmentation's frame, run LLaDA, invert the logits back
        logits = sum(logits) / (T_logits * len(logits))  # PoE

        logits_norm = logits / logits.max(-1).std()
        logits_norm -= logits_norm.max(-1).mean()
        logits_norm += 1-T_mask
        logits_norm = logits_norm.clip(min=0)
        norm = np.linalg.norm(logits_norm, axis=-1).clip(min=1)
        logits_norm /= norm[..., None]
        current[..., :10] = logits_norm

        pred = logits.argmax(-1)
        visited_count[tuple(map(tuple, pred.tolist()))] += 1
    # ...
    visited_sorted = sorted(visited_count.items(), key=lambda x: x[1])
    guess1 = np.array(visited_sorted[-1][0]) if 1 <= len(visited_sorted) else empty
    guess2 = np.array(visited_sorted[-2][0]) if 2 <= len(visited_sorted) else empty
```

Line by line. `current` is a soft input per output cell: ten colour weights plus a mask weight that stays at 1 for every cell throughout (`current[..., 10] = 1`, set earlier in the cell). The schedule is `steps = 51` and `n_restarts = 2`, so `T_mask_schedule` runs 102 steps, and the first line of each round zeroes the colour weights, a cold restart. Every step draws a fresh random augmentation (transpose, rotation, colour permutation, shuffled examples), runs the model in that frame and maps the logits back. The normalisation block shifts the logits by `1 - T_mask`; `T_mask` falls linearly from 1.0 to -4.0 over a round, so the colour signal grows from nothing to five times the mask weight as the round proceeds, then is clipped at zero and L2-normalised before being written back. The argmax grid of every step is counted, and the two most-visited grids are the attempts. The report explains why counting is needed: convergence alone "was not stable enough", the model can flip between two or more states, so the loop runs a fixed budget and lets frequency decide.

**The shape problem.** A diffusion model fills a fixed canvas, so it must know the output size first. A second LLaDA, fine-tuned from the first with colours replaced by padding so only delimiters remain, predicts where the bottom-right delimiter corner sits, averaged over the 8 dihedral views. It is right about 85% of the time and gets no TTT. Tasks are processed in order of shape confidence.

**Results and the selection miss.** With a known shape the model solved about 30.5% (plus or minus 1) of held-out evaluation tasks after 128 TTT and 102 inference steps; times 85% for the shape that suggested about 26%. They got 21.67 public and 16.53 private, the drop the report reads as "some overfitting towards the evaluation set". The writeup adds: "Our best submission (using a different hyperparameter selection mechanism) achieved a public score of 19.17% and a private score of 19.17%. We didn't choose that submission due to the lower public leaderboard score." That is 2.64 private points left on the table, and second place either way. Timing explains some of it: soft masking was found five days before the end, and only 17 of their 60 submissions used the diffusion model at all.

**What the report records as tried and dropped.**

| Variant | Outcome |
| --- | --- |
| Standard discrete remask-and-sample loop | weaker than recursive refinement; one-shot sampling "substantially weaker" |
| Discrete projection plus noise injection | solved different tasks on longer loops; needed more budget; not used |
| Convergence as the selector | unstable, flips between states; replaced by visit counts |
| Distribution-alignment score (stateless) | "similarly well" to visit counts |
| Per-token confidence for early stopping | effective; threshold never tuned |
| GRPO-tuned Qwen2.5-Coder-32B writing game-screen task generators | about 1 usable output in 50 to 100; 150 curated tasks, insufficient gain |
| Other positional encodings, Canon layers, H-Net-style architectures, reasoning tokens | "Some were promising, others dead ends"; none shipped |

They also list what they would fix with another week: a single model for shape and content (the 0.85 times 30.5 multiplication is pure loss), and training on recursion, since the model never saw its own logits as input during training and longer recursions became unstable.

**The ablation the 2025 board inherited.** The ARChitects' 2024 method is the root of ranks 4 to 20, and its paper measured each stage:

![The 2024 recipe every 2025 fork inherited, stage by stage: TTT and augmentation carry most of the gain](/imgs/blogs/kaggle-arc-prize-2025-solutions-34.webp)

| Model (ARC-AGI-1 public eval, two guesses) | Base | + TTT | + 16x augmentation | + product of experts | + DFS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-3B | 14.9% | 40.9% | 52.9% | 59.5% | 61.4% |
| Mistral-NeMo-Minitron-8B | 18.3% | 44.5% | 62.5% | 67.6% | 71.6% |

For the 8B, TTT adds 26.2 points, augmentation 18.0, product-of-experts scoring 5.1 and DFS 4.0. The same paper's sampling table shows DFS at a 9% cutoff matching 4-wide beam search (71.6%) in less than a third of the runtime (20:50 against 71:39 minutes), and that replacing the product of probabilities with their average drops that row from 71.6% to 66.6%. Those two facts are why every fork kept DFS and multiplicative scoring.

**Assessment.** The diffusion switch is the most original idea on the board, and the numbers show both its promise and its cost. On the same budget it took the team from 16.94 public (autoregressive, August) to 21.67 public, and with the shape given it solved about 30.5% of held-out tasks. But the shipped system multiplies two error rates, its recursion was never trained, and its best idea arrived five days before the deadline, so the 7.5-point gap to NVARC is not a verdict on diffusion versus autoregression. It is a verdict on a system with a structural 15% shape tax and four days of tuning against one with months of data scaling. Soft-masked self-refinement with visit counting transfers to any masked-diffusion model on a structured output (layouts, tables, code edits); the shape predictor does not. Compared with NVARC, the ARChitects bet on the decoder and NVARC on the data; NVARC's bet was the one ready on time.

### 3rd: MindsAI & Tufa Labs (12.64)

![AIRV on a toy grid, and TTT plus AIRV gains over zero-shot](/imgs/blogs/kaggle-arc-prize-2025-solutions-9.webp)

Jack Cole's team (with Dries Smit, Isaiah Pressman, Mohamed Osman and Michael Hodel, who built RE-ARC) published a [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution) that points to "the full write-up with ablations": a 14-page [solution PDF](https://github.com/jcole75/arc_2025_mindsai/blob/main/MindsAI_Tufa_Labs_2025_Solution.pdf) inside the MIT-licensed repository [jcole75/arc_2025_mindsai](https://github.com/jcole75/arc_2025_mindsai) (copyright "Mindware Consulting, Inc. & Tufa Labs"), with the TPU pretraining configs and the Kaggle notebook. Tufa Labs' own [research page](https://tufalabs.ai/research/) has no 2025 ARC post; it lists the team's earlier paper, [Don't throw the baby out with the bathwater](https://arxiv.org/abs/2506.14276), which is the 2024 baseline. Both checkpoints are on Hugging Face ([arc-codet5-660m](https://huggingface.co/mindware/arc-codet5-660m), [arc-codet5-660m-scr](https://huggingface.co/mindware/arc-codet5-660m-scr)) along with the 101.6M-row [ARC Mega dataset](https://huggingface.co/datasets/mindware/arc-agi-mega). One source conflict: the writeup and PDF call 15.42% the final score; the leaderboard API shows that is the team's best public score, from a different submission than the 12.64 private.

The PDF is candid about who did what: Cole "designed, trained, and submitted the solution"; Smit's refinement work, Pressman's diffusion model and Hodel's datasets contributed experiments that were not in the final system or data built in 2024. Cole worked under contract at Tufa Labs for a year, ending October 2025, and ran the ablations afterwards on consumer GPUs.

**The model.** They went the other way on model size from NVARC and the ARChitects. Salesforce's CodeT5-Large encoder-decoder (770M) was trained for about a year, then pruned: the decoder was cut from 24 to 16 layers, one or two at a time over a month, to 660M parameters; cutting encoder layers "hurt badly". An encoder-decoder was chosen because the encoder attends in both directions, which their paper found "substantially better" than decoder-only models of similar size.

**The data.** More than 100M training examples, about 74M of them ARC-style (the Hugging Face card counts 97,058,826 training rows, 74,217,836 ARC). The 2025 additions were augmented ARC-AGI-2 tasks, about 300k Reasoning Gym examples and synthetic data of 27 ARC-2-style task types; the 2024 mix already held Hodel's ARC 1.5 and RE-ARC variants and Andreas Köpf's 2,000 to 3,000 LLM-generated concepts with verifier-checked outputs. Training mixes T5 span corruption (15% of examples, mean span 3) with an older custom span masking, and reversal augmentations (prompt reversed 5%, answer 5%, both 5%, character-level answer reversal 10%). The PDF credits that reversal "augmentation-driven data expansion" with breaking a four-month plateau, about a 100% zero-shot gain on ARC-AGI-1 and ARC 1.5. Compute was Google's TPU Research Cloud over a cumulative training history of up to 2.5 years, plus USD 12,500 of Lambda credits; no GPU-hour total is given.

**Test time.** Full fine-tuning (LoRA was "slightly less performant", layer-wise fine-tuning similar but tuning-heavy) on about 45k TTT examples built from all test tasks together, not per task, at learning rate 2e-5 picked by a small learning-rate search, with BPE tokenizer dropout 0.2 on the prompts. Then AIRV (augment, infer, reverse, vote) over 10k augmented inference items in total, beam search with 4 beams and 4 returns, and a vote over two checkpoints. About 11 hours on the four L4s. The TTT examples come from a leave-one-out "task permutation" that Cole and Osman developed in 2022 to 2023; here it is in the released code (`src/modules/dataset_generator.py`, lines 181 to 201, MIT):

```python
                    indices_for_loo = list(range(len(augmented_train_examples)))
                    shuffle(indices_for_loo)

                    for loo_idx in indices_for_loo:
                        if len(ttt_items) >= target_ttt:
                            break

                        held_out_example = augmented_train_examples[loo_idx]
                        if not (is_grid(held_out_example.get("input")) and is_grid(held_out_example.get("output"))):
                            continue

                        remaining_examples_for_prompt = [
                            ex for i, ex in enumerate(augmented_train_examples) if i != loo_idx
                        ]

                        prompt_gen_task_dict = {
                            "train": remaining_examples_for_prompt,
                            "test": [{"input": held_out_example["input"]}],
                        }

                        prompt_str = makeprompt(prompt_gen_task_dict, style=prompt_style)
```

Each augmented copy of a task yields one training item per demonstration pair: that pair's input becomes the test input, its output the target, and the remaining pairs the prompt. A task with three demonstrations and, say, 50 augmented copies gives 150 items, all with a known answer, from a task whose test answer is unknown. Voting, in `submission_handler.py`, counts whole reverse-augmented boards; row-wise, pixel-wise and logit-averaged voting were all tried and none beat it. Mixup cannot be reversed, so it is a TTT-only augmentation.

**The ablations.** All of them run a 77M CodeT5 on Hodel's ARC 1.5 set (ARC-AGI-2 is too coarse a signal at this size, and ARC-AGI-1 evaluation is in training), averaged over five repetitions, scored top-1 and top-2.

![MindsAI's ladder on a 77M model: TTT and AIRV each double beam search and stack almost additively](/imgs/blogs/kaggle-arc-prize-2025-solutions-36.webp)

| Condition (77M, ARC 1.5) | Top-1 | Top-2 |
| --- | ---: | ---: |
| Greedy zero-shot | 4.0% | 4.0% |
| Beam search, 4 beams, 4 returns | 7.1% | 10.1% |
| AIRV only | 14.0% | 20.5% |
| TTT only | 16.7% | 21.2% |
| AIRV + TTT | 29.0% | 36.5% |
| + 2 self-ensemble runs | 30.0% | 39.2% |
| + 3 self-ensemble runs | 32.2% | 41.2% |

Against greedy zero-shot, TTT alone is +430%, AIRV +412.5%, and both +812.5%: "an additive benefit (almost precisely)". These runs use deliberately small budgets; a separate run with 90K TTT and 30K AIRV items reaches 53.2% top-2, and the full 660M model with 40K TTT and 10K AIRV reaches 75% on the same set. (The earlier version of this post chained those into one 4%-to-54% ladder; they are two experiments.)

![Left: at equal compute, two seeds beat one run with twice the samples. Right: geometric plus colour does most of the work](/imgs/blogs/kaggle-arc-prize-2025-solutions-37.webp)

| Budget (TTT / AIRV items x runs) | Top-1 | Top-2 |
| --- | ---: | ---: |
| 180k / 60k, one run | 45.4% | 52.4% |
| 90k / 30k, one run | 46.0% | 53.2% |
| 60k / 20k x 3 runs | 48.0% | 54.2% |
| 90k / 30k x 2 runs | 48.3% | 55.7% |

Doubling the budget of one run buys nothing (52.4 against 53.2, inside the error bars); spending the same compute on two seeds buys 6.2% relative. Their reading: different seeds "explore a different area of the distribution".

| Augmentations used in TTT | Top-1 | Top-2 |
| --- | ---: | ---: |
| colour only | 20.2% | 27.0% |
| geometric only | 23.8% | 30.3% |
| geometric + colour | 27.6% | 35.0% |
| + mixup | 28.0% | 35.6% |
| + combine | 28.4% | 36.6% |
| + mixup + combine | 30.0% | 36.8% |
| all + input/output swap | 30.8% | 37.2% |

| BPE dropout (train / inference) | Top-1 | Top-2 |
| --- | ---: | ---: |
| off / off | 10.1% | 15.4% |
| on / off | 12.3% | 16.4% |
| on / on | 12.7% | 17.2% |
| off / on | 12.9% | 17.4% |

The 2025 augmentations add 2.2 points of top-2 over geometric plus colour, the "+6.3%" in the writeup (relative). Tokenizer dropout helps wherever it is applied, but its confidence intervals overlap heavily; the off/off cell alone spans roughly 11.5% to 19%.

**What failed.** The PDF and writeup list refinement methods (including Smit's refinement-centric model, strong zero-shot but "benefited less from TTT/AIRV"), test-time RL as DPO on beam-search pairs, ARC-2-targeted training data, model merging and Monte Carlo dropout: all "beneficial but not additive" with TTT and AIRV. The span-corruption refinement objective helped during TTT but not at inference. Pressman's diffusion model was not ready. Cole's own summary: "ARC-AGI-2 proves to be at least somewhat adversarial to the approach", 75% on ARC 1.5 against 12.64% private.

**Assessment.** MindsAI's ablations are the most transferable numbers of the competition because they isolate test-time methods on a fixed model: TTT and voting over augmentations each roughly double a model, they compose, and at a fixed budget seeds beat samples. The weakness is what they do not isolate: there is no ablation of the pretraining data or of model size on ARC-AGI-2, and that is where the 12.64 comes from; the team's own reading is that ARC-AGI-2 punishes a model whose prior is ARC-AGI-1-shaped data. The approach is the cheapest to reproduce in spirit (the writeup claims a simplified recipe keeps 90 to 95% of the gain on one GPU in 10 to 60 minutes, without a table behind it), and it is the clearest argument that test-time training plus augmented voting is a general technique, not a trick of one model family. Against NVARC it lost on data freshness: millions of synthetic examples written for ARC-AGI-2 beat years of training on data written for ARC-AGI-1.

### 4th: Lonnie (6.67), the seed and the checkpoint

![Seed changes: the same notebook scored from 3.33% (4 tasks) to 6.67% (8 tasks of 120); only the 6.67 is known to be a private score](/imgs/blogs/kaggle-arc-prize-2025-solutions-44.webp)

**What.** Lonnie ran a fork of a fork: the ARChitects' 2024 notebook, ported to four GPUs by boristown, then retuned by sanyul (who added per-task priming, trainable-layer freezing, loss masking on the first output and a 0.5 DFS cutoff). The model is the ARChitects' 2024 Mistral-NeMo-Minitron checkpoint in 4-bit, with LoRA rank 32, alpha 128, and only the first 32 layers trainable "to reduce overfitting". Each GPU first trains 240 steps (learning rate 1e-4, embeddings 1e-5, batch 8, 4 augmentation copies) on its quarter of the hidden tasks, assigned round-robin by length. Then each task gets a short "priming" run on 128 augmented copies of its own demonstrations at learning rate 5e-5 for one epoch, and inference uses at most 5 augmented prompts per test input, DFS at a 0.5 cutoff and augmented scoring. Comparing [his notebook](https://www.kaggle.com/code/lonnieqin/lb-5-83-baseline-from-1st-place-of-2024) with [sanyul's](https://www.kaggle.com/code/sanyul/lb-5-83-baseline-from-1st-place-of-2024) cell by cell, only three cells differ (Apache 2.0, Kaggle's default):

```diff
# cell 5
+RANDOM_SEED = 19920627
# cell 7 (arc_loader.py)
-    def sort_ex_by_input_size(self, seed=42, reverse=False):
+    def sort_ex_by_input_size(self, seed=19920627, reverse=False):
# cell 10 (common_stuff.py)
-            all_keys_shuffled = ds.shuffled(seed=123).keys
+            all_keys_shuffled = ds.shuffled(seed=19920627).keys
-        ds = ds.augment(tp=True, rot=True, n=2, seed=42, perm=perm_aug, shfl_ex=True).interleave(ds.length())
+        ds = ds.augment(tp=True, rot=True, n=2, seed=19920627, perm=perm_aug, shfl_ex=True).interleave(ds.length())
-    base_model = '/kaggle/input/wb55l-nemomini-fulleval-tuned'
+    base_model = '/kaggle/input/wb55l_nemomini_fulleval/transformers/default/1'
-                        seed=42,
+                        seed=19920627,
-    seed = GLOBAL_SEED + gpu + 100
+    seed = GLOBAL_SEED + gpu + 19920627
```

Read against the code, not all of these do something. `RANDOM_SEED` is never used. The `shuffled` branch is unreachable because random task splitting is switched off. The `GLOBAL_SEED + gpu + 19920627` line is immediately overridden by `set_all_seeds(GLOBAL_SEED + gpu)` in the next functions, so the per-task prompt subsample and the training augmentation still run under seed 42 plus the GPU index, and the LoRA initialisation keeps `random_state=42`. What is live: the seed that picks the 16 inference augmentations, the trainer seeds (data order) for the 240-step run and the priming, and one change the writeup does not mention, the **base-model path**, reverted from sanyul's "tuned" checkpoint to the ARChitects' original.

**Why it worked here.** It did not make the model better in any measured way. Lonnie reports the same notebook scoring from 3.33% to 6.67% across seeds ("±3.34 percentage points, equivalent to ±4 tasks out of 120"), without saying which board the 3.33 came from; the 6.67 is the private score, and the same submission scored 4.17 public. His writeup works the binomial arithmetic (a solve rate of 4% over 120 tasks has a standard deviation of about 2.15 tasks) and argues the seed is a first-class hyperparameter when 120 tasks decide ranks. On a board where one task is 0.83 points, a lucky draw is worth as much as most engineering.

**What it bought.** 343rd public (4.17) to 4th private (6.67) and USD 5k. The writeup is titled "5th place" and the host's technical report cites it under that title while listing Lonnie 4th. **Assessment:** the transferable lesson is about measurement, not method. Below the podium the leaderboard measured the draw, and the one substantive change (back to the original checkpoint) was never tested in isolation, so nobody can say whether it or the seed carried the 2.5 extra private points over sanyul. Nothing here transfers as technique; everything transfers as a warning about small hidden splits.

### 5th: Guillermo Barbadillo (6.53), search and learn

![Search and learn at 512 predictions: 23.3% pure search to 28.3% with relabelling rounds](/imgs/blogs/kaggle-arc-prize-2025-solutions-11.webp)

Barbadillo, the 2024 runner-up, documents everything: a [solution summary](https://ironbar.github.io/arc25/05_Solution_Summary/) (his script turns it into the [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/exploring-the-combination-of-search-and-learn-for), and it won a paper-award honourable mention), 35 dated [iteration reports](https://ironbar.github.io/arc25/modeling/Iteration_03_ideal_test_time_training/) with result tables, and the [ironbar/arc25](https://github.com/ironbar/arc25) repository. The repository has no licence ("All rights reserved" in `setup.py`), so its code appears here as paraphrase.

**What was scored.** The ARChitects' 2024 transduction pipeline with three changes: TTT per task instead of over a group, efficient use of all four GPUs, and hyperparameter tuning. It was the first entry over 10% (11.94 public on 7 April) and it lost 5.41 points to the private split. His budget arithmetic is the clearest on record: 12 hours over 240 tasks with four runs in parallel is 12 minutes per task. Iterations 3 and 7 hold the tables:

| Config (epochs 10, n 1) | DFS cutoff | LoRA rank | Public score |
| --- | ---: | ---: | ---: |
| scored submission | 0.17 | 16 | **11.94** |
| lower cutoff | 0.13 | 16 | 7.92 |
| higher rank | 0.17 | 32 | 11.1 |
| both | 0.13 | 32 | 11.1 |

| Config, test board, 5 submissions each | Mean score |
| --- | ---: |
| lr 1e-4, cutoff 0.17, rank 32 | 10.5 ± 1.3 |
| lr 1e-4, cutoff 0.17, rank 16 | 9.9 ± 1.7 |
| lr 2e-4, cutoff 0.17, rank 4 | 10.3 ± 1.3 |

| Train / inference slots per GPU | Mean GPU use |
| --- | ---: |
| 1 / 2 | 89.5% |
| 2 / 2 | 93.9% |
| 2 / 3 | 95.0% |

The plus-or-minus values are standard deviations over five submissions; identical configs differed by up to 3.5 points. Two training and three inference slots per GPU raised utilisation from 89.5% to 95.0%, which he estimated "should give a speedup of around 6%, which is 43 minutes for the 12 hour run". Tuning on the evaluation set (learning rate around 2e-4, 8 predictions per task, lower cutoffs) "didn't transfer to the test set", and with noise this size he stopped submitting.

**What he researched.** His real project was "search and learn": sample Python programs for a task, run them, and treat every program that runs as a correct program for the outputs it actually produced (hindsight relabelling). Fine-tune on those relabelled tasks at test time and sample again. The loop in `scripts/search_and_learn_with_unsloth.py`, paraphrased:

```python
# Paraphrase of ironbar/arc25 scripts/search_and_learn_with_unsloth.py, lines 115-135 and 307-322
# (no licence granted, so pseudocode rather than a copy).
for task_batch in batches(tasks):
    model = fresh_lora(base_llm, rank=16, rslora=True)          # reset per batch of tasks
    for epoch in range(max_epochs):
        relabeled = []
        for attempt in sorted(results[task], key=train_accuracy):  # worst first, best last
            if attempt has no valid output grids:                  # crashed or invalid: skipped
                continue
            relabeled.append(task with outputs := attempt.outputs, answer := attempt.code)
        model = finetune(model, relabeled, lr=1e-5)                # constant LR with warmup
        new = sample_programs(model, task_batch, n=..., temperature=1.0, top_p=0.95,
                              augment=True, timeout_s=5)
        results[task].extend(new)
```

Line by line: each batch of tasks starts from a fresh rank-16 adapter on the BARC induction model (Llama-3.1-ARC-Potpourri-Induction-8B). The previous attempts are turned into new tasks whose targets are the programs' own outputs, sorted so the best attempts come last, and attempts that crashed or produced invalid grids are skipped, so "every failure becomes a training example" is true only for failures that run. Code is also cleaned before use: `remove_irrelevant_lines` in `arc25/code_execution.py` deletes any line whose removal does not change the outputs.

![Hindsight relabelling: keep the inputs, replace the targets with the program's own outputs, and a failed attempt becomes a correct training pair](/imgs/blogs/kaggle-arc-prize-2025-solutions-39.webp)

**His ablations.** On ARC-AGI-1 evaluation with the 8B BARC model, at a fixed budget of 512 predictions per task:

| Initial predictions | Learn rounds | Predictions per round | pass@n | Runtime |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0 | 0 | 23.3% | 23 h |
| 256 | 1 | 256 | 26.0% | 54 h |
| 128 | 3 | 128 | 28.3% | 74 h |

![One round of hindsight-relabelled TTT on ARC-AGI-1 evaluation: pass@n peaks at 1,000 steps while output diversity falls](/imgs/blogs/kaggle-arc-prize-2025-solutions-38.webp)

A single round, fine-tuning on each task's 8 best unique predictions and then sampling 512 more (Iteration 22), shows how much training a round wants:

| Training steps | Valid outputs | Unique outputs | Correct grids | pass@n |
| ---: | ---: | ---: | ---: | ---: |
| 0 (480 predictions) | 71.15% | 43.93% | 2.94% | 22.25% |
| 20 | 75.31% | 45.52% | 3.60% | 23.75% |
| 100 | 76.02% | 46.12% | 3.63% | 25.75% |
| 400 | 77.93% | 44.89% | 4.89% | 28.00% |
| 1,000 | 80.40% | 42.54% | 6.00% | **29.25%** |
| 2,000 | 82.53% | 40.19% | 6.82% | 27.00% |

He also checked that the gain is real learning and not just more sampling: with over 6,000 base predictions, 29 of the 117 tasks solved after TTT were new, 72% of those needed more than 1,024 base predictions on average and 17% were still unsolved after 6,000, so "test-time training increased the inference efficiency of the model, in some tasks by more than 10 times". RL helped too: GRPO with reward `1 + 8 x correct grids + pixel score` for 8,400 steps on ARC-AGI-1 training tasks lifted evaluation from 22.3% to 27.0% at 480 predictions, before every run eventually collapsed into token loops. On a toy drawing DSL, a model trained on up to five drawing calls solved tasks with over 100 drawn elements after relabelled TTT.

**Why it did not score.** On ARC-AGI-2 the base program model was too weak to have anything to relabel. The BARC induction model solves 61.25% of ARC-AGI-1 training, 22.25% of ARC-AGI-1 evaluation and 0.83% of ARC-AGI-2 evaluation, and the L4s cap the 8B model at about 512 predictions per task (about 1.26 seconds each). None of the research line solved a private ARC-AGI-2 task. His conclusion: "I believe I could have achieved a better leaderboard score and position by further optimizing the TTT approach, but I prioritized working on an approach that I believe could ultimately solve ARC."

**Assessment.** As a Kaggle result, 5th is the ARChitects' 2024 recipe plus good engineering, and its own noise tables say the 11.94 was partly a good draw. As research, the search-and-learn ablations are clean and honest: +5 points at a fixed budget, a measured 10x efficiency gain on some tasks, and an explicit failure mode (a base rate of 0.83% gives the loop nothing to learn from). The technique transfers anywhere outputs can be executed and checked, the same move SOAR made in the paper track; its prerequisite is a base model that already solves a few percent of the target distribution. Against NVARC, the comparison is direct: both used program generation, but NVARC ran it offline with a 120B model where it could be slow, and Barbadillo ran it inside the 12-hour box where it could not.

### 6th: ippeiogawa (6.25), pick for consistency

![Illustrative runs of two submissions: best single run versus tight cluster](/imgs/blogs/kaggle-arc-prize-2025-solutions-12.webp)

**What.** A modified ARChitects-2024 notebook; "none of my other experiments managed to beat it." He restarted from the root notebook, not from the boristown and sanyul line, and his two finals are both public ([final A](https://www.kaggle.com/code/ippeiogawa/lb10-00-with-tweak-to-2024-1st-solution), [final B](https://www.kaggle.com/code/ippeiogawa/lb9-03-with-tweak-to-2024-1st-solution)). Diffing them against the root:

| Knob | Root 2024 notebook | Final A | Final B |
| --- | --- | --- | --- |
| Scheduling | one LoRA per GPU over half the tasks | fresh LoRA per task, train then infer, tasks striped over 4 L4s, 10.5 h limit | same |
| Training copies | 8 dihedral x 4 colour | 8 x 24 ("num_epoch = 24") | 8 x 24 |
| Demonstrations per training prompt | all | 3 | 3 |
| Batch | 2, grad-acc 2, warmup 100 | 4, grad-acc 2, warmup 4 | same |
| Background-line removal | no | yes, training grids only | no |
| Inference prompts per test input | 16 | 8 | 8 |
| Demonstrations per inference prompt | all | 2 | 2 |
| Max inference length | 8,192 | 6,336 | 6,336 |
| DFS | cutoff 0.17, temperature 1.0 | cutoff 0.17, top_k 4, temperature 0.9 | same |
| Inference processes per GPU | 1 | 2 | 2 |
| Augmented scoring | on | on | off |
| Model | ARChitects 2024 | same | a copy of it |

The background cut removes rows and columns that are entirely background from the training grids, so each training step sees shorter sequences. From `arc_loader.py` in final A (Apache 2.0):

```python
    def cut_background(self, in_grid, out_grid, bg_val):
        """Cut rows/cols consisting only of bg_val according to rules."""
        in_grid, out_grid = np.array(in_grid), np.array(out_grid)

        if in_grid.shape != out_grid.shape:
            keep_rows, keep_cols = self.collapse_bg_lines(in_grid,bg_val)
            in_cut = in_grid[keep_rows,:]
            in_cut = in_cut[:,keep_cols]
            out_cut = out_grid
        else:
            in_keep_rows, in_keep_cols = self.collapse_bg_lines(in_grid,bg_val)
            out_keep_rows, out_keep_cols = self.collapse_bg_lines(out_grid,bg_val)
            keep_rows = sorted(set(in_keep_rows)|set(out_keep_rows))
            keep_cols = sorted(set(in_keep_cols)|set(out_keep_cols))
            in_cut = in_grid[keep_rows,:]
            in_cut = in_cut[:,keep_cols]
            out_cut = out_grid[keep_rows,:]
            out_cut = out_cut[:,keep_cols]

        return in_cut, out_cut
```

When input and output differ in shape, only the input is compressed; when they match, a row or column is removed only if it is background in both grids, so the pair stays aligned. It is applied to training pairs only; test grids are untouched. The DFS change is three lines: `nll = nll[:top_k]` after sorting, with `top_k=4` and temperature 0.9 by default, so each step expands at most four tokens.

**Why it worked here.** The clock was the binding constraint. "With these hyperparameters, not all tasks finish within the 12-hour limit. I tried lowering num_epoch, but performance dropped a lot, so I stuck with 24." Every knob above either cuts tokens (shorter prompts, background cut, top_k, fewer prompts) or doubles throughput (two inference processes) to buy those 24 training copies per task. Then: "Given the instability of the scores, I didn't pick the one with the best LB result. Instead, I selected two submissions that seemed to show more consistent behavior."

**What it bought.** A best public score of 10.28 (7th) and 6.25 private (6th). The two numbers come from different submissions, so they do not measure one notebook's drop. **Assessment:** this is the best-engineered of the forks, a coherent trade of context for training steps, and the consistency rule is the right response to the noise Barbadillo measured. Whether it beat the other forks by method or by draw cannot be told from one private number; the transferable part is the trade itself, which applies to any per-instance fine-tuning under a wall-clock cap.

### 7th, 9th and 10th: no writeup

Ggmam1 (Jack X, Wenbo Li, Zihan Xu and CleAAAAAA; 55th public to 7th private on 6 submissions), Abdelmoneim Desouki (9th, 5.83, 58 submissions) and Boiled-Sweet-Potato (10th, 5.69, 12 submissions) published no writeup, notebook, forum post or repository that we could find, on Kaggle, GitHub or the web. Their methods are unknown and the matrix leaves them blank.

### 8th: rxe, Richard Emslie (6.11), a task queue instead of a split

![Four L4s pull tasks from one queue; a tweaked DFS skips low-probability tokens](/imgs/blogs/kaggle-arc-prize-2025-solutions-13.webp)

**What.** rxe published his best public notebook after the deadline as a "micro-writeup" ([notebook](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked)), with the code as a Kaggle dataset ([arc25.tects](https://www.kaggle.com/datasets/albartrose/code-restored), licence "unknown", so paraphrased here). He restructured the 2024 notebook as a master and workers: the master hands tasks out one at a time, shortest first, to whichever of four L4 workers is free, stopping new dispatches at 11.25 hours, and each worker runs TTT and inference for that task alone. Settings from the notebook's config cell: a rank-32, alpha-32 LoRA trained per task on 8 dihedral transforms times 10 colour permutations, one epoch, warmup ratio 0.25, no weight decay, training length 6,144 tokens; 8 inference prompts per test input; DFS cutoff 0.17 (unchanged from the root). Inference ran directly on the LoRA adapters rather than merged weights, "a bit of a slow down" against the ARChitects' merge path.

**The two tweaks.** "The jump from adding the collator and tweaked DFS was from 8 to 10.4."

- The collator (`InputMaskingDataCollator`) does not skip examples: it removes the loss from the first one output block (tasks with 2 or 3 demonstrations) or two (4 or more), the outputs predicted with the least context. sanyul's `mask_first=1` is the same idea.
- The "second chance" DFS, paraphrased from `arc25/tects/inference.py`:

```python
# Paraphrase of rxe's CandidateDFS.explore (arc25/tects/inference.py, lines 461-487);
# dataset licence "unknown", so pseudocode rather than a copy.
for token, nll in sorted_by_nll(logits):
    if nll > max_score:                       # max_score = -log(0.17)
        break
    if second_chances > 0 and nll > -log(0.8):
        nll = -log(0.9)                       # charge an uncertain token as if p were 0.9
        second_chances -= 1                   # at most 2 per path
    if cur_score + nll > max_score:
        break
    explore(token, cur_score + nll, second_chances)
# fallback: if a DFS call took over 90 s, disable second chances and raise min_prob by 0.01
```

Up to two tokens per path with probability between 0.17 and 0.8 are charged as if they had probability 0.9, so a path through one or two uncertain cells survives the 0.17 cumulative cutoff. The code also has a `lenient_for_long_grids` option that loosens the budget for long grids, which the micro-writeup mentions, but it defaults to off and is never switched on.

| Stage | Public score |
| --- | ---: |
| Tweaked ARChitects notebook | 8 |
| + collator + second-chance DFS (mid-May) | 10.42 |
| Later full rewrite | "about 6-7" ("I obviously broke something") |
| Selected final, private | 6.11 |

**Why it worked here.** The queue is our reading, not his: ARC tasks vary wildly in size, so a fixed split leaves one GPU grinding a giant task while the others idle, and a shortest-first queue packs them. The DFS tweak targets ambiguous tasks, where the right answer passes through one or two low-confidence cells.

**What it bought.** 10.42 public (6th) and 6.11 private (8th), from different submissions: the 10.42 is the mid-May notebook, the 6.11 a submission from the final days, and nothing published gives the mid-May notebook's private score. **Assessment:** the queue is sound systems engineering that every per-task pipeline should copy (NVARC's notebook does the same); the second-chance DFS is a cheap, plausible fix for a known DFS failure, measured once on a noisy board. Two tweaks, one measurement, 2.4 public points: suggestive, not established.

### Ranks 11 to 20: the public roots of the lineage

![Six forks of one 2024 notebook fit inside the run-to-run noise of a single fork](/imgs/blogs/kaggle-arc-prize-2025-solutions-8.webp)

Two entries further down wrote no writeup but published the notebooks everyone else forked. **暗黑AGI, the boristown team (20th, 5.00)** built the root public baseline of 2025: the 2024 notebook on four GPUs instead of two (twice the throughput), global seed 42 and deterministic per-GPU seeding. **sanyul (18th, 5.00)** forked it and retuned it: `num_active_layers=32` (train only the first 32 layers), per-task priming on 128 augmented copies, `mask_first=1`, LoRA rank 32 with alpha 128, a 0.5 DFS cutoff instead of 0.17, at most 5 inference prompts per test input, and a "tuned" copy of the base model. His notebook records five runs on the semi-private set of 4.17, 5, 5, 5.42 and 5.83, and says "the reason for this significant discrepancy remains unknown." Lonnie forked sanyul; ippeiogawa and rxe restarted from the root.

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

The figure follows one puzzle through NVARC's version. "Extend each coloured cell diagonally to the edge" is summarised in words, mixed with a second summary into a harder rule, handed to an LLM that writes an input generator (kept only if it yields at least 30 unique grids that pass its tests), and then to many independent output programs. Per generated input the majority output becomes the label; a program that stops a cell short disagrees with the majority and is dropped, and the puzzle survives if enough programs agree on enough grids. Survivors are expanded by rotations, reflections and colour permutations into training samples. The quality lever is the agreement check, the volume lever is augmentation, and only the first one is hard.

### Test-time training: the task's own examples become a training set

![Per-task TTT: demonstration pairs become augmented leave-one-out training copies](/imgs/blogs/kaggle-arc-prize-2025-solutions-16.webp)

Every documented scored entry did this, 9 of 9 (7 per task). Hold out each of a task's three demonstration pairs in turn as the target, with the others as context, and you have three examples of this task's rule; rotations, reflections and colour permutations make them dozens. A few adapter steps later, the model is a specialist in one puzzle.

The figure carries the budgets that made this the real constraint. NVARC fine-tuned a rank-256 LoRA per puzzle for one epoch over 16 augmented copies (about 28 seconds); the ARChitects gave each task 128 steps on one L4; Barbadillo's arithmetic leaves 12 minutes per task once 240 tasks share four GPUs for 12 hours. MindsAI is the exception: it fine-tunes the full model once on all test tasks together, around 45k examples, instead of once per task. NVARC's 4B ceiling and ippeiogawa's epoch trade-off come from the same 12-minute slot.

### Scoring and voting: judge a candidate from eight viewpoints

![Three candidates scored under 8 augmented views; row totals pick the two attempts](/imgs/blogs/kaggle-arc-prize-2025-solutions-17.webp)

DFS proposes a handful of grids whose probability stays above a cutoff; then each candidate is scored by the same model under several transformed views of the task (rotate the whole task, ask how likely the rotated candidate is, rotate back). A correct answer looks right from every angle; a lucky sample usually from one. The ARChitects named this "product of experts" in their 2024 paper; NVARC rescored every candidate under exactly the same 8 augmentations so totals are comparable, and after the deadline added how often DFS had found each candidate.

MindsAI's AIRV is the sampling cousin: augment the task, infer an answer, reverse the augmentation on the answer, and vote; whole-board voting beat every finer-grained variant they tried. Across the scored field, 8 of 9 documented entries rescored or voted over augmentations.

### Recursive tiny models: depth from repetition, not size

Networks of a few million parameters that apply one small block many times, refining a latent state and an answer. TRM won the top paper award and was one of NVARC's two selected finals (the 2B ensemble), though not the one that won; its mechanics and ablations are in section 9.

### Program search: write code, run it, learn from the misses

Dominant in 2020, absent from the 2025 Kaggle board (0 of 9), and strongest in the paper track: SOAR, Berman, Pang and ArcMemo all search over programs. SOAR's section 9 entry follows the loop through its ablations and code; Barbadillo's search and learn (section 7) is the same loop inside Kaggle limits, and figure 39 shows the relabelling step both share.

## 9. The paper track: 16 recognised papers

**What was asked.** The award went to the paper that "best advances our understanding of how to achieve strong performance on ARC-AGI", tied to a real Kaggle submission. Judges scored six criteria from 0 to 5: accuracy, universality, progress toward 85%, theory, completeness and novelty. Ninety papers were submitted (47 in 2024), and the host added five runners-up at USD 2.5k each and eight honourable mentions "due to the exceptional quality". No per-paper scores or reasons were published.

The tally across all 16, as each paper describes itself: 9 update weights on each task at test time (SOAR, CompressARC, ARC-NCA, VARC, McGovern, the ARChitects, MindsAI, NVARC, Barbadillo); 6 search over programs in code or English (SOAR, Joffe and Eliasmith, Berman, Pang, ArcMemo, Barbadillo); 5 train a small network from scratch rather than adapting a pretrained LLM (TRM, CompressARC, ARC-NCA, VARC, McGovern); 4 rely on a frontier model at test time (Berman, Pang, ArcMemo, CoreThink). Frontier-model papers are the one group the offline Kaggle box could not run.

### 1st, USD 50k: TRM, "Less is More: Recursive Reasoning with Tiny Networks"

![TRM: latent z updated n times (the paper's n = 6), then answer y once, repeated over supervision steps](/imgs/blogs/kaggle-arc-prize-2025-solutions-18.webp)

Alexia Jolicoeur-Martineau (Samsung SAIL Montréal) asked how small a reasoning model can be if it reuses itself. TRM is one 2-layer network with hidden size 512, about 7M parameters in its attention version. It carries three things: the embedded input x, its current answer y, and a latent scratchpad z. One cycle updates z n times from (x, y, z), then updates y once from (y, z). The paper states n = 6 (the figure follows it), but the released ARC commands in the [repository](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) set `L_cycles=4`, and every replication (the ARC Prize Foundation's, McGovern's, NVARC's) used 4. Three cycles make one supervision step, and only the last cycle is backpropagated. Up to 16 supervision steps carry (y, z) forward; a halting head, trained to predict whether the current answer is exactly right, lets training move on early, while evaluation always runs all 16 steps. The most common answer across 1,000 augmentations per task is submitted. Training on ARC takes about 3 days on four H100s (100K epochs, learning rate 1e-4, embedding learning rate 1e-2, batch 768, EMA 0.999).

The core recursion, from `models/recursive_reasoning/trm.py` (lines 204 to 222, MIT licence):

```python
        # Forward iterations
        it = 0
        z_H, z_L = carry.z_H, carry.z_L
        # H_cycles-1 without grad
        with torch.no_grad():
            for _H_step in range(self.config.H_cycles-1):
                for _L_step in range(self.config.L_cycles):
                    z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
                z_H = self.L_level(z_H, z_L, **seq_info)
        # 1 with grad
        for _L_step in range(self.config.L_cycles):
            z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
        z_H = self.L_level(z_H, z_L, **seq_info)

        # LM Outputs
        new_carry = TinyRecursiveReasoningModel_ACTV1InnerCarry(z_H=z_H.detach(), z_L=z_L.detach())  # New carry no grad
        output = self.lm_head(z_H)[:, self.puzzle_emb_len:]
        q_logits = self.q_head(z_H[:, 0]).to(torch.float32) # Q-head; uses the first puzzle_emb position
        return new_carry, output, (q_logits[..., 0], q_logits[..., 1])
```

The code keeps HRM's names: `z_H` is the answer y, `z_L` the latent z, `L_cycles` is n and `H_cycles` is T. The same two-block module `L_level` does both updates; the only difference is whether the input embedding is added, which is how one network plays both roles. The first T-1 cycles run without gradients, the last full cycle is backpropagated end to end, and the carry is detached so supervision steps do not chain gradients. The halting logit is read off the first puzzle-embedding position. Its loss (`models/losses.py`) is plain binary cross-entropy against "is the whole grid right", and an inline comment dismisses HRM's Q-learning continue target as "totally unecessary".

![TRM's ablations are on Sudoku-Extreme, not ARC: backpropagating through the full last recursion matters most](/imgs/blogs/kaggle-arc-prize-2025-solutions-40.webp)

**The ablations.** Every one of them is on Sudoku-Extreme; the paper has no ARC ablation. Table 1 removes one component at a time:

| Variant (Sudoku-Extreme) | Accuracy | Effective depth | Params |
| --- | ---: | ---: | ---: |
| TRM, T = 3, n = 6 | 87.4% | 42 | 5M |
| with HRM-style ACT (extra forward pass) | 86.1% | 42 | 5M |
| separate networks for y and z | 82.4% | 42 | 10M |
| no EMA | 79.9% | 42 | 5M |
| 4 layers, n = 3 | 79.5% | 48 | 10M |
| self-attention instead of MLP | 74.7% | 42 | 7M |
| T = 2, n = 2 | 73.7% | 12 | 5M |
| 1-step gradient (HRM's approximation) | 56.5% | 42 | 5M |
| HRM | 55.0% | 24 | 27M |

![At matched effective depth, one 2-layer net recursing beats two 4-layer nets](/imgs/blogs/kaggle-arc-prize-2025-solutions-41.webp)

Backpropagating through the full last recursion is worth 30.9 points, more than everything else together; keeping y and z as two separate features beats one latent (71.9%) or seven (77.6%); and at matched effective depth (Table 3) TRM beats HRM at every depth, both peaking around depth 40 to 50 before falling or running out of memory. Self-attention hurts on 9 by 9 Sudoku but is the variant used on ARC's 30 by 30 grids. The paper's list of ideas that failed (no numbers): removing ACT, tying input and output embeddings, fixed-point iteration through TorchDEQ, mixture-of-experts MLPs, and backpropagating through only the last 4 of 7 steps.

Results: 44.6% on ARC-AGI-1 and 7.8% on ARC-AGI-2 public evaluation, against 40.3% and 5.0% for the 27M-parameter HRM it simplifies; the host rounds to 45% and 8%, and the ARC Prize Foundation's own verification run got 40% and 6.2%. **Why it stands out** (the host published no per-paper reasons; this is our reading): it strips HRM down to one small network, replaces a fragile gradient approximation with full backpropagation through one recursion, and shows a few-million-parameter model at ARC-AGI-1 numbers in the 40s. Two qualifications. The 7M excludes the per-puzzle-and-augmentation embedding table, which at 1,000 tasks times 1,000 augmentations is about 512M parameters (McGovern) and which NVARC called the reason "7M" is "misleading". And its ARC numbers are public-evaluation scores after 3 days on four H100s, not Kaggle-box private scores, so they are not comparable with the 2024 podium's 53.5%. **Link to the scored track:** NVARC ran it in its notebook (section 6) and McGovern built a submission on it (below).

### 2nd, USD 20k: SOAR, self-improving language models for evolutionary program synthesis

![SOAR on ARC-AGI-1 evaluation: 36.25% at 7B to 52.00% for the ensemble](/imgs/blogs/kaggle-arc-prize-2025-solutions-19.webp)

Julien Pourcel, Cédric Colas and Pierre-Yves Oudeyer (Inria Flowers, ICML 2025) make the searcher improve. SOAR spends 6,000 attempts per task per iteration: 3,000 initial Python programs and 3,000 refinements, with the program to refine chosen by REx, a Thompson-sampling bandit that draws from Beta(1 + 20h, 1 + 20(1 - h) + N) for a program with train-pair accuracy h refined N times. Every program is a correct program for whatever it outputs, so the search trace becomes a fine-tuning set (hindsight learning). Per task, the sampling data is at most 50 programs ("greedy-diverse": the 25 best and the 25 that solve the fewest training pairs) and the refinement data at most 50 successful refinements balanced across parent-accuracy bins. Each iteration fine-tunes the original base model again, not the previous checkpoint (Unsloth, rsLoRA rank 256, 3 epochs, learning rate 5e-5, one H100). Four iterations run on training tasks, two more at test time on sampling only. Fine-tuning is about 5% of total FLOPs; the rest is sampling.

![Same 6,000-attempt budget, three ways to spend it: self-improvement lifts a 7B from 14.25% to 36.25%](/imgs/blogs/kaggle-arc-prize-2025-solutions-42.webp)

On the 400 ARC-AGI-1 public evaluation tasks (Table 1):

| Model | One-shot | Sample 6k | Sample and refine 6k | SOAR 6k |
| --- | ---: | ---: | ---: | ---: |
| Qwen-2.5-Coder-7B | 1.00 | 5.63 | 14.25 | 36.25 |
| Qwen-2.5-Coder-14B | 1.00 | 12.63 | 19.87 | 42.75 |
| Qwen-2.5-Coder-32B | 1.50 | 12.88 | 25.25 | 44.38 |
| Qwen-2.5-72B | 1.75 | 18.50 | 25.62 | 44.88 |
| Mistral-Large-2 | 2.50 | 19.75 | 26.25 | 45.50 |

A 5-model majority vote reaches 52.00% (oracle 57.25%); one-shot GPT-4.1 scores 8.00% and Gemini 2.5 Pro 38.25%. The ablations on ARC training tasks with the 14B say where the gain comes from. Fine-tuning the sampler on its own relabelled programs lifts Sample-3k from 29.29% to 36.46% with the greedy-diverse mix, against 34.67% for correct programs only and 32.38% for a uniform mix; failures relabelled with hindsight beat successes alone. Fine-tuning the refiner lifts sample-and-refine from 34.83% to 42.88%, and training one model on both jobs is best (44.42%). Pooling data across all five model sizes beats training each on its own data (the 7B goes from 19.9% to 33.0%).

The relabelling step, from `soar/training/utils_process_data.py` (lines 81 to 85, MIT licence):

```python
            task2solve = copy.deepcopy(train_val_data[key_id])
            for id_io_pair in range(len(task2solve["train"])): # "test"c
                task2solve["train"][id_io_pair]["output"]= list_all_response_to_keep[id_response]["predicted_train_output"][id_io_pair]
            for id_io_pair in range(len(task2solve["test"])): # "test"
                task2solve["test"][id_io_pair]["output"]= list_all_response_to_keep[id_response]["predicted_test_output"][id_io_pair]
```

The task is copied, every target output is overwritten with what the program actually produced, and the (new task, program) pair goes into supervised fine-tuning as a user and assistant message: correct by construction. One audit note from reading the code: the refinement counter N in REx is incremented only on the coverage-test paths, not on the default path, so as released the default bandit behaves like the paper's "no discount" ablation. **Assessment:** SOAR's ablations make it the clearest evidence that a search trace is training data; its cost is 6,000 LLM calls per task per iteration, which is why it lives in the paper track. **Link to the scored track:** Barbadillo's honourable-mention paper ran the same loop under Kaggle limits and found the ARC-AGI-2 base rate too low to bootstrap from (0.83%); NVARC ran program generation offline instead.

### 3rd, USD 5k: CompressARC, "ARC-AGI Without Pretraining"

![CompressARC: a 76K-parameter net trained on one puzzle finds the answer by compression](/imgs/blogs/kaggle-arc-prize-2025-solutions-20.webp)

Isaac Liao and Albert Gu removed everything but the puzzle. CompressARC is a 76K-parameter network, randomly initialised for each puzzle, never pretrained, never trained on another task. It is built to be equivariant to example order, colour permutations, rotations and flips (approximately: its softmax layer is not fully symmetrised, and its cummax and shift layers deliberately break some geometric symmetries). Its activations live in a "multitensor", 18 tensors over subsets of the dimensions (example, colour, direction, height, width), and it is trained for 2,000 Adam steps (learning rate 0.01) on a minimum-description-length loss over the known grids. The answer grid is never in the loss; it falls out because the shortest description of the examples also determines the test output. The authors are open that the ARC training puzzles were used "to boost our efforts to better engineer the inductive biases into our layers", so the training-set score is not held out; the evaluation score is.

The loss, from `train.py` (lines 89 to 108, MIT licence), trimmed to its core:

```python
            for x_offset in range(x_logprobs.shape[0]):
                for y_offset in range(y_logprobs.shape[0]):
                    logprob = x_logprobs[x_offset] - x_log_partition + y_logprobs[y_offset] - y_log_partition  # given the correct grid size,
                    logits_crop = logits_slice[:,x_offset:x_offset+output_shape[0],y_offset:y_offset+output_shape[1]]  # c, x, y
                    target_crop = problem_slice[:output_shape[0],:output_shape[1]]  # x, y
                    logprob = logprob - torch.nn.functional.cross_entropy(logits_crop[None,...], target_crop[None,...], reduction='sum')  # calculate the error for the colors.
                    logprobs[x_offset].append(logprob)
            logprobs = torch.stack([torch.stack(logprobs_, dim=0) for logprobs_ in logprobs], dim=0)  # x, y
            if grid_size_uncertain:
                coefficient = 0.1**max(0, 1-train_step/100)
            else:
                coefficient = 1
            logprob = torch.logsumexp(coefficient*logprobs, dim=(0,1))/coefficient  # Aggregate for all possible grid sizes
            reconstruction_error = reconstruction_error - logprob
    
    loss = total_KL + 10*reconstruction_error
```

The network paints on a fixed maximum-size canvas, and the real grid can sit at any offset, so each offset's log-probability (the shape masks plus the colour cross-entropy) is combined with a logsumexp whose temperature anneals over the first 100 steps, to stop training committing to one placement early. The last line is the description length: `total_KL` is the cost in nats of the latent code (each of the 18 tensors has a learned "capacity" that the KL charges for, so tensors that do not help the puzzle are squeezed to nothing), and the reconstruction term is the cost of the data given the code. The code weights reconstruction 10 times, which the paper's pseudocode omits. Test outputs are skipped by the enclosing loop.

![CompressARC trains one 76K-parameter net per puzzle from scratch; evaluation pass@2 peaks at 21.5% around 1,500 steps](/imgs/blogs/kaggle-arc-prize-2025-solutions-43.webp)

It takes about 20 minutes per puzzle on one RTX 4070 (138 hours for the 400 evaluation puzzles) and scores 20.00% pass@2 on ARC-AGI-1 evaluation at 2,000 steps (34.75% on training), with the host reporting about 4% on ARC-AGI-2; the paper itself gives no ARC-AGI-2 number. Its step sweep is the only quantitative study it publishes: evaluation pass@2 is 13.75% at 400 steps, peaks at 21.50% at 1,500 and slips to 20.00% at 2,000, while pass@1000 keeps rising to 33.75%. A U-Net trained the same way on the target puzzle alone scores 0.75%. There is no ablation of the equivariances, the loss terms or the parameter count. **Why it stands out:** it shows that some ARC solving needs no prior knowledge at all, which matters for a benchmark worried about contamination. **Assessment:** the architecture carries the gain (the U-Net baseline says so), and nothing isolates which inductive bias matters; at 20 minutes per puzzle on a consumer GPU it would fit the Kaggle box for ARC-AGI-2's 240 tasks only with four GPUs and little else. **Link to the scored track:** it is test-time training taken to the limit, the same move every scored entry made, with the pretraining step deleted.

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

**McGovern (Trelis), "Test-time Adaptation of Tiny Recursive Models".** The bridge between TRM and the Kaggle box: pretrain a TRM off Kaggle for 48 hours on four H100s (700k+ steps over 1,280 public tasks, 10% on ARC-AGI-2 public evaluation), then fully fine-tune it for 12,500 steps on the hidden tasks inside the notebook (batch 384, learning rate 2e-4 for the trunk and 2e-2 for the embeddings, embeddings alone for the first quarter of the steps). It scored 6.67% semi-private; Lonnie's 6.67 is a private score, so the match is a coincidence across splits. The trunk is about 1,100 times smaller than the 8B Minitron, but counting the task embeddings McGovern himself calls it "more a 500M+ parameter model". His ablations are mostly negative: continued pretraining on more data scored 4.25% and 1.27% semi-private against 6.67% for the plain replication, re-submissions with minor tweaks ranged from 3.33 to 6.67, and the halting head learns to recognise solved training examples but not solved test examples, so it cannot help voting. Pass@1000 is often above 20%, which says the model generates the right answer far more often than voting can pick it.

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
| TRM in the ensemble with the 4B | 27.22 to 27.22 public | NVARC (1st) |
| BARC puzzles as training data | Tested and removed | NVARC (1st) |
| Shape predictor plus untrained recursion | 30.5% known-shape times 85% shape; recursion unstable when long | the ARChitects (2nd) |
| Doubling one run's TTT and AIRV budget | 52.4 to 53.2 top-2, inside the noise; two seeds gave 55.7 | MindsAI (3rd) |
| Tuning TTT on the evaluation set | Did not transfer to the test board | Barbadillo (5th) |
| Batch-invariant kernels for determinism | Worked, but ~17% slower | NVARC (1st) |
| Picking the higher-public submission | 2.64 private points left unselected | the ARChitects (2nd) |

Almost every negative result spends test-time compute on reasoning (code generation, refinement, RL-tuned search), and lost because it could not pay for itself inside a 12-hour box.

## 12. Lessons that transfer

1. **When the benchmark hardens, last year's winning recipe becomes the floor, not the ceiling.** The 2024 notebook still scored 5 to 6.67 on ARC-AGI-2, enough for 4th to 20th, and no documented fork got above that. (The 2025 scorecard; Lonnie, ippeiogawa, rxe.)
2. **Move expensive reasoning out of the notebook and into the data.** NVARC used a 120B model to write and cross-check programs offline, then compressed the result into a 4B model the Kaggle box could adapt per puzzle. (NVARC writeup; CPMP, topic 652927.)
3. **Verify synthetic data with independent agreement, not volume.** Keep a generated example only when several independently generated solutions agree. (NVARC's majority-vote output-program filter; NVARC removing BARC data in 2025 after Puget found it unhelpful in 2024.)
4. **Match the decoder to the edit pattern of the task.** Tasks with global structure favour a decoder that can revise, and the ARChitects gained by switching to masked diffusion with 2D positions. (ARChitects writeup and report.)
5. **Test-time methods compose; seeds are cheap ensembles.** TTT plus voting was nearly additive (+430% and +412.5% alone, +812.5% together), and two seeds beat one run with twice the samples. (MindsAI solution PDF.)
6. **On a small hidden split, treat rank differences under two tasks as noise.** Pick final submissions for stability. (Lonnie; sanyul's notebook; ippeiogawa; the ARChitects' 19.17.)
7. **Adapt per task, whatever the model size.** Both tracks converge on training on each task's own examples at test time, from NVARC's 4B LLM down to CompressARC's 76K network; the open question is only where the prior comes from. (Section 9; the host's refinement-loop theme.)

### If you enter a competition like this

- Compute the value of one item on the hidden split (here ${100/120 = 0.83}$ points) before reading any leaderboard gap.
- Run your best notebook at least three times with different seeds before believing any change smaller than the spread.
- Budget wall-clock per task with a margin for the slowest 5%; a timeout loses the tail tasks entirely.
- Submit final candidates days before the deadline; a queue can decide which version counts.

Sibling posts cover the other ARC-shaped competitions: [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) (shortest program per ARC task) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) (smallest network). [ARC Prize 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) continues the story on ARC-AGI-2 and the interactive ARC-AGI-3.

## References

Ranks and scores come from the Kaggle leaderboard API (competition 91496), cross-checked against the host's results post and technical report; every method claim comes from the team's own writeup, paper, repository or notebook linked below.

**Competition**

- [ARC Prize 2025 competition page](https://www.kaggle.com/competitions/arc-prize-2025)
- [Test set edits](https://www.kaggle.com/competitions/arc-prize-2025/discussion/573301)
- [ARC-AGI-2 changelog](https://github.com/arcprize/ARC-AGI-2/blob/main/changelog.md)
- [All writeups](https://www.kaggle.com/competitions/arc-prize-2025/writeups)
- [NVARC: Dream came true](https://www.kaggle.com/competitions/arc-prize-2025/discussion/614436)
- [NVARC: We just got a 29.72 score](https://www.kaggle.com/competitions/arc-prize-2025/discussion/615018)
- [NVARC writeup comments](https://www.kaggle.com/competitions/arc-prize-2025/discussion/651671)
- [NVARC: TRM update](https://www.kaggle.com/competitions/arc-prize-2025/discussion/652927)
- [rxe: open source how?](https://www.kaggle.com/competitions/arc-prize-2025/discussion/614586)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | NVARC | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc) | [1ytic/NVARC](https://github.com/1ytic/NVARC) | [paper](https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf) |
| 2nd | the ARChitects | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025) | [pretraining code](https://github.com/LambdaLabsML/ARC2025_Solution_by_the_ARChitects) · [notebook](https://www.kaggle.com/code/dfranzen/arc-prize-2025-by-the-architects) | [report](https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/) |
| 3rd | MindsAI & Tufa Labs | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution) | [jcole75/arc_2025_mindsai](https://github.com/jcole75/arc_2025_mindsai) | [solution PDF](https://github.com/jcole75/arc_2025_mindsai/blob/main/MindsAI_Tufa_Labs_2025_Solution.pdf) · [Tufa Labs research](https://tufalabs.ai/research/) |
| 4th | Lonnie | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/arc-prize-2025-competition-writeup-5th-place) | [notebook](https://www.kaggle.com/code/lonnieqin/lb-5-83-baseline-from-1st-place-of-2024) | none |
| 5th | Guillermo Barbadillo | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/exploring-the-combination-of-search-and-learn-for) | [ironbar/arc25](https://github.com/ironbar/arc25) | [solution summary](https://ironbar.github.io/arc25/05_Solution_Summary/) · [iteration reports](https://ironbar.github.io/arc25/modeling/Iteration_03_ideal_test_time_training/) |
| 6th | ippeiogawa | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb10-00-with-small-change-to-2024architects) | [final A](https://www.kaggle.com/code/ippeiogawa/lb10-00-with-tweak-to-2024-1st-solution) · [final B](https://www.kaggle.com/code/ippeiogawa/lb9-03-with-tweak-to-2024-1st-solution) | none |
| 7th | Ggmam1 | no writeup | none | none |
| 8th | rxe | write-up in the notebook | [notebook](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked) · [arc25.tects](https://www.kaggle.com/datasets/albartrose/code-restored) | none |
| 9th | Abdelmoneim Desouki | no writeup | none | none |
| 10th | Boiled-Sweet-Potato | no writeup | none | none |
| 250th | Amelia Pastry Shop | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb-8-33-with-architects-approach-and-a-0-5b-model) | none | none |
| 1,026th | Tong Hui Kang | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/my-attempt-at-arc-agi-2) | none | [blog post](https://blog.huikang.dev/2025/11/04/arc-agi-2-attempt.html) |
| 1,201st | VishnuDharma | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/vishnudharma-arc-solver-a-hybrid-ai-framework) | none | none |
| 1,427th | Lyubomir Klyambarski | [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/llm-guided-evolutionary-visual-transformation-0-s) | none | none |

**Code and earlier work**

- [ARChitects 2024 notebook](https://www.kaggle.com/code/dfranzen/arc-prize-2024-solution-by-the-architects)
- [sanyul's fork](https://www.kaggle.com/code/sanyul/lb-5-83-baseline-from-1st-place-of-2024)
- [boristown's 4-GPU baseline](https://www.kaggle.com/code/boristown/baseline-from-1st-place-of-2024)
- [MindsAI arc-codet5-660m](https://huggingface.co/mindware/arc-codet5-660m)
- [MindsAI arc-codet5-660m-scr](https://huggingface.co/mindware/arc-codet5-660m-scr)
- [ARC Mega dataset](https://huggingface.co/datasets/mindware/arc-agi-mega)
- [TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)
- [SOAR](https://github.com/flowersteam/SOAR)
- [CompressARC](https://github.com/iliao2345/CompressARC)
- [ARC-VSA-2025](https://github.com/ijoffe/ARC-VSA-2025)
- [arc-lang-public](https://github.com/jerber/arc-lang-public)
- [ArcMemo](https://github.com/matt-seb-ho/arc_memo)
- [VARC](https://github.com/lillian039/VARC)
- [CoreThink ARC-AGI-2 reasoner](https://github.com/CoreThink-AI/arc-agi-2-reasoner)
- [visual-intelligence](https://github.com/PabloAcuaviva/visual-intelligence)

**Papers**

- [ARC Prize 2025 technical report (Chollet et al., 2026)](https://arxiv.org/abs/2601.10904)
- [ARC Prize 2025 results analysis (ARC Prize, 2025)](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [ARC-AGI-2 (Chollet et al., 2025)](https://arxiv.org/abs/2505.11831)
- [ARC-AGI-2 overview (ARC Prize)](https://arcprize.org/arc-agi/2)
- [Announcing ARC-AGI-2 and ARC Prize 2025 (ARC Prize, 2025)](https://arcprize.org/blog/announcing-arc-agi-2-and-arc-prize-2025)
- [ARC Prize 2025 archive and rubric (ARC Prize)](https://arcprize.org/competitions/2025/archive)
- [Less is More: Recursive Reasoning with Tiny Networks (Jolicoeur-Martineau, 2025)](https://arxiv.org/abs/2510.04871)
- [Self-Improving Language Models for Evolutionary Program Synthesis (Pourcel et al., 2025)](https://arxiv.org/abs/2507.14172)
- [ARC-AGI Without Pretraining (Liao and Gu, 2025)](https://arxiv.org/abs/2512.06104)
- [ARC-AGI Without Pretraining, blog (Liao, 2025)](https://iliao2345.github.io/blog_posts/arc_agi_without_pretraining/arc_agi_without_pretraining.html)
- [Vector Symbolic Algebras for the ARC (Joffe and Eliasmith, 2025)](https://arxiv.org/abs/2511.08747)
- [How I got the highest score on ARC-AGI again (Berman, 2025)](https://jeremyberman.substack.com/p/how-i-got-the-highest-score-on-arc-agi-again)
- [ARC-AGI-2 SOTA efficient evolutionary program synthesis (Pang, 2025)](https://ctpang.substack.com/p/arc-agi-2-sota-efficient-evolutionary)
- [ARC-NCA (Guichard et al., 2025)](https://arxiv.org/abs/2505.08778)
- [ARC-NCA project page (Guichard et al., 2025)](https://etimush.github.io/ARC_NCA/)
- [ArcMemo (Ho et al., 2025)](https://arxiv.org/abs/2509.04439)
- [ARC Is a Vision Problem (Hu et al., 2025)](https://arxiv.org/abs/2511.14761)
- [Product of Experts with LLMs (Franzen et al., 2025)](https://arxiv.org/abs/2505.07859)
- [Test-time Adaptation of Tiny Recursive Models (McGovern, 2025)](https://trelis.com/wp-content/uploads/2025/11/mcgovern_test_time_adaptation_trm.pdf)
- [Rethinking Visual Intelligence (Acuaviva et al., 2025)](https://arxiv.org/abs/2510.24448)
- [Don't throw the baby out with the bathwater (Cole and Osman, 2025)](https://arxiv.org/abs/2506.14276)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions)
- [ARC Prize 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions)
- [AIMO Progress Prize 3](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions)
- [Synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [Diffusion language models](/blog/machine-learning/large-language-model/diffusion-language-models-architecture-training-finetuning)
