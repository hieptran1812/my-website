---
title: "ARC Prize 2024: how the ARChitects won by training on every test task"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of every published writeup from Kaggle's ARC Prize 2024 (11 found, all covered) and all eight paper-award papers: why an 8B model fine-tuned on each hidden task's own demonstrations reached 53.5%, how a 0.5B model and a hand-pruned solver library tied for second at 40, why the 2020 icecuber notebook sat under almost every entry, and what a public-equals-private leaderboard did to the game."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-agi", "test-time-training", "abstract-reasoning", "data-augmentation", "lora", "program-synthesis", "test-time-compute"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 41
---

> **TL;DR.** ARC Prize 2024 (June to November 2024, 1,427 teams) asked an offline Kaggle notebook to solve 100 hidden ARC-AGI-1 puzzles in 12 hours: look at two to five input/output grid pairs, infer the rule, and draw the exact output grid for a new input, with two attempts. **The ARChitects** won with 53.5% by taking Mistral-NeMo-Minitron-8B, shrinking its vocabulary to 64 tokens so each grid cell is one token, pretraining on hundreds of thousands of synthetic tasks, then **fine-tuning a LoRA on the hidden tasks' own demonstrations at test time**, enumerating every answer above a probability cutoff and keeping the two that stayed most probable across eight rotated and flipped views of the task. Second and third tied at 40: a 0.5B model with the same test-time training idea, and a solver library with no ML at all, pruned against the leaderboard. **The lesson:** on genuinely new tasks, the model has to learn at inference time. A frozen model, however large, was not enough.

![Lever strip: ARC Prize 2024 was decided on test-time compute, test-time training plus augmentation scoring](/imgs/blogs/kaggle-arc-prize-2024-solutions-1.webp)

The strip above is this series' mental model, introduced in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work): five levers, one lit per competition. In [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) test-time compute meant sampling more and voting. In ARC Prize 2024 it meant something stronger: changing the model's weights for every task, inside the scoring notebook. That one idea separated first place from everyone else by 13.5 points.

It is also a thin field of sources on the scored track. Enumerating the competition's writeups tab (9 entries, read from each team's `solutionWriteUpUrl` on the leaderboard API), the 158 forum topics and the winners' papers gives **11 published writeups, all covered here**: ranks 1 to 5 in depth, rank 13 in depth because its method is distinct, the four below the top 20 (ranks 21, 34, 61 and 1,055) one paragraph each, and one forum paper whose author's rank cannot be matched. Ranks 6 to 10 published nothing, so the "top 10" analysis is really a top 5.

The paper track is richer. ARC Prize 2024 paid USD 75,000 for papers, judged on ideas rather than leaderboard score, and **eight papers won money: three award winners and five runners-up, all eight analysed in section 10**. Two of them are the 1st and 2nd place Kaggle teams; the other six are where most of the year's new ideas live. Section 9 then takes the four techniques that decided the year (test-time training, depth-first enumeration, stability scoring, induction versus transduction) and walks one ARC-style task through each.

## 1. The task in 60 seconds

ARC, the Abstraction and Reasoning Corpus, is François Chollet's benchmark for skill acquisition. Each task is a handful of **demonstration pairs**: an input grid and an output grid, up to 30 by 30 cells, each cell one of 10 colours. Somewhere in those pairs is a rule. You get one or more **test inputs** and must produce the output grid exactly: its height, its width and every cell. No partial credit.

![Notebook budget: 12 hours, no internet, two T4s or one P100, 100 hidden tasks, about 7.2 minutes per task](/imgs/blogs/kaggle-arc-prize-2024-solutions-2.webp)

The budget card above is the box everyone worked in: at most 12 hours, no internet, public data and models allowed. The technical report says "a single P100 GPU", the ARChitects "2 Nvidia T4 GPUs"; both options existed. 720 minutes over 100 tasks is about **7.2 minutes per task**, and the report puts each entry at roughly USD 10 of compute: intelligence per dollar, not per data centre.

The public data was 400 training tasks and 400 evaluation tasks, all with solutions. The hidden test set was 100 new tasks, and here is the design decision that shaped the whole competition: **the leaderboard was 100% of the hidden set.** The public score was the private score. Hosts cut daily submissions from 5 to 3 on 27 June 2024 to make probing that board harder.

Prizes: USD 25,000, 10,000, 5,000, 5,000 and 5,000 for places 1 to 5, a USD 75,000 paper-award track, and a USD 600,000 grand prize for 85% that nobody came near. One more rule matters later: only teams that open-sourced their solution could be ranked for prizes.

![Illustrative ARC task: a shape mirrored and painted red, solved geometry-first on a binary mask, then colour](/imgs/blogs/kaggle-arc-prize-2024-solutions-3.webp)

The rule: mirror the shape left-right and paint it red. You inferred that from three examples; a model that has never seen this rule must do the same from about 100 tokens of evidence. The lower band previews a third-place idea: solve the geometry on a colour-blind mask, then search for the colour.

## 2. The metric: exact match, two attempts

For each test output $i$ out of $N$, you submit two attempts $\hat{y}_i^{(1)}$ and $\hat{y}_i^{(2)}$. The output counts only if one of them equals the truth $y_i$ cell for cell, size included:

$$
\text{score} = \frac{1}{N}\sum_{i=1}^{N} \max_{k \in \{1,2\}} \mathbb{1}\left[\hat{y}_i^{(k)} = y_i\right]
$$

where $\mathbb{1}[\cdot]$ is 1 when the grids are identical and 0 otherwise. With 100 hidden tasks, the leaderboard moves in steps of one task, which is why ties are everywhere in the top 20.

![The metric on four toy outputs: two exact matches score, a one-cell miss and a wrong size score 0](/imgs/blogs/kaggle-arc-prize-2024-solutions-4.webp)

The toy above has four outputs. Row 1 is solved by attempt 1, row 2 by attempt 2. Row 3's second attempt is wrong in exactly one cell and scores 0, the same as a blank grid. Row 4 draws the right pattern inside a 3 by 3 canvas when the answer is 2 by 2; size is part of the answer, so it scores 0 too. Total $\frac{2}{4} = 50\%$.

Two consequences follow. **The second attempt is real value**, so every top design ends in "pick the best two" from a ranked list. And **near-misses are worthless**, which favours enumeration and verification over plausible generation.

## 3. What made it hard

ARC is built so that memorisation fails: a model can learn ARC's vocabulary (objects, symmetry, counting, recolouring), but each hidden task combines it in a new way. Nikola Hu, 13th, put a number on the gap: his early from-scratch transformer scored 30 to 40% on the public evaluation set but about 4 on the hidden set. Accuracy on known distributions said almost nothing about novel ones.

Three constraints turned that into an engineering problem.

| Constraint | What it forced |
|---|---|
| 12 h, 2x T4 (16 GB each) or 1x P100, no internet | An 8B model fits only with 4-bit weights and LoRA |
| Exact match, two attempts | Candidates must be enumerated and ranked; sampling noise is fatal |
| Public = private, 3 submissions a day | The leaderboard leaked the hidden tasks; some used it, some refused |

The first constraint decided the winner: test-time training means backward passes over every task's demonstrations inside the 12 hours, so model size was chosen to fit one 16 GB T4.

## 4. The top-20 scorecard

Scores are % of the 100 hidden tasks. Public-rank move is "none" everywhere because the public board was the private board (section 11).

| Rank | Team | Private | Public-rank move | Key idea | Source |
|---|---|---|---|---|---|
| (n/r) | MindsAI | 55.5 | none | Test-time fine-tuning, AIRV; not open-sourced, not ranked | report |
| 1 | the ARChitects | 53.5 | none | Minitron-8B, 64-token vocab, test-time LoRA, DFS, stability scoring | [paper](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf) |
| 2 | Guillermo Barbadillo | 40.00 | none | Qwen2.5-0.5B, one LoRA per task, AIRV, plus 2020 DSL | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/guillermo-barbadillo-2nd-place-solution-for-the-ar) |
| 3 | alijs | 40.00 | none | 26-task notebook plus hand-written functions pruned on the leaderboard; no ML | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/alijs-3rd-place-solution) |
| 4 | William Wu | 37.00 | none | DSL search, decision trees, CNNs, vote; no LLM | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution) |
| 5 | PoohAI | 37.00 | none | Solver ensemble, error filters, leaderboard probing | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/poohai-5th-place-solution) |
| 6 | [Deleted account] | 37.00 | none | unknown | no writeup |
| 7 | vialactea | 36.00 | none | unknown | no writeup |
| 8 | Dawid Kopiczko | 36.00 | none | unknown | no writeup |
| 9 | GOA | 36.00 | none | unknown | no writeup |
| 10 | optima | 35.00 | none | unknown | no writeup |
| 11 | Giotto.ai | 35.00 | none | unknown (company team) | no writeup |
| 12 | Junhua Yang | 30.00 | none | unknown | no writeup |
| 13 | Nikola Hu | 30.00 | none | From-scratch 162M transformer, 2D positions, test-time training | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points) |
| 14 | OuterloopAI | 30.00 | none | unknown | no writeup |
| 15 | Ahmed El Fazouani | 29.00 | none | unknown | no writeup |
| 16 | h309 = o1411 | 29.00 | none | unknown | no writeup |
| 17 | LIGHT | 29.00 | none | unknown | no writeup |
| 18 | 暗黑AGI | 29.00 | none | unknown | no writeup |
| 19 | Benjamin Kovacs | 29.00 | none | unknown | no writeup |
| 20 | linear regression | 29.00 | none | unknown | no writeup |

![Score ladder: 53.5 for 1st, a cliff to 40, a slide to 29, the 26-task notebook floor and the unclaimed 85%](/imgs/blogs/kaggle-arc-prize-2024-solutions-5.webp)

The gap from 1st (53.5) to 2nd (40) is 13.5 points; the whole span from 2nd to 20th (40 to 29) is 11. The dashed line at 26 is the public notebook every classical entry built on, and the six-team cluster at 29 sits just three tasks above it. The 85% grand prize line was never in reach.

## 5. The top-20 landscape

![Technique matrix over the 10 method writeups: teams by rank against techniques, filled cells counted per row](/imgs/blogs/kaggle-arc-prize-2024-solutions-6.webp)

Read the matrix by rows. Counted from its cells, across all 10 writeups:

- **8 of 10 ensembled with the 2020 DSL lineage** (icecuber and other 2020 winners): ranks 2, 3, 4, 5, 13, 21, 34 and 61. Only the winner had no classical component; Ouellette's writeup does not say.
- **5 of 10 had a transformer or LLM in the final pipeline** (1, 2, 13, 34, 61), but only **3 of 10 trained it at test time** (1, 2, 13), and those three are also the only ones with augmentation voting or stability scoring.
- **4 of 10 trained on synthetic or generated tasks** (1, 2, 13, 61).
- **3 of 10 built a custom grid vocabulary**: 64 symbols for rank 1, 19 for rank 13, an 11-entry patch embedding for rank 61.
- **2 of 10 tuned or probed against the leaderboard** (3, 5); rank 2 used extra submissions only as compute.
- **2 of 10 had a model write programs** (61, 1055), and neither came near the top 20 on the board.

**Table stakes** was not a model but a public notebook, Gholami and Kazeminia's "3-arc24-developed-2020-winning-solutions": icecuber's 2020 C++ program search plus other 2020 solvers, 26 on the hidden set on CPU. Every team that wrote up, except the winner and the paper-award entry, ensembled with it or its components. Three of the writeups below the top 20 make the floor visible: all three ensembled with that notebook and finished at 28, 27 and 27, one or two tasks above it. The 29-point cluster is plausibly the same pattern, but for the 14 silent teams in the top 20 that is a guess.

**What separated rank 1 from 2 to 20** is one row: test-time training on an 8B pretrained model, with enumeration and stability scoring, and no DSL. Whether anything separates the top 5 from 6 to 20 is unknowable: ranks 3 to 11 span five tasks, and nobody from 6 to 12 wrote up.

**Contradictory findings.** Three disagreements run through the writeups:

1. **Use the leaderboard or not.** alijs (3rd) pruned against it and PoohAI (5th) probed it; Barbadillo (2nd) called probing "totally against the spirit of the competition".
2. **Do LLMs help a classical ensemble?** Wu (4th) placed with zero LLMs; PoohAI thought an LLM would need fine-tuning; Barbadillo gained by pairing his LLM with the DSL; Kumar (34th) added a prompted, untrained LLM and gained one task.
3. **Pretrained or from scratch?** Ranks 1 and 2 fine-tuned pretrained LLMs; Nikola Hu (13th) reached 30 with a 162M model trained from scratch in a month.

## 6. The winning solution: the ARChitects (53.5)

Daniel Franzen and Jan Disselhoff are the Kaggle roster; David Hartmann co-authored the paper, "The LLM ARChitect: Solving ARC-AGI Is A Matter of Perspective". On 100 public-evaluation tasks they held out (the other 300 went into training) the system solves 72.5. On the hidden set it scored 53.5, and 56.5 in a run that finished after the deadline.

![The ARChitects' pipeline: synthetic data, 8B pretraining, test-time LoRA, depth-first generation, augmentation scoring](/imgs/blogs/kaggle-arc-prize-2024-solutions-7.webp)

The title says it: every stage looks at the task from several symmetric views, and the model is both generator and judge.

### A tokenizer built for grids

A general tokenizer chops `0 0 8 8` into unpredictable pieces. The ARChitects shrank the tokenizer and embeddings to **64 symbols**, so every cell is exactly one token (see [task-specialised tokenizer design](/blog/machine-learning/large-language-model/task-specialized-tokenizer-design)). A 30 by 30 grid then costs 900 tokens plus row breaks, which is what makes 8,000 tokens enough for a whole task.

### Data: replace the training set with generators

The 400 public training tasks are too few. They replaced them with **Re-ARC**, Michael Hodel's procedural generators that produce unlimited fresh examples of each training rule, then added 75% of the public evaluation set, ConceptARC, and **ARC-Heavy** (BARC's roughly 200k LLM-generated tasks, covered in section 10). The 53.5 submission used "Nemo-full", trained on 368k examples without ARC-Heavy; "Nemo-heavy", trained on 531,318 examples (257,600 Re-ARC, 51,200 public evaluation, 22,528 ConceptARC and 200,000 ARC-Heavy), scored 56.5 in a run that finished after the deadline.

Augmentation runs through every stage: the 8 symmetries of the square (the D8 group), colour permutations, and shuffled demonstration order. A rotated task is still a valid task with the rotated answer, so the model never sees the same sequence twice.

### Pretraining, then test-time training

Preliminary training used LoRA rank 256 on all layers including the input and output embeddings, learning rate 1e-4 (different for embeddings), 4-bit weights and gradient checkpointing via [unsloth's 4-bit path](/blog/machine-learning/open-source-library/unsloth-4bit-quantization-nf4), on one H100. The base was **Mistral-NeMo-Minitron-8B-Base**, chosen because it fit 16 GB with the context they needed.

On Kaggle, a **second LoRA of rank 64** is trained on the hidden tasks' demonstration pairs, augmented, time-boxed, with the loss computed on all outputs. This turns "a model that knows ARC" into "a model that has practised this task". A separate fine-tune per task helped slightly but cost too much runtime, so they trained on the test set's demonstrations jointly and split the test set across the two T4s, running the whole pipeline in parallel on each half. Each GPU then has 720 minutes for 50 tasks, about 14.4 minutes per task.

There is no leakage: the demonstrations are part of the task's input, and training on them is what a human does when studying examples ([LoRA debugging checklist](/blog/machine-learning/debugging-training/debugging-lora-and-peft)).

### Generation: enumerate, do not sample

Greedy decoding returns one answer; sampling returns noisy duplicates. With exact match you want **every answer plausible enough to rank**. The ARChitects wrote a depth-first search that enumerates every completion whose cumulative probability stays above a cutoff (their figure uses 5%), reusing the KV cache along each branch, and runs it on the original and augmented versions of each task. It scored better and ran faster than sampling.

### Selection: the model as its own judge

Then each candidate is re-scored: transform the task and the candidate under the 8 augmentations, compute the model's probability of the transformed candidate in each view, and rank by the **product** of those probabilities (the sum of log-softmax). A true answer should stay probable from every perspective; an artefact of one view should not.

![Two candidates under eight views: the one that collapses on rotations loses on summed log-probability](/imgs/blogs/kaggle-arc-prize-2024-solutions-8.webp)

In the figure, Ay1 beats Ax1 on the original view (0.165 against 0.1375) but drops to 0.02 or 0.03 on several rotations; Ax1 never drops below 0.09. Summed log-probabilities flip the order. The paper reports this selection was about 25% better than their baseline selection for 10 to 17 extra minutes per 100 tasks on an H100, and the DFS log-probabilities could be reused in scoring for a further small gain.

Here is the whole generate-and-select idea as an illustrative toy. It is not the ARChitects' code: the "model" is a hard-coded table of next-token probabilities, and the eight view scores are invented to match the figure.

```python
# Illustrative toy, not the ARChitects' code: depth-first enumeration of every
# completion above a probability cutoff, then re-scoring under augmentations.
import math

# A toy "model": next-token distribution given the prefix of a 3-token answer.
NEXT = {
    (): {"A": 0.55, "B": 0.45},
    ("A",): {"x": 0.50, "y": 0.50},
    ("B",): {"x": 0.95, "y": 0.05},
    ("A", "x"): {"1": 0.50, "2": 0.50},
    ("A", "y"): {"1": 0.60, "2": 0.40},
    ("B", "x"): {"1": 0.90, "2": 0.10},
    ("B", "y"): {"1": 0.50, "2": 0.50},
}

def greedy():
    seq, p = (), 1.0
    while seq in NEXT:
        tok, q = max(NEXT[seq].items(), key=lambda kv: kv[1])
        seq, p = seq + (tok,), p * q
    return "".join(seq), round(p, 4)

def dfs(prefix=(), p=1.0, cutoff=0.05, out=None):
    out = [] if out is None else out
    if prefix not in NEXT:              # finished answer
        out.append(("".join(prefix), round(p, 4)))
        return out
    for tok, q in NEXT[prefix].items():
        if p * q >= cutoff:             # prune any branch already below the cutoff
            dfs(prefix + (tok,), p * q, cutoff, out)
    return out

print("greedy :", greedy())
cands = sorted(dfs(), key=lambda c: -c[1])
print("dfs>=5%:", cands)

# Re-score each candidate under 8 views of the task (invented probabilities).
VIEWS = {
    "Bx1": [0.3847, 0.31, 0.35, 0.30, 0.37, 0.33, 0.36, 0.32],
    "Ay1": [0.165, 0.02, 0.21, 0.03, 0.15, 0.02, 0.19, 0.04],
    "Ax1": [0.1375, 0.10, 0.12, 0.11, 0.13, 0.09, 0.12, 0.10],
    "Ax2": [0.1375, 0.05, 0.11, 0.04, 0.12, 0.06, 0.10, 0.05],
    "Ay2": [0.11, 0.03, 0.09, 0.02, 0.10, 0.03, 0.08, 0.02],
}
score = {c: sum(math.log(p) for p in VIEWS[c]) for c, _ in cands}
for c, s in sorted(score.items(), key=lambda kv: -kv[1]):
    print(f"{c}: sum log p = {s:7.2f}")
print("two attempts:", sorted(score, key=score.get, reverse=True)[:2])
```

```console
greedy : ('Ax1', 0.1375)
dfs>=5%: [('Bx1', 0.3847), ('Ay1', 0.165), ('Ax1', 0.1375), ('Ax2', 0.1375), ('Ay2', 0.11)]
Bx1: sum log p =   -8.64
Ax1: sum log p =  -17.49
Ax2: sum log p =  -20.64
Ay1: sum log p =  -21.47
Ay2: sum log p =  -24.28
two attempts: ['Bx1', 'Ax1']
```

Greedy commits to `A` (0.55 beats 0.45) and never sees `Bx1`, the most probable full answer at 0.3847; DFS finds all five answers above 5%. Stability scoring then keeps `Bx1` and promotes `Ax1` over `Ay1`, although `Ay1` was more probable on the original view.

### What each stage bought, and what it cost

The paper's own ablation (its Table 1) adds one stage at a time, measured on the 100 held-out public-evaluation tasks. Every number below is from that table; each column includes everything to its left.

| Model | Baseline | + test-time fine-tune | + candidates over 8 views | + augmentation scoring | + DFS |
|---|---|---|---|---|---|
| Llama-mix (3B) | 21.0 | 35.5 | 55.5 | 57.5 | 63.5 |
| Nemo-mix (8B) | 26.0 | 40.5 | 57.5 | 69.0 | 72.5 |

Test-time training is worth 14.5 points for both models. Candidates from eight augmented views are worth another 17 to 20, the largest step, because a model wrong from one angle is often right from another. The last two stages add 15 points for the 8B model but only 8 for the 3B one: stability scoring needs probabilities calibrated enough to judge, and capacity buys that.

On Kaggle the test-time LoRA ran **4 epochs** and took, by the authors' estimate, **about 5 hours 20 minutes** of the 12. Low DFS cutoffs scored best offline, but on Kaggle "higher cutoffs of up to 20%" were better and faster; the 53.5 run used **DFS at 14% on 16 views, with 8-view scoring**.

![The ARChitects' leaderboard history, 7 to 53.5 in ten weeks; the biggest jump is test-time retraining](/imgs/blogs/kaggle-arc-prize-2024-solutions-14.webp)

Their leaderboard history (Table 7) is an ablation on the hidden set itself. Inference only, a 12B model scored 7; test-time retraining took it to 20 eleven days later, the largest jump of the competition. The next eight changes (a 3B Llama with Re-ARC, 16-fold inference, augmentation scoring, longer pretraining, DFS, the 8B Minitron with ConceptARC, the full evaluation set, 16 views) added between 1.5 and 7 points each. Ten weeks, nine changes, one breakthrough.

## 7. Second and third place

### 2nd: Guillermo Barbadillo, Omni-ARC (40.00)

Barbadillo's thesis is that **representation is the hard part**, so one small model trains on many ARC-derived tasks: examples plus input to output, and generating a new valid input from the examples, which forces it to learn the input distribution.

Data: 1,420 unique tasks (ARC, RE-ARC, Mini-ARC and four small sets). Beyond rotations, flips, colour changes and train/test swaps he added **problem augmentation**: compose a task with a reversible transform (rotate, flip, pad, upscale, mirror) applied to inputs only or outputs only. Grids were written as Markdown with a `grid shape: HxW` line and numbered rows, not a custom vocabulary.

Training: **Qwen2.5-0.5B-Instruct**, LoRA rank 128, learning rate 5e-5 with warmup and linear decay, batch 16, 2e5 steps, max length 8196, on 2x A6000. A full fine-tune did no better.

The decisive part is **test-time fine-tuning, one model per test task**: 100 separate fine-tunes per submission. For a task with $n$ demonstrations he trains leave-one-out, using $n-1$ pairs as examples and the remaining one as the target, with augmentation, batch size 1, about 300 steps at learning rate 8e-5, continuing from the trained LoRA. That single change took one model **from 11 to 33 solved tasks**, a 3x gain, and it is the cleanest ablation of test-time training in any 2024 writeup.

![Same 0.5B model: 11 hidden tasks without per-task test-time fine-tuning, 33 with it; leave-one-out inset](/imgs/blogs/kaggle-arc-prize-2024-solutions-9.webp)

Why it worked here: a 0.5B model cannot hold every ARC concept, but it does not have to. It only has to be good at one task for a few minutes, and the demonstrations are exactly the training signal for that. Why one model per task rather than one for the whole test set, as the ARChitects did: a 0.5B model is cheap enough to fine-tune 100 times inside 12 hours, and a per-task adapter never has to compromise between two tasks' rules. The size trade-off is the mirror image of the winner's: the ARChitects bought capacity and shared the adaptation; Barbadillo bought adaptation and gave up capacity, and landed 13.5 points lower.

Inference uses **AIRV** (augment, infer, reverse, vote), the scheme MindsAI described publicly: 96 predictions per task at temperature 0 in vLLM, each made on an augmented view and mapped back, then a vote. The final submission took the first attempt from his model and the first attempt from the public 2020 DSL solution running on CPU in parallel.

![Illustrative augment, infer, reverse, vote: eight views mapped back, six agree, the majority becomes attempt 1](/imgs/blogs/kaggle-arc-prize-2024-solutions-10.webp)

Here is AIRV as a toy, with a stub "model" that knows the rule but garbles two views:

```python
# Illustrative toy of augment-infer-reverse-vote (AIRV). Not Barbadillo's code:
# the "model" is a stub that knows the rule but garbles some views.
from collections import Counter
import numpy as np

D8 = [  # (forward, inverse) pairs for the 8 symmetries of the square
    (lambda g: g, lambda g: g),
    (lambda g: np.rot90(g, 1), lambda g: np.rot90(g, -1)),
    (lambda g: np.rot90(g, 2), lambda g: np.rot90(g, -2)),
    (lambda g: np.rot90(g, 3), lambda g: np.rot90(g, -3)),
    (np.fliplr, np.fliplr),
    (np.flipud, np.flipud),
    (np.transpose, np.transpose),
    (lambda g: np.rot90(g, 2).T, lambda g: np.rot90(g.T, -2)),
]

def true_rule(g):            # the hidden task: paint every non-background cell red (2)
    return np.where(g > 0, 2, 0)

def stub_model(view, k):     # right on most views, wrong on views 3 and 6
    out = true_rule(view)
    if k in (3, 6):
        out = out.copy(); out[0, 0] = 5
    return out

test = np.array([[8, 0, 0], [8, 8, 8], [0, 0, 8]])
votes = Counter()
for k, (fwd, inv) in enumerate(D8):
    pred = inv(stub_model(fwd(test), k))      # predict in the view, map back
    votes[pred.tobytes()] += 1
ranked = votes.most_common()
print("distinct answers:", len(ranked), "| vote counts:", [c for _, c in ranked])
best = np.frombuffer(ranked[0][0], dtype=test.dtype).reshape(test.shape)
print("attempt 1 correct:", np.array_equal(best, true_rule(test)))
```

```console
distinct answers: 3 | vote counts: [6, 1, 1]
attempt 1 correct: True
```

The two errors land on different cells once mapped back, so they split their votes while the six correct views agree: correct answers are invariant across views, mistakes usually are not.

His sharpest negative result (section 12): a trained verifier beat voting offline and gave nothing on the leaderboard. One practical trick: he treated the three daily submissions as extra compute, which his writeup counts as 36 hours a week against the 30-hour weekly notebook GPU quota.

The numbers explain why selection was the ARChitects' edge and not his: on a frozen model's 32 predictions, top-2 accuracy was 70.0 for voting, 77.4 for a verifier and 81.0 for a selector, but after test-time fine-tuning the 96-prediction vote was already sharp enough that a better selector changed nothing on the board. The ARChitects got their selection gain from the generator itself, at no extra model.

Without test-time training his model solved 32% of public evaluation, against 11 hidden tasks: that gap is how far the hidden tasks sit from the public ones. He calls his solution "an extension of the MindsAI approach"; Omni-ARC also won a paper runner-up prize (section 10).

### 3rd: alijs (40.00), no machine learning at all

Agnis Liukis's notebook summary describes an ensemble of two parts: the best public notebook (the 26-point icecuber-based solver set), and his own code, which **added 14 points**. His part is "some kind of guided brute-force": a library of hand-written Python functions, each tried against the task's demonstration pairs; any function that reproduces at least one demonstration is applied to the test input.

The development loop was the leaderboard. Because public equalled private, he used leaderboard feedback to tune functions toward specific hidden tasks, and deleted every function or code path that did not raise the score. Deleting dead code cut runtime, which is what made room to run the 26-point solver in the same 12-hour notebook. He says plainly that the result is "extremely overfitted to the given test-set" and congratulates the teams that resisted doing the same.

He focused on symmetry and pattern-completion tasks and on recolouring by row or column rule. The idea that transfers is in figure 3: many tasks are **a known reasoning step plus one small extra step** (mirror the shape and also recolour it; draw the spiral and also colour it). So solve first in a **colour-independent binary view**, background versus not background, and only if the geometry fits, search separately for the colouring. A toy version, again not his code:

```python
# Illustrative toy of "guided brute force" in the spirit of the 3rd-place notes.
# Not alijs's code. Step 1: solve geometry on a binary mask. Step 2: search colours.
import numpy as np

GEOMETRY = {                      # a tiny library of hand-written candidate steps
    "identity": lambda m: m,
    "mirror_lr": np.fliplr,
    "mirror_ud": np.flipud,
    "transpose": np.transpose,
}

def solve(demos, test):
    for name, f in GEOMETRY.items():
        # colour-independent view: background (0) vs anything else (1)
        if not all(np.array_equal(f(i > 0), o > 0) for i, o in demos):
            continue
        for colour in range(1, 10):           # geometry fits; now find the paint
            paint = lambda g: np.where(f(g > 0), colour, 0)
            if all(np.array_equal(paint(i), o) for i, o in demos):
                return name, colour, paint(test)
    return None

demos = [
    (np.array([[1,0,0,0],[1,1,0,0],[1,0,0,0],[0,0,0,0]]),
     np.array([[0,0,0,2],[0,0,2,2],[0,0,0,2],[0,0,0,0]])),
    (np.array([[3,3,0,0],[0,3,0,0],[0,0,0,0],[0,0,0,0]]),
     np.array([[0,0,2,2],[0,0,2,0],[0,0,0,0],[0,0,0,0]])),
    (np.array([[0,4,0,0],[4,4,4,0],[0,0,0,0],[0,0,0,0]]),
     np.array([[0,0,2,0],[0,2,2,2],[0,0,0,0],[0,0,0,0]])),
]
test = np.array([[8,0,0,0],[8,8,8,0],[0,0,8,0],[0,0,0,0]])
name, colour, out = solve(demos, test)
print(name, "then paint colour", colour)
print(out)
```

```console
mirror_lr then paint colour 2
[[0 0 0 2]
 [0 2 2 2]
 [0 2 0 0]
 [0 0 0 0]]
```

Splitting the search turns a product (4 geometries times 9 colours) into a sum: geometry is checked once on the mask, and colour is searched only for geometries that pass.

The ARC technical report credits this as the best single-submission brute-force or DSL score, 40%. But fourteen points were bought partly with leaderboard feedback on the very tasks being scored: legal as written, and one reason the 2025 edition split its leaderboard (see the [ARC Prize 2025 post](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)).

## 8. Ranks 4 and 5, rank 13, and every other writeup

### 4th: William Wu (37.00), a classical ensemble with a privileged member

**What he did.** William Wu's [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution) lists his components "roughly in order of importance": DSL search over a directed acyclic graph of transformations, decision trees, CNNs, then augmentation and preprocessing (diagonal flips, colour switching, symmetry). There is no LLM anywhere. The solvers are adapted from the 2020 winners (icecuber, golubev, szabo7zoltan, ilialar, mehrankazeminia, somayyehgholami) plus Hodel's [arc-dsl](https://github.com/michaelhodel/arc-dsl).

**How the ensemble decides.** Three rules: a majority vote across models; custom logic, chiefly that icecuber's answers are "manually prioritised and exempt from majority vote"; and "probabilistic trials", where the chance of including a model is roughly proportional to how many new problems it solves.

![Illustrative ensemble for one task: icecuber's grid takes attempt 1 unvoted, three other solvers vote for attempt 2](/imgs/blogs/kaggle-arc-prize-2024-solutions-11.webp)

**Why it worked here.** Icecuber's search is the most precise member: when it finds a program consistent with every demonstration, it is usually right, so letting a noisier vote overrule it would lose tasks. The vote then fills the second attempt, where a wrong answer costs nothing. **What it bought:** he credits the gain over 2020 mostly to the bigger box, 30 GB of RAM and 12 hours instead of 9, which allowed deeper search, longer training and more ensemble members ([notebook](https://www.kaggle.com/code/williamwu88/fork-of-small-sample-arc24-7d97ca)). He was 7th at the deadline and 4th after withdrawals, and his own conclusion is that the test-time-training approaches above him are the state of the art.

### 5th: PoohAI (37.00), filters and a leaking leaderboard

**What they did.** PoohAI's four-member team describes [three ideas](https://www.kaggle.com/competitions/arc-prize-2024/writeups/poohai-5th-place-solution): ensemble different solvers, apply post-processing filters, and brute force against the leaderboard.

**The filters.** Each solver has habitual mistakes. Their genetic-algorithm solver "tends to produce redundant vertical or horizontal lines", and other members output the wrong shape. A filter that deletes candidates with those signatures frees an attempt slot for something better. Their summary line is the most transferable sentence in the competition: "Selecting the right attempt is difficult, while removing wrong attempts is easier."

**The probe.** Tasks run in the same ID-sorted order every time, and the board is the hidden set. So, they write, "no more than 100 submissions" identify which 26 tasks the public notebook solves. Then each new algorithm is tried on the other 74; if the score rises, binary search locates the newly solved task, and every other task is left to the strongest algorithm.

![Leaderboard probing: 100 tasks in fixed order, binary search locates a new solve in at most 7 submissions](/imgs/blogs/kaggle-arc-prize-2024-solutions-12.webp)

**Why it worked here, and what it cost.** Halving 100 tasks needs at most $\lceil \log_2 100 \rceil = 7$ submissions per located solve, a bit over two days at three a day. That turns the leaderboard into a per-task oracle: the ensemble can route each hidden task to the one solver known to get it. **What it bought:** 37 on a solver set whose public base was 26, a score that cannot transfer to new tasks, which is why Barbadillo called it "totally against the spirit of the competition" and why the [2025 edition](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) split its board.

### Ranks 6 to 12: no writeup

Seven teams, including a deleted account at 6th and the company team Giotto.ai at 11th, published nothing in the forum, the writeups tab or on arcprize.org. Their methods are unknown.

### 13th: Nikola Hu (30.00), a transformer trained from scratch

**What he did.** The only from-scratch model in the top 20: a 162M-parameter decoder, 18 layers, 4 heads, built in the final month on 3x RTX 4090, trained on Re-ARC and BARC data with the loss on output tokens only ([writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points), [code](https://github.com/zoenguyenramirez/arc-prize-2024)). The vocabulary has 19 tokens: 10 colours and 9 structural markers (the writeup names eight of the markers; the ninth label in the figure below is ours).

![One grid cell becomes one token with row, column, topology and grid-index embeddings; 19-token vocabulary](/imgs/blogs/kaggle-arc-prize-2024-solutions-13.webp)

**Why the encoding matters.** A 1D position says "token 147"; it does not say "row 4, column 9 of the second output grid". His custom positional encoding gives each token exactly those coordinates, from learned tables, scaled and concatenated, and he reports it beat standard 1D encoding. Test-time training ("active inference", adopted from a public MindsAI interview) was the "game-changer" when he was stuck at 4 points, and he arrived independently at AIRV-style reverse augmentation. **What it bought:** 31 in his writeup, 30 on the board, as an ensemble with the public notebook, split unstated. A month-old model from scratch reaching that level hints that the grid representation, not pretrained knowledge, did much of the work.

### Ranks 14 to 20: no writeup

OuterloopAI, Ahmed El Fazouani, h309 = o1411, LIGHT, 暗黑AGI, Benjamin Kovacs and linear regression published nothing. Rank 20 only asked, in a [forum thread](https://www.kaggle.com/competitions/arc-prize-2024/discussion/542428), whether C++ solvers were "the only valid way".

### Below the top 20: the other four writeups

Grouped by approach, one paragraph each.

- **Classical preprocessing.** Lyrialtus (21st, 28) wrote [a short report](https://www.kaggle.com/competitions/arc-prize-2024/writeups/lyrialtus-21st-place-a-short-report): a recolouring step that remaps the demonstrations' colours, ranked by pixel count, onto the test input's colours before icecuber's solver sees them, worth +2 over the 26 baseline, though "it ruins some tasks". He tried graph-based approaches and neural cellular automata (under 1%) and deliberately avoided LLMs.
- **LLM plus the 2020 solvers.** C R Suthikshn Kumar (34th, 27; his title says 37th) [prompted Llama 3.1 8B](https://www.kaggle.com/competitions/arc-prize-2024/writeups/c-r-suthikshn-kumar-arc-prize-2024-silver-medal-so) from public notebooks, tuned temperature over several iterations, and merged its answers with the 2020 solutions through fallback rules keyed on how many predictions each produced. Final score 27, one task above the floor.
- **Perception with a vision-language model.** ivan (61st, 27) [fine-tuned Qwen2-VL-2B](https://www.kaggle.com/competitions/arc-prize-2024/writeups/ivan-enhance-400k-barc-models-with-850k-vlm) to describe a grid as objects (pixels, lines, boxes, frames, polygons) in Python, replacing its visual patch embedding with 11 entries (10 colours plus padding), trained on about 850k synthetic grids drawn from 73 hand-picked task styles. It reconstructs 54.62% of evaluation grids. Feeding that representation to induction and transduction models on the BARC data gave 29.00% offline for an induction model with 3k samples per task, but only 8 on the hidden set alone, and 27 when merged with the 26 notebook.
- **Program induction for a paper.** Simon Ouellette (1,055th, 1.00) posted [code for the paper award](https://www.kaggle.com/competitions/arc-prize-2024/writeups/simon-ouellette-code-submission-for-paper-award): the [GridCoder model](https://www.kaggle.com/models/simonouellette/gridcoder-2024) behind "[Towards Efficient Neurally-Guided Program Induction for ARC-AGI](https://arxiv.org/abs/2411.17708)". Its board score is not the point of the entry; the paper won a runner-up prize and is analysed in section 10.
- **Intermediate states, from the forum.** Choi Lee Hyeon posted [a paper-style approach](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545606) on the last day, "Solving Abstract Reasoning with Predicting Intermediate States in the ARC dataset": predict the chain of intermediate grids between input and output instead of the output in one step. The author says plainly that the model "doesn't work"; the team name cannot be matched to a leaderboard row, so its rank is unknown.

That is **11 writeups found, all covered**: the winners' paper, 9 on the writeups tab, and one forum paper. No "Nth place" forum topic lacks a matching writeup.

### Above the board: MindsAI (55.5, not ranked)

The top score of 2024 won no prize. MindsAI (the report credits the work as "led by Jack Cole", with Mohamed Osman) scored **55.5**, up from 33 at the end of 2023, and did not open-source, so it was ineligible. The report gives the method in two lines: a Salesforce T5-series model pretrained on the public evaluation set and synthetic data, then fine-tuned at test time on each private task. MindsAI had done this since 2023; Barbadillo and Nikola Hu both say they took test-time training and AIRV from MindsAI's public interviews.

The team published in 2025, "[Don't throw the baby out with the bathwater: How and why deep learning for ARC](https://arxiv.org/abs/2506.14276)" ([PDF](https://github.com/MohamedOsman1998/deep-learning-for-arc/blob/main/deep_learning_for_arc.pdf), flagged in [discussion/569971](https://www.kaggle.com/competitions/arc-prize-2024/discussion/569971)): a LongT5 encoder-decoder, full-parameter **test-time fine-tuning** that holds out one demonstration as a fresh test under colour, symmetry and order augmentations, then **AIRV** plus a beam search pruned by cumulative probability. Its percentages ("up to 260%" from AIRV, "a further 300%" from fine-tuning) do not match its own ablation table (zero-shot 5 to 13 with AIRV is 2.6 times), so read the direction: both mechanisms multiply. The open teams did not invent test-time training; they made it reproducible.

## 9. The techniques, worked on one task

Four mechanics account for nearly every point above the 26-task classical floor. Each subsection walks one ARC-style task through the mechanism (grids in the figures are illustrative), then gives what the sources measured.

### Test-time training: three demonstrations become a training set

Take a task with three demonstrations whose rule is "mirror the shape left to right". **Leave-one-out** turns them into three mini-tasks, each using two pairs as examples and the third as a known target. **Invertible transforms** multiply those: rotate, flip or recolour the whole mini-task, demonstrations and target together, and it is still a valid task with a known answer (a left-right mirror seen through a 90-degree rotation is an up-down mirror). Three mini-tasks under the 8 symmetries give 24 examples before any colour permutation (illustrative arithmetic; each team set its own multipliers). A LoRA adapter then trains a few hundred steps on them (Barbadillo: about 300 steps, learning rate 8e-5, batch size 1) and predicts the real test input. The demonstrations are part of the input, so nothing leaks.

![Illustrative task: three demonstrations become leave-one-out mini-tasks, multiplied by symmetries, then a per-task LoRA](/imgs/blogs/kaggle-arc-prize-2024-solutions-15.webp)

Three design choices separate implementations, each with a measurement:

| Choice | Options | What the sources measured |
|---|---|---|
| Adapter scope | Per task (Barbadillo, Akyürek et al.) vs shared across the test set (ARChitects) | Shared loses 7 of 80 tasks (Akyürek et al.); per-task "increased the score slightly" but did not fit 12 h at 8B (ARChitects) |
| Data format | Leave-one-out in-context tasks vs plain input/output pairs | Plain pairs lose 11 of 80 tasks (Akyürek et al.) |
| Augmentation | Invertible transforms vs none | Dropping them loses 16 of 80, the largest ablation (Akyürek et al.) |

The effect sizes are the largest of the year: 11 to 33 hidden tasks for Barbadillo, 7 to 20 on the hidden set for the ARChitects' first retraining, 18.3 to 47.125 on public evaluation for Akyürek et al.'s 8B model, 26 to 43 of 114 for Mini-ARC's 67M model. Why: each hidden task is a new composition, and a frozen model must infer it from context alone. The report's ceiling on that is blunt: **no static-inference transduction solution scored above 11%**.

### Depth-first search with a probability cutoff

A grid's probability is the product of its cell tokens' probabilities. Depth-first search walks the tree of token choices and abandons a branch once its running product falls below the cutoff p. It returns **every** answer above p, and there are **at most 1/p** of them because their probabilities sum to at most 1 (10 at a 10% cutoff); shared prefixes reuse one key-value cache.

![Illustrative DFS tree over a 2 by 2 grid: branches below 10% pruned, three complete answers survive](/imgs/blogs/kaggle-arc-prize-2024-solutions-16.webp)

The ARChitects ran it on each of 8 to 16 augmented views, so the pool holds the right answer whenever any view gives it more than p. Their Table 5 (8B Nemo-mix, 100 held-out tasks, 16 views, H100):

| Generation | Solved by top 2 | Answer in the pool | Runtime |
|---|---|---|---|
| Greedy | 59.0 | 75.0 | 3:49 |
| Stochastic sampling | 58.5 | 72.0 | 3:55 |
| DFS, 17% cutoff | 60.5 | 76.5 | 2:35 |
| DFS, 10% cutoff | 60.5 | 80.0 | 3:40 |

DFS at 10% puts the answer in the pool for 5 more tasks than greedy, in less time. But only 60.5 survive a naive pick of two: the 19.5-task gap between generated and submitted is the selection problem.

### Scoring by stability across augmentations

Figures 8 and 10 showed the two families: **voting** (AIRV: MindsAI, Barbadillo, Nikola Hu; Akyürek et al. vote top 3 per transformation, then top 2 overall) and **likelihood scoring** (the ARChitects: the model's probability for each candidate under 8 transformed views of the task). Why stability means correctness: if a task's rule is f, the rotated task's rule is "rotate back, apply f, rotate again", so a model that has found the rule rates the true answer highly from every view, while an artefact of one view collapses in the others.

![Six selection rules on the ARChitects' pool: summed log-probabilities 72.5, the rest 60.5 to 66.0](/imgs/blogs/kaggle-arc-prize-2024-solutions-17.webp)

How the views are combined matters (Table 6, same model and pool): summing log-probabilities scores 72.5, summing raw probabilities 65.0, the single worst view 65.5. A sum of probabilities lets one confident view carry a candidate; the worst view is a veto that hears one number; the product is a soft veto that hears all eight. It picked correctly in "72.5 of 80 possible cases", for 10 to 17 extra minutes per 100 tasks.

### Induction, transduction and program search

**Transduction** draws the output grid: the ARChitects, Barbadillo's model, MindsAI, Mini-ARC, Puget, Nikola Hu. **Induction** infers a program and runs it: BARC's induction model, GridCoder, Greenblatt and Berman, and icecuber's 2020 DSL search under alijs, Wu and PoohAI. LPN (section 10) sits between: its program is a vector.

![Illustrative task solved by induction (write and run a program) and transduction (draw the grid); BARC 38.0, 43.0, 56.75](/imgs/blogs/kaggle-arc-prize-2024-solutions-18.webp)

They fail differently. Induction can **verify before submitting** (keep programs that reproduce every demonstration), though BARC found about 9% of such programs still wrong on the test; it is precise on counting, composition and geometry. Transduction cannot verify, but handles fuzzy perceptual rules that are painful to code. BARC: induction 38.0, transduction 43.0, ensemble 56.75 on public evaluation, with "most problems solved by induction ... not solved by transduction, and vice versa". The report: the best single-paradigm submissions each sit near 40%, so only ensembles compete for the top. The Kaggle top 5 is that result in miniature: pure transduction won, Barbadillo paired transduction with DSL induction, and ranks 3 to 5 were DSL induction.

### The matrix, recounted across both tracks

Section 5 counted the scored track over the 10 writeups that describe a working method. The paper track, over the 8 paid papers ("?" means not stated):

| Paper | Test-time weight update | Augmentation vote or score | Program or induction | Generated tasks | From scratch |
|---|---|---|---|---|---|
| BARC (1st) | yes | yes | yes | yes | no |
| TTT, Akyürek et al. (2nd) | yes | yes | yes (ensemble) | ? | no |
| LPN (3rd) | no (latent search) | ? | no (latent program) | yes | yes |
| ARChitects (runner-up) | yes | yes | no | yes | no |
| Omni-ARC (runner-up) | yes | yes | yes (2020 DSL) | yes | no |
| Mini-ARC (runner-up) | yes | ? | no | yes | yes |
| GridCoder (runner-up) | no | no | yes | ? | ? |
| 2D nGPT (runner-up) | yes | offline only | no | yes | yes |

Counted from the cells: **6 of 8 updated weights at test time** (7 of 8 adapted in some form, counting LPN's latent search); **4 of 8 used programs**, two only as an ensemble partner; **6 of 8 trained on generated tasks**; **3 of 8 trained from scratch**, all under 200M parameters.

## 10. The paper awards

### What was asked and judged

The Paper Award was "designed to reward novel concepts that don't necessarily result in high-scoring submissions". On 18 September 2024 the pool rose from USD 50,000 to USD 75,000 with a third prize ([discussion/534826](https://www.kaggle.com/competitions/arc-prize-2024/discussion/534826); see also a [prize-money question](https://www.kaggle.com/competitions/arc-prize-2024/discussion/534854)): USD 50,000, 20,000 and 5,000 for the top three, USD 2,500 for each of five runners-up. Papers were due 12 November, open-sourcing by 24 November, winners on 6 December 2024. The 2024 rubric is not on any official page we could read; a forum summary lists six categories scored 0 to 5 (accuracy, universality, progress, theory, completeness, novelty), matching the published 2026 rubric, so treat the 2024 wording as unverified. Four of the eight paid papers had small or no Kaggle scores.

### 1st prize: BARC, combining induction and transduction

**What and how.** Li et al., "[Combining Induction and Transduction for Abstract Reasoning](https://arxiv.org/abs/2411.02272)", wrote **100 seed Python programs** (each a generator of inputs plus the transformation), then had LLMs remix them: GPT-4 describes a new puzzle given retrieved seeds, GPT-4o-mini writes its generator, execution yields the grids. ARC-Heavy (200k problems, 160 seeds) and ARC-Potpourri (400k) followed; GPT-4 descriptions beat GPT-4o-mini-only ones 26.50 to 19.50 in a 100k comparison. Llama3.1-8B-instruct was trained two ways: **induction** samples up to 20,000 programs, keeps those that reproduce the demonstrations and majority-votes their outputs; **transduction** uses test-time training and reranking across augmentations, beam size 20.

![BARC: 100 seed programs remixed into 200k and 400k tasks; 56.75 flagship offline, 19 scaled-down on Kaggle](/imgs/blogs/kaggle-arc-prize-2024-solutions-19.webp)

**What it bought.** 38.00 induction, 43.00 transduction, **56.75 ensemble** on the 400 public evaluation tasks. The flagship was "too expensive to run" on Kaggle; a scaled-down version (no test-time training, 384 samples, beam 3) scored **19** on the hidden set. **Why it won:** the cleanest evidence that the two paradigms solve different tasks, plus a dataset. **Link to the scored track:** ARC-Heavy is the one change in the ARChitects' 56.5 after-deadline run; Nikola Hu and ivan built on BARC data; Barbadillo saw no gain from it.

### 2nd prize: the surprising effectiveness of test-time training

**What and how.** Akyürek et al., "[The Surprising Effectiveness of Test-Time Training for Abstract Reasoning](https://arxiv.org/abs/2411.07279)", turned the folklore into a controlled study: the section 9 recipe with one LoRA per task (rank 128, alpha 16), a loss that includes demonstration outputs ("modest but consistent gain"), and hierarchical voting; about 12 hours on one A100 for 100 tasks.

![Test-time training ladder on public evaluation: 18.3 to 47.125 to 61.875, above the 60.2 human average](/imgs/blogs/kaggle-arc-prize-2024-solutions-20.webp)

**What it bought.** A fine-tuned 8B model goes from 18.3 to **47.125** on public evaluation; on BARC's model 53.0; with BARC's program synthesizer 58.5; the full ensemble **61.875**, above the 60.2 average human score they cite (47.5 semi-private on ARC-AGI-Pub). The abstract's "up to 6x" is a 1B model on an 80-task subset, 5% to 29%. On BIG-Bench Hard it gave 57.8 against 50.5 for in-context learning. **Why it won:** the ablations nobody on Kaggle had time to run. **Link:** it is Barbadillo's recipe at 8B, and its 7-task cost of a shared adapter is what the ARChitects paid for runtime.

### 3rd prize: searching latent program spaces

**What and how.** Clément Bonnet and Matthew Macfarlane's Latent Program Network ([arXiv 2411.08706](https://arxiv.org/abs/2411.08706), [award version](https://github.com/clement-bonnet/lpn/blob/7f86b1d11ea37ba173700dbac8604393eac6da37/paper.pdf)) treats the program as a 256-number vector z. An encoder maps each demonstration pair to a latent, the latents are mean-pooled, and a decoder draws the output given input and z. At test time it starts at the encoder mean and runs gradient ascent on z to maximise the demonstrations' likelihood, no weight update and no code. 178M parameters, trained only on Re-ARC, about 2 days on a TPU v4-32.

![Illustrative latent landscape: LPN climbs from the encoder mean to the peak; out-of-distribution 7.75 to 15.50](/imgs/blogs/kaggle-arc-prize-2024-solutions-21.webp)

**What it bought.** On its out-of-distribution split, 7.75 from one encoder pass, 15.25 with search at 2E+13 FLOPs, 15.50 at 2E+15; starting from a Gaussian instead of the encoder gives 10.75. **Why it won:** a third paradigm, test-time adaptation where only 256 numbers move. **Link:** the same "adapt before answering" lesson, far cheaper, at far lower absolute scores.

### Runners-up: the ARChitects and Omni-ARC

Both Kaggle prize papers also won runner-up money. [The LLM ARChitect](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf) (section 6, figures 7, 8, 14) earned it with four ablation tables and the claim in its title, that the model's probability across perspectives is a usable judge. Barbadillo's [Omni-ARC summary](https://ironbar.github.io/arc24/05_Solution_Summary/) (section 7, figure 9) is a public lab notebook that records every experiment, negative ones included.

### Runner-up: Mini-ARC

Paul Fletcher-Hill's "[Mini-ARC](https://www.paulfletcherhill.com/mini-arc.pdf)" trains a **67M-parameter encoder-only transformer from scratch** that reads a whole task as nine 12 by 12 grids (1,440 tokens, each with row, column, input-or-output and pair embeddings) and predicts every output cell at once. Data: 830,648 puzzles from Re-ARC, BARC and "ARC-HTML" grids parsed from screenshots of LLM-written web pages. Test-time training uses 48 puzzles made by permuting the demonstrations; a **refinement** pass feeds the model its own noisy answer twice.

![Mini-ARC reads a task as nine 12 by 12 tiles and refines its answer; 26, 43, 47 of 114 tasks](/imgs/blogs/kaggle-arc-prize-2024-solutions-22.webp)

On the 114 evaluation tasks that fit 12 by 12: 26 zero-shot, 43 with test-time training, **47 with refinement**; no hidden-set score. **Why it placed:** test-time training on a model a hundred times smaller than the winner's, with no token-by-token search.

### Runner-up: GridCoder

Simon Ouellette's "[Towards Efficient Neurally-Guided Program Induction for ARC-AGI](https://arxiv.org/abs/2411.17708)" has a network predict DSL token probabilities, enumerates programs in probability order and keeps the first that reproduces every demonstration.

![GridCoder ranks DSL tokens, enumerates programs in probability order and keeps the first that fits the demonstrations](/imgs/blogs/kaggle-arc-prize-2024-solutions-23.webp)

It solves 5.75% of public evaluation at 15 minutes per task (8.25 with the largest, 98-primitive DSL), 0 to 1 hidden tasks, hence rank 1,055; but **79.3%** of the 29 tasks its DSL can express, in about 5 seconds each. **Why it placed:** it isolates induction's real bottleneck: the search is fast, the DSL covers too little, the diagnosis alijs reached by hand.

### Runner-up: 2D nGPT

Jean-François Puget's "[A 2D nGPT Model For ARC Prize](https://github.com/jfpuget/ARC-AGI-Challenge-2024/blob/main/arc.pdf)" trains a **42.5M-parameter** model from scratch whose attention runs **along rows and along columns**, each with its own rotary encoding; full 2D attention with a distance bias did worse. It handles only same-size tasks, about two thirds of ARC, and at test time retrains the whole model with a fresh task embedding (training the embedding alone "did not work at all").

![2D nGPT: a cell attends along its row and its column; 42.5M parameters, 26% on same-size evaluation pairs](/imgs/blogs/kaggle-arc-prize-2024-solutions-24.webp)

It reached 26% of same-size evaluation pairs (between 15 and 26 across runs) in about 2 hours for 100 tasks; the submission failed on the last afternoon, and Puget estimates "about 17 percents of all tasks". **Why it placed:** the most direct architectural answer to "grids are not sentences", with honest negatives.

### Off Kaggle: program search with frontier models

ARC-AGI-Pub allowed internet, 12 hours and USD 10,000 of API spend, "1000x the compute budget" of Kaggle. **Ryan Greenblatt** (43% semi-private) had GPT-4o write about 5,000 programs per task and revise the 12 most promising after seeing their real outputs, about 8,000 in all; revision lifted his public-subset score from about 37% to 50%, at about 3% per doubling of samples. **Jeremy Berman** (53.6% semi-private, the best of 2024) evolved Claude 3.5 Sonnet functions: 250 initial, the best 10 get 10 offspring, then the best 5 get 5, up to 500 per task, ranked by demonstration grids solved exactly, then correct cells. Sonnet alone scored 14%.

![Greenblatt samples and revises about 8,000 programs; Berman evolves up to 500 functions to 53.6%](/imgs/blogs/kaggle-arc-prize-2024-solutions-25.webp)

Both are induction with a verifier. Berman's 53.6 matches the ARChitects' 53.5, with about USD 3,000 of experiments against about USD 10 of compute per Kaggle run; frontier models used as-is scored 18% (o1-preview) and 5% (GPT-4o).

## 11. What the forum taught everyone

- **"Daily Submission Limit Change"** (Greg Kamradt, [discussion/515322](https://www.kaggle.com/competitions/arc-prize-2024/discussion/515322)): 5 a day became 3, to discourage probing.
- **The public 26-task notebook** ([mehrankazeminia](https://www.kaggle.com/code/mehrankazeminia/3-arc24-developed-2020-winning-solutions)) became the classical floor.
- **"What happened to first place?"** ([discussion/550442](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550442)): MindsAI's 55.5 was removed from the prize ranking for not open-sourcing.
- **The torino disappearance** ([discussion/545733](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545733)): a top-3 team vanished the day before the deadline. CPMP suspected multiple accounts used to beat the 3-a-day cap; the host never confirmed a cause, so treat it as suspected only.
- **The shake-up that was not**: public and private ranks are identical for all 20; only withdrawals moved anyone (Wu 7th to 4th, PoohAI about 8th to 5th). Barbadillo's fix for probing: an API that releases one task only after the previous answer, as [AIMO 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) did.

## 12. What did not work

| Tried | Result | Reported by |
|---|---|---|
| Greedy or multinomial sampling for candidates | Worse score and slower than DFS with a probability cutoff | the ARChitects |
| Verifier/selector model | 81.0% top-2 offline vs 70.0% for voting, no leaderboard gain | Barbadillo (2nd) |
| Code generation from 285 hand-written DSL tasks | Solved 5% of evaluation | Barbadillo (2nd) |
| BARC's 400k synthetic tasks | No gain | Barbadillo (2nd) |
| Smaller models (135M, 0.3B) / larger (1.5B, 7B) | Worse / too slow for 12 h | Barbadillo (2nd) |
| Picking the right attempt among candidates | Harder than filtering out wrong ones | PoohAI (5th) |
| Full attention among input tokens ("mask hack") | No gain, disabled | Nikola Hu (13th) |
| High public-eval accuracy without test-time training | 30 to 40% public eval, about 4 hidden | Nikola Hu (13th) |
| Recolouring preprocessing for icecuber | Helps some tasks, "ruins some tasks" | Lyrialtus (21st) |
| VLM object representation alone | 8 on the hidden set | ivan (61st) |
| Graph-based and neural-cellular-automata approaches | Under 1% | Lyrialtus (21st) |
| A separate test-time fine-tune per task at 8B | Slightly better, too slow for 12 h | the ARChitects |
| Flagship induction plus transduction on Kaggle | "Too expensive"; scaled-down version 19 | BARC (paper, 1st) |
| Freezing all but the task embedding during test-time training | "Did not work at all" | Puget (paper runner-up) |
| Full 2D attention with a distance bias | Worse than row plus column attention | Puget (paper runner-up) |
| A bigger DSL for neural-guided enumeration | 5.75 to 8.25 on evaluation, 0 to 1 hidden | Ouellette (paper runner-up) |

The pattern: making a frozen model smarter lost to letting it briefly specialise on the task in front of it.

## 13. Lessons that transfer

1. **When the test distribution is new by construction, train at test time.** 11 to 33 tasks in Barbadillo's ablation. It is [test-time compute](/blog/machine-learning/scaling-laws/test-time-compute-scaling) spent on gradients instead of samples.
2. **Exploit the task's symmetry group everywhere**, including scoring: rank candidates by stability across views (ARChitects; Barbadillo's AIRV).
3. **Fit the tokenizer to the domain.** One token per cell, 64 symbols (rank 1) or 19 (rank 13), makes grids dense and unambiguous.
4. **Enumerate, then rank, when the metric is exact match.** DFS above a cutoff found answers greedy decoding never reaches (ARChitects paper).
5. **Factor the search.** Solve geometry colour-blind, then search colours (alijs); induction and transduction solve different tasks, so ensemble them (BARC).
6. **Choosing the answer is harder than generating it.** The ARChitects' pool held the answer for 80 of 100 tasks; their best pick of two solved 72.5, a naive one 60.5.
7. **Adapt per task, by the cheapest handle.** Weights (MindsAI, ARChitects, Akyürek et al.), a 256-number latent (LPN) or a program population (Berman): every 2024 advance changed something per task before answering.
8. **If the hidden set is the leaderboard and order is fixed, the leaderboard leaks.** Decide your ethics before the deadline, and as a host, do not design it that way (PoohAI; discussion/515322).

### If you enter a competition like this

- Hold out real evaluation tasks; public-eval accuracy without test-time adaptation did not predict hidden scores (Nikola Hu).
- Budget the 12 hours per task first: test-time training steps, candidates and scoring passes must fit.
- Ensemble a symbolic solver's first attempt with your model's; the methods fail on different tasks.
- Keep a probe-free validation loop. The [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) posts attack the same tasks from the program side; ARC Prize 2026 gets its own post after it closes.

## References

**Competition**

- [ARC Prize 2024 competition page](https://www.kaggle.com/competitions/arc-prize-2024)
- [ARC Prize 2024 technical report (PDF)](https://arcprize.org/media/arc-prize-2024-technical-report.pdf)
- [ARC Prize 2024 results and paper awards (arcprize.org)](https://arcprize.org/competitions/2024/)
- [ARC Prize 2024 winners and technical report (arcprize.org blog)](https://arcprize.org/blog/arc-prize-2024-winners-technical-report)
- [ARC Prize 3-month update: Paper Award increase (arcprize.org blog)](https://arcprize.org/blog/3-month-update)

**Writeups by rank**

- 1st, the ARChitects: [solution paper](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf)
- 2nd, Guillermo Barbadillo: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/guillermo-barbadillo-2nd-place-solution-for-the-ar), [solution summary](https://ironbar.github.io/arc24/05_Solution_Summary/)
- 3rd, alijs: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/alijs-3rd-place-solution)
- 4th, William Wu: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution)
- 5th, PoohAI: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/poohai-5th-place-solution)
- 13th, Nikola Hu: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points), [discussion](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545747)
- 21st, Lyrialtus: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/lyrialtus-21st-place-a-short-report), [discussion](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550209)
- 34th, C R Suthikshn Kumar: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/c-r-suthikshn-kumar-arc-prize-2024-silver-medal-so)
- 61st, ivan: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/ivan-enhance-400k-barc-models-with-850k-vlm)
- 1,055th, Simon Ouellette: [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/simon-ouellette-code-submission-for-paper-award)
- Rank unknown, Choi Lee Hyeon: [forum paper post](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545606)
- Not ranked, MindsAI (55.5): [paper on GitHub](https://github.com/MohamedOsman1998/deep-learning-for-arc/blob/main/deep_learning_for_arc.pdf), [arXiv 2506.14276](https://arxiv.org/abs/2506.14276), [discussion/569971](https://www.kaggle.com/competitions/arc-prize-2024/discussion/569971)
- Competition threads: [515322](https://www.kaggle.com/competitions/arc-prize-2024/discussion/515322), [534826](https://www.kaggle.com/competitions/arc-prize-2024/discussion/534826), [550442](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550442), [545733](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545733), [542428](https://www.kaggle.com/competitions/arc-prize-2024/discussion/542428), [534854](https://www.kaggle.com/competitions/arc-prize-2024/discussion/534854)

**Code**

- 1st, the ARChitects: [GitHub repo](https://github.com/da-fr/arc-prize-2024), [re-run notebook](https://www.kaggle.com/code/gregkamradt/arc-prize-v8)
- 2nd, Guillermo Barbadillo: [GitHub repo](https://github.com/ironbar/arc24), [notebook](https://www.kaggle.com/code/ironbar/single-task-test-time-fine-tuning-for-arc24)
- 3rd, alijs: [notebook](https://www.kaggle.com/code/alijs1/arc-prize-2024-solution-3rd-place-score-40)
- 4th, William Wu: [notebook](https://www.kaggle.com/code/williamwu88/fork-of-small-sample-arc24-7d97ca)
- 5th, PoohAI: [notebook](https://www.kaggle.com/code/gromml/arc-prize-2024-poohai-solution)
- 13th, Nikola Hu: [GitHub repo](https://github.com/zoenguyenramirez/arc-prize-2024)
- 61st, ivan: [VLM-only notebook](https://www.kaggle.com/code/sorokin/barc-vlm-itlms), [ensemble notebook](https://www.kaggle.com/code/sorokin/arc-ensemble-v3)
- 1,055th, Simon Ouellette: [GridCoder model](https://www.kaggle.com/models/simonouellette/gridcoder-2024)
- Michael Hodel: [arc-dsl](https://github.com/michaelhodel/arc-dsl)
- Public baseline: [3-arc24 developed 2020 winning solutions](https://www.kaggle.com/code/mehrankazeminia/3-arc24-developed-2020-winning-solutions)

**Papers and other sources**

- [ARC Prize 2024: Technical Report, arXiv 2412.04604](https://arxiv.org/abs/2412.04604)
- [BARC, arXiv 2411.02272](https://arxiv.org/abs/2411.02272)
- [Test-Time Training, arXiv 2411.07279](https://arxiv.org/abs/2411.07279)
- [Towards Efficient Neurally-Guided Program Induction for ARC-AGI, arXiv 2411.17708](https://arxiv.org/abs/2411.17708) (paper runner-up)
- Paper awards: 1st [BARC, Combining Induction and Transduction for Abstract Reasoning](https://arxiv.org/abs/2411.02272); 2nd [The Surprising Effectiveness of Test-Time Training for Abstract Reasoning](https://arxiv.org/abs/2411.07279); 3rd [Searching Latent Program Spaces, arXiv 2411.08706](https://arxiv.org/abs/2411.08706) and its [award version](https://github.com/clement-bonnet/lpn/blob/7f86b1d11ea37ba173700dbac8604393eac6da37/paper.pdf)
- Paper runners-up: [The LLM ARChitect](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf); [Omni-ARC solution summary](https://ironbar.github.io/arc24/05_Solution_Summary/); [Mini-ARC, Paul Fletcher-Hill](https://www.paulfletcherhill.com/mini-arc.pdf); [A 2D nGPT Model For ARC Prize, Jean-François Puget](https://github.com/jfpuget/ARC-AGI-Challenge-2024/blob/main/arc.pdf); GridCoder (above)
- Ryan Greenblatt, [Getting 50% (SoTA) on ARC-AGI with GPT-4o](https://blog.redwoodresearch.org/p/getting-50-sota-on-arc-agi-with-gpt)
- Jeremy Berman, [How I got a record 53.6% on ARC-AGI](https://jeremyberman.substack.com/p/how-i-got-a-record-536-on-arc-agi)
- [ARC-AGI-Pub 2024 progress (arcprize.org blog)](https://arcprize.org/blog/2024-progress-arc-agi-pub)
