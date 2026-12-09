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
readTime: 75
---

> **TL;DR.** ARC Prize 2024 (June to November 2024, 1,427 teams) asked an offline Kaggle notebook to solve 100 hidden ARC-AGI-1 puzzles in 12 hours: look at two to five input/output grid pairs, infer the rule, and draw the exact output grid for a new input, with two attempts. **The ARChitects** won with 53.5% by taking Mistral-NeMo-Minitron-8B, shrinking its vocabulary to 77 single-character tokens so each grid cell is one token, pretraining on hundreds of thousands of synthetic tasks, then **fine-tuning a LoRA on the hidden tasks' own demonstrations at test time**, enumerating every answer above a probability cutoff and keeping the two that stayed most probable across eight rotated and flipped views of the task. Second and third tied at 40: a 0.5B model with the same test-time training idea, and a solver library with no ML at all, pruned against the leaderboard. **The lesson:** on genuinely new tasks, the model has to learn at inference time. A frozen model, however large, was not enough.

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
| 1 | the ARChitects | 53.5 | none | Minitron-8B, 77-token vocab, test-time LoRA, DFS, stability scoring | [paper](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf) |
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
- **3 of 10 built a custom grid vocabulary**: 77 tokens for rank 1, 19 for rank 13, an 11-entry patch embedding for rank 61.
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

A general tokenizer chops `0 0 8 8` into unpredictable pieces. The ARChitects cut the tokenizer and embeddings from over 120,000 entries to a few dozen, so every cell is exactly one token (see [task-specialised tokenizer design](/blog/machine-learning/large-language-model/task-specialized-tokenizer-design)). The paper says "64 or less tokens"; the released 53.5 model's [config](https://huggingface.co/da-fr/Mistral-NeMo-Minitron-8B-ARChitects-Full-bnb-4bit) has `vocab_size` 77 (73 printable characters, the newline and three specials). A 30 by 30 grid then costs 900 tokens plus row breaks, which is what makes 8,000 tokens enough for a whole task.

![One cell, one token: a 3 by 3 grid, an illustrative BPE split, and the ARChitects' one-character-per-token format](/imgs/blogs/kaggle-arc-prize-2024-solutions-28.webp)

The surgery is short. This is the core of the tokenizer cut in their [model_tools.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/model_tools.py#L150-L158) (Apache-2.0, Copyright 2024 Daniel Franzen and Jan Disselhoff):

```python
    # build mapping from old to new id
    mapping = {old: new for new, old in enumerate(sorted(keep_indices))}

    # update tokenizer info
    tok_json['model']['vocab'] = {k: mapping[v] for k, v in tok_json['model']['vocab'].items() if v in mapping}
    tok_json['model']['merges'] = []
    tok_json['added_tokens'] = [{**t, 'id': mapping[t['id']]} for t in tok_json['added_tokens'] if t['id'] in mapping]
    tok_json['added_tokens'] = sorted(tok_json['added_tokens'], key=lambda t: t['id'])
    get_or_map_special_tokens(tok_json.get('post_processor'), mapping)
```

Line by line: the first line renumbers the kept token IDs densely, 0 to 76. The vocab line drops every entry not kept. **`merges = []` is the line that matters**: with no BPE merge rules left, `008` can never fuse into one token, so cell boundaries and token boundaries coincide. The last three lines remap the special tokens. A companion function then copies only the kept rows of the input-embedding and LM-head matrices, so the pretrained embedding of the character `8` survives. The format around the grids, from [run_finetuning_Nemo-full.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/run_finetuning_Nemo-full.py#L44-L58): a 48-letter pre-prompt (A to Z and a to z without I, O, i, o) once per task, `I` before each input, `\n+/-=O` between input and output, newline plus EOS after each output. The paper found the pre-prompt letters "surprisingly" helpful as a learned computational buffer, and "could not clearly determine" whether the `+/-=` filler helped, yet it stayed in the shipped format.

### Data: replace the training set with generators

The 400 public training tasks are too few. They replaced them with **Re-ARC**, Michael Hodel's procedural generators that produce unlimited fresh examples of each training rule, then added 75% of the public evaluation set, ConceptARC, and **ARC-Heavy** (BARC's roughly 200k LLM-generated tasks, covered in section 10). The 53.5 submission used "Nemo-full", trained on 368k examples without ARC-Heavy; "Nemo-heavy", trained on 531,318 examples (257,600 Re-ARC, 51,200 public evaluation, 22,528 ConceptARC and 200,000 ARC-Heavy), scored 56.5 in a run that finished after the deadline.

The paper's Table 3 gives each model's mix as epochs times tasks:

| Model | Re-ARC | Public evaluation | ConceptARC | ARC-Heavy |
| --- | --- | --- | --- | --- |
| Llama-rearc (3B) | 368 x 400 | none | none | none |
| Llama-mix, Nemo-mix | 368 x 400 | 64 x 300 | 64 x 176 | none |
| Nemo-full (the 53.5 model) | 736 x 400 | 128 x 400 | 128 x 176 | none |
| Nemo-heavy (56.5, late) | 644 x 400 | 128 x 400 | 128 x 176 | 1 x 200k |

The Nemo-full arithmetic checks: ${736 \times 400 + 128 \times 400 + 128 \times 176 = 368{,}128}$, the "368k" in their timeline. (The repo's retraining script for Nemo-full uses 644 Re-ARC epochs, the Nemo-heavy figure; the paper's table is the internally consistent number.) Two things stand out. The "mix" models hold out 100 evaluation tasks, which is why every offline number in this section is on 100 tasks; Nemo-full trains on all 400, so it has no clean offline score at all. And Re-ARC dominates by volume: about 80% of Nemo-full's examples are procedurally generated variants of the 400 training rules.

Augmentation runs through every stage: the 8 symmetries of the square (the D8 group), colour permutations, and shuffled demonstration order. A rotated task is still a valid task with the rotated answer, so the model never sees the same sequence twice.

### Pretraining, then test-time training

Preliminary training used LoRA rank 256 on all layers including the input and output embeddings, learning rate 1e-4 (different for embeddings), 4-bit weights and gradient checkpointing via [unsloth's 4-bit path](/blog/machine-learning/open-source-library/unsloth-4bit-quantization-nf4), on one H100. The base was **Mistral-NeMo-Minitron-8B-Base**, chosen because it fit 16 GB with the context they needed.

On Kaggle, a **second LoRA of rank 64** is trained on the hidden tasks' demonstration pairs, augmented, time-boxed, with the loss computed on all outputs. This turns "a model that knows ARC" into "a model that has practised this task". A separate fine-tune per task helped slightly but cost too much runtime, so they trained on the test set's demonstrations jointly and split the test set across the two T4s, running the whole pipeline in parallel on each half. Each GPU then has 720 minutes for 50 tasks, about 14.4 minutes per task.

There is no leakage: the demonstrations are part of the task's input, and training on them is what a human does when studying examples ([LoRA debugging checklist](/blog/machine-learning/debugging-training/debugging-lora-and-peft)).

The paper's Table 4 lists both trainings side by side:

| Setting | Initial (local, H100) | Test-time (on Kaggle) |
| --- | --- | --- |
| Batch size x gradient accumulation | 4 x 2 | 2 x 2 |
| LoRA rank / alpha | 256 / 24 | 64 / 16 |
| Learning rate, LoRA / embeddings | 1e-4 / 1e-5 | 1e-4 / 1e-5 |
| Epochs | per data table | 32 |
| Schedule, warmup | cosine, 25% | cosine, 100 steps |
| Weight decay | off | 0.01 |
| Weights | 4-bit | 4-bit |
| Loss on the first output | no | yes |

"32 epochs" and the text's "4 epochs" are the same thing: the [submitted notebook](https://github.com/da-fr/arc-prize-2024/blob/main/kaggle_notebooks/arc-prize-2024_kaggle.ipynb) sets `train_epochs = 4` as a multiplier on 8 dihedral copies of each task. Here is the test-time LoRA in the repo's local reproduction, [run_evaluation_Llama-rearc_with_ttt.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/run_evaluation_Llama-rearc_with_ttt.py#L59-L80) (Apache-2.0):

```python
if retrain:
    # create lora model
    model = FastLanguageModel.get_peft_model(
        model=model,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj',
                        'embed_tokens', 'lm_head'],
        r=64,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing=True,
        random_state=42,
        use_rslora=True,
        loftq_config=None,
    )

    # augment data set and transform to list (eventually removing examples to stay below the max. token count)
    train_aug_opts = dict(tp=True, rt=True, perm=True, shfl_ex=True, seed=0)
    train_dataset_augment = arc_eval_set.remove_test_data().repeat(n=48, seed=0).augment(**train_aug_opts)
    train_dataset_as_list = train_dataset_augment.as_list(len_name='text', **fmt_opts)

    # run test-time training
    FastLanguageModel.for_training(model)
```

What each part does. `target_modules` puts the adapter on every attention and MLP projection **and on the embeddings and LM head**: a vocabulary of 77 single characters is cheap to adapt, and per-task colour statistics live there. `use_rslora=True` scales the update by $\alpha/\sqrt{r}$ instead of $\alpha/r$, which keeps rank 64 from damping its own learning rate. The data line is the whole idea in one expression: `remove_test_data()` keeps only the demonstration pairs (the test outputs are unknown anyway), `repeat(n=48)` makes 48 copies, and `augment(tp, rt, perm, shfl_ex)` gives each copy a random transpose, rotation, colour permutation and demonstration order. One adapter is trained on all tasks at once. The Kaggle notebook keeps the same LoRA with `n=4`, a 4,224-token training cap, and splits the shuffled test set in two halves with one adapter per T4. A per-task variant (`prime_on_single_task`) exists in the notebook and is switched off, which matches the paper's "discarded" note.

### Generation: enumerate, do not sample

Greedy decoding returns one answer; sampling returns noisy duplicates. With exact match you want **every answer plausible enough to rank**. The ARChitects wrote a depth-first search that enumerates every completion whose cumulative probability stays above a cutoff (their figure uses 5%), reusing the KV cache along each branch, and runs it on the original and augmented versions of each task. It scored better and ran faster than sampling.

The real implementation is 30 lines of recursion, [inference_tools.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/inference_tools.py#L49-L82) (Apache-2.0):

```python
def explore(model, logits, path, eos, max_new_tokens, max_score, pos, cache, score=0.0):
    first_token_logits, logits = logits[0], (logits[1:] if len(logits) > 1 else None)
    softmax = list(enumerate(-first_token_logits.detach().float().log_softmax(-1).cpu()))

    if len(path):  # follow precomputed path first
        softmax[0], softmax[path[0]], path = softmax[path[0]], softmax[0], path[1:]

    return_suffixes = []
    for i, s in softmax:  # loop over all possible tokens
        next_score = score + s.item()
        if next_score < max_score:  # check if still below the score limit, otherwise stop exploration
            if i == eos:  # candidate found, append to suffixes (tokens are aggregated on backward pass)
                suffixes = [([], next_score)]
            elif max_new_tokens > 1:  # check if still below token limit, otherwise stop exploration
                if logits is None:  # if not following the initial guess, calculate logits to pass to explore function
                    if pos < cache[0][0][0].shape[2]:  # cut back key-value-cache when backtracking
                        cache[0] = tuple(tuple(c[:, :, :pos] for c in l) for l in cache[0])
                    logits, cache[0] = model(
                        input_ids=torch.full((1, 1), i, device=model.device),
                        position_ids=torch.full((1, 1), pos, device=model.device),
                        past_key_values=cache[0],
                    )[:2]
                    logits = logits[0]  # unbatch
                # explore suffixes
                suffixes = explore(model, logits, path, eos, max_new_tokens-1, max_score, pos+1, cache, next_score)
            else: suffixes = []

            # update suffixes
            for suffix in suffixes:
                suffix[0].append(i)
            return_suffixes.extend(suffixes)

        logits = None
    return return_suffixes
```

Read it in four pieces. **Scores are negative log-probabilities**, so a running sum replaces a running product, and the cutoff is `max_score = -log(min_prob)`: a 10% cutoff is 2.30 nats. **The warm start** (`path`): before the search, one forward pass runs over the prompt plus the best answer found so far (from an earlier augmentation), which yields logits for every position at once; the swap on line 6 makes the loop try that answer's token first, so the first descent costs no extra forward passes. **The prune** is `if next_score < max_score`: a branch is abandoned the moment its accumulated cost passes the budget, and because the loop runs over all 77 tokens, every sibling below the cutoff is visited. **The KV-cache rewind** is the engineering trick: when the search backtracks to position `pos`, it slices every cached key and value tensor back to `pos` instead of copying the cache per branch, so memory stays at one sequence, unlike beam search, which holds one cache per beam. Unsloth had no dynamic cache, so they pruned it by hand. Suffixes are built on the way back up (`suffix[0].append(i)`), and the caller reverses them.

The cutoff is set to `min_prob=0.17` in the [submitted notebook](https://github.com/da-fr/arc-prize-2024/blob/main/kaggle_notebooks/arc-prize-2024_kaggle.ipynb), while the paper's Table 7 lists 14% for the 53.5 run: one of the two is a later edit, so read it as a 14 to 17% cutoff.

### Selection: the model as its own judge

Then each candidate is re-scored: transform the task and the candidate under the 8 augmentations, compute the model's probability of the transformed candidate in each view, and rank by the **product** of those probabilities (the sum of log-softmax). A true answer should stay probable from every perspective; an artefact of one view should not.

![Two candidates under eight views: the one that collapses on rotations loses on summed log-probability](/imgs/blogs/kaggle-arc-prize-2024-solutions-8.webp)

In the figure, Ay1 beats Ax1 on the original view (0.165 against 0.1375) but drops to 0.02 or 0.03 on several rotations; Ax1 never drops below 0.09. Summed log-probabilities flip the order. The paper's caption calls this "around 25%" better than the baseline; in points, its Table 6 goes from 60.5 to 72.5 for Nemo-mix (+12, about 20% relative) and 51.5 to 63.5 for Llama-mix, for 10 to 17 extra minutes per 100 tasks on an H100. The DFS log-probabilities can be reused in the score for a further small gain at no compute cost.

The selection code shows how. The repo's aggregators, [selection.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/selection.py#L18-L53), work on negative log-likelihoods (lower is better):

```python
def max_gen_prob(res):
    return min(res['scores_inf'].values())

def max_aug_prob(res):
    return min(res['scores_aug'].values())

def min_aug_prob(res):
    return max(res['scores_aug'].values())

def sum_aug_prob(res):
    scores = list(res['scores_aug'].values())
    return sum([-np.exp(-s) for s in scores])

def mul_aug_prob(res, base_log_prob=3):
    scores = list(res['scores_aug'].values())
    return sum([s - base_log_prob for s in scores])

def mul_all_prob(res, base_log_prob=3):
    scores = list(res['scores_aug'].values())
    scores.extend(res['scores_inf'].values())
    return sum([s - base_log_prob for s in scores])
```

Each function is one column of Table 6. `scores_inf` holds a candidate's cost under every augmentation that **generated** it; `scores_aug` its cost when re-scored under 8 fresh views (each a dihedral transform with a random colour permutation and demonstration shuffle, seeded from a hash of the task and the candidate so reruns agree). `max_aug_prob` trusts the best view, `min_aug_prob` the worst, `sum_aug_prob` adds raw probabilities, and `mul_aug_prob` adds NLLs, the product of probabilities, which is the paper's method. The quiet detail is `base_log_prob=3`: subtracting 3 nats from every term means each additional view in which a candidate appears with probability above $e^{-3}$, about 5%, **lowers** its total, so an answer that DFS found from many augmentations is rewarded rather than penalised for having more terms. `mul_all_prob` folds the generation scores in too, which is the "slight boost at no additional compute cost". The Kaggle notebook's `score_full_probmul_3` is the same rule in log-probability form.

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

![The ARChitects' Table 1 as a staircase: candidates over views is the largest step for both models](/imgs/blogs/kaggle-arc-prize-2024-solutions-26.webp)

Test-time training is worth 14.5 points for both models. Candidates from eight augmented views are worth another 17 to 20, the largest step, because a model wrong from one angle is often right from another. The last two stages add 15 points for the 8B model but only 8 for the 3B one: stability scoring needs probabilities calibrated enough to judge, and capacity buys that.

On Kaggle the test-time LoRA ran **4 epochs** (32 counting the dihedral copies) and took, by the authors' estimate, **about 5 hours 20 minutes** of the 12. Low DFS cutoffs scored best offline, but on Kaggle "higher cutoffs of up to 20%" were better and faster; the 53.5 run used **DFS at 14 to 17% on 16 views (8 dihedral transforms, each with two random colour permutations), with 8-view scoring**. Generation and scoring use different view counts; do not conflate them.

The sampling ablation (Table 5, 16 views; A = solved by the top 2, B = answer anywhere in the pool, runtime on one H100) shows the pattern on all three models:

| Sampling | Llama-rearc A / B / time | Llama-mix A / B / time | Nemo-mix A / B / time |
| --- | --- | --- | --- |
| Greedy | 51.00 / 60.00 / 10:51 | 51.5 / 65.5 / 2:36 | 59.0 / 75.0 / 3:49 |
| Stochastic | 50.50 / 59.50 / 10:58 | 50.5 / 65.5 / 2:39 | 58.5 / 72.0 / 3:55 |
| DFS 17% | 51.25 / 61.50 / 7:21 | 51.5 / 66.5 / 1:51 | 60.5 / 76.5 / 2:35 |
| DFS 10% | 51.00 / 63.50 / 9:54 | 51.5 / 73.0 / 2:34 | 60.5 / 80.0 / 3:40 |

(Llama-rearc is on all 400 evaluation tasks, the others on 100.) The A column barely moves; the B column does. DFS's value is recall, not precision: it widens the pool by up to 7.5 tasks and it is the fastest option at 17%, but that recall is worth nothing until a selector can use it, which is why the ablation in Table 1 counts DFS last, after augmentation scoring.

![The ARChitects' leaderboard history, 7 to 53.5 in ten weeks; the biggest jump is test-time retraining](/imgs/blogs/kaggle-arc-prize-2024-solutions-14.webp)

Their leaderboard history (Table 7) is an ablation on the hidden set itself:

| Date (2024) | Score | Change | Model | Train examples | Views | Sampling | Selection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 28 Aug | 7.0 | Inference only (normal and transpose) | Mistral-NeMo-12B | 26k | 2 | stochastic | none |
| 8 Sep | 20.0 | Test-time retraining | Mistral-NeMo-12B | 26k | 2 | stochastic | none |
| 4 Oct | 23.0 | Model switch, Re-ARC, similarity selection | Llama-3.2-3B | 74k | 4 | stochastic | similarity |
| 6 Oct | 30.0 | 16-fold inference | Llama-3.2-3B | 74k | 16 | greedy | similarity |
| 11 Oct | 37.0 | Scores from augmentations | Llama-3.2-3B | 74k | 16 | greedy | 4-view AugScore |
| 18 Oct | 41.0 | Longer pretraining | Llama-3.2-3B | 166k | 16 | stochastic | 4-view AugScore |
| 24 Oct | 44.0 | DFS inference | Llama-3.2-3B | 166k | 16 | DFS 10% | 4-view AugScore |
| 5 Nov | 47.0 | Model switch, ConceptARC | NeMo-Minitron-8B | 178k | 8 | DFS 17% | 8-view AugScore |
| 6 Nov | 48.5 | Longer pretraining, full evaluation set | Nemo-full | 368k | 8 | DFS 17% | 8-view AugScore |
| 9 Nov | **53.5** | 16-fold inference | Nemo-full | 368k | 16 | DFS 14% | 8-view AugScore |
| 10 Nov | 56.5 | ARC-Heavy in pretraining (after deadline) | Nemo-heavy | 531k | 16 | DFS 20% | 8-view AugScore |

Inference only, a 12B model scored 7; test-time retraining took it to 20 eleven days later, the largest jump of the competition (+13). The second largest are both "more views": 16-fold inference (+7 on 6 October, +5 on 9 November) and scoring with augmentations (+7). Model scale is the smallest lever: switching 3B to 8B came with ConceptARC and a sampling change and moved the board 3 points. Ten weeks, ten changes, one breakthrough, and every other large step is the "perspective" of the title.

### After the competition: the Product of Experts paper

In 2025 the same authors published "[Product of Experts with LLMs: Boosting Performance on ARC Is a Matter of Perspective](https://arxiv.org/abs/2505.07859)" (ICML 2025), which reruns the pipeline under cleaner conditions: pretraining on **Re-ARC only** (no evaluation tasks, to remove what they call conceptual leakage), all 400 evaluation tasks, an RTX 4090, and **per-task** test-time training (LoRA rank 32, 64 steps, batch 1; 51 seconds per task for the 8B model). None of these numbers are competition numbers; they are the better-controlled ablation the Kaggle deadline did not allow.

| Model (400 eval tasks) | Baseline | + TTT | + 16 views | + product-of-experts scoring | + DFS (9%) |
| --- | --- | --- | --- | --- | --- |
| Llama-3.2-3B | 14.9 | 40.9 | 52.9 | 59.5 | 61.4 |
| NeMo-Minitron-8B | 18.3 | 44.5 | 62.5 | 67.6 | 71.6 |

The ranking of components is unchanged: TTT (+26) and views (+18 on the 8B) carry most of it, scoring and DFS add 9 more. Their Table 3 then crosses every sampler with every aggregation rule on the 8B model:

![Post-competition sampler frontier: DFS at 9% matches beam search's top-2 accuracy in a quarter of the time](/imgs/blogs/kaggle-arc-prize-2024-solutions-27.webp)

| Sampler | Answer in pool | Candidates per task | Generation time | VRAM | Top-2, mean of probs | Top-2, product |
| --- | --- | --- | --- | --- | --- | --- |
| Greedy | 70.8 | 6.7 | 9:39 | 7.0 GB | 66.1 | 67.6 |
| Stochastic x4 | 77.3 | 17.6 | 39:47 | 7.0 GB | 67.1 | 70.8 |
| Beam search x4 | 79.0 | 34.7 | 37:36 | 14.0 GB | 65.0 | 71.6 |
| DFS 20% | 73.5 | 4.9 | 5:58 | 7.3 GB | 66.4 | 70.0 |
| DFS 9% | 76.0 | 9.3 | 9:32 | 7.3 GB | 66.6 | 71.6 |
| DFS 0.5% | 83.5 | 84.7 | 80:56 | 7.3 GB | 66.9 | 71.8 |

Two readings. First, **the product beats the mean on every row by 1.5 to 6.6 points**, and the gap grows with the pool: with 34.7 candidates per task, averaging lets confident junk through, while the product keeps vetoing it. Second, **DFS 9% finds fewer correct answers than stochastic x4 (76.0 against 77.3) yet selects better (71.6 against 70.8)**, because it returns about half as many false positives, in a quarter of the time. Going all the way to DFS 0.5% adds 7.5 points of recall and 0.2 points of accuracy for 8.5 times the runtime. The paper also proves the property the selection relies on: the KL divergence of the product ensemble from the true distribution equals the experts' mean KL plus $\log Z \le 0$, with equality only when all views agree. Disagreement between views is exactly what the product converts into lower scores.

### Assessment

**The real source of the gain** is not the 8B model. On the hidden set the 3B-to-8B switch was worth about 3 points; test-time training was worth 13 and "more perspectives" (16 views, augmentation scoring) about 19 across three submissions. Offline, the same split holds in both papers. The model's size mattered in one place only: augmentation scoring adds 11.5 points to the 8B model and 2 to the 3B one, because a product of probabilities is only a good judge if the probabilities are calibrated.

**Why it beat rank 2 by 13.5 points.** Barbadillo had the same test-time training and the same kind of augmentation voting. What he lacked was a **likelihood-based selector**: AIRV counts votes, so two views that agree on a wrong answer beat six scattered right ones, while the ARChitects asked the model how probable each finished candidate is under every view. Their Table 6 puts that gap at 12 points on the same pool, close to the leaderboard gap. The other difference is capacity, which is what makes that selector work.

**How fragile it is.** The hyperparameters do not look fragile: the follow-up reports that "varying training parameters only had marginal effects", and the DFS cutoff is good anywhere from 5% to 20%. What is fragile is the budget. 5 hours 20 minutes of the 12 went to training, the per-task variant that "increased the score slightly" did not fit, and the 56.5 run missed the deadline. The method is limited by compute per task, not by ideas.

**What transfers.** Three things, all outside ARC: score candidates by their likelihood under a symmetry group of the input, not by vote; enumerate everything above a probability floor when the metric is exact match; and shrink the vocabulary to the domain's alphabet before fine-tuning, deleting the merges. The product-of-experts paper applies the enumerate-then-score pair unchanged to Sudoku: 53% top-1 with an ARC-pretrained 3B model, against under 3% for frontier LLMs as they cite.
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

Without test-time training his model solved 32% of public evaluation, against 11 hidden tasks: that gap is how far the hidden tasks sit from the public ones. He calls his solution "an extension of the MindsAI approach"; Omni-ARC also won a paper runner-up prize (section 10). Two precisions from his [solution summary](https://ironbar.github.io/arc24/05_Solution_Summary/): the 40 is the **ensemble** (his model's first attempt plus the 2020 solution's first attempt), not the model alone, and his own abstract says "3rd place in the challenge" because MindsAI sat above him on the raw board; the prize rank is 2nd.

### Inside the Omni-ARC lab notebook

Barbadillo's [repository](https://github.com/ironbar/arc24) holds something no other 2024 team published: a dated journal of about fifty modelling iterations, 16 July to 6 November 2024, each with its hypothesis, numbers and conclusion ([rendered](https://ironbar.github.io/arc24/)). It is the closest thing to a full ablation study of test-time fine-tuning under a Kaggle budget.

![Omni-ARC leaderboard over 2024: 3 to 40, with the jumps from grid format, per-task TTFT, a bug fix and longer training](/imgs/blogs/kaggle-arc-prize-2024-solutions-29.webp)

**The leaderboard path.** Few-shot prompting was "very poor"; a fine-tuned Phi-3 reached 3 (29 July), Qwen2-0.5B 5, batched vLLM inference with voting 7. The first large step came from **representation**: writing each grid with a `grid shape: HxW` header and numbered rows took the single model to 10 and the ensemble to 25 (26 August). Per-task test-time fine-tuning took the ensemble to 28 three days later; Re-ARC took the single model from 11 to 16; problem augmentation from 14 to 19; a bug fix from 21 to 25 single and 33 to 35 ensemble; training the final models longer, 36 to **40** (25 September). Then six weeks of ideas moved nothing.

**How many adapters.** The first per-task experiment (Iteration 13, Qwen2-0.5B, 1,000 fine-tuning steps in total) split the 100 tasks into groups and trained one adapter per group:

| Groups (adapters) | Wall time | Accuracy | Pass@2 |
| --- | --- | --- | --- |
| 2 | 3h12 | 7.0% | 14.0% |
| 4 | 3h18 | 11.9% | 23.7% |
| 10 | 3h22 | 11.7% | 23.5% |
| 20 | 3h34 | 11.2% | 22.4% |
| 50 | 4h12 | 9.2% | 18.4% |
| 100 | 5h10 | 9.7% | 19.4% |

With a fixed step budget, more adapters means fewer steps each, so the curve peaks at 4 and falls. The final recipe fixed that by giving every task its own 320 steps, which a 0.5B model can afford. This table and the ARChitects' "shared adapter" choice are the same trade-off seen from two model sizes.

**Continue the trained LoRA or start fresh?** (Iteration 25, leaderboard scores):

| Test-time adapter | Learning rates tried | LB |
| --- | --- | --- |
| Continue the trained rank-128 LoRA | 2e-5 | **20** |
| New rank-1 LoRA | 5e-5, 1e-4, 2e-4 | 16, 17, 16 |
| New rank-32 LoRA | 2e-5, 4e-5, 8e-5 | 17, 18, 14 |
| New rank-128 LoRA | 1e-5, 2e-5, 4e-5 | 19, 18, 16 |

Nine fresh-adapter submissions, none reached 20; warmup did not rescue them (15), and OLoRA or PiSSA initialisation produced gradient explosions. The pretrained adapter already encodes how to read a grid; a fresh one spends its 300 steps relearning that.

**Data and augmentation.**

| Change (single model unless noted) | Before | After | Source |
| --- | --- | --- | --- |
| Add Re-ARC | 10 to 11 LB | 16 LB | Iterations 17, 23 |
| Problem augmentation (compose a task with a reversible transform, 50% of the time) | 14 LB | 19 LB | Iteration 21 |
| Train test samples into augmentation (bug fix) | 21 LB, 33 ensemble | 25 LB, 35 ensemble | Iteration 27 |
| Also learn to generate inputs (5k tasks) | vote@2 10.73% | 13.13% | Iteration 22 |
| Mix in BARC data at 50% | vote@2 23.6% | 23.9% | Iteration 48 |
| BARC data only (0% original) | vote@2 23.6% | 17.3% | Iteration 48 |
| Full fine-tune instead of LoRA (final models) | 40 LB | 37 LB | Iteration 31 |
| LoRA rank 32 instead of 64 or 128 | 40 LB | 37 LB | Iteration 31 |

The "omni" in Omni-ARC, learning the input distribution, is real but small (+2.4 points of offline vote@2). The large wins are all data diversity: Re-ARC, problem augmentation, and the bug that had silently kept test pairs out of augmentation. BARC's 400k tasks, which powered the ARChitects' late 56.5 run, did nothing here, plausibly because a 0.5B model has no spare capacity to absorb them.

**How many predictions.** Iteration 30 found the best vote@2 at anywhere from 24 to 64 predictions depending on training length, with "8 predictions is not enough, but maybe 32 is enough"; Iteration 50 measured pass@n rising roughly linearly in log(predictions) while voting rose with a much lower slope. He shipped 96. **The code** is in the repo but carries no open licence (`setup.py` says "All rights reserved"), so here is the voting rule as pseudocode rather than a quote ([voting.py](https://github.com/ironbar/arc24/blob/6fdb373b45e76937a56186b48ff497bae0ea6738/scripts/voting.py#L65-L82)):

```python
# Paraphrase of Omni-ARC's vote (not a quote; the repo is "All rights reserved").
def vote(predictions):                  # 96 grids, already mapped back to the original frame
    groups = group_identical_grids(predictions, drop_unparsable=True)
    # rank by (number of votes, mean per-token log-prob); the log-prob only breaks ties
    ranked = sorted(groups, key=lambda g: (len(g.members), mean(g.token_logprobs)), reverse=True)
    return [g.grid for g in ranked[:2]]  # attempt 1 and attempt 2
```

The prompts come from 8 dihedral transforms times 12 random colour maps each (96 / 8), with the background colour kept fixed 90% of the time; the held-out pair for leave-one-out is re-drawn at every training step by pooling train and test pairs and re-splitting. That per-step re-draw is why his test-time data never runs out on a three-demonstration task.

**Assessment.** The gain is test-time fine-tuning (11 to 33 hidden tasks) on top of a carefully chosen representation (single model 7 to 10 from the grid format, ensemble 7 to 25 when combined with the 2020 solver). Everything else was worth 2 to 5 points each. The ensemble with the 2020 solver is not a garnish: at Iteration 27 it was worth 10 points (25 single, 35 ensemble), because a DSL search and a 0.5B transducer fail on different tasks. Where he lost to the ARChitects is selection: his verifier and selector beat voting offline (top-2 81.0 against 70.0) and did nothing on the board, and his journal's hypothesis is that test-time-fine-tuned models produce a different prediction distribution than the frozen models the selector was trained on. Transferability is the highest of any 2024 entry, because the journal records the failures with numbers: anyone repeating test-time fine-tuning on a small model can start from his tables.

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

**What the real notebook contains.** His [notebook](https://www.kaggle.com/code/alijs1/arc-prize-2024-solution-3rd-place-score-40) is the only source (his [forum post](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550328) just links it; winners had to open-source under an OSI licence, default MIT-0). His part is **14 hand-written solvers** dispatched by number, with names that read like a list of ARC task families: `solveColoredMirror`, `solveBicolorMaze`, `solveFixObjsSymetry`, `solveShooting`, `solveDrawBordersAroundShapes`, `solveColorFlow`, `solveRepeatingPattern`, `solveSymetry` and six more. The IDs run `[1, 4, 7, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 21]`; the gaps are consistent with the pruning he describes. The search loop:

```python
for task_id, task_data in data.items():
    algo_solved = None
    for train_nr, train_task in enumerate(task_data["train"]):
        train_solution = np.asarray(train_task["output"])
            
        for algo in [1, 4, 7, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 21]: 
            try:
                dbg(f" - trying algo {algo} for task {task_id}_{train_nr}")
                train_res = solveWithAlgo(train_task, algo, task_data)
                for one in train_res:
                    if train_solution.shape == one.shape and np.all(one == train_solution):
                        algo_solved = algo
                        print(f" - algo {algo} got CORRECT solution for train task {task_id}_{train_nr}: {one}")
                        break
                    else:
                        dbg(f" - algo {algo} got incorrect solution for train task {task_id}_{train_nr}: {one}")
                if algo_solved:
                    break
            except Exception as ex:
                dbg(f" - algo {algo} failed for train task {task_id}_{train_nr}: {ex}")
        if algo_solved:
            break  # one solution is enough to try
```

The acceptance rule is the surprise. The loop walks demonstrations in order and, for each, tries all 14 solvers; **the first solver that reproduces any single demonstration exactly wins the task**, and the outer `break` stops checking the other demonstrations. Nothing verifies the chosen solver on the remaining pairs. Each solver returns three candidates and the first two are submitted. On a general benchmark that rule would produce many false positives; here it is safe only because every solver had been tuned on the leaderboard to fire on specific hidden tasks, so an accidental match costs nothing that the board had not already shown. The `try/except` around every call is the other tell: solvers are expected to crash on tasks they were not written for.

A representative solver shows the rotation trick several of them share:

```python
def solveSymetry(xin, xout=None, info={}):
    # Solve tasks where symetry should be restored in all directions
    
    xxres = np.copy(xin)
    for i in range(4):
        xxin = np.rot90(np.copy(xin), i)
        xxout = np.rot90(np.copy(xout), i) if xout is not None else None
        try:
            xres = solveSymetry4(np.copy(xxin), xxout, info)
            if xres is not None:
                xres = np.rot90(xres, 4-i)
                xxres = np.where(xxres == xin, xres, xxres)
        except:
            pass
    return [xxres, xxres, xxres]
```

`solveSymetry4` only knows how to restore symmetry in one orientation. The wrapper rotates the input by 0, 90, 180 and 270 degrees, solves, rotates back, and **merges only the cells that pass changed** (`np.where(xxres == xin, xres, xxres)`), so four one-directional repairs compose into one all-directional repair. It is test-time augmentation written by hand: the same "view the task from several orientations" idea the ARChitects learned, implemented as a loop. The merge order of the final file is also explicit: the public notebook's answers are the base, icecuber fills empty slots, and his own answers **overwrite** both attempts wherever his solver fired.

**Assessment.** The real source of the 14 points is a human doing program synthesis against the hidden set: the person, not the code, was the search procedure, and the leaderboard was his verifier. The binary-mask-first factoring is the transferable part, and the rotate-solve-rotate-back wrapper is a cheap trick worth stealing for any grid problem. As a method for new tasks it is the most fragile in the top 5: no per-solver contributions were published, and the author himself expects it not to transfer.

The ARC technical report credits this as the best single-submission brute-force or DSL score, 40%. But fourteen points were bought partly with leaderboard feedback on the very tasks being scored: legal as written, and one reason the 2025 edition split its leaderboard (see the [ARC Prize 2025 post](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)).

## 8. Ranks 4 and 5, rank 13, and every other writeup

### 4th: William Wu (37.00), a classical ensemble with a privileged member

**What he did.** William Wu's [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution) lists his components "roughly in order of importance": DSL search over a directed acyclic graph of transformations, decision trees, CNNs, then augmentation and preprocessing (diagonal flips, colour switching, symmetry). There is no LLM anywhere. The solvers are adapted from the 2020 winners (icecuber, golubev, szabo7zoltan, ilialar, mehrankazeminia, somayyehgholami) plus Hodel's [arc-dsl](https://github.com/michaelhodel/arc-dsl).

**How the ensemble decides.** Three rules: a majority vote across models; custom logic, chiefly that icecuber's answers are "manually prioritised and exempt from majority vote"; and "probabilistic trials", where the chance of including a model is roughly proportional to how many new problems it solves.

![Illustrative ensemble for one task: icecuber's grid takes attempt 1 unvoted, three other solvers vote for attempt 2](/imgs/blogs/kaggle-arc-prize-2024-solutions-11.webp)

**Why it worked here.** Icecuber's search is the most precise member: when it finds a program consistent with every demonstration, it is usually right, so letting a noisier vote overrule it would lose tasks. The vote then fills the second attempt, where a wrong answer costs nothing. **What it bought:** he credits the gain over 2020 mostly to the bigger box, 30 GB of RAM and 12 hours instead of 9, which allowed deeper search, longer training and more ensemble members ([notebook](https://www.kaggle.com/code/williamwu88/fork-of-small-sample-arc24-7d97ca)). He was 7th at the deadline and 4th after withdrawals, and his own conclusion is that the test-time-training approaches above him are the state of the art.

**What the notebook actually does.** The members are the 26-notebook's solvers (several small solvers, a scikit-learn decision tree, a symmetry repairer, a colour counter), icecuber with three attempts, "arc0813" (the 2020 second-place solution, code-named `genetic` in his variables) with two, and Hodel's DSL with one. Icecuber's time limit is rewritten from 9 hours to 4 and its memory cap raised to 30,000 MB; the deeper-search edits (depth 5, keep 6 candidates) are present but commented out. The vote gives each solver's first answer double weight:

```python
def prn_plus(prn, answer):
    
    for j in range(len(answer)):
        prn = prn + [answer[j]]  
        
        if (j == 0):
            prn = prn + [answer[j]]
            
    return prn
```

Then the "custom logic" and "probabilistic trials" of the writeup, from cell 48 (elided where marked):

```python
            if (sub_solver[t][i]['attempt_1'] != [[0, 0], [0, 0]]):     
                if (sub_icecube[t][i]['attempt_1'] != [[0, 0], [0, 0]]):
                    
                    if (sub_solver[t][i]['attempt_1'] != sub_icecube[t][i]['attempt_1']):
                        sub_solver[t][i]['attempt_2'] =  sub_icecube[t][i]['attempt_1']
                        #replace_prn2 = False
                        replace_icecube3 = False
                        replace_genetic = False
                        replace_genetic2 = False
                        replace_genetic3 = False
            ...
            ### icecuber3
            rand3 = random.random()
            if (0/27<=rand3<=3/27) or (9/27<=rand3<=12/27) or (15/27<=rand3<=18/27):
                if replace_icecube3 == True:
                    if (sub_icecube[t][i]['attempt_3']  != [[0, 0], [0, 0]]):
                        sub_solver[t][i]['attempt_2'] =  sub_icecube[t][i]['attempt_3']
                        replace_genetic = False
                        replace_genetic2 = False
                        replace_genetic3 = False

            ### genetic is a code name for arc0813
            if (0/27<=rand3<9/27) or (18/27<=rand3<27/27):
                if replace_genetic == True:
```

Read it slot by slot. Attempt 1 is the vote winner among the 26-notebook solvers. If icecuber's first answer disagrees, it **takes attempt 2** and every later replacement is switched off: that is "exempt from majority vote" in code. Otherwise attempt 2 goes to the third vote candidate if there is one, and failing that to a lottery: one uniform draw `rand3` in 27ths routes the slot to icecuber's third answer (bands covering 9/27), arc0813's first (bands covering 18/27, overlapping, with the earlier winner blocking the later ones), arc0813's second, or Hodel's DSL. The writeup says the probabilities are roughly proportional to how many new problems each model solves; the code records only the hand-set bands, not how they were derived. With the seed fixed (`random.seed(88)`), the lottery is deterministic per run, so in effect it is a hand-tuned routing table for the second attempt.

**Assessment.** The ensemble is sound engineering for a two-attempt metric: protect the most precise member, spend the free slot on diversity. But the source of the 11 points above the 26 floor is not separable from the published material, because no per-member scores exist; the bigger box (12 hours, 30 GB) and arc0813, which PoohAI independently found to be the strongest non-public 2020 solver, are the likely carriers. Transferable lesson: in a top-k metric, give each slot a different job.

### 5th: PoohAI (37.00), filters and a leaking leaderboard

**What they did.** PoohAI's four-member team describes [three ideas](https://www.kaggle.com/competitions/arc-prize-2024/writeups/poohai-5th-place-solution): ensemble different solvers, apply post-processing filters, and brute force against the leaderboard.

**The filters.** Each solver has habitual mistakes. Their genetic-algorithm solver "tends to produce redundant vertical or horizontal lines", and other members output the wrong shape. A filter that deletes candidates with those signatures frees an attempt slot for something better. Their summary line is the most transferable sentence in the competition: "Selecting the right attempt is difficult, while removing wrong attempts is easier."

**The probe.** Tasks run in the same ID-sorted order every time, and the board is the hidden set. So, they write, "no more than 100 submissions" identify which 26 tasks the public notebook solves. Then each new algorithm is tried on the other 74; if the score rises, binary search locates the newly solved task, and every other task is left to the strongest algorithm.

![Leaderboard probing: 100 tasks in fixed order, binary search locates a new solve in at most 7 submissions](/imgs/blogs/kaggle-arc-prize-2024-solutions-12.webp)

**Why it worked here, and what it cost.** Halving 100 tasks needs at most $\lceil \log_2 100 \rceil = 7$ submissions per located solve, a bit over two days at three a day. That turns the leaderboard into a per-task oracle: the ensemble can route each hidden task to the one solver known to get it. **What it bought:** 37 on a solver set whose public base was 26, a score that cannot transfer to new tasks, which is why Barbadillo called it "totally against the spirit of the competition" and why the [2025 edition](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) split its board.

**The slide deck and the code.** arcprize.org links a 22-slide [deck](https://drive.google.com/file/d/1kTom9M54LVfLbPDQHpGgfUs3y1IYIpy2/view) titled "8th place solution", their rank before the withdrawals, and the filters live in a utility notebook, [arc-utils](https://www.kaggle.com/code/gromml/arc-utils). The deck adds the costs of probing: confirming that a new algorithm solves at least one of the 74 unsolved tasks "takes 10-20 submissions", and locating it takes "~6" more by binary search. The ensemble members are the public 26 notebook with icecuber, the 2020 **second-place** solution ("0813"), the 2020 tenth-place genetic algorithm, and the decision-tree part of the 2020 eighth-place solution. And the probe's result is hard-coded in the [solution notebook](https://www.kaggle.com/code/gromml/arc-prize-2024-poohai-solution): by sorted task index, **29 tasks route to the baseline** (the notebook notes 29, not 26, "because some correct answers could be in attempt_3 or in attempt_4"), 2 to the genetic algorithm, 1 to the decision tree, and the other 68 to the 0813 solver. Slide 16: "The strongest algorithm not included in the public notebook was the algorithm of the 2nd place solution in ARC 2020."

The shipped filter is a chain of cheap invariant checks:

```python
def check_is_attempt_ok(task_train, test_input, test_output, complex_filters=True):
    """Search for possible mistakes in test output."""
    _validate_task_train(task_train)
    _validate_grid(test_input)
    _validate_grid(test_output)
    assert complex_filters in [True, False]

    if test_output is None:
        return False

    if test_output == [] or test_output == [[]]:
        return False
    if test_output == [0] or test_output == [[0]]:
        return False
    if test_output == [[0, 0], [0, 0]]:
        return False
    if test_input == test_output:
        return False

    if not complex_filters:
        return True

    if not check_is_shape_ok(task_train, test_input, test_output):
        return False

    if not check_is_palette_ok(task_train, test_input, test_output):
        return False

    if not check_is_sub_grid_ok(task_train, test_input, test_output):
        return False

    return True
```

The first block rejects placeholders and the commonest silent failure, **an output identical to the input**. The three complex checks each encode an invariant mined from the demonstrations: **shape** (if every demonstration keeps a constant output shape, or output shape equals input shape, with at least three pairs, the test output must too), **palette** (no colour that appears nowhere in the task), and **sub-grid** (if every demonstration's output is a crop of its input, so must the test's be). A colour-count invariant sits inside the palette family. Candidates from all solvers are interleaved round-robin by attempt index (A1, B1, C1, A2, ...), filtered, and the first two survivors are submitted. One gap between writeup and code: the "redundant lines" filter for the genetic algorithm does not appear as a named function in arc-utils, so it was either folded into the routing or dropped.

**Assessment.** The filters are the reusable idea and they are cheap: a few dozen lines that never need to know the rule, only what every demonstration has in common. The 11 points above the floor, though, came from routing tasks to solvers by leaderboard probe, a gain that is zero on any unseen set. The two parts deserve opposite grades.

### Ranks 6 to 12: no writeup

Seven teams, including a deleted account at 6th and the company team Giotto.ai at 11th, published nothing in the forum, the writeups tab or on arcprize.org. Their methods are unknown.

### 13th: Nikola Hu (30.00), a transformer trained from scratch

**What he did.** The only from-scratch model in the top 20: a 162M-parameter decoder, 18 layers, 4 heads, built in the final month on 3x RTX 4090, trained on Re-ARC and BARC data with the loss on output tokens only ([writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points), [code](https://github.com/zoenguyenramirez/arc-prize-2024)). The vocabulary has 19 tokens: 10 colours and 9 structural markers (the writeup names eight of the markers; the ninth label in the figure below is ours).

![One grid cell becomes one token with row, column, topology and grid-index embeddings; 19-token vocabulary](/imgs/blogs/kaggle-arc-prize-2024-solutions-13.webp)

**Why the encoding matters.** A 1D position says "token 147"; it does not say "row 4, column 9 of the second output grid". His custom positional encoding gives each token exactly those coordinates, from learned tables, scaled and concatenated, and he reports it beat standard 1D encoding. Test-time training ("active inference", adopted from a public MindsAI interview) was the "game-changer" when he was stuck at 4 points, and he arrived independently at AIRV-style reverse augmentation. **What it bought:** 31 in his writeup, 30 on the board, as an ensemble with the public notebook, split unstated. A month-old model from scratch reaching that level hints that the grid representation, not pretrained knowledge, did much of the work.

**The encoding in code.** Each token is a 5-tuple `[value, row, col, chart_id, grid_index]`, where `chart_id` labels 8-connected same-colour regions, sorted by size and graph-coloured so neighbours differ. From [transformer_helper.py](https://github.com/zoenguyenramirez/arc-prize-2024/blob/30079313203e047a90b33e4eb05bcf578561fa06/submission_folder/input/transformer/src/utils/transformer_helper.py#L78-L98) (the README states MIT):

```python
def combine_encoding(x: torch.Tensor, batch_size: int, use_grid_encoder: bool, seq_length: int, max_grid_size: int, grid_scale: torch.Tensor, grid_encoding: torch.Tensor, positional_encoding: torch.Tensor):
    # The optimized grid encoding
    if use_grid_encoder:
        # -1 will access the last element so, it is OK
        # Assert that all values are within the expected range
        assert torch.all((x[:, :, 1:] >= -1) & (x[:, :, 1:] < max_grid_size)), "Indices out of range"

        row_encodings = grid_encoding[:, x[:, :, 1], :]
        col_encodings = grid_encoding[:, x[:, :, 2], :]
        top_encodings = grid_encoding[:, x[:, :, 3], :]
        sample_encoding = grid_encoding[:, x[:, :, 4], :]
        grid_encodings = torch.cat([
            row_encodings * grid_scale[0],
            col_encodings * grid_scale[1],
            top_encodings * grid_scale[2],
            sample_encoding
        ], dim=-1)  # (N, seq_length, embed_size // 2)

        return grid_encodings.squeeze(0)

    return positional_encoding[:, :seq_length, :]
```

One sinusoidal table of 64 rows by a quarter of the embedding width serves all four coordinates: row, column, region ("topology") and which grid of the task the token belongs to. The four lookups are concatenated, so each coordinate owns a quarter of the embedding (the `embed_size // 2` comment is stale). Row, column and region are multiplied by learnable scales that the model file initialises at 2.4002, 2.6549 and 1.2614 ("previously tuned"), and the result is added to the token embedding. Structural tokens get coordinate -1, which indexes the table's last row: a cheap "not a cell" position. The effect a 1D encoding cannot express: two cells in the same column share a quarter of their position code whatever the grid width, and two cells of the same object share another quarter.

**Test-time loop and ensemble.** Per test input the whole model is fine-tuned (Adam, learning rate 1e-5 cosine to 1e-8, up to 16 epochs, stopping early below a training loss of 0.01 or at the time budget). After every epoch it decodes up to 19 augmented views (rotation, vertical flip, colour permutation with 0 fixed), maps each prediction back and adds a vote weighted by $e^{-\text{train loss}}$, so later, better-fitted epochs count more. The final [ensemble.py](https://github.com/zoenguyenramirez/arc-prize-2024/blob/30079313203e047a90b33e4eb05bcf578561fa06/submission_folder/working/ensemble.py) runs the transformer, the 26-notebook port and icecuber in parallel and scores each candidate as weight times $(1/8)^{\text{rank}}$, with hard-coded weights 0.3, 0.22 and 0.18. The only published score progression is the one already given, about 4 without active inference and 31 (30 on the final board) with it and the ensemble; no split between the parts exists.

**Assessment.** The positional encoding is the transferable idea, and Mini-ARC and Puget's 2D nGPT (section 10) reached similar 2D designs independently. The test-time loop's loss-weighted vote is a neat way to use every epoch as an ensemble member. What cannot be assessed is the share each part carried: the jump from 4 is credited to active inference, but the 30 includes a 26-task classical floor, so the transformer's own contribution on the hidden set may be only a handful of tasks.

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

The team published in 2025, "[Don't throw the baby out with the bathwater: How and why deep learning for ARC](https://arxiv.org/abs/2506.14276)" ([PDF](https://github.com/MohamedOsman1998/deep-learning-for-arc/blob/main/deep_learning_for_arc.pdf), flagged in [discussion/569971](https://www.kaggle.com/competitions/arc-prize-2024/discussion/569971)): a LongT5 encoder-decoder, full-parameter **test-time fine-tuning** that holds out one demonstration as a fresh test under colour, symmetry and order augmentations, then **AIRV** plus a beam search pruned by cumulative probability. The paper's ablation, measured in a 2-hour single-P100 setting that matches the ARCathon rules rather than the 2024 Kaggle box:

| Model | Zero-shot | AIRV only | Test-time fine-tune + AIRV |
| --- | --- | --- | --- |
| Base LongT5, fully trained | 5 | 13 | 39 |
| Small LongT5, about 10% of the training data | 0 | 5 | 12 |
| Large LongT5, about 10% of the training data | 10 | 18 | 26 |

![MindsAI's ablation: AIRV multiplies a zero-shot model, test-time fine-tuning multiplies again; full pretraining beats size](/imgs/blogs/kaggle-arc-prize-2024-solutions-32.webp)

The paper's headline ratios are read off the base row and are consistent with it: "up to 260%" is 13/5, and "a further 300%" is 39/13. (An earlier version of this post called them inconsistent; they are not.) The interesting row comparison is base against Large: the larger model wins zero-shot (10 against 5) and with AIRV (18 against 13), but **the smaller, fully pretrained model wins once test-time fine-tuning is on (39 against 26)**. Their reading: ARC priors "sediment" into early layers during long pretraining and leave the later ones free to learn the task at test time. The same paper explains two design choices the open teams did not copy: an **encoder-decoder** (non-causal attention over the whole task, which they found "substantially better" than similar-size decoder-only models, without being able to say whether the mask or the architecture did it), and **full-parameter** test-time fine-tuning rather than LoRA, "primarily due to simplicity and reliability". It gives no learning rate or step count for the fine-tune. The abstract claims 58% on the private set for a later, more optimised version; the official report's 55.5 is the competition number. The pretraining mix is unusually broad: NLP instruction sets, arXiv maths and code instruction data, multimodal reasoning sets, Re-ARC, ConceptARC, cellular automata, a 100-operation string-manipulation grammar and DSL generators, streamed in chunks of about 500,000 examples on Google TPU Research Cloud; code data helped ARC "more" than NLP data, with no number given.

**Assessment.** MindsAI's contribution is the paradigm; everything the open teams did in 2024 is a variation on its two mechanisms. The ablation also contains the most counter-intuitive result of the year, more pretraining beating more parameters under test-time training, but it rests on three cells measured on 100 tasks in one setting, so treat it as a hypothesis. Because the 2024 code was never released, the gap between their 55.5 and the ARChitects' 53.5 cannot be attributed to anything specific. The open teams did not invent test-time training; they made it reproducible.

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

**What it bought.** 38.00 induction, 43.00 transduction, **56.75 ensemble** on the 400 public evaluation tasks. The full ablation, Table 2 of the paper (two attempts, 400 public evaluation tasks):

| System | ARC-Heavy (200k) | ARC-Potpourri (400k) |
| --- | --- | --- |
| Induction, majority vote over programs that fit | 30.50 (10k samples) | 38.00 (20k samples) |
| Transduction, no TTT | 19.25 | 29.125 (35.25 with reranking) |
| Transduction with TTT | 29.75 | 39.25 (43.00 with reranking) |
| Ensemble, no TTT | 37.50 | n/a |
| Ensemble with TTT | 43.25 | **56.75** (with reranking) |

Three readings. Test-time training is worth about 10 points to transduction on both datasets (19.25 to 29.75, 29.125 to 39.25), the same order as every Kaggle team measured. Reranking across augmentations adds another 4 to 6, the ARChitects' lesson found independently. And the ensemble adds 13.75 over the better single paradigm on Potpourri, the largest single effect in the table, because induction runs first and transduction only answers when no program fits all demonstrations. The flagship was "too expensive to run" on Kaggle; a scaled-down version (no test-time training, beam 3, and a program budget the paper gives as 336 in the text and 384 in the table) scored **19** on the hidden set: 18 from transduction alone and only 4 from induction. Induction needs thousands of samples per task; Kaggle's 12 hours gave it hundreds.

The data engine is the other half of the prize. Each seed in the [BARC repo](https://github.com/xu3kev/BARC/blob/a7b51a6b1ff969da3a78a71c533b6d79a93966e7/seeds/1cf80156.py#L1-L30) (Apache-2.0 per its GitHub metadata) is a small Python file; this one is the cropping task shown in the paper's Figure 3:

```python
from common import *

import numpy as np
from typing import *

# concepts:
# cropping

# description:
# In the input you will see a single colored shape, around 4x6 in size, floating in a 12x12 grid of black.
# To make the output, crop the background out of the image - so the output grid has the same dimensions as the shape.

def main(input_grid):
    return crop(input_grid, background=Color.BLACK)

def generate_input():
    # create a roughly 12x12 input grid
    n = np.random.randint(10, 15)
    m = np.random.randint(10, 15)
    grid = np.full((n, m), Color.BLACK, dtype=int)

    # create a small random sprite with shape (2-7)x(2-7)
    w = np.random.randint(2, 8)
    h = np.random.randint(2, 8)
    sprite = random_sprite(w, h, color_palette=[np.random.choice(Color.NOT_BLACK)])

    # blit the spite onto a random location on the grid
    x, y = random_free_location_for_sprite(grid, sprite)
    blit_sprite(grid, sprite, x, y)
    return grid
```

Every seed has the same three parts. The `concepts` and `description` comments are what the LLM remixes when inventing a new puzzle and what retrieval matches on when writing its code. `main` is the transformation, here one call to the shared library's `crop`. `generate_input` is an unlimited sampler of valid inputs: a 10 to 14 cell canvas, one random single-colour sprite of 2 to 7 cells per side, placed where it fits. Running `main(generate_input())` as often as needed gives the demonstration pairs; this is how about 160 seeds become 400k tasks, and why the inputs are always valid (the paper notes an LLM writing grids directly "could not generate complex, precisely-correct inputs"). The induction model is trained to write files like this; the transduction model sees only the grids. Table 1 of the paper measures generator quality: with 100k problems, GPT-4 descriptions plus GPT-4o-mini code reach 26.50 ensemble against 19.50 for GPT-4o-mini alone, and the gain is mostly on induction (18.78 against 11.07).

**Assessment.** The source of the gain is complementarity, not either model: neither paradigm passes 43, the ensemble reaches 56.75. The data engine transfers broadly (any domain where you can write a generator and a transform), but its cost profile does not suit a 12-hour box, as the 19 on Kaggle shows, and the paper's own scaling figure shows performance saturating in the number of human-written seeds while still rising in the number of generated tasks. **Why it won:** the cleanest evidence that the two paradigms solve different tasks, plus a dataset. **Link to the scored track:** ARC-Heavy is the one change in the ARChitects' 56.5 after-deadline run; Nikola Hu and ivan built on BARC data; Barbadillo saw no gain from it.

### 2nd prize: the surprising effectiveness of test-time training

**What and how.** Akyürek et al., "[The Surprising Effectiveness of Test-Time Training for Abstract Reasoning](https://arxiv.org/abs/2411.07279)", turned the folklore into a controlled study: the section 9 recipe with one LoRA per task (rank 128, alpha 16), a loss that includes demonstration outputs ("modest but consistent gain"), and hierarchical voting; about 12 hours on one A100 for 100 tasks.

![Test-time training ladder on public evaluation: 18.3 to 47.125 to 61.875, above the 60.2 human average](/imgs/blogs/kaggle-arc-prize-2024-solutions-20.webp)

**What it bought.** A fine-tuned 8B model goes from 18.3 to **47.125** on public evaluation; on BARC's model 53.0; with BARC's program synthesizer 58.5; the full ensemble **61.875**, above the 60.2 average human score they cite (47.5 semi-private on ARC-AGI-Pub). The abstract's "up to 6x" is a 1B model on an 80-task subset, 5% to 29%. On BIG-Bench Hard it gave 57.8 against 50.5 for in-context learning. **Why it won:** the ablations nobody on Kaggle had time to run. **Link:** it is Barbadillo's recipe at 8B, and its 7-task cost of a shared adapter is what the ARChitects paid for runtime.

Two precisions on the headline numbers. The 53.0 is their test-time pipeline applied to **BARC's** fine-tuned 8B transduction model; on their own fine-tuned Llama-3 8B the figure is 47.1. And the first arXiv version's "39.3% to 47.1%" sentence contradicts its own table, where the no-TTT row is 18.3; the second version (retitled "...for Few-Shot Learning") corrects it to 18.3 to 47.1.

The ablations run on an 80-task development subset (20 each of easy, medium, hard and expert), with a 1B model as the default, counted in tasks solved:

![TTT paper ablations on 80 tasks: augmentations matter most; hierarchical voting beats every single transform](/imgs/blogs/kaggle-arc-prize-2024-solutions-30.webp)

| Training-side change (1B, of 80) | Solved | Change |
| --- | --- | --- |
| Full method (per-task LoRA, leave-one-out, augmentations, demonstration loss) | 29 | baseline |
| No demonstration loss (test output only) | 26 | -3 |
| QLoRA instead of LoRA | 26 | -3 |
| One shared LoRA for all tasks | 22 | -7 |
| Plain input/output pairs, no in-context demonstrations | 18 | -11 |
| No augmentations (leave-one-out only) | 13 | -16 |
| No test-time training | 5 | -24 |

| Inference-side variant (same model) | Solved |
| --- | --- |
| Hierarchical voting (top 3 per transform, then top 2 overall) | 29 |
| Flattened voting (one pool) | 27 |
| Rotate only / identity only / flip only / transpose only | 23 / 22 / 21 / 18 |
| Oracle: the answer anywhere among the candidates | 32 |

Where the gain lives: **augmentations of the test-time data carry more than half of TTT's effect** (29 against 13), the in-context format another 11 tasks, per-task adapters 7. On the inference side, any single transform loses 6 to 11 tasks against voting across all of them, and hierarchical voting reaches 29 of the 32 tasks whose answer was in the pool, so selection is nearly solved here, unlike at the ARChitects' scale. Two more results deserve to be known. Pre-TTT fine-tuning data **without** the LM-generated tasks did better after TTT (29) than with them (24), and fine-tuned accuracy "shows little correlation" with post-TTT accuracy: what makes a good starting point for test-time training is not what makes a good frozen model. And 1B and 3B both reach 29 after TTT, against 36 for 8B (5, 11 and 14 before TTT), so at this scale test-time training erases a 3x size gap.

The test-time dataset is built by [ttt/preprocess.py](https://github.com/ekinakyurek/marc/blob/95b334872d435d5639135b32039577e2853a706b/ttt/preprocess.py#L116-L144) in the official repo (MIT, Copyright 2024 Ekin Akyürek):

```python
def get_test_time_train_data(
    original_task: Task, augmenters: List[Augmenter], n: int = 1, permute_n: int = 1, seed: int = 0
) -> List[Task]:
    rng = np.random.RandomState(seed)
    train_examples = original_task.train_examples.copy()
    initial_tasks = []
    N = len(train_examples)
    for i in range(len(train_examples)):
        examples = train_examples.copy()
        indices = set(range(N)) - {i}
        # we already remove i, so we need to remove n-1 more
        combs = list(itertools.combinations(indices, n - 1))
        combs = [indices - set(comb) for comb in combs]

        for comb in combs:
            initial_tasks.append(
                Task(name="", train_examples=[examples[j] for j in comb], test_example=examples[i])
            )

    augmented_tasks = []
    for augmenter in augmenters:
        for task in initial_tasks:
            task = augmenter.apply_to_task(task, to_input=True, to_output=True, rng=rng)
            # some augmentations increase shapes
            if not (task.max_height() <= 30 and task.max_width() <= 30):
                continue
            augmented_tasks.append(task)

    augmented_tasks = list(set(augmented_tasks + initial_tasks))
```

The outer loop makes each demonstration $i$ in turn the synthetic test case. `combinations(indices, n - 1)` generalises leave-one-out to leave-$n$-out: with `n=1` the comb is just all other pairs; with `n=2` each other pair is also dropped once, giving more, smaller tasks. Every augmenter (rotations, flips, transpose, reflect-and-concatenate, random translation by up to 4, resolution doubling, and chains of these) is applied to **inputs and outputs together**, so each augmented task is still consistent. The size check discards tasks that a resolution-doubling augmenter pushed past ARC's 30 by 30 limit, and `set(...)` removes duplicates. The lines after this excerpt add a colour permutation and an example shuffle, and the caller tops up with leave-two-out tasks or truncates so that each task gets at most **250** training examples. Training is a per-task LoRA (rank 128, alpha 16, 2 epochs, learning rate 5e-5 for 1B and 3B, 1e-4 for 8B; the repo's default configs differ, so quote the paper's values).

**Assessment.** This is the paper to read if you want to know which parts of test-time training matter, and the answer, augmentations first, is the opposite of what the name suggests: the gradient steps matter less than the data they are taken on. Its limits are scale and setting: 80 tasks for the ablations, and about 12 A100-hours per 100 tasks, which is several times a Kaggle T4 budget at 8B.

### 3rd prize: searching latent program spaces

**What and how.** Clément Bonnet and Matthew Macfarlane's Latent Program Network ([arXiv 2411.08706](https://arxiv.org/abs/2411.08706), [award version](https://github.com/clement-bonnet/lpn/blob/7f86b1d11ea37ba173700dbac8604393eac6da37/paper.pdf)) treats the program as a 256-number vector z. An encoder maps each demonstration pair to a latent, the latents are mean-pooled, and a decoder draws the output given input and z. At test time it starts at the encoder mean and runs gradient ascent on z to maximise the demonstrations' likelihood, no weight update and no code. 178M parameters, trained only on Re-ARC, about 2 days on a TPU v4-32.

![Illustrative latent landscape: LPN climbs from the encoder mean to the peak; out-of-distribution 7.75 to 15.50](/imgs/blogs/kaggle-arc-prize-2024-solutions-21.webp)

**What it bought.** On its out-of-distribution split, 7.75 from one encoder pass, 15.25 with search at 2E+13 FLOPs, 15.50 at 2E+15; starting from a Gaussian instead of the encoder gives 10.75. **Why it won:** a third paradigm, test-time adaptation where only 256 numbers move. **Link:** the same "adapt before answering" lesson, far cheaper, at far lower absolute scores.

The ablation that justifies the design is on a synthetic Pattern task (10 by 10 grids, exact match over 3 seeds), crossing how many latent-gradient steps were used **during training** with how many are used **at inference**. Numbers below are from the paper's current (NeurIPS 2025) version, which may differ slightly from the award version:

![LPN: training with one latent-gradient step makes test-time search work; weight-space TTT collapses with steps](/imgs/blogs/kaggle-arc-prize-2024-solutions-31.webp)

| Trained with \ inference steps | 0 | 1 | 5 | 20 | 100 | 250 random samples |
| --- | --- | --- | --- | --- | --- | --- |
| 0 gradient steps | 3.2 | 3.6 | 18.8 | 52.5 | 67.5 | 3.2 |
| 1 gradient step | 8.6 | 44.6 | 85.4 | 98.4 | 99.5 | 10.2 |
| 5 gradient steps | 0.0 | 0.4 | 31.9 | 88.5 | 98.1 | 0.5 |

Training with **one** latent-gradient step shapes the latent space so search works: 67.5 becomes 99.5 at 100 inference steps. Random sampling from the encoder, with no gradient, barely moves (3.2 and 10.2), so it is the gradient, not the extra candidates, that does the work. On a string-manipulation task, weight-space test-time training collapses as steps grow (78.1 at 0 steps, 72.8 at 10, 11.8 at 100) while LPN holds (71.3, 86.1, 81.8): a 256-number latent cannot overfit three examples the way a full weight update can. On real ARC, LPN beats weight-space TTT at low FLOPs (7.75 against 5.85 out of distribution at 2E+11) and is overtaken at 2E+14 (15.50 against 16.00), which the authors attribute to too little program diversity in Re-ARC. The search loop itself, from [lpn.py](https://github.com/clement-bonnet/lpn/blob/0adfe56b86d2cba5ae5794edb02da6399a96d98a/src/models/lpn.py#L724-L740) (Apache-2.0, JAX/Flax):

```python
        def update_latents(decoder, carry, _):
            latents, opt_state = carry
            log_probs, grads = value_and_grad_log_probs_fn(latents, input_seq, output_seq, decoder)
            assert grads.shape == latents.shape
            if stop_gradient_latent_move:
                grads = jax.lax.stop_gradient(grads)
            updates, opt_state = optimizer.update(-grads, opt_state)
            latents += updates
            return (latents, opt_state), (latents, log_probs)

        (last_latents, _), (all_latents, all_log_probs) = nn.scan(
            update_latents,
            variable_broadcast="params",
            split_rngs={"params": False},
            length=num_steps,
            out_axes=(-2, -1),
        )(self.decoder, (latents, opt_state), None)
```

`value_and_grad_log_probs_fn` decodes every demonstration with the same latent and returns the summed log-likelihood of the known outputs and its gradient **with respect to the latent only**; the decoder's weights never change. Passing `-grads` to the optimiser turns minimisation into gradient ascent on likelihood. `stop_gradient_latent_move` is the training-time switch from the table above: during training, stopping gradients through the latent update was both cheaper and better (99.5 against 94.1 at 100 steps). `nn.scan` unrolls `num_steps` updates and keeps every intermediate latent and its score; the code then picks the best and second-best latents across all steps as ARC's two attempts. **Assessment:** the cheapest test-time adaptation in the field and the only one immune to overfitting by construction, but at 15.5% on ARC evaluation it is a research direction, not a competitor, and its ceiling is the diversity of the programs its encoder has seen.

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
| A fresh LoRA at test time instead of continuing the trained one | 9 submissions at 14 to 19, none reached 20 | Barbadillo (2nd) |
| Full fine-tune or LoRA rank 32 for the final model | 37 against 40 | Barbadillo (2nd) |
| LM-generated tasks in pre-TTT fine-tuning | 24 of 80 after TTT, against 29 without | Akyürek et al. (paper, 2nd) |
| Weight-space test-time training for 100 steps | 78.1 to 11.8 on a string task (overfits) | Bonnet and Macfarlane (paper, 3rd) |
| Averaging view probabilities instead of multiplying | 66.6 against 71.6 top-2 | the ARChitects (2025 follow-up) |
| Flagship induction plus transduction on Kaggle | "Too expensive"; scaled-down version 19 | BARC (paper, 1st) |
| Freezing all but the task embedding during test-time training | "Did not work at all" | Puget (paper runner-up) |
| Full 2D attention with a distance bias | Worse than row plus column attention | Puget (paper runner-up) |
| A bigger DSL for neural-guided enumeration | 5.75 to 8.25 on evaluation, 0 to 1 hidden | Ouellette (paper runner-up) |

The pattern: making a frozen model smarter lost to letting it briefly specialise on the task in front of it.

## 13. Lessons that transfer

1. **When the test distribution is new by construction, train at test time.** 11 to 33 tasks in Barbadillo's ablation. It is [test-time compute](/blog/machine-learning/scaling-laws/test-time-compute-scaling) spent on gradients instead of samples.
2. **Exploit the task's symmetry group everywhere**, including scoring: rank candidates by stability across views (ARChitects; Barbadillo's AIRV).
3. **Fit the tokenizer to the domain.** One token per cell, a 77-entry vocabulary with every BPE merge deleted (rank 1) or 19 tokens (rank 13), makes grids dense and unambiguous.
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

Ranks and scores are the final Kaggle leaderboard (public equals private, all 100 tasks) and the ARC Prize 2024 technical report; offline numbers are from each team's own paper, notebook or journal, as cited in the body.

**Competition**

- [ARC Prize 2024 on Kaggle](https://www.kaggle.com/competitions/arc-prize-2024)
- [ARC Prize 2024 technical report (PDF)](https://arcprize.org/media/arc-prize-2024-technical-report.pdf)
- [ARC Prize 2024 results and paper awards](https://arcprize.org/competitions/2024/)
- [ARC Prize 2024 winners and technical report (blog)](https://arcprize.org/blog/arc-prize-2024-winners-technical-report)
- [ARC Prize 3-month update](https://arcprize.org/blog/3-month-update)
- [ARC-AGI-Pub 2024 progress](https://arcprize.org/blog/2024-progress-arc-agi-pub)
- [Daily submission limit change](https://www.kaggle.com/competitions/arc-prize-2024/discussion/515322)
- [Paper Award increase](https://www.kaggle.com/competitions/arc-prize-2024/discussion/534826)
- [Prize-money question](https://www.kaggle.com/competitions/arc-prize-2024/discussion/534854)
- [Are C++ solvers the only valid way?](https://www.kaggle.com/competitions/arc-prize-2024/discussion/542428)
- [The torino disappearance](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545733)
- [What happened to first place?](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550442)
- [Predicting intermediate states (forum paper, rank unknown)](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545606)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | the ARChitects | no Kaggle writeup (paper) | [repo](https://github.com/da-fr/arc-prize-2024) · [submitted notebook](https://github.com/da-fr/arc-prize-2024/blob/main/kaggle_notebooks/arc-prize-2024_kaggle.ipynb) · [re-run notebook](https://www.kaggle.com/code/gregkamradt/arc-prize-v8) | [paper](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf) · [Product of Experts, 2025](https://arxiv.org/abs/2505.07859) · [model](https://huggingface.co/da-fr/Mistral-NeMo-Minitron-8B-ARChitects-Full-bnb-4bit) |
| 2nd | Guillermo Barbadillo | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/guillermo-barbadillo-2nd-place-solution-for-the-ar) | [repo](https://github.com/ironbar/arc24) · [notebook](https://www.kaggle.com/code/ironbar/single-task-test-time-fine-tuning-for-arc24) | [solution summary](https://ironbar.github.io/arc24/05_Solution_Summary/) · [iteration journal](https://ironbar.github.io/arc24/) |
| 3rd | alijs | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/alijs-3rd-place-solution) · [forum post](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550328) | [notebook](https://www.kaggle.com/code/alijs1/arc-prize-2024-solution-3rd-place-score-40) | none |
| 4th | William Wu | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution) | [notebook](https://www.kaggle.com/code/williamwu88/fork-of-small-sample-arc24-7d97ca) | none |
| 5th | PoohAI | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/poohai-5th-place-solution) | [notebook](https://www.kaggle.com/code/gromml/arc-prize-2024-poohai-solution) · [arc-utils](https://www.kaggle.com/code/gromml/arc-utils) | [slide deck](https://drive.google.com/file/d/1kTom9M54LVfLbPDQHpGgfUs3y1IYIpy2/view) |
| 6th to 12th | seven teams | no writeup | none | none |
| 13th | Nikola Hu | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points) · [attention post](https://www.kaggle.com/competitions/arc-prize-2024/discussion/545747) | [repo](https://github.com/zoenguyenramirez/arc-prize-2024) | none |
| 21st | Lyrialtus | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/lyrialtus-21st-place-a-short-report) · [discussion](https://www.kaggle.com/competitions/arc-prize-2024/discussion/550209) | none | none |
| 34th | C R Suthikshn Kumar | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/c-r-suthikshn-kumar-arc-prize-2024-silver-medal-so) | none | none |
| 61st | ivan | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/ivan-enhance-400k-barc-models-with-850k-vlm) | [VLM notebook](https://www.kaggle.com/code/sorokin/barc-vlm-itlms) · [ensemble notebook](https://www.kaggle.com/code/sorokin/arc-ensemble-v3) | none |
| 1,055th | Simon Ouellette | [writeup](https://www.kaggle.com/competitions/arc-prize-2024/writeups/simon-ouellette-code-submission-for-paper-award) | [GridCoder model](https://www.kaggle.com/models/simonouellette/gridcoder-2024) | [paper](https://arxiv.org/abs/2411.17708) |
| not ranked | MindsAI (55.5) | [discussion](https://www.kaggle.com/competitions/arc-prize-2024/discussion/569971) | not released | [arXiv paper](https://arxiv.org/abs/2506.14276) · [PDF](https://github.com/MohamedOsman1998/deep-learning-for-arc/blob/main/deep_learning_for_arc.pdf) |

**Code and earlier work**

- [ARChitects: tokenizer cut, model_tools.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/model_tools.py#L150-L158)
- [ARChitects: data format, run_finetuning_Nemo-full.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/run_finetuning_Nemo-full.py#L44-L58)
- [ARChitects: test-time LoRA, run_evaluation_Llama-rearc_with_ttt.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/run_evaluation_Llama-rearc_with_ttt.py#L59-L80)
- [ARChitects: DFS, inference_tools.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/inference_tools.py#L49-L82)
- [ARChitects: selection rules, selection.py](https://github.com/da-fr/arc-prize-2024/blob/main/training_code/selection.py#L18-L53)
- [Omni-ARC: voting.py](https://github.com/ironbar/arc24/blob/6fdb373b45e76937a56186b48ff497bae0ea6738/scripts/voting.py#L65-L82)
- [Nikola Hu: grid encoding, transformer_helper.py](https://github.com/zoenguyenramirez/arc-prize-2024/blob/30079313203e047a90b33e4eb05bcf578561fa06/submission_folder/input/transformer/src/utils/transformer_helper.py#L78-L98)
- [Nikola Hu: ensemble.py](https://github.com/zoenguyenramirez/arc-prize-2024/blob/30079313203e047a90b33e4eb05bcf578561fa06/submission_folder/working/ensemble.py)
- [BARC: a seed program](https://github.com/xu3kev/BARC/blob/a7b51a6b1ff969da3a78a71c533b6d79a93966e7/seeds/1cf80156.py#L1-L30)
- [MIT TTT: leave-one-out data, preprocess.py](https://github.com/ekinakyurek/marc/blob/95b334872d435d5639135b32039577e2853a706b/ttt/preprocess.py#L116-L144)
- [LPN: latent search, lpn.py](https://github.com/clement-bonnet/lpn/blob/0adfe56b86d2cba5ae5794edb02da6399a96d98a/src/models/lpn.py#L724-L740)
- [Michael Hodel, arc-dsl](https://github.com/michaelhodel/arc-dsl)
- [3-arc24 developed 2020 winning solutions (the 26 notebook)](https://www.kaggle.com/code/mehrankazeminia/3-arc24-developed-2020-winning-solutions)

**Papers**

- [ARC Prize 2024: Technical Report (Chollet et al., 2024)](https://arxiv.org/abs/2412.04604)
- [Combining Induction and Transduction for Abstract Reasoning (Li et al., 2024)](https://arxiv.org/abs/2411.02272)
- [The Surprising Effectiveness of Test-Time Training (Akyürek et al., 2024)](https://arxiv.org/abs/2411.07279)
- [Searching Latent Program Spaces (Bonnet and Macfarlane, 2024)](https://arxiv.org/abs/2411.08706)
- [Searching Latent Program Spaces, award version (2024)](https://github.com/clement-bonnet/lpn/blob/7f86b1d11ea37ba173700dbac8604393eac6da37/paper.pdf)
- [Mini-ARC (Fletcher-Hill, 2024)](https://www.paulfletcherhill.com/mini-arc.pdf)
- [A 2D nGPT Model For ARC Prize (Puget, 2024)](https://github.com/jfpuget/ARC-AGI-Challenge-2024/blob/main/arc.pdf)
- [Getting 50% (SoTA) on ARC-AGI with GPT-4o (Greenblatt, 2024)](https://blog.redwoodresearch.org/p/getting-50-sota-on-arc-agi-with-gpt)
- [How I got a record 53.6% on ARC-AGI (Berman, 2024)](https://jeremyberman.substack.com/p/how-i-got-a-record-536-on-arc-agi)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions)
- [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions)
- [Task-specialised tokenizer design](/blog/machine-learning/large-language-model/task-specialized-tokenizer-design)
- [Unsloth 4-bit quantization](/blog/machine-learning/open-source-library/unsloth-4bit-quantization-nf4)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [Test-time compute scaling](/blog/machine-learning/scaling-laws/test-time-compute-scaling)
