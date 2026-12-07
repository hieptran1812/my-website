---
title: "NVIDIA Nemotron Reasoning Challenge: teaching a frozen model to run a solver"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "4,185 teams fine-tuned the same 30B model with a rank-32 LoRA, scored by greedy decoding under a 7,680-token cap. All 12 published top-20 writeups won with supervised fine-tuning on solver-written traces and nobody shipped RL. This is how the top 20 designed those traces, what the winner memorised and what it computed, and why the public board hid real progress."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "nemotron", "lora", "supervised-fine-tuning", "synthetic-data", "chain-of-thought", "greedy-decoding", "reasoning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** The NVIDIA Nemotron Model Reasoning Challenge (March to June 2026) gave 4,185 teams the same frozen model, Nemotron-3-Nano-30B-A3B, and let them submit exactly one thing: a LoRA adapter of rank at most 32. Kaggle scored it with greedy vLLM decoding, a 7,680-token answer budget and accuracy on several hundred hidden puzzles. NullSira won with 0.920 by writing rule-based solvers, generating 360,000 synthetic puzzles with deterministic solver traces, and training the model to replay them. **Decisive lever: data, specifically trace design.** **The one lesson:** under greedy decoding, the best policy is one you write in code and teach by supervised fine-tuning; the art is deciding what the model memorises and what it computes inside the trace.

![The lever strip: of the five levers that decided Kaggle LLM competitions, the Nemotron challenge was decided by data, in the form of solver-written chain-of-thought traces](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-1.webp)

The strip above is the mental model for this post. Most Kaggle LLM competitions let you pick the model, so the field fights over which backbone fits the notebook. Here two levers were bolted down: the model was fixed and so was decoding. What was left was the text you trained on, and the top 20 turned into a contest of curriculum design for a machine that reads one token at a time and never gets a second sample.

In the [AIMO Progress Prize 3 post](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) everyone sampled many answers and voted. Here voting is impossible: temperature 0 gives you one trace. The series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), explains the format this post assumes.

## 1. The task in 60 seconds

![The Nemotron challenge budget card next to a redrawn toy bit-manipulation puzzle: five 8-bit input and output pairs and a query, with the hidden rule revealed underneath](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-2.webp)

The competition ran from 2026-03-16 to 2026-06-15, hosted by NVIDIA with compute on Google Cloud G4 machines carrying RTX PRO 6000 Blackwell GPUs. Each puzzle shows a handful of input-output examples of a hidden transformation and asks for the output of one more input. `train.csv` held 9,500 labelled puzzles in seven families: bit manipulation on 8-bit strings (1,602 rows), symbol-encoded cryptarithms (823 rows: 659 "deduce", 164 "guess"), equations with numeric operators (732 rows: 596 deduce, 136 guess), text ciphers, Roman numerals, unit conversion and gravity. The hidden test was several hundred puzzles split 50/50 public and private; teams estimate about 250 in each half, which the host did not confirm in our sources.

You did not ship inference code. You shipped `submission.zip` with a LoRA adapter for `Nemotron-3-Nano-30B-A3B-BF16`, a hybrid Mamba and attention mixture-of-experts model. Kaggle loaded it into vLLM with `max_lora_rank 32`, `temperature 0.0`, `top_p 1.0`, `max_tokens 7680` and `max_model_len 8192`. Training happened wherever you liked.

The toy in the figure is illustrative, not a competition row. Real bit puzzles combine up to three shifted or rotated copies of the input through a boolean function, recovered from about seven examples inside the trace. If the [Nemotron-H architecture](/blog/machine-learning/frontier-models/nemotron-h-hybrid-mamba-transformer) is new to you, the fact that matters is that its Mamba layers have their own `in_proj` and `out_proj` matrices, and the best teams put LoRA on them.

The field: 4,185 teams, 5,234 competitors, 71,952 submissions at five a day. The pool was USD 106,388: USD 50,000 cash plus twelve DGX Sparks at about USD 4,699 each. First took USD 25,000 and five Sparks; an Open Progress Prize (USD 5,000 and one Spark) went to the best score on 2026-04-09.

## 2. The metric, with a worked toy score

Kaggle extracts the answer from the last `\boxed{}` (falling back to heuristics such as the last number). A puzzle is correct if the string matches exactly or, for numbers, if the relative error is within one percent:

$$
\text{correct}_i = \mathbb{1}\left[\hat{y}_i = y_i\right] \;\lor\; \mathbb{1}\left[\frac{|\hat{y}_i - y_i|}{|y_i|} \le 10^{-2}\right],
\qquad
\text{score} = \frac{1}{N}\sum_{i=1}^{N} \text{correct}_i .
$$

![The metric on five toy answers: an exact match and a 0.64% numeric miss count as correct, a 1.9% miss, a wrong Roman numeral and a truncated trace with no box count as wrong, for a score of 2 out of 5](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-3.webp)

Walk the toy rows. `42` against `42` matches. `3.16` against `3.14` is off by ${0.02 / 3.14 = 0.64\%}$ and counts. `10.7` against `10.5` is off by ${0.2 / 10.5 = 1.9\%}$ and fails. `XLI` against `XLII` is a string, and strings get no tolerance. The last row is the failure that shaped every trace in this competition: the model was still reasoning at 7,680 tokens, never wrote a box, and scored zero. The toy total is ${2/5 = 0.40}$.

With about 250 private puzzles, one puzzle moves the score by 0.004, so the 0.020 gap between first and third is five puzzles. The metric also had a bug: answers containing `}` were mishandled until a fix was deployed, without rescoring earlier submissions ([discussion 698106](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/698106)).

## 3. What made it hard

**Greedy decoding turns training into a worst-case problem.** At temperature 0 the model emits the most likely token at every step, so a trace right on 999 tokens and wrong on one is a wrong answer. Tong Hui Kang, who won the Open Progress Prize and whose public code became the base for nearly every top team, framed the objective as **maximising the minimum log-probability** over trace tokens. If the gold token has probability above 0.5, its log-probability is above $\ln 0.5 = -0.693$ and it is guaranteed to be the argmax. Below that line it is not. A toy shows why the average lies:

```python
# Illustrative toy: why greedy decoding makes the MINIMUM token log-prob the
# number to watch. Per-token log-probs of the gold trace under two adapters.
import math

SAFE = math.log(0.5)   # -0.693: above this, the gold token is guaranteed argmax

adapters = {
    "A (great on average)": [-0.01, -0.02, -0.01, -1.20, -0.01, -0.02, -0.01, -0.01],
    "B (dull but even)":    [-0.15, -0.20, -0.18, -0.30, -0.22, -0.19, -0.25, -0.20],
}
for name, lps in adapters.items():
    mean, worst = sum(lps) / len(lps), min(lps)
    risky = [i for i, lp in enumerate(lps) if lp < SAFE]
    print(f"{name}: mean {mean:+.3f}  min {worst:+.2f}  "
          f"p(worst token) {math.exp(worst):.2f}  tokens below {SAFE:.3f}: {risky}")
```

```console
A (great on average): mean -0.161  min -1.20  p(worst token) 0.30  tokens below -0.693: [3]
B (dull but even): mean -0.211  min -0.30  p(worst token) 0.74  tokens below -0.693: []
```

![Per-token probability of the gold token under two toy adapters: A averages higher but dips to 0.30 below the 0.5 line at one token, B never crosses it](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-9.webp)

Adapter A has the better average loss and can still derail at token 3, where the gold token has only 30% probability. Adapter B is never in danger. Cross-entropy minimises the average, so the work moved into the data: make every step so simple and consistent that no token is ever in doubt. Hui Kang's rules followed: deterministic traces, each token a tiny derivation from what is already written, rare operations covered, under budget; diversity and conciseness were explicit non-goals.

**The token budget is tight and the tokenizer is literal.** Nemotron's tokenizer spends roughly one token per bit or digit, and a trace that checks candidate rules against seven 8-bit examples burns tokens fast.

![Writing bit strings in hex: about 8 tokens per binary byte against about 2 in hex, and the 1st-place median bit-manipulation trace falling from 6,771 to 4,888 tokens, well under the 7,680 cap](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-4.webp)

The chart is the 1st-place measurement: writing bit strings of four or more bits in hex cut the median bit trace from 6,771 to 4,888 tokens, a 27.8% reduction that turned "usually fits" into "fits with room for more search". The [tokenization bugs post](/blog/machine-learning/debugging-training/tokenization-bugs) covers the general trap.

**Two families are genuine search problems.** Every serious team solved cipher, numeral, unit and gravity at close to 100%. Bit manipulation and cryptarithms decided the board, and the 1st-place writeup puts the naive cryptarithm space at ${10! \cdot 24^3 \approx 5 \times 10^{10}}$ assignments, far beyond 7,680 tokens of greedy search.

Reinforcement learning was tried and dropped: Komil Parmar measured GRPO rollouts at about 2 tokens per second ([discussion 690161](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690161)), and Hui Kang's point was that RL searches for a policy, but here "I already have the optimal policy": the solver. For calibration, Zhuang Jia's zero-shot comparison put Gemini-3.1-Pro at 0.81, Claude-Opus-4.6 at 0.78 and DeepSeek-V3.2 at 0.74 ([discussion 684283](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684283)). The winning adapter on a 3B-active model scored 0.920.

## 4. The top-20 scorecard

Public scores here are real. "Move" is public rank minus private rank; positive means the team rose. Ranks 3 and 4 tie at 0.900, 5 and 6 at 0.896, 7 and 8 at 0.888, 11 to 15 at 0.872, and 16 to 20 at 0.868. Twelve of the twenty published a writeup.

| Rank | Team | Private | Public (rank) | Move | Source |
|---|---|---|---|---|---|
| 1 | NullSira | 0.920 | 0.912 (1) | 0 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution) |
| 2 | vli | 0.908 | 0.884 (5) | +3 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-place-solution) |
| 3 | YS-L | 0.900 | 0.872 (42) | +39 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/3rd-place-solution) |
| 4 | /make-no-mistakes | 0.900 | 0.892 (3) | −1 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/4th-place-solution) |
| 5 | Domdolus Tolus | 0.896 | 0.888 (4) | −1 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/domdolus-tolus-solution) |
| 6 | Alehandreus & Yurnero | 0.896 | 0.900 (2) | −4 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-public-6th-private-place-solution) |
| 7 | Solved Bit Manipulation | 0.888 | 0.864 (531) | +524 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/7th-place-solution-solving-bitmanipulation-via-st) |
| 8 | Researcher 7919 | 0.888 | 0.876 (9) | +1 | no writeup |
| 9 | Fate | 0.884 | 0.880 (7) | −2 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/9th-place-solution-human-auditable-cot) |
| 10 | kansai-kanto-kaggler | 0.880 | 0.872 (24) | +14 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/10th-place-solution) |
| 11 | Hello World | 0.872 | 0.868 (82) | +71 | no writeup |
| 12 | Team | 0.872 | 0.876 (10) | −2 | no writeup |
| 13 | Haraguchi-T | 0.872 | 0.868 (84) | +71 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/13th-place-solution) |
| 14 | TaiDoDuc | 0.872 | 0.872 (62) | +48 | no writeup |
| 15 | MAJ0RT0M | 0.872 | 0.876 (16) | +1 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/wip-lb15-extension-to-huikangs-progress-prize) |
| 16 | toxu | 0.868 | 0.868 (71) | +55 | no writeup |
| 17 | Frank Yang | 0.868 | 0.856 (1736) | +1719 | no writeup |
| 18 | Y \| M \| F | 0.868 | 0.876 (8) | −10 | GT tie-breaks, SVD LoRA fusion | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/18th-solution-from-deterministic-solvers-to-learn) |
| 19 | Ryuto Yoda | 0.868 | 0.856 (1781) | +1762 | no writeup |
| 20 | T T | 0.868 | 0.864 (322) | +302 | no writeup |

![Public versus private rank for the top 20 on a log scale: the top six barely moved, while nine teams climbed from public rank 40 or worse, including 7th from 531 and 19th from 1,781](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-5.webp)

The public top five all finished in the private top six. Below that, nine of the twenty came from public rank 40 or worse, two from beyond 1,700: at 0.004 a puzzle, two puzzles are dozens of places.

## 5. The top-20 landscape

![Technique matrix, 12 published top-20 writeups by 11 techniques: filled cells are used, empty cells are not, question marks are not stated](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-19.webp)

The matrix covers the twelve ranks with writeups. The eight without (8, 11, 12, 14, 16, 17, 19, 20) are unknown and we do not guess. Counts are recounted from the cells, "of 12" throughout.

**Table stakes.** All 12 trained by supervised fine-tuning on deterministic, solver-written traces; none shipped RL or distillation from a larger model. 10 of 12 say they built on Hui Kang's Progress Prize code (2nd and 7th do not say), and 10 of 12 trained on synthetic puzzles beyond `train.csv`. Of the nine teams that state their LoRA shape, eight used rank 32 with α 32; 6 of 12 put `lm_head` in the targets.

**What separated the top five from six to twenty.**

1. **Bit manipulation near 99%, in a trace the model can execute.** The Progress Prize solver covered 85.1% of bits (1,364 of 1,602); 1st reached 97.50%, 4th 99.4%, 10th 98.75%. But 10th finished 10th with that solver: necessary, not sufficient.
2. **Cryptarithm via memorisation plus search.** 5 of 12 built a real cryptarithm solver; 3 of 12 put memorised tables in the trace (1st, 3rd, 15th). 1st and 3rd are the only teams at or above 0.900 with real cryptarithm coverage. The counterexample is 2nd: 0.908 with cryptarithm "mostly untouched".
3. **Validation discipline.** 7 of 12 kept `train.csv`, or a fold, out of training, and 5 of 12 say they selected by it. 18th (no local validation) and 13th (trained on everything) say they selected worse submissions than they had.

**Contradictions worth knowing.** Multi-stage training helped 1st, 3rd, 5th and 13th but not 2nd or 10th; adapter averaging carried 5th and 18th but sank 10th; hex won for 1st and 6th while 7th used one token per bit. The sections below show why each worked where it did.

## 6. The winning solution, explained: NullSira

NullSira (GoodMeatDay, re and reopon) framed everything as one question: **what should the model memorise through traces, and what should it compute inside the trace?**

![The 1st-place pipeline: train.csv statistics drive a rule sampler, a rule-based solver writes each trace, then a 220,000-sample main SFT and a 140,000-sample bit-heavy continuation produce the submitted checkpoint](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-20.webp)

**Synthetic data, and no LLM wrote it.** They fitted statistics from `train.csv`, instantiated hidden rules in the competition template and attached a rule-based solver trace. The main set was 220,000 samples and 890.1M tokens, 120,000 of them cryptarithm. A bit-heavy continuation pool added 140,000 samples and 590.7M tokens. Validation was 1,424 rows, 15% of `train.csv`.

**Ordinary training on purpose.** Unsloth, LoRA rank 32 and α 32 on attention q/k/v/o, Mamba `in_proj`/`out_proj`, MLP up/down/gate and `lm_head`; `adamw_bnb_8bit`, cosine, effective batch 16. The main stage ran one epoch at 2e-4 for about 119 hours, the continuation 6,500 steps at 1e-5 for about 51 hours, on one 96 GB RTX PRO 6000. The final checkpoint, `sft/106`, scored 91.57% on validation. See [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft) for the knobs.

**Equation numeric: a 24-rule inventory.** Every operator in train was one of 24 rules (join, add or multiply with ±1 offsets, digit-reversing variants, absolute difference, max-mod-min), and within a puzzle all operators are normal or all flipped.

**Cryptarithm: a signature catalog the model memorises.** This moved them from good to first. Join and swapped join solve about 5% cheaply, so the trace tries them first. For the rest, the digit pattern of left operand, right operand and output is normalised by first appearance, so `89 + 11 = 100` becomes `ABCCCDD`. Enumerating 00 to 99 per operand across 22 rules gave 4,205 signatures, each pointing to a few candidate (rule, digits) rows. The model learns that table by seeing it used across 120,000 traces, recalls the candidates for the first equation, then runs a depth-first consistency check on the rest inside the trace. The seed was youkinasa's public post on signature-keyed tables ([discussion 701981](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/701981)). That component alone reached 0.89 public and 0.908 private.

![A toy signature catalog: the symbol equation normalises to the signature ABCBBDA, the memorised catalog returns three candidates, the second equation rejects two of them, and the survivor answers the query](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-8.webp)

The figure and code are a toy with five rules and two-digit operands, not the team's code. The expensive enumeration happens once, offline; the model only recalls one row and verifies a few candidates.

```python
# Illustrative toy, not any team's code: the signature-catalog idea behind
# the 1st-place cryptarithm traces, shrunk to 5 rules and 2-digit operands.
from itertools import product

RULES = {
    "add":     lambda a, b: a + b,
    "sub":     lambda a, b: a - b,
    "absdiff": lambda a, b: abs(a - b),
    "mul":     lambda a, b: a * b,
    "concat":  lambda a, b: int(f"{a:02d}{b:02d}"),
}

def signature(s: str) -> str:
    """Rename symbols by first occurrence: '8911100' -> 'ABCCCDD'."""
    names = {}
    return "".join(names.setdefault(ch, chr(65 + len(names))) for ch in s)

# Offline: enumerate every (rule, a, b) once and index it by signature.
# This is the table the model memorises through repeated SFT traces.
CATALOG = {}
for (rule, fn), a, b in product(RULES.items(), range(100), range(100)):
    out = fn(a, b)
    if out >= 0:
        CATALOG.setdefault(signature(f"{a:02d}{b:02d}{out}"), []).append((rule, a, b, out))

def solve(equations, query):
    """equations: list of (left, right, output) symbol strings, one shared operator."""
    left, right, out = equations[0]
    for rule, a, b, o in CATALOG.get(signature(left + right + out), []):
        digits = dict(zip(left + right + out, f"{a:02d}{b:02d}{o}"))
        ok = True
        for l, r, res in equations[1:]:          # in-trace consistency check
            if any(ch not in digits for ch in l + r + res):
                ok = False; break
            got = RULES[rule](int("".join(digits[c] for c in l)), int("".join(digits[c] for c in r)))
            want = int("".join(digits[c] for c in res))
            print(f"  try {rule}: {''.join(digits[c] for c in l)} op {''.join(digits[c] for c in r)} = {got}, needs {want}")
            ok = ok and got == want
        if ok:
            inv = {d: s for s, d in digits.items()}
            val = RULES[rule](int("".join(digits[c] for c in query[0])), int("".join(digits[c] for c in query[1])))
            return rule, val, "".join(inv.get(d, "?") for d in str(val))
    return None

print(len(CATALOG), "signatures in the toy catalog")
print(solve([("@#", "%#", "#&@"), ("@%", "&@", "%&%")], ("&@", "%&")))
```

```console
2189 signatures in the toy catalog
  try add: 28 op 02 = 30, needs 808
  try mul: 14 op 31 = 434, needs 434
('mul', 1333, '@&&&')
```

The first equation's signature `ABCBBDA` has three toy candidates; the second equation kills the addition and accepts the first multiplication, and the query becomes `31 × 43 = 1333`, re-encoded as `@&&&`. Even five rules give 2,189 signatures.

**Bit manipulation: hex, more primitives, catalog repair.** Starting from Hui Kang's per-output-bit solver, they wrote bit strings in hex (the 27.8% cut above), added majority, three-input parity, conditional select and three-input compositions, and "repaired" a doubtful eight-rule sequence by checking nearby valid sequences from a precomputed catalog. Memorisation again, used to make search cheap.

**The accident that taught the format.** In a bit puzzle where the local solver disagreed with ground truth, they built a sample with the solver's trace but the true answer in the final `\boxed{}`. "The model learned the format. In fact, we saw cases where the solver would be wrong, but the trained model changed only the final answer and became correct" ([discussion 709231](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/709231)). MAJ0RT0M (15th) independently saw his model beat its reference solver by about 1% on bit manipulation. A trained model is not a copy of its teacher.

On `train.csv` the solver and model reached bit 97.50% and 93.45%, cryptarithm deduce 42.94% and 38.09%, and 93.16% and 92.00% overall, which they flag as leaky because the rules came from those rows. The final submission was the continuation adapter, submitted twice. "All code was written with Codex… the ideas… almost never came from Codex."

## 7. 2nd to 10th in depth

### 2nd: vli (Victor Li, solo, 0.908, from public 5th)

**What.** Victor Li named three ingredients: rapid iteration, discipline in uncovering the data-generation process, and clean traces. He reverse-engineered the generators, so all 57,600 training examples (159M tokens) were synthetic and the whole of `train.csv` became validation: 0.9107 for the solver, 0.9074 for the LoRA; bit manipulation 0.9906 and 0.9732; cryptarithm only 0.096, which he left mostly untouched.

![2nd place: the same data through two LoRA export paths, lossy SVD conversion at 0.81 bit accuracy against an exact Megatron-Bridge mapping at 0.89](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-10.webp)

**How, and the finding that transfers.** Tinker's LoRA needed a lossy SVD to become the PEFT format vLLM loads; switching to Megatron-Bridge, which maps weights exactly, raised bit accuracy from 0.81 to 0.89 with nothing else changed. Training ran one epoch, 2e-4 to 1e-5 cosine, packed 8,192-token sequences, global batch 12, four A100 80 GB GPUs for 11 hours; expert parallelism accidentally tied the LoRA across experts about four ways. Plain cross-entropy beat focal loss and multi-stage schedules, and Claude wrote about 95% of his data code. **What it bought:** second place with almost no cryptarithm, because everything else was near the solver ceiling and the adapter reached vLLM intact.

### 3rd: YS-L (solo, 0.900, from public 42nd)

**What.** Traces "without any hidden deduction or jumps": a minimal numeric solver with better guessing, hex-compacted bit traces with majority search, and a CSP-style cryptarithm solver with multiplication patterns and backtracking that solved 24.2% within budget. The distinctive move was **two-stage training**: stage 1 taught only recall, with drill prompts like `<RECALL_DOMAINS> sig=… type=…`; stage 2 started from that LoRA and trained full traces with 3,000 drills mixed in so the memory did not decay.

![3rd place: training recall first and full traces second solved 7 of 11 cryptarithms against 0 of 11 for direct training, and 16 of 17 against 12 of 17 on the final mix](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-11.webp)

**Why it worked.** A trace that must both recall a table row and search with it asks the model to learn two skills from one loss; separating them lets the second stage assume the first. **How.** Hui Kang's loop with cut cross-entropy, rank 32 and α 32 in fp32 including `lm_head`, MoE weights untied, and an **effective batch of 4** (larger batches under-trained): 25.2 hours for stage 1 and 32.7 for stage 2 on one RTX PRO 6000. He validated on a 954-row holdout and tracked a "perfect-trace rate". **What it bought:** private 0.900 against 0.888 for direct training, and a reason to ignore the board: "the wall at 0.86 is clearly visible on the public LB". One of his 0.85-public submissions was 0.90 private.

### 4th: /make-no-mistakes (Dipam Chakraborty, solo, 0.900, public 3rd)

**What.** He made learnability a testable property of a trace, with five rules: no hidden compute; locality (each line computable from the 10 to 20 lines above it); causal consistency (no block that appears only for the winning candidate); reference integrity (cite only names already written); few, uniform rules. Scripts measured each line's distance to its farthest source line.

![4th place: a trainable trace in which every line points back to lines just above it, against a bad trace whose step depends on hidden or far-away work](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-12.webp)

**Why it fit.** Under greedy decoding a token the model must guess is a token that can derail it, and a locality violation is exactly such a token. He measured first-token divergence against the gold trace and pointed Claude (Opus 4.8), which wrote essentially all his code, at a viewer that diffed output against gold: "train, diff, classify, reformat, retrain", about an hour a cycle.

**How.** Every bit puzzle beyond one or two operations fit five templates over three shifted copies of the input. Brute force did not fit the budget, so the trace reads shift amounts off two anchor tables, at bit 7 (no left shift survives) and bit 0 (no right shift), joins them on the shared rotate amount, and verifies each joint candidate; the mean bit trace was 4,148 tokens. Training used Hui Kang's code with LoRA r 32 and α 32 on attention, MLP, Mamba projections and `lm_head`, experts untied, batch 16 in micro-batches of 4, LR 2e-4 cosine, on 9,500 originals plus 15,000 synthetic traces. **What it bought:** a 1,593-of-1,602 (99.4%) bit reasoner whose traces passed 95% accuracy with about 2,500 examples where the base traces reached about 82%, for about USD 120 of compute.

### 5th: Domdolus Tolus (five people, 0.896, public 4th)

**What.** No `train.csv` row in training. Each family got an "infinite" generator matched to train statistics (gravity g from 4.9 to 19.6, conversion multipliers 0.05 to 20, cipher limited to the roughly 80-word vocabulary and four sentence templates, numerals 1 to 100), and train was only validation.

![5th place: six sequential fine-tunes, then soups where each new level is trained from the last soup and averaged with it, then three models averaged into the final adapter](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-13.webp)

**How.** Base traces for gravity, conversion and cipher; Roman numerals via a written 1-to-100 lookup table; for bits, a trace that keeps only 7 examples, skips the ternary search by extrapolating the middle bits from prefix and suffix pairs, and filters candidates by shift length. A first trace that packed five bits into a letter "broke the model": it hallucinated rules or printed `11111111`. Training ran through the Kaggle CLI (Colab Pro, about USD 100): r 32, α 32, LR 1e-4 to 2e-4, about 2 billion tokens over 15 iterations. **Why soups.** An adapter averaged with its predecessor forgets less and wobbles less between resubmissions. **What it bought:** validation 79.0 to 90.4; public stalled near 88 while private kept rising. They chose the most stable adapter (88.8 public, 89.6 private) over the highest-validation one, which scored 90.0 private.

### 6th: Alehandreus & Yurnero (0.896, public 2nd)

**What.** Validation first. All 9,500 train rows were validation, ten times a usual holdout, which forced an all-synthetic training set, and the public board became a per-family instrument: train the target family normally and every other family to answer `I will ignore this problem \boxed{DUMMY}`.

![6th place: in a probe submission only one family is answered and every other family answers DUMMY, so the public score measures that family alone](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-14.webp)

**Why it fit.** When one puzzle is 0.004, a whole-board score cannot say which family improved; a probe can. **How.** Bit traces used a small template set covering all of train (shift-left XOR shift-right alone covers 368 problems), iterated shift values with monotonic skips, and did all arithmetic in hex after a printed hex multiplication table: reasoner 1,508 of 1,602, trained model 1,480. Their cryptarithm DFS, retrying reversed numbers when forward failed (about 40% of solves), reached 240 of 654 deduce problems. **What it bought, and cost.** Bits got 66 to 69% of tokens because other families barely interfered. At the end, a 0.25B-token set (best validation) faced a 0.5B set that raised cryptarithm solves from 150 to 241 but lowered bit validation; submitting two seeds of the safer set, they believe, cost them 2nd or 3rd.

### 7th: Solved Bit Manipulation (five people, 0.888, public 531st)

**What.** They joined in the last ten days and did **no cryptarithm training at all**. Bit puzzles became feature selection: the shifted copy of the input needing the fewest bit flips to match an output names a primitive "base", with no arithmetic; a search then tests bases across examples and backtracks.

![7th place: matching an output against shifted copies of the input, where the copy with the fewest mismatched bits identifies the base](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-15.webp)

**Why it fit.** Counting mismatches between two visible strings is local and cheap, the kind of step a greedy model copies reliably. **How.** They forced one token per bit, the opposite of hex, so every column is its own token, and used dynamic loss masking to simulate oracle feedback, so the model learns to hypothesise, check and backtrack (arXiv 2606.23672). Hyperparameters are not stated. **What it bought:** a claimed bit validation accuracy above 96%, which they call the best of any team (unverified; 4th's 99.4% is a reasoner figure, not comparable), and the largest rise in the top ten.

### 8th: Researcher 7919 (0.888)

No writeup and no forum posts; the method is unknown.

### 9th: Fate (Chi-Han Tsai, solo, 0.884, public 7th)

**What.** No synthetic data at all. He rewrote the base traces until every target was correct, consistent and auditable by a human, then trained on train itself.

![9th place: rewriting the base traces raised verified-correct targets from 1,364 to 1,447 bit, 561 to 633 equation and 65 to 73 cryptarithm puzzles](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-16.webp)

**How.** Multiplication expanded digit by digit with zeros explicit; a cipher pipeline that dictionary-matches only unresolved words; bit notation with constants as `Z` and `U`, symmetric pairs removed and edge anchoring; equations with an explicit normal or reversed mode. One fold held out, numerals cut to about 400 rows, bits oversampled 5×, cipher and equation 2×; LoRA r 32, α 32 on every projection plus `lm_head`, one epoch, batch 32, LR 2e-4 linear, bf16. **Why it worked.** His validation separated target errors from imitation errors: only 8 bit cases had a correct target and a wrong model, so the ceiling was the targets, not the training. **What it bought:** fold accuracy of 1.000 numeral, 0.997 gravity and unit, 0.994 cipher, 0.891 bit, 0.885 equation and 0.043 cryptarithm, with CV, public and private moving together.

### 10th: kansai-kanto-kaggler (eikichi, neilus, Rick; 0.880, public 24th)

**What.** A bit reasoner rewritten to the generator's true form, `out[i] = F(rotl(x,a)[i], shl(x,b)[i], shr(x,c)[i])`, with F read off the examples as a 3-bit key table.

![10th place: each output bit is a lookup in an 8-row key table indexed by three shifted copies of the input, with offsets read at bit 0 and bit 7](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-17.webp)

**How.** Offsets come from the boundary bits, where one shifted copy has fallen off the byte. Coverage rose from 1,364 to 1,582 of 1,602 (98.75%); of the last 20, 11 are underdetermined. Corpus operator counts reordered equation candidates and lifted guess puzzles from 21 to 56 of 136. Training on all data with fragile samples duplicated, LoRA r 32 with **α 128** (α/r = 4 improved CV), every projection plus `lm_head`, LR 2e-4, two epochs, batch 32. Curriculum, two-stage training, dropping failed traces and seed soups all failed. **What it bought:** proof that bits are necessary, not sufficient (a near-perfect bit solver still finished 10th), and the cleanest selection lesson in section 9.

### 11th to 20th

*13th, Haraguchi-T (0.872)* added heuristics to the base reasoners (oracle 87.7% to 89.4%) and overfit on purpose in three stages at falling learning rates. *15th, MAJ0RT0M (0.872)*, in his first competition, trained about 2,000 steps instead of 200, built arity-3 truth tables for middle bits (reference 85% to 92.1%) and followed kenshim's idea ([discussion 703479](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/703479)) of recalling a memorised multiplication table keyed by digit pattern: 503,682 of his 536,583 examples were table drills. *18th, Y | M | F (0.868)* broke ties among example-consistent candidates with ground truth and fused adapters by averaging and truncated SVD back to rank 32, which beat TIES and DARE in their tests. Ranks 11, 12, 14, 16, 17, 19 and 20 published nothing.

## 8. Every other writeup, grouped by approach

We enumerated the competition's writeups tab (36 writeups) and swept the forum (274 of its 302 topics came back from the API) for solution posts outside it (one more, the 248th-place post): **37 writeups found, all covered**. Twelve are top-20 teams above. The other 25, by approach (ranks are private ranks from the leaderboard; where an author states a different rank we say so):

**Base-code extensions and trace engineering.** Tong Hui Kang's own follow-up (25th) halved equation traces, added synthetic cipher data and saw one adapter score 0.872, 0.868 or 0.864 across 15 resubmissions. 109th used three-input gates and mod-10/11/37 pruning (391 cryptarithms solved), crediting an equation fix with a climb from beyond 1,000th. 127th prepended the category and examples to the base traces. 158th solved all 9,500 puzzles with solvers, but terse traces stalled at 0.76 until verbose ones reached 0.86. 252nd made every line mechanically derivable and trained Mamba `in_proj` at rank 64, then SVD-reduced it to 32 (+0.01). 3,491st found identical weights scoring 68.7% or 43.4% on cipher under two vLLM versions.

**Synthetic data at scale.** 88th left the base reasoner nearly unchanged and trained on synthetic and original rows at 2.5 to 1. 327th ran five progressive SFT stages, from answer-only to distilled long traces, climbing from 0.560 to 0.856.

**Training recipe, loss and optimizer.** 103rd (109th by its own count) gained three validation points by swapping AdamW for Muon. 171st placed LoRA only on q, v, o, out and down per the PLoP method. 217th measured a ±0.02 evaluation noise band and saw three variants all land at 0.85 to 0.86. 337th used a per-sequence loss and a 5e-6 "nudge" pass that lifted a public adapter from 0.832 to 0.864. 346th retrained each adapter on the same data to recover forgotten categories (0.824 to 0.860). 1,099th found 150 warm-started steps (0.86) beat a 3,000-step fine-tune (0.85).

**Adapter selection, merging and packaging.** 121st cut `lora_alpha` from 64 to 62 on a public adapter without retraining. 156th DARE-TIES-merged three 0.85 to 0.86 runs for no dramatic gain. 373rd shipped a validated public adapter unchanged for bronze.

**RL and preference methods.** 348th's entry for the best-RL-method Open Contribution Award ran DPO on self-generated verified pairs, 0.852 to 0.856. 639th used a DPO repair curriculum.

**Negative results and analysis.** 146th replaced cryptarithm rows with search-solver, ChatGPT 5.5 and Fable traces; the model learned none of them. 248th's forum post saw a shared adapter lead on public and on validation, then score 0.844 private against 0.856 for the baseline. 310th trained only the repair after the model's own correct prefix. 1,413th's rule-derivation dataset was, by its author's account, too small. 2,424th's token-level autopsy found numerals 100% on train and 0% on new questions. A writeup by mspawar (80th by its own count; we could not match the team) ran over 30 experiments arguing for an SFT ceiling at 0.86, found that 4,096 to 8,192 sequence length alone took 0.46 to 0.77, and saw a 50/50 average of two 0.86 adapters fall to 0.49 to 0.59. With 10th's failed seed soup, that is the strongest warning against cold weight averaging; 5th's soups worked because each level was trained from the previous soup.

## 9. What the forum taught everyone

One thread defined the field. **Hui Kang's "SFT to maximize minimum logprob"** ([discussion 689915](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915), 242 votes, [code](https://github.com/tonghuikang/nemotron)) won the Progress Prize at the midpoint and gave everyone the doctrine, the trainer and the reasoners. It cost about USD 212 on Tinker, USD 60 on Modal and USD 10 of subscriptions. His [bit thread](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690307) searched per output bit over two-input functions and solved 1,364 of 1,602. He also published a [browser of base-model completions](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684212). Donald Galliano III called slow Kaggle Blackwell training "pay-to-play" ([discussion 688461](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/688461)), yet 4th and 5th each spent about USD 100 to 120.

![Public score against private score for five documented submissions from 10th and 18th place: the lines cross, so the higher public run was the lower private one](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-18.webp)

The shake-up lesson came from writeups. A public "wall" around 0.86 to 0.88 hid progress for 3rd, 5th and 18th. 10th chose the run with lower public but higher validation (0.904) and gained 0.028 on private; 18th dropped its synthetic direction because public looked worse, though private was better. And identical adapters varied by up to about 1% between submissions: two or three puzzles of pure noise.

## 10. What did not work

The per-team sections list each team's failures; across them, four recur. RL and GRPO died on throughput and air-gapped notebooks (5th; Parmar at about 2 tokens per second). Focal loss and token reweighting lost to plain cross-entropy (2nd, 15th). Cold adapter averaging fell to the worst member or collapsed (10th, mspawar, 248th) while trained-from-soup averaging worked (5th). And traces with logical jumps, from cryptarithm shortcuts to terse CoT, were unlearnable (10th, 5th, 158th, 146th).

The pattern: anything that made the target less deterministic, or a step less locally derivable, lost. If you want RL anyway, [fine-tuning LLMs with GRPO](/blog/machine-learning/large-language-model/fine-tuning-llm-with-grpo) shows where it shines: when you do not have a solver, which is exactly the case this competition removed.

## 11. Lessons that transfer

1. **When decoding is greedy and you can write the policy, write it in code and teach it by SFT.** All 12 published teams did, and frontier models zero-shot scored 0.74 to 0.81 against 0.920.
2. **Optimise the worst token, not the average.** Measure first-token divergence or a perfect-trace rate, not just loss.
3. **Decide what to memorise and what to compute.** A recalled table plus a short in-trace search beats a long search.
4. **The tokenizer sets your budget.** Hex cut 1st's bit traces by 27.8%; a bad encoding broke 5th's model.
5. **Hold out real data and believe it over the public board.** 3rd, 5th, 10th and 18th document public scores that hid private gains.
6. **Your training stack is part of the model.** A lossy export cost 2nd eight points of bit accuracy.

### If you enter a competition like this

- Read the grader's decoding settings first; temperature 0 and a token cap redefine good training data.
- Write a solver per family and measure its coverage within the budget before any training loop.
- Generate synthetic data from fitted train statistics and keep train for validation.
- Audit traces mechanically for jumps and hidden compute, and count tokens under the real tokenizer.
- Round-trip the adapter through the grader's loader, and resubmit one adapter to measure your noise floor.

Compare [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) and [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) for free model choice and sampling, [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) and [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) for hidden-transformation puzzles, [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) for programs under a size budget, and the [Nemotron model family timeline](/blog/machine-learning/frontier-models/nemotron-model-family-timeline).

## References

**Competition**

- [NVIDIA Nemotron Model Reasoning Challenge: competition overview](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)
- [Metric bug thread (answers containing a closing brace)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/698106)

**Writeups by rank**

- 1st, NullSira: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution), [format-learning comment](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/709231)
- 2nd, vli: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-place-solution)
- 3rd, YS-L: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/3rd-place-solution)
- 4th, /make-no-mistakes: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/4th-place-solution)
- 5th, Domdolus Tolus: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/domdolus-tolus-solution)
- 6th, Alehandreus & Yurnero: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-public-6th-private-place-solution)
- 7th, Solved Bit Manipulation: [writeup (also arXiv 2606.23672)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/7th-place-solution-solving-bitmanipulation-via-st)
- 9th, Fate: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/9th-place-solution-human-auditable-cot)
- 10th, kansai-kanto-kaggler: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/10th-place-solution)
- 13th, Haraguchi-T: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/13th-place-solution)
- 15th, MAJ0RT0M: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/wip-lb15-extension-to-huikangs-progress-prize)
- 18th, Y | M | F: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/18th-solution-from-deterministic-solvers-to-learn)
- 8th, 11th, 12th, 14th, 16th, 17th, 19th, 20th: no writeup

**Writeups outside the top 20, by approach (private rank)**

- Base-code extensions and trace engineering: [25th, Tong Hui Kang](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/lb25-progress-prize-improvements), [109th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/heuristics-for-bit-cypher-and-equations), [127th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/public27-private135-approach), [158th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/i-solved-every-single-puzzle-and-it-still-wasnt), [252nd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/trace-format-engineering-and-svd-downsampled-lora), [3,491st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/solution-writeup-deterministic-solvers-trace-des)
- Synthetic data at scale: [88th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/92th-place-solution), [327th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/bronze-medal-solution-continued-lora-training-wit)
- Training recipe, loss and optimizer: [103rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/109-sft-on-synthetic-traces-with-muon), [171st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/how-far-can-verified-synthetic-data-go), [217th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/216th-private-950th-public-nemotron-reasoning-opt), [337th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/weighted-per-sequence-loss-a-nudge-phase), [346th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/345th-place-solution-for-the-nvidia-nemotron-model), [1,099th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/megatron-lora-fine-tuning-of-nemotron-3-nano-30b)
- Adapter selection, merging and packaging: [121st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/artifact-verification-and-lora-alpha-calibration-f), [156th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/164th-place-solution-nvidia-nemotron-reasoning-c), [373rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/bronze-solution-robust-lora-adapter-selection-and)
- RL and preference methods: [348th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/nvidia-nemotron-model-reasoning-challenge), [639th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/top-12-solution-active-control-curriculum-and-pre)
- Negative results and analysis: [146th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/solver-chatgpt-5-5-and-fable-traces-for-cryptari), [248th (forum post)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/708815), [310th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/309th-place-prefix-surgery), [1,413th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/ssr-reasoning-dataset-design), [2,424th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/token-level-logprob-analysis-of-a-rank-2551-finis), [mspawar](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/breaking-the-sft-ceiling-on-nemotron-3-nano-30b)

- Progress Prize, Tong Hui Kang: [SFT to maximize minimum logprob](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915), [bit manipulation thread](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690307), [base-model completions browser](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684212)

**Code**

- 1st, NullSira: [xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place)
- 2nd, vli: [livctr/nvidia-nemotron](https://github.com/livctr/nvidia-nemotron)
- 3rd, YS-L: [YS-L/nvidia-nemotron-reasoning-3rd-place-solution](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution)
- Progress Prize, Tong Hui Kang: [tonghuikang/nemotron](https://github.com/tonghuikang/nemotron)

**Papers and other sources**

- NVIDIA Technical Blog, 2026-07-14: [Lessons from the leaderboard: what 5,000 Kagglers taught us about improving AI reasoning](https://developer.nvidia.com/blog/lessons-from-the-leaderboard-what-5000-kagglers-taught-us-about-improving-ai-reasoning/)
- youkinasa: [signature-keyed tables](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/701981)
- kenshim: [memorised multiplication-table idea](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/703479)
- Komil Parmar: [GRPO rollout speed on Nemotron](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690161)
- Zhuang Jia: [zero-shot frontier-model comparison](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684283)
- [Slow Kaggle Blackwell training, "pay-to-play"](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/688461)
