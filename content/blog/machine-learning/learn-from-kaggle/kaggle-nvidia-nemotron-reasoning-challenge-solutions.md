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
readTime: 67
---

> **TL;DR.** The NVIDIA Nemotron Model Reasoning Challenge (March to June 2026) gave 4,185 teams the same frozen model, Nemotron-3-Nano-30B-A3B, and let them submit exactly one thing: a LoRA adapter of rank at most 32. Kaggle scored it with greedy vLLM decoding, a 7,680-token answer budget and accuracy on several hundred hidden puzzles. NullSira won with 0.920 by writing rule-based solvers, generating synthetic puzzles with deterministic solver traces (a 220,000-record main pool plus a 140,000-record continuation pool, of which 104,000 were actually trained on), and training the model to replay them. **Decisive lever: data, specifically trace design.** **The one lesson:** under greedy decoding, the best policy is one you write in code and teach by supervised fine-tuning; the art is deciding what the model memorises and what it computes inside the trace.

![The lever strip: of the five levers that decided Kaggle LLM competitions, the Nemotron challenge was decided by data, in the form of solver-written chain-of-thought traces](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-1.webp)

The strip above is the mental model for this post. Most Kaggle LLM competitions let you pick the model, so the field fights over which backbone fits the notebook. Here two levers were bolted down: the model was fixed and so was decoding. What was left was the text you trained on, and the top 20 turned into a contest of curriculum design for a machine that reads one token at a time and never gets a second sample.

In the [AIMO Progress Prize 3 post](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) everyone sampled many answers and voted. Here voting is impossible: temperature 0 gives you one trace. The series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), explains the format this post assumes.

## 1. The task in 60 seconds

![The Nemotron challenge budget card next to a redrawn toy bit-manipulation puzzle: five 8-bit input and output pairs and a query, with the hidden rule revealed underneath](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-2.webp)

The [competition](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge) ran from 2026-03-16 to 2026-06-15, hosted by NVIDIA with compute on Google Cloud G4 machines carrying RTX PRO 6000 Blackwell GPUs. Each puzzle shows a handful of input-output examples of a hidden transformation and asks for the output of one more input. `train.csv` held 9,500 labelled puzzles in seven families: bit manipulation on 8-bit strings (1,602 rows), symbol-encoded cryptarithms (823 rows: 659 "deduce", 164 "guess"), equations with numeric operators (732 rows: 596 deduce, 136 guess), text ciphers, Roman numerals, unit conversion and gravity. The hidden test was several hundred puzzles split 50/50 public and private; teams estimate about 250 in each half, which the host did not confirm in our sources.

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
| 18 | Y \| M \| F | 0.868 | 0.876 (8) | −10 | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/18th-solution-from-deterministic-solvers-to-learn) |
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

**Contradictions worth knowing.** Multi-stage training helped 1st, 3rd, 5th and 13th but not 2nd or 10th; adapter averaging was kept by 5th and 18th (5th could not separate its effect from trace changes) but sank 10th; hex won for 1st and 6th while 7th used one token per bit. The sections below show why each worked where it did.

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

### Inside the 1st-place repo

The writeup tells you what NullSira did. The [reproduction repository](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place) (MIT licence, 528 files) tells you how, and it holds something the writeup does not: 107 SFT experiment configs and 90 trace-generation configs, each with a one-line Japanese `# 目的:` ("purpose") comment. Read in order, they are a lab notebook. The team also published the final adapter as a [Kaggle Model](https://kaggle.com/models/refv00/nullsira-nemotron-lora-adapters) and the two trace pools as a [Kaggle dataset](https://kaggle.com/datasets/refv00/nullsira-nemotron-training-traces), so the result is reproducible down to the token.

**Where the data went.** The writeup's own table, per family:

| Family | Main samples | Main tokens | Extra pool samples | Extra pool tokens | Validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bit manipulation | 40,000 | 228.2M | 50,000 | 285.3M | 239 |
| Equation numeric | 10,000 | 41.9M | 10,000 | 42.1M | 109 |
| Cryptarithm | 120,000 | 484.1M | 40,000 | 160.9M | 124 |
| Text cipher | 20,000 | 67.0M | 10,000 | 33.5M | 237 |
| Numeral system | 10,000 | 9.7M | 10,000 | 9.7M | 236 |
| Unit conversion | 10,000 | 24.3M | 10,000 | 24.4M | 239 |
| Gravity | 10,000 | 35.0M | 10,000 | 34.9M | 240 |
| Total | 220,000 | 890.1M | 140,000 | 590.7M | 1,424 |

Two things jump out. Cryptarithm takes 55% of the main samples and 54% of the main tokens for a family that is roughly an eighth of the test, and the three families the base traces already solved perfectly (numerals, units, gravity) get 10,000 rows each, just enough to keep them from decaying. The allocation is by *difficulty of what must be memorised*, not by test share. A comment in the thread gives the reason for the cryptarithm volume: "around 40k samples was still unstable, and around 80k samples the model started to use candidate counts / candidate rows much more reliably" ([discussion 709231](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/709231)). A lookup table learned through SFT has a threshold, and below it the model half-remembers rows, which under greedy decoding is worse than not remembering them.

The configs add three facts the writeup leaves out. The final training set is **synthetic-only**: `train.csv` rows were removed from the SFT mix at step 102. Every record that needed a solver fallback, overflowed 7,680 tokens or disagreed with the answer was **skipped at generation** (`token_overflow_mode_train: skip`), so the model never saw a trace that does not fit the budget. And the continuation did not consume its pool: `max_steps: 6500` at an effective batch of 16 is 104,000 samples, 0.743 of the 140,000-record pool, a gap the team's own config 107 notes ("because sft/106 stopped at 0.743 epoch"). The LoRA also targets the routed experts (`target_parameters: [experts.up_proj, experts.down_proj]`), served by a 1,035-line custom packed-LoRA fast path; the writeup's module list omits this.

**The evolution, read off the configs.**

| Configs | What they were testing |
| --- | --- |
| 001 to 040 | Per-family trace formats on the 30B model: ten text-cipher formats (answer-only, word-by-word, char-by-char, confirmed-map and others), the base bit trace, then HEX bit traces |
| 041 to 057 | Engineering LoRA on the MoE experts: FlashAttention-2 against remote code, removing `lm_head` to isolate a degradation, the packed expert fast path, `lm_head` back with chunked "linear CE" |
| 058 to 077 | Cryptarithm trace formats: symbolic reducer, prefix traces, search-state traces, exhaustive traces for at most four unknowns, InfoSFT token weighting; pure-symbol pools up to 230,000 |
| 078 to 095 | Cheaper proxies on 4B models (Qwen3.5-4B and Nemotron-3-Nano-4B) as GRPO smoke-test seeds, a Nemotron-H `dt_bias` loader fix, cosine against linear against WSD schedules |
| 096 to 099 | The "small-row residual" cryptarithm traces, v5 and v6, back on 30B |
| 100 to 101 | Final mixed trace set v8 (120,000), then +20,000 bit catalog-repair traces |
| 102 to 104 | Synthetic-only 220,000; a batch-1, accumulation-16 rerun to cut peak memory; rerun again after fixing loss normalisation under gradient accumulation (104, the main run) |
| 105 to 106 | Continuation at LR 5e-5 **degraded**; restarted from 104 at LR 1e-5 for 6,500 steps (106, the submitted adapter) |

Read as a whole, about a third of the project was infrastructure (expert LoRA, loss chunking, loader bugs), a third was trying trace formats until one stuck, and the winning ideas arrived late: the bit catalog repair "came quite late, around one week before the end". The 103 to 104 rerun is the one most teams would have missed. Gradient accumulation with a per-micro-batch mean loss weights short and long traces differently from a true batch mean; with traces ranging from a few hundred to 7,680 tokens, that is a real bias, and they paid 119 GPU-hours to rerun once it was fixed.

**What the published scores say.** There is no ablation table in the repo or writeup; the milestones are scattered through the text, and I collect them here:

| Stage | Public | Private |
| --- | ---: | ---: |
| Crowd around the base-code recipe | about 0.86 to 0.87 | n/a |
| + cryptarithm signature catalog and DFS | 0.89 | 0.908 |
| + bit catalog repair and continuation (submitted) | 0.912 | 0.920 |
| Best unselected submission | n/a | 0.932 |

![NullSira's milestones on the private board: the crowd near 0.86, the signature catalog to 0.908, catalog repair plus continuation to 0.920, and an unselected 0.932, with one problem worth about 0.004](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-21.webp)

With roughly 250 private problems, one problem is about 0.004. The catalog step is worth about 12 problems over a typical 0.86 to 0.87 run, the repair and continuation about 3 more, and the gap between the submitted and the best unselected adapter another 3. So the single largest component is the cryptarithm catalog, and the last two steps are inside the range that, by the team's own account, "fluctuated heavily across nearby checkpoints". That is the honest reading: one large, real gain and two small ones whose size the private board cannot resolve.

**The code: the catalog is twenty lines.** From [`solver/equation_transformation_signature_catalog.py`](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place/blob/1082d409b124040540007a9591f43b6693eb7ff9/src/nvidia_nemotron_model_reasoning_challenge/solver/equation_transformation_signature_catalog.py#L178-L206) (MIT):

```python
def build_signature_candidate_index(
    *,
    rule_names: tuple[str, ...] | None = None,
) -> Mapping[str, tuple[SignatureCandidateRow, ...]]:
    """signature だけから rule 付き candidate 行を引く index を返す。"""

    effective_rule_names = rule_names or numeric24_non_join_rule_names()
    grouped_rows: dict[str, list[SignatureCandidateRow]] = defaultdict(list)
    for rule_name in effective_rule_names:
        for left_value in range(100):
            left = f"{left_value:02d}"
            for right_value in range(100):
                right = f"{right_value:02d}"
                row = candidate_row_for_rule(rule_name, left=left, right=right)
                if row is None:
                    continue
                grouped_rows[row.signature].append(row)

    rule_order = {rule_name: index for index, rule_name in enumerate(effective_rule_names)}
    index = {
        signature: tuple(
            sorted(
                rows,
                key=lambda row: (rule_order[row.rule_name], row.digits),
            )
        )
        for signature, rows in grouped_rows.items()
    }
    return MappingProxyType(index)
```

Line by line: the docstring says "return an index that looks up rule-tagged candidate rows from the signature alone". It defaults to the 22 non-join rules, brute-forces every two-digit left and right operand, and `candidate_row_for_rule` computes the output and relabels `left + right + output` by first occurrence (the `ABCCCDD` normalisation; a `-` sign is kept as its own marker). Rows are grouped by signature, then **sorted by rule order and digits**. That sort is the subtle part: it fixes the order in which the trace prints candidates, so it fixes the order the model memorises. A table recalled through next-token prediction has to be recalled in a canonical order, or the same signature would be taught two ways. The trace prints `rows N`, and that count drives anchor choice: the equation with the fewest candidates goes first, unless an eight-character signature has at most max(30, 2 × min) rows.

**The DFS: every rejection has a name.** From [`solver/equation_transformation_pure_symbol_small_row_residual.py`](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place/blob/1082d409b124040540007a9591f43b6693eb7ff9/src/nvidia_nemotron_model_reasoning_challenge/solver/equation_transformation_pure_symbol_small_row_residual.py#L1768-L1790):

```python
def _row_reject_reason(row: CandidateRow, table: EquationRowTable, state: SearchState) -> str | None:
    """row を state に追加できない理由を返す。"""

    eq = table.equation
    slot_name_by_symbol = dict(table.slot_name_pairs)
    fixed_rule = state.op_rule.get(eq.op)
    if fixed_rule is not None and fixed_rule != row.rule_name:
        return "op_rule"
    mode = _rule_mode(row.rule_name)
    if state.used_nonjoin_mode is not None and mode != state.used_nonjoin_mode:
        return "mode"
    group = _rule_group(row.rule_name)
    used_op = state.used_semantic_groups.get(group)
    if used_op is not None and used_op != eq.op:
        return "semantic_group"
    for symbol, digit in row.mapping:
        existing_digit = state.symbol_to_digit.get(symbol)
        if existing_digit is not None and existing_digit != digit:
            return f"{slot_name_by_symbol.get(symbol, symbol)}=digit"
        existing_symbol = state.digit_to_symbol.get(digit)
        if existing_symbol is not None and existing_symbol != symbol:
            return f"digit{digit}"
    return None
```

This runs for every candidate row inside the depth-first search. `op_rule`: an operator already bound to a rule cannot take another. `mode` is Observation 1 in code: once any non-join row fixes normal or flipped mode, rows of the other mode die. `semantic_group` is Observation 2: a group (add, sub, mul) already claimed by one operator is off-limits to a second. The last loop keeps symbol-to-digit a function and digit-to-symbol injective. The design choice that matters for a model is the return type: a **short string**, rendered into the trace as a line like `mul reject mode`. The model never has to infer why a branch died; the reason is a token it copies. That is the 4th-place "no hidden compute" rule implemented as a function signature.

![A worked DFS from the 1st-place trace format: the anchor equation's catalog rows are tried in order, each rejected row is printed with its reason (mode, semantic group, digit clash), and the surviving row binds the operator](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-22.webp)

**The bit repair: check the neighbours.** From [`generate/easy_reasoning.py`](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place/blob/1082d409b124040540007a9591f43b6693eb7ff9/src/nvidia_nemotron_model_reasoning_challenge/generate/easy_reasoning.py#L1871-L1895):

```python
    examples = _extract_bit_catalog_examples(blocks)
    accepted_vector: tuple[str, ...] | None = None
    accepted_answer: str | None = None
    for vector_index, vector in enumerate(catalog_vectors, start=2):
        rows: list[tuple[int, bool]] = []
        accepted = True
        for bit_index, op in enumerate(vector):
            is_match = _bit_catalog_op_matches_examples(op, bit_index, examples)
            rows.append((bit_index, is_match))
            if not is_match:
                accepted = False
                break
        checks.append(
            BitCatalogRepairCheck(
                vector_index=vector_index,
                is_selected=False,
                in_catalog=None,
                rows=tuple(rows),
                accepted=accepted,
            )
        )
        if accepted:
            accepted_vector = vector
            accepted_answer = _apply_bit_catalog_vector(question_bits, vector) if question_bits is not None else None
            break
```

The loop only runs when the per-bit solver's chosen eight-rule vector, `v1`, is *not* one of the 5,238 valid sequences in the catalog. `catalog_vectors` holds the 31 nearest catalog members (`v2` to `v32`), ranked by mismatches on the non-default slots, then by more matches, then by lower operator complexity. Each candidate is checked bit by bit against every example and abandoned at the first failing bit, which is the `Check v2 ... 3 no` line in the trace; every check is recorded so the trace shows the whole verification; the first vector that passes all eight bits is applied to the query. The insight is the prior: real generators produce only certain rule combinations, so a per-bit solution that is not in the catalog is evidence of a wrong bit, and the fix is the nearest legal neighbour. The 40,000 bit traces in the main set were kept only where the repaired answer matched ground truth.

**What failed, from the configs and thread.** A higher-LR continuation (config 105, LR 5e-5) degraded and was rerun at 1e-5. Early HEX traces lost accuracy until more HEX data won it back. Modular-arithmetic and inequality filters for first-equation candidates were "difficult to pack ... into a short trace" and gave no large gain, so the catalog replaced them. Operator priors helped equation numeric but not cryptarithm. Trace-marker loss upweighting, InfoSFT token weighting, linear and WSD schedules, GRPO seed adapters on 4B proxies and `train.csv` rows in SFT all appear in configs and none survived into the final. A commenter also noted that vLLM does not apply the `lm_head` part of a LoRA, so that slice of their adapter was likely inert at evaluation; the team did not reply.

**Compute.** One personally owned workstation: one RTX PRO 6000 Blackwell (96 GB), a Ryzen 9 9950X3D, 128 GB RAM, Ubuntu on WSL2. About 3 hours to generate all data and traces, 119 hours for the main run and 51 for the continuation, roughly 170 GPU-hours for the final adapter, at about 2.3 hours per 20M completion tokens. With no spare GPU for local evaluation during training, they used the public board as a noisy checkpoint signal and only later confirmed local validation tracked it.

**Assessment.** The real source of the win is one idea, the signature catalog, worth about 12 problems on its own and visible in their milestones; the rest is careful engineering that each added a problem or two. The catalog is not cryptarithm-specific in spirit: whenever a search's first step is expensive and its inputs fall into a finite set of shapes, you can precompute shape to candidates offline and teach the model to recall the row, then let the trace verify. What is competition-specific is the finite shape space (two-digit operands, 22 rules). Fragility is real: the team's own checkpoints swung by several problems, their best private score was unselected, and the cryptarithm solver itself covers only 42.94% of deduce puzzles, so the margin over 2nd (0.920 against 0.908, three problems) comes almost entirely from a family where both finished well below the ceiling. Compared with YS-L's two-stage recall-then-solve (3rd), NullSira taught the table and its use in one pass and paid for it in volume, 120,000 cryptarithm traces; YS-L's separation is the cleaner recipe, NullSira's is the one that was ready in time.

## 7. 2nd to 10th in depth

### 2nd: vli (Victor Li, solo, 0.908, from public 5th)

**What.** Victor Li, a PhD student at NYU, entered "primarily to gain a deeper understanding of LoRA fine-tuning and training infrastructure" and named three ingredients: rapid iteration, discipline in uncovering the data-generation process, and clean traces. He reverse-engineered the generators, so all 57,600 training examples (159,336,343 tokens) were synthetic and the whole of `train.csv` became validation. His [repository](https://github.com/livctr/nvidia-nemotron) (MIT) holds every generator (`*_syn.py`), every trace writer (`*_cot.py`), both training backends, the adapter extractor and a folder of `scripts/discovery` notes in which Claude wrote analysis scripts for each hypothesis; the adapter is a [Kaggle Model](https://kaggle.com/models/victorlifire/nvidia-nemotron-model-reasoning-challenge-lora).

| Family | Rows | Solver trace accuracy | LoRA trace accuracy |
| --- | ---: | ---: | ---: |
| Text cipher | 1,576 | 1.0000 | 0.9981 |
| Roman numeral | 1,576 | 1.0000 | 1.0000 |
| Unit conversion | 1,594 | 1.0000 | 1.0000 |
| Gravity | 1,597 | 1.0000 | 1.0000 |
| Equation numeric | 732 | 0.8784 | 0.8770 |
| Cryptarithm | 823 | 0.0960 | 0.0960 |
| Bit manipulation | 1,602 | 0.9906 | 0.9732 |
| Overall | 9,500 | 0.9107 | 0.9074 |

The table is the whole strategy in one view: six families at or near their solver ceiling and the model within 0.3 points of its teacher, and one family, cryptarithm, deliberately left at 9.6%. His budget arithmetic explains why: a brute-force symbol search costs at least seven tokens per check, so 7,680 tokens allow about 1,100 checks, which covers at most six distinct symbols (6! = 720, 7! = 5,040), and only two of 823 cryptarithm problems have six or fewer.

**The reverse-engineered bit grammar.** His writeup and code reconstruct the generator: 21 atoms (rotate, shift left, shift right by 1 to 7), six binary operators, and six families with their measured shares: single atom 9.1%, one operator 51.6%, two operators in two shapes 18.7%, majority 12.4%, choice 4.7%, a third two-operator shape 3.5%. From [`bit_manipulation_syn.py`](https://github.com/livctr/nvidia-nemotron/blob/597dcaaa9e7aebe81b61092260f9f1343c5a2fcc/nemotron/data/main/bit_manipulation_syn.py#L221-L243) (MIT):

```python
def _enumerate_family_rules(key: str) -> List[str]:
    S = _SHIFTS
    if key == "no_op":
        return [f"{f}{n}" for f in ("ROT", "SHL", "SHR") for n in S]
    if key == "one_op":
        return ([f"ROT{b} {op} SHL{a}" for b in S for a in S for op in _OPS6]
                + [f"ROT{b} {op} SHR{c}" for b in S for c in S for op in _OPS6]
                + [f"SHL{a} XOR SHR{c}" for a in S for c in S])
    if key == "two_op":
        return [s for a in S for b in S for c in S for s in
                (f"(SHL{a} XORNOT ROT{b}) OR SHR{c}",
                 f"(SHR{c} ORNOT ROT{b}) XOR SHL{a}")]
    if key == "majority":
        return [f"Maj(SHL{a}, ROT{b}, SHR{c})" for a in S for b in S for c in S]
    if key == "choice":
        return [f"Ch(SHL{a}, SHR{c}, ROT{b})" for a in S for b in S for c in S]
    raise ValueError(f"no grammar enumeration for family key {key!r}")
```

(Docstring trimmed.) `_SHIFTS` is `range(1, 8)`: amounts of zero are excluded, which is a hypothesis about the generator, and it is what keeps the corner bits at most second-order. `no_op` is 3 × 7 = 21 rules. `one_op` pairs a rotation with a left or right shift under one of six operators (2 × 7 × 7 × 6 = 588) plus the 49 `SHL XOR SHR` rules, 637 in all. Notice the grammar never combines two shifts except by XOR, and the rotation is otherwise always present; that shared rotation amount is what ties the left, middle and right regions of the byte together in his trace. `two_op` has exactly two shapes per (a, b, c), 686 rules; majority and choice have 343 each. The docstring adds that strings are not deduplicated by truth table, so a draw like a = b genuinely produces a simpler function, a "degeneracy drift" his final config measures: a base mix of 36% choice resolves to only 15.1% genuine choice puzzles, because about 57% of choice draws collapse into simpler families. Matching the *resolved* mix to `train.csv`, not the nominal one, is the kind of detail that separates a generator that looks right from one that is right.

![2nd place's reverse-engineered bit grammar: an output byte split into left, middle and right regions, with the shift-left atom reading only the left five columns, the shift-right atom only the right six, and the rotation atom every column, so the shared rotation links all three regions](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-26.webp)

**The adapter path, and a bug kept on purpose.**

![2nd place: the same data through two LoRA export paths, lossy SVD conversion at 0.81 bit accuracy against an exact Megatron-Bridge mapping at 0.89](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-10.webp)

Tinker's LoRA needed a lossy SVD to become the PEFT format vLLM loads; switching to Megatron-Bridge, which maps weights exactly, raised bit accuracy from 0.81 to 0.89 with nothing else changed. But Megatron trains one LoRA on a fused `linear_qkv`, and vLLM wants separate `q_proj`, `k_proj` and `v_proj`. From [`mbridge_peft_extract.py`](https://github.com/livctr/nvidia-nemotron/blob/597dcaaa9e7aebe81b61092260f9f1343c5a2fcc/nemotron/submit/mbridge_peft_extract.py#L304-L323):

```python
    if layer_subkey == f"self_attention.linear_qkv.adapter.{linear_role}":
        if role == "A":
            # safetensors forbids shared memory between tensors, so clone.
            for p in ("q_proj", "k_proj", "v_proj"):
                out[_pair_key(f"mixer.{p}", "A")] = value.clone()
        else:
            q_dim, k_dim, v_dim = qkv_dims
            expected = q_dim + k_dim + v_dim
            if value.shape[0] != expected:
                raise ValueError(
                    f"linear_qkv.lora_B row count {value.shape[0]} != "
                    f"q+k+v {expected} (q={q_dim}, k={k_dim}, v={v_dim})"
                )
            q_rows = value[:q_dim, :]
            k_rows = value[q_dim : q_dim + k_dim, :]
            v_rows = value[q_dim + k_dim : q_dim + k_dim + v_dim, :]
            out[_pair_key("mixer.q_proj", "B")] = q_rows.contiguous()
            out[_pair_key("mixer.k_proj", "B")] = k_rows.contiguous()
            out[_pair_key("mixer.v_proj", "B")] = v_rows.contiguous()
        return out
```

The down-projection A sees the same input for q, k and v, so it is cloned three times. The up-projection B is split by rows, and the bug is right there: the slices assume a contiguous `[all q | all k | all v]` layout, while Megatron interleaves rows per grouped-query head group. The shipped adapter therefore fed some attention LoRA rows to the wrong heads. He found it late, fixed it (public 0.884 to 0.880, private unchanged at 0.908), and kept the buggy slice in the repo so it reproduces what was submitted. His reading is that most of the adaptation lives in the MoE and Mamba layers, so scrambled attention LoRA barely mattered. That is consistent with every top team's result that the attention projections are the least important LoRA targets in this hybrid model; it is also a warning that "validation is high" does not prove the adapter loaded the way you think.

**Training.** One epoch, LR 2e-4 to 1e-5 cosine without warmup, packed 8,192-token sequences, global batch 12 packs, LoRA r 32, α 32, dropout 0.05 on attention, Mamba in and out projections, MoE FC layers and the output layer, plain cross-entropy, four A100 80 GB GPUs, about 15M tokens per hour: 11 hours to train and 4 to validate on Kaggle. Expert parallelism of 4 tiled the per-expert LoRA so that only 32 distinct adapters served 128 experts, about a quarter of the intended capacity (roughly 880M to 220M free parameters), yet the model still came within 0.3 points of its solver. He reports "large diminishing returns after around 80M tokens" and believes half the data would have placed 2nd. Training the output layer was "extremely important", especially for rare tokens such as the non-ASCII vertical-bar delimiter he used in cryptarithm traces. The data mix evolved across four documented versions in [`configs/final.yaml`](https://github.com/livctr/nvidia-nemotron/blob/main/configs/final.yaml), for example bit manipulation 1,602 to 6,000 to 7,200 to 10,800 and equation numeric 732 to 2,400 to 6,000 to 9,000.

**What did not help.** Focal loss, token reweighting and multi-stage schedules never "convincingly beat standard LoRA SFT"; Tinker's export cost 8 bit points; a self-correction "confusion" knob for cipher traces shipped switched off. The cipher error-correction loop that did ship raised cipher from about 98.5% to 99.5% at equal data.

**Assessment.** The real source of 2nd place is the bit grammar: he moved bit manipulation from the base solver's 85% to 99.06% by finding the generator, and then he got out of the way by keeping training plain. The Megatron-Bridge switch carried 8 bit points and is the most transferable lesson for anyone shipping adapters: measure the exported artefact, not the training checkpoint. Compared with 1st, the difference is almost entirely cryptarithm (9.6% against 38%), three private problems; he chose not to fight a family his budget arithmetic said was out of reach, and the result says that was nearly right.

### 3rd: YS-L (solo, 0.900, from public 42nd)

**What.** Traces "without any hidden deduction or jumps": a minimal numeric solver with better guessing, hex-compacted bit traces with majority search, and a CSP-style cryptarithm solver with multiplication patterns and backtracking that solved 24.2% within budget. The distinctive move was **two-stage training**: stage 1 taught only recall, with drill prompts like `<RECALL_DOMAINS> sig=… type=…`; stage 2 started from that LoRA and trained full traces with 3,000 drills mixed in so the memory did not decay.

![3rd place: training recall first and full traces second solved 7 of 11 cryptarithms against 0 of 11 for direct training, and 16 of 17 against 12 of 17 on the final mix](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-11.webp)

**Why it worked.** A trace that must both recall a table row and search with it asks the model to learn two skills from one loss; separating them lets the second stage assume the first. **How.** Hui Kang's loop with cut cross-entropy, rank 32 and α 32 in fp32 including `lm_head`, MoE weights untied, and an **effective batch of 4** (larger batches under-trained): 25.2 hours for stage 1 and 32.7 for stage 2 on one RTX PRO 6000. He validated on a 954-row holdout and tracked a "perfect-trace rate". **What it bought:** private 0.900 against 0.888 for direct training, and a reason to ignore the board: "the wall at 0.86 is clearly visible on the public LB". One of his 0.85-public submissions was 0.90 private.

**Inside the repo.** YS-L published a [reproducible solution](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution) (code MIT, docs CC BY 4.0, with a `NOTICE` crediting Hui Kang's training notebook and bit solver and llkh0a's traces for gravity and units). It makes the two stages concrete:

| Setting | Stage 1: memorise | Stage 2: solve |
| --- | --- | --- |
| Data | cryptarithm pattern drill only | bit (hex-tail traces), cipher, numeric, gravity, unit, numeral (weight 0.6), 48,000 cryptarithm traces |
| Starts from | base model | Stage 1 LoRA |
| Epochs | 5 | 1 |
| Batch / accumulation | 8 / 1 | 4 / 1 |
| Recall replay | n/a | 3,000 drill examples × 16 blocks |
| Runtime on one RTX PRO 6000 | 25.2 h | 32.7 h |

Both stages share LR 2e-4 with linear decay, Adam β2 0.95, LoRA r 32 and α 32 held in fp32, a manually added `lm_head` LoRA, completion-only Cut Cross-Entropy, experts untied, and a 954-row stratified validation split excluded from training. The pattern memory is a JSON artifact of 3,914 operand-and-result signatures, of which 3,678 have at least one of six multiplicative types (`a*b`, `a*b+1`, `a*b-1`, each normal or reversed); two recall kinds per (signature, type) give 44,136 drill rows by my count from the artifact, each capped at 48 rows. The drill format, from [`cryptarithm_pattern_drill.py`](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution/blob/e37af3928a8f511e248dd94bb80fb9e109ab1531/src/dataset/cryptarithm_pattern_drill.py#L82-L104) (MIT):

```python
def format_recall_block(tag: str, key: RecallKey, completion: str) -> str:
    return f"<{tag}>\n{format_recall_request(key)}\n{completion}\n</{tag}>"


def format_domain_completion(signature_key: str, candidates: list[dict]) -> str:
    if not candidates:
        return "none"
    domains = get_candidate_domains(candidates)
    lines = []
    for symbol in get_signature_symbols(signature_key):
        values = format_domain_values(domains.get(symbol, set()))
        lines.append(f"{symbol} {values}")
    return "\n".join(lines)


def format_row_completion(signature_key: str, candidates: list[dict]) -> str:
    if not candidates:
        return "none"
    signature_symbols = get_signature_symbols(signature_key)
    return "\n".join(
        "".join(candidate["mapping"][symbol] for symbol in signature_symbols)
        for candidate in candidates
    )
```

`format_recall_block` wraps one memory item as an opening tag, a request line such as `sig=ab,cd,ef type=...`, the payload and a closing tag. `format_domain_completion` (the `RECALL_DOMAINS` kind) lists, for each abstract symbol of the signature, the set of digits it can take across every valid assignment; `format_row_completion` (`RECALL_ROWS`) lists each valid assignment as a compact digit string. The detail that makes the design work is in the solver: the Stage 2 trace emits **exactly the same block syntax** when it recalls, so Stage 1 trains the very lines Stage 2 later writes, and the drill prompt is a fixed string ("Recall cryptarithm pattern memory."), so the adapter learns a lookup keyed only by the request line.

![3rd place's two stages on one signature: Stage 1 drills a RECALL_DOMAINS block and a RECALL_ROWS block for the pattern ab,cd,ef; Stage 2's solve trace emits the same blocks, then joins candidates across examples and rejects conflicting digit maps](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-30.webp)

The search that uses the memory is a depth-first join, from [`cryptarithm_pattern.py`](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution/blob/e37af3928a8f511e248dd94bb80fb9e109ab1531/src/solver/cryptarithm_pattern.py#L1382-L1393):

```python
def is_conflict(mapping_1: dict[str, str], mapping_2: dict[str, str]) -> bool:
    common_keys = set(mapping_1.keys()).intersection(mapping_2.keys())
    for k in common_keys:
        if mapping_1[k] != mapping_2[k]:
            return True
    inv_mapping_1 = {v: k for k, v in mapping_1.items()}
    inv_mapping_2 = {v: k for k, v in mapping_2.items()}
    common_inv_keys = set(inv_mapping_1.keys()).intersection(inv_mapping_2.keys())
    for k in common_inv_keys:
        if inv_mapping_1[k] != inv_mapping_2[k]:
            return True
    return False
```

Two partial symbol-to-digit maps conflict if a shared symbol has different digits, or if a shared digit is claimed by different symbols: the all-different constraint of a cryptarithm, checked in both directions. The caller walks the examples in order, keeps only recalled candidates consistent with the map built so far, merges and recurses, yielding every complete consistent "anchor"; reversed types are tried before normal ones "since it's more common". The module header states the rule that ties it to trainability: the solver may only search candidates that are also printed in the trace, joins are capped at 100 filtered combinations, and a trace must never say "omitted". This is NullSira's catalog idea arrived at independently, with two differences: YS-L memorises digit *domains* as well as rows, which prunes before the join, and he teaches the table in a separate stage.

**Assessment.** The two-stage design is the cleanest answer in the field to the question the winner posed. NullSira needed about 80,000 cryptarithm traces before the model used its memorised rows reliably; YS-L's writeup shows recall-first training solving 7 of 11 held-out cryptarithms against 0 of 11 for direct training, at a cost of 25 extra GPU-hours. The ablation is small (11 and 17 puzzles), so read it as direction, not size. What it does not fix is coverage: his solver reached 24.2% of cryptarithms within budget against NullSira's 42.9%, and that gap, plus a little bit coverage, accounts for most of the five private problems (0.920 against 0.900) between them. The repo is the best starting point in this competition for anyone who wants to teach a model a lookup table and then a procedure that uses it.

### 4th: /make-no-mistakes (Dipam Chakraborty, solo, 0.900, public 3rd)

**What.** He made learnability a testable property of a trace, with five rules: no hidden compute; locality (each line computable from the 10 to 20 lines above it, or a verbatim copy of a named line); causal consistency ("if only the winner gets a special verification block, the model learns 'decide first, decorate later'"); reference integrity (cite only names already written); few, uniform rules. Scripts measured each line's token distance to its farthest source line. There is no GitHub repo; the code release is a Kaggle dataset, [nemotron-final-v1-tokens](https://www.kaggle.com/datasets/dipamc77/nemotron-final-v1-tokens), holding the trace generators (`reasoners_v5/*.py`) and the tokenised corpus, plus the [training notebook](https://www.kaggle.com/code/dipamc77/nemotron-training-final). Neither declares a licence, so I quote short excerpts with attribution.

![4th place: a trainable trace in which every line points back to lines just above it, against a bad trace whose step depends on hidden or far-away work](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-12.webp)

**Why it fit, and the metric that made it measurable.** Under greedy decoding a token the model must guess is a token that can derail it, and a locality violation is exactly such a token. Instead of waiting for generations, he measured **first-token divergence** at training time: teacher-force a held-out trace, find the first position where the model's argmax differs from the gold token. From the training notebook:

```python
        if labels is not None and TRACK_FIRST_ARGMAX_MISS:
            with torch.no_grad():
                B, T, _ = hidden_states.shape
                argmax_mismatch = torch.zeros(
                    B, T, dtype=torch.bool, device=hidden_states.device
                )
                for s in range(0, T, ARGMAX_CHUNK_SIZE):
                    e = min(s + ARGMAX_CHUNK_SIZE, T)
                    chunk_logits = torch.matmul(
                        hidden_states[:, s:e, :], lm_weight.t()
                    )
                    argmax_mismatch[:, s:e] = (
                        chunk_logits.argmax(dim=-1) != labels[:, s:e]
                    )
```

The loss uses Cut Cross-Entropy, which never materialises the full logit matrix, so the metric computes logits in 128-token chunks from the hidden states and the LoRA-merged `lm_head` weight, compares each chunk's argmax with the label and records a boolean per position. Downstream code takes the first `True` per sequence. A teacher-forced trace with no miss *is* a greedy generation that reproduces the gold, so this is a cheap, exact proxy for the thing the metric scores; he reports that "an 80% exactly meant over 95% generation match". It ran every 50 steps on 60 examples per family, alongside the mean and minimum log-prob. Claude (Opus 4.8), which wrote essentially all his code, read a viewer that diffed output against gold: "train, diff, classify, reformat, retrain", about an hour a cycle.

**The bit reasoner.** Beyond one- and two-operator rules, every bit puzzle fit five three-input templates: majority, choice and three internal variants he called M5, C3 and C4, searched as a seven-tier ladder (one operator, two operators, Maj, Ch, M5, C3, C4; first tier with a fit wins). Brute force over 343 (a, b, c) triples per template did not fit the budget, so the trace builds **anchor tables**: at output bit 7 every left shift has fallen off, so that bit is a two-variable function of the right-shift and rotation source columns, and at bit 0 every right shift has. From `reasoners_v5/bit_manipulation_anchor.py`:

```python
        for i, s in enumerate(self.sources):
            for t in self.sources[i:]:
                quad = ["-"] * 4
                cells: List[str] = []
                for u, v, o in zip(in_cols[s], in_cols[t], out_col):
                    q = (int(u) << 1) | int(v)
                    cells.append(f"{u}{v}:{o}")
                    if quad[q] == "-":
                        quad[q] = o
                    elif quad[q] != o:
                        quad[q] = "*"
                pat = "".join(quad)
```

For each pair of candidate source columns (s, t) it walks the examples, files each observed output bit into one of four quadrants indexed by the input pair (00, 01, 10, 11), and prints every cell as `uv:o` so the summary is readable from the line just written. A quadrant seen with two different outputs becomes `*`, meaning this pair cannot explain the output. The four-character pattern, such as `11-1` with `-` for an unseen quadrant, is then tagged with the two-variable functions it fits; the column pair converts directly into shift amounts. Joining the bit-7 and bit-0 tables on the shared rotation amount leaves "a handful of (a, b, c) candidates per template instead of 343", each verified line by line and abandoned at the first wrong bit.

![4th place's anchor table on a toy: at output bit 7 the shift-left atom is dead, so pairs of input columns are scanned into four quadrants, a conflicting quadrant marks the pair dead, and the surviving pattern names both the function and the shift amounts](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-27.webp)

The reasoner solves 1,593 of 1,602 bit puzzles (99.4%) *before training*, with traces of 4,148 tokens on average, about 4,600 at p95 and 6,739 at most; the nine misses are underdetermined. Two earlier designs were dropped: a "partial solve" trace that inferred operands from per-bit deductions (about 93% solve rate, "had trainability issues", though "using this alone was enough to achieve a gold") and shift-amount counting, which "never worked as a trainable trace".

**Training and data.** Base code from Hui Kang, LoRA r 32, α 32 on attention, MLP, Mamba projections and `lm_head`, experts **untied** (the notebook has a Tinker-style tie switch, set off), batch 16 in micro-batches of 4, LR 2e-4 cosine with 5% warmup, a floor at 25% and a final cooldown, Cut Cross-Entropy, and only traces whose boxed answer matched the label (`ONLY_CORRECT=1`). The sample table:

| Family | Original | Generated | Total |
| --- | ---: | ---: | ---: |
| Bit manipulation | 2,000 | 6,500 | 8,500 |
| Cipher | 2,000 | 2,400 | 4,400 |
| Cryptarithm deduce + guess | 200 | 1,600 | 1,800 |
| Equation deduce + guess | 1,100 | 4,200 | 5,300 |
| Gravity, numeral, unit | 4,800 | 2,900 | 7,700 |
| Total | 10,100 | 17,600 | 27,700 |

The counts include repeats of the 9,500 originals, which is why the writeup's text says "9,500 curated plus 15,000 synthetic" and the table says 27,700 samples. About 11 hours on one RTX PRO 6000 to reach a 99% bit solve rate, though "training on the same dataset for 5 hours should still achieve 0.89 private"; about USD 120 in total. A third party, Bobber Cheng, [reproduced it](https://www.kaggle.com/datasets/bobber/gb10-vast-parity-nemotron-final-checkpoints) at public 0.888 and private 0.896 in about 10 hours on an RTX PRO 6000, a useful measure of run-to-run variance (one problem).

**Assessment.** The real gain is the bit reasoner: 99.4% at under 5,000 tokens is the best coverage-per-token in the field, and the anchor-table trick is the reason it fits. The trainability rules are what made a 27,700-sample, 11-hour run enough; his claim that traces designed this way pass 95% with about 2,500 examples where the base traces stalled near 82% is the strongest evidence in the competition that trace format, not data volume, sets the learning rate of a skill. The first-argmax-miss metric is the most transferable tool in this post: any team doing SFT for greedy decoding should track it. Weakness: cryptarithm was left at the base traces plus a glyph prior, so like 2nd he lost the race in the family the winner won.

### 5th: Domdolus Tolus (five people, 0.896, public 4th)

**What.** No `train.csv` row in training. Each family got an "infinite" generator matched to train statistics (gravity g from 4.9 to 19.6, conversion multipliers 0.05 to 20, cipher limited to the roughly 80-word vocabulary and four sentence templates, numerals 1 to 100), and train was only validation. Their writeup, "Jack of Trades, Loser of Cryptarithm", is the most data-rich in the top ten, with per-iteration tables for all 15 training rounds; the code is a 24-cell [master notebook](https://www.kaggle.com/code/darrenamadeusmartin/domdolus-tolus-nemotron), the final adapter is a [Kaggle dataset](https://www.kaggle.com/datasets/darrenamadeusmartin/domdolus-tolus-nemotron-final), and their sample traces sit in a [GitHub assets repo](https://github.com/GMDA60/nemotron-assets).

![5th place: six sequential fine-tunes, then soups where each new level is trained from the last soup and averaged with it, then three models averaged into the final adapter](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-13.webp)

**How the bit trace evolved, in four versions.** (1) Five bits packed into two letters, ten examples, a `11111111` fallback: "very poor", the model hallucinated rules or printed the fallback. (2) Spaced letter tokens, no fallback: still poor; their conclusion was that "encoding is breaking the model completely". (3) Raw bits, only the first 7 examples (about 94% of puzzles are still pinned down), no ternary search (middle bits inferred from prefix and suffix pairs), candidates grouped by shift length. (4) Prune the continuation table stored in a pickle from about 140 continuations and 7,500 sequences to the 30 and 1,500 that `train.csv` actually needs, which brought bits near their 94% target. Version 1 to 2 is the same lesson as 7th place's single-bit tokens: compressing bits into letters breaks a model that has to reason column by column.

**The 15 iterations, from their tables.** Validation accuracy on all 9,500 rows, with public and private where submitted:

| Iteration | 1 | 2 | 4 | 5 | 6 | 8 | 10 | 11 | 13 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bit (%) | 42.8 | 58.4 | 76.1 | 89.3 | 83.8 | 91.4 | 93.6 | 92.2 | 94.3 | 94.7 |
| Equation (%) | 80.7 | 82.8 | 85.0 | 81.7 | 84.3 | 85.2 | 86.3 | 88.4 | 92.2 | 93.0 |
| Validation (%) | 79.0 | 83.1 | 86.0 | 88.3 | 87.7 | 89.3 | 89.7 | 89.6 | 90.3 | 90.4 |
| Public | 78.4 | 84.0 | 86.4 | 86.4 | 87.2 | 88.0 | 88.0 | 88.8 | 88.4 | 88.0 |
| Private | 82.8 | 85.6 | 86.8 | 87.6 | 89.2 | 88.8 | 89.6 | 89.6 | 89.6 | 90.0 |

![5th place's 15 training iterations: validation climbs from 79.0 to 90.4 and private from 82.8 to 90.0, while public flattens near 88 after iteration 8](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-28.webp)

Read it as three phases. Iterations 1 to 6 were plain sequential SFT at high LR and carried almost the whole gain: validation 79.0 to 87.7, private 82.8 to 89.2, with the bit trace rewrite showing as the jump from 54% (iteration 3) to 76% and 89% (iterations 4 and 5). Phase 2 (iterations 7 to 10) trained each level on top of the last and averaged it with the previous soup; phase 3 (11 to 15) forked three sibling runs with different problem sets from one soup and averaged them, with equation volume raised to 24,000 to 30,000 per round. Phases 2 and 3 together added 2.7 validation points and 0.8 private, mostly equation (84.3 to 93.0). Public stalled near 88 the whole time while private kept rising, which is the clearest public-versus-private divergence any team documented. Note that their public and private numbers are the best of five resubmissions, not single runs.

**The soup, in code.** From the notebook's merge cell:

```python
WEIGHTS = {name: 1/n for name in ZIPS}  # equal weight, sums to 1.0
adapters = {name: load_file(os.path.join(extract_dirs[name], "adapter_model.safetensors"))
            for name in WEIGHTS}
key_sets = [set(a.keys()) for a in adapters.values()]
assert all(ks == key_sets[0] for ks in key_sets), "Key mismatch across adapters!"
keys = key_sets[0]
souped = {}
for k in keys:
    acc = sum(WEIGHTS[name] * adapters[name][k].float() for name in WEIGHTS)
    souped[k] = acc.to(torch.bfloat16)
```

(Condensed.) Each of the n adapters gets weight 1/n (n = 2 in phase 2, 3 in phase 3); key sets must match exactly; every tensor is averaged in fp32 and cast back to bf16. The subtle point is that `lora_A` and `lora_B` are averaged **separately**, so the merged update is (mean B)(mean A), not the mean of the products B·A. That is only sensible because every adapter in a soup shares an ancestor, so their A and B bases stay roughly aligned; averaging two independently initialised LoRAs this way would mostly cancel. It explains why 10th place's seed soups of independent runs "degraded to the level of the worst member" while 5th's soups of related runs did not.

**What did not work.** Short traces (final deduction plus a brief proof), even with 250,000 examples, "failed miserably". Pseudo-GRPO via five rounds of iterated DPO could not learn even easy bit problems, and real GRPO on Kaggle hit compile errors and OOM. Unsloth 4-bit plus packing on about 100,000 examples "failed to learn" until they switched to Hui Kang's trainer without quantisation or packing. DoRA gave lower loss but vLLM rejects it and conversion was lossy. Their own cryptarithm trace taught the model only concatenation, so they fell back to the base trace (oracle 7.9%). Training settings: r 32, α 32, LR 1e-4 to 2e-4 linear, clip 1.0, experts **tied** Tinker-style, about 2 billion tokens in total, all on Kaggle through its CLI with about USD 100 of Colab Pro.

**Assessment.** The source of their gain is the generator plus the bit trace rewrite, both in phase 1; they say themselves that "even without averaging LoRA, the same score could arguably be achieved with our CoT format and standard SFT", because trace changes and soups landed together and were never separated. The soup's value is variance reduction, picking a stable adapter in a competition where resubmissions moved by a problem or two. They chose the steadier adapter (88.8 public, 89.6 private three times in five) over the highest-validation one, which scored 90.0 private: the right call by their information, one problem short.

### 6th: Alehandreus & Yurnero (0.896, public 2nd)

**What.** Validation first. All 9,500 train rows were validation, ten times a usual holdout, which forced an all-synthetic training set, and the public board became a per-family instrument. Their [repository](https://github.com/Alehandreus/nvidia-nemotron) (not linked from the writeup; no licence file, so excerpts are short and attributed) has every reasoner, the corpus configs for both final checkpoints and a Tinker-to-vLLM converter. The [NVIDIA retrospective](https://developer.nvidia.com/blog/lessons-from-the-leaderboard-what-5000-kagglers-taught-us-about-improving-ai-reasoning/) singled out their writeup for treating validation "as a core part of the solution".

![6th place: in a probe submission only one family is answered and every other family answers DUMMY, so the public score measures that family alone](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-14.webp)

**The probe, in code.** The core of `reasoners/dummy.py` (import line trimmed):

```python
IS_DUMMY = True
_MSG = "I will ignore this problem."

def _dummy(problem) -> str:
    return f"{_MSG}\n\\boxed{{DUMMY}}"

reasoning_bit_manipulation = _dummy
reasoning_cipher = _dummy
reasoning_gravity = _dummy
reasoning_numeral = _dummy
reasoning_unit_conversion = _dummy
reasoning_equation_numeric = _dummy
```

Every family's reasoner function is rebound to one that emits a fixed, always-wrong answer, so switching a family's module to `reasoners.dummy` in the corpus config silences it, and the adapter learns to give up instantly on those prompts. The public score then counts only the family left on its real reasoner. Their one published probe: bit-only adapters scored 0.140 public and 0.124 private with the base solver's traces (5,000 samples), against 0.160 and 0.148 with their own (12,600 samples). That is +0.020 public and +0.024 private, five to six bit problems per half, measured on the hidden test without touching the other families. The cost is one submission per probe out of a limited daily quota.

**The bit solver.** Templates ordered by how many train puzzles each covers: `shl XOR shr` alone 368, `(shl XOR NOT rotr) OR shr` 303, `(shl OR shr) AND rotr` 143, rotate-with-one-shift templates 51 to 89 each, majority 54, choice 48. The search prints a hex cheatsheet (NOT, multiplication, addition tables) at the top and does every check in hex nibbles. From [`reason_bit_v2.py`](https://github.com/Alehandreus/nvidia-nemotron/blob/98a02d7184d187deef6360ff7968a9b67a84af6c/reasoners/reason_bit_v2.py#L647-L676):

```python
    for a in range(1, 8):
        print(f"{a}")
        for b in range(1, 8):
            print(f"{b}", end="")
            ok = True
            for i, (inp, outp) in enumerate(examples):
                x = int(inp, 2)
                result = int(outp, 2)
                val_ab = _shl(x, a) ^ (~_rotr(x, b) & 0xFF)
                vh, vl = val_ab >> 4, val_ab & 0xF
                rh, rl = result >> 4, result & 0xF
                ...
                if not _submask(vh, rh):
                    ok = False
                    break
```

(Printing lines elided.) For template `(shl XOR NOT rotr) OR shr`, the code loops over shift-left amount a and rotate amount b, computes the partial value `shl(x,a) XOR NOT rotr(x,b)` per example and splits it and the target into hex nibbles. The pruning is the `_submask` test: because the final operation ORs in `shr(x,c)`, the partial value can only gain bits, so it must be a submask of the result. If a nibble is not, the (a, b) pair dies immediately without trying any c. Only survivors print "passed all examples, searching c". That monotonicity skip removes most of the 7 × 7 × 7 search from the token budget, the same goal 4th place reached with anchor tables and 10th with boundary bits. Their reasoner solves 1,508 of 1,602 within the token limit and the trained model 1,480; a v3 adding a `NOT CH` template reached 1,575 but needed "too much training" and was not shipped.

**Cryptarithm.** DFS over equations ordered by fewest unknown digits, with operation deduction (two or three candidate operations per symbol), no leading zeros and a leading-one rule for three-digit sums; if forward search fails, a reversed search, which accounts for about 40% of solves. Their trace renames symbols to Cyrillic letters so the model never confuses a puzzle symbol with a digit. The generator "keeps rerolling digit mappings until the reasoner solves this problem correctly under token limit", so every training trace is solvable by construction.

**The final choice, from their dataset screenshots.**

| Set | Entries | Tokens | Bit share | Private | Public |
| --- | ---: | ---: | ---: | ---: | ---: |
| about 0.25B tokens (submitted, two seeds) | 57,782 | 257,872,284 | 66.3% | 0.896, 0.896 | 0.896, 0.896 |
| about 0.5B tokens (not selected) | 103,788 | 481,824,237 | 69.8% | 0.908, 0.904 | 0.888, 0.884 |

![6th place's final decision: the 0.25B-token adapter scored 0.896 on both boards, the 0.5B-token adapter scored 0.908 and 0.904 private but lower public, and doubled cryptarithm training traces](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-29.webp)

The bigger set doubled cryptarithm traces (11,221 to 23,563) and raised train cryptarithm solves from 150 to 241, but bit validation dropped "more than expected", so they submitted two seeds of the smaller set: "which cost us 2nd or 3rd place". Training ran on Tinker at batch 32, LR 3.5e-4 linear decay, rank and α 32, one epoch, then converted for vLLM. "Even small percentage changes in the amount of data for different domains hurt bit-manipulation performance."

**Assessment.** The probe is the most reusable idea for any competition with a public board and separable task families, and it is the reason this team could tune bits so precisely. The final decision is the instructive failure: they trusted bit validation (a family they had measured to the problem) over cryptarithm gains (a family where their validation was weakest), and the private board rewarded the cryptarithm gains. With one problem worth 0.004, the 0.5B set's +0.012 private is three problems, the same three that separate 1st from 2nd. Like NullSira, the gap to the top was cryptarithm volume.

### 7th: Solved Bit Manipulation (five people, 0.888, public 531st)

**What.** They entered in the last ten days (the paper says two weeks), did **no cryptarithm training at all**, and still finished 7th, because they solved bit manipulation more cleanly than anyone else and wrote it up as a paper: [arXiv 2606.23672](https://arxiv.org/abs/2606.23672), "Teaching LLMs String Matching, Backtracking, and Error Recovery". It won two of the competition's Open Contribution awards (best fine-tuning method, best synthetic data method). The code lives in public Kaggle notebooks rather than a repo: a [deterministic solver and trace generator](https://www.kaggle.com/code/prateekagnihotri/bit-manipulation-cot-bit-flip-s-original), a [backtracking corpus builder](https://www.kaggle.com/code/prateekagnihotri/synthetic-cot-bitflip-2lakh-backtracking) and an [end-to-end training notebook](https://www.kaggle.com/code/prateekagnihotri/end-to-end-finetuning-3-tasks).

![7th place: matching an output against shifted copies of the input, the intuition behind treating each shifted copy as a candidate "base"](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-15.webp)

**The mechanism, from the paper.** Every bit puzzle is rewritten as feature selection over 22 **bases**: the input itself, seven right shifts, seven left shifts and seven rotations. Each 8-bit example becomes 8 rows (one per output bit), so eight examples give a 64-row table whose columns are base values and whose target is the output bit. Brute force is hopeless in a trace: three bases out of 22 is 1,540 subsets, times 216 boolean structures, over 330,000 hypotheses. Their trace does four things instead. (1) **Flip traces:** compare rows where the output is 0 against rows where it is 1 and keep only the bases that differ; a base that never changes when the output changes cannot matter. (2) **Lock mandatory bases:** a flip trace with exactly one differing base proves that base is in the answer. (3) **DFS with collision check:** add remaining bases in frequency order and validate against the 64-row table; a "collision" (two rows with identical base values but different outputs) means the subset is aliased, so backtrack. (4) **Synthesise** the truth table over the surviving bases and apply it to the query.

![7th place's flip-trace step on a toy: pairs of rows whose outputs differ are compared, the bases that change are collected, a pair with a single changed base locks that base, and a 64-row collision check accepts or rejects the subset](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-23.webp)

**Two training tricks, in code.** Single-bit tokens, from the corpus notebook (Apache 2.0, Kaggle's default for public notebooks):

```python
def encode_with_strict_bits(text, tokenizer):
    id_0 = tokenizer.encode("0", add_special_tokens=False)[-1]
    id_1 = tokenizer.encode("1", add_special_tokens=False)[-1]
    token_ids = []
    parts = re.split(r'([01]{2,})', text)
    for part in parts:
        if re.fullmatch(r'[01]{2,}', part):
            for bit in part:
                token_ids.append(id_0 if bit == '0' else id_1)
        elif part:
            token_ids.extend(tokenizer.encode(part, add_special_tokens=False))
    return token_ids
```

(Comments trimmed.) `id_0` and `id_1` are the vocabulary IDs of the bare characters; the `[-1]` drops a prefix-space token if the tokenizer adds one. The capturing `re.split` keeps every run of two or more bits as its own piece; those are emitted one token per bit, bypassing BPE merges like `1010` or `00`; everything else goes through the normal tokenizer. The prompt cannot be changed (the tokenizer is fixed and vLLM tokenises the prompt), so only the generated trace is bit-aligned. That is the opposite bet from 1st, 3rd and 6th, who compressed bits into hex: they bought length, 7th bought column alignment.

The second trick is **dynamic loss masking**. The trace contains blocks that read like an oracle's reply: `Validating against 64-row global table: ... Collision detected!` or `No collisions. 64-row check passed.` A regex finds each such block and sets its loss mask to 0, while the model's own hypotheses, rejections and `Backtracking... (BT #n)` lines keep mask 1. The loss is ${L = -\sum_i m_i \log P(x_i \mid x_{\lt i})}$. The model is trained to *propose and react*, not to *produce* the verdict. One caveat the paper does not discuss: at inference there is no oracle, so the model must still write those masked blocks itself, from tokens it never received gradient on. That it works suggests the verdict text is easy enough to produce from the visible table; it is also a place where hallucinated "No collisions" could hide.

**Ablations, verbatim from the paper.** Bit accuracy on all 1,602 training puzzles, by number of bases K:

| Complexity | Count | Synthetic only | Avg tokens | Synthetic + original | Avg tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| K = 1 base | 154 | 94.16% | 4,868 | 94.16% | 4,864 |
| K = 2 bases | 898 | 97.88% | 4,879 | 98.44% | 4,901 |
| K = 3 bases | 550 | 93.82% | 5,347 | 88.55% | 5,567 |
| Overall | 1,602 | 96.13% | 5,039 | 94.63% | 5,126 |

And how often the synthetic-only model actually backtracked:

| Complexity | 0 BT | 1 | 2 | 3 | 4 | 5 | more than 5 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K = 1 | 148 | 0 | 0 | 0 | 0 | 0 | 0 | 148 |
| K = 2 | 787 | 30 | 15 | 2 | 6 | 14 | 5 | 859 |
| K = 3 | 360 | 64 | 9 | 26 | 21 | 9 | 78 | 567 |
| Overall | 1,295 | 94 | 24 | 28 | 27 | 23 | 83 | 1,574 |

![7th place's own ablation: bit accuracy by number of bases for the synthetic-only adapter against the final adapter after 400 steps on original data, with the three-base column dropping from 93.8% to 88.6%](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-24.webp)

Three readings. First, backtracking is real behaviour, not decoration: 279 of the 1,574 traces in their backtracking table used at least one backtrack, and 83 used more than five, almost all of them three-base puzzles. Second, the deterministic solver's ceiling is 98.63% (1,580 of 1,602), and of the synthetic-only model's 62 failures, 30 were **truncation** (the trace ran past about 7,500 tokens before `\boxed{}`) and 29 were wrong turns; so half the remaining error is a budget problem, not a reasoning one. Third, the final 400 steps on original data, which they needed for the other families, cost 5.3 points on three-base bit puzzles (93.82% to 88.55%) for a net 1.5-point bit loss; they accepted it because the combined multi-family score was higher. The post's earlier "above 96%" figure is the synthetic-only adapter, not the one they submitted.

**Budget.** All of it inside Kaggle's free 30 GPU-hours per participant, about 1,200 steps with manual checkpoint-and-resume around 12-hour sessions. The training notebook shows LoRA r 32, α 32, dropout 0, `lm_head` included, LR 1e-4, batch 32 in micro-batches of 4, 8,192-token packed chunks, and one side of the expert LoRA tied across all 128 experts (a Tinker-style setting); its 1,600-step config differs from the paper's "approximately 1,200", so it may be another run.

**Assessment.** The gain is the trace design: flip traces turn a 330,000-hypothesis search into a handful of local comparisons a greedy model copies reliably, and the backtracking table shows the model genuinely recovers from wrong turns. Single-bit tokens and masking are the supporting cast; neither is ablated on its own, so how much each carries is unknown. This is the most transferable idea in the top 10 for anyone training a model to search: mask the environment's replies, train only the agent's moves. It is also the clearest demonstration that a family could be worth a gold medal on its own: with zero cryptarithm, they beat teams who solved 40% of it.

### 8th: Researcher 7919 (0.888)

No writeup, no forum posts, no notebooks or datasets, and an empty profile created on the day the competition opened. One public claim may explain it: in September, [Meta said](https://x.com/AIatMeta/status/2096271545589190927) its AIRA3 autonomous research agent "placed 8th out of ~4,000 teams to win Gold" in this competition, running an ensemble of coding agents for two to three days. Meta did not name the account and published no method, and the link between the two is not confirmed, so the method of 8th place remains unknown here. If the claim holds, it is a notable data point: an agent team reaching the top ten in a competition decided by trace design, which is exactly the kind of iterate-and-diff loop 4th place ran by hand with Claude.

### 9th: Fate (Chi-Han Tsai, solo, 0.884, public 7th)

**What.** No synthetic data at all. He rewrote the base traces so that targets were as correct, consistent and human-auditable as he could make them, then trained on `train.csv` itself. His full code and data are in a Kaggle dataset, [nemotron-9th-place](https://www.kaggle.com/datasets/chihantsai/nemotron-9th-place) (licence listed as unknown, so I quote sparingly), with numbered notebooks for folds, trace parsing, per-family trace preparation, training and evaluation.

![9th place: rewriting the base traces raised verified-correct targets from 1,364 to 1,447 bit, 561 to 633 equation and 65 to 73 cryptarithm puzzles](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-16.webp)

**How.** For gravity and units, zero digit positions are explicit and multiplication is expanded from the high digit down, with fixed decimal places. The cipher pipeline maps, partially decodes, dictionary-matches only unresolved words and groups by length, with a stopping rule ("stop quick check at 2 bad; 0 bad = accept"). Bit traces got eight changes: `Z` and `U` for constant 0 and 1, symmetric-pair dedup, left runs anchored at bit 7 and right runs at bit 0, a composite fill and a majority-family fallback. Equations use an explicit normal or reversed mode. Two of those bit changes in his notebook:

```python
SYMMETRIC_FAMILIES = {"AND", "OR", "XOR", "XORNOT"}

def _dedup_symmetric_runs(runs, section_name):
    if section_name not in SYMMETRIC_FAMILIES:
        return runs
    seen, out = set(), []
    for chain, failed in runs:
        key = _symmetric_chain_key(chain)   # sorts each (primary, secondary) pair
        if key in seen:
            continue
        seen.add(key)
        out.append((chain, failed))
    return out
```

(Condensed from `02_prepare_bit_rule_cot.ipynb`.) For a commutative family, `AND(7,2)` and `AND(2,7)` are the same candidate, so the canonical key sorts each pair and the trace prints only the first. That removes tokens, and it removes a choice: if a trace sometimes lists `(7,2)` first and sometimes `(2,7)`, the model has to imitate an arbitrary decision, which under greedy decoding is a coin flip baked into the weights. The composite fill does the opposite job: `OR(XORNOT25,I0)` evaluates XORNOT on columns 2 and 5, the identity on column 0, and ORs them, which is how a three-input function gets written in a two-input rule vocabulary. Compare 10th place, which switched to a native three-input key table instead.

**Training.** Fold 0 held out for development; numerals cut to about 400 rows; bits oversampled 5× (1,281 to 6,405), cipher and equation 2×; LoRA r 32, α 32 on every projection plus `lm_head`; one epoch, batch 2 × accumulation 16, LR 2e-4 linear, no warmup, Adam β2 0.95, bf16, Unsloth with TRL. A comment in the training notebook lists version tags up to v105.

**Why it worked, and one correction.** His validation separated target errors from imitation errors: on fold 0 only 8 bit cases had a correct target and a wrong prediction, so the model reproduced correct bit traces about 97% of the time and the ceiling was the targets. The writeup speaks of training on verified targets, but his notebook marks **every** bit and equation trace as correct before filtering (`df.loc[df["prompt_type"] == "bit", "cot_correct"] = True`), so roughly 1 in 10 bit traces he trained on had a wrong answer. That is the same lesson 10th place reached by ablation (dropping failed traces hurt), applied silently. **What it bought:** fold accuracy of 1.000 numeral, 0.997 gravity and unit, 0.994 cipher, 0.891 bit, 0.885 equation and 0.043 cryptarithm, with CV, public and private moving together.

**Assessment.** The purest test in the top ten of how far target quality alone goes: zero synthetic data, 9,500 rows, one epoch, 9th place. The cost is a hard ceiling at the base traces' coverage (bit 1,447 of 1,602 even after rewriting), which is why every team above him generated data. The transferable habit is the error split: measure "correct target, wrong model" separately from "wrong target", and you know whether to fix the data or the training.

### 10th: kansai-kanto-kaggler (eikichi, neilus, Rick; 0.880, public 24th)

**What.** A bit reasoner rewritten to the generator's true form, `out[i] = F(rotl(x,a)[i], shl(x,b)[i], shr(x,c)[i])`, with F read off the examples as a 3-bit key table, plus corpus-frequency priors for equations and a fragile-sample replay recipe documented in a separate notebook, [Nemotron Failure Aware Replay SFT](https://www.kaggle.com/code/ekichi/nemotron-failure-aware-replay-sft) (entered for the best fine-tuning method award).

![10th place: each output bit is a lookup in an 8-row key table indexed by three shifted copies of the input, with offsets read at bit 0 and bit 7](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-17.webp)

**How.** Offsets come from boundary bits: at bit 0 the right shift has fallen off, at bit 7 the left shift has, so each boundary constrains two of the three offsets; candidates are verified example by example with early rejection, and extra scans at bits 1/6 and 2/5 run only when more than 24 candidates survive. Removing a `List:` enumeration from the trace stopped runaway loops. Oracle coverage rose from 1,364 to 1,582 of 1,602 (98.75%); of the last 20, 11 are underdetermined (an unseen key) and 9 are selection errors. For equations, corpus counts (add 250, mul 247, signed sub 233, abs 159) reordered candidates: deduce 541 to 555, guess 21 to 56 of 136. Their oracle table:

| Category | Found | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Bit manipulation | 1,582 | 1,602 | 98.8% |
| Equation deduce | 555 | 596 | 93.1% |
| Equation guess | 56 | 136 | 41.2% |
| Cryptarithm deduce | 59 | 659 | 9.0% |
| Cryptarithm guess | 13 | 164 | 7.9% |
| Cipher, gravity, numeral, unit | all | all | 100.0% |
| Total | 8,608 | 9,500 | 90.6% |

**The replay recipe, from the notebook.** Stage 1 trains an adapter on all traces. Then every training trace is teacher-forced through that adapter in vLLM and its **minimum** completion-token log-prob recorded:

```python
"VLLM_USE_V1=1 uv run python scripts/eval/compute_min_logprob.py "
"+experiment=exp017-13 "
"+adapter_path=outputs/exp017-13/final "
"+threshold=-0.69 "
"+output=outputs/exp017-13/priority_ids_self_full.txt "
```

The threshold −0.69 is ln 0.5: any trace in which the adapter gives some token less than even odds is "fragile", because under greedy decoding that one token is where the generation can fork. Stage 2 then trains a **new adapter from the base model** with the fragile IDs duplicated, plus 2× "y-trap" bit demos and dictionary-search cipher demos, on four GPUs. This is Tong Hui Kang's min-log-prob idea from the Progress Prize turned into a data selector. Their notebook's ablation:

| Recipe | Overall /950 | Bit /169 | Cipher /162 | Unit /171 |
| --- | ---: | ---: | ---: | ---: |
| Priority-free full-data adapter | 850.0 | 154.3 | 161.7 | 170 |
| Self-priority + y-trap + cipher replay | 859.7 | 162.7 | 162 | 171 |

and the LoRA-α sweep at rank 32 (mean over several runs, same 950 items):

| α | α / r | Score /950 |
| ---: | ---: | ---: |
| 32 | 1 | 828.3 |
| 64 | 2 | 830.3 |
| 128 | 4 | 832.7 |
| 256 | 8 | 831.7 |
| 512 | 16 | 830.3 |

![10th place's own ablations: the LoRA alpha sweep is nearly flat, 828 to 833 out of 950, while fragile-sample replay adds about 10 items, almost all of them bit manipulation](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-25.webp)

Read them honestly. The α sweep spans 4.4 items out of 950 with run-to-run noise unreported, so "α/r = 4 helps" is a weak claim; the curve is flat. The replay gain (+9.7, of which +8.4 is bit) is real in direction, but the notebook itself warns these full-data recipes trained on the diagnostic items, so it is not a clean generalisation estimate. Their selection result is the cleanest in the field:

| Run | Validation | Public | Private |
| --- | ---: | ---: | ---: |
| Best public-board run (2-input bit traces) | 832/950 = 0.876 | 0.872 | 0.852 |
| Best private-board run (3-input traces, full recipe) | 859/950 = 0.904 | 0.860 | 0.880 |

Choosing by validation over the public board was worth 0.028, about seven problems. What did not help: curriculum learning, continuing the existing adapter on failure demos (their "two-stage", distinct from the retrain-from-base replay that worked), 3× priority (overfit), excluding failed or low-confidence traces (accuracy dropped), cryptarithm traces with logical jumps, SVD merges and seed soups ("degraded to the level of the worst member").

**Assessment.** The bit reasoner is the strongest single-family engineering in the field after 4th's, and it proves bits are necessary but not sufficient: 98.75% bit coverage, 9% cryptarithm, 10th place. The transferable pieces are the replay selector (score your own training data with the model's minimum log-prob, then oversample the fragile rows) and the discipline of picking the final run by a 950-item validation set when the board pointed the other way.

### 11th to 20th

*13th, Haraguchi-T (0.872)* added heuristics to the base reasoners (oracle 87.7% to 89.4%) and overfit on purpose in three stages at falling learning rates. *15th, MAJ0RT0M (0.872)*, in his first competition, trained about 2,000 steps instead of 200, built arity-3 truth tables for middle bits (reference 85% to 92.1%) and followed kenshim's idea ([discussion 703479](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/703479)) of recalling a memorised multiplication table keyed by digit pattern: 503,682 of his 536,583 examples were table drills. *18th, Y | M | F (0.868)* broke ties among example-consistent candidates with ground truth and fused adapters by averaging and truncated SVD back to rank 32, which beat TIES and DARE in their tests. Ranks 11, 12, 14, 16, 17, 19 and 20 published nothing.

## 8. Every other writeup, grouped by approach

We enumerated the competition's writeups tab (36 writeups) and swept the forum (274 of its 302 topics came back from the API) for solution posts outside it (one more, the 248th-place post): **37 writeups found, all covered**. Twelve are top-20 teams above. The other 25, by approach (ranks are private ranks from the leaderboard; where an author states a different rank we say so):

**Base-code extensions and trace engineering.** Tong Hui Kang's own follow-up ([25th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/lb25-progress-prize-improvements)) halved equation traces, added synthetic cipher data and saw one adapter score 0.872, 0.868 or 0.864 across 15 resubmissions. [109th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/heuristics-for-bit-cypher-and-equations) used three-input gates and mod-10/11/37 pruning (391 cryptarithms solved), crediting an equation fix with a climb from beyond 1,000th. [127th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/public27-private135-approach) prepended the category and examples to the base traces. [158th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/i-solved-every-single-puzzle-and-it-still-wasnt) solved all 9,500 puzzles with solvers, but terse traces stalled at 0.76 until verbose ones reached 0.86. [252nd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/trace-format-engineering-and-svd-downsampled-lora) made every line mechanically derivable and trained Mamba `in_proj` at rank 64, then SVD-reduced it to 32 (+0.01). [3,491st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/solution-writeup-deterministic-solvers-trace-des) found identical weights scoring 68.7% or 43.4% on cipher under two vLLM versions.

**Synthetic data at scale.** [88th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/92th-place-solution) left the base reasoner nearly unchanged and trained on synthetic and original rows at 2.5 to 1. [327th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/bronze-medal-solution-continued-lora-training-wit) ran five progressive SFT stages, from answer-only to distilled long traces, climbing from 0.560 to 0.856.

**Training recipe, loss and optimizer.** [103rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/109-sft-on-synthetic-traces-with-muon) (109th by its own count) gained three validation points by swapping AdamW for Muon. [171st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/how-far-can-verified-synthetic-data-go) placed LoRA only on q, v, o, out and down per the PLoP method. [217th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/216th-private-950th-public-nemotron-reasoning-opt) measured a ±0.02 evaluation noise band and saw three variants all land at 0.85 to 0.86. [337th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/weighted-per-sequence-loss-a-nudge-phase) used a per-sequence loss and a 5e-6 "nudge" pass that lifted a public adapter from 0.832 to 0.864. [346th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/345th-place-solution-for-the-nvidia-nemotron-model) retrained each adapter on the same data to recover forgotten categories (0.824 to 0.860). [1,099th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/megatron-lora-fine-tuning-of-nemotron-3-nano-30b) found 150 warm-started steps (0.86) beat a 3,000-step fine-tune (0.85).

**Adapter selection, merging and packaging.** [121st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/artifact-verification-and-lora-alpha-calibration-f) cut `lora_alpha` from 64 to 62 on a public adapter without retraining. [156th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/164th-place-solution-nvidia-nemotron-reasoning-c) DARE-TIES-merged three 0.85 to 0.86 runs for no dramatic gain. [373rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/bronze-solution-robust-lora-adapter-selection-and) shipped a validated public adapter unchanged for bronze.

**RL and preference methods.** [348th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/nvidia-nemotron-model-reasoning-challenge)'s entry for the best-RL-method Open Contribution Award ran DPO on self-generated verified pairs, 0.852 to 0.856. [639th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/top-12-solution-active-control-curriculum-and-pre) used a DPO repair curriculum.

**Negative results and analysis.** [146th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/solver-chatgpt-5-5-and-fable-traces-for-cryptari) replaced cryptarithm rows with search-solver, ChatGPT 5.5 and Fable traces; the model learned none of them. [248th's forum post](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/708815) saw a shared adapter lead on public and on validation, then score 0.844 private against 0.856 for the baseline. [310th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/309th-place-prefix-surgery) trained only the repair after the model's own correct prefix. [1,413th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/ssr-reasoning-dataset-design)'s rule-derivation dataset was, by its author's account, too small. [2,424th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/token-level-logprob-analysis-of-a-rank-2551-finis)'s token-level autopsy found numerals 100% on train and 0% on new questions. A [writeup by mspawar](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/breaking-the-sft-ceiling-on-nemotron-3-nano-30b) (80th by its own count; we could not match the team) ran over 30 experiments arguing for an SFT ceiling at 0.86, found that 4,096 to 8,192 sequence length alone took 0.46 to 0.77, and saw a 50/50 average of two 0.86 adapters fall to 0.49 to 0.59. With 10th's failed seed soup, that is the strongest warning against cold weight averaging; 5th's soups worked because each level was trained from the previous soup.

## 9. What the forum taught everyone

One thread defined the field. **Hui Kang's "SFT to maximize minimum logprob"** ([discussion 689915](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915), 242 votes, [code](https://github.com/tonghuikang/nemotron)) won the Progress Prize at the midpoint and gave everyone the doctrine, the trainer and the reasoners. It cost about USD 212 on Tinker, USD 60 on Modal and USD 10 of subscriptions. His [bit thread](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690307) searched per output bit over two-input functions and solved 1,364 of 1,602. He also published a [browser of base-model completions](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684212). Donald Galliano III called slow Kaggle Blackwell training "pay-to-play" ([discussion 688461](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/688461)), yet 4th and 5th each spent about USD 100 to 120.

### Inside the shared base: Hui Kang's repository

Almost every top-20 team started from [tonghuikang/nemotron](https://github.com/tonghuikang/nemotron) (no licence file, so the excerpt below is a short quotation for commentary), so its details explain choices that look arbitrary elsewhere. Three of them matter.

**Min log-prob was a diagnostic, not a loss.** The doctrine reads: "The temperature in the leaderboard evaluation metric is 0.0. This means I just need to get the most likely token correct. My training objective is to maximize the minimum logprob for the traces I am training on." In the repo, though, the winning run's config is plain cross-entropy; a weighted loss exists in `loss_config.py` but was not used. The objective was enforced through the *data*: after each run, find traces whose minimum token log-prob is below about −0.69 (ln 0.5, the point where a token may stop being the argmax), inspect the high-loss tokens, redesign the trace, and add "rebalancing data so that traces with persistently low minlogprob will get another pass at training". 10th place's replay notebook is this loop automated; 15th place tried the loss-side version (focal loss on high-loss operations) and dropped it because pushing more tokens toward the −0.69 threshold made inference less stable at twice the cost. The same design note lists non-goals worth copying: diversity, conciseness and verification ("I assume the model generates every token correctly").

**The budget was tiny.** The Progress Prize run (`training/sft/04-08-16-14`) trained 7,830 examples, 26.6M unmasked tokens, 245 steps at batch 32, LR 2e-4 linear decay, rank 32 with MLP, attention and unembedding all trained; the training-token bill for that run was about USD 11. It scored 0.85 three times and 0.84 five times on the public board and solved 87.8% of `train.csv`. His target table shows where the ceiling sat before anyone extended the reasoners: bit 85.1%, equation deduce 90.6%, equation guess 15.4%, cryptarithm deduce 8.2%, the four easy families 100%. Every top-ten team's work can be read as a set of deltas on that table.

**The adapter conversion lost a quarter of the signal.** Tinker trains separate LoRAs on the Mamba `gate_proj` and `x_proj`, while vLLM expects one fused `in_proj` at rank 32 or less. From [`notebook_tinker.py`](https://github.com/tonghuikang/nemotron/blob/5bc89f564137743dab3e81e57154ed2fe6ccb380/notebook_tinker.py#L248-L277):

```python
    # Build combined rank-64 representation, then SVD to best rank-32
    A_cat = torch.cat([gate_A, x_A], dim=0)  # (64, in_dim)
    B_block = torch.zeros(in_proj_dim, 2 * rank)
    B_block[: gate_B.shape[0], :rank] = gate_B
    B_block[gate_B.shape[0] : gate_B.shape[0] + x_B.shape[0], rank:] = x_B

    Q_B, R_B = torch.linalg.qr(B_block)
    Q_A, R_A = torch.linalg.qr(A_cat.T)
    core = R_B @ R_A.T
    U, S, Vh = torch.linalg.svd(core, full_matrices=False)

    k = rank
    new_B = (Q_B @ U[:, :k]) * S[:k].unsqueeze(0)
    new_A = Vh[:k, :] @ Q_A.T
```

Stacking the two A matrices and placing the two B matrices block-diagonally gives the exact fused update at rank 64. QR-decomposing both factors reduces the SVD to a tiny 64 × 64 core instead of the full projection, and keeping the top 32 singular directions gives the best rank-32 approximation. He reports that "only 75% of singular mass values are captured", with symptoms of a model that could not write `\boxed`, repeated itself or skipped template words; a lossless rank-16 alternative scored 0.82 and his own non-Tinker trainer 0.81. This is the "lossy SVD" 2nd place escaped by moving to Megatron-Bridge (0.81 to 0.89 bit accuracy), and the reason 4th place stressed "no Tinker API".

![Hui Kang's adapter conversion: two rank-32 LoRAs on the Mamba gate and x projections stack into an exact rank-64 fused update, which SVD truncates to rank 32 and keeps about 75% of the singular-value mass](/imgs/blogs/kaggle-nvidia-nemotron-reasoning-challenge-solutions-31.webp)

His own final entry ([LB25 writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/lb25-progress-prize-improvements)) fixed a validation-only prompt bug, halved equation traces after noticing that inputs and outputs are either both reversed or both not, added synthetic data for the easy families and spelling practice for cipher, and reorganised the bit trace. Of 15 private scores, four were 0.872, eight 0.868 and three 0.864: "could have won a solo gold if I selected the 'correct' submission". The author of the field's base code finished 25th in the 0.868 tie, while four of his unselected runs scored 0.872, the score shared by 11th to 15th: the selection-noise lesson in one line.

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
6. **Your training stack is part of the model.** A lossy export cost 2nd eight points of bit accuracy, and the shared base code's SVD conversion kept only about 75% of its Mamba update.
7. **When a trace contains an environment's replies, mask them.** 7th place trained only the model's hypotheses and backtracks, not the oracle's verdicts, and its model genuinely backtracked on 279 puzzles.

### If you enter a competition like this

- Read the grader's decoding settings first; temperature 0 and a token cap redefine good training data.
- Write a solver per family and measure its coverage within the budget before any training loop.
- Generate synthetic data from fitted train statistics and keep train for validation.
- Audit traces mechanically for jumps and hidden compute, and count tokens under the real tokenizer.
- Round-trip the adapter through the grader's loader, and resubmit one adapter to measure your noise floor.

Compare [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) and [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) for free model choice and sampling, [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) and [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) for hidden-transformation puzzles, [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) for programs under a size budget, and the [Nemotron model family timeline](/blog/machine-learning/frontier-models/nemotron-model-family-timeline).

## References

Ranks and scores are from the Kaggle private leaderboard; every method detail is from the team's own writeup, repository, notebooks or paper linked below.

**Competition**

- [Overview](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)
- [Metric bug thread](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/698106)
- [Bit manipulation strategy (Tong Hui Kang)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690307)
- [Base-model completions browser](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684212)
- [Signature-keyed tables (youkinasa)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/701981)
- [Memorised multiplication table (kenshim)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/703479)
- [GRPO rollout speed (Komil Parmar)](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/690161)
- [Zero-shot frontier-model comparison](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/684283)
- [Slow Blackwell training](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/688461)
- [Lessons from the leaderboard (NVIDIA)](https://developer.nvidia.com/blog/lessons-from-the-leaderboard-what-5000-kagglers-taught-us-about-improving-ai-reasoning/)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | NullSira | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution) · [thread](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/709231) | [repo](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place) · [catalog](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place/blob/1082d409b124040540007a9591f43b6693eb7ff9/src/nvidia_nemotron_model_reasoning_challenge/solver/equation_transformation_signature_catalog.py#L178-L206) · [DFS](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place/blob/1082d409b124040540007a9591f43b6693eb7ff9/src/nvidia_nemotron_model_reasoning_challenge/solver/equation_transformation_pure_symbol_small_row_residual.py#L1768-L1790) · [bit repair](https://github.com/xrwr/kaggle-nvidia-nemotron-model-reasoning-challenge-1st-place/blob/1082d409b124040540007a9591f43b6693eb7ff9/src/nvidia_nemotron_model_reasoning_challenge/generate/easy_reasoning.py#L1871-L1895) | [adapter](https://kaggle.com/models/refv00/nullsira-nemotron-lora-adapters) · [traces](https://kaggle.com/datasets/refv00/nullsira-nemotron-training-traces) |
| 2nd | vli | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-place-solution) | [repo](https://github.com/livctr/nvidia-nemotron) · [bit grammar](https://github.com/livctr/nvidia-nemotron/blob/597dcaaa9e7aebe81b61092260f9f1343c5a2fcc/nemotron/data/main/bit_manipulation_syn.py#L221-L243) · [QKV extractor](https://github.com/livctr/nvidia-nemotron/blob/597dcaaa9e7aebe81b61092260f9f1343c5a2fcc/nemotron/submit/mbridge_peft_extract.py#L304-L323) · [final config](https://github.com/livctr/nvidia-nemotron/blob/main/configs/final.yaml) | [adapter](https://kaggle.com/models/victorlifire/nvidia-nemotron-model-reasoning-challenge-lora) |
| 3rd | YS-L | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/3rd-place-solution) | [repo](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution) · [drill](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution/blob/e37af3928a8f511e248dd94bb80fb9e109ab1531/src/dataset/cryptarithm_pattern_drill.py#L82-L104) · [CSP join](https://github.com/YS-L/nvidia-nemotron-reasoning-3rd-place-solution/blob/e37af3928a8f511e248dd94bb80fb9e109ab1531/src/solver/cryptarithm_pattern.py#L1382-L1393) | none |
| 4th | /make-no-mistakes | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/4th-place-solution) | [generators](https://www.kaggle.com/datasets/dipamc77/nemotron-final-v1-tokens) · [trainer](https://www.kaggle.com/code/dipamc77/nemotron-training-final) | [third-party reproduction](https://www.kaggle.com/datasets/bobber/gb10-vast-parity-nemotron-final-checkpoints) |
| 5th | Domdolus Tolus | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/domdolus-tolus-solution) | [notebook](https://www.kaggle.com/code/darrenamadeusmartin/domdolus-tolus-nemotron) · [sample traces](https://github.com/GMDA60/nemotron-assets) | [adapter](https://www.kaggle.com/datasets/darrenamadeusmartin/domdolus-tolus-nemotron-final) |
| 6th | Alehandreus & Yurnero | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-public-6th-private-place-solution) | [repo](https://github.com/Alehandreus/nvidia-nemotron) · [bit search](https://github.com/Alehandreus/nvidia-nemotron/blob/98a02d7184d187deef6360ff7968a9b67a84af6c/reasoners/reason_bit_v2.py#L647-L676) | none |
| 7th | Solved Bit Manipulation | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/7th-place-solution-solving-bitmanipulation-via-st) | [solver](https://www.kaggle.com/code/prateekagnihotri/bit-manipulation-cot-bit-flip-s-original) · [corpus](https://www.kaggle.com/code/prateekagnihotri/synthetic-cot-bitflip-2lakh-backtracking) · [trainer](https://www.kaggle.com/code/prateekagnihotri/end-to-end-finetuning-3-tasks) | [arXiv 2606.23672](https://arxiv.org/abs/2606.23672) |
| 8th | Researcher 7919 | no writeup | none public | [Meta AIRA3 claim](https://x.com/AIatMeta/status/2096271545589190927) |
| 9th | Fate | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/9th-place-solution-human-auditable-cot) | [code and data](https://www.kaggle.com/datasets/chihantsai/nemotron-9th-place) | none |
| 10th | kansai-kanto-kaggler | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/10th-place-solution) | [replay notebook](https://www.kaggle.com/code/ekichi/nemotron-failure-aware-replay-sft) | none |
| 13th | Haraguchi-T | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/13th-place-solution) | none public | none |
| 15th | MAJ0RT0M | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/wip-lb15-extension-to-huikangs-progress-prize) | none public | none |
| 18th | Y \| M \| F | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/18th-solution-from-deterministic-solvers-to-learn) | none public | none |
| 25th | Tong Hui Kang (Progress Prize) | [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/lb25-progress-prize-improvements) · [Progress Prize thread](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915) | [repo](https://github.com/tonghuikang/nemotron) · [SVD conversion](https://github.com/tonghuikang/nemotron/blob/5bc89f564137743dab3e81e57154ed2fe6ccb380/notebook_tinker.py#L248-L277) | none |

Ranks 11, 12, 14, 16, 17, 19 and 20 published no writeup.

**Writeups outside the top 20**

- [109th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/heuristics-for-bit-cypher-and-equations)
- [127th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/public27-private135-approach)
- [158th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/i-solved-every-single-puzzle-and-it-still-wasnt)
- [252nd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/trace-format-engineering-and-svd-downsampled-lora)
- [3,491st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/solution-writeup-deterministic-solvers-trace-des)
- [88th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/92th-place-solution)
- [327th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/bronze-medal-solution-continued-lora-training-wit)
- [103rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/109-sft-on-synthetic-traces-with-muon)
- [171st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/how-far-can-verified-synthetic-data-go)
- [217th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/216th-private-950th-public-nemotron-reasoning-opt)
- [337th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/weighted-per-sequence-loss-a-nudge-phase)
- [346th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/345th-place-solution-for-the-nvidia-nemotron-model)
- [1,099th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/megatron-lora-fine-tuning-of-nemotron-3-nano-30b)
- [121st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/artifact-verification-and-lora-alpha-calibration-f)
- [156th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/164th-place-solution-nvidia-nemotron-reasoning-c)
- [373rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/bronze-solution-robust-lora-adapter-selection-and)
- [348th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/nvidia-nemotron-model-reasoning-challenge)
- [639th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/top-12-solution-active-control-curriculum-and-pre)
- [146th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/solver-chatgpt-5-5-and-fable-traces-for-cryptari)
- [248th forum post](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/708815)
- [310th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/309th-place-prefix-surgery)
- [1,413th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/ssr-reasoning-dataset-design)
- [2,424th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/token-level-logprob-analysis-of-a-rank-2551-finis)
- [writeup by mspawar](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/breaking-the-sft-ceiling-on-nemotron-3-nano-30b)

**Related posts on this blog**

- [AIMO Progress Prize 3 post](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Nemotron-H architecture](/blog/machine-learning/frontier-models/nemotron-h-hybrid-mamba-transformer)
- [Tokenization bugs post](/blog/machine-learning/debugging-training/tokenization-bugs)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [Fine-tuning LLMs with GRPO](/blog/machine-learning/large-language-model/fine-tuning-llm-with-grpo)
- [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions)
- [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions)
- [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions)
- [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions)
- [Nemotron model family timeline](/blog/machine-learning/frontier-models/nemotron-model-family-timeline)
