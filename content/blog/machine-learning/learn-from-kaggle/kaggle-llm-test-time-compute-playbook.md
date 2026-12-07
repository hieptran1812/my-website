---
title: "The test-time compute playbook from Kaggle LLM competitions: sample, vote, search, verify, and train on the test"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "Every published Kaggle writeup that spent compute at inference time, sorted by technique: sampling and voting, weighted selection, code in the reasoning, early stopping and clock pooling, test-time training, depth-first and program search, augmentation voting, verification by execution, agent scheduling, MBR and uncertainty cascades."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "test-time-compute", "self-consistency", "test-time-training", "aimo", "arc-prize", "inference"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Kaggle's test-time compute came in three families. **Sample and select** (AIMO, Drawing with LLMs, Deep Past): many candidates, code in the reasoning, a vote or scorer, an early stop. **Train on the test, then search** (ARC 2024 and 2025, Jigsaw): fine-tune on each item's own examples, enumerate completions, rescore across views. **Write a program, then check it** (ARC 2026, the Konwinski Prize): execution against known examples decides, and abstaining beats guessing. The vote is cheap, the selector holds the headroom, the clock decides what you can afford.

NemoSkills won [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) with 34 of 50 and left its best inference idea on the shelf. Their trained answer selector, GenSelect, lifted a 14B model on a held-out math set from 76.3 to 86.7, but it needed a second model in memory and extra minutes per problem, and more samples were the cheaper bet on a five-hour clock. The question is always the best technique *per second of notebook*.

![Matrix of eight competitions by eight test-time techniques, with Nemotron's row locked by the host](/imgs/blogs/kaggle-llm-test-time-compute-playbook-1.webp)

A filled cell means the winner shipped the technique, a half cell that another top-20 team did.

**Coverage.** I pulled every published writeup, at any rank, from the writeups tab and forum of every competition in this series. The 11 competitions where inference compute is the main event (AIMO 1 to 3, ARC 2024, 2025 and both 2026 scored tracks, Jigsaw, Drawing, Nemotron, the Konwinski Prize) have 229 writeups; 194 spent compute at test time, and 35, including all 13 from Nemotron, did not or did not say. Nine other competitions add 55 writeups with a test-time trick. **249 test-time writeups found, all covered**: the leaders in depth, every other one named in its section or in section 13, all linked in References.

## 1. The clock is the budget

![Minutes per hidden item on a log scale: 5 to 11 for the generative contests, 0.79 seconds for Jigsaw](/imgs/blogs/kaggle-llm-test-time-compute-playbook-2.webp)

Every technique spends wall-clock seconds per hidden item. The generative contests landed at 5 to 11 minutes; Jigsaw, at 0.79 seconds a row, got one forward pass per model, so its compute went into training.

| Competition | Per item | Winner | Winning recipe |
|---|---|---|---|
| [AIMO 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) | 10.8 min | Numina, 29/50 | 48 samples, 4 code rounds, vote |
| [AIMO 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) | 6.0 min | NemoSkills, 34/50 | 12 samples, early stop, time pool |
| [AIMO 3](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) | 6.0 min | Exalted Joseph, 44.0 | 8 tool attempts, stop at 4 agreeing |
| [ARC 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) | 7.2 min | the ARChitects, 53.5 | Test-time LoRA, DFS, 8-view scoring |
| [ARC 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) | 6.0 min | NVARC, 24.03 | Per-puzzle LoRA, DFS, 8-view rescoring |
| [ARC 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) AGI-2 | 6.0 min | Fields Model, 91.25 | Two coding solvers, checked on train pairs |
| ARC 2026 AGI-3 | 110 games share it | Tufa Labs | Agent, slots to cheap games |
| [K Prize](/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions) | at most 30 min | Eduardo Rocha de Andrade, 0.058 | 8 patches, keep test-passing ones |
| [Jigsaw](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions) | 0.79 s | Guanshuo Xu, 0.92930 | Six LoRAs trained on test examples |
| [Drawing](/blog/machine-learning/learn-from-kaggle/kaggle-drawing-with-llms-solutions) | at most 5 min | new team name, 0.79058 | 64 candidates, best-scored kept |
| [Nemotron](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions) | 1 greedy sample | NullSira, 0.920 | None: compute moved into the trace |

## 2. Sample many, then vote

Self-consistency draws several independent solutions and takes the most frequent answer. Wrong answers scatter; right ones pile up. The [test-time compute scaling post](/blog/machine-learning/scaling-laws/test-time-compute-scaling) covers the general curve; Kaggle adds the clock.

<figure class="blog-anim">
<svg viewBox="0 0 800 440" role="img" aria-label="Eight tool-using attempts run in parallel; as each finishes its answer drops into a vote bin; when the bin for 512 reaches 4 votes the question stops and the two unfinished attempts are cancelled" style="width:100%;height:auto;max-width:820px">
<style>
.t1-lbl{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.t1-sub{font:500 12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.t1-big{font:700 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.t1-track{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1}
.t1-bar{fill:var(--text-secondary,#6b7280);opacity:.55;transform-box:fill-box;transform-origin:left center}
.t1-half{transform:scaleX(.5)}
.t1-third{transform:scaleX(.4)}
.t1-tok{fill:var(--accent,#6366f1)}
.t1-tokn{fill:var(--text-secondary,#6b7280);opacity:.7}
.t1-toktx{font:700 13px ui-sans-serif,system-ui;fill:#fff;text-anchor:middle}
.t1-bin{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.t1-thr{stroke:var(--accent,#6366f1);stroke-width:2;stroke-dasharray:6 5}
.t1-ban{fill:var(--accent,#6366f1)}
.t1-bantx{font:700 15px ui-sans-serif,system-ui;fill:#fff;text-anchor:middle}
.t1-gone{fill:var(--border,#d1d5db)}
.t1-gonetx{font:600 12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
@keyframes t1-g15{0%{transform:scaleX(0)}15%,100%{transform:scaleX(1)}}
@keyframes t1-k15{0%,14%{opacity:0;transform:translateY(-14px)}15%,100%{opacity:1;transform:translateY(0)}}
.t1-g15{animation:t1-g15 10s linear infinite}
.t1-k15{animation:t1-k15 10s ease-out infinite}
@keyframes t1-g25{0%{transform:scaleX(0)}25%,100%{transform:scaleX(1)}}
@keyframes t1-k25{0%,24%{opacity:0;transform:translateY(-14px)}25%,100%{opacity:1;transform:translateY(0)}}
.t1-g25{animation:t1-g25 10s linear infinite}
.t1-k25{animation:t1-k25 10s ease-out infinite}
@keyframes t1-g35{0%{transform:scaleX(0)}35%,100%{transform:scaleX(1)}}
@keyframes t1-k35{0%,34%{opacity:0;transform:translateY(-14px)}35%,100%{opacity:1;transform:translateY(0)}}
.t1-g35{animation:t1-g35 10s linear infinite}
.t1-k35{animation:t1-k35 10s ease-out infinite}
@keyframes t1-g45{0%{transform:scaleX(0)}45%,100%{transform:scaleX(1)}}
@keyframes t1-k45{0%,44%{opacity:0;transform:translateY(-14px)}45%,100%{opacity:1;transform:translateY(0)}}
.t1-g45{animation:t1-g45 10s linear infinite}
.t1-k45{animation:t1-k45 10s ease-out infinite}
@keyframes t1-g55{0%{transform:scaleX(0)}55%,100%{transform:scaleX(1)}}
@keyframes t1-k55{0%,54%{opacity:0;transform:translateY(-14px)}55%,100%{opacity:1;transform:translateY(0)}}
.t1-g55{animation:t1-g55 10s linear infinite}
.t1-k55{animation:t1-k55 10s ease-out infinite}
@keyframes t1-g65{0%{transform:scaleX(0)}65%,100%{transform:scaleX(1)}}
@keyframes t1-k65{0%,64%{opacity:0;transform:translateY(-14px)}65%,100%{opacity:1;transform:translateY(0)}}
.t1-g65{animation:t1-g65 10s linear infinite}
.t1-k65{animation:t1-k65 10s ease-out infinite}
@keyframes t1-gA4{0%{transform:scaleX(0)}65%,100%{transform:scaleX(.5)}}
@keyframes t1-gA6{0%{transform:scaleX(0)}65%,100%{transform:scaleX(.4)}}
.t1-gA4{animation:t1-gA4 10s linear infinite}
.t1-gA6{animation:t1-gA6 10s linear infinite}
@keyframes t1-fade{0%,92%{opacity:1}98%,100%{opacity:0}}
.t1-fade{animation:t1-fade 10s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.t1-fade,.t1-g15,.t1-g25,.t1-g35,.t1-g45,.t1-g55,.t1-g65,.t1-k15,.t1-k25,.t1-k35,.t1-k45,.t1-k55,.t1-k65,.t1-gA4,.t1-gA6{animation:none}}
</style>
<text class="t1-lbl" x="20" y="26">8 tool-using attempts</text>
<text class="t1-lbl" x="470" y="26">answer bins (votes)</text>
<g class="t1-fade">
<text class="t1-lbl" x="20" y="62">A1</text>
<rect class="t1-track" x="56" y="46" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-g35" x="56" y="46" width="300" height="22" rx="4"/>
<text class="t1-lbl t1-k35" x="368" y="62">512</text>
<text class="t1-lbl" x="20" y="106">A2</text>
<rect class="t1-track" x="56" y="90" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-g55" x="56" y="90" width="300" height="22" rx="4"/>
<text class="t1-lbl t1-k55" x="368" y="106">47</text>
<text class="t1-lbl" x="20" y="150">A3</text>
<rect class="t1-track" x="56" y="134" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-g15" x="56" y="134" width="300" height="22" rx="4"/>
<text class="t1-lbl t1-k15" x="368" y="150">512</text>
<text class="t1-lbl" x="20" y="194">A4</text>
<rect class="t1-track" x="56" y="178" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-half t1-gA4" x="56" y="178" width="300" height="22" rx="4"/>
<g class="t1-k65"><rect class="t1-gone" x="56" y="178" width="300" height="22" rx="4"/><text class="t1-gonetx" x="368" y="194">cancelled</text></g>
<text class="t1-lbl" x="20" y="238">A5</text>
<rect class="t1-track" x="56" y="222" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-g45" x="56" y="222" width="300" height="22" rx="4"/>
<text class="t1-lbl t1-k45" x="368" y="238">512</text>
<text class="t1-lbl" x="20" y="282">A6</text>
<rect class="t1-track" x="56" y="266" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-third t1-gA6" x="56" y="266" width="300" height="22" rx="4"/>
<g class="t1-k65"><rect class="t1-gone" x="56" y="266" width="300" height="22" rx="4"/><text class="t1-gonetx" x="368" y="282">cancelled</text></g>
<text class="t1-lbl" x="20" y="326">A7</text>
<rect class="t1-track" x="56" y="310" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-g25" x="56" y="310" width="300" height="22" rx="4"/>
<text class="t1-lbl t1-k25" x="368" y="326">128</text>
<text class="t1-lbl" x="20" y="370">A8</text>
<rect class="t1-track" x="56" y="354" width="300" height="22" rx="4"/>
<rect class="t1-bar t1-g65" x="56" y="354" width="300" height="22" rx="4"/>
<text class="t1-lbl t1-k65" x="368" y="370">512</text>
<g class="t1-k15"><rect class="t1-tok" x="474" y="344" width="72" height="30" rx="5"/><text class="t1-toktx" x="510" y="364">A3</text></g>
<g class="t1-k25"><rect class="t1-tokn" x="594" y="344" width="72" height="30" rx="5"/><text class="t1-toktx" x="630" y="364">A7</text></g>
<g class="t1-k35"><rect class="t1-tok" x="474" y="308" width="72" height="30" rx="5"/><text class="t1-toktx" x="510" y="328">A1</text></g>
<g class="t1-k45"><rect class="t1-tok" x="474" y="272" width="72" height="30" rx="5"/><text class="t1-toktx" x="510" y="292">A5</text></g>
<g class="t1-k55"><rect class="t1-tokn" x="714" y="344" width="72" height="30" rx="5"/><text class="t1-toktx" x="750" y="364">A2</text></g>
<g class="t1-k65"><rect class="t1-tok" x="474" y="236" width="72" height="30" rx="5"/><text class="t1-toktx" x="510" y="256">A8</text></g>
</g>
<path class="t1-bin" d="M470 196 V378 H550 V196"/>
<text class="t1-big" x="510" y="400">512</text>
<path class="t1-bin" d="M590 196 V378 H670 V196"/>
<text class="t1-big" x="630" y="400">128</text>
<path class="t1-bin" d="M710 196 V378 H790 V196"/>
<text class="t1-big" x="750" y="400">47</text>
<line class="t1-thr" x1="460" y1="234" x2="796" y2="234"/>
<text class="t1-sub" x="470" y="226">4 votes: stop</text>
<g class="t1-fade"><g class="t1-k65"><rect class="t1-ban" x="470" y="50" width="320" height="40" rx="8"/><text class="t1-bantx" x="630" y="76">stop: 4 agree on 512</text></g></g>
<text class="t1-sub" x="20" y="430">bars grow as each attempt reasons and runs code; a finished attempt drops one vote</text>
</svg>
<figcaption>Illustrative: the AIMO 3 backbone rule, up to 8 attempts, stop at 4 agreeing answers.</figcaption>
</figure>

The animation is the AIMO 3 backbone. All five top-ten AIMO 3 writeups (ranks 1, 2, 3, 5, 7) ran `gpt-oss-120b` with 8 tool-using attempts at temperature 1.0 and stopped when 4 agreed, forked from Andreas Bisiadis's (546th) notebook.

More samples stopped paying early wherever it was measured. Numina found nothing beyond 48. In AIMO 3, SKobayak (3rd) found 16 solvers worse than 8, varianceofx (2nd) found more than 8 broke the budget, Kunal Aarse (359th) found 8 full-length attempts beat 16 or 32 short ones, and Le Bao (1588th) lost 5 to 11 problems with more. In ARC 2026, Tufa Labs measured 2 passes against 10 at -0.2 plus or minus 1.3.

![Illustrative curves: sixteen samples at correlation 0.3 are worth about 2.9 independent votes](/imgs/blogs/kaggle-llm-test-time-compute-playbook-9.webp)

The reason is correlation. Natapong Nitarach (AIMO 3, 1644th) wrote N_eff = N / (1 + (N - 1) rho): samples from one model on one prompt share blind spots, and 82 to 86% of his misses lost by a single vote. So diversity mattered as much as count. imagination-research (AIMO 2, 2nd) split 15 samples into 7 chain-of-thought and 8 code prompts; Aliev (3rd) branched 5 traces into 10 to 14 with [prefix caching](/blog/machine-learning/model-serving/prefix-caching-and-radixattention), cheap votes paid for in correlation; AIMO_exp (AIMO 3, 1469th) used 5 prompt families. In ARC 2026 the strongest diversity was whole pipelines: Fields Model's second independent solver added 6.11 points.

Drawing with LLMs had nothing to count: the winner kept the best of 64 SSD-1B images by a re-implemented aesthetic score, so best-of-n needs a scorer.

## 3. Smarter selection: weights, scorers and reward models

![NemoSkills: majority vote trails pass@16 by 13.3 points; GenSelect closes much of it and was not shipped](/imgs/blogs/kaggle-llm-test-time-compute-playbook-3.webp)

NemoSkills measured maj@16 at 66.8 against pass@16 at 80.1: 13.3 points where a correct trace existed and lost the vote. Four selection families shipped:

- **Penalties.** after exams (AIMO 1) down-weighted answers below 10 and numbers from the statement, worth one problem (20 private without, 21 with); codeinter (4th) weighted answers 0 to 5 at 0.25; arek-paterek (AIMO 2, 20th) discounted programs sharing long prefixes.
- **Reward models.** CMU_MATH (AIMO 1, 2nd) ran a 7B outcome [reward model](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences) on the second T4: 2 of 10 training problems became 4. How I Learned to Stop Worrying (Deep Past, 3rd) chose translations with a Qwen3-8B pairwise reward model.
- **Confidence.** 4 of the 5 top-ten AIMO 3 writeups weighted answers by inverse token entropy; varianceofx scored 2.0 x vote share + 0.3 / median entropy + 0.5 consensus so one confident wrong attempt cannot win.
- **Proxy judges.** Drawing's hidden VQA metric was approximated locally: PaliGemma (tomirol, 5th), SigLIP (CP GMs, 3rd), a VQA proxy with an OCR gate (Kevin Clark, 4th; BERA, 10th).

The illustrative toy below runs three rules over one invented set of attempts.

```python
# Illustrative toy of three selection rules seen on AIMO leaderboards. Not any team's code.
# Each attempt: (answer, mean token entropy). Lower entropy = the model was more sure.
from collections import defaultdict

ATTEMPTS = [(512, 0.60), (512, 0.70), (512, 0.80),   # three ordinary, agreeing attempts
            (64, 0.05),                              # one confident attempt, wrong
            (7, 0.50), (7, 0.55), (7, 0.60), (7, 0.65)]  # a number lifted from the statement
STATEMENT_NUMBERS = {7, 12}

def majority(attempts):
    votes = defaultdict(float)
    for ans, _ in attempts:
        votes[ans] += 1
    return max(votes, key=votes.get), dict(votes)

def inverse_entropy_sum(attempts):                   # pure confidence sum
    votes = defaultdict(float)
    for ans, h in attempts:
        votes[ans] += 1 / h
    return max(votes, key=votes.get), {a: round(v, 2) for a, v in votes.items()}

def share_first(attempts, penalty=0.25):             # vote share dominates, entropy breaks ties,
    votes = defaultdict(float)                       # suspicious answers are down-weighted
    for ans, h in attempts:
        w = penalty if (ans < 10 or ans in STATEMENT_NUMBERS) else 1.0
        votes[ans] += w + 0.01 * (1 / h)
    return max(votes, key=votes.get), {a: round(v, 2) for a, v in votes.items()}

for rule in (majority, inverse_entropy_sum, share_first):
    pick, scores = rule(ATTEMPTS)
    print(f"{rule.__name__:20s} -> {pick:4d}   {scores}")
```

```console
majority             ->    7   {512: 3.0, 64: 1.0, 7: 4.0}
inverse_entropy_sum  ->   64   {512: 4.35, 64: 20.0, 7: 7.02}
share_first          ->  512   {512: 3.04, 64: 1.2, 7: 1.07}
```

Majority picks the statement number, the entropy sum the confident wrong attempt, share-first with a penalty picks 512.

Learned selectors mostly did not ship. GenSelect lost to the clock. Barbadillo's ARC 2024 verifier beat voting offline and not on the leaderboard. flamingice (AIMO 3, 827th) saw GenSelect, routers and GRPO all lose to a baseline averaging 40.78 over 9 reruns. okiek (ARC 2026, 4th) computed perfect selection would add 0.8 points: the bottleneck had become generating a right answer at all.

## 4. Tool-integrated reasoning

![Numina, AIMO 1, out of 50: chain of thought 8, one program 16, multi-step tool use 27](/imgs/blogs/kaggle-llm-test-time-compute-playbook-8.webp)

A vote works only if correct traces outnumber wrong ones, and running Python inside the reasoning raises that ratio more than any selector. Numina's AIMO 1 numbers, same base and hardware: chain of thought 8 public, one program per solution 16, traces that write code, read the output and write more code 27, then 29 private. Their SC-TIR samples 48 traces, executes each code block, appends the output, repeats up to 4 rounds, prunes broken traces and votes.

Tools cost time: NemoSkills' tool model averaged 15,834 tokens against 11,203, and a 0.3 CoT plus 0.7 TIR weight merge scored 69.1 maj@16 at 12,489. By AIMO 3 every top-ten team ran a persistent Jupyter kernel per attempt, overprovisioned two to one because a hung kernel kills an attempt, and Xander (405th) weighted votes by execution health.

## 5. Early stopping and spending the clock

Stop paying for votes that cannot change the outcome. imagination-research stopped each *sample* at its first code block or `\boxed{}`. NemoSkills stopped each *question* when 4 of 5 agreed, or after 10 of 12 finished. farsail (AIMO 2, 11th) also stopped when hopeless, such as 6 distinct answers among 8. varianceofx stopped once the leader could not be caught; okiek (ARC 2026) ended each session at its first verified program.

Saved seconds matter only if something spends them. NemoSkills gave each question 350 seconds, pooled the unused time, and let a hard question draw up to 210 more.

![Toy: a flat split solves 4 of 8 questions, a time pool 7, reversed order 6](/imgs/blogs/kaggle-llm-test-time-compute-playbook-4.webp)

```python
# Illustrative toy: a fixed per-question split against a NemoSkills-style time buffer.
# Not any team's code. Eight questions arrive in a fixed order; each needs `need` seconds
# of generation before the vote converges. Numbers are invented.
NEED = [100, 520, 150, 610, 90, 480, 200, 400]

def fixed_split(need, per_q=360):                 # 5 h / 50 questions = 360 s each
    return [n <= per_q for n in need]

def buffer_policy(need, base=350, max_draw=210):  # NemoSkills: 350 s base, draw up to 210 s
    pool, solved, ceilings = 0, [], []
    for n in need:
        ceiling = base + min(max_draw, pool)      # never more than 560 s on one question
        used = min(n, ceiling)
        ceilings.append(ceiling)
        solved.append(n <= ceiling)
        pool += base - used                       # unused base time flows into the pool
    return solved, ceilings

fixed = fixed_split(NEED)
buf, ceil = buffer_policy(NEED)
print("ceilings :", ceil)
print("fixed    :", sum(fixed), "of", len(NEED), "solved")
print("buffer   :", sum(buf), "of", len(NEED), "solved")
print("reversed order, buffer:", sum(buffer_policy(NEED[::-1])[0]), "of", len(NEED))
```

```console
ceilings : [350, 560, 430, 560, 420, 560, 550, 560]
fixed    : 4 of 8 solved
buffer   : 7 of 8 solved
reversed order, buffer: 6 of 8
```

Reverse the order and the pool solves 6, because hard questions arrive before easy ones bank time. So sravn (AIMO 2, 4th) refused time management, Numina fixed N and M, and Chew Kok Wah (AIMO 3, 873rd) went static to stop 35-to-45 swings, while codeinter (AIMO 1, 4th) built an adaptive TimeManager and TAMU-TACO (AIMO 3, 5th) clipped budgets to 300 to 900 seconds, tuned over up to 768 full runs with hard problems placed front, middle and back. Test several orders and both camps can be right. In ARC 2026, _hans (7th) pooled 86k tokens per task with a 160k to 192k floor for hard ones: 98.5 locally against 92.4.

## 6. Test-time training: the test set carries its own training data

ARC and Jigsaw items arrive with labelled examples of their own rule, so inference becomes a small training job. On ARC it dominated for two years, then hit a wall.

![An ARC task's three demonstrations become 24 training episodes; a Jigsaw row's four examples become four training rows](/imgs/blogs/kaggle-llm-test-time-compute-playbook-6.webp)

**ARC 2024: the idea wins.** Every task is a new rule, so a frozen model is always out of distribution; but three demonstrations, rotated and recoloured, give dozens of training rows for exactly that rule. The ARChitects (1st, 53.5) trained a rank-64 LoRA on the hidden demonstrations in the notebook, time-boxed so search and scoring kept their share of 12 hours. Guillermo Barbadillo (2nd, 40.00) trained one model per task, leave-one-out over the demonstrations, about 300 steps each: one model went from 11 to 33 solved tasks, the largest single ablation in any ARC writeup. Nikola Hu (13th) took a 162M from-scratch transformer from 4 points to 30 with it. William Wu (4th) placed with DSL search yet called test-time training the state of the art.

**ARC 2025: it becomes universal.** Every scored top-ten writeup trained per task. NVARC (1st, 24.03) fitted a rank-256 LoRA per puzzle on its own Qwen3-4B, pretrained on puzzles it synthesised offline. The ARChitects (2nd) moved to the LLaDA-8B diffusion model: 128 test-time steps per task on one L4, then 102 steps of recursive soft-mask refinement. MindsAI and Tufa Labs (3rd, 12.64) ran about 45,000 test-time steps on a 660M CodeT5. Barbadillo (5th) measured search alone at 23.3% against search-and-learn at 28.3%; ippeiogawa (6th) found cutting epochs to finish on time "dropped a lot"; jojobagel (250th) saw double descent in steps on a 0.5B model.

![MindsAI and Tufa Labs: test-time training and augmentation voting each about 410 to 430 percent over zero-shot, together about 812](/imgs/blogs/kaggle-llm-test-time-compute-playbook-13.webp)

MindsAI's ablation transfers: the two techniques compose almost perfectly. They also found seed ensembling beat doubling training and voting samples by 6.2% at equal compute.

**ARC 2026: the wall.** Only 1 of 15 top-20 ARC-AGI-2 writeups trained at test time. Mark_RowSet (2351st) rebuilt NVARC and measured how often the correct answer appears anywhere in the candidate pool.

![Correct answer reaches the candidate pool: 77 percent of ARC-AGI-1 tasks, 8 percent of ARC-AGI-2](/imgs/blogs/kaggle-llm-test-time-compute-playbook-14.webp)

Null Hypothesis Enthusiasts (135th) agreed: nine in ten missed outputs were never generated, not misranked. No rescoring fixes a pool without the answer. Where it still pays, it is a component: nvbanana (6th, CPMP and Darragh) gave a 27B direct-grid model a rank-16 LoRA per puzzle, worth about 20 to 25 points to that model, voted 48 grids, and routed the lowest-vote 20% of tasks to a verified coding agent, 81.39 to 83.89 public. yu_kuo14 (144th) capped training at 6.5 hours and gave the rest to verified programs, 30.21 private average against 22.88; Chih-Kai Wang (152nd) did the same.

**Jigsaw: the same move on text.** Each test row carried two positive and two negative example comments, and 14 of the 15 top-20 writeups trained on them. Guanshuo Xu (1st) trained six LoRAs inside 11 hours on two T4s, loss on the Yes/No token only; the 2nd-place team ran four in parallel; Sergio Papadakis (3rd) started from a LoRA pretrained on public rules; Dream Team (4th) let a 4B model pick about 8,000 uncertain test rows as soft pseudo-labels for a 14B, 0.9286 private against 0.9264.

## 7. Search: depth-first, program and beam

Sampling draws random completions and hopes the right one recurs. Search enumerates them on purpose.

![Illustrative token tree: a probability cutoff prunes branches, three grids survive and are rescored under 8 views](/imgs/blogs/kaggle-llm-test-time-compute-playbook-12.webp)

**Depth-first search.** The ARChitects replaced sampling with a DFS returning every completion whose cumulative probability stays above a cutoff. Sampling keeps redrawing the top answer; DFS visits each plausible grid once. Their paper reports the selection about 25% better than baseline for 10 to 17 extra minutes per 100 tasks. NVARC batched it in 2025; Lonnie (4th) shipped the public fork with a new seed; rxe (8th) went from 8 to 10.4 public by letting it skip low-probability tokens.

**Program search.** Hand-written DSL search still placed in 2024: alijs (3rd) kept functions reproducing a demonstration, 14 points over the public 26-point notebook; William Wu searched a DAG of transformations and credited 12 hours and 30 GB of RAM; PoohAI (5th) filtered each solver's typical errors, since "removing wrong attempts is easier" than picking right ones. NVARC found test-time program search too slow in 2025 and moved it into generating training data.

**Beam search.** In Deep Past translation, M & J & M (6th) ran 15 models x 4 beams x 4 outputs in 208 minutes, kwa (11th) found beams beat nucleus and epsilon sampling, and Karl (20th) judged MBR on one model's beams, worth 0 to 0.3, "not worth 2x time".

## 8. Augmentation voting: ask the question eight ways

![Eight views of a toy ARC task mapped back: six agree, two errors land on different cells](/imgs/blogs/kaggle-llm-test-time-compute-playbook-5.webp)

A right answer should survive rotating the puzzle. Errors made in different views land on different cells once mapped back, so they split their votes. Barbadillo made 96 predictions per task this way, MindsAI 10,000. The ARChitects scored instead of counting: each DFS candidate is ranked by the product of its probabilities under 8 views, so a grid likely from every angle beats one very likely from one. NVARC kept the 8 views; jojobagel ran 16.

Classifiers used the cheap version. In LMSYS, swapping responses A and B is a second view: In The Arena (3rd) measured it at about 0.007 log loss, and BlackPearl (1st), Rist (2nd), CAST (4th), Team Danube (5th), Shelton (18th) and MRIC (19th) averaged both orders, while Ebi (9th) did slightly better training a second model on swapped data. In the Science Exam, Preferred ChattyKids (5th) packed 5 option rotations into one sequence, kurupical (13th) used four retrieval-rank bands, while Preferred Scantron (4th), kaggle is few shot learner (12th), Chris Deotte (95th) and Bartley (193rd) varied contexts or option order. In Eedi, CQYR (2nd) reversed candidate order, Waseda Pochi (3rd) shuffled it (public up, private flat), terekaerumasahmet (7th) ran order TTA, Serhii Parakhin (94th) required 3 agreeing shuffles. In Jigsaw, takaito's team (11th) and losingself (12th) recombined example comments.

## 9. Verification by execution: write a program, then check it

The 2026 ARC-AGI-2 winners did not train on the test. A general model wrote Python, and the program had to reproduce the demonstrations before anyone trusted it. All 15 top-20 writeups did this.

![Illustrative toy: program A reproduces three of three demonstrations and is submitted; program B one of three, rejected](/imgs/blogs/kaggle-llm-test-time-compute-playbook-11.webp)

Why it fits ARC: a demonstration pair is a free unit test, and a program, unlike a predicted grid, can be run on it. The leaders:

- **Fields Model (1st, 91.25):** two independent solvers with 200k-token budgets and an execution-capable refiner; the second solver added 6.11 points, the refiner 4.58, a third candidate nothing at 37% more tokens.
- **Tufa Labs (2nd, 90.00):** up to 10 bare passes, grids ranked by how many passes produced them, ties by self-confidence; a mandatory `check()` cost 2.6 points against an optional one.
- **I have an overfitting problem (3rd, 87.22):** automatic backtest, up to 3 extra attempts when fewer than 2 programs verified; 4 runs of one notebook read 83.89 to 88.06.
- **okiek (4th):** stop at the first verified program, about 3 sessions per task, vote; pass@2 was 80.6, 83.2, 86.8, 89.9 at 80k, 100k, 160k, 320k tokens. Accuracy is a function of tokens.
- **Majkel1337 (5th):** accept only programs reproducing every pair; one session scored 100.4 of 120 locally at 74k tokens, two pooled 110.5.
- **_hans (7th), Ravi Teja Chilakala (8th):** measured the catch below; Ravi's first answers were right 76.9% of the time, any of four 92.3%.
- **S & M & N & S & Y (9th), Domdolus Tolus (11th), rabbithole (12th), Datatech Club (13th), ArcVN (15th), 復活の混テキスト (18th), V / A / M (20th):** variations on the same loop, from two independent harnesses to 64 parallel attempts with the host re-running programs for free.

![ARC 2026: programs accepted early were mostly right, late ones mostly wrong (26 of 28 against 1 of 8)](/imgs/blogs/kaggle-llm-test-time-compute-playbook-10.webp)

A check is not proof. A program found late has been fitted to the pairs by trial and error: _hans counted 60 of 71 losses as train-consistent but wrong. Spend tokens on fresh independent attempts, not on grinding one session longer.

**Konwinski Prize: verification with a penalty.** An agent patches a real GitHub issue; a wrong patch costs what a right one earns. Eduardo Rocha de Andrade (1st, 0.058) generated 5 reproduction tests and 8 patches (1 greedy, 3 sampled per location), kept only those turning a failing test green without breaking others, skipped an issue after 12 minutes and all after 20 hours. Camaro (2nd) added an LLM solvability judge and retried edits up to 5 times, warning "too strict a verifier rejects everything". akami (3rd) skipped issues a LoRA classifier rated hard, Kenj (5th) every issue without a traceback, first lucky gold! (8th) picked weights by correct-to-wrong ratio, GraphNINJAs (15th) the patch nearest all others by edit distance.

![Genxxsky, K Prize: a strict test gate scores 0.016571; spending more tokens scores minus 0.008429](/imgs/blogs/kaggle-llm-test-time-compute-playbook-16.webp)

Genxxsky (4th) has the clean ablation: trying harder got fewer right, more wrong, and a negative score.

## 10. Agents on a clock: ARC-AGI-3

ARC-AGI-3 hands an agent 110 interactive games and one GPU for 9 hours. The scarce resource is which game gets the next token.

![xz: 17.5 level clears per million tokens early in a game, 6.0 after 150K tokens](/imgs/blogs/kaggle-llm-test-time-compute-playbook-15.webp)

xz (4th) measured that decay and built a priority queue on "restart value"; a hard restart at 200K tokens cost 4.7 points. Tufa Labs (1st) gave slots to games with the fewest tokens spent and offered an optional world model with automatic BFS (removing it cost 2.7, making it mandatory 3.5); speculative decoding was its biggest gain, 18.0 points. NVARC3 (3rd) ran 96 games in parallel at 2,211 tokens per second. Grigoriy Zatravkin and co (5th) switched to 512 experts live at minute 360, 50.48 to 54.55 public. the last dance (6th) allocated 25 seats by expected score, 27.9 to 39.3. Team Turducken (11th) and 復活の混テキスト (20th) verified rules and reset stuck games.

## 11. Text and classifiers: MBR and uncertainty cascades

![Illustrative: MBR picks the candidate at the centre of the cluster, not the outlier](/imgs/blogs/kaggle-llm-test-time-compute-playbook-17.webp)

**Minimum Bayes risk** is voting for free text: pick the candidate most similar on average to all the others. In Deep Past, DataTech Club (1st) ran 11 ByT5-XL models with 10 candidates each and an MBR selector over nearly 9 hours; Wisdom and Vitaly (4th) used chrF++ MBR over 4 models; Eleftheria 14 (9th) added lexicon and number checks; Kelvin (10th) lifted single models at 37.3 to 37.6 to 38.5 public; It's showtime! (15th) mixed ByT5 with Qwen3. Sampling inside MBR was a trap: Eleftheria 14 saw +2.95 locally and -2.7 on the leaderboard.

![Chris Deotte, MAP: small models on every row, larger ones on the 50, 10 and 6 percent most uncertain](/imgs/blogs/kaggle-llm-test-time-compute-playbook-18.webp)

**Uncertainty cascades** are early stopping for classifiers: score cheaply, spend the big model where the small one is unsure. In the WSDM Cup, whitefebruary (1st) re-ran swapped inputs on the 33% most uncertain rows, zhudong1949 (2nd) where probabilities differed by under 0.8, and PLaMo (3rd), Team Turing (7th) and monsaraida (12th) spent second passes only on uncertain shares of rows. Preferred ChattyKids, RAG to riches (Science Exam, 6th) and monsaraida and Masaya (MAP, 3rd) sent their least confident rows to a 70B-class model.

## 12. When the host owns the decoder

The [Nemotron challenge](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions) is the control: teams shipped a LoRA, Kaggle decoded once at temperature 0 with 7,680 output tokens. Test-time compute moved into the trace. Tong Hui Kang's Open Progress Prize baseline trained for the minimum token log-probability, since greedy decoding fails on its weakest token; NullSira (1st) wrote bits in hex and cut the median trace from 6,771 to 4,888 tokens to leave room for checking; /make-no-mistakes (4th) read shifts off anchor tables because brute force did not fit.

## 13. The technique matrix and the long tail

![Top two writeups of ten competitions by eleven techniques; sampling in 13 of 20, augmentation voting in 3](/imgs/blogs/kaggle-llm-test-time-compute-playbook-7.webp)

Across the top two writeups of ten competitions (Drawing's 3rd replaces its OCR-attack 2nd), sampling is in 13 of 20; weighted selection, code in the reasoning and clock pooling in 10 each; test-time training and agent loops in 6; majority vote, early stopping, search and verification in 5; augmentation voting in 3. Every remaining writeup, grouped:

**AIMO 1.** Early stops: The AI of Pi (36th), HayatoFujihara (41st). More samples: LeiZhou (50th), Mccocoful (56th), Ichigo_E (96th). Selection: MoriBob (53rd, re-ask among the top 5), Yasser (755th, pairwise). ISAKA Tsuyoshi (565th) fixed the parser.

**AIMO 2.** Time and batch tuning: usernam (5th), tascj (7th, unused time to the next question), MPWARE (8th, 5 seeds at 19,200 tokens). Early stops: ippeiogawa (18th, 3 identical), JK Piece (22nd, 33% of 12). Shorter traces, so more samples finish: Fast-Math-R1 (9th), So we cooked a model (50th), Daniel Phalen (118th). Prompting: Optimistix (133rd), C R Suthikshn Kumar (142nd).

**AIMO 3.** Entropy weighting: esprit (37th), Jeki Wan Taufik (163rd), Potrhino (372nd), Onur Fidaner (510th), AIMOx (776th), techtech69 (1038th), Bogo de Chan (1219th), Kolenkovskin (1813th), Mohammad Shadab Alam (2007th), Hail Mary (2048th), Cuppa Tea (2125th), Seungjun Lee (2215th), spriteai (2662nd). Majority and time: Lonnie (715th), FishMath (898th), Sweety Seelam (1130th), JK-Piece (1283rd), Anthony Nwafor (1613th), Ayman Hamed (2384th), Preet (2682nd), and forum posts by TildAlice, Aryan and Aneesh. Agents: riza temizel (210th), ippeiogawa (871st), IceBeam777 (889th, self-aggregation), Tong Hui Kang (1391st), ivan (1651st, a browser tool that raised maj@8 but cut pass@8), ayushokaay (2268th), The Silverhead Engineer (2387th, tree of thoughts), Batman's Butler (2713th, beam search), Christos Lazaridis (2746th).

**ARC 2024 and 2025.** Lyrialtus (21st, recolouring), C R Suthikshn Kumar (34th), ivan (61st, 3,000 induction samples), Simon Ouellette (1055th, GridCoder); VishnuDharma (1201st, DSL beam), Lyubomir Klyambarski (1427th, MAP-Elites); Tong Hui Kang (1026th) used none.

**ARC 2026 ARC-AGI-2.** Coding agents: Enes Kulak (22nd), artificialagencylab.com (28th), Ichnia (30th), ANKIT VIKAL (40th), Laureano Arcanio (46th, 48 gated REPL agents), Flying Pandas (49th, fresh sessions beat refinement), KaggleARC (63rd), ARC Mutants (70th). Test-time training and search: Vignesh A (394th), Дворкин Евгений Владимирович (476th), Liew Keong Han (604th), loxigicck (892nd), Viswa262003 (935th), InSociEUP (1327th), Adil Shamim (1788th), Oscar Ariza (1799th), test team please ignore (2034th), GoalsAchieved (2076th), Chimdi (2309th), abobakrosman87 (2536th), Mason Bradley Gilhool (3524th). No test-time method: Lashen Learning (25th), Mithil A Vakde (104th), Richard Freinschlag (168th).

**ARC 2026 ARC-AGI-3.** Throughput and scheduling: Lam Dang (31st), 大阪公立大学 & Maciej & Natalia (32nd), Tong Hui Kang (38th), Cakpo Vital (46th), arc-needs-to-be-agi (355th), Shehab Anwer (1623rd). Harness ideas that did not pay: Adil Shamim (95th), Raviksh Singh Dikola (726th), Viswa262003 (1342nd), Дворкин Евгений Владимирович (1768th), InSociEUP (2087th), Pandora (2125th), Tsitsino Dzotsenidze (2362nd); Adrien Thomas (3638th) gave no method. The 706 paper-track writeups include 133 on program synthesis, 108 on coding agents and 80 on test-time training.

**Jigsaw.** ducnh279 (6th), ktr (7th), Reddit comment moderators (8th), lllleeeo + mango (9th), ISE@JNU-1 (13th), hasibirok0 / kfsky / Kinosuke (15th), YF (18th), Chris Deotte (122nd), masspeaks (144th), kyotoman (182nd), stefanoclss (188th), and yangjiahua's follow-up.

**Drawing.** Grand Painting Artists (6th), Psiilu (8th), linrock (9th), Rock (12th), Howard (13th), phoenix^2 (14th), Mikhail Golubchik (15th), Coconut Tree on an Island (16th), chsh2 (18th), WXYZ123 (19th, early stop and banked time), Kawsar Hossain (26th), Tâm Anh Nguyễn Duy (44th), Rich Olson (80th), GraphNINJAs (135th): all best-of-n with a proxy scorer.

**Other text.** Deep Past: ebi & okumura (5th), DataBoom (13th), H&B&Z (14th, training on pseudo-labelled test), vinpro (19th), Musa Peker (50th), Aaron Bornstein's team (51st), ikgm (60th), less submissions (73rd), Taimo (161st), Jeki Wan Taufik (450th), guoyihao (forum). Prompt Recovery: the 3rd-place gate, Z.D.Z (5th), O Yuksel (11th). Detect AI Text, test pseudo-labels: 1st, 3rd (private 0.893 to 0.927), 4th, 5th, 14th. Make Data Count, cross-model votes: cm391 (5th), 反卷局重新起航 (7th).

## 14. What did not work

| Idea | Who | Result |
|---|---|---|
| More samples | Numina; SKobayak; Tufa Labs | No gain past 48; 16 worse than 8; 10 passes no better than 2 |
| Trained verifier | Barbadillo, ARC 2024 | Better offline, nothing on the leaderboard |
| TTT on ARC-AGI-2 | Mark_RowSet and others | Answer in the pool for 8% of tasks |
| Grinding one session | _hans; Ravi Teja Chilakala | Late programs mostly wrong |
| Trying harder on patches | Genxxsky, K Prize | Score went negative |
| Sampling inside MBR | Eleftheria 14, Deep Past | -2.7 on the leaderboard |

## 15. When to reach for each technique

Match the technique to the shape of the item. Discrete answers with minutes per item: samples plus Python, an early stop and a time pool. Items that ship examples: programs checked on them, and test-time training only if answers are reachable. Wrong answers that cost points: reproduction tests and abstention. Many episodes on one GPU: a token scheduler. Free text: beams plus MBR. Per-row probabilities: swap TTA and a cascade. A host-fixed decoder: shorter, checkable traces.

Before anything else: divide the clock by the item count; measure maj@k, pass@k and pool coverage to see whether selection or generation is broken; and submit the same notebook twice before trusting a two-point gain.

## References

**Competition**

- [AIMO 1](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize), [AIMO 2](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2), [AIMO 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3), [ARC 2024](https://www.kaggle.com/competitions/arc-prize-2024), [ARC 2025](https://www.kaggle.com/competitions/arc-prize-2025), [ARC 2026 ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2), [ARC 2026 ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3), [ARC 2026 paper track writeups](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups), [Konwinski Prize](https://www.kaggle.com/competitions/konwinski-prize), [Jigsaw](https://www.kaggle.com/competitions/jigsaw-agile-community-rules), [Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms), [Nemotron](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge), [LMSYS](https://www.kaggle.com/competitions/lmsys-chatbot-arena), [WSDM Cup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena), [Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam), [Eedi](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics), [MAP](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings), [Deep Past](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation), [Prompt Recovery](https://www.kaggle.com/competitions/llm-prompt-recovery), [Detect AI Text](https://www.kaggle.com/competitions/llm-detect-ai-generated-text), [Make Data Count](https://www.kaggle.com/competitions/make-data-count-finding-data-references)

**Writeups by rank** (284 linked: 229 from the eleven core competitions, 55 test-time writeups from nine others)

- AIMO 1 (12): [1st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution), [2nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/cmu-math-2nd-place-solution-all-code-and-datasets-), [3rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/after-exams-3rd-place-solution), [4th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/codeinter-4th-place-solution), [36th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/the-ai-of-pi-aimo-36th-place-solution), [41st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/hayatofujihara-41st-place-solution), [50th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516909), [53rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/moribob-53rd-place-solution), [56th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516856), [96th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/517137), [565th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/isaka-tsuyoshi-public-lb20-private-fail-write-up), [755th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/517303)
- AIMO 2 (16): [1st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/nemoskills-1st-place-solution-nemoskills), [2nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/572948), [3rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/573314), [4th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/573671), [5th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/574262), [7th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/572760), [8th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/571356), [9th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/571252), [11th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/573086), [18th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/573071), [20th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/arek-paterek-20th-place-solution-generate-lots-of-), [22nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/jk-piece-21st-place-solution), [50th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/so-we-cooked-a-model), [118th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/daniel-phalen-public-28-more-distillation-and-thin), [133rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/optimistix-a-bronze-for-prompt-engineering-public-), [142nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/c-r-suthikshn-kumar-aimo-2-bronze-medal-solution)
- AIMO 3 (46): [1st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/1st-place-solution-for-the-aimo3-competition), [2nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/2nd-place-solution-ai-mathematical-olympiad-prog), [3rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/3rd-place-solution-for-the-aimo3-competition), [5th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-tamu-taco-solution), [7th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/7th-place-solution-for-the-aimo3-competition), [37th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/38th-place-solution-prompt-to-shorten-thinking), [163rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/multi-attempt-tool-augmented-llm-for-olympiad-leve), [210th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/fighting-against-variance-under-time-constraint), [359th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/entropy-weighted-self-consistency-for-olympiad-lev), [372nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/potrhino-adaptive-test-time-optimization), [405th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/self-consistency-tir-with-python-verification), [510th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/behavioral-regularization-via-sft-on-gpt-oss-120b), [546th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/gpt-oss-120b-with-tools-technical-writeup), [612th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/scaling-inference-time-compute-for-mathematical-re), [715th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/hybrid-rag-multi-attempt-reasoning-with-persistent), [776th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/arya-praman-pslq-arya-1-a-resource-constrained), [827th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/every-improvement-failed-aimo3), [871st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3test), [873rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/road-to-deterministic-and-efficient-inference), [889th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/recursive-self-aggregation-with-difficulty-aware-s), [898th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/pushing-the-limits-post-training-high-capability), [1038th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/entropy-weighted-majority-voting-with-gpt-oss-120b), [1130th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/nevergiveup-majority-first-tool-augmented-reasoni), [1219th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-a-collection-of-delightful-side-quests), [1283rd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-inference-time-reasoning-optional-rag-and), [1391st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/attempts-to-get-gpt-oss-120b-to-collaborate), [1469th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/solving-imo-problems-with-five-minds), [1588th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/inference-time-engineering-for-imo-level-mathemati), [1613th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/competitive-olympiad-reasoning-under-kaggle-constr), [1644th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/model-capability-dominates), [1651st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/gpt-oss-browser-tool-for-math-reasoning), [1813th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/harmony-format-dead-ends-and-variance-in-aimo3), [2007th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/four-phase-adaptation-of-a-120b-model-for-tool-aug), [2048th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/a-practitioners-plateau-on-gpt-oss-120b-mxfp4), [2125th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/detecting-hard-problems-by-answer-diversity), [2215th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/less-prompting-more-trust), [2268th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/agentic-reasoning-model-gpt-oss-120b), [2384th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/spending-time-wisely-ignoring-entropy-ai-mathem), [2387th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/adaptive-treeofthoughts-with-eagle3-accelerated-mg), [2662nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo-3-writeup), [2682nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-writeup-preet), [2713th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/amo-agentic-math-orchestrator-for-olympiad-mathem), [2746th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/pushing-the-limits-of-general-purpose-llms-on-math), [forum TildAlice](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/673222), [forum Aryan](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/692408), [forum Aneesh](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/693736)
- ARC Prize 2024 (10): [1st](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf), [2nd](https://www.kaggle.com/competitions/arc-prize-2024/writeups/guillermo-barbadillo-2nd-place-solution-for-the-ar), [3rd](https://www.kaggle.com/competitions/arc-prize-2024/writeups/alijs-3rd-place-solution), [4th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution), [5th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/poohai-5th-place-solution), [13th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points), [21st](https://www.kaggle.com/competitions/arc-prize-2024/writeups/lyrialtus-21st-place-a-short-report), [34th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/c-r-suthikshn-kumar-arc-prize-2024-silver-medal-so), [61st](https://www.kaggle.com/competitions/arc-prize-2024/writeups/ivan-enhance-400k-barc-models-with-850k-vlm), [1055th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/simon-ouellette-code-submission-for-paper-award)
- ARC Prize 2025 (11): [1st](https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc), [2nd](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025), [3rd](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution), [4th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/arc-prize-2025-competition-writeup-5th-place), [5th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/exploring-the-combination-of-search-and-learn-for), [6th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb10-00-with-small-change-to-2024architects), [8th](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked), [250th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb-8-33-with-architects-approach-and-a-0-5b-model), [1026th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/my-attempt-at-arc-agi-2), [1201st](https://www.kaggle.com/competitions/arc-prize-2025/writeups/vishnudharma-arc-solver-a-hybrid-ai-framework), [1427th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/llm-guided-evolutionary-visual-transformation-0-s)
- ARC Prize 2026, ARC-AGI-2 (43): [1st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin), [2nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks), [3rd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck), [4th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3), [5th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup), [6th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution), [7th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea), [8th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem), [9th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup), [11th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution), [12th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution), [13th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4), [15th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis), [18th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f), [20th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash), [22nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training), [25th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get), [28th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2), [30th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p), [40th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t), [46th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on), [49th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4), [63rd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution), [70th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr), [104th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained), [135th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked), [144th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program), [152nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid), [168th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch), [394th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina), [476th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution), [604th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores), [892nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas), [935th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution), [1327th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n), [1788th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2), [1799th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/where-test-time-training-stops-time-aware-nvarc-o), [2034th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto), [2076th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ), [2309th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r), [2351st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin), [2536th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc), [3524th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)
- ARC Prize 2026, ARC-AGI-3 (21): [1st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks), [3rd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution), [4th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th), [5th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), [6th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview), [11th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken), [20th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee), [31st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4), [32nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup), [38th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache), [46th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat), [95th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi), [355th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su), [726th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne), [1342nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution), [1623rd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication), [1768th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026), [2087th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with), [2125th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t), [2362nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in), [3638th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)
- Konwinski Prize (7): [1st](https://www.kaggle.com/competitions/konwinski-prize/writeups/eduardo-rocha-de-andrade-1st-place-solution-write-), [2nd](https://www.kaggle.com/competitions/konwinski-prize/writeups/camaro-public-2nd-place-solution), [3rd](https://www.kaggle.com/competitions/konwinski-prize/writeups/3rd-place-solution), [4th](https://www.kaggle.com/competitions/konwinski-prize/writeups/4th-place-solution), [5th](https://www.kaggle.com/competitions/konwinski-prize/writeups/5th-place-solution), [8th](https://www.kaggle.com/competitions/konwinski-prize/writeups/first-lucky-gold-8th-place-solution), [15th](https://www.kaggle.com/competitions/konwinski-prize/writeups/graphninjas-public-4th-place-private-15th-place-so)
- Jigsaw Agile Community Rules (27): [1st](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/1st-place-solution), [2nd](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/2nd-place-solution), [3rd](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/3rd-place-solution), [4th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/4th-place-solution), [5th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/5th-place-solution-diverse-ensemble), [6th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/6th-place-solution), [7th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/7th-place-solution), [8th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/8th-place-solution-qwen3-14b3-llama2-13b1-b), [9th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/9th-place-solution), [11th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/11th-place-solution), [12th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/12th-place-solution), [13th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/13th-place-solution-using-positive-examples-from), [15th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/15th-place-solution), [17th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-solutionprivate-11th), [18th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-place-solution), [37th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/743184), [122nd](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613168), [144th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613720), [147th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614143), [159th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/665704), [173rd](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613090), [182nd](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613129), [188th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613131), [189th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613108), [251st](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613320), [1144th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/618866), [follow-up yangjiahua](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614439)
- Jigsaw Agile Community Rules forum versions of the same writeups: [1st, Guanshuo Xu](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305), [3rd, Sergio Manuel Papadakis](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613324), [11th, takaito / Muj!rush! / yukko / miyaki](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613506)
- Drawing with LLMs (23): [1st](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581027), [2nd](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581023), [3rd](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581024), [4th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581108), [5th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581128), [6th](https://speakerdeck.com/rist/drawing-with-llms), [8th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581095), [9th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581061), [10th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581213), [12th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581034), [13th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581032), [14th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581063), [15th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581051), [16th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581094), [18th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582286), [19th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581012), [26th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581069), [28th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581043), [44th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581194), [45th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582242), [77th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581106), [80th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581175), [135th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581015)
- Nemotron Reasoning Challenge (13): [1st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution), [2nd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-place-solution), [3rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/3rd-place-solution), [4th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/4th-place-solution), [5th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/domdolus-tolus-solution), [6th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-public-6th-private-place-solution), [7th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/7th-place-solution-solving-bitmanipulation-via-st), [9th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/9th-place-solution-human-auditable-cot), [10th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/10th-place-solution), [13th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/13th-place-solution), [15th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/wip-lb15-extension-to-huikangs-progress-prize), [unranked Tong](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/689915), [18th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/18th-solution-from-deterministic-solvers-to-learn)
- LMSYS Chatbot Arena (7): [1st](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629), [2nd](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685), [3rd](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766), [4th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067), [5th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669), [18th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527595), [19th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/528288)
- WSDM Cup (5): [1st](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902), [2nd](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948), [3rd](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584), [7th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589), [12th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614)
- LLM Science Exam (7): [4th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446307), [5th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446293), [6th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447647), [12th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446301), [13th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446231), [95th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/chris-deotte-top-100-solution-fast-rapids-tf-idf-r), [193rd](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/bartley-191st-place-solution)
- Eedi (4): [2nd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution), [3rd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-), [7th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/terekaerumasahmet-private-7th-public-2nd-pl), [94th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551396)
- MAP (2): [3rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/3rd-place-solution), [18th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/18th-place-pyramid-ensemble)
- Deep Past (20): [1st](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353), [3rd](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425), [4th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685925), [5th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684847), [6th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684231), [9th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685928), [10th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684211), [11th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684429), [13th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686956), [14th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684236), [15th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684819), [19th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684381), [20th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684267), [50th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684246), [51st](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684243), [60th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686304), [73rd](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684235), [161st](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685251), [450th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/704840), [forum guoyihao](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684265)
- LLM Prompt Recovery (3): [3rd](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621), [5th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079), [11th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569)
- Detect AI Generated Text (5): [1st](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295), [3rd](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333), [4th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179), [5th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093), [14th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193)
- Make Data Count (2): [5th](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/5th-place-by-standing-on-the-shoulders-of-giants), [7th](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/7th-place-solution)

**Code**

- [the ARChitects, ARC Prize 2024 repository](https://github.com/da-fr/arc-prize-2024)

**Papers and other sources**

- [the ARChitects, ARC Prize 2024 technical report](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf)
- [ARC Prize 2026 results analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- Posts on this site: [aimo-progress-prize-2-published-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions), [kaggle-aimo-progress-prize-1-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions), [kaggle-aimo-progress-prize-3-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions), [kaggle-arc-prize-2024-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions), [kaggle-arc-prize-2025-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions), [kaggle-arc-prize-2026-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions), [kaggle-drawing-with-llms-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-drawing-with-llms-solutions), [kaggle-jigsaw-agile-community-rules-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions), [kaggle-konwinski-prize-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions), [kaggle-nvidia-nemotron-reasoning-challenge-solutions](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions), [prefix-caching-and-radixattention](https://halleywiki.com/blog/machine-learning/model-serving/prefix-caching-and-radixattention), [reward-modeling-from-human-preferences](https://halleywiki.com/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences), [test-time-compute-scaling](https://halleywiki.com/blog/machine-learning/scaling-laws/test-time-compute-scaling)
