---
title: "AIMO Progress Prize 3: what a leaderboard of ties teaches"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "In AIMO 3 every documented top team ran the same open model from the same public notebook, ranks 1 to 4 tied at 44.0 and ranks 5 to 20 tied at 43.5. This is what the five published top-20 writeups did, how much of the order is noise, and what still transfers."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "aimo", "math-reasoning", "gpt-oss", "self-consistency", "tool-integrated-reasoning", "test-time-compute", "llm-inference", "evaluation-noise"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 51
---

> **TL;DR.** AIMO Progress Prize 3 (November 2025 to April 2026) asked 3,450 teams to solve 50 hidden olympiad problems on one H100 in five hours, and scored the private set by running each notebook twice. Exalted Joseph took first with 44.0 out of 50, but so did ranks 2, 3 and 4, and ranks 5 to 20 all scored 43.5. Every one of the five teams that published a writeup ran `gpt-oss-120b` with no training, forked from the same public notebook. **Decisive lever: test-time compute, specifically inference engineering on a shared notebook.** **The one lesson:** when the field shares a backbone, the leaderboard measures run-to-run noise more than skill, so the useful knowledge is in the writeups that measured that noise, not in the rank order.

![The lever strip: of the five levers that decided Kaggle LLM competitions, AIMO 3 was decided by test-time compute, and above 43.5 the order is noise](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-1.webp)

The strip above is the mental model for this post. In the [prequel on AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions), the winner trained its own model and data construction decided first place. A year later the hardware became one big GPU, an open-weight 120B reasoning model became legal, and the competition collapsed onto one recipe. The question stopped being "what did the winner do differently" and became "how would you even know whether anyone did".

That is the theme of this post: the scorecard is mostly ties and missing writeups, so the value is in the shared backbone, the five published solutions, and the writeups that measured the noise floor. The series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), explains the notebook format this post assumes.

## 1. The task in 60 seconds

![The AIMO 3 notebook budget card and an illustrative toy problem showing the out-of-range answer trap](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-2.webp)

AIMO 3 ran from 2025-11-20 to a final submission deadline of 2026-04-15. The host wrote 110 original problems in algebra, combinatorics, geometry and number theory, "from National Olympiad level all the way up to IMO standard", and designed them to be hard for the open LLMs of the day. Ten were reference problems released with full worked solutions, 50 were public, 50 were private. Your notebook receives one problem at a time through an evaluation API and returns an integer.

Two details changed from earlier rounds. Answers are integers from 0 to 99999 with any modulus stated explicitly (AIMO 1 and 2 used an implicit "mod 1000"), and Kaggle added H100 machines available only to AIMO 3 notebooks. The card in the figure is the whole budget: one H100 80 GB, a 5-hour GPU notebook, internet off, one submission a day, teams of up to 20, and 3,450 teams in the field (host recap).

The rules allowed open-weight models that are "reasonably accessible to all" and of "minimal cost", and required winners to release their solutions on HuggingFace and pass stricter reproducibility checks. That rule matters later. The pool was USD 2,207,152: USD 262,144, 131,072, 65,536, 32,768 and 16,384 for places 1 to 5, a USD 1,589,248 grand prize for 47 out of 50 on both sets (not awarded), and USD 110,000 of new extra prizes.

The toy problem in the figure is illustrative, not from the competition. It shows the failure the 2nd-place team found most often: the model solves the problem, then boxes the raw integer 123456789 instead of its remainder modulo 100000, which is 56789.

## 2. The metric, with a worked toy score

The public leaderboard was simply the number of public problems solved, out of 50. The private leaderboard used what the host called **AIMO 3 Multirun-Accuracy**, or penalized accuracy: the notebook runs twice over the 50 private problems, and each problem scores

$$
s_i = \tfrac{1}{2}\left(\mathbb{1}[\text{run 1 correct}] + \mathbb{1}[\text{run 2 correct}]\right) \in \{0,\ 0.5,\ 1\},
\qquad \text{score} = \sum_{i=1}^{50} s_i .
$$

A submission had to finish both reruns to be scored at all.

![Two-run penalized accuracy on five toy problems: both runs right scores 1, one run right scores 0.5, the total is 3.0 out of 5](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-3.webp)

On the toy above, P1 and P4 are solved in both runs (1 each), P2 and P5 in exactly one run (0.5 each), and P3 in neither. The total is ${1 + 0.5 + 0 + 1 + 0.5 = 3.0}$ out of 5.

Why bother running twice? Suppose a notebook solves problem $i$ with probability $p$ on any one run, independently. Then the two-run score has

$$
\mathbb{E}[s_i] = p^2 \cdot 1 + 2p(1-p)\cdot 0.5 = p,
\qquad
\operatorname{Var}[s_i] = \tfrac{1}{2}\,p(1-p).
$$

The expected score equals the single-run expectation; the metric only halves the variance per problem. The host knew temperature-1.0 sampling makes every notebook a random variable and paid for a second run to shrink the luck. But halving the variance shrinks the standard deviation by $\sqrt{2}$, not by two, and that arithmetic is the story of the final leaderboard (section 4).

## 3. What made it hard

Three things, in order of how much they decided.

**The problems.** Per the host, "ROLLER" was solved by no submission in both runs, even with the field's effective pass@N around 4,000; "ACUTES" was solved in both runs by exactly one.

**The clock.** TAMU-TACO (5th) did the arithmetic: ${(18{,}000 - 600) / 50 = 348}$ seconds per problem after a 600-second setup, while the fastest correct reference solve they saw took 212 seconds.

**The single dominant model.** OpenAI's `gpt-oss-120b` (the model card lists about 117B total and 5.1B active parameters; the 1st-place writeup says about 12B active, its own number) fit on one H100, ran in vLLM, used Python as a tool, and was hard to improve by training on anyone's budget. Once that is true, the competition becomes inference engineering on a shared stack, and the differences between entries shrink toward the noise floor. The prequel is the clearest contrast:

| | AIMO 2 (2024–25) | AIMO 3 (2025–26) |
|---|---|---|
| Teams | 2,212 | 3,450 |
| Hardware | 4x L4, 24 GB each (per the AIMO 2 post) | 1x H100, 80 GB |
| Answer format | integer mod 1000 | integer 0 to 99999, modulus explicit |
| Private metric | correct out of 50 | two-run penalized accuracy out of 50 |
| Top private score | 34 | 44.0 (four teams) |
| Dominant model | 4-bit DeepSeek-R1-Distill-Qwen-14B (12 of 16 writeups) | gpt-oss-120b (5 of 5 writeups) |
| Winner's edge | trained its own model on a dataset it built | no training; a public notebook |
| Grand prize | not awarded, rolled over | not awarded |

## 4. The top-20 scorecard

Public scores are not retrievable (the Kaggle API shows 0.0 public for every team after finalization), so there is no public-to-private move to report.

| Rank | Team | Private | Key idea | Source |
|---|---|---|---|---|
| 1 | Exalted Joseph | 44.0 | gpt-oss-120b, no training; the Parthenos "44/50 let me over cook" public notebook (commenters say unchanged v1) | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/1st-place-solution-for-the-aimo3-competition) |
| 2 | varianceofx | 44.0 | Same base plus seven edits: answer-range prompt, tail-window entropy, vote-share-dominant scoring, uncatchable-leader stop | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/2nd-place-solution-ai-mathematical-olympiad-prog) |
| 3 | SKobayak | 44.0 | ZaynYu baseline; prompt-only change from LLM-assisted analysis of 1,120 outputs | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/3rd-place-solution-for-the-aimo3-competition) |
| 4 | taku | 44.0 | unknown; not among announced prize winners | no writeup |
| 5 | TAMU-TACO | 43.5 | Inference policy tuned for robustness across problem orders by a human-in-the-loop experiment agent; the scored notebook is a January snapshot of Andreas's notebook plus one prompt sentence | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-tamu-taco-solution) |
| 6 | Man Penguin | 43.5 | unknown; not among announced prize winners | no writeup |
| 7 | yemao ye | 43.5 | Andreas Bisiadis's public notebook submitted unchanged (his own release notice says so); kept its three-sentence prompt and inverse-entropy vote | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/7th-place-solution-for-the-aimo3-competition) |
| 8 | BarrryYang | 43.5 | unknown | no writeup |
| 9 | Yew Jin Lim | 43.5 | unknown | no writeup |
| 10 | Mehedi | 43.5 | unknown | no writeup |
| 11 | Dylancelia | 43.5 | unknown | no writeup |
| 12 | twotodevnull | 43.5 | unknown | no writeup |
| 13 | stpete_ishii | 43.5 | unknown | no writeup |
| 14 | Md. Hamid Hosen | 43.5 | Only submission to solve problem ACUTES in both runs (Hardest Problem Prize) | no writeup |
| 15 | Abhimanyu Karki | 43.5 | unknown | no writeup |
| 16 | Naji | 43.5 | unknown | no writeup |
| 17 | Micheal1994 | 43.5 | unknown | no writeup |
| 18 | Mert Kuzu | 43.5 | unknown | no writeup |
| 19 | Greg | 43.5 | unknown | no writeup |
| 20 | VelvetStorm | 43.5 | unknown | no writeup |

Read the Private column top to bottom. It contains two numbers.

![The leaderboard of ties: ranks 1 to 4 at 44.0, ranks 5 to 20 at 43.5, ordered by submission time, with prize winners and the base notebook marked](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-4.webp)

Ranks 1 to 4 scored 44.0. Ranks 5 to 20 scored 43.5, and the tie continues past the cut (ranks 21 and 22 are also 43.5). Ties break by earlier submission. The 4th-to-5th gap is half a point: one problem solved in one of the two runs.

Three more facts. **Only 5 of 20 published**: ranks 1, 2, 3, 5 and 7, exactly the five announced prize winners. **Ranks 4 and 6 took no prize, and nobody has said why**: the winners announcement (2026-06-26) cites stricter compliance, including the HuggingFace release, but names no team. **The 1st-place notebook may be an unchanged public notebook**: commenters say it is version 1 of Parthenos's "[44/50] LET ME (over)COOK!!!"; the author did not dispute it. The v1 itself is no longer downloadable, but the winning notebook (`theexaltedone/aimol`, one submission on 2 March) is byte-identical to two independent public forks of it (section 6).

### What a leaderboard of ties actually measures

The 3rd-place team's mental model of the public set: about 35 always-solved problems, about 10 coin flips, about 5 never solved. Take it literally, with $p = 0.5$ per run on the coin flips, and compute what two identical notebooks would score.

```python
# Illustrative toy: two identical notebooks under SKobayak's mental model of the set.
# 35 always-solved problems, 10 coin flips (p = 0.5 per run), 5 never solved.
import math
from collections import Counter

def total_distribution(per_problem, n):
    """Distribution of the sum of n i.i.d. per-problem scores (in half-points)."""
    dist = {0: 1.0}
    for _ in range(n):
        new = Counter()
        for a, pa in dist.items():
            for b, pb in per_problem.items():
                new[a + b] += pa * pb
        dist = new
    return dist

one_run = {0: 0.5, 2: 0.5}               # single run: 0 or 1 point (2 half-points)
two_run = {0: 0.25, 1: 0.5, 2: 0.25}     # two runs: 0, 0.5 or 1 point

for name, per in [("one run", one_run), ("two runs", two_run)]:
    dist = total_distribution(per, 10)
    mean = sum(k / 2 * v for k, v in dist.items())
    sd = math.sqrt(sum((k / 2 - mean) ** 2 * v for k, v in dist.items()))
    p_same = sum(v * v for v in dist.values())   # two independent copies land on the same score
    print(f"{name:8s} mean {35 + mean:.1f}  sd {sd:.3f}  P(identical notebooks tie) {p_same:.3f}")
```

```console
one run  mean 40.0  sd 1.581  P(identical notebooks tie) 0.176
two runs mean 40.0  sd 1.118  P(identical notebooks tie) 0.125
```

The two-run metric does exactly what the algebra promised: same mean, standard deviation down from 1.58 to 1.12 points. But 1.12 points is still more than twice the half-point that separated the four teams at 44.0 from the sixteen at 43.5. And two copies of the same notebook land on the identical score only 12.5% of the time in this toy. A cluster of 20 teams on two adjacent scores is what you would expect from a field running variants of one notebook whose true quality differs by less than the noise.

![Run-to-run noise against the half-point gap: the same notebook spans several points across submissions, while ranks 4 and 5 differ by 0.5](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-5.webp)

The measured numbers agree. SKobayak (3rd) submitted the same final notebook three times and scored 36, 37 and 39 public, then 44 private. yemao ye (7th) scored 36 to 40 public over six submissions of one configuration. Natapong Nitarach measured a 4.5-point public/private swing on an identical configuration, within three standard deviations of his run-to-run variance. The shared base notebook scored 41.5 private for its own author (546th) while minor forks reached 44. The host put it in one sentence: "the main AIMO3 competition ended up being dominated by one notebook."

The top 20 are a shared notebook plus noise.

## 5. The top-20 landscape

![Top-20 technique matrix: only ranks 1, 2, 3, 5 and 7 have writeups, every other column is unknown; the shared backbone rows are filled across all five](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-6.webp)

Fifteen of the 20 columns are question marks: that is the information content of the top 20. Counted over the five with writeups:

- 5 of 5 ran `gpt-oss-120b`; 0 of 5 trained or fine-tuned anything.
- 5 of 5 used a Python tool through persistent Jupyter kernels, 8 parallel attempts, and early stopping when enough attempts agreed.
- 4 of 5 used an entropy-weighted vote (SKobayak used plain majority).
- 5 of 5 used an FP8 KV cache (SKobayak's writeup does not say, but his notebook sets `fp8_e4m3`).
- 5 of 5 built on a public notebook. Four credit one by name; TAMU-TACO's writeup does not, but its scored notebook differs from a January version of Andreas Bisiadis's notebook in one prompt sentence.
- 5 of 5 ran the same per-problem budget rule, a clamp between 300 and 900 seconds (yemao ye's snapshot uses 270 and 900); only TAMU-TACO claims to have tuned it.
- 3 of 5 changed the prompt from their base: varianceofx and SKobayak substantially, TAMU-TACO by one sentence. Exalted Joseph and yemao ye submitted their base prompts unchanged, which happen to sit at opposite ends (Parthenos's long five-step prompt, Andreas's three sentences).
- 2 of 5 built a serious offline validation harness.

**Table stakes**: `gpt-oss-120b` in vLLM on one H100, FP8 KV cache, about 65,536 tokens of context, 8 tool-using attempts at temperature 1.0, stop at 4 agreeing answers, extract the `\boxed{}` integer. **What separated the top 5 from 6 to 20**: nothing measurable; half a point is inside the noise. **Contradictory findings** show where the noise hides the answer:

| Question | Who said what |
|---|---|
| Should the prompt be longer? | varianceofx (2nd) added an answer-range block and a checklist and calls it the highest-leverage change. SKobayak (3rd) added constraint-checking and complexity-estimation instructions from error analysis. yemao ye (7th) found long structured prompts unstable and kept Andreas's three-sentence prompt. Exalted Joseph (1st) tried Gemini-generated prompts and kept the original. |
| How should entropy enter the vote? | varianceofx: a pure sum of inverse entropy can be hijacked by one confident wrong attempt, so vote share must dominate. yemao ye: a more complex entropy metric did no better than plain inverse entropy. SKobayak: plain majority. TAMU-TACO: inverse entropy only as a fallback when 4 answers never agree. |
| More than 8 attempts? | SKobayak found 16 solvers worse than 8. TAMU-TACO capped at 8 for memory. varianceofx found more than 8 exceeded the time budget. |

## 6. The winning solution, explained: the shared backbone

Since the 1st-place notebook is, by commenters' account, the Parthenos notebook, and the 2nd, 5th and 7th places also build on the same code, the right thing to explain is the backbone itself. It is Andreas Bisiadis's public "GPT-OSS-120B (with tools)" notebook, which passed 1,000 upvotes and which the host called the foundation of many top notebooks. This section reads the actual code: the winning notebook is public on Kaggle as [`theexaltedone/aimol`](https://www.kaggle.com/code/theexaltedone/aimol), and Andreas published his release notes and later versions in a [GitHub repository](https://github.com/AndreasBis/AIMO3-Solution).

**The intuition.** Think of eight students sitting the same exam problem in parallel, each with a calculator and scratch paper they can keep using. You do not grade any one of them. You wait until four hand in the same answer and accept it, then send them all home and give the leftover time to the next problem. If they never agree, you trust the students who sounded most sure of themselves.

![The shared backbone as eight lanes: a cached prompt prefix feeds eight tool-using attempts, four agree on 512 at 240 s and the rest are cancelled](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-7.webp)

### The pipeline, as configured in the winning notebook

1. **Model and server.** Stock `gpt-oss-120b` (the `danielhanchen/gpt-oss-120b` Kaggle mirror, no fine-tune) behind vLLM 0.11.2's OpenAI-compatible server, Harmony format, `ReasoningEffort.HIGH`. Server flags: tensor parallel 1, `--max-num-seqs 256`, `--gpu-memory-utilization 0.96`, `--max-model-len 65536`, `--async-scheduling`, `--enable-prefix-caching`.
2. **Memory.** `--kv-cache-dtype fp8_e4m3`, which lets eight long traces share one 80 GB GPU; see [KV-cache quantization and its accuracy cliff](/blog/machine-learning/inference-engineering/kv-cache-quantization-fp8-int8-and-the-accuracy-cliff).
3. **Prefix caching.** All attempts share the system prompt and problem, so their KV blocks are computed once; see [prefix caching and RadixAttention](/blog/machine-learning/model-serving/prefix-caching-and-radixattention).
4. **Weight preload.** Before vLLM starts, 16 threads read every weight file in 1 GiB chunks so the files sit in the Linux page cache; the server then loads from RAM instead of disk.
5. **Sampling.** 8 attempts, seed $(42 + i)^2$ for attempt $i$, temperature 1.0, `min_p` 0.02, `top_logprobs` 5, up to 128 tool turns, a turn loop that quits when fewer than 512 tokens of context remain.
6. **The tool.** 16 persistent Jupyter kernels for 8 attempts (a 2:1 pool), pre-imported with `math`, `numpy`, `sympy`, `itertools`, `collections` and `mpmath` at 64 digits, reset with `%reset -f` after each attempt, 6 seconds per call. A bare last expression is wrapped in `print(...)` so the model sees its value.
7. **Extraction.** The stream is scanned whenever a `}` arrives; the moment a `\boxed{N}` with $0 \le N \le 99999$ appears, generation for that attempt stops. A regex for "final answer is N" is a fallback.
8. **Selection and time.** Stop when 4 attempts agree; otherwise weight each answer by inverse mean token entropy. A global budget of 17,400 seconds (4 hours 50 minutes) is shared across problems.

The tool deserves its own picture, because it is the piece that fails silently: a kernel that hangs does not error, it just eats an attempt's clock.

![The persistent Jupyter kernel pool: 8 attempts, 8 spare kernels, a hung kernel (illustrative) swapped for a spare](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-13.webp)

Andreas's own summary is the one to remember: inference-system reliability beat extra reasoning machinery. For the model and the server underneath, see our [gpt-oss timeline](/blog/machine-learning/frontier-models/openai-gpt-oss-open-weight-models-timeline) and the [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive).

### Where the winning notebook came from

The commenters' claim can now be checked from public code. Parthenos's "[44/50] LET ME (over)COOK!!!" version 1 has been deleted or made private, but two independent public forks of it survive, and the winning notebook is byte-identical to one (`sangecaiji`) and differs from the other (`everettzhang`) only in one cell marked as markdown. Comparing those with Parthenos's main public notebook ("[44/50] AIMO3: gpt-oss 120b", almost 3,000 upvotes) shows a single difference: temperature 0.5 there, 1.0 in the over-cook version. And comparing with Andreas's code shows what Parthenos changed: three prompts, replaced by long ones (a five-step UNDERSTAND, EXPLORE, PLAN, EXECUTE, VERIFY system prompt, a tool description listing five uses of code, a library guide for `sympy`, `numpy` and `math`), and nothing else in the solver. The entropy vote, the stop at 4, the 16-kernel pool, the page-cache preload and the 300/900-second budget were all already Andreas's.

![One notebook, many forks: every documented top-10 entry descends from Andreas Bisiadis's notebook, and the author of the copied fork finished 1,192nd](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-16.webp)

Then read the private scores of the three people in that chain. Exalted Joseph submitted the copy once, on 2 March, and scored 44.0 (1st). Andreas submitted his own selected version once and scored 41.5 (546th). Parthenos's own final pick scored 41.0 (1,192nd). Three runs of one pipeline family, a three-point spread, and the person who made the least change finished highest. That is the clearest single exhibit for the leaderboard-of-ties argument in section 4.

### Andreas's release notes are an ablation ladder

The most valuable external source in this competition is Andreas's version history. His writeup and repository list every Mk I version with the change it made and its public score, which turns the backbone's evolution into a sequence of one-change experiments.

| Version | Change | Public |
|---|---|---|
| 1 | Baseline: prefix caching, short IMO-competitor prompt, frequency vote, ties by Python-call count | 40 |
| 2 | Add `--async-scheduling` | 39 |
| 3 | Add hint "use `math`, `numpy` and `sympy`" | 40 |
| 4 | Hint "translate the problem into a different mathematical language" | 37 |
| 5 | Faster tool timeouts (10 to 6 s), drop `numpy`, `gc` off during solve | 37 |
| 6 | **Entropy-weighted vote** introduced (`top_logprobs` 5, weight $1/\max(H, 10^{-9})$) | 38 |
| 7 | Hint lists `collections`, `itertools` | 39 |
| 8 | `mpmath` at 64 digits; "final answer is" fallback | 41 |
| 9 | Many more libraries | 38 |
| 11 | Back to version 8, base timeout 300 to 270 s | **42** |
| 12 | Base timeout back to 300 s (**the winner's fork point**) | 39 |
| 13 | Prefix caching off | 37 |
| 14 | Prefix caching still off | 37 |
| 16 | Prefix caching on; budget 240/840 s (his selected final, 41.5 private) | 41 |
| 17 | "IMO Gold Medalist" prompt; stop at 3 if all entropies are at most 0.65 | 35 |
| 18 | Remove the low-entropy stop | 39 |
| 19 | Seed 42 to 33, nothing else | 36 |
| 22 | Context 81,920, `max-num-seqs` 64, memory 0.99 | 39 |

Version 10 has no score; 15, 20 and 21 are minor. Read three rows together and the table interprets itself. Version 18 to 19 changed only the seed and lost 3 points, so any single delta of 3 or less is unmeasured. The entropy vote, the one piece of "reasoning machinery" in the stack, arrived at 38 and is not visibly better than frequency voting's 40. The two prefix-caching-off versions both scored 37, which is the only change that moved the score twice in the same direction; Andreas calls it a correlation, and that is the right word. His other conclusions are qualitative: 81,920 tokens of context avoided truncation failures he saw at 65,536; FP8 KV was necessary for concurrency; 8 attempts stopping at 4 beat pass@12 and pass@16 on runtime; the 2:1 kernel pool beat 1:1 on the public board although the 10 local reference problems could not show the difference; short prompts were more stable. Tried and dropped: fine-tuning, RAG, retrieved in-context examples, speculative decoding, entropy pruning from larger pass@K, sequential refinement, extra tools.

![Andreas Bisiadis's Mk I release notes as an ablation ladder: public scores from 35 to 42, with a seed-only change costing 3 points](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-15.webp)

Note the irony in the last finding: the winner ran Parthenos's long prompts, which Andreas found less stable, on Andreas's version 12, which scored 39 publicly for him. Nothing here says the long prompts helped; one private run at 44 cannot separate them from the noise.

### The code that does the work

Excerpts from the winning notebook's `AIMO3Solver` class (a public Kaggle notebook with no licence statement, so Kaggle's default Apache 2.0 terms apply; blank lines removed, the display code replaced by a comment, methods shown without their class indentation). First, the confidence signal and the vote:

```python
def _compute_mean_entropy(self, logprobs_buffer: list) -> float:
    if not logprobs_buffer:
        return float('inf')
    total_entropy = 0.0
    token_count = 0
    for top_logprobs_dict in logprobs_buffer:
        if not isinstance(top_logprobs_dict, dict):
            continue
        if not top_logprobs_dict:
            continue
        token_entropy = 0.0
        for token_str, log_prob in top_logprobs_dict.items():
            prob = math.exp(log_prob)
            if prob > 0:
                token_entropy -= prob * math.log2(prob)
        total_entropy += token_entropy
        token_count += 1
    if token_count == 0:
        return float('inf')
    return total_entropy / token_count

def _select_answer(self, detailed_results: list) -> int:
    answer_weights = defaultdict(float)
    answer_votes = defaultdict(int)
    for result in detailed_results:
        answer = result['Answer']
        entropy = result['Entropy']
        if answer is not None:
            weight = 1.0 / max(entropy, 1e-9)
            answer_weights[answer] += weight
            answer_votes[answer] += 1
    # ... builds scored_answers sorted by 'score' (the summed weight), prints a table ...
    if not scored_answers:
        return 0
    final_answer = scored_answers[0]['answer']
    return final_answer
```

Line by line: the buffer holds, for every generated token, a dictionary of the 5 most likely tokens and their log-probabilities (`top_logprobs=5`). For each token the loop computes $-\sum p \log_2 p$ over those 5 entries only, without renormalising, so the result is a truncated entropy: a lower bound on the true per-token entropy that ignores the tail of the vocabulary. The attempt's score is the mean over every token it generated, reasoning and tool calls included. In `_select_answer` each attempt adds ${1/H}$ to its answer's total, so an attempt with half the entropy counts double, and no answer at all returns 0. Note that the vote counts nothing directly: four agreeing attempts beat one only if their summed ${1/H}$ is larger, which is the hijack varianceofx later fixed.

Second, the clock and the early stop, from `solve_problem` (the executor setup is elided as `...` and the `try` wrapper around the loop body is omitted):

```python
elapsed_global = time.time() - self.notebook_start_time
time_left = self.cfg.notebook_limit - elapsed_global
problems_left_others = max(0, self.problems_remaining - 1)
reserved_time = problems_left_others * self.cfg.base_problem_timeout
budget = time_left - reserved_time
budget = min(budget, self.cfg.high_problem_timeout)
budget = max(budget, self.cfg.base_problem_timeout)
deadline = time.time() + budget
...
for future in as_completed(futures):
    result = future.result()
    detailed_results.append(result)
    if result['Answer'] is not None:
        valid_answers.append(result['Answer'])
    counts = Counter(valid_answers).most_common(1)
    if counts and counts[0][1] >= self.cfg.early_stop:
        stop_event.set()
        for f in futures:
            f.cancel()
        break
```

Line by line: every other remaining problem is reserved 300 seconds (`base_problem_timeout`); the current problem gets whatever is left, clipped to at most 900 (`high_problem_timeout`) and at least 300. All 8 attempts are submitted at once to a 16-thread pool, and results are consumed in finishing order. The moment any answer has 4 votes, a shared `threading.Event` tells running attempts to stop at their next token chunk and unstarted futures are cancelled. Time not spent stays in `time_left` and flows to the next problem. That is all the "adaptive runtime scheduling" in the 1st-place writeup amounts to, and the author said so in the comments: the system is "adaptive only to the ticking clock". The writeup's other claims, that sampling depth was reduced and verification loops shortened near the deadline, have no code behind them beyond this 300-second floor.

### A toy: what the budget rule does with problem order

The rule saves time on easy problems and spends it later, but it can never borrow from the future. This toy replays the exact formula on a made-up run: 40 easy problems that converge in 150 seconds and 10 hard ones that never reach 4 votes.

```python
# Illustrative toy: the winner's per-problem budget rule from solve_problem, replayed on a made-up run.
# budget = clamp(time_left - (problems_left - 1) * 300, 300, 900); notebook_limit = 17,400 s.
LIMIT, BASE, HIGH, N = 17_400, 300, 900, 50
SETUP = 600                       # assumed server start + kernel warm-up (illustrative)

def run(need):                    # need[i] = seconds problem i takes to reach 4 agreeing answers
    t, budgets = SETUP, []
    for i, s in enumerate(need):
        left = LIMIT - t
        budget = max(BASE, min(left - (N - i - 1) * BASE, HIGH))
        budgets.append(budget)
        t += min(s, budget)       # early stop returns unused seconds to the pool
    return budgets, t

easy, hard = 150, 1200            # easy problems converge early; hard ones never reach 4 votes
for name, order in [("hard first", [hard] * 10 + [easy] * 40),
                    ("hard last ", [easy] * 40 + [hard] * 10)]:
    budgets, t = run(order)
    hb = [b for b, s in zip(budgets, order) if s == hard]
    print(f"{name}: hard budgets {hb}, finished at {t} s, idle {LIMIT - t} s")
```

```console
hard first: hard budgets [900, 900, 900, 300, 300, 300, 300, 300, 300, 300], finished at 11400 s, idle 6000 s
hard last : hard budgets [900, 900, 900, 900, 900, 900, 900, 900, 900, 900], finished at 15600 s, idle 1800 s
```

With the hard problems first, the slack above the 300-second reservations (1,800 seconds at the start) is gone after three hard problems, the next seven get the floor, and the notebook ends with 6,000 seconds unused because the easy problems at the end could not lend their savings backwards. With the hard problems last, every one gets 900 seconds. Same problems, same model, 4,200 more seconds of thinking on hard problems in one order than the other. This is exactly the risk TAMU-TACO built their stress test around (section 7).

![The winner's budget rule on a toy run: hard problems first get 900 s only three times and 6,000 s go unused; hard problems last get 900 s every time](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-17.webp)

**A second toy** shows the selection rule's weak spot. It is illustrative, not any team's code.

```python
# Illustrative toy, not any team's code: the selection rule of the shared backbone.
from collections import Counter, defaultdict

def select(attempts, stop_at=4):
    """attempts: list of (finish_time_s, answer, mean_token_entropy) in finish order."""
    seen = Counter()
    for t, ans, _ in sorted(attempts):
        seen[ans] += 1
        if seen[ans] >= stop_at:            # early stop: k answers agree
            return ans, f"early stop at {t} s"
    score = defaultdict(float)              # no agreement: entropy-weighted vote
    for _, ans, h in attempts:
        score[ans] += 1.0 / h               # confident (low-entropy) attempts weigh more
    best = max(score, key=score.get)
    return best, {a: round(s, 2) for a, s in score.items()}

# Run 1: the toy timeline from the figure. Four attempts agree on 512 at 240 s.
run1 = [(140, 512, 0.8), (170, 512, 0.9), (190, 740, 0.6), (210, 512, 1.0),
        (240, 512, 0.7), (260, 512, 0.8), (280, 33, 1.2), (300, 512, 0.9)]
print(select(run1))

# Run 2: three attempts agree on 512, one very confident attempt says 740.
run2 = [(150, 512, 0.9), (200, 512, 1.0), (230, 512, 1.1), (120, 740, 0.2),
        (300, 88, 1.3), (300, 91, 1.4), (300, 17, 1.5), (300, 64, 1.6)]
print(select(run2))
print("majority:", Counter(a for _, a, _ in run2).most_common(1))
```

```console
(512, 'early stop at 240 s')
(740, {512: 3.02, 740: 5.0, 88: 0.77, 91: 0.71, 17: 0.67, 64: 0.62})
majority: [(512, 3)]
```

Run 1 is the figure's happy path: four agree at 240 seconds and the rest are cancelled. Run 2 is the failure the 2nd-place team wrote about: three attempts on 512 sum to 3.02, one attempt very sure of 740 (entropy 0.2) contributes 5.0 alone, so the inverse-entropy sum picks 740 while majority picks 512. Whether that confident attempt is right is exactly what entropy cannot tell you.

### 1st: Exalted Joseph (44.0), what the writeup adds

**What.** "GPT-OSS-120B on a Single H100", "based on the work of Parthenos". Three systems details are his own emphasis: the OS-level weight preload, prefix caching across the parallel samples, and the 8-bit KV cache. He tried Gemini-generated prompts and a community prompt notebook ([42/50 stable LB](https://www.kaggle.com/code/datasciencegrad/aimo-3-42-50-stable-lb-possible-43-luck)) and kept the original. The writeup gives no numbers, no ablation and no runtime.

**Why it worked here.** The clock was the binding constraint, and every piece of the backbone buys back seconds: preload shortens startup, prefix caching shortens prefill, FP8 KV keeps eight attempts resident, early stopping banks time. None of it makes the model smarter; all of it lets the model's existing ability show up within five hours.

**Assessment.** The real source of the 44.0 is the backbone plus a favourable draw. The evidence is consistent and has three legs: the code is an unchanged public fork (diffed above), the same family scored 41.0 and 41.5 for the two people who built it, and Andreas's own ladder shows 3-point swings from a seed change. What is genuinely transferable is the backbone's engineering, which is good: a 2:1 kernel pool against silent hangs, streaming extraction that stops an attempt the instant it boxes, a global clock, and a stop rule that trades a small accuracy risk for a large time saving. What is not transferable is the rank. Compared with the 2nd-place choice (keep the backbone, fix its vote and its output contract), the 1st-place choice (change nothing, submit once) is the cheaper way to sample the same distribution; on a board where the top four tie, both are equally good bets, and the writeup's claims of adaptive scheduling and verification-assisted reasoning should be read as descriptions of the backbone's clock and tool loop, not as extra mechanisms.

## 7. The other top-10 writeups in depth

### 2nd: varianceofx (44.0)

**What.** varianceofx made seven targeted changes to the Parthenos base and nothing else: same 8 attempts, 16 Jupyter kernels, FP8 KV, 65,536 context, 128 tool turns, temperature 1.0, the same 300/900-second clamp inside a 17,400-second limit. About 300 to 400 seconds per problem, 4 to 5 hours for 50. The selected private submission is version 10 of his notebook [LET ME improve this COOKING!](https://www.kaggle.com/code/varianceofx/let-me-improve-this-cooking); version 12, which trimmed the system prompt from about 450 to about 200 tokens, is the one that shows 35, and the writeup first linked it by mistake. His prize release on [Hugging Face](https://huggingface.co/varianceofx/aimo3-2nd-place-solver-adapted) is the same logic with Kaggle paths swapped.

1. **An answer-range block in the prompt**: the answer is an integer in [0, 99999], and "if your raw answer exceeds 99999, the problem is asking for something modular". Plus a pitfalls list and a four-question pre-boxing checklist. He calls it "the most impactful single change": the model often solved the problem, then boxed the unreduced integer.
2. **A one-line library hint** appended as `[Hint: ...]` instead of Parthenos's roughly 200-token library guide.
3. **Entropy over the last 256 tokens only**, where the model commits.
4. **Only `\boxed{}` extraction**; the "final answer is N" fallback fired on intermediate steps.
5. **Vote share dominates**: $2.0 \times$ vote share $+ 0.3 / \tilde H + 0.5 \times$ consensus, where $\tilde H$ is the answer's median tail entropy and consensus is 1 for the most-voted answer when $1/\tilde H > 1$.
6. **Median instead of mean** entropy per answer.
7. **"Uncatchable leader" stop**: stop when second place plus every remaining attempt cannot overtake the leader.

![The uncatchable-leader stop on an illustrative tally: 512 has 3 votes, 740 has 1 with 2 attempts running, so the problem stops now](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-9.webp)

The code is short enough to read whole. The tail window (from his version 10, Kaggle notebook, no licence stated):

```python
def _compute_mean_entropy(self, logprobs_buffer: list) -> float:
    if not logprobs_buffer:
        return float('inf')
    tail = logprobs_buffer[-self.cfg.logprob_tail:]
    total_entropy = 0.0
    token_count = 0
    for top_logprobs_dict in tail:
        if not isinstance(top_logprobs_dict, dict) or not top_logprobs_dict:
            continue
        token_entropy = 0.0
        for log_prob in top_logprobs_dict.values():
            prob = math.exp(log_prob)
            if prob > 0:
                token_entropy -= prob * math.log2(prob)
        total_entropy += token_entropy
        token_count += 1
    return total_entropy / token_count if token_count > 0 else float('inf')
```

One slice, `logprobs_buffer[-256:]`, is the whole change. Because the stream stops at the first parsable `\boxed{}`, the last 256 tokens are the sentences that lead into the box: the commitment, not the exploration. A long attempt that wandered for 30,000 tokens and then settled firmly is no longer penalised for the wandering. The scoring and the stop:

```python
for answer, votes in answer_votes.items():
    entropies = answer_entropy[answer]
    median_ent = sorted(entropies)[len(entropies) // 2]
    confidence = 1.0 / max(median_ent, 1e-9)
    vote_share = votes / total_votes
    consensus = 1.0 if (votes == max_votes and confidence > 1.0) else 0.0
    score = vote_share * 2.0 + confidence * 0.3 + consensus * 0.5

def _can_remaining_change_winner(self, valid_answers, attempts_completed):
    remaining = self.cfg.attempts - attempts_completed
    if remaining <= 0 or not valid_answers:
        return False
    counts = Counter(valid_answers)
    if len(counts) < 2:
        return remaining > 0
    top_two = counts.most_common(2)
    return (top_two[1][1] + remaining) > top_two[0][1]
```

(Comments removed and the second function's last lines joined.) Two details matter. "Median" is the upper median, `sorted(e)[len // 2]`, so with two attempts it is the larger entropy, a conservative choice. And the stop rule tests whether the *vote* leader can be overtaken, but the final pick is the weighted score, so the answer returned after an uncatchable-leader stop is not guaranteed to be the vote leader that triggered it; with vote share weighted 2.0 it almost always is.

His writeup re-scores one real problem (a 500 by 500 rectangles problem, 7 valid votes) under both rules, and the numbers check:

| Answer | Votes | Median entropy | Parthenos score (sum of ${1/H}$) | varianceofx score |
|---|---|---|---|---|
| 520 | 4 | 0.996 | 4.016 | 1.944 |
| 519 | 2 | 0.928 | 2.155 | 0.895 |
| 706 | 1 | 0.696 | 1.437 | 0.717 |

![Re-scoring the rectangles problem: under vote-share scoring the 4-vote answer leads by 1.05 instead of 1.86, and a lone answer needs entropy below 0.181 bits to win](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-18.webp)

Both rules pick 520 here. The point is the margin a single confident outlier would need. Recomputing: a one-vote answer beats 520 under the new rule when ${2/7 + 0.3/H > 1.944}$, that is when $H \lt 0.181$ bits. (The writeup's own hypothetical, an outlier at entropy 0.05 scoring 6.3 against "2.744", adds the 0.3 and 0.5 terms to 520 twice; 520 stays at 1.944, and the outlier still wins, so its conclusion stands.) The new rule narrows the hijack window; it does not close it, because ${1/H}$ is unbounded.

**Why it worked here.** Every change either recovers an answer the model already had (range block, `\boxed{}`-only extraction) or saves seconds a later problem can use (uncatchable-leader stop). **Assessment.** He gives no per-change ablation and no local numbers, and his version 12 scored 35 publicly with a shorter prompt, so the only evidence is a tie at 44.0 with the unmodified base. Of the seven changes, the output contract (change 1) is the one I would carry to any LLM competition: it is free, it targets a failure you can see in logs, and it cannot hurt a correct trace. The vote changes are principled but second-order: they matter only on problems where four attempts never agree, which is a handful per run. Compared with SKobayak's choice below (change only the prompt, keep plain majority), this is the more engineered route to the same score.

### 3rd: SKobayak (44.0)

**What.** SKobayak started from ZaynYu's public notebook [40/50 GPT-OSS-120B TIR + DynamicTime + KernelPool](https://www.kaggle.com/code/zaynyu/40-50-gpt-oss-120b-tir-dynamictime-kernelpool), version 26: the model as-is with a Python tool, 8 attempts, 16 kernels, FP8 KV, a stop at 4 agreeing answers or when 7 of 8 attempts are done, plain majority vote with ties broken by the number of Python calls. A diff of his submission notebook [AIMO3_Prompt6: Avoiding Frequent Errors](https://kaggle.com/code/skobayak/aimo3-prompt6-avoiding-frequent-errors) against that base confirms what he wrote in the comments: three prompt strings changed and nothing else in more than a thousand lines. He also attached a 17-page slide deck to the writeup and released an Apache-2.0 Colab port on [Hugging Face](https://huggingface.co/SKobayak/AIMO3_Prompt_Avoiding-Frequent-Errors_GoogleColab).

**How.** Instead of chasing a 50-problem leaderboard, he built an offline corpus of 1,120 full outputs: 32 runs over the 10 reference problems (320) plus 16 runs over 50 external hard problems shared by participants (800). Free or cheap LLMs (Gemini and Microsoft 365 Copilot) categorized the failures, fed with examples of `gpt-oss`'s own correct answers so their advice stayed within what `gpt-oss` can execute. Two error types dominated, and his deck illustrates both on one toy problem.

![SKobayak's toy problem: one wrong answer from a missed constraint, one timeout from an unbounded loop, and the two prompt rules that target them](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-19.webp)

"Using the digits 1 to 5 exactly once, find the largest 5-digit number divisible by 6." Error 1: the model boxes 54321, the largest arrangement, forgetting that divisibility by 6 needs an even last digit. Error 2: the model writes `for i in range(1, 54322)` with string checks and runs out of time. The correct route extracts the constraints first (the digit sum 15 is already divisible by 3, so only evenness matters) and searches 120 permutations, giving 54312.

![SKobayak's error analysis: 1,120 logged outputs sorted by a stronger LLM into three prompt rules](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-10.webp)

The final system prompt, from the notebook (verbatim, abridged to its first and last lines):

```python
system_prompt = (
    'You are a world-class mathematical problem solver.'
    'The final answer is a non-negative integer in [0, 99999].'
    'Return only the verified final answer in \boxed{}.'
    'Before solving, you must:'
    '1) extract all explicit constraints from the problem,'
    # ... 2) identify the structure, 3) choose a plan, 4) use Python for verification ...
    'You must never guess.'
    'If a candidate answer is found, verify it against all constraints before finalizing.'
    'Prefer concise reasoning and avoid long unnecessary explanations.'
)
```

The tool prompt adds "avoid brute force unless the search space is explicitly bounded or pruned" and "estimate complexity before large loops", and a six-step user-turn protocol ends with "If using search, explain the pruning rule first" and a three-item check (integer, in range, all constraints). Each line maps to one logged error type.

Reading the code turns up something the writeup does not mention. In a plain Python string, `'\boxed{}'` is not a backslash followed by "boxed": `\b` is the backspace escape, so the model receives the byte 0x08 followed by "oxed{}". ZaynYu's base wrote `'\\boxed{}'` correctly; the prize prompt does not, in the system prompt and in step 6. And the adjacent literals have no separating spaces, so the model reads "problem solver.The final answer is" and "you must:1) extract". It scored 44.0 anyway.

![The 3rd-place prompt as Python parses it: a single backslash turns \boxed into a backspace byte and the joined literals lose their spaces, and it still scored 44.0](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-20.webp)

**What did not work**, from the writeup and deck: reasoning or answering in Japanese; a two-step draft-then-finalize; a prompt inspired by complexity-based consistency; and 16 parallel runs instead of 8, because fast early finishers were less precise and the net was more errors. Prompts 1 to 5 before "Prompt6" are not documented.

**Why it worked here and what it bought.** At one submission a day, 1,120 logged outputs give a far denser signal than 50 public problems, and the advice stayed inside what `gpt-oss` can actually do. His explicit model of the public set (35 always solved, 10 coin flips, 5 never) is why he refused to hill-climb it. His public scores of 36, 37 and 39 for one notebook are the cleanest noise measurement anyone published.

**Assessment.** The method is the most transferable in the top 10: log full traces on many runs of many hard problems, have a stronger model cluster the failures, and write prompt rules that address the clusters in the weaker model's own vocabulary. The evidence for the gain is weaker than the method deserves, though: there is no before/after number on his 1,120-output set, and the backspace bug shows the prompt was never inspected as the model saw it. That the model still boxes answers says `gpt-oss` follows the format from training, not from that sentence, and that the constraint and complexity rules are what carried whatever the prompt carried. Against varianceofx's prompt, which attacks the same "unreduced integer" failure with a range rule, SKobayak attacks two different failures (missed constraints, runaway loops); both are output-contract fixes discovered from logs, and both tied at 44.0.

### 5th: TAMU-TACO (43.5), robustness over problem orders

**What.** Fangzhou Lin and Peiran Li (Texas A&M) ran the standard stack (pretrained `gpt-oss-120b`, one H100, 8 attempts, 16 pre-warmed kernels, FP8 KV, prefix caching, inverse-entropy vote with 0 as the empty fallback) and spent their effort on four coupled knobs: high timeout, base timeout, attempts, and early-stop count. Final values: 900 seconds, 300 seconds, 8 and 4. No fine-tuning: "the larger gain came from configuring inference". Their prize release is a [Hugging Face Space](https://huggingface.co/spaces/peiranli0930/AIMO3-TAMU-TACO) holding the scored notebook, a 13-page final report and the full `AutoResearchAgent` package.

**Why it worked here.** They framed AIMO 3 as sequential resource allocation: one hidden problem at a time, a fixed clock, no knowledge of what comes next. Private robustness then depends on where the hard problems land in the order, which the public leaderboard never shows you, and which the toy in section 6 shows can move 4,200 seconds of thinking time.

![TAMU-TACO's two budgets: 18,000 seconds split into setup plus 50 slices of 348 s, and four placements of the 30 hard problems in a 100-problem local set](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-8.webp)

**How.** A 100-problem local set used the 10 reference problems as difficulty anchors (solved by GPT-5 at high effort at pass@1 = basic, only at pass@3 = harder, unsolved = hardest), with candidates from AIMO 2, OpenMathReasoning and Putnam-AXIOM screened by GPT-5 and then humans: 70 basic plus 30 hard. Every setting ran with the hard problems at the front, middle, back and random, three repeats each, so 12 full runs per setting. The agent logged correctness, time, entropy, early stops, timeouts, OOMs and GPU memory, had GPT-5 summarise, and proposed the next setting inside human-set bounds: high timeout 348 to 1,000 seconds, base 200 to 348 (the fastest correct reference solve took 212), early stop 3 to 5, attempts 3 to 8. The released code shows how a setting was scored:

```python
if setup == "hard_front50":
    return _fill_window(basic, hard, window_start=0, window_size=50)
if setup == "hard_middle50":
    return _fill_window(basic, hard, window_start=25, window_size=50)
if setup == "hard_back50":
    return _fill_window(basic, hard, window_start=50, window_size=50)
...
objective = (
    stats["mean_score"]
    - 0.75 * stats["score_std"]
    - 0.25 * stats["mean_timeout_count"]
    - 2.0 * stats["mean_oom_count"]
)
```

(From `placements.py` and `tuning.py` in the Space, which declares no licence; excerpt trimmed.) Line by line: `_fill_window` places all 30 hard problems at the start of a 50-slot window, so "front" means positions 0 to 29, "middle" 25 to 54 and "back" 50 to 79, not spread through the window. The objective rewards the mean over the 12 runs, subtracts three quarters of a point per point of standard deviation, a quarter per timed-out problem, and 2 per out-of-memory event. That objective is the real idea: it prices variance and crashes, not just the average.

![One 80 GB H100: 8-way inference used 68.6 to 74.2 GB, which is why 8 attempts is the cap](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-14.webp)

**What it bought, and what the code shows.** Phase 1 (6 attempts, stop at 3) tuned timeouts over 46 rounds, 552 runs, and reported a stable region around 894 to 906 seconds high and 288 to 306 base, locked at 900 and 300. Phase 2 found the best score-variance trade at 8 attempts and stop at 4 over 18 rounds: up to 768 full runs in total on 64 H100s of their own, as stated in their post. Three facts from the released material temper this. First, 900, 300, 8 and 4 were already the defaults of Andreas's public notebook from its first version; the scored TAMU notebook (version 3, submitted once on 16 January) differs from Andreas's early-January version in one place, a richer library sentence in the user prompt. Second, in the released agent, `final_locked_h` is a fixed config entry (900/300/4/8) written out as the result whatever the search returns, with the explanations as fixed strings; the agent's own best is logged separately. Third, no per-placement scores, round logs or variance tables were released. None of that proves the experiments were not run, but nothing public shows the search *produced* these values rather than confirmed the defaults. Later versions of their notebook (January and May) tried a verify pass, per-attempt temperatures and an adaptive scheduler that launches attempts two at a time; none of those was the scored submission.

**Assessment.** The framing is the best idea in the top 10 and transfers to any clock-bound sequential evaluation: measure worst-case order, put variance and crashes in the objective, cap parallelism by measured memory. The contribution to the 43.5 itself is likely nil, because the scored code is the public default with one sentence changed. Read it as an expensive and useful confirmation that the community defaults sit in a flat, robust region, which is itself worth knowing: if 894 to 906 and 288 to 306 really are all equivalent, nobody else needed to tune these knobs either.

### 7th: yemao ye (43.5), deliberate simplification

**What.** yemao ye's writeup says he built on the Andreas and Parthenos notebooks, tried Parthenos's five-step prompt with checklists, and found that longer prompts "did not always give a stable advantage", used more context and made reasoning less direct. His [Hugging Face release](https://huggingface.co/yeyemao/aimo-3-yemao-solution) (Apache 2.0) is explicit about the rest: "My final submission used these public notebooks as provided, without substantive changes to the code or core workflow." The code bears that out: his single submission (4 February) is identical, comments aside, to the version of Andreas's notebook published 76 minutes earlier: 8 attempts, 16 kernels, FP8 KV, 81,920 context, the 270/900-second clamp, plain inverse entropy, and Andreas's three-sentence prompt.

![The five-step prompt yemao ye tried against the three-sentence prompt he kept, and his aggregation ablation: simple inverse entropy 36 to 40, complex metric 36 to 39](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-11.webp)

**How.** His two tables are the only per-variant ablations any top-10 writeup published (public leaderboard, out of 50; his own caveat: "not a rigorous ablation study"):

| Variant | Submissions | Public range |
|---|---|---|
| Final short prompt, simple inverse entropy | 6 | 36 to 40 (40 twice) |
| Structured five-step prompt, simple inverse entropy | 6 | 35 to 39 |
| Final short prompt, complex entropy metric | 3 | 36 to 39 |

The complex metric is Parthenos's "weighted entropy" notebook, and its formula shows why it is hard to tune with a handful of submissions:

```python
mean_ent = sum(entropies) / n
std_dev = math.sqrt(sum((e - mean_ent)**2 for e in entropies) / n)
decay_factor = 0.995
weighted_sum = sum(e * (decay_factor ** (n - i - 1)) for i, e in enumerate(entropies))
weighted_count = sum(decay_factor ** (n - i - 1) for i in range(n))
position_weighted_ent = weighted_sum / weighted_count if weighted_count > 0 else mean_ent
high_ent_ratio = sum(1 for e in entropies if e > 2.0) / n
# max_streak = longest run of tokens with entropy below 0.5 bits
streak_bonus = -0.1 * (max_streak / n)
final_entropy = (0.3 * mean_ent + 0.4 * position_weighted_ent + 0.2 * std_dev
                 + 0.3 * high_ent_ratio * 3.0 + streak_bonus)
```

(From `nihilisticneuralnet/43-50-aimo-3-gpt-oss-120b-weighted-entropy`; constants verbatim, statements joined and the streak loop summarised as a comment.) Five terms, two thresholds, one decay and five weights, all hand-set. The decay 0.995 halves a token's weight about 140 tokens from the end, so the position term is effectively another tail window, the idea varianceofx implemented with one slice.

**Why it worked here.** With ties decided by half a point, removing tunable parts removes ways to overfit 50 public problems. **Assessment.** The decisive fact is that his "6 submissions, 36 to 40" row is the unchanged public notebook: that spread is pure run-to-run noise of a fixed pipeline, and it is as wide as the gap between his variants. His tables therefore do not show the short prompt is better; they show that, at 6 submissions, no prompt or vote difference smaller than about 4 points is detectable. That is the most useful negative result in the top 10, and the honest choice under it is the one he made: submit the simplest variant that is not worse.

### Ranks 4, 6, 8 to 10, and the rest of the top 20: no writeup

**taku (4th), Man Penguin (6th), BarrryYang (8th), Yew Jin Lim (9th), Mehedi (10th)** and ranks 11 to 13 and 15 to 20 (Dylancelia, twotodevnull, stpete_ishii, Abhimanyu Karki, Naji, Micheal1994, Mert Kuzu, Greg, VelvetStorm) published nothing. For the top 10 we also searched beyond Kaggle: public notebooks, GitHub, Hugging Face, personal sites and the forum. taku and BarrryYang have no public notebooks and no repositories; Man Penguin's and Yew Jin Lim's public work is unrelated to AIMO; Mehedi's only math notebooks are a Qwen2.5-Math-1.5B fine-tune from before AIMO 3 began, not his submission. Their matrix columns stay question marks. Given the host's "dominated by one notebook" and a 0.5-point spread across ranks 1 to 20, the likely reading is public-notebook variants that drew well, but that is an inference, not a fact. **Md. Hamid Hosen (14th)** has no writeup or AIMO notebook either; the host notes his submission was the only one to solve "ACUTES" in both runs, which won the USD 30,000 Hardest Problem Prize. ROLLER was solved by nobody in both runs, and the host has not described either problem.

## 8. Every other published writeup

**46 writeups found, all covered**: 43 linked from leaderboard entries (5 of them in the top 10, covered above) plus 3 solution posts in the forum. The other 41 get one sentence each, grouped by approach, with ranks from the final private board. Every one is linked in References.

**Tuning the shared backbone (20).** esprit (37th) rewrote the prompt to shorten thinking. Jeki Wan Taufik #2 (163rd) describes the standard pipeline but names no model and reports no score. Kunal Aarse (359th) found 8 full-budget attempts beat 16 or 32 shorter ones, and SFT or GRPO gave no gain. Potrhino (372nd) added DeepConf-style pruning of low-confidence paths: 43 public, 42 private. Xander (405th) weighted votes by Python verification and measured a mean of 38.44 (sigma 1.58) over 25 submissions. Andreas Bisiadis (546th) wrote the backbone itself (section 6). Pawan Rama Mali (612th), over 60+ submissions, peaked at 42 and measured run-to-run variance of about plus or minus 3.5. AIMOx (776th) anchored answers with PSLQ integer-relation detection across 29 ablations. techtech69 (1,038th) found 24 attempts scored 30, from vLLM preemption and sandbox timeouts. Sweety Seelam (1,130th) used deterministic seeds and majority-first voting. JK-Piece (1,283rd) dropped hybrid RAG and a merged Tinker SFT and kept vote-driven deadlines. AIMO_exp (1,469th) ran 15 attempts over 5 prompt families; versions scored 8 to 38. Anthony Nwafor (1,613th) added periodic reflection checks. Kolenkovskin (1,813th) found a Harmony format error in public notebooks and fixed it for plus 2 points. Cuppa Tea (2,125th) flags hard problems by answer diversity (over 4 distinct answers, under 40% vote share) and switches scoring. Seungjun Lee (2,215th) simplified the prompts and reached 45 public and 39.0 private. ayushokaay (2,268th) forces reasoning into executed code, no score given. Ayman Hamed (2,384th) chose plain majority over entropy weighting. In the forum, TildAlice (cocoyachi) found temperature diversification and fewer attempts cut 31 to 29, and Aryan (perseus7) prunes attempts every 25 seconds on execution-health and entropy signals.

**Changing the architecture around the model (10).** rıza temizel (210th) replaced logprob selection with a Summarizer and 5 Judger nodes plus EAGLE-3 (about 40% faster). Lonnie (715th) found hybrid RAG over NuminaMath gave no gain. ippeiogawa (871st) shares recent tool I/O between threads and forks to verify: 46 public, 41.5 private. IceBeam777 (889th) used recursive self-aggregation, narrowing public variance from 35 to 45 to 40 to 42. Bogo de Chãn (1,219th) is the Side Quests team below. Tong Hui Kang (1,391st) let solvers share answers and could not prove it beat the 44 notebook. ivan (1,651st) pointed gpt-oss's browser tool at its own parallel solutions: maj@8 rose from 66.0% to 73.7% on a hard set while pass@8 fell from 92.0% to 84.0%. The Silverhead Engineer (2,387th) ran adaptive Tree-of-Thoughts from snapshotted kernel states. Batman's Butler (2,713th) built an agentic orchestrator. Christos Lazaridis (2,746th) used Qwen 3.5 35B-A3B in a judge loop and scored 14 public.

**Training (4).** Onur Fidaner (510th) ran LoRA SFT on 1,788 self-generated traces to cut variance, not add capability: 42.0 private. FishMath (898th) reports 78.62% maj@8 on a 285-problem set after 10-epoch SFT. Mohammad Shadab Alam (2,007th) chained SFT, DrGRPO, ORPO and MXFP4 baking: best public 42, private 39.5. spriteai (2,662nd) curated a 366-problem benchmark, saw no clear gain from distillation, and shipped the base model.

**Systems and speed (3).** Chew Kok Wah (873rd) replaced dynamic timing with a static per-problem budget to stop 35-to-45 swings and fixed a sandbox race for 2x throughput. Preet (2,682nd) ablated serving backends (Marlin, Triton, SGLang, CUDA graphs). In the forum, Aneesh pruned MoE experts from router statistics over 16.7M tokens.

**Negative results (4).** flamingice (Utkarsh Sharma, 827th): GRPO LoRA scored 13, routers and five-stage prompts failed, and a one-sentence-prompt baseline averaged 40.78 over nine reruns. Lê Bảo (1,588th): token entropy did not track answer convergence, and more attempts cost 5 to 11 problems. Natapong Nitarach (1,644th) and Hail Mary (2,048th, sixteen falsified modifications, including EAGLE-3 emitting zero tokens on vLLM 0.11.2) close the list.

The pattern across all 46: training and new architecture never beat the backbone on the board, and the most useful posts are the ones that measured variance.

### The best contrasting entries, off the board

The two USD 15,000 writeup prizes went to teams outside the top 20 that did the science the leaderboard could not.

**"Model Capability Dominates" (Natapong Nitarach, 1,644th).** Across 3 models and more than 23 experiments, diverse per-voter prompts never beat the baseline. He models why: with $N$ voters whose errors have pairwise correlation $\rho$, the effective number of independent voters is

$$
N_{\text{eff}} = \frac{N}{1 + (N-1)\,\rho},
$$

so with $N = 8$ and $\rho = 0.5$ you get ${8 / 4.5 \approx 1.8}$ effective voters, and temperature-1.0 sampling already supplies most of the decorrelation that prompt diversity could add.

![Effective voters for N = 8: eight voters are worth 1.78 at rho 0.5](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-12.webp)

He measured a capability gap between models of about 8 points against about plus or minus 2 from prompts. His best run scored 42 and his mean over 21 runs was 39.3, against a pass@20 of about 45.5; the gap is selection loss, and 82 to 86% of the unrecovered cases lost by a single vote. His private score was 40.5.

**"A Collection of Delightful Side Quests" (Chan Kha Vu and Geremie Yeo, team Bogo de Chãn, 1,219th).** They tried to leave the backbone: FP8 and NVFP4 quantizations of Nemotron-Cascade-2-30B-A3B, and a vLLM fork where prefix caching and speculative decoding coexist on a hybrid Mamba model, after fixing "mamba cache poisoning" with per-request ghost states. Their EAGLE-3 speculator averaged 3.55 accepted tokens at K = 7. The Math Corpus Prize went to Yi-Chia Chen's CrystalMath, with NGUYEN's AstralMath (about 431k tool-use traces) as runner-up.

### Off the board: the teams that published the most

Four teams outside the top 1,000 released more measurement than the whole top 10 combined. They are worth reading for exactly that reason.

**FishMath (Sakana AI: Inoichan, takkyu, analokmaus; 41.5 private, 898th): the only serious post-training effort.** They are the one team that showed what training `gpt-oss-120b` buys, and released the evidence: the [SFT checkpoint](https://huggingface.co/SakanaAI/gpt-oss-120b-sft-aimo3-fishmath) (Apache 2.0), the [SFT data](https://huggingface.co/datasets/SakanaAI/FishMath-SFT-Data), and a Japanese talk. Because the base model scores about 98% on AIME 2025, they built a 285-problem integer benchmark from harder sources (HMMT 2025, MathArena, JMO, a hard slice of Nemotron-Math-v2, AoPS 2025, IMO-AnswerBench recast as integers). The SFT set is 22,287 curated trajectories (670M tokens) generated by Kimi-K2.5, DeepSeek-V3.2-Speciale, GLM-4.7 and GLM-5, with the 5,811 tool-integrated traces upsampled three times; full-parameter SFT for 10 epochs, 10.37B effective tokens, learning rate 8e-6 cosine to 8e-7.

| Tool use | Epochs | pass@1 | maj@8 | pass@16 |
|---|---|---|---|---|
| Yes | base | 72.61 | 77.86 | **92.28** |
| Yes | 2 | 68.60 | 75.88 | 87.02 |
| Yes | 5 | 70.88 | 76.85 | 88.77 |
| Yes | 10 | **73.38** | **78.62** | 90.88 |
| Yes | GRPO on base | 73.61 | 78.78 | 90.17 |
| No | base | 64.65 | 72.04 | **84.56** |
| No | 10 | 65.79 | 72.31 | 83.51 |

![FishMath's SFT ladder: 2 and 5 epochs fall below the base model, 10 epochs edges past it on pass@1 and maj@8, and coverage never recovers](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-21.webp)

The table is the clearest statement of why nobody in the top 10 trained. Two and five epochs make the model *worse* on every column. Ten epochs gain 0.77 points of pass@1 and 0.76 of maj@8, while coverage (pass@16) stays 1.40 points below base: in their words, SFT does not expand "the model's absolute solvable problem space", it improves "average correctness and majority-vote reliability". GRPO adds a further point of pass@1 and also loses coverage. Their inference findings are as useful: an [EAGLE-3](/blog/machine-learning/speculative-decoding/eagle-speculative-decoding-feature-alignment) draft model cut a 50-problem timed run from 342 to 253 minutes at temperature 1.0 (acceptance length 2.48 tokens; at temperature 0.5 it reached 3.02, but lower temperature cost accuracy), and two answer-selection add-ons were measured and not shipped. A single-turn self-aggregation pass helped only when the top two answers were tied (+9 net on 53 activations) and hurt when the leader had a 2-vote margin (-3 on 20); GenSelect over 32 traces raised majority accuracy from 0.372 to 0.452 at match size 4 but fell to 0.328 at size 8. They shipped the SFT model at temperature 1.0, public peaks 43 (SFT) and 44 (RL), private 41.5.

**Assessment:** this is careful work and the right null result. Post-training a model this strong on teacher traces converges back to roughly its own level after 10 epochs, sharpens the vote a little and narrows what it can reach; under a five-hour clock that trade did not beat the untrained notebook. The transferable lessons are the coverage-versus-majority split (always report both) and EAGLE-3's 26% wall-time cut, which is free accuracy when the clock binds.

**AIMOx (Kashyap Sinh Gohil, 41.5 private, 776th): 29 submissions in one table.** The writeup logs every public submission with its configuration, and its [repository](https://github.com/KashyapSinh-Gohil/AIMO3-Solution) holds the PSLQ idea: each persistent kernel is pre-loaded with `mpmath` at 100 digits and a helper that runs PSLQ on a numeric result against $[x, 1, \pi, e]$, so a floating-point geometry answer can be snapped to an exact closed form (the repository has no licence, so the mechanism is described rather than quoted). The 29-row log answers a question nobody in the top 10 measured.

![AIMOx's 29-run log: the same configuration scored 36 to 40 across 12 submissions, the PSLQ variant's best 40 sits inside that band, and every judge variant scored lower](/imgs/blogs/kaggle-aimo-progress-prize-3-solutions-22.webp)

Twelve runs of one unchanged configuration (temperature 1.0, 8 attempts, stop at 4) scored 36 to 40, mean 37.9. The PSLQ variant scored 35, 35, 35 and 40; its best ties the unchanged configuration's best, so PSLQ's effect is not measurable, which the author concedes ("the primary open question"). Every LLM-judge variant scored 17 to 33, which he names the verification budget catastrophe: under a fixed clock, tokens spent judging are attempts not run. Temperature 0.6 with 16 attempts scored 21 to 34. Two cautions: his per-domain and per-problem tables are labelled as private-set behaviour, which Kaggle does not reveal to participants, and the repository code is partly illustrative (a sandbox that returns a placeholder string). Treat everything except the public-score log as unverified.

**spriteai (13 authors, 26.5 private): the benchmark-builders.** Their [Hugging Face organisation](https://huggingface.co/aimosprite) holds 69 datasets and 30 models, including a cleaned 366-problem IMO AnswerBench (answer keys checked against official IMO sources, conflicting duplicates removed), REAP-pruned `gpt-oss-120b` variants, on-policy-distillation checkpoints and EAGLE-3 fine-tunes. Measured: temperature 0.6, 1.0 and 1.2 gave 76.6%, 77.0% and 77.3% on 244 AnswerBench problems (flat); a `top_p`/`min_p` sweep moved maj@8 between 0.817 and 0.848; a pruned REAP-95 model was *slower* end to end than the base (1,667 against 1,242 seconds) because it generated 39% more tokens; answers produced after a prefilled partial solution were right 58.5% of the time against 78.4% without. RL, DPO, distillation onto pruned models and prompt sweeps gave no measurable gain. Their final 26.5 private is far below their offline numbers, and the writeup does not explain the gap. **Assessment:** the cleaned AnswerBench is the most reusable artefact any team released; the private score is a warning that a well-measured offline harness still has to survive the real clock.

**Kolenkovskin (40.0 private, 1,813th): the Harmony format and twelve selection methods.** Working with an "AI agent team", he read 19 public notebooks and found none set the ChatGPT identity in `SystemContent` or used `DeveloperContent`; adding both is his "+2 points" (39 against 37). His own noise table says deltas under 3 are noise, and the same code later scored 33 and 34, so the gain is a mechanism argument, not a measurement. The more durable table is his list of answer-selection methods tried against majority vote: entropy weighting (AUC 0.595, near random), GenSelect (-3), difficulty-gated routing (-3), self-verification (-3 to -5, 75% false positives), Z3 constraint checks (0 of 16 distinguished), a 1.5B process reward model (scored wrong answers higher on hard problems), DeepConf at K = 32 (no gain). Only a longest-trace tiebreak helped, by one problem in twelve. **Assessment:** read it next to Nitarach's paper; both say selection over a fixed pool of `gpt-oss-120b` attempts is close to its ceiling, and the remaining loss is generation.

**What the host published.** Three host posts add hard numbers. Before the end, a pass@n study with two unnamed open models (100 samples per problem, no tools) found the private set slightly harder: pass@20 of 35.3 public against 31.5 private for the weaker model, 47.8 against 45.5 for the stronger, which solved 49 of 50 at pass@100. After the private release, the host wrote that one public notebook "became more influential than any notebook in previous competitions", that `gpt-oss-120b` proved hard to fine-tune, and that "more runs (10+) might have overcome this variation, but this was not feasible on cost grounds". In September 2026 XTX Markets closed the AIMO Prize without a Grand Prize, saying a further round on open-weight models would "essentially be a lottery"; of 2,207,152 dollars advertised for AIMO 3, about 617,904 were awarded, and the 47/50 top-award threshold was never reached.

## 9. What did not work

Aggregated across the five top-20 writeups, the backbone author's release notes and the two writeup-prize winners, with who reported it. Every public number here is a single submission on 50 problems, so a gap of 3 or less is inside the noise the seed-only change in Andreas's ladder measured:

| Tried | Result | Reported by |
|---|---|---|
| More than 8 attempts (16 solvers) | worse or did not fit the clock | SKobayak, varianceofx; TAMU-TACO capped at 8 for memory |
| Lower temperature | less diversity, worse votes | varianceofx |
| Different prompts per attempt | no gain over baseline | varianceofx, Nitarach (3 models, 23+ experiments) |
| Fine-tuning | not attempted; inference gave more per hour | varianceofx, TAMU-TACO; no documented top team trained |
| Long structured prompts with checklists | unstable, more context, less direct reasoning | yemao ye |
| Complex entropy metric | 36 to 39 versus 36 to 40 for simple inverse entropy | yemao ye |
| Reasoning in Japanese | worse | SKobayak |
| Draft-then-finalize self-correction | worse | SKobayak |
| Longer per-problem budgets, aggressive early stopping | eat time early; lock in repeated wrong answers | yemao ye; TAMU-TACO's stress tests found the 300/900 region robust instead |
| Tuning to the public leaderboard or one problem order | overfits the coin-flip problems | TAMU-TACO, SKobayak |
| Turning prefix caching off | 37 and 37 public in two versions, against 39 to 42 with it on | Andreas Bisiadis (release notes, versions 13 and 14) |
| "Gold Medalist" persona plus a stop at 3 low-entropy votes | 35 public, the ladder's lowest | Andreas Bisiadis (version 17) |
| "Translate the problem into a different mathematical language" hint; a long list of extra libraries | 37 and 38 public | Andreas Bisiadis (versions 4 and 9) |
| Trimming the system prompt from about 450 to about 200 tokens | 35 public (his version 12) against 44 private for version 10 | varianceofx |

Almost every attempt to add reasoning machinery did nothing measurable or made things worse. What survived: output-contract fixes, more honest confidence signals, and time allocation.

## 10. Lessons that transfer

1. **When everyone forks one notebook, the leaderboard measures noise.** Ranks 1 to 4 tied, ranks 5 to 20 tied, and one team's identical notebook spanned 36 to 39 publicly. Before you read meaning into a rank, compute the run-to-run standard deviation of a single configuration. (Section 4; SKobayak and Nitarach writeups; host winners post.)
2. **Fix the output contract before the reasoning.** The answer-range reminder recovered problems the model had already solved. (varianceofx, 2nd.)
3. **Use confidence as a tiebreaker, not the primary vote, and measure it where the model commits.** A single over-confident attempt can hijack an entropy sum; tail-window entropy and vote-share-dominant scoring are cheap guards. (varianceofx, 2nd; yemao ye, 7th.)
4. **Validate offline on many runs of many hard problems, and read the failures.** 1,120 logged outputs told SKobayak more than 50 public problems at one submission a day could. (SKobayak, 3rd; TAMU-TACO, 5th.)
5. **Prompt diversity does not decorrelate errors beyond what temperature already does.** The remaining loss is selection, and most of it is cases lost by one vote. (Nitarach, arXiv 2603.27844.)
6. **Tune for the worst plausible ordering, not the average one.** In a sequential, clock-bound evaluation, where the hard problems land matters as much as how many there are. (TAMU-TACO; the budget toy in section 6.)
7. **Read the code, not the writeup.** Diffing the released notebooks showed that 1st and 7th submitted public notebooks unchanged, that 5th's tuned values were the public defaults, and that 3rd's prize prompt sends a backspace byte where `\boxed` should be. The writeups describe intentions; the notebooks are the experiment. (Sections 6 and 7, from the public notebooks and prize releases.)

### If you enter a competition like this

- Run your baseline five times first; any change smaller than that spread is unmeasured.
- Log every output on a local set that includes failures; fix format and range errors first.
- Make the stack boring: persistent kernels with retries, FP8 KV, prefix caching, a global time pool.
- Use the simplest vote that guards against one confident outlier.
- Stress-test problem order, especially hard problems at the front.
- Read the release and reproducibility rules early; two of the top six took no prize, for unpublished reasons.

**Related posts.** Prequel: [AIMO Progress Prize 2: every published solution](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions). Sibling posts in this wave: [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions), [Eedi Mining Misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions), [MAP Charting Student Math Misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions).

## References

Ranks and private scores come from the Kaggle private leaderboard API (pulled 2026-10-28); public scores, where quoted, are the teams' own reports.

**Competition**

- [Competition overview](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3)
- [Public vs private problem set difficulty](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/679559)
- [Private leaderboard release and updates](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/698987)
- [Host recap on extra prizes, part 1](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/702188)
- [Extra prize winners announcement](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/708484)
- [AIMO 3 winners announced](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/714435)
- [External hard problems thread](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/672643)
- [Annotated solution traces (Tong Hui Kang)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/672528)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Exalted Joseph | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/1st-place-solution-for-the-aimo3-competition) | [notebook](https://www.kaggle.com/code/theexaltedone/aimol) |  |
| 2nd | varianceofx | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/2nd-place-solution-ai-mathematical-olympiad-prog) | [notebook](https://www.kaggle.com/code/varianceofx/let-me-improve-this-cooking) · [Hugging Face](https://huggingface.co/varianceofx/aimo3-2nd-place-solver-adapted) |  |
| 3rd | SKobayak | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/3rd-place-solution-for-the-aimo3-competition) | [notebook](https://kaggle.com/code/skobayak/aimo3-prompt6-avoiding-frequent-errors) · [Hugging Face](https://huggingface.co/SKobayak/AIMO3_Prompt_Avoiding-Frequent-Errors_GoogleColab) | [slides](https://storage.googleapis.com/kaggle-forum-message-attachments/3462604/44220/AIMO3_SKobayak_WriteUp_v2.pdf) |
| 5th | TAMU-TACO | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-tamu-taco-solution) | [notebook](https://www.kaggle.com/code/peirancs/gpt-oss-120b?scriptVersionId=292141254) · [Hugging Face Space](https://huggingface.co/spaces/peiranli0930/AIMO3-TAMU-TACO) | final report in the Space |
| 7th | yemao ye | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/7th-place-solution-for-the-aimo3-competition) | [notebook](https://www.kaggle.com/code/yemaoye/aimo-3-yemao) · [Hugging Face](https://huggingface.co/yeyemao/aimo-3-yemao-solution) |  |
| 37th | esprit | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/38th-place-solution-prompt-to-shorten-thinking) |  |  |
| 163rd | Jeki Wan Taufik #2 | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/multi-attempt-tool-augmented-llm-for-olympiad-leve) |  |  |
| 210th | rıza temizel | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/fighting-against-variance-under-time-constraint) |  |  |
| 359th | Kunal Aarse | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/entropy-weighted-self-consistency-for-olympiad-lev) |  |  |
| 372nd | Potrhino | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/potrhino-adaptive-test-time-optimization) |  |  |
| 405th | Xander | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/self-consistency-tir-with-python-verification) |  |  |
| 510th | Onur Fidaner | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/behavioral-regularization-via-sft-on-gpt-oss-120b) |  |  |
| 546th | Andreas Bisiadis | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/gpt-oss-120b-with-tools-technical-writeup) | [notebook](https://www.kaggle.com/code/andreasbis/aimo-3-gpt-oss-120b-with-tools) · [GitHub](https://github.com/AndreasBis/AIMO3-Solution) |  |
| 612th | Pawan Rama Mali | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/scaling-inference-time-compute-for-mathematical-re) |  |  |
| 715th | Lonnie | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/hybrid-rag-multi-attempt-reasoning-with-persistent) |  |  |
| 776th | AIMOx | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/arya-praman-pslq-arya-1-a-resource-constrained) | [GitHub](https://github.com/KashyapSinh-Gohil/AIMO3-Solution) |  |
| 827th | Utkarsh Sharma (team flamingice) | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/every-improvement-failed-aimo3) |  |  |
| 871st | ippeiogawa | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3test) |  |  |
| 873rd | Chew Kok Wah | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/road-to-deterministic-and-efficient-inference) |  |  |
| 889th | IceBeam777 | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/recursive-self-aggregation-with-difficulty-aware-s) |  | [ICML AI4Math workshop](https://openreview.net/forum?id=b1cuMvjwDo) |
| 898th | FishMath🐠 | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/pushing-the-limits-post-training-high-capability) | [model](https://huggingface.co/SakanaAI/gpt-oss-120b-sft-aimo3-fishmath) · [data](https://huggingface.co/datasets/SakanaAI/FishMath-SFT-Data) |  |
| 1,038th | techtech69 | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/entropy-weighted-majority-voting-with-gpt-oss-120b) |  |  |
| 1,130th | Sweety Seelam | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/nevergiveup-majority-first-tool-augmented-reasoni) |  |  |
| 1,219th | Chan Kha Vu and Geremie Yeo (Bogo de Chãn) | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-a-collection-of-delightful-side-quests) |  |  |
| 1,283rd | JK-Piece | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-inference-time-reasoning-optional-rag-and) |  |  |
| 1,391st | Tong Hui Kang | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/attempts-to-get-gpt-oss-120b-to-collaborate) |  |  |
| 1,469th | AIMO_exp | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/solving-imo-problems-with-five-minds) |  |  |
| 1,588th | Lê Bảo | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/inference-time-engineering-for-imo-level-mathemati) |  |  |
| 1,613th | Anthony Nwafor | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/competitive-olympiad-reasoning-under-kaggle-constr) |  |  |
| 1,644th | Natapong Nitarach | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/model-capability-dominates) |  | [arXiv 2603.27844](https://arxiv.org/abs/2603.27844) |
| 1,651st | ivan | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/gpt-oss-browser-tool-for-math-reasoning) |  |  |
| 1,813th | Kolenkovskin | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/harmony-format-dead-ends-and-variance-in-aimo3) | [notebook](https://www.kaggle.com/code/kolenkovskin/aimo3-v33-fixed) |  |
| 2,007th | Mohammad Shadab Alam | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/four-phase-adaptation-of-a-120b-model-for-tool-aug) |  |  |
| 2,048th | Hail Mary | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/a-practitioners-plateau-on-gpt-oss-120b-mxfp4) |  |  |
| 2,125th | Cuppa Tea | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/detecting-hard-problems-by-answer-diversity) |  |  |
| 2,215th | Seungjun Lee | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/less-prompting-more-trust) |  |  |
| 2,268th | ayushokaay | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/agentic-reasoning-model-gpt-oss-120b) |  |  |
| 2,384th | Ayman Hamed | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/spending-time-wisely-ignoring-entropy-ai-mathem) |  |  |
| 2,387th | The Silverhead Engineer | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/adaptive-treeofthoughts-with-eagle3-accelerated-mg) |  |  |
| 2,662nd | spriteai | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo-3-writeup) | [Hugging Face](https://huggingface.co/aimosprite) |  |
| 2,682nd | Preet | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo3-writeup-preet) |  |  |
| 2,713th | Batman's Butler | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/amo-agentic-math-orchestrator-for-olympiad-mathem) |  |  |
| 2,746th | Christos Lazaridis | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/pushing-the-limits-of-general-purpose-llms-on-math) |  |  |
| forum | TildAlice (cocoyachi) | [post](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/673222) |  |  |
| forum | Aryan (perseus7) | [post](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/692408) |  |  |
| forum | Aneesh (aneeshmukkamala) | [post](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/693736) |  |  |

**Code and earlier work**

- [Parthenos, LET ME (over)COOK (since removed)](https://www.kaggle.com/code/nihilisticneuralnet/44-50-let-me-over-cook)
- [Parthenos, 44/50 AIMO3 gpt-oss 120b](https://www.kaggle.com/code/nihilisticneuralnet/44-50-aimo3-gpt-oss-120b)
- [Parthenos, weighted-entropy variant](https://www.kaggle.com/code/nihilisticneuralnet/43-50-aimo-3-gpt-oss-120b-weighted-entropy)
- [ZaynYu, 40/50 TIR DynamicTime KernelPool](https://www.kaggle.com/code/zaynyu/40-50-gpt-oss-120b-tir-dynamictime-kernelpool)
- [AIMO 3 42/50 stable LB prompt notebook](https://www.kaggle.com/code/datasciencegrad/aimo-3-42-50-stable-lb-possible-43-luck)

**Papers**

- [The gap is shrinking (AIMO Prize, 2025)](https://aimoprize.com/updates/2025-09-05-the-gap-is-shrinking)
- [AIMO 3 winners announced (AIMO Prize, 2026)](https://aimoprize.com/updates/2026-06-24-aimo-3-winners-announced)
- [Update on XTX Markets' AI philanthropy (AIMO Prize, 2026)](https://aimoprize.com/updates/2026-09-16-update-on-xtx-markets-ai-philanthropy)

**Related posts on this blog**

- [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions)
- [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Eedi Mining Misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions)
- [MAP Charting Student Math Misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions)
- [KV-cache quantization and the accuracy cliff](/blog/machine-learning/inference-engineering/kv-cache-quantization-fp8-int8-and-the-accuracy-cliff)
- [Prefix caching and RadixAttention](/blog/machine-learning/model-serving/prefix-caching-and-radixattention)
- [gpt-oss timeline](/blog/machine-learning/frontier-models/openai-gpt-oss-open-weight-models-timeline)
- [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive)
- [EAGLE speculative decoding](/blog/machine-learning/speculative-decoding/eagle-speculative-decoding-feature-alignment)
