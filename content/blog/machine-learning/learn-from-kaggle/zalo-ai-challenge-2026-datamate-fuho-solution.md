---
title: "Zalo AI Challenge 2026 DataMate, 1st place: how Fuho made a 9B model know when it does not know"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A deep dive into the winning DataMate solution at Zalo AI Challenge 2026: an untouched 9B model, clean tables, a sandboxed Python kernel, anytime voting with abstention, and a faster serving stack, with the released code read line by line."
tags: ["learn-from-kaggle", "zalo-ai-challenge", "competition", "llm-agents", "self-consistency", "abstention", "data-analysis", "speculative-decoding", "sglang", "inference-optimization"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** Zalo AI Challenge 2026 (a Vietnamese competition run by Zalo, not a Kaggle one) had a DataMate track: answer business questions over messy shop spreadsheets, scoring +1 for a right answer, −1 for a wrong one and 0 for abstaining, with a model of at most 15B parameters on two RTX 5090s in six hours. Team **Fuho** (Đoàn Đình Toàn, competing solo) won with a private score of **0.598** against 0.442 for second place. The answering model was not fine-tuned at all. The gains came from preprocessing that cleans data without applying business rules, an agent with a persistent Python kernel, up to 8 sampled attempts per question with a lead-by-two stopping rule, and serving changes that bought more attempts. **The one lesson:** when a wrong answer costs a point, estimating your own confidence is worth more than squeezing out a little more accuracy.

Most agent writeups describe how to get more questions right. This one is about getting fewer *wrong* under a fixed compute budget, and the evidence is unusually clean because the winner publishes the writeup, poster, code and forks.

**Team reports** come from the poster, writeup or repository, **derived** is my recomputation, **hypothesis** is untested, and **Assessment** is opinion.

Sibling posts cover [DUCNTM (2nd, DataMate)](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-ducntm-solution), [TrustedAI (1st, LifeMate)](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-trustedai-solution) and [OldSchool (2nd, LifeMate)](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-oldschool-solution).

## 1. The task: a data analyst for a shop that keeps messy files

Each test business (a grocery, pharmacy, florist, bakery, building-materials store or school) comes with the files its owner actually keeps, mostly hand-made Excel workbooks and CSV exports, plus a **rulebook** defining what revenue means, which orders count and how returns are treated. Questions are typed the way owners type, such as "doanh thu th8/2025 bnhiu z?" (how much was revenue in August 2025?). Each wants one typed answer: a number, percentage, date, list, table or "unanswerable".

The team reports 500 private questions over 17 businesses, one offline Docker image on 2 × RTX 5090 (32 GB each), 6 hours including model loading, and open models released before 26 October 2026 totalling at most 15B parameters.

The score is what the team calls PA. With $N$ questions and a per-question score $s_i$,

$$
\mathrm{PA}=\frac{1}{N}\sum_{i=1}^{N} s_i,\qquad s_i\in\{+1,\,0,\,-1\}.
$$

So 0.598 on 500 questions means right minus wrong equals 299 (derived), not 59.8% accuracy. The private split between right, wrong and abstained is not given.

### What one question actually looks like

The writeup walks through a training-set example from business `biz_107`: "Cho tôi biết doanh thu tháng 3/2025." (Tell me the revenue for March 2025.) The gold answer is 133,482,500 đồng.

The source file is one hand-kept sales sheet of 43,605 rows. Amounts are text with thousands separators (`22,000`), dates are raw Excel serial numbers (45717 is 1 March 2025), and 526 summary rows are interleaved with the sales lines, such as `Tổng ngày 01/03` (total for 1 March), each carrying an amount but no date. A status column mixes `Đã hoàn thành` (completed), `Không giao được` (could not be delivered), `trả hàng` (returned) and `đang gửi` (in transit).

![Three ways to sum March revenue drawn to scale: the gold 133,482,500, all sales lines, and the block that includes daily totals](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-1.webp)

Summing every March sales line gives 138,287,000, 3.6% too high, because the rulebook excludes undelivered orders (3,133,000) and returns (1,671,500). Summing the block of rows as it sits in the sheet gives 276,574,000, exactly double the naive sum, because the daily totals live inside it. The arithmetic checks: 138,287,000 − 3,133,000 − 1,671,500 = 133,482,500. Either wrong sum costs a point instead of earning one.

None of these mistakes is a reasoning failure. The model can add; it misreads what the rows *are*. That observation drives half of the solution.

## 2. The strategic decision: leave the model alone

Fuho used [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B), an MIT-licensed hybrid of attention and gated DeltaNet recurrent layers, exactly as released. The team reports that time was short and every full experiment cost hours of GPU time, so fine-tuning or reinforcement learning on the answering model was out of reach. The only network he trained is a small speculative-decoding drafter, which changes speed and, in principle, not answers.

The parameter budget, from the repository: Ornith-1.5-9B is 9.65B (including an unused 0.46B vision tower and a 0.24B MTP head), and the trained drafter is 1.47B, for 11.1B of the 15B limit.

The second decision: no rulebook rule and no business-specific logic lives in code, because the private test contains unseen businesses.

![Pipeline from business files to preprocessing, agent attempts backed by the model server, the anytime voter, and the answer or abstention](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-2.webp)

Four built parts surround the weights: preprocessing, an agent loop on a fork of the [Codex CLI](https://github.com/openai/codex) driving a sandboxed Python kernel, an anytime voter, and a patched [SGLang](https://arxiv.org/abs/2312.07104) server. Only the attempts touch the GPUs, and the voter sends a question back until its answer settles or the budget runs out.

**Assessment.** Not fine-tuning also removes a risk: a model tuned on a few training businesses could learn their rulebook habits. Nobody in these sources ran a fine-tune for comparison, so I cannot say it would have failed. What they show is that the harness alone had a lot of headroom.

## 3. What the score rewards

Suppose the harness believes its candidate answer for question $i$ is correct with probability $p_i$. Answering has expected value

$$
p_i\cdot(+1)+(1-p_i)\cdot(-1)={2p_i-1},
$$

and abstaining has value 0. So the best policy is a threshold at one half, and the best achievable expected score is

$$
\mathbb{E}[\mathrm{PA}]=\frac{1}{N}\sum_{i=1}^{N}\max(2p_i-1,\;0),\qquad \text{answer } i \iff p_i \gt \tfrac12 .
$$

![Expected score of answering against the probability of being right, crossing the zero line of abstaining at one half](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-3.webp)

A worked comparison (invented confidences): four questions with $p$ of 0.95, 0.80, 0.45 and 0.20. Answering all four has expected total ${0.90+0.60-0.10-0.60}=0.80$; abstaining on the last two gives 1.50, with the same model.

The catch is that $p_i$ is never observed, and a model's stated confidence is not reliable enough to threshold. The rest of the system is largely about estimating it cheaply.

### The budget view

The team writes the harness as an optimisation problem. One attempt at a question is a trajectory $\tau$ of context, actions and observations. Each question gets $n_q$ independent attempts, a selection rule $g$ turns them into an answer or an abstention, and the total number of generated tokens $L(\tau)$ across all attempts is capped by $R\cdot T_{\text{budget}}$, where $R$ is effective output throughput in tokens per wall-clock second. That gives the one equation that organises everything else:

$$
\bar n \approx \frac{R\,T_{\text{budget}}}{N\,\bar L}.
$$

$\bar n$ is the average number of attempts per question, $\bar L$ the average tokens per attempt and $N$ the number of questions. There are exactly three levers: make each attempt better and shorter (preprocessing, kernel, agent loop), choose better among attempts (voting), and raise $R$ (serving).

Plugging in reported numbers (derived, rough): about 45M tokens per private-test run on two cards over six hours, or about 1,044 tokens per second per GPU. The attempt histogram in section 6 adds up to 1,503 attempts. If both describe comparable runs, that is around 30,000 tokens per attempt, on the high side because label alignment and retries also spend tokens.

### Where the points came from

| Change | Lever | Team-reported effect | Measured on |
| --- | --- | --- | --- |
| Audit disagreements, fix data traps | Accuracy | PA 0.478 to 0.651 | Public test, during development |
| Show full tool output (20,000 vs 7,000 characters) | Accuracy | 0.847 to 0.877, and 0.597 to 0.641 | Train, and public |
| Coverage-first scheduling | Attempts | 0.607 to 0.780 (+0.173 ± 0.073) | 300 train questions, 57% of the time |
| Lead-by-two stopping rule | Selection | 2–1 finals about 83% right, 3–1 finals 96% | Train |
| FP8 matrix multiplies through cuBLAS | Throughput | Decode +23–28% | 2 × RTX 5090 |
| Host-RAM prefix cache | Throughput | +24% throughput, cached prefill 31% to 89% | Development server, 15-minute A/B |
| DFlash2 drafter instead of DFlash | Throughput | Decode +4.5% | 2 × RTX 5090, 8 sessions |

Each row is its own paired comparison, so the gains do not add up. The two +0.173 values in the first and third rows are a coincidence of two different experiments.

## 4. Preprocessing: clean the representation, never the business meaning

Before the first question, each business's files are read once and turned into Parquet tables plus a short `catalog.md` that every attempt sees in its prompt. The rule the team held to: preprocessing never applies the rulebook. It removes nothing and decides nothing. It offers clean views next to the raw values.

![A raw hand-kept sheet with text amounts, a serial date and an interleaved daily total, next to the typed table and the excluded-rows table](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-4.webp)

The figure uses illustrative amounts and order ids. What the team reports preprocessing does:

- Sheets of one kind are joined into one table, with `__source_file` and `__source_sheet` columns.
- Repeated headers, footers and summary rows move to a separate `__excluded` table.
- Amounts such as `1.250.000đ` get `__number` and `__unit` columns. Dates are parsed with the raw text kept, and a date without a year takes it from the sheet's name.
- Continuation lines that leave a group's fields blank get a `__filled` copy. Lines repeating an earlier line of the same order are flagged, not dropped.
- Each text column lists its distinct values, so every status label is visible before the first tool call. An item spelled several ways gets a `__base` column.

This is what the model sees, abridged from the writeup:

```markdown
### sobanhang  (43079 rows)
from: SoBanHang.xlsx:Sheet1
- Trạng thái xử lý: text, 4 distinct: Đã hoàn thành, Không giao được, trả hàng, đang gửi
- Tổng tiền: number 4000..2.16e+06
- ngay_ban: date 2025-03-01..2026-07-22
- Số lượng: text, 100 distinct: 1 hộp, 1, 5 chai, ... see Số lượng__number and Số lượng__unit
note: 526 repeated-header or footer rows moved to sobanhang__excluded
```

The row count checks out: 43,605 − 526 = 43,079 (derived).

### Two heuristics in the code worth stealing

The repository's `preprocess.py` shows how the structural decisions are made without word lists doing all the work.

**Total rows are found by arithmetic.** The `total_rows` docstring describes the rule: a mostly empty row is a total when one of its amounts is between half of and just over the sum of at least three rows of the same column since the previous total or the start of the sheet. Arithmetic alone must match within 0.5%, because continuation lines of multi-item orders are also mostly empty and can land near a sum by chance. If a summary word also marks the row, the total may fall below the plain sum, since totals often leave out cancelled lines.

**Only group-level columns are forward-filled.** This excerpt is from `offer_group_values`:

```python
# Only group-level columns are filled: one value per group (date, customer, order code).
# Item-level columns (quantity, price) differ inside a group, so their blank lines are other
# lines of the group, such as a voucher or a shipping fee, and must not inherit them.
block = [c for c in block if group_level(frame[c], groups)]
if not block:
    return [], 0
for column in block:
    frame[f"{column}__filled"] = frame[column].ffill()
frame["__continuation_line"] = blanks[block[0]].values
```

A naive `ffill()` on the whole frame would give a shipping-fee line the quantity of the item above it. The output is also written to new columns, so the model can still decide, per rulebook, whether a blank means "same as above".

### Label alignment: a small vote before the real vote

After preprocessing, the model reads each business's status-like labels against the rulebook once, and the mapping is appended to the catalog for every attempt. The writeup describes this in one sentence. The code in `align.py` shows it is itself a vote:

- It runs up to 9 independent readings and keeps the most common mapping per label.
- It stops early at 6 readings if all 6 are identical.
- If the runner-up has at least half as many readings as the leader, the label is marked `AMBIGUOUS` with both options, and the attempt is told to compute both and abstain if the results differ.
- Alongside the label text, the prompt includes **behavioural fingerprints**: for each label, how many orders carry it, the share of negative-amount lines, the date span, and what share of those orders also appear in delivery, payment or debt tables.

Fingerprints are the clever part: `đang gửi` (in transit) can be read by its words, or by whether such orders were ever delivered or paid. The code justifies reading six times rather than three because three identical readings happen 28% of the time even for a label split 60/40 ($0.6^3+0.4^3=0.28$). For six it is about 0.05 (derived).

**Assessment.** Alignment is shared by every attempt, so a label read wrongly with high agreement is inherited by all of them. The `AMBIGUOUS` flag does not catch confident wrong ones. No ablation is reported.

## 5. The agent: one Python kernel, and a fork of Codex

The model works through a single computing tool, a persistent Python kernel exposed over the [Model Context Protocol](https://modelcontextprotocol.io), one per attempt, inside a [bubblewrap](https://github.com/containers/bubblewrap) sandbox with `/data` read-only and no network. A second tool, `submit_answer`, returns a typed answer the harness can compare across attempts.

Persistence is what makes a 9B model workable: it loads a 50,000-row sheet once and iterates with cheap calls.

### Limits that each came from a failure

| Limit | Value in `kernel.py` | What it prevents |
| --- | --- | --- |
| Call timeout | 120 s, hard stop at 300 s | A stuck cell, including C code the alarm cannot interrupt |
| Python address space | 16 GB | A runaway join, which raises `MemoryError` instead |
| Resident memory watchdog | 24 GB | Everything the address-space cap cannot cover |
| DuckDB | `memory_limit='8GB'`, 2 threads | [DuckDB](https://duckdb.org)'s allocator crashes under an address-space cap |
| Output shown per call | 20,000 characters | Flooding the context |

The `MemoryError` message is written for the model: "a join is probably multiplying rows". Error messages are prompts.

The output cap is the limit that changed accuracy. Here is the function:

```python
def clip(text):
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    half = MAX_OUTPUT_CHARS // 2
    return f"{text[:half]}\n...{len(text) - MAX_OUTPUT_CHARS} characters omitted...\n{text[-half:]}"
```

Clipping to 7,000 characters with error hints looked like a free reduction in $\bar L$. The team reports it lowered train PA from 0.877 to 0.847 and public PA from 0.641 to 0.597, because the model kept asking for what it could no longer see.

One wrinkle from reading the code, which the writeup does not discuss: `predict.py` also passes Codex a `tool_output_token_limit`, with a default of 2,000 tokens that `predict.sh` does not override. Its comment says shorter output gave better and cheaper attempts (public 0.591 at 4,000, 0.641 at 2,000, 0.595 at 1,000). So there are two caps at two layers with opposite-looking lessons. I did not trace the Rust fork to see how they interact on a kernel result, so treat "full output is better" as true of the kernel's character clip, not of every truncation.

### Four changes to the Codex loop

The team forked the Rust version of Codex CLI, with all changes as opt-in configuration.

1. **Budgets in real tokens.** Upstream estimates tool output at four bytes per token. Vietnamese text and numbers tokenize much worse than English prose, so the estimate let outputs overrun the context. The fork counts with the model's own `tokenizer.json`.
2. **A warning before compaction.** A developer message asks the agent to append what it has established to `notes.md`: files and columns used, rulebook decisions, verified intermediate numbers.
3. **Cache-friendly compaction.** The compaction request keeps the tool list, with `tool_choice: none`, so the prompt prefix stays byte-identical.
4. **Headless trimming.** MCP resource browsing and `request_user_input` are removed, since nobody is there to answer.

![Prompt blocks for upstream compaction, where dropping the tools invalidates the history, and for the fork, where the prefix stays cached](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-7.webp)

The third change is the one I would copy first. Prefill is paid only on the uncached suffix, and the tool list sits near the front, so dropping it at compaction invalidates the whole long history behind it.

A stable prefix is only useful if the cache still holds it. Many sessions share two GPUs with contexts in the tens of thousands of tokens, so GPU memory alone evicts prefixes long before a session returns. The team enabled SGLang's hierarchical cache ([HiCache](https://lmsys.org/blog/2025-09-10-sglang-hicache)), which moves evicted prefixes into 64 GB of host RAM. In a 15-minute A/B, prefill served from cache rose from 31% to 89% and throughput by 24%. The launch script's comment records 37% more finished questions in such a test, a different metric from the 24%.

The other limits in `predict.sh`: context length 131,072 tokens, compaction at 96,000, at most 24,000 output tokens per response to cut off reasoning loops. `predict.py` also resumes a session that stops without an answer, up to 3 times.

### The prompt, and two different engines

`instructions.md` is short and general: restate the casual question in standard Vietnamese (`dthu` to `doanh thu`, revenue), name the exact date range and rules, print row counts around every filter and join, compare totals a second way, and answer only if more likely right than wrong. A preloaded `dates` toolkit does calendar arithmetic and contains no rules.

The code also shows something neither the poster nor the writeup mentions. Attempts alternate between two methods: even-numbered attempts get the tables as pandas DataFrames, odd-numbered ones get them as DuckDB views and write SQL.

```python
SOLVERS = ("solver_a", "solver_b")
# inside run_attempts:
role = SOLVERS[i % len(SOLVERS)]
```

**Hypothesis.** This matters for voting. Two attempts that compute the same total through different APIs are less likely to share a mistake that comes from one library's defaults, such as blank handling in a group-by. It costs one line of prompt. The team does not report an isolated measurement of its effect.

## 6. Anytime voting: the part that won

### Why agreement is evidence

Suppose an attempt is right with probability $p$, and two wrong attempts produce the same wrong answer with probability $\kappa$. $\kappa$ is small for this task because wrong totals rarely coincide to the last digit. Then

$$
\Pr(\text{correct}\mid \text{two agree})=\frac{p^2}{p^2+(1-p)^2\,\kappa}.
$$

At $p=0.6$ and $\kappa=0.2$ this is ${0.36/(0.36+0.032)}=0.918$. A model that is wrong 40% of the time becomes about 92% reliable on the questions where two tries agree.

The same model extends to any vote split (derived). Treat the wrong answers as $m=1/\kappa$ equally likely values. Each vote for a candidate multiplies its odds by

$$
f=\frac{p}{(1-p)\,\kappa},
$$

which is 7.5 at our numbers. The odds between two candidates are $f^{(a-b)}$, where $a$ and $b$ are their vote counts. **Only the margin matters**, which is exactly what a sequential test wants to hear.

```python
def posterior(leader, others, p=0.6, m=5):
    f = p * m / (1 - p)               # likelihood factor per vote
    w = [f ** leader] + [f ** v for v in others] + [1] * (m - len(others))
    return w[0] / sum(w)
```

![Probability that the leading answer is right for six vote splits, with the answering threshold at one half](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-5.webp)

The results are in the figure. The team's train data says 2–1 finals were about 83% right and 3–1 finals 96%, close to 0.83 and 0.97 here. That is suggestive, not a fit, since $p=0.6$ and $\kappa=0.2$ are illustrative values. What the model gets right is the ordering, and that ties should abstain.

### The stopping and answering rules

The shipped rule treats the vote count as a walk, much like Wald's [sequential probability ratio test](https://doi.org/10.1214/aoms/1177731118) with a symmetric boundary:

- **Stop** giving a question attempts when its leading answer has at least 2 votes and leads every rival by 2.
- **Submit** the leader if it has 2 or more votes and no tie.
- **Submit a lone answer** only if at most 3 attempts ran.
- Otherwise **abstain**. At most 8 attempts per question.

The final rule, verbatim from `predict.py` (docstring trimmed):

```python
def budget_finals(votes, k=2):
    finals = {}
    for qid, preds in votes.items():
        groups = run_eval.vote_groups(preds)
        if groups and len(groups[0]) >= k and not run_eval.tied(groups):
            finals[qid] = groups[0][0]
        elif len(groups) == 1 and len(groups[0]) == 1 and len(preds) <= LONE_MAX_ATTEMPTS and LONE_MAX_ATTEMPTS > 0:
            finals[qid] = groups[0][0]
        else:
            finals[qid] = {"type": "abstain"}
    return finals
```

The comment explains the lone-answer branch: on train, a single answer after 2 attempts was right 72–82% of the time, but after 3 attempts only 33%. It also lets single answers through if the deadline lands after the first round.

"Agree" is defined by the contest scorer, not by string equality. `agree(a, b)` calls the reimplemented `is_correct(b, a)`: the types must match, numbers must be equal within $10^{-6}$, percentages equal after rounding to two decimals, strings equal after Unicode normalisation and punctuation stripping, list order matters, table row order does not. Defining agreement as "would be scored the same" avoids splitting a vote over formatting.

### A toy you can run

To see what the margin rule buys, I wrote a simulation (mine, not the team's). Each attempt is right with probability 0.6, wrong answers are spread over 5 values, and in the second experiment 20% of questions contain a "trap" where every wrong attempt gives the *same* wrong answer. There is a cap of 8 attempts.

```python
import random

def run(p, m, trap, rule, n=200_000, cap=8, seed=0):
    rng = random.Random(seed)
    score = answered = right = used = 0
    for _ in range(n):
        wrong = 1 if rng.random() < trap else m
        votes = {}
        for k in range(1, cap + 1):
            a = 0 if rng.random() < p else rng.randint(1, wrong)   # 0 = correct
            votes[a] = votes.get(a, 0) + 1
            top = sorted(votes.values(), reverse=True) + [0]
            if rule == "single": break
            if rule == "first-to-2" and top[0] >= 2: break
            if rule == "lead-by-2" and top[0] >= 2 and top[0] - top[1] >= 2: break
        best = max(votes, key=votes.get)
        tie = list(votes.values()).count(votes[best]) > 1
        if rule == "single" or (votes[best] >= 2 and not tie):
            answered += 1
            right += best == 0
            score += 1 if best == 0 else -1
        used += k
    return score / n, answered / n, right / answered, used / n

for trap in (0.0, 0.2):
    print(f"p=0.6  kappa=0.2  trap share={trap}")
    for rule in ("single", "first-to-2", "lead-by-2"):
        pa, cov, prec, att = run(0.6, 5, trap, rule)
        print(f"  {rule:11s} PA={pa:+.3f}  answered={cov:.3f}  precision={prec:.3f}  attempts={att:.2f}")
```

Output:

```log
p=0.6  kappa=0.2  trap share=0.0
  single      PA=+0.198  answered=1.000  precision=0.599  attempts=1.00
  first-to-2  PA=+0.681  answered=1.000  precision=0.841  attempts=2.96
  lead-by-2   PA=+0.836  answered=0.961  precision=0.935  attempts=4.29
p=0.6  kappa=0.2  trap share=0.2
  single      PA=+0.198  answered=1.000  precision=0.599  attempts=1.00
  first-to-2  PA=+0.603  answered=1.000  precision=0.802  attempts=2.86
  lead-by-2   PA=+0.742  answered=0.959  precision=0.887  attempts=4.16
```

A 60%-accurate solver scores only 0.198 when it must answer everything once. The margin rule costs about 1.3 extra attempts over first-to-2 and buys a large jump in precision. Traps hurt the voted score but not the single-attempt score, because they are precisely the errors that agree. The toy assumes independent attempts and one uniform $p$, so read direction, not magnitude.

### The anytime schedule

The second half of "anytime voting" is the ordering. Every question gets its first attempt before any gets a second, and `submission.jsonl` is rewritten after every finished attempt, so the deadline can land at any moment. In fact `predict.py` writes a complete all-abstain file before any model work, so even an early crash leaves a valid submission. For the first two thirds of the budget each question may take up to 4 attempts before anyone gets a fifth. In the last third the budget goes to uncertain questions, unanswered or split ones first, then the cheapest.

The team reports that on 300 train questions with 57% of the full pipeline's time, coverage-first scored 0.780 against 0.607 for finishing one question at a time, a paired difference of +0.173 ± 0.073.

![Histogram of private-test questions by number of attempts used, with a tall bar at two and the 43 lost questions at zero](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-6.webp)

In one run of the submitted image, 262 of the 457 answerable questions needed only two attempts and only 25 used all eight. Easy questions are cheap and hard ones absorb the rest.

### Shortcuts that were built and switched off

These ideas were built and then switched off:

| Idea in the code | Status at submission | Reason given in the code |
| --- | --- | --- |
| Skip confirmation when the first attempt is short (under 10k tokens) | Off (`--confirm-tokens 0`) | Short first answers were 93% right on train, but public showed about 50% at the margin (+63 right, +69 wrong) |
| Per-business vote thresholds | Off (`--adaptive`) | Thresholds had been set from public scores; replaced by the train-chosen rule |
| Quoting the deciding rulebook rows next to each question | Off | A 24-run train sweep scored +0.033 ± 0.026 without it, public 0.697 vs 0.698 |
| Asking live sessions to submit near the deadline | Off (`--finish-seconds 0`) | The finish turn rarely produced an answer (2 of 111 capped sessions) |

The first row qualifies the writeup, which reports that short first attempts were right 93% of the time and long ones 63%, "so long attempts are the ones worth confirming". The shipped flags confirm everything, because the shortcut lost on public. A statistic that is true on train is not automatically a policy.

## 7. Disagreement as a debugging signal

The signal that decides when to answer also told the team where to look. By then every question was getting six attempts, and train scores had stopped predicting public scores. So for each weak business he traced the questions where attempts disagreed back to the data, with no answer key needed. The splits clustered on structural traps:

So for each weak business he looked at where the six attempts disagreed, which needs no answer key, and traced each split back to the data. The splits clustered on structural traps:

- hidden total rows, like the March example;
- order totals copied onto every line of the order;
- repeated lines whose order key a column-name list had missed;
- voucher and shipping lines mixed into revenue;
- status labels read inconsistently.

Each was fixed in preprocessing from the data's structure, never with word lists or per-business rules, and public PA rose from 0.478 to 0.651. That is the largest reported gain in the whole project.

The blind spot is the mirror image. When a trap catches *every* attempt, $\kappa$ goes to 1, the votes agree on a wrong answer and nothing flags it. More votes cannot fix that. Only the data can.

**Assessment.** This is what I would take to any production system with repeated sampling: an error detector that needs no labels, for the price of logging candidates. The caveat is that 0.651 is measured on the public data that guided the fixes, so the private 0.598 is the cleaner estimate.

## 8. Serving: FP8 through cuBLAS

### The quantisation

Ornith-1.5-9B is quantised to [FP8](https://arxiv.org/abs/2209.05433) at load time, with one scale per weight channel and one scale per activation row, which at decode means per token. For activation row $x\in\mathbb{R}^K$ and weight row $w_j$:

$$
\hat x=\mathrm{fp8}\!\left(\frac{x}{s_x}\right),\quad s_x=\frac{\max|x|}{448};\qquad y_j\approx s_x\,s_{w,j}\sum_{k}\hat x_k\,\hat w_{jk}.
$$

The 448 is the largest finite value of the E4M3 format, so dividing by $s_x$ stretches each row to the full range. The sum runs on the FP8 tensor cores with FP32 accumulation, and the two scales are applied once per output.

The team's decode profile showed these FP8 matrix multiplies taking 49–56% of all GPU kernel time. SGLang's default path for the per-token by per-channel case is a [CUTLASS](https://github.com/NVIDIA/cutlass) kernel. At decode the matrix is short and wide ($M$ is the handful of live sequences, $N$ and $K$ are in the thousands), and on the RTX 5090 [cuBLAS](https://docs.nvidia.com/cuda/cublas/) has better kernels for that shape. The patch (`SGLANG_FP8_NVJET=epilogue`) calls cuBLAS through `torch._scaled_mm` with unit scales and applies $s_x s_w^{\top}$ in one fused multiply afterwards. cuBLAS's own row-wise-scale mode turned out slow on this GPU, which is why the scales are applied outside it.

![Latency of one MLP block for CUTLASS, Marlin and cuBLAS, and decode throughput at 8 and 16 sessions before and after the patch](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-8.webp)

| Measurement (team reported) | CUTLASS | Marlin 4-bit | cuBLAS patch |
| --- | --- | --- | --- |
| One MLP block, 136 rows | 288 µs | 220 µs | 194 µs |
| Decode tokens/s, 8 sessions | 1,083 | not reported | 1,384 (+28%) |
| Decode tokens/s, 16 sessions | 2,080 | not reported | 2,563 (+23%) |

Outputs are reported identical, and these are single runs.

A sanity check (derived): the MLP kernel speedup is 288/194 = 1.48, and with FP8 multiplies at half of GPU kernel time, Amdahl's law predicts only about 1.2 overall. Getting 1.28 needs an average kernel speedup near 1.7, so other shapes must gain more, or the two tests ran at different batch shapes. The sources do not say which. Trust the end-to-end numbers.

### What was tried and rejected

- **bf16 recurrent state** for the gated DeltaNet layers cost 0.03–0.05 accuracy, so the state stays FP32.
- **NVFP4 weights** were faster on paper but flipped 2.5% of greedy answers on a fixed probe set, against 1.41% for FP8.
- **Marlin 4-bit** kernels landed between the two on latency and were not used.

That flip-rate probe is worth copying.

The same patch adds an `X-Sampling` header so only voting attempts sample (temperature 0.6, top-p 0.95, top-k 20, a fixed seed per attempt) while other calls stay greedy, and it seeds the draft sampler.

## 9. Speculative decoding and DFlash2

Speculative decoding has a cheap drafter propose $\gamma$ tokens and the large model verify them in one pass ([Leviathan et al.](https://arxiv.org/abs/2211.17192); [Chen et al.](https://arxiv.org/abs/2302.01318)). If each drafted token is accepted independently with probability $\alpha$, the expected number of tokens committed per verification is

$$
\mathbb{E}[\tau]=\frac{1-\alpha^{\gamma+1}}{1-\alpha}.
$$

[DFlash](https://arxiv.org/abs/2602.06036) drafts a whole block of $\gamma=8$ tokens in a single forward pass conditioned on the target's hidden states, so draft cost barely grows with $\gamma$ and the gain is set by acceptance.

![One speculative pass in which five drafted tokens are accepted, the sixth is rejected and replaced by the target's own token, and the rest are discarded](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-9.webp)

In the figure the target accepts `tổng doanh thu tháng 8` (total revenue of August), rejects `là`, and adds its own `của` (of): six tokens in one pass.

The 9B model also ships a one-layer multi-token prediction head (the idea in [DeepSeek-V3](https://arxiv.org/abs/2412.19437) and [Gloeckle et al.](https://arxiv.org/abs/2404.19737)). In a development benchmark at block size 16 with four sessions it reached an acceptance length of 3.15 against 4.84 for DFlash, so the team built on DFlash. At the serving setting (block 8, more sessions) DFlash averages 4.24.

### What DFlash2 adds

[DFlash2](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash2/) adds two modules to the DFlash backbone.

**A grouped dynamic depthwise convolution** around every attention and MLP sublayer, so neighbouring draft positions can exchange information:

$$
h'_t=\sum_{j=0}^{J-1}\left(k_0[j]+\Delta_t[j]\right)\odot h_{t-j},\qquad \Delta_t=P\,u_t,
$$

with $J=2$ taps and $u_t$ the sublayer input. The base kernel $k_0$ has its own weight per channel, and the dynamic part has one value per tap for each group of 16 channels. It stays inside the proposal block.

**A low-rank candidate selector** that re-ranks the top 16 tokens at each draft slot using a transition score from the previous slot's token $a$ to candidate $c$:

$$
\mathrm{score}_l(a\to c)=u_l(c)+\left\langle E^{\text{pred}}_a\odot W h_l,\;E^{\text{succ}}_c\right\rangle,
$$

where $u_l$ are the ordinary draft logits and the codebooks have rank 256. A block drafter predicts all slots in parallel, so picking each slot's top token independently can mix formats, such as `8`, then `năm` (year), then `25`. Conditioning each choice on the previous one keeps `8/2025` together.

### An initialisation that starts exactly at DFlash

All 69 tensors of the trained DFlash drafter are copied. Each new convolution starts as the identity ($k_0[0]=1$, $k_0[1]=0$, $P=0$), so $h'_t=h_t$. The successor codebook $E^{\text{succ}}$ starts at zero, so the transition term vanishes. Therefore

$$
f_{\text{DFlash2}}(\cdot\,;\theta_0)\equiv f_{\text{DFlash}}(\cdot),
$$

and training starts from a drafter that already accepts 4.24 tokens per step. The successor codebook receives gradient first, and once it is non-zero the other factors of the bilinear term start learning.

| Stage | Trains | Learning rate | Steps | Reported time (H100) |
| --- | --- | --- | --- | --- |
| B1 | New modules only, 178.7M of 1.47B | 5e-4 | 600 | about 10 min |
| B2 | All parameters | 5e-5 | 2,400 | about 40 min |
| B3 | Continue B2, new data order | 3e-5 | 6,000 | about 90 min |

The stages ran in [SpecForge](https://arxiv.org/abs/2603.18567) on 65,139 windows from the team's own agent sessions on the training split, with rows mentioning the public test folder removed. So the drafter trains on exactly the prompts and tool calls it serves.

Acceptance length went from 4.24 to 4.64, and decode throughput rose 4.5% at 8 concurrent requests and 3.6% at 16.

Two derived notes. Under independence, 4.24 and 4.64 correspond to $\alpha$ of about 0.794 and 0.821. And acceptance rose 9.4% while decode rose only 4.5%, so each step became about 5% more expensive, consistent with a heavier drafter.

**Assessment.** At +4.5% decode, DFlash2 is the lowest-yield item and the only one needing training. The identity initialisation made it a low-risk bet. Under time pressure I would do the cache and cuBLAS work first.

The three serving changes compound to about ${1.28\times1.24\times1.045}\approx 1.66$, but they were measured one at a time in somewhat different settings, so treat the product as an assumption rather than a measurement.

## 10. Reproducibility under sampling

The organisers re-run each image and review it if the score differs from the submitted file by more than 0.03. Sampled attempts make two runs differ, so this is a real constraint. Write the difference as a sum over questions, $d_i=s^{(1)}_i-s^{(2)}_i$. If the mean difference is zero, its standard deviation is approximately $\sqrt{\sum_i \mathbb{E}[d_i^2]}/N$. An answer against an abstention moves $d_i$ by 1. Two different answers move it by 2 if one is right and 0 if both are wrong.

![Question-by-question agreement between two runs on the public and private tests](/imgs/blogs/zalo-ai-challenge-2026-datamate-fuho-solution-10.webp)

The figure gives the full breakdown: the runs agreed on 94% of jointly answered public questions and 90% of private ones.

On the public sample the two runs scored 0.724 (421 right, 59 wrong) and 0.706 (416 right, 63 wrong), a gap of 0.018. The estimate assumes half of the differing answers include a right one: $\sqrt{33+28\cdot2}/500\approx0.019$. On the private test, $\sqrt{35+43\cdot2}/500\approx0.022$.

Under a normal approximation (derived), a 0.03 threshold would be exceeded about 11% of the time at 0.019 and 17% at 0.022. The team describes both as under the threshold. I would add that a one-in-six tail is not a comfortable margin.

## 11. What went wrong

### One flag column took down a whole business

A duplicate-row flag was computed per sheet, and only when that sheet had a recognisable order key. In an 18-sheet workbook only two sheets got the column. After joining, it held `True`, `False` and blanks, was converted to text for Parquet, and `.sum()` then worked on strings. The resulting error was not contained per table, no `catalog.md` was written, and every attempt for that business failed before calling the model. The bug was inside the frozen image, so the private submission carries **43 forced abstentions**.

You can reproduce the mechanism in a few lines (my reduction):

```python
import pandas as pd
a = pd.DataFrame({"sale": [1, 2], "__repeat_of_earlier_row": [False, True]})  # sheet with an order key
b = pd.DataFrame({"sale": [3, 4]})                                            # sheet without one
t = pd.concat([a, b], ignore_index=True)
c = "__repeat_of_earlier_row"
print(t[c].dtype)
t[c] = t[c].map(lambda v: None if pd.isna(v) else str(v))     # one type per column for Parquet
try:
    print(int(t[c].sum()))
except (TypeError, ValueError) as e:
    print(type(e).__name__ + ":", e)
print("fixed:", int((t[c] == "True").sum()))
```

On pandas 2.3.1 this prints `object`, then a `TypeError` about concatenating `str` and `int`, then `fixed: 1`. The team describes the string concatenating to `'FalseFalse…'` and failing at `int()`. The exact exception depends on the pandas version and how blanks are stored, but the root cause is the same: a boolean column that is only boolean when every sheet has it.

The fallback that should have caught it had only been tested with one bad file inside a working business. The team's lesson: test a fallback with the whole unit failing.

How much did it cost? **Hypothesis:** if those 43 questions had scored like the other 457, the 299 net points would scale to a PA near 0.654. That is only an illustration, since one business can easily be harder or easier than the rest. It was not needed to win: the margin over second place was 0.156.

### One query wrote 135 GB

A single DuckDB query in a development run spilled 135 GB of temporary files. Disk was the unbounded axis.

## 12. What to reuse, and when not to

The code is the [harness repository](https://github.com/zaic-fuho/zaic2026-datamate) plus forks of [codex](https://github.com/zaic-fuho/codex), [sglang](https://github.com/zaic-fuho/sglang) and [SpecForge](https://github.com/zaic-fuho/SpecForge). Weights are not included.

Reach for this design when:

- **Wrong answers are expensive** and "I don't know" is acceptable. Internal analytics, finance queries and compliance lookups look like this.
- **Answers are comparable**, such as typed numbers, dates and lists. Free-form prose mostly is not.
- **You have a batch window** shared across many questions.

Think twice when:

- **A user is waiting.** Two to eight sequential agent sessions per question is a latency profile for batch work.
- **Errors are systematic.** If the model misreads a schema the same way every time, voting certifies the mistake. Fix the data layer first.
- **The answer space is small.** For yes/no questions, wrong answers coincide far more often, $\kappa$ is large and agreement is weak evidence.

## References

- [Winning writeup by Đoàn Đình Toàn (Fuho): Zalo AI Challenge 2026](https://toandd.com/techs/2026/12/07/zalo-ai-challenge)
- [Code: zaic-fuho/zaic2026-datamate](https://github.com/zaic-fuho/zaic2026-datamate)
- [Zalo AI Challenge 2026 poster folder](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ)
- [Znews coverage of Zalo AI Summit 2026](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html)
- [Index.vn coverage of Zalo AI Summit 2026](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet)
- [Ornith-1.5-9B model card](https://huggingface.co/ornith-ai/Ornith-1.5-9B)
- [Ornith-1.5-9B-DFlash model card](https://huggingface.co/ornith-ai/Ornith-1.5-9B-DFlash)
- [Yang, Kautz, Hatamizadeh: Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Zheng et al.: SGLang](https://arxiv.org/abs/2312.07104)
- [LMSYS: SGLang HiCache](https://lmsys.org/blog/2025-09-10-sglang-hicache)
- [Wang et al.: Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171)
- [Wald: Sequential Tests of Statistical Hypotheses](https://doi.org/10.1214/aoms/1177731118)
- [Micikevicius et al.: FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [NVIDIA cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/)
- [Frantar et al.: MARLIN](https://arxiv.org/abs/2408.11743)
- [Leviathan, Kalman, Matias: Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Chen et al.: Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [Chen, Liang, Liu: DFlash](https://arxiv.org/abs/2602.06036)
- [vLLM Speculators: DFlash2 algorithm notes](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash2/)
- [Li et al.: SpecForge](https://arxiv.org/abs/2603.18567)
- [DeepSeek-AI: DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Gloeckle et al.: Multi-token Prediction](https://arxiv.org/abs/2404.19737)
- [Model Context Protocol](https://modelcontextprotocol.io)
- [bubblewrap](https://github.com/containers/bubblewrap)
- [DuckDB](https://duckdb.org)
- [OpenAI Codex CLI](https://github.com/openai/codex)
