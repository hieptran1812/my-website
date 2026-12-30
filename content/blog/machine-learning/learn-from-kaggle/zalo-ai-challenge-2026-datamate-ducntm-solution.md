---
title: "Zalo AI Challenge 2026 DataMate, 2nd place: DUCNTM's better harness, not more training"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A deep-dive into DUCNTM's 2nd place DataMate agent: an unmodified Gemma-4-12B inside a data-repair layer, nine tools, a sandbox and 2-of-3 voting, scored on a metric that punishes wrong answers."
tags: ["learn-from-kaggle", "zalo-ai-challenge", "competition", "llm", "ai-agent", "tool-use", "data-analysis", "self-consistency", "abstention", "vietnamese-nlp", "gemma"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** This is Zalo AI Challenge 2026, not a Kaggle competition. It sits in this series because the lessons carry over. The DataMate track asked a model of at most 15B parameters to answer everyday Vietnamese questions about one shop's messy spreadsheets, scoring +1 for a right answer, 0 for abstaining and −1 for a wrong one. Nguyen The Minh Duc, competing solo as DUCNTM, took 2nd place. His poster reports a public score of 0.879 from an **unmodified** Gemma-4-12B-it: all the gains after the model swap came from code around it, namely a data repair layer, a structure card, nine tools, a sandbox and 2-of-3 voting. His week of fine-tuning a Qwen3-14B peaked at 0.253.

![Mental model of the system: a data layer built once per shop, an agent loop per question, and a vote across passes](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-1.webp)

The diagram above is the mental model. Something happens once per shop (turn raw files into typed tables and a short description of their shape), something happens once per question (a model calls tools until it submits an answer), and something happens across runs (the same question is asked two or three times and the answers vote). The model sits in the middle and is never modified in the final image.

The poster's title is the thesis: *Better Harness, Not More Training*. A **harness** is everything that surrounds a language model when it acts as an agent: the prompt, the tool definitions, the code that executes tool calls, the checks on the final answer and the retry logic. The claim is that for a small model on a narrow task, the harness is where the points are.

## Where the facts come from

I am working from four sources, and I label claims accordingly throughout.

| Label | Meaning |
| --- | --- |
| **The team reports** | Printed on DUCNTM's poster |
| **Derived** | My arithmetic on the poster's numbers, or a join of two public sources |
| **My hypothesis** / **Assessment** | My opinion, which the poster does not claim |

The poster is in the [public poster folder](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ). I searched once for a public repository or writeup by this team and found none, so there is no code of theirs to read. The code blocks below are my own toys that reproduce a mechanism. I ran each one; none is the team's implementation.

The ranking is from [Znews](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html) and [Index.vn](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet): Fuho first, DUCNTM second, both one-person teams.

**The private score is derived, not reported by the team.** The winner's [writeup](https://toandd.com/techs/2026/12/07/zalo-ai-challenge) says 2nd place scored 0.442 on the private test, and the news says 2nd place was DUCNTM. Joining the two gives 0.442 for DUCNTM. The poster itself prints public and held-out train numbers only.

The companion posts cover [Fuho's winning DataMate solution](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-fuho-solution) and, on the other track, [TrustedAI (1st, LifeMate)](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-trustedai-solution) and [OldSchool (2nd, LifeMate)](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-oldschool-solution).

## The task

Each question comes with one small business: between 1 and 23 files in `xlsx`, `csv` or `sqlite` form (point-of-sale exports, ledgers kept by hand), a README, the split's rulebook that says how to count things, and the date the question treats as "today". The question is Vietnamese the way people type it, often without diacritics, abbreviated or misspelt. Three train questions from the poster, verbatim, with translations:

| Question (verbatim) | Translation | Gold answer |
| --- | --- | --- |
| thang 9/2025 cua hang co bnhiu % don bi huy | What percent of the shop's orders were cancelled in September 2025? | percent `1.66` |
| trong các tháng 11/2025, 12/2025 và 1/2026, cửa hàng có dthu cao nhất vào tháng nào | Of November 2025, December 2025 and January 2026, which month had the highest revenue? | date `"2025-12"` |
| Ai là người lành nghề nhất trong số nhân viên? | Who is the most skilled employee? | `unanswerable` |

The output is a typed value (number, percent, string, date, boolean, list or table), or `unanswerable`, or an abstention. Those last two are different things. `unanswerable` is a claim about the data, and it earns +1 when correct. Abstaining is a claim about yourself, and it earns 0.

The limits shape every design choice: at most 15B parameters, fully offline, 500 questions in 6 hours on two RTX 5090 cards, and the organizers re-run the submitted image and require the score to match within 0.03.

| Split | Shops | Questions |
| --- | --- | --- |
| Train (with gold answers) | 30 | 3,000 |
| Public test | 14 | 1,000 |
| Private test 1 | 14 | 500 |
| Private test 2 (final) | 17 | 500 |

## The metric: why wrong costs more than silent

The poster calls the metric **Penalized Accuracy** (PA). With $N$ questions, $R$ right answers, $W$ wrong ones and the rest blank:

$$
\text{PA} = \frac{R - W}{N}
$$

![One thousand public questions split into 925 right, 46 wrong and 29 blank, giving a score of 0.879](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-2.webp)

The team reports that the final image answered 971 of the 1,000 public questions and got 925 of them right. That leaves 46 wrong and 29 blank, and ${(925 - 46) / 1000 = 0.879}$. Accuracy when answering is ${925 / 971 = 95.3\%}$, which matches the poster's headline.

The consequence worth internalizing is the break-even point. If you believe your answer is right with probability $p$, answering earns $p \cdot (+1) + (1 - p) \cdot (-1) = 2p - 1$ points on average, and abstaining earns 0. So you should answer only when $p \gt 0.5$.

![Expected points from answering rise linearly with the chance of being right and cross zero at one half](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-11.webp)

Three points on that line matter for this solution. Answers that two passes contradict are right only 41% of the time, so their expected value is ${2 \times 0.41 - 1 = -0.18}$. Answers that two passes agree on are right 96.6% of the time, worth about ${+0.93}$. Answers that three passes agree on are right 97.3% of the time, worth about ${+0.95}$. The entire decision layer later in this post is an estimator of which side of 0.5 a given answer is on.

This setup is known in the literature as [selective classification](https://arxiv.org/abs/1705.08500): a predictor that may decline, traded off between coverage (the share it answers) and risk (the error rate on what it answers). The twist here is that the metric folds both into one number with a fixed price.

## The data layer: repair before the model looks

**What.** Before any question is asked, a preprocessing step converts each shop's raw files into typed tables and caches them. In the submitted container it runs while the model server is still loading, so it costs no question time.

**Why.** A model writing pandas against a ledger someone typed into Excel will not fail loudly. It will sum a text column, skip rows whose date did not parse, or count one customer under three spellings, and return a confident number. Under this metric a confident wrong number costs a full point.

The team shows three real rows from train shop `biz_117`:

![Three ledger rows before and after repair, with broken date, money, status and customer cells fixed](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-3.webp)

| Column | Raw cells | Repaired | What was wrong |
| --- | --- | --- | --- |
| Date | `1/1`, `1 thg 1 2025`, `45658` | `2025-01-01` | No year; Vietnamese month notation (`thg` is short for *tháng*, month); Excel serial number |
| Money | `1tr440`, `600.000đ`, `35.000đ` | `1440000`, `600000`, `35000` | `tr` is short for *triệu* (million); dot as thousands separator; currency suffix |
| Status | `Thành công`, `Đã hoàn thành`, `đã lấy` | `hoàn thành` | Three wordings ("successful", "completed", "picked up") for one state |
| Customer | `lẻ` | `Khách lẻ` | Shorthand for a walk-in retail customer |

The poster also lists the scale of the repairs: a whole file whose header sat on row 2, 17 sheets merged into 1 table, 473 duplicate rows dropped, 9 status labels mapped to 4, and 6,436 walk-in cells normalized to `Khách lẻ`.

Here is a toy normalizer for exactly those three rows. The two ideas worth stealing are the Excel serial epoch (day 45658 counted from 1899-12-30 is 2025-01-01) and the "triệu plus remainder" money format.

```python
import re
from datetime import date, timedelta

STATUS = {"thành công": "hoàn thành", "đã hoàn thành": "hoàn thành", "đã lấy": "hoàn thành"}

def money(text):
    """'1tr440' -> 1440000, '600.000đ' -> 600000."""
    s = text.lower().replace("đ", "").strip()
    m = re.fullmatch(r"(\d+)tr(\d*)", s)
    if m:  # 'tr' = triệu (million); trailing digits are the fraction
        frac = m.group(2)
        return int(m.group(1)) * 1_000_000 + (int(frac.ljust(3, "0")[:3]) * 1_000 if frac else 0)
    return int(s.replace(".", ""))

def day(text, year):
    s = text.strip()
    if s.isdigit():  # Excel serial number
        return date(1899, 12, 30) + timedelta(days=int(s))
    m = re.fullmatch(r"(\d+) thg (\d+) (\d{4})", s)
    if m:
        return date(int(m[3]), int(m[2]), int(m[1]))
    d, mo = map(int, s.split("/"))
    return date(year, mo, d)

def name(text):
    return "Khách lẻ" if text.strip().lower() == "lẻ" else text

rows = [("Triệu Đức Duy", "1/1", "1tr440", "Thành công"),
        ("Đào Bình Loan", "1 thg 1 2025", "600.000đ", "Đã hoàn thành"),
        ("lẻ", "45658", "35.000đ", "đã lấy")]
for n, d, m, st in rows:
    print(name(n), day(d, 2025), money(m), STATUS[st.lower()], sep=" | ")
```

```
Triệu Đức Duy | 2025-01-01 | 1440000 | hoàn thành
Đào Bình Loan | 2025-01-01 | 600000 | hoàn thành
Khách lẻ | 2025-01-01 | 35000 | hoàn thành
```

Note the `year` argument. A bare `1/1` has no year, so some rule has to supply one from context. The poster does not say which rule DUCNTM used.

### Fill-down: the blank that means "same as above"

People who keep ledgers by hand write the date once and leave the cells below empty. The poster's example is shop `biz_121`: revenue computed without fill-down is 136,532,300, and with it 257,202,500. Derived: 120,670,200 was invisible, and the correct total is 1.88 times the broken one. No amount of model reasoning recovers that, because the failing query is valid pandas that returns a plausible figure.

```python
import pandas as pd

ledger = pd.DataFrame({"day": ["01/01", None, None], "amount": [120_000, 80_000, 50_000]})
print("without fill-down", ledger.dropna(subset=["day"]).amount.sum())
ledger["day"] = ledger["day"].ffill()
print("with fill-down   ", ledger.dropna(subset=["day"]).amount.sum())
```

```
without fill-down 120000
with fill-down    250000
```

The same trick has a limit. Among the dropped changes, filling continuation rows of the *debt* ledger moved public PA from 0.879 to 0.875. A blank is not always a ditto mark.

**What it bought.** The poster's public chart shows "data fixes" taking the fine-tuned Qwen3-14B system from the 0.175 to 0.188 range up to 0.253. That bar belongs to the old model, so it does not isolate the value of the data layer under Gemma.

**Assessment.** This is the least glamorous and most transferable component. I would build it first on any tabular agent, with a per-repair log so that a wrong repair can be traced. The risk is that repairs are rules learned from the shops you have seen, and the private test brings new shops.

## The structure card: tell the model what one row is

**What.** After repair, the system *measures* each table's shape and writes a short card the model reads. The poster's example, for train shop `biz_105`: the sales table `sobanhang` has 137,983 rows; each row is one **line item**; there are 86,142 orders; money is written per line, in the column `Trị giá` (value). Derived: about 1.60 lines per order.

**Why.** Exports often repeat the order total on every line of the order. Summing that column counts a three-line order three times. The team reports that public shops have 2.93 such repeated columns per shop against 0.73 in train. A model that learned the habits of the train shops meets the trap four times as often on the test shops.

![Toy order with three lines where summing the line column is correct and summing the repeated total column triples it](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-4.webp)

The detection is mechanical, which is the point. Among orders with more than one line, a column that never varies within an order is an order-level value. This is my sketch of how such a card could be computed:

```python
import pandas as pd

def grain(df, key, money_cols):
    """Say whether each money column is written per line or repeated per order."""
    multi = df[df.groupby(key)[key].transform("size") > 1]
    card = {}
    for col in money_cols:
        constant = multi.groupby(key)[col].nunique().eq(1).mean()
        card[col] = "per ORDER (repeated)" if constant > 0.95 else "per LINE"
    return card

df = pd.DataFrame({
    "order_id":   ["A", "A", "A", "B", "B", "C"],
    "line_value": [30_000, 45_000, 25_000, 10_000, 15_000, 40_000],
    "order_total": [100_000, 100_000, 100_000, 25_000, 25_000, 40_000],
})
print(grain(df, "order_id", ["line_value", "order_total"]))
print("sum of lines       ", df.line_value.sum())
print("naive sum of totals", df.order_total.sum())
print("one total per order", df.drop_duplicates("order_id").order_total.sum())
```

```
{'line_value': 'per LINE', 'order_total': 'per ORDER (repeated)'}
sum of lines        165000
naive sum of totals 390000
one total per order 165000
```

The toy has a weakness you should know about: if every line in every order happens to cost the same, a per-line column looks per-order. A production version would cross-check that the per-line values sum to the per-order column.

**What it bought.** The structure layer together with version 5 of the system's working notes moved one-pass public PA from 0.671 to 0.803, a gain of 0.132. The poster's conclusions call this "the largest single jump". The poster's own chart disagrees if you read across the whole timeline: swapping the base model from the fine-tuned Qwen3-14B (0.253) to Gemma (0.560) is worth 0.307. The statement holds for harness changes made after the model swap. It does not hold for the project as a whole.

Note also that 0.132 is a bundle. The structure layer and the notes shipped together, and the poster does not split them.

**Assessment.** Making grain explicit is the idea I would copy first after data repair. A column name like `Trị giá` does not say whether it is per line or per order, and the model has no cheap way to find out unless it thinks to check. Code can check every time.

## Nine tools

**What.** The model never sees the raw files. It works through nine tools in three groups.

| Tool | Group | What it does (from the poster) |
| --- | --- | --- |
| `get_business_context` | explore | README, table list, warnings and the structure card |
| `list_tables` | explore | Find the right table |
| `inspect_table` | explore | Columns, values, per line or per order |
| `search_values` | explore | Fuzzy lookup: "bac siu" finds "Bạc xỉu (M)" (a Vietnamese white coffee, size M) |
| `get_rules` | rules and time | Rulebook rules, verbatim |
| `resolve_time_range` | rules and time | "tuần rồi" (last week) with today = 05/02 becomes 26/01–01/02 |
| `check_data_coverage` | rules and time | "No data" is not "zero sales" |
| `execute_python` | compute | pandas inside the sandbox |
| `submit_answer` | answer | Type check and half-up rounding |

**Why.** Each tool removes one class of silent error. `search_values` exists because a filter on `"bac siu"` returns zero rows, and zero looks like an answer. `resolve_time_range` exists because date arithmetic in your head is where models slip: 5 February 2026 is a Thursday, so the previous Monday-to-Sunday week is 26 January to 1 February. `submit_answer` exists because the metric wants exact type and value, and Python's default rounding sends halves to the nearest even digit, not up.

The team reports that the same nine tools were served from day one. What changed was their behavior.

### The sandbox

`execute_python` runs under several nested restrictions: a Docker container with no network and `/data` mounted read-only, a fresh process in an empty temporary directory with a timeout, no `open` or `exec`, and an import allow-list. The one sanctioned door to the data is `load_table()`, which returns the cleaned tables.

**Assessment.** Read this as reliability engineering more than security. A fresh process per call means no variable from a failed attempt leaks into the next. A single loader means the model cannot accidentally go around the data layer and re-read the raw file.

### The silent pandas date bug

This is my favorite detail on the poster. A filter like `time <= "2026-01-31"` compares a timestamp with midnight at the *start* of 31 January, so every sale later that day disappears. On train shop `biz_123` the team measured 53 of 1,813 receipts dropped.

![A day timeline where the naive filter keeps only midnight, above 34 affected answers improving from 5 right to 23 right](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-5.webp)

```python
import pandas as pd

df = pd.DataFrame({"time": pd.to_datetime(
    ["2026-01-30 18:05", "2026-01-31 00:00", "2026-01-31 09:12", "2026-01-31 20:47"]),
    "total": [50_000, 20_000, 35_000, 45_000]})

naive = df[df.time <= "2026-01-31"]                                  # midnight only
fixed = df[df.time < pd.Timestamp("2026-01-31") + pd.Timedelta("1D")]  # whole day
print(len(naive), naive.total.sum())
print(len(fixed), fixed.total.sum())
```

```
2 70000
4 150000
```

The team fixed it inside the sandbox instead of asking the model to remember. Across the train answers that hit the bug, plain pandas got 5 of 34 right and the sandbox got 23 of 34: 18 flipped from wrong to right and none the other way. The poster does not say how the fix is implemented. My `fixed` line shows the intended semantics, not their patch.

Derived: if each of those 18 had been a submitted wrong answer, fixing them is worth 36 points of $R - W$, because a flip removes a −1 and adds a +1. The poster does not say how many of the original failures were abstentions, so that is an upper bound.

**Assessment.** A prompt instruction would hold most of the time. A change in the execution environment holds every time. When an error is deterministic and the model cannot observe it, fix it below the model.

## The agent loop

**What.** This is the [ReAct](https://arxiv.org/abs/2210.03629) pattern of alternating reasoning and tool calls, with computation delegated to code in the spirit of [Program-of-Thoughts](https://arxiv.org/abs/2211.12588) and [PAL](https://arxiv.org/abs/2211.10435). Gemma thinks, reading every previous step. It emits a tool call. The harness runs it and appends the result as JSON, capped at 6k or 12k characters. Repeat until `submit_answer`, whose output is checked and sent to the vote.

The guards are explicit: at most 24 steps and 15 minutes per question; if the model produces no tool call or repeats itself, it gets a nudge; any failure ends in an abstention worth 0 rather than a guess worth −1.

![Bar chart of tool call shares with execute_python above half and check_data_coverage never called](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-6.webp)

The team logged 2,808 tool calls over 310 train questions, about 9.1 per question.

| Tool | Share of calls | Failed |
| --- | --- | --- |
| `execute_python` | 54.7% | 14% |
| `inspect_table` | 11.6% | not shown |
| `get_business_context` | 11.0% | not shown |
| `submit_answer` | 11.0% | 1% |
| `resolve_time_range` | 4.1% | not shown |
| `search_values` | 3.2% | 7% |
| `get_rules` | 3.2% | not shown |
| `list_tables` | 1.1% | 23% |
| `check_data_coverage` | never called | not shown |

Derived: 54.7% of 2,808 is about 1,536 Python runs, roughly five per question, of which 14% failing is about 215 errors.

Three observations. First, questions that ended right used 8.8 calls on average, wrong ones 10.5 and abstentions 18, so a long trajectory is a warning sign. Second, questions that hit at least one Python error were right 80.5% of the time against 92.1% without. Retrying helps, but it does not fully recover. Some of that gap is probably because hard questions produce both more errors and more wrong answers, so I would not read it as purely causal. Third, `check_data_coverage` was never called. The poster states the fact and draws no conclusion. My hypothesis is that a tool the model never calls is a tool whose job should move into another tool's output, for example as a date-coverage line in the business context.

### One real trace

The poster walks through a `biz_105` question: *"tỉ lệ huỷ đơn tháng 6/2025 là nhiêu %"* (what percent of June 2025 orders were cancelled?). It took 9 tool calls and 152 seconds and was correct.

![Filmstrip of six steps from reading the shop to submitting 2.08 percent](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-7.webp)

It read the business context and chose the order-level view; fetched rule 1.9, which defines the rate as cancelled over all orders; resolved June 2025 to 06-01 through 06-30; inspected the view to confirm one row per order; ran Python four times (one errored) to get 103 cancelled of 4,944; and submitted 2.08%, the gold answer. ${103 / 4944 = 2.083\%}$, so the rounding checks out.

The poster does not say which of the four Python runs failed, so the position of the error in the filmstrip is illustrative.

Every one of the harness features shows up in this small question. Without the order view, the model would divide over line items. Without the rule, it has to guess whether returned orders count in the denominator. Without the time tool, it may repeat the midnight bug.

## Multi-pass voting

**What.** Each question is run twice with independent seeds. If the two answers agree, submit. If they disagree, run a third pass, and submit only if two of the three agree. Otherwise abstain.

**Why.** Under a −1 penalty you need a confidence signal, and a model's own stated confidence is not a dependable one (there is work showing models [can estimate their own correctness](https://arxiv.org/abs/2207.05221) to a degree, but it needs probabilities and calibration). Agreement between independent runs is free of that machinery. This is [self-consistency](https://arxiv.org/abs/2203.11171) with an abstain option.

![Held-out questions split by whether two passes agree, with accuracy marked for each branch](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-10.webp)

The team reports, on held-out train questions (175 for passes 1 and 2, 308 for pass 3):

| Situation | Share of questions | Accuracy |
| --- | --- | --- |
| Passes 1 and 2 agree | 89.7% | 96.6% |
| Passes 1 and 2 disagree, so pass 3 runs | 10.3% | 82–90% (printed in the pass 3 box) |
| Contradicted answers | not shown | 41% |

The poster does not say precisely which population the 82–90% covers. A small arithmetic note as well: 89.7% of 175 is 157 questions, and 152 of 157 would print as 96.8%, 151 as 96.2%. So the 96.6% probably uses a somewhat smaller denominator, for example leaving out agreed abstentions. The poster does not say.

Here is the whole decision rule in runnable form, with a four-question toy that exercises all three outcomes:

```python
from collections import Counter

def decide(run, question):
    """2 passes; a blind 3rd only on disagreement; abstain (None) without a majority."""
    votes = [run(question, seed=0), run(question, seed=1)]
    if votes[0] is not None and votes[0] == votes[1]:
        return votes[0], 2
    votes.append(run(question, seed=2))      # sees only the question, never votes[:2]
    top = Counter(v for v in votes if v is not None).most_common(1)
    ans, n = top[0] if top else (None, 0)
    return (ans if n >= 2 else None), 3

def pa(preds, gold):
    return sum(0 if p is None else (1 if p == g else -1) for p, g in zip(preds, gold)) / len(gold)

table = {"q1": ["7", "7", "7"], "q2": ["7", "9", "7"], "q3": ["4", "5", "6"], "q4": ["1", "1", "1"]}
gold  = {"q1": "7", "q2": "7", "q3": "5", "q4": "2"}
run = lambda q, seed: table[q][seed]
out = {q: decide(run, q) for q in table}
print(out)
print("vote PA", pa([out[q][0] for q in table], [gold[q] for q in table]))
print("single-pass PA", pa([table[q][0] for q in table], [gold[q] for q in table]))
```

```
{'q1': ('7', 2), 'q2': ('7', 3), 'q3': (None, 3), 'q4': ('1', 2)}
vote PA 0.25
single-pass PA 0.0
```

Question `q4` is the one to stare at: two passes agree on a wrong answer and the vote happily submits it. Voting removes noise. It cannot remove a mistake the model makes consistently.

### Why the third pass is blind

The team tried the obvious alternative, an arbiter that reads both conflicting answers and picks. It scored 0.850 public against 0.868 for a blind third run. Their explanation is that the arbiter tends to follow one side.

**Assessment.** I agree with the mechanism: once an arbiter reads two candidate answers it is no longer an independent sample, and it is anchored on their reasoning. The measured difference is 0.018, or 18 net points on 1,000 questions, from single submissions, so I would treat the direction as suggestive.

### How much agreement is worth, and how independent the passes are

All three Gemma passes agree on 150 of 175 held-out questions and are then 97.3% right, which is 146 questions. Derived: in 83.4% of all questions, all three passes were right. Suppose a single pass with the format fix (PA 0.819) had answered everything; its accuracy would be ${(1 + 0.819) / 2 = 0.91}$. Three independent passes would all be right with probability ${0.91^3 = 0.75}$. The observed 0.834 is well above that, so correctness is strongly correlated across seeds: most questions are easy for every pass, and difficulty concentrates in a small remainder. That assumption of full coverage is mine, so read the 0.75 as an illustration.

The practical meaning is that extra passes only help on the remainder, which is why spending the third pass only on disagreements is a good use of the clock.

**What it bought.** Voting took the public score from 0.803 to 0.868, a gain of 0.065. On held-out train the step was smaller, from 0.819 to 0.840 (+0.021). The two numbers come from different question sets, and the poster does not explain the gap. My hypothesis is that the unseen public shops produce more disagreement, so abstention has more wrong answers to remove.

## Runtime, settings and reproducibility

The final image (v6) runs temperature 1.0, top-p 0.95, top-k 64, thinking enabled and at most 24 steps, with 24 questions in parallel, finishing in 345 of the 360 available minutes.

Derived: with 500 questions, two passes each and a third on 10.3% of them, that is about 1,051 agent runs. If all 24 slots stayed busy for 345 minutes, each run could average up to about 472 seconds. The real trace above took 152 seconds. The run leaves only a 15-minute margin, so throughput was clearly a design constraint.

Sampling at temperature 1.0 sounds at odds with the organizers' reproducibility check. The team reports that re-running the organizers' command gave 24 of 24 identical answers. The poster says the passes use independent seeds but does not say how determinism is obtained; fixed seeds are the natural way.

## Which model, and what fine-tuning changed

The poster's model experiments are measured in PA on held-out train questions. The Qwen3-14B rows use 238 questions; all others use the same 175. Rows across those two groups are not directly comparable.

| Base | Configuration | PA | Step |
| --- | --- | --- | --- |
| Qwen3-14B | base | −0.420 | |
| Qwen3-14B | plus SFT on traces from a 27B teacher | 0.122 | +0.542 |
| Qwen3.5-9B | base, rules fetched by tool | 0.448 | |
| Qwen3.5-9B | plus full rulebook in the prompt | 0.608 | +0.160 |
| Qwen3.5-9B | plus statuses mapped to 4 rulebook labels | 0.665 | +0.057 |
| Gemma-4-12B-it | base | 0.777 | |
| Gemma-4-12B-it | plus answer-format fix | 0.819 | +0.042 |
| Gemma-4-12B-it | plus 3 passes, majority vote | 0.840 | +0.021 |
| Gemma-4-12B-it | or plus RFT (self-training) | 0.823 | no gain |

The poster does not describe what the answer-format fix changed.

### SFT: a week of work, mostly buying silence

**What.** Supervised fine-tuning (SFT) here means training the small model to imitate full solution traces produced by a larger 27B teacher. The teacher is too big to submit, but it can write training data offline.

**What it bought.** On the same 238 held-out questions, accuracy when answering went from 25.7% to 58.8%, and PA from −0.420 to 0.122.

Those two ratios per model are enough to recover the hidden coverage. With coverage $c$ and accuracy when answering $a$, ${PA = c(2a - 1)}$. Solving gives about 86% coverage before and 69% after.

![Stacked bars of right, wrong and blank counts before and after fine-tuning on the same 238 questions](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-9.webp)

| Derived counts (of 238) | Right | Wrong | Blank |
| --- | --- | --- | --- |
| Qwen3-14B base | 53 | 153 | 32 |
| Qwen3-14B after SFT | 97 | 68 | 73 |

The poster's summary is that SFT "taught the model when to stay silent, not new data layouts". The derived table adds nuance: right answers also rose, from 53 to 97, so it was not only silence. But wrong answers fell by 85 while blanks grew by 41, and on the public test, with shops the model had not seen, the SFT system never passed 0.253. Every change to a tool also meant retraining, because the training traces encode the old tool behavior.

Two SFT versions on the public chart carry a second lesson. Version 2 had a **lower** evaluation loss than version 1 and a worse public score, −0.184 against −0.016. Imitation loss measures how well you predict the teacher's tokens. It does not measure whether the final number is right. Select checkpoints by the task metric.

The same phase includes two voting experiments on the fine-tuned student: a 3-sample vote scored 0.175, and answering only when all 3 agree scored 0.188. Agreement-based abstention helps a weak model very little when its errors are consistent.

### A stronger base beat the fine-tune on the first try

Unmodified Gemma-4-12B-it scored 0.560 on its first public submission, more than double the best SFT result of 0.253.

**Assessment.** This is the most important planning lesson. Under a parameter cap, run every plausible base model through your harness before you commit a week to fine-tuning one of them. The comparison here is not perfectly controlled (the harness was also evolving), but a 0.307 gap is too large to be explained by that alone.

### Putting the whole rulebook in the prompt

On Qwen3.5-9B, moving from fetching rules through a tool to including the full rulebook in the prompt added 0.160. A related bug appears in the tool table below: `get_rules` originally returned at most 14 rules, and 55.7% of calls lost some. The teacher was 94.4% right when it received all rules against 83.0% otherwise.

The general point: retrieval that truncates is worse than no retrieval, because the model cannot know what it did not receive. When the whole document fits in context, put it in context.

### RFT: training on your own correct answers

**What.** Rejection sampling fine-tuning (RFT) has the model attempt many questions, keeps only the attempts that reach the correct answer, and trains on those. The idea is established in [math reasoning](https://arxiv.org/abs/2308.01825).

**What it bought.** Nothing measurable: 0.823 against 0.819 after the format fix, a difference of 0.004 with p = 0.9.

**Why it failed, per the team.** Once a model is around 90% right on train, the remaining errors involve concepts the train set never shows: vouchers, instalments, short names. Self-generated correct solutions cannot contain what the model never gets right.

**Assessment.** That explanation is consistent with how RFT works: it sharpens behavior the model already has. Synthetic shops that exhibit vouchers and instalments might have helped, but the poster reports no such experiment, and it would be a guess about an untested idea.

## Every other harness change, kept and dropped

The poster's third table is what an honest ablation log looks like, including the failures.

| Change | Evidence the team reports | Kept |
| --- | --- | --- |
| `get_rules` returns up to 90 rules (was 14) | 55.7% of calls lost rules; teacher 94.4% right with all rules vs 83.0% | yes |
| Order statuses mapped to 4 rulebook labels | 8 of 8 affected questions match gold; train PA 0.608 to 0.665 | yes |
| Data-tool output limit 6k to 12k characters | 52% of `get_business_context` calls had been cut | yes |
| Repair tool calls broken by negative numbers | 10 of 2,000 question-runs lost their answer; +6 public answers | yes |
| Time parser v2 (short month spellings) | Rejections 39% to 0, no score change | yes |
| Working notes v7, proposed by an auditing agent | 308 train questions: 281 to 267 right | no |
| Warn when a join repeats rows | Join-repeated answers were wrong only 4.2% of the time | no |
| Fill continuation rows of the debt ledger | Public 0.879 to 0.875 | no |

Four of these deserve a sentence each.

**Output truncation** is the quiet one. More than half of the business-context calls, the first thing the agent reads, were being cut off. Log how often each tool's output hits its cap.

**The time parser** is a useful negative result. Fixing it removed every rejection and changed no score, because the model was already filtering dates correctly in 514 of 530 calls (97.0%). A high error rate in a component matters only if the agent cannot route around it.

**Working notes v7** is a warning about automated prompt editing. An agent audited the system and proposed new notes. One vague sentence turned 9 list answers into tables, and the net result on 308 questions was 14 fewer right answers (91.2% down to 86.7%). Every prompt change needs the same regression run as a code change.

**The join warning** was dropped because the condition it flagged was rarely wrong. A warning that mostly fires on correct work pushes the model to second-guess itself.

## The public trajectory

![Public scores of selected submissions grouped by phase, from negative values under fine-tuning to 0.879 after voting](/imgs/blogs/zalo-ai-challenge-2026-datamate-ducntm-solution-8.webp)

The poster groups selected public submissions into four phases in November 2026.

| Dates | Phase | Submissions (public PA) |
| --- | --- | --- |
| 07–11/11 | Fine-tuned Qwen3-14B | SFT v1 −0.016, SFT v2 −0.184, 3-sample vote 0.175, only 3/3 agree 0.188, data fixes 0.253 |
| 12/11 | New base | Gemma unmodified 0.560 |
| 13–15/11 | Harness fixes | date fix 0.596, 2-pass vote 0.638, harness review 0.671, structure layer 0.803 |
| 16/11 | Voting | pass 3 sees both 0.850, pass 3 blind 0.868, final v6 0.879 |

The whole harness phase and voting phase took four days. The 2-pass vote at 0.638 means "answer only when both agree", an early form of the final rule.

## Public 0.879, private 0.442

The final image scored 0.879 public. The derived private score is 0.442, a drop of 0.437. The poster reports public and held-out results only, so it does not discuss this.

What can be compared: Fuho's writeup reports 0.598 on the same private test, a margin of 0.156 over 2nd place. Fuho used a 9B model (Ornith-1.5-9B, unmodified, plus a small self-trained speculative drafter), up to eight attempts per question, and a stricter rule that answers only when the leading answer has at least two votes and leads every rival by two. See the [Fuho deep-dive](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-fuho-solution). Public or development scores from the two teams are not strictly comparable, so I do not line them up.

**My hypotheses for the drop**, none of which the poster tests:

- **New shops.** Private test 2 has 17 businesses. Repair rules and structure detection are fitted to layouts already seen.
- **Public-driven design.** The structure layer was motivated by a property of the public shops (repeated order totals). Iterating on 14 public shops over several submissions is a mild form of fitting to them.
- **Vote threshold.** Two agreeing passes out of two is a low bar when errors are correlated, as the arithmetic above suggests.

I cannot rank these without the private per-question results. It is also possible that everyone dropped sharply because the final set was harder; the winner's public development figures and private score differ too, though they are measured on different setups.

## What I would take from this solution

The poster's four conclusions are: the harness matters more than training under a 15B cap; making the data's structure explicit is high-value; errors the model cannot see should be fixed where it cannot see them; and independent passes plus abstention turn sampling noise into a confidence signal. I endorse all four, with the qualification that the second is the largest jump only within the harness phase.

| Technique | Reported gain | Transfer to your project |
| --- | --- | --- |
| Data layer | Part of 0.188 to 0.253 (old model) | High for any hand-kept data |
| Stronger base model | +0.307 public | Test this first |
| Date fix | 0.560 to 0.596 public | High; cheap |
| Structure layer plus notes v5 | +0.132 public | High for transactional data |
| Sandbox date semantics | 18 train answers fixed | High wherever pandas meets timestamps |
| 2-of-3 voting | +0.065 public, +0.021 held-out | Useful when wrong costs more than silent |
| SFT on teacher traces | −0.420 to 0.122 held-out, ≤ 0.253 public | Low while the harness is changing |
| RFT | +0.004, not significant | Low near 90% train accuracy |

### When to reach for this design, and when not to

Reach for a harness-first design when the model cap is small, the errors are mostly deterministic (parsing, grain, dates, truncation), and you can log every tool call. Reach for voting with abstention when a wrong answer is materially worse than no answer and you can afford two to three times the inference.

Be careful when the hidden data differs in kind from what you have seen. Every rule in a harness encodes something observed in the development data. The advantage of rules over weights is that you can read them, test them and fix one in an hour; the disadvantage is that they do not generalize on their own. And if all you have is one-shot inference with no penalty for wrong answers, the second and third passes buy much less.

## References

- [DUCNTM poster, in the Zalo AI Challenge 2026 poster folder](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ)
- [Znews: Zalo AI Summit 2026 and the challenge results](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html)
- [Index.vn: Zalo AI Summit 2026 results](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet)
- [Toan Doan (Fuho): Zalo AI Challenge 2026 writeup](https://toandd.com/techs/2026/12/07/zalo-ai-challenge)
- [Gemma-4-12B-it model card](https://huggingface.co/google/gemma-4-12B-it)
- [Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)
- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Gao et al., PAL: Program-aided Language Models](https://arxiv.org/abs/2211.10435)
- [Chen et al., Program of Thoughts Prompting](https://arxiv.org/abs/2211.12588)
- [Geifman and El-Yaniv, Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)
- [Kadavath et al., Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
- [Yuan et al., Scaling Relationship on Learning Mathematical Reasoning with Large Language Models](https://arxiv.org/abs/2308.01825)
