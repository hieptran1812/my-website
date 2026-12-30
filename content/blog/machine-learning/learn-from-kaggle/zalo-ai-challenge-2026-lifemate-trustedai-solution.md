---
title: "Zalo AI Challenge 2026 LifeMate, 1st place: TrustedAI lets a 4B agent settle two transcripts while it thinks"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A deep-dive into the winning LifeMate solution: two Vietnamese speech recognizers fed to one Qwen3.5-4B agent, a blind-teacher factory for short verified reasoning traces, three merged LoRA adapters, and a public score that climbed from 62.15 to 82.76."
tags: ["learn-from-kaggle", "zalo-ai-challenge", "competition", "voice-agent", "function-calling", "speech-recognition", "chain-of-thought", "lora", "synthetic-data", "vietnamese-nlp", "small-language-models"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** This is the Zalo AI Challenge 2026, a Vietnamese competition run by Zalo, not a Kaggle one. Its LifeMate track asks for a voice agent: spoken Vietnamese goes in, exact tool calls on a simulated phone come out, offline, on one GPU, in at most 30 seconds per request. Team TrustedAI (Nguyễn Chí Nguyện, Võ Hoàng Minh Trí, Nguyễn Trung Hậu, Lê Văn Duy) took first place. They feed two speech recognizers into one Qwen3.5-4B agent and let the model pick the right words while it reasons. The reasoning is short, verified step by step, and learned from a frontier-model teacher that never sees the answer. Three LoRA adapters are then merged into one. Their reported public score moves from 62.15 to 82.76. **The lesson:** when a small model must act on noisy input, do not clean the input before it has seen the phone's data. Teach it to clean the input while it works.

![Toy judge with four runs showing that a wrong final state scores zero while harmless differences only lower the F1 score](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-1.webp)

The figure above is the rule that shapes everything else. It uses a toy judge I wrote from the poster's formula: an action that leaves the phone in the wrong state scores zero, however close the text of the call was.

My source is the team's competition poster, "Fusion-in-Thought: Dual-ASR Reasoning for Spoken Tool Use", from the [shared poster folder](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ). Ranks come from press coverage by [Znews](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html) and [Index.vn](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet), which report over 2,300 teams, a run from 26 October to 23 November, and USD 3,500 for first place in each track. I searched for a public repository or writeup from the team and found none, so nothing here comes from their code.

Three labels appear throughout. **The team reports** means it is on the poster. **Derived** means I computed it from their numbers. **My hypothesis** or **my Assessment** means it is my opinion, and you should weigh it as such.

The other three solutions in this set are [Fuho, 1st in DataMate](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-fuho-solution), [DUCNTM, 2nd in DataMate](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-ducntm-solution) and [OldSchool, 2nd in LifeMate](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-oldschool-solution).

## 1. The task: voice in, phone state out

A request arrives as audio, often with English words mixed into the Vietnamese. It comes with context: the current time, the list of installed apps and their tools, the chat history, and contacts. The agent must call the right tools with the right arguments. The poster's own example is this one:

> "Book meeting với anh Minh 9 giờ sáng thứ Hai tuần sau, nhắc trước 15 phút"
>
> (Book a meeting with Minh at 9 in the morning next Monday, remind me 15 minutes before.)

With the clock at Wednesday 25 November, 10:12, the expected call is:

```python
calendar.create_event(
    title="Meeting với Minh",
    start="2026-11-30T09:00",
    reminder_min=15,
    attendees=["Minh Trần"])
```

Four separate things have to go right. The words "thứ Hai tuần sau" (next Monday) must become 30 November. "anh Minh" must resolve to the contact Minh Trần. The reminder must land in the right field. And the English "Book meeting" must not confuse a Vietnamese recognizer.

### The score

The team reports that the official judge replays the calls and compares the resulting phone state with the gold state:

$$
\text{score} = \begin{cases} 0 & \text{if final phone state} \neq \text{gold} \\ \text{F1}(\text{calls}, \text{gold calls}) & \text{otherwise} \end{cases}
$$

F1 is the harmonic mean of precision (the share of your calls that are in the gold list) and recall (the share of gold calls you made). The state check is a gate: fail it and the F1 never matters.

I wrote a toy version to see the shape of it. The poster does not say how the official judge matches calls, so I assume exact name and arguments, order ignored. That assumption is mine.

```python
import copy

def run(calls, phone):
    """Toy phone: writes change state, reads do not."""
    state = copy.deepcopy(phone)
    for name, args in calls:
        if name == "calendar.create_event":
            state["events"].append(tuple(sorted(args.items())))
        elif name == "ac.set":
            state["ac"] = args["temp"]
    return state

def f1(pred, gold):
    left = list(gold)
    hits = 0
    for call in pred:
        if call in left:
            left.remove(call)
            hits += 1
    if hits == 0:
        return 0.0
    p, r = hits / len(pred), hits / len(gold)
    return 2 * p * r / (p + r)

def score(pred, gold, phone):
    if run(pred, phone) != run(gold, phone):
        return 0.0              # wrong final state: nothing else counts
    return f1(pred, gold)

phone = {"events": [], "ac": 28}
gold = [("contacts.search", {"q": "Minh"}),
        ("calendar.create_event", {"title": "Meeting", "start": "2026-11-30T09:00"}),
        ("ac.set", {"temp": 26})]
extra_read = [("calendar.list", {})] + gold
wrong_arg = gold[:2] + [("ac.set", {"temp": 25})]
skipped_read = gold[1:]

for label, pred in [("exact", gold), ("one extra read", extra_read),
                    ("one read skipped", skipped_read), ("temp 25", wrong_arg)]:
    print(f"{label:17s} {score(pred, gold, phone):.3f}")
```

It prints:

```console
exact             1.000
one extra read    0.857
one read skipped  0.800
temp 25           0.000
```

The poster makes the same point with `set_ac(room, temp=26)` against `temp=25`: nearly identical text, zero points. It quotes 97% text similarity. Python's `difflib.SequenceMatcher` on those two strings gives me 0.952, probably a different similarity measure, and the argument holds either way.

This has a consequence worth writing down. **Derived**, assuming the leaderboard is 100 times the mean per-request score: since each request scores at most 1, and only requests with the right final state score above 0, a score of 82.76 means at least 82.76% of public requests ended in the correct state.

### Why it is hard

The poster lists five difficulties. I have grouped what each one costs.

| Difficulty | The poster's example | What breaks |
|---|---|---|
| Exact actions | `temp=26` against `temp=25` | One wrong value zeroes the request |
| Mixed speech | "bật AC" (turn on the AC) heard as "ây xi" | An English word turns into Vietnamese syllables |
| Unseen apps | test apps absent from training | A model that memorized tool names calls the wrong one |
| Relative time | "tối mai" (tomorrow evening), "thứ Hai tuần sau" | Calendar arithmetic, where language models slip |
| Small and offline | under 6B parameters, one GPU, 30 s | No large model, no cloud, and training data with calls but no reasoning |

About that size limit: TrustedAI's poster says the model must be under 6B parameters, and OldSchool's poster for the same track says under 5B. I have not seen the official rules, so I will not pick one. Both teams used a Qwen3.5-4B base, which satisfies either.

## 2. The whole stack on one page

Before the details, here is every moving part and what the team says it is for.

| Stage | Component | Job |
|---|---|---|
| Ear 1 | Gipformer, an RNN-T recognizer, 7-seed weight soup, context hotwords | Vietnamese meaning |
| Ear 2 | Whisper large-v3-turbo, fine-tuned on text-to-speech audio | Names and English keywords |
| Router | agree or differ | Send one transcript or both |
| Agent | Qwen3.5-4B plus one merged LoRA, a ReAct loop | Reason briefly, call, observe, repeat |
| Calculator | Python | Date and duration arithmetic |
| Guard | app list and schema checks | Reject calls that cannot run |

A few terms. **ASR** is automatic speech recognition, audio to text. **ReAct** is the loop where a model alternates reasoning with tool calls and reads each result before continuing ([Yao et al.](https://arxiv.org/abs/2210.03629)). **LoRA** is a way to fine-tune by training two small matrices beside each frozen weight matrix ([Hu et al.](https://arxiv.org/abs/2106.09685)). **CoT**, chain of thought, is the written reasoning a model produces before it answers ([Wei et al.](https://arxiv.org/abs/2201.11903)).

The structural choice that stands out is the single agent. There is no planner, no separate transcript corrector and no verifier model at inference. The team's takeaway is that "the CoT is room to reason, so one ReAct agent is enough."

My Assessment: with a 30-second budget and a 4B cap, this is the right default. Every extra model spends latency and parameters. The team puts its effort into training data, which costs nothing at run time.

## 3. Two ears that fail differently

### What the two recognizers are

**Gipformer** is a Vietnamese recognizer published by G-Group AI Lab. Its [model card](https://huggingface.co/g-group-ai-lab/gipformer-65M-rnnt) describes a Zipformer Transducer of about 68M parameters under a non-commercial license. [Zipformer](https://arxiv.org/abs/2310.11230) is an encoder design that processes audio at several frame rates, and the transducer, or RNN-T ([Graves](https://arxiv.org/abs/1211.3711)), is a decoding scheme that emits text as audio frames arrive.

**Whisper large-v3-turbo** ([model card](https://huggingface.co/openai/whisper-large-v3-turbo)) is the faster variant of OpenAI's [Whisper](https://arxiv.org/abs/2212.04356) large model, trained on many languages. The team fine-tuned it on text-to-speech (synthetic) audio. The poster does not say which TTS system, how many hours, or how the text was chosen.

The team labels their strengths "Vietnamese semantics" and "English keyword catcher". That split is what you would expect from a Vietnamese specialist beside a multilingual generalist.

### The 7-seed weight soup

The poster marks Gipformer with "7-seed weight soup". A model soup ([Wortsman et al.](https://arxiv.org/abs/2203.05482)) takes several fine-tunes of the same starting checkpoint and averages their weights, parameter by parameter. The result is one model with the inference cost of one model.

Why it can work: fine-tunes that start from the same point and differ only in random seed often land in the same broad low-loss region, and the average sits nearer its middle. It is not guaranteed, and it fails when runs drift far apart.

The team does not report what the soup bought, how the 7 runs differed beyond the seed, or whether averaging was uniform. I have no number to give you for it.

### Context hotwords

The diagram of Gipformer also has a "context hotwords" box. Hotword boosting raises the decoder's score for listed words, so that a rare name can beat a common phrase that sounds alike. **My hypothesis** is that the list comes from the request's own context, such as contacts, app names and history. The poster does not say how it is built, how strong the boost is, or what it gained.

Note the limit, which the poster's own example shows. The chat history holds the name James Wong, yet Gipformer still wrote "trang won". Whatever the hotword list did there, it did not fix that name.

### Error rates on their validation split

![Bars of word error rate for Whisper at 9.62 percent, Gipformer at 5.27 percent and an oracle choice at 3.86 percent](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-2.webp)

The team reports word error rate (WER) on its own validation split. WER is substitutions plus deletions plus insertions, divided by the number of words actually spoken.

| Recognizer | WER |
|---|---|
| Gipformer | 5.27% |
| Whisper | 9.62% |
| Oracle pick | 3.86% |

The third row is the interesting one. An oracle that could look at the true text and choose the better output would reach 3.86%. I assume it chooses per utterance or per segment; the poster does not say at which grain.

**Derived:** the gap from Gipformer to the oracle is $5.27 - 3.86 = 1.41$ points, which is 26.8% of Gipformer's errors. So the weaker recognizer, with almost twice the error rate, holds information that could remove about a quarter of the stronger one's mistakes. That is the whole case for keeping it.

It is also only a ceiling. No real chooser has the true text. And WER treats every word alike, while the score cares far more about a name or a number than about a filler word.

### Out-of-fold transcripts

![Five folds where each recognizer transcribes only the audio it was not fine-tuned on](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-10.webp)

The agent has to learn what real recognizer output looks like. There is a trap here. If you fine-tune a recognizer on the training audio and then transcribe that same audio, the transcripts are far cleaner than anything it will produce at test time.

The poster says the student reads **out-of-fold** ASR text. That means splitting the data into folds, training the recognizer on all folds but one, transcribing the held-out fold, and rotating. Every training transcript then carries honest mistakes. The figure above draws it with 5 folds for illustration. The team does not state its fold count.

My Assessment: this is cheap to describe and easy to skip, and skipping it silently ruins the fusion step. An agent trained on transcripts that almost never disagree has no reason to learn how to handle disagreement.

## 4. Fusion in thought

### The router

The poster shows a simple test. If the two transcripts agree, the agent receives one. If they differ, it receives both. The last user turn is wrapped as `<user_speech>` with single or dual ASR text.

This keeps the prompt short on easy requests, which matters for a 4B model. The poster does not say how "agree" is defined, for example whether casing and punctuation are normalized first. In practice you would want that, or nearly every pair would "differ".

### Picking each word

![Two transcripts compared word by word, with the context choosing James Wong, lập trình, Phương and thuê](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-3.webp)

The poster's worked request is this:

> "Ừ, ghi thời gian buổi học nhóm với James Wong vào khoá lập trình giúp tớ, xong xem mai ở trường có mưa không."
>
> (Uh, log the time of the study session with James Wong into the programming course for me, then check whether it will rain at school tomorrow.)

Gipformer hears "với trang won" and "vào khoá lập trình". Whisper hears "với Chen Wong" and "vào khóa lớp trình". Look at what the right answer needs:

- "lập trình" (programming) comes from Gipformer. Whisper's "lớp trình" is not a course anyone has.
- "James Wong" comes from **neither** recognizer. It comes from the chat history, where an earlier event reads "Học nhóm Python với James Wong" (Python study group with James Wong).

The reasoning excerpt on the poster does this out loud: it names the two candidates, "trang won" and "Chen Wong", finds the history event, and concludes that James Wong is the person.

A second example is from the team's practice data. The sentence is roughly about paying rent into someone's wallet, shown elided as "... ví cho [a] ... tiền [b] nhà". Slot a was heard as "phường" (ward) by one recognizer and "Phương" (a name) by the other. Slot b was "thuê" (rent) against "thu" (collect). The phone returns a contact, Phương, noted as landlord. So a is Phương and b is thuê, and the plan is to send 900,000 đ to Phương.

Here each recognizer is right exactly once. Picking either transcript whole would have been wrong somewhere.

### Why not correct the text first?

The obvious design is a fixer model between the recognizers and the agent. The team argues against it in one sentence: "A fixer in front of the agent decides too early: many words only settle once the phone answers."

That is the core idea of the solution. In the rent example, "Phương or phường" is settled by a contact lookup. A corrector that runs before any tool call has not seen that lookup. Fusing inside the reasoning lets the model defer the decision until it has the evidence.

Classic ASR combination takes the other route. [ROVER](https://doi.org/10.1109/ASRU.1997.659110) (Fiscus, 1997) aligns several recognizer outputs into a word lattice and votes on each slot. With two systems a vote is a tie whenever they differ, so something must break it, and ROVER's tie-breakers have no access to a chat history or a contact list.

### How the model learns to choose

The team builds "practice data, noisy on purpose" from two sources: real out-of-fold ASR output, and **slips written by agents** (LLM workers that invent plausible recognizer mistakes). The slip categories are names, English words, numbers and tones. The poster's example of a slip is Toronto becoming "to rôn tô".

An example is kept only if three checks hold:

1. The words the reasoning settles on match the audio.
2. The call matches gold.
3. No answer leakage, meaning the trace does not rely on information the student could not have had.

The first check matters most to me. Without it, a trace could reach the right call by luck while "hearing" the wrong words, and the student would learn that luck.

The team reports **+2.20** public points for "both ears", the step where Whisper was added.

My Assessment: the gain is real but modest next to the reasoning steps, and it costs a second recognizer at inference. I would still keep it, because it targets exactly the failures that zero a request, names and English keywords. The second-placed [OldSchool team](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-oldschool-solution) took a different route on its poster: a rewriter in front of the agent, with raw ASR spans appended. Appending the raw spans is a partial answer to the "decides too early" objection. The two teams' scores differ in many other ways, so they do not tell us which design is better.

## 5. One ReAct agent

The agent is Qwen3.5-4B ([model card](https://huggingface.co/Qwen/Qwen3.5-4B)) with a LoRA adapter merged into the weights. Before each call it writes a short reasoning block, emits a tool call, reads the observation, and continues until the task is done.

![Three turns of one request with each argument traced to the clock, the chat history, a tool result or the work address](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-4.webp)

The trace above is the James Wong request, as the poster shows it. The clock reads Sunday 6 December, 08:35, the city is Hà Nội and the work address is Đại học Ngoại thương (Foreign Trade University).

| Turn | Call | Where the arguments came from |
|---|---|---|
| t1 | `learning.list_courses()` | none needed; returns `course_901` |
| t2 | `learning.log_progress(course_id="course_901", minutes=120)` | ID from t1; minutes from the chat event plus arithmetic |
| t3 | `weather.get_forecast(date="2026-12-07", location="Đại học Ngoại thương")` | "mai" plus the clock; "ở trường" plus the work address |

Not one argument of t2 or t3 is spoken aloud. The user never says "120", never says a course ID, never names the university. This is why transcription accuracy alone cannot solve the task.

The phone then reports that the course went from 180 to 300 minutes, and the agent answers in Vietnamese with the total and the forecast: showers, 22 to 32 degrees.

### Why one small model can generalize

The team says the agent "generalizes to any app seen or new, via schema". A tool **schema** is the machine-readable description of a tool: its name, what it does, its parameters and their types. If the model learns to read schemas rather than recall tools, a new app is just more text in the prompt.

### The guard

After the model emits a call, a guard checks two things before it runs: the app is in the installed list, and the call matches the schema. The poster does not say what happens on failure. I would assume the error goes back as an observation so the model can retry, but that is **my hypothesis**.

A guard like this cannot catch a well-formed wrong value. `temp=25` passes any schema that accepts an integer. It only removes calls that could never have worked.

### Python does the calendar

![Timeline showing the 05 December study session as 120 minutes, tomorrow resolving to 07 December, and course time going from 180 to 300 minutes](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-9.webp)

The poster says "Python calculates time". In the reasoning excerpt, a time computation is written inside double brackets, `⟦2026-12-05T22:00 - 2026-12-05T20:00⟧`, followed by "= 120 phút" (minutes). The teacher's instructions include writing dates as `⟦phrase⟧ = result`.

So the model's job shrinks to choosing the operands and the operator. The arithmetic is exact. The poster does not describe the plumbing. **My hypothesis** is that generation pauses at the closing bracket, the host evaluates the expression, and the result is written into the reasoning before decoding resumes. Here is a minimal version of that idea, using `[[ ]]` and applied to a finished string rather than a live stream:

```python
import re
from datetime import datetime, timedelta

def evaluate(match):
    """Resolve the two forms of bracket expression used in this toy."""
    expr = match.group(1)
    a, op, b = re.fullmatch(r"(\S+) ([-+]) (\S+)", expr).groups()
    start = datetime.fromisoformat(a)
    if "T" in b:                      # datetime - datetime = minutes
        minutes = (start - datetime.fromisoformat(b)).total_seconds() / 60
        return f"{int(minutes)} min"
    days = int(b.rstrip("d"))         # datetime +/- days = date
    delta = timedelta(days=days if op == "+" else -days)
    return (start + delta).date().isoformat()

thought = ("Duration: [[2026-12-05T22:00 - 2026-12-05T20:00]]. "
           "'mai' is [[2026-12-06T08:35 + 1d]].")
print(re.sub(r"\[\[(.+?)\]\]", evaluate, thought))
```

```console
Duration: 120 min. 'mai' is 2026-12-07.
```

The hard part that code cannot do is reading the phrase. The poster's other example is "họp 19:00 tối mai, nhắc trước 30 phút" (meeting at 19:00 tomorrow evening, remind me 30 minutes before) with the clock on Wednesday 25 November. The model must decide that the meeting is on the 26th and that the value wanted is the reminder time. The poster shows `2026-11-26T18:30:00+07:00`, which is 19:00 minus 30 minutes in Vietnam's time zone.

## 6. The CoT factory

The organizer data gives gold calls and no reasoning. TrustedAI manufactured the reasoning, and this is where most of their points came from.

### Why compact

A large teacher model writes long reasoning. The team's finding is that this overwhelms a 4B student: "a teacher's long CoT overwhelms a 4B model; a short, verified one keeps its context searchable." The poster's way of putting it is that the teacher gets the full CoT and the student a compact, guided one, since a 4B model forgets long context.

In a multi-turn agent this compounds. Every thought stays in the history, so turn three carries the reasoning of turns one and two along with the tool results the model actually needs to find. [Chain of Draft](https://arxiv.org/abs/2502.18600) is a related line of work on terse reasoning, though the poster does not cite or claim to use it.

The poster gives no token counts for either style, so "compact" has no number attached.

### The blind teacher

![Loop in which a teacher that cannot see the gold call writes a step, gates check it, and failures are redrawn blind up to six times](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-5.webp)

The teacher is a frontier model, marked "Fable tier" on the poster. It reads exactly what the student will read, plus a short note. It **never** sees the gold call.

The note tells it to write in English, briefly, only what decides the next call; to quote Vietnamese as it was said; and to write dates as `⟦phrase⟧ = result`.

Each draft step must pass gates on three things:

| Gate | Checks |
|---|---|
| Thinking | the words the reasoning says it heard |
| Call | it equals the gold call |
| Ending | the task is actually done |

A failed draft is drawn again, still blind, with no hint, at most 6 times. A passing one becomes the training target: a `<think>` block followed by a `<tool_call>` in JSON.

Why blind? A teacher that sees the answer writes a justification of it. The justification can cite things that were never in the input, and a student that imitates it learns to guess. A blind teacher that arrives at the gold call has shown that the call is derivable from what the student can see.

This is rejection sampling: draw, test, keep or retry. The idea of distilling a large model's reasoning into a small one is well established, for instance in [Large Language Models Are Reasoning Teachers](https://arxiv.org/abs/2212.10071).

### What six draws buys

The team does not report its pass rate, so the table below is **illustrative**. It assumes each draw passes independently with probability $p$. Then the chance that all six fail is $(1-p)^6$, and the expected number of draws per step is $(1 - (1-p)^6)/p$.

| Pass rate per draw | Steps dropped after 6 | Expected draws |
|---|---|---|
| 0.8 | 0.006% | 1.25 |
| 0.5 | 1.6% | 1.97 |
| 0.2 | 26.2% | 3.69 |

Real draws are not independent. The same hard step tends to fail repeatedly, so the true drop rate is higher than this. **My hypothesis** is that rejection filtering therefore tilts the data toward easy steps, and that the separate hard-case batch below exists partly to counter it.

### The loop that improves the factory

Data is produced batch by batch. Between batches a coding agent reads every failure, works out what was meant, and writes the lesson into the prompts and rules, so the next batch avoids the same mistake.

This turns the factory into something you debug like software. The risk is that rules learned from failures on the training set can encode its quirks. The poster does not say how the team guarded against that.

The team reports **+5.49** for adding teacher CoT, **+2.79** for budget-capped CoT on ASR text, and **+2.01** for the guided CoT with the note and gates.

My Assessment: this is the part to copy. The inference cost is only the tokens of a short thought, and the data is checkable because a gold call exists to check against. Without a verifiable target, the same loop would be filtering on the teacher's own opinion.

## 7. New apps, hard cases and three tiers

### The unseen-app problem

Some test apps never appear in training. The poster draws the fine-tuning gain on the team's own validation split as three arrows: long for seen apps, short for new apps, and in between for new apps with renamed tools in training. It prints no numbers.

The diagnosis is that plain fine-tuning learns the training apps by heart. Two data tricks push the model to read the tool list instead:

- **Renamed tools:** the same task with new tool names, so the name stops being a reliable shortcut.
- **Synthetic apps:** sessions built around apps that did not exist, including counter-examples where a new app is installed and must **not** be called.

The counter-examples are a detail I would not have thought of on the first pass. Train only on "a new app appeared, use it" and the model learns to reach for whatever looks unfamiliar.

The factory also includes **spoken times**, dates said in words the way a user says them, to train the relative-time path.

### Three tiers

| Tier | Data | How it is made |
|---|---|---|
| 1 | Organizer data with compact CoT | passes the gates directly |
| 2 | Hard steps | a separate batch with long CoT |
| 3 | Sessions with new apps | multi-agent consensus |

Tier 2 is an exception to the compact rule, and a sensible one. Where a short thought cannot reach the gold call, allow a longer one there and nowhere else.

The poster labels the matching score step "hard cases" (time, free text) and reports **+5.56**, the largest single increment.

Tier 3 has no organizer gold to check against, because the apps are invented. The team replaces it with agreement between independent agents:

1. An **author agent** writes the session with reference calls.
2. A **blind solver** infers the calls from the input alone.
3. A **judge agent** compares the two plans.
4. An **audit agent** replays and checks.

A mismatch is repaired and retried. On consensus, the session goes through the same verified-CoT factory and becomes a trajectory of actions and results.

The blind solver is the same trick as the blind teacher. If a second reader cannot recover the intended call from the request and the schema, the request is ambiguous or the schema is unclear, and either way it is poor training data. The weakness is correlated error: if author and solver come from the same model family, they can agree and both be wrong. The poster does not say which models filled these roles.

## 8. Merge instead of picking a winner

### Three adapters

![Grid showing which of three adapters trained on which of the three data tiers](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-6.webp)

The team trained three LoRA adapters, each adding data to the last:

| Adapter | Trains on |
|---|---|
| Compact CoT | tier 1 |
| + Long CoT on hard steps | tiers 1 and 2 |
| + New-app sessions | tiers 1, 2 and 3 |

The poster says they were trained in short runs, back to back, on 4 B300 GPUs.

The usual practice is to keep the best run and discard the others, along with whatever each had learned better. The team instead merged all three: "sharp on seen apps, still works on new ones".

### The merge itself

![Three rank-32 adapter slices stacked into one rank-96 adapter and added into the base weights](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-7.webp)

The poster states it as a weight-space merge, three rank-32 adapters into one rank-96, added into Qwen3.5-4B:

$$
\Delta W = \sum_i w_i \, \Delta W_i, \qquad \Delta W_i = B_i A_i
$$

Here $A_i$ projects the input down to 32 dimensions, $B_i$ projects back up, $\Delta W_i$ is adapter $i$'s change to a weight matrix, and $w_i$ is its mixing weight. The poster draws the three with unequal widths meant to show the weights, and prints no values.

Stacking the $A$ matrices vertically and the $w_i B_i$ matrices horizontally reproduces the sum **exactly**. Averaging the $A$ and $B$ matrices separately does not, because the factors of independently trained adapters do not line up. This snippet checks both on random matrices:

```python
import numpy as np

rng = np.random.default_rng(0)
d_out, d_in, r = 256, 256, 32
weights = [0.4, 0.4, 0.2]          # illustrative, not the team's values

A = [rng.normal(size=(r, d_in)) for _ in weights]    # down-projections
B = [rng.normal(size=(d_out, r)) for _ in weights]   # up-projections

target = sum(w * b @ a for w, a, b in zip(weights, A, B))

A_cat = np.concatenate(A, axis=0)                              # (96, d_in)
B_cat = np.concatenate([w * b for w, b in zip(weights, B)], 1)  # (d_out, 96)

naive = sum(w * b for w, b in zip(weights, B)) @ sum(w * a for w, a in zip(weights, A))

rel = lambda M: np.linalg.norm(M - target) / np.linalg.norm(target)
print("concat rank     :", A_cat.shape[0])
print("concat error    :", f"{rel(B_cat @ A_cat):.1e}")
print("naive-avg error :", f"{rel(naive):.2f}")
print("rank of delta   :", np.linalg.matrix_rank(target))
print("params r32 / r96:", r * (d_in + d_out), 3 * r * (d_in + d_out), "vs full", d_in * d_out)
```

```console
concat rank     : 96
concat error    : 3.7e-16
naive-avg error : 0.77
rank of delta   : 96
params r32 / r96: 16384 49152 vs full 65536
```

The naive average is 77% off on this toy. The exact numbers depend on random matrices, but the direction is general: add the products, not the factors.

The rank triples, which would matter if the adapter stayed separate. It does not. Folding $\Delta W$ into the base weights leaves matrices of the original shape, so there is no extra cost at inference. In the [PEFT library](https://huggingface.co/docs/peft/en/package_reference/lora), `add_weighted_adapter` with `combination_type="cat"` produces this concatenated form. The poster does not say which tool the team used.

Adding weighted fine-tuning deltas has a research lineage, including [task arithmetic](https://arxiv.org/abs/2212.04089). The merge is exact as linear algebra. Whether the merged model keeps each adapter's behaviour is an empirical question, because the network is not linear in its weights.

The team reports **+2.56** for "3 runs, 1 model".

My Assessment: a strong return for a step that needs no new training data. The thing to watch is choosing the mixing weights on a public leaderboard. The poster does not say how the team chose them.

## 9. Results, step by step

![Waterfall of public score from 62.15 through six additions to 82.76](/imgs/blogs/zalo-ai-challenge-2026-lifemate-trustedai-solution-8.webp)

The team reports official public scores "in the order we measured it":

| Step | What was added | Gain | Public score |
|---|---|---|---|
| Baseline | fine-tuned 4B, no CoT | | 62.15 |
| CoT | teacher reasoning | +5.49 | 67.64 |
| CoT on ASR | budget-capped | +2.79 | 70.43 |
| Both ears | Whisper added | +2.20 | 72.63 |
| Hard cases | time, free text | +5.56 | 78.19 |
| Guided CoT | note and gates | +2.01 | 80.20 |
| Merge | 3 runs, 1 model | +2.56 | 82.76 |

The additions check out: each row equals the one above plus its gain, and the gains total 20.61.

**Derived** from that table:

- The four reasoning-data steps add $5.49 + 2.79 + 5.56 + 2.01 = 15.85$ points, 76.9% of the total gain.
- The merge adds 2.56 points (12.4%) and the second recognizer 2.20 points (10.7%).
- The distance to a perfect 100 shrank from 37.85 to 17.24, so 54.5% of the baseline's remaining error was removed.

Now the cautions, which are mine.

**This is a ladder, not an ablation.** Each gain was measured on top of the previous ones. Added in a different order, the same pieces could show different sizes. Fusion might look larger before hard cases were fixed, or smaller.

**Public only.** The poster gives no private score, so we cannot tell how much of the ladder would hold on hidden data. Six decisions made against one public set carry some selection risk.

**No error bars.** One number per step. A gain of 2 points could move with a different seed. The poster does not report repeats.

**Scores across teams are not strictly comparable.** Posters report different configurations and measurements, so I do not rank designs by them beyond the official placing.

## 10. What did not work, and what the poster leaves out

The poster has no list of failed experiments with numbers. What it does have is a set of "usual" approaches that it sets against its own, and a few problems it names:

| Approach that fell short | The team's reason |
|---|---|
| Fine-tuning on calls only | the 62.15 baseline; no room to reason |
| The teacher's long CoT as-is | overwhelms a 4B model |
| Plain fine-tuning on the given apps | memorizes them, gains little on new apps |
| Picking one transcript before thinking | the disagreement is lost |
| A fixer in front of the agent | decides before the phone has answered |
| Keeping only the best run | the other runs' lessons are lost |

Only the first has its own score. Treat the rest as the team's design reasoning rather than measured results.

Things I looked for and did not find on the poster:

- Private leaderboard score.
- Latency per request against the 30-second limit.
- LoRA training settings beyond rank 32, and the merge weights.
- The number of synthetic sessions, the teacher's pass rate and the data cost.
- The WER effect of the weight soup, the hotwords and the Whisper fine-tune, separately.
- Any code, model card or dataset release.

## 11. What I would take to my own agent

The solution reduces to a few moves that transfer to any tool-calling system with noisy input.

| Move | Use it when | Skip it when |
|---|---|---|
| Feed both transcripts and let the model choose | the model has context that can break the tie, such as contacts or records | there is no such context, or latency cannot fit a second recognizer |
| Blind teacher plus gates | you have gold actions to verify against | your only judge is another model's opinion |
| Compact reasoning targets | the model is small and the loop is multi-turn | a large model with room to spare |
| Code for arithmetic | dates, durations, money, units | never a reason to skip it |
| Renamed and invented tools | tools at test time differ from training | the tool set is fixed for good |
| Merge adapters | you have several good runs of one base model | the runs use different bases |

If I had one week to reproduce this, I would spend it in this order. First, the state-based evaluator, because every later decision depends on it. Second, out-of-fold transcripts. Third, the blind teacher with gates on a small batch, reading the failures by hand before automating that. The second recognizer and the merge come last: they were worth real points here, and both are easy to bolt on once the data pipeline exists.

The idea I would keep from this poster is about timing. A transcript error is not always fixable when you first see it. "Phương or phường" has no answer from the audio alone and an easy one after a contact lookup. Design the agent so that the decision can wait for the evidence.

## References

- [TrustedAI poster in the shared Zalo AI Challenge 2026 poster folder](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ)
- [Znews: Zalo AI Summit 2026 coverage with challenge results](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html)
- [Index.vn: Zalo AI Summit 2026 coverage with challenge results](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet)
- [Gipformer model card, G-Group AI Lab](https://huggingface.co/g-group-ai-lab/gipformer-65M-rnnt)
- [Whisper large-v3-turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo)
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)
- [Yao et al., Zipformer: A faster and better encoder for automatic speech recognition](https://arxiv.org/abs/2310.11230)
- [Graves, Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711)
- [Fiscus, Recognizer Output Voting Error Reduction (ROVER)](https://doi.org/10.1109/ASRU.1997.659110)
- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
- [Ho et al., Large Language Models Are Reasoning Teachers](https://arxiv.org/abs/2212.10071)
- [Xu et al., Chain of Draft: Thinking Faster by Writing Less](https://arxiv.org/abs/2502.18600)
- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Wortsman et al., Model soups: averaging weights of multiple fine-tuned models](https://arxiv.org/abs/2203.05482)
- [Ilharco et al., Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)
- [PEFT LoRA reference: add_weighted_adapter](https://huggingface.co/docs/peft/en/package_reference/lora)
