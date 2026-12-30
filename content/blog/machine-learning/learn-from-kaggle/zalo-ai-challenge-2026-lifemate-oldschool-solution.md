---
title: "OldSchool at Zalo AI Challenge 2026: listen, rewrite, act with a 4B voice agent"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How the second-placed LifeMate team turned spoken Vietnamese into app actions with a fine-tuned recogniser, a context-aware transcript rewriter, verified synthetic data and budget forcing, and which of their gains the numbers actually isolate."
tags: ["learn-from-kaggle", "zalo-ai-challenge", "competition", "voice-agent", "asr", "tool-calling", "synthetic-data", "lora", "vietnamese-nlp", "on-device-ai"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 25
---

> **TL;DR.** Team OldSchool (ProPTIT Club) finished second in the LifeMate track of Zalo AI Challenge 2026. Their system has three stages: a fine-tuned Gipformer speech recogniser that returns its 8 best transcripts, a Qwen3.5-4B LoRA that rewrites them into one clean sentence using the user's context, and a second Qwen3.5-4B LoRA that plans and calls tools. The team reports a public score of **77.75**. The largest single gain was the rewriter (**+14**). Budget forcing added about **2.5** with no retraining. Several other steps in their ladder change two or three things at once, so they cannot be credited to any one technique.

This is Zalo AI Challenge 2026, a Vietnamese competition run by Zalo, **not a Kaggle competition**. It sits in this series because the lessons carry over directly. The primary source is the team's A0 poster, available with the other finalists' posters in the [shared poster folder](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ). The ranks come from press coverage by [Znews](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html) and [Index.vn](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet), which both report more than 2,300 competing teams across two tracks. I searched once for a public repository or writeup from OldSchool and found none that is clearly theirs, so everything about their system here comes from the poster.

The team members are Đặng Phương Nam, Nguyễn Duy Dũng, Nguyễn Thị Uyên, Lê Bá Hoài and Nguyễn Văn Tuệ.

Three labels appear throughout. **The team reports** means the number or claim is printed on the poster. **Derived** means I computed it from printed numbers. **My hypothesis** or **my assessment** means it is my reading, and you should weigh it as such.

The other three finalist deep-dives are companions to this one: [TrustedAI, first in LifeMate](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-lifemate-trustedai-solution), [Fuho, first in DataMate](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-fuho-solution) and [DUCNTM, second in DataMate](/blog/machine-learning/learn-from-kaggle/zalo-ai-challenge-2026-datamate-ducntm-solution).

## The problem: one spoken sentence, several app actions

LifeMate asks for an agent that turns a spoken Vietnamese request into actions on the user's apps. The poster lists five inputs:

1. The audio of the request.
2. User context: time, location and profile.
3. The connected apps and their tools, described as JSON schemas.
4. Earlier turns of the conversation.
5. A simulator that holds the app data.

The output is an ordered list of tool calls plus a final `state_hash`, a fingerprint of what the apps look like after the calls ran. The agent has exactly three kinds of acceptable behaviour. It **executes** the task. It **asks** for missing information through a tool named `sys.ask_missing_info`. Or it does **nothing**, returning an empty list, when no connected app can handle the request.

The limits are offline execution, one GPU, at most 30 seconds per sample, and an LLM under 5 billion parameters. That last number needs a caveat: the LifeMate posters do not agree on it. Some state under 5B and others under 6B. OldSchool's poster says under 5B. I am reporting both versions and not picking one. For what it is worth, the public Hugging Face metadata for [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) lists 4,659,865,088 parameters (the checkpoint is tagged image-text-to-text), which fits under either bound.

The poster's running example is this request:

> "Tôi sắp về nhà, bật điều hòa phòng khách 26 độ và đặt xe đón tôi"
> (I am about to head home. Set the living room air conditioner to 26 degrees and book a ride to pick me up.)

The context says the user is at work. A correct episode reads the smart home status to find the id of the living room unit, sets that unit to cool at 26 degrees, then books a ride from work to home.

![One spoken request becomes three tool calls and a changed app state](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-1.webp)

Notice how much the sentence leaves unsaid. It names no device id, no mode, no pickup point and no destination. "Phòng khách" (living room) has to be resolved through a lookup, and "đón tôi" (pick me up) only makes sense with the location context. One wrong syllable in any of those anchors and the lookup fails.

### What the pipeline looks like

The team's design is a chain of three models with a simulator loop at the end:

| Stage | Model | Input | Output |
| --- | --- | --- | --- |
| 1. ASR | Gipformer, fine-tuned | audio of this turn | 8 best transcripts |
| 2. Rewriter | Qwen3.5-4B + LoRA | 8 transcripts + context | one clean sentence, plus raw ASR spans |
| 3. Agent | Qwen3.5-4B + LoRA | sentence, context, tools, history | tool calls, looped against the simulator |

LoRA, introduced by [Hu et al.](https://arxiv.org/abs/2106.09685), freezes the base weights and trains a small pair of low-rank matrices per adapted layer. The team notes that both LoRAs share one Qwen3.5-4B base. That matters under a parameter limit: two specialised behaviours cost one base model in memory plus two small adapters. The alternative, two separately fine-tuned full models, would roughly double the LLM footprint. The poster does not say how the adapters are swapped at run time, or what rank they used.

The agent stage is a standard reason-then-act loop in the style of [ReAct](https://arxiv.org/abs/2210.03629). The model thinks, emits a tool call, reads the simulator's response, and continues until it is done.

## The score: state first, then F1

The scoring rule shapes every decision that follows. A task scores 0 if the final app state is wrong. Otherwise it scores the F1 of the predicted tool calls against the reference calls.

F1 is the balance of precision (how many of your calls were wanted) and recall (how many wanted calls you made). With `g` reference calls, `p` predicted calls and `h` matches, it reduces to `2h / (g + p)`. The poster does not say how calls are matched (name only, or name and arguments, and whether order counts), so the toy below assumes exact name and arguments.

```python
def score(gold, pred, gold_state, pred_state):
    """0 if the final app state is wrong, else F1 over tool calls."""
    if pred_state != gold_state:
        return 0.0
    if not gold and not pred:
        return 1.0
    left, hit = list(gold), 0
    for call in pred:
        if call in left:
            left.remove(call)
            hit += 1
    return 2 * hit / (len(gold) + len(pred))

status = ("smart_home.get_status",)
ac = ("smart_home.climate_set", "ac_living_room", "cool", 26)
ride = ("ride.book", "work", "home")
gold = [status, ac, ride]
done = {"ac": 26, "ride": ("work", "home")}

print("exact      ", round(score(gold, gold, done, done), 3))
print("extra read ", round(score(gold, [status, status, ac, ride], done, done), 3))
print("wrong temp ", round(score(gold, [status, ac, ride], done, {**done, "ac": 25}), 3))
```

Running it prints:

```
exact       1.0
extra read  0.857
wrong temp  0.0
```

![Three scored episodes: exact match, one extra read, and one wrong argument](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-2.webp)

The asymmetry is large. A redundant status read costs 0.143 of one task. A temperature of 25 instead of 26 costs the whole task, even though two of the three calls were perfect. My assessment is that this rewards care about argument values far more than economy of calls, and arguments are exactly what a speech recogniser damages: numbers, names, places.

The same rule explains why the empty answer and the asking tool deserve real training examples. For a request no app can handle, any state-changing call turns a full score into zero.

## Context-aware rewriting: the largest single gain

### What it is

The team's stated hypothesis is that ASR errors fall on proper names, numbers, key verbs and foreign names, and that these can be fixed using context. So they put a model between the recogniser and the agent whose only job is to repair the transcript.

The method is a LoRA on Qwen3.5-4B. The input is the recogniser's 8-best list plus the current context. The output is the rewritten transcript of that audio turn.

### Why the 8-best list matters

A recogniser does not have one opinion. During beam search it keeps several candidate sentences with scores, and the top one is only the most probable. When the model is unsure about a syllable, the candidates disagree there, and that disagreement is information: it marks where to look, and it often contains the right word.

The poster shows the first two hypotheses for the running example. The first reads "tôi sắp về nhà bật điều hòa phòng **khác** hai sáu độ và đặt xe đón tôi". The second contains "phòng **khách** hai sáu **đọ**". In Vietnamese, "phòng khác" means "another room" while "phòng khách" means "living room", and they differ by one final consonant. "Độ" (degrees) and "đọ" (to compare) differ by one tone mark.

Neither hypothesis is fully right. Together with a device list that contains a living room unit, the right sentence is obvious.

![Two recogniser hypotheses disagree exactly where the errors are](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-3.webp)

Feeding N hypotheses into a sequence model for correction has precedent: [N-best T5](https://arxiv.org/abs/2303.00456) by Ma et al. does it with a T5 model and a constrained decoding space. What OldSchool adds in this setting is the application context as a second source of evidence.

### The two versions, and raw spans

**Rewriter v1** was trained on 15.8k samples from the public train set. **Rewriter v2** added data from the synthetic text-to-speech set described further down, which gives the rewriter many more examples of noisy 8-best lists paired with a known clean sentence.

**Raw spans** means keeping both the rewriter's output and the original Gipformer words. The poster's footnote defines it as "raw ASR words appended". The purpose is easy to see: a rewriter can confidently replace a rare name with a common one, and once replaced, the agent has no way to know. Keeping the raw words preserves the evidence. The agent can then match both readings against the contact list or device list.

The exact format is not given. The snippet below is my sketch of one way to do it: diff the raw top hypothesis against the rewrite and keep only the spans that changed.

```python
import difflib

raw = "bật điều hòa phòng khác hai sáu độ".split()
new = "bật điều hòa phòng khách 26 độ".split()
ops = difflib.SequenceMatcher(a=raw, b=new, autojunk=False).get_opcodes()
print([(" ".join(raw[i:j]), " ".join(new[k:l]))
       for tag, i, j, k, l in ops if tag != "equal"])
# [('khác hai sáu', 'khách 26')]
```

One changed span captures both a repair ("khác" to "khách") and a number normalisation ("hai sáu" to "26").

### What it bought

The team reports that the public score went from 52 to 66 when rewriter v1 was added, with the same model (Qwen3.5-4B) and the same data pool. That is **+14**, and it is the cleanest large step in the whole ladder.

On the held-out development set the team calls dev150 (150 training tasks), word error rate fell from 10.30% with the fine-tuned recogniser alone to 7.80% with v1 and 6.79% with v2.

For raw spans, the team writes that keeping them "added about 2 more". Their chart does not isolate that. The step that includes spans goes from 72 to 75.27 and also changes the data pool from 3 to 4, and moves from rewriter v1 to v2. Derived: the three changes together are worth 3.27 points. I cannot split it from what is printed, so treat "about 2" as the team's own estimate from a comparison the poster does not show.

**My assessment.** This is the most transferable idea in the solution. A separate repair stage lets the agent train on clean text, lets the recogniser be swapped independently, and gives a measurable intermediate output you can debug. The cost is a second generation pass inside the 30 second budget. The poster does not report a latency split, so I cannot say what that cost was.

## The recogniser: a 68M model, fine-tuned

The front end is Gipformer 1.5, a Vietnamese recogniser with 68M parameters described on the poster and on its [model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) as a Zipformer transducer.

Two terms. [Zipformer](https://arxiv.org/abs/2310.11230) is an encoder that processes audio at several time resolutions inside one stack, which makes it cheaper than running every layer at full frame rate. A transducer, or [RNN-T](https://arxiv.org/abs/1211.3711), is a way of producing text from audio frames in which a predictor network over previous tokens and the audio encoder are combined by a small joiner, so the model can emit zero or more tokens per frame. It decodes left to right and works naturally with beam search, which is how you get an 8-best list.

The team fine-tuned it on the competition train set and on text-to-speech audio of their synthetic data. They report dev150 word error rate falling from **17.65% to 10.30%**.

![Word error rate on dev150 across the recogniser and rewriter stages](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-4.webp)

The full chart, over 467 audio clips:

| Front end | dev150 WER | Change (derived) |
| --- | --- | --- |
| Zipformer-vi | 19.80% | |
| Gipformer 1.5 base | 17.65% | |
| Gipformer fine-tuned | 10.30% | -7.35 points, 41.6% fewer errors |
| + rewriter v1 | 7.80% | -2.50 points, 24.3% fewer than the line above |
| + rewriter v2 | 6.79% | -1.01 points, 12.9% fewer than the line above |

From base to the full front end, derived: errors drop by 10.86 points, or 61.5%.

### Why small WER differences matter here

Word error rate is per word, but a task needs the whole request to be usable. As a rough illustration, suppose every word failed independently and a request had 20 words. The chance that the whole sentence is perfect is `(1 - WER)^20`:

| WER | Chance of a flawless 20-word request (toy model) |
| --- | --- |
| 17.65% | 2.1% |
| 10.30% | 11.4% |
| 7.80% | 19.7% |
| 6.79% | 24.5% |

This is my simplification, not a measurement. Real errors cluster, many are harmless to the task (a dropped filler word changes nothing), and the request length is made up. The direction is the point: at these error rates most requests still contain at least one wrong word, so the agent has to tolerate errors and cannot assume clean input.

**My assessment.** Fine-tuning a tiny recogniser on domain speech is very cheap leverage under a parameter limit, since 68M is small next to a 4B LLM. One caution: the fine-tuned 10.30% is measured on a split that shares speakers with train, as the team itself points out about dev150. Expect the real error rate on new voices to be higher. If you fine-tune recognisers, the failure modes are covered in [debugging ASR fine-tuning](/blog/machine-learning/debugging-training/debugging-asr-finetuning).

## Verified synthetic data: only keep what two solvers can reproduce

### The problem it solves

An agent model needs training examples that contain a request, context, tools, the correct calls and the simulator's responses. An LLM can write these in bulk, but it writes wrong ones too: calls that do not match the request, requests that are ambiguous, or ids that do not exist. Training on those teaches the errors.

The team's answer is to make each example earn its place. The poster says the dataset came out of many experiments and only high-confidence sets were kept.

### The pipeline

1. **State generation.** An LLM invents a persona and the state of every app, mixing real and invented values.
2. **Multi-turn generation.** An LLM writes a spoken-style request and the gold tool calls.
3. **Simulator check.** The gold calls are executed. If they fail, the example is dropped.
4. **Independent replay.** DeepSeek Flash sees only the request and the context, not the gold calls, and solves the task **twice**. If both runs do not match the ground truth, the example is dropped.
5. **Two outputs.** Survivors go into the agent training pool, reported as 69.7k verified replays. Their text is also synthesised to speech and run back through the recogniser, giving noisy 8-best lists for the rewriter.

![The verification pipeline that filters synthetic agent data](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-5.webp)

The poster says the whole pipeline runs on DeepSeek Flash. The agent section also names GPT-6 Luna among the large models that created data. I read this as different rounds using different generators, but the poster does not say.

Step 4 is the clever part. The simulator in step 3 only proves the gold calls are executable. It cannot tell whether they are what the request asked for. A solver that works from the request alone tests that: if it cannot arrive at the same state, either the label is wrong or the request is underspecified.

Using the replay itself as training data is also a plausible benefit, since the transcript then has real simulator responses and a solver's reasoning. The label "verified replays" suggests this, but the poster does not spell it out.

### Why run twice

Here is a toy calculation with rates I made up. Suppose 10% of generated labels are wrong. A solver matches a correct label 80% of the time and matches a wrong label 20% of the time.

```python
import random

def gate(runs, n=1_000_000, bad=0.10, q=0.8, r=0.2, seed=0):
    rng = random.Random(seed)
    kept = kept_bad = 0
    for _ in range(n):
        is_bad = rng.random() < bad
        p = r if is_bad else q
        if all(rng.random() < p for _ in range(runs)):
            kept += 1
            kept_bad += is_bad
    return kept / n, kept_bad / kept

for runs in (1, 2):
    y, c = gate(runs)
    print(f"runs={runs} kept={y:.3f} bad_share={c:.4f}")
```

```
runs=1 kept=0.740 bad_share=0.0272
runs=2 kept=0.581 bad_share=0.0069
```

Under these assumptions one replay cuts wrong labels from 10% to 2.7%, and requiring two cuts them to 0.7%, at the price of keeping 58% of candidates instead of 74%. When generation is cheap, that is a good trade.

The assumption doing the work is independence. Two samples from the same model on the same prompt tend to share mistakes, so the real gain from the second run is probably smaller than this. There is also a selection effect the toy ignores: a gate like this keeps the tasks the solver finds easy. Hard, legitimate tasks get dropped more often, so the training pool drifts toward the solver's comfort zone.

**My assessment.** This is distillation with a filter. The student learns from a stronger model, in the general sense of [Hinton et al.](https://arxiv.org/abs/1503.02531), but from sampled text rather than probability distributions, and only where the simulator and the teacher's two attempts agree. For more on where generated data helps and hurts, see [synthetic data as the edge](/blog/machine-learning/learn-from-kaggle/kaggle-llm-synthetic-data-as-the-edge).

## Scaling the pool: five rounds, and the fifth went down

The team grew the pool in five stages and tracked the trained token count and public score of each.

| Pool | What changed | Trained tokens | Public | Front end at that point |
| --- | --- | --- | --- | --- |
| 1 | seed states from train | 2.0M | 46 | raw 1-best |
| 2 | more data like pool 1 | 8.7M | 52 | raw 1-best |
| 3 | LLM-generated states | 14.4M | 72 | rewriter v1 |
| 4 | multi-turn focus | 17.5M | 75.27 | rewriter v2 |
| 5 | pool 4, scaled up | 22.3M | 73.8 | rewriter v2 |

![Trained tokens and public score for each of the five data pools](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-6.webp)

Read the last column before reading the score column. The line jumps from 52 to 72 between pools 2 and 3, but the front end also changed from the raw 1-best transcript to the rewriter. The separate ladder shows the rewriter alone was worth 14 of those 20 points. The remaining 6 came from pool 3 **and** the fine-tuned recogniser together.

The table rows give pool sizes of 35k for pool 2, 59k for pool 3 and 70k for pool 4. Derived: 8.7M, 14.4M and 17.5M trained tokens divided by those counts give about 249, 244 and 250 tokens per sample. That is very short for a full agent episode with tool schemas. My hypothesis is that "trained tokens" counts only the tokens that carry loss (the assistant's turns), not the prompt. The poster does not define it.

Pool 5 added 4.8M trained tokens and the public score fell from 75.27 to 73.8. The team does not discuss why. Possible explanations, all hypotheses: the scale-up lowered average example quality, it shifted the mix away from the multi-turn focus that made pool 4 work, or the 1.47 point difference is mostly noise from a single training run. Nothing printed separates them. What can be said is that they kept pool 4, the right call given what they had.

## The results ladder, step by step

The team reports this progression of public scores, on a 0 to 100 scale.

![Public score waterfall from 36 to 77.75, with the bundled steps marked](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-7.webp)

| Step | Public | Delta (derived) | Isolated? |
| --- | --- | --- | --- |
| Gemma-4 E2B, pool 1 | 36 | | baseline |
| Qwen3.5-4B, pool 1 | 46 | +10 | yes, model swap |
| + pool 2 | 52 | +6 | yes, data |
| + rewriter v1 | 66 | +14 | yes |
| + pool 3, fine-tuned ASR | 72 | +6 | no, two changes |
| + pool 4, rewriter v2 + spans | 75.27 | +3.27 | no, three changes |
| + budget forcing (submitted) | 77.75 | +2.48 | yes |

Derived, the steps add up to 41.75 points, which is 77.75 minus 36.

The chart also draws a dashed reference line at 87.86: Gemini 3.8 Flash given raw audio through an API, which the rules do not allow. The submitted system is 10.11 points below it.

### Which base model

Two other student candidates appear in the results table. On pool 1, Gemma-4 E2B scored 36 public against 46 for Qwen3.5-4B. On pool 2 with rewriter v1, Nemotron-3-Nano-4B reached 0.628 on dev150 with gold text against 0.717 for Qwen3.5-4B, and 0.671 against 0.752 on unseen apps. No public score is given for Nemotron. The team stayed with Qwen. One poster comparison per model on their own data is not a general ranking of these families.

### API teachers as a ceiling

Before training anything small, the team measured large API models on dev150. These are on the competition score scale, so they do not compare directly with the accuracy fractions in the student table.

| Teacher | Input | dev150 score |
| --- | --- | --- |
| Gemini 3.8 Flash, baseline prompt | gold text | 79.30 |
| Gemini 3.8 Flash, tuned prompt | gold text | 93.27 |
| Gemini 3.8 Flash, tuned prompt | raw audio | 87.60 |
| GPT-6 Luna | gold / ASR 5-best | 91.70 / 69.49 |
| Claude Opus 5.5, tuned prompt | gold / ASR 5-best | 95.05 / 86.66 |

The first two rows are worth a pause. Derived: prompt tuning alone moved the same model on the same input from 79.30 to 93.27, **+13.97 points**. The team says their agent system prompt was also tuned over several rounds on training data. They do not report what that was worth for the 4B student.

## ASR costs the most

The team's own summary is that the same agent usually scores about 10 points lower on ASR transcripts than on the exact text. Their table lets us check it. These are shares of fully correct episodes.

| Configuration | Gold text | ASR | Gap (derived) |
| --- | --- | --- | --- |
| Qwen 4B, pool 1, raw 1-best | 0.650* | 0.443* | 0.207 |
| Qwen 4B, pool 2, rewriter v1 | 0.717* | 0.562* | 0.155 |
| Nemotron 4B, pool 2, rewriter v1 | 0.628* | 0.487* | 0.141 |
| Qwen 4B, pool 3, v2 + spans | 0.790 | 0.693 | 0.097 |
| Qwen 4B, pool 4, v2 + spans | 0.763 | 0.647 | 0.116 |
| Qwen 9B, pool 3, v2 + spans | 0.795 | 0.680 | 0.115 |
| 4B + budget forcing (submitted) | 0.758 | 0.658 | 0.100 |

Rows marked `*` are the mean of 4 samples at temperature 0.6, so they use a different protocol from the rest.

![Gold-text accuracy and ASR accuracy for each configuration](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-8.webp)

The "about 10 points" holds for the later configurations (0.097 to 0.116). Earlier ones lost up to 0.207, and the gap narrowing from 0.207 to about 0.10 is the front-end work showing up in the metric that matters.

Put this next to the WER table. A 6.79% word error rate still costs about a tenth of all episodes. Errors that remain after repair are presumably the ones context cannot resolve: a number with two plausible values, or a name that is not in any list.

### The one thing that failed

The team lists one item under "tried without success": training the agent on noised user requests, to match real use where the request is an ASR transcript with errors. No numbers are given.

It is a reasonable idea that did not pay. My hypothesis for why: once the rewriter removes most noise, the agent rarely sees the kind of corruption it was trained against, so robustness training spends capacity on a problem that another stage already handles. A second possibility is that synthetic noise did not resemble the recogniser's real errors. The poster does not say how the noise was produced, so neither can be tested from here.

### A validation set that tracks the leaderboard

The team held out two sets. **dev150** is 150 training tasks. **unseen** is 377 tasks on 4 public apps that do not appear in train. They report that dev150 shares speakers and apps with train and therefore looks optimistic, while the unseen-app set tracked the leaderboard more closely.

Pool 3 to pool 4 is the example. dev150 gold fell from 0.790 to 0.763 and dev150 ASR fell from 0.693 to 0.647. Unseen rose from 0.763 to 0.790, and public rose from 72 to 75.27. Had they selected on dev150 they would have rejected pool 4. The public comparison is muddied by the rewriter change in the same step, but the lesson about shared apps stands on its own: if the private test can contain apps you did not train on, hold some apps out entirely.

The team also reports unseen accuracy rising from 0.66 to 0.79 over pools 1 to 4, and credits verified synthetic data. The direction is convincing. With 377 tasks, one standard error near 0.66 is about 0.024, so a 0.13 rise is far outside noise. The attribution is less clean: the pool 1 row is starred (mean of 4 at temperature 0.6), the pool 4 row is not, and the front end differs. The poster does not say whether unseen tasks were fed as text or audio.

A small oddity: 0.763 times 150 is 114.45, not a whole number of tasks. So the accuracy figures are not all a simple count over 150. They may be averaged over runs or counted over a different unit. The poster does not say.

## Budget forcing: cut the thinking, keep the answer

### What and why

Qwen3.5 reasons before it acts, inside a thinking block. A small fine-tuned model can loop there: re-checking a device id, restating the request, second-guessing the date. Every looped token spends the 30 second budget, and an episode that never emits a call scores like any other wrong state.

The team's fix is to cut the thinking once it reaches a set limit and force the model to answer. The term comes from [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) by Muennighoff et al., which forces the end of thinking by inserting the delimiter (and, in the other direction, extends thinking by suppressing it). OldSchool uses only the shortening side.

### How it works

You own the decoding loop. When the thinking token count hits the budget, you append the closing delimiter yourself and let generation continue from there. The model, having seen its own thinking "end", produces the tool call.

```python
END = "</think>"

def generate(model, budget, max_new=512):
    """Greedy loop with a cap on thinking tokens. `model` maps tokens -> next token."""
    out, thinking = [], True
    while len(out) < max_new:
        if thinking and len(out) >= budget:
            out.append(END)            # we write the delimiter, not the model
            thinking = False
            continue
        tok = model(out)
        out.append(tok)
        if tok == END:
            thinking = False
        if tok == "</tool_call>":
            break
    return out

def rambler(out):
    """A fake model that re-checks forever until someone closes its thinking."""
    if END not in out:
        return "wait,"
    after = out[out.index(END) + 1:]
    return ["<tool_call>", "ride.book", "</tool_call>"][len(after)]

for budget in (10_000, 6):
    out = generate(rambler, budget, max_new=40)
    print(budget, len(out), "</tool_call>" in out)
```

```
10000 40 False
6 10 True
```

With no effective budget the fake model burns all 40 tokens and never acts. With a budget of 6 it finishes in 10. A production version counts tokens per agent step and also reserves time for the simulator round trips and the two earlier models.

![Unbounded thinking runs out of time, a forced cut leaves room for the tool call](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-9.webp)

### What it bought

Public went from 75.27 to 77.75, about **+2.5**, with no retraining. The team does not report the token limit they chose.

The development numbers move much less. dev150 gold went from 0.763 to 0.758, dev150 ASR from 0.647 to 0.658, and unseen from 0.790 to 0.800. All three changes are about 0.01 or smaller. My hypothesis is that the public test has more long, hard episodes (the team mentions long private histories) where runaway thinking was actually happening, so the cap helps there more than on the dev sets. The poster does not report how often the limit triggered.

### Other test-time ablations

The team reports four more, all on the public leaderboard unless noted:

- **Sampling.** Temperature 0.6 or a presence penalty were worse than greedy decoding. No numbers given. A presence penalty punishes repeating tokens, and tool calls repeat ids and argument names by necessity, which would be my guess for the damage.
- **Shorter tool descriptions** removed context overflows.
- **A prompt cut to 2.1K tokens lost rules.** Compression went too far and the model stopped following instructions that had been dropped.
- **A short prompt for long private histories** scored 76.88 public, 0.87 below the submitted 77.75 (derived). It reached 0.785 on unseen against 0.800. It was not submitted.

The last one reflects a real tension. A long history plus full tool schemas plus a detailed system prompt can overflow the context. Trimming the prompt protects the long cases and costs rule-following everywhere else. For more on spending inference effort under a hard budget, see the [test-time compute playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook).

## The next step they propose: distil 9B into 4B

The team's stated next direction is **logit distillation from Qwen3.5-9B to the 4B**, off-policy first, then on-policy.

In logit distillation the student is trained to match the teacher's full probability distribution over the next token, not just the one token in the data. **Off-policy** means the matching happens on fixed sequences that someone else produced. **On-policy** means the student generates its own sequences and the teacher scores them, so the student is corrected in the states it actually reaches. That second form is the idea in [On-Policy Distillation](https://arxiv.org/abs/2306.13649) by Agarwal et al., and I cover it in [on-policy distillation](/blog/machine-learning/large-language-model/on-policy-distillation). For an agent this matters: one odd call early in an episode leads to tool responses the fixed data never showed.

The 9B is above the parameter limit under either stated bound, so it can only be a teacher.

The team frames the premise as a hypothesis and gives the evidence: on pool 3, the 9B beats the 4B on dev150 gold (0.795 against 0.790), on unseen (0.786 against 0.763) and on public (76 against 72).

![The 4B and 9B results on pool 3 with one standard error](/imgs/blogs/zalo-ai-challenge-2026-lifemate-oldschool-solution-10.webp)

It is right to call it a hypothesis, because the evidence is thinner than it looks:

- **Public 76 against 72 is not like for like.** A footnote on the poster says the 4B's 72 was obtained with rewriter v1, while the 9B row is listed with rewriter v2 and spans. Part of those 4 points may be the front end.
- **dev150 gold differs by 0.005**, less than one task in 150.
- **dev150 ASR favours the 4B**, 0.693 against 0.680. The team's sentence does not mention this column.
- **Unseen differs by 0.023**, about one standard error at 377 tasks. That is suggestive, not decisive. It is a rough unpaired estimate (mine), and a paired per-task comparison would be sharper.

**My assessment.** Before spending on distillation I would rerun the 4B with the same rewriter on the public set and compare the two models task by task on unseen. If the gap survives, on-policy distillation is a sensible plan. If it does not, the remaining headroom is more likely in the front end, where the measured gap to gold text is still about 0.10.

## What I would take from this solution

1. **Repair the transcript in its own stage, with context.** The +14 is the clearest result on the poster.
2. **Give the repair stage the N-best list, not just the top line.** The disagreement between hypotheses is the signal. (The poster does not isolate 8-best against 1-best, so this part is design logic, not a measured result.)
3. **Keep the raw words.** A rewriter that is wrong and confident is worse than a noisy transcript.
4. **Gate synthetic data on execution and independent reproduction**, and remember the gate favours easy tasks.
5. **Hold out whole apps**, not just tasks.
6. **Cap thinking in code.** It is a few lines and it was worth about 2.5 public points here.

Two cautions on reading the numbers. These are public scores; the LifeMate posters do not give private ones, so I cannot say how the ranking moved. And scores from different teams and configurations are not strictly comparable, so do not set 77.75 against another poster's number and draw a margin from it.

To see the other end of the on-device speech problem, where the recogniser itself must be tiny, the [tinyasr int4 walkthrough](/blog/machine-learning/speech-to-text/tinyasr-int4-on-device-asr-engine) is a useful companion.

## References

- [OldSchool poster and other finalist posters (Google Drive folder)](https://drive.google.com/drive/folders/1pbmXFjjvC5FXLtPmzUTAdAK_UJc5NJgQ)
- [Znews: Zalo AI Summit 2026 results](https://znews.vn/zalo-ai-summit-2026-viec-don-gian-de-ai-giai-quyet-theo-cach-don-gian-post1703000.html)
- [Index.vn: Zalo AI Summit 2026](https://index.vn/tin-tuc/zalo-ai-summit-2026-khai-thac-tiem-nang-dua-ai-den-gan-hon-voi-doi-song-nguoi-viet)
- [Gipformer 1.5 model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Yao et al., Zipformer: A faster and better encoder for automatic speech recognition](https://arxiv.org/abs/2310.11230)
- [Graves, Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711)
- [Ma et al., N-best T5: Robust ASR Error Correction using Multiple Input Hypotheses and Constrained Decoding Space](https://arxiv.org/abs/2303.00456)
- [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Muennighoff et al., s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Agarwal et al., On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
