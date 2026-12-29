---
title: "Kaggle's first Gemma and Gemini hackathons: what all 14 winners of 2024 actually built"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "Three 2024 Kaggle hackathons, judged not scored, taken apart from the winners' own code, logs and datasets: what a long context window was really used for, when context caching pays, how five teams taught Gemma 2 a language, and which headline gains survive a look at how they were measured."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "hackathon", "gemma", "gemini", "long-context", "context-caching", "fine-tuning", "lora", "rag", "dpo", "multilingual"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 64
---

> **TL;DR.** In 2024 Google ran three judged Kaggle hackathons, and fourteen entries won prizes.
>
> - **AI Assistants for Data Tasks with Gemma** (spring, five categories at 10,000 USD each): tutorials in which a 2B or 7B Gemma 1 does real assistant work. Winners added one *visible, checkable* extra, such as a router, a reranker or a three-stage score table.
> - **Gemini Long Context** (autumn, four unranked winners at 25,000 USD each): all four fed in video, cached it and returned structured output. None came near the 2M-token window. Caching paid only for several queries inside a short lifetime.
> - **Unlock Global Communication with Gemma** (October 2024 to January 2025, five ranked places at 30,000 USD each): adapt Gemma 2 to a language. The best method was Kyara's, a data generator that keeps looking things up until a question can be answered.
>
> **What the code shows.** I read the winners' notebooks, repos and logs, and several headline numbers shrink. The Swahili winner's two largest gains can be explained almost entirely by a scorer that reads one token. ArGemma's published split leaves 481 of 500 test pairs in its training set. A doubled BLEU score came from a longer answer, not a better one.
>
> **The one lesson:** in a judged hackathon the rubric is the metric, and winners turned its abstract words (Informative, Robust, Efficient) into something a judge could see at a glance. Whether the exhibit was *right* is a separate question, and it is the one worth your time.

![Three 2024-era hackathons (Feb 2024 to Jan 2025) on one timeline: Data Assistants with Gemma 1 in spring, then Language Tuning with Gemma 2 and Gemini Long Context overlapping in the autumn, with prize structure, entrants and deliverable on each bar](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-1.webp)

The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work) split Kaggle's LLM events into scored competitions and judged hackathons. These are the three earliest Google hackathons in range; their successors are in the [Gemma impact hackathons post](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners).

**How to read the numbers.** Every score below is the team's own claim, from its notebook, repo or logs. I did not retrain or rerun any model. Where I recounted a published log, recomputed a table or replayed a data split, I say so. "My inference" marks a judgement, because the hosts published no scores and gave the language winners no citation at all.

**1,073 published notebooks found, all covered.** These events were notebook-judged, with no writeups tab, so the published projects are the notebooks attached to each competition: 426, 341 and 304 on the three Code tabs (listed through Kaggle's API on 2026-12-06), plus two cited entries no longer listed there. The 14 prize winners get a section each. The 19 other host-named notebooks (honorable mentions and a mid-point pick) and the Swahili co-author's companion notebook get at least a sentence, and the best of them more. The other 1,039 are grouped by theme with counts in section 7.

## 1. The three briefs in 60 seconds

To a friend: "Google gave away models and asked for the best tutorial notebook showing them off. A panel picked winners." Formally:

| Item | Data Assistants with Gemma | Gemini Long Context | Unlock Global Communication |
| --- | --- | --- | --- |
| Dates | 2024-02-21 to 04-14 | 2024-10-17 to 12-01 | 2024-10-02 to 2025-01-15 |
| Model | Gemma 1 (2B, 7B; 1.1, CodeGemma) | Gemini 1.5 Flash and Pro, up to 2M tokens | Gemma 2 (2B, 9B, 27B) |
| Task | A tutorial in one of five assistant categories | A notebook plus YouTube video using long context and caching | Adapt Gemma 2 to one of 73 languages; publish the model |
| Prizes | 5 x 10,000 USD, one per category | 4 x 25,000 USD, unranked | 5 x 30,000 USD, ranked |
| Field | 6,971 joined | 5,682 joined | 7,019 joined, "hundreds of entries" |
| Also named | 10 honorable mentions, 5 mid-point notebooks | 8 honorable mentions | none |

The pools sum to 300,000 USD. There is no leaderboard, private score or shake-up; the rubric replaces all three.

## 2. The rubrics, drawn to scale

![The three rubrics to scale: both Gemma events score 40 points behind gates; Long Context scores 90, 25 of them on why long context and caching mattered](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-2.webp)

Both Gemma hackathons share a template: yes/no gates (Compliant, Topical, Open, plus an eligible language for the language event), then four criteria at 10 points each. **Technical** is "efficient use of few-shot, RAG and/or fine-tuning", **Descriptive** covers dataset curation and documentation, then **Useful**, and **Robust**, "works well when tested with additional inputs". Long Context scored a **notebook out of 50** (Useful, Informative about how and why long context enabled it, Interesting and Documented at 10 each; Efficient caching and Novel at 5 each) and a **video out of 40** (Accurate, Informative, Instructional, Entertaining at 10 each).

Three readings fall out of the weights. The Gemma rubric *names its techniques*, and four of the five language winners combined tuning with RAG or few-shot: teams read it as a checklist. **Robust** is the only criterion that asks what happens off the demo path, and the language winners answered it with base-versus-tuned tables. And Long Context paid for *explanation*: notebook Informative, video Informative and caching add up to 25 of 90 points, which is why the winners spell out their token counts.

No formula combines the criteria and no per-criterion scores were published, so any "why it won" line below that is not a host quote is my inference, marked as such.

## 3. Gemini Long Context: a 2M-token window, used on video

### What made it hard

The window was not the bottleneck. Three other limits were: **request timeouts** (two entries failed at their largest input for that reason), the **8,192-token output cap**, and **caching's economics**: a cache needs at least 32,768 tokens, expires on a time-to-live (TTL, the lifetime you choose when you create it), and bills storage for as long as it lives.

![Tokens actually placed in context, log scale, from FrameCut's 106,799 to about 900k, with two failed attempts marked](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-3.webp)

The largest inputs that actually ran were a codebase of about 900,000 tokens and an 841,280-token prompt, both from honorable mentions. No winner came near 2M. Video dominates because of a conversion that KeepTrack and Wikipedia Video Director both spell out: about 258 tokens per sampled frame at one frame per second, plus 32 tokens per second of audio. The toy below applies it, then asks when a cache pays for itself at the prices then in force.

```python
# Toy, not any team's code. Token rates come from the KeepTrack and Wikipedia Video
# Director notebooks; prices are the Gemini 1.5 Flash list prices for prompts over
# 128k tokens (archived pricing page, 28 Nov 2024), in USD per 1M tokens.
FRAME, AUDIO = 258, 32          # tokens per sampled frame (1 fps), per second of audio

def video_tokens(seconds, with_audio=True):
    return seconds * (FRAME + (AUDIO if with_audio else 0))

for name, sec in [("KeepTrack house tour", 561), ("30-min screen recording", 1800),
                  ("1 h 40 min match", 6000)]:
    print(f"{name:26s} ~{video_tokens(sec):>9,} tokens")

P_IN, P_CACHED, STORAGE = 0.15, 0.0375, 1.00   # storage is per hour

def break_even(ttl_hours, write_charge):
    # uncached: n * P_IN.  cached: optional first write + n cached reads + storage
    fixed = STORAGE * ttl_hours + (P_IN if write_charge else 0)
    n = 1
    while n * P_IN <= n * P_CACHED + fixed:
        n += 1
    return n

for ttl in (0.25, 1, 2):
    print(f"TTL {ttl:>4} h: caching pays from query #{break_even(ttl, False)}"
          f" (#{break_even(ttl, True)} if the first write is billed)")
```

```console
KeepTrack house tour       ~  162,690 tokens
30-min screen recording    ~  522,000 tokens
1 h 40 min match           ~1,740,000 tokens
TTL 0.25 h: caching pays from query #3 (#4 if the first write is billed)
TTL    1 h: caching pays from query #9 (#11 if the first write is billed)
TTL    2 h: caching pays from query #18 (#20 if the first write is billed)
```

KeepTrack measured 165,538 tokens for that 561-second video, 1.7% above the estimate. Cached input was four times cheaper (0.0375 against 0.15 USD per 1M tokens, on the [archived price page](https://web.archive.org/web/20241128075715/https://ai.google.dev/pricing)), but storage is billed per hour. With no charge for the first write, the break-even query count is the smallest integer $n$ with

$$
n\,(p_{\text{in}} - p_{\text{cached}}) > s\,h
$$

where $s$ is the storage rate and $h$ the TTL in hours. If the first write is billed at the normal input rate, add $p_{\text{in}}$ to the right-hand side. [Vertex AI's documentation of the time](https://web.archive.org/web/20241210/https://cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview) says it is; the [Gemini API page](https://ai.google.dev/gemini-api/docs/caching) the teams used does not mention it, and neither team that priced caching charged for it. That is why the toy prints both numbers.

![Cumulative cost per 1M cached tokens against number of queries at Flash's over-128k prices: break-even moves from query 3 at a 15-minute TTL to 9 at one hour and 18 at two hours](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-22.webp)

A long TTL buries the saving. Storage cost the same above and below 128k tokens while input doubled, so caching paid sooner on long prompts than on short ones. Keep this chart in mind: it settles an apparent disagreement among three winners.

### Winners table

| Team | Project | What it does | Caching in code |
| --- | --- | --- | --- |
| kyle1373 | [FrameCut](https://www.kaggle.com/code/kyle1373/framecut-a-natural-language-video-editor) | Edit video by chat; Gemini returns text overlays that ffmpeg renders | Yes, 20 min TTL, measured slower |
| oleksandrarsentiev | [Exploring Sports Sponsorship](https://www.kaggle.com/code/oleksandrarsentiev/exploring-sports-sponsorship-ad-exposure-analysis) | Brand screen time in F1, NBA and FIFA clips | Yes, default TTL, four brand queries |
| mrdbourke (Daniel Bourke) | [KeepTrack](https://www.kaggle.com/code/mrdbourke/keeptrack-use-gemini-to-keep-track-of-anything) | House-tour video to an insurance CSV | Yes, 15 min TTL, cost measured |
| futureofworkchannel | [Process Documentation from Video](https://www.kaggle.com/code/futureofworkchannel/building-process-documentation-from-video-with-ai) | Screen recording to a Word document, flowchart and onboarding Q&A | Yes, 60 min TTL, cost charted |

All four received 25,000 USD, unranked. I order them by how much they published, starting with the one that left measured outputs behind.

### KeepTrack: three passes over one cached video

**What it is.** Daniel Bourke walked one lap of his house with a phone, pointing at things and naming them. KeepTrack turns that 9-minute, 21-second video into a 14-column CSV for a contents-insurance quote: name, type, brand, condition, count, estimated worth, room, timestamp, and the model's certainty. The Kaggle notebook has no saved outputs, but the [GitHub copy](https://github.com/mrdbourke/gemini-long-context-window-kaggle) does, so nearly every number here comes from there.

The model is `gemini-1.5-flash-002`. The video is cached once with a 15-minute TTL, then read three times:

1. **Extract.** A 10,844-token prompt holds instructions, the schema and four long synthetic examples. The model first writes an analysis block (hard-to-see items, room timestamps, a plan), then a count estimate, then the CSV, then the last timestamp it covered and a status flag.
2. **Continue.** The prompt carries the CSV so far and the last timestamp, and asks only for new rows.
3. **Review.** The prompt carries the merged CSV and asks for a corrected rewrite plus a list of changes.

![KeepTrack's saved run: 56 rows after extraction, 64 after continuing, 69 after review, with output tokens per pass against the 8,192 cap](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-23.webp)

**The published measurements.** From the repo's saved cells. Pass 3's own cell shows an expired-cache error, so its row must come from another execution; read the table as a sequence, not one guaranteed continuous run:

| Pass | New input tokens | Cached tokens | Output tokens | Rows after pass | Time |
| --- | --- | --- | --- | --- | --- |
| 1, extract | 10,845 | 165,538 | 3,649 | 56 | 52.38 s |
| 2, continue | 5,001 | 165,538 | 757 | 64 | 24.7 s |
| 3, review | 6,657 | 165,538 | 4,982 | 69 | not shown |
| Pass 1 without a cache | 176,382 | 0 | 3,184 | 50 | 88.29 s |

Three things stand out.

**The output cap never bound.** Bourke designed the continuation for the 8,192-token limit, and the design is sound, but the largest output here used 61% of it. Pass 1 stopped at 45% and still declared itself unfinished. All four few-shot examples end with the flag `MORETIMESTAMPSTODO`, so I suspect the model learned to print it regardless.

**Pass 2 paid for itself anyway.** It added eight rows, all from the shed in the last seconds of the video (09:05 to 09:09): paint cans, brushes, a workbench, power tools. One repeats a row from pass 1. The author's own observation is that items near the end are less accurate than those at the start; a second look aimed at the tail is the cheap answer.

**There is no ground truth.** 69 rows is a count, not a recall. Nobody listed what was really in the house, and Bourke names better evaluation as future work.

**The key mechanism in code.** This is the continuation test, from cell 84 of the [Kaggle notebook](https://www.kaggle.com/code/mrdbourke/keeptrack-use-gemini-to-keep-track-of-anything):

```python
# Get the last timestamp of the last detected item
last_timestamp = df_1.iloc[-1].timestamp

# Conver the last timestamp to seconds
last_timestamp_seconds = timestamp_to_seconds(timestamp=last_timestamp)

# ...

if (video_length_seconds > last_timestamp_seconds) or ("MORETIMESTAMPSTODO" in model_response_1_with_cache.text):
  print("The prompt must go on!")
else:
  print("All timestamps in the video have been covered!")
```

- The first two statements read the timestamp of the last CSV row and convert it to seconds (538 in the saved run).
- The first half of the condition compares it with the true length that OpenCV measured (561.27 s). This is the valuable half: a fact the model cannot get wrong.
- The second half checks the model's own flag, which is an opinion.
- The branch only prints. The next cell runs pass 2 whatever the answer. In a production version this becomes a loop with a tolerance, because the last item almost always precedes the last frame, so a strict `>` never stops.

Validation follows the same "facts first" order. Plain Python cuts the CSV out of its tags and counts fields per row; only if a row is malformed is a second Gemini call asked to fix it, with the exact row errors in the prompt. In the saved run all three outputs passed and the fixer never ran.

**Why CSV and not JSON.** JSON repeats every column name on every row. On 14 synthetic fields Bourke estimates (characters divided by four) 3,924 tokens for 100 CSV rows against 10,900 for JSON, 2.78 times more, and past the output cap. It is a length calculation, not a quality test, and he says so.

**The cost experiment.** This is the most useful table in the hackathon:

| Setup | Input + output | Cached reads | Storage | Total, USD |
| --- | --- | --- | --- | --- |
| One pass, no cache | 0.0284 | 0 | 0 | **0.0284** |
| One pass, 2-hour TTL | 0.0038 | 0.0062 | 0.3311 | **0.3411** |
| One pass, 15-minute TTL | 0.0038 | 0.0062 | 0.0414 | **0.0514** |
| Three passes, no cache | 0.0835 | 0 | 0 | **0.0835** |
| Three passes, 15-minute TTL | 0.0090 | 0.0186 | 0.0414 | **0.0690** |

For one pass, a cache is a loss: 1.81 times dearer at 15 minutes and 12 times at two hours, where storage is 97% of the bill. For the three passes he actually ran, it is 17% cheaper. If the first write is billed at the normal rate (0.0248 USD here), the cached total becomes 0.0939 and the sign flips to 12% dearer. His rule of thumb, "more than two" queries, matches the toy's query 3 at 15 minutes; with a billed write it becomes "more than three".

**What failed.** Asking for bounding boxes in the same video pass: "boxes were all over the place or the model outputted the same box for every item". The fix was one dedicated call per still frame. Items on screen for under a second are missed, because Gemini samples one frame per second.

**Assessment.** The gain comes from decomposition, not from the long window: extract, continue, review is worth copying for any extraction over a long input, and it costs seven cents. It is fragile in two places. The configured temperature of 0.5 was silently dropped on the cached model (the printed object shows an empty config), so the run used defaults; and the stop condition trusts a flag the examples nearly dictate. Compared with FrameCut's agent, it is simpler and far better measured. The project outlived the contest: Bourke's [video page](https://youtu.be/dbDgcFnlZlE) now points to an [iOS app](https://keeptrack.app).

### FrameCut: chat in, overlays out

**What it is.** You type "add a title and count the cars"; the video comes back edited. The model never touches a pixel. It writes structured blocks, and `ffmpeg-python` draws them. One request goes through five steps (cells 26 and 35):

1. **Get the video.** Try to create a 20-minute context cache on Gemini 1.5 Pro; if that fails, because the video is under 32,768 tokens, fall back to the plain uploaded file. That failed attempt *is* the length router; there is no explicit check.
2. **Classify the request** with Pro: an edit, an opinion, a correction of an earlier edit, or a clarification. If the chat history already holds the answer, video analysis is skipped.
3. **Analyse the video** with Pro into a JSON timeline of events with timestamps and counts.
4. **Generate blocks** from timeline, canvas size, time range and history.
5. **Suggest follow-ups** with Flash.

The contract between the language model and the renderer is this small schema ([notebook](https://www.kaggle.com/code/kyle1373/framecut-a-natural-language-video-editor), cell 23):

```python
class OperationParams(BaseModel):
    """Parameters for editing operations returned by Gemini"""
    xcoordinate: int
    ycoordinate: int
    startTime: float
    endTime: float
    color: str
    size: float
    text: str

# ...
class OperationBlock(BaseModel):
    """An editing operation returned by Gemini"""
    type: Literal["Operation"]
    name: str
    params: OperationParams
    label: str
```

Every field is something a renderer can check: position inside the canvas, size between 20 and 72, a start and an end. Two details matter. `name` can only be `add_text` in this notebook, so "natural language video editor" means "natural language captioner" here; cuts, effects and audio are absent. When a user in their log typed "Make the dog glow", the model placed a sparkle emoji near the dog for 10.9 seconds. And the time bounds are requested in the prompt but never validated in code.

**The benchmark.** The team timed three request types on a 6-minute, 106,799-token interview:

| Model | Cache | Opinion | Edit | Correction |
| --- | --- | --- | --- | --- |
| 1.5 Pro | no | 35.86 s | 56.55 s | 28.31 s |
| 1.5 Pro | yes | 35.95 s | 86.27 s | 27.63 s |
| 1.5 Flash | no | 12.56 s | 20.37 s | 7.12 s |
| 1.5 Flash | yes | 22.54 s | 51.73 s | 22.19 s |

![FrameCut's latencies on a 106,799-token video: caching slowed Pro's edit from 56.55 to 86.27 seconds and Flash's from 20.37 to 51.73](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-4.webp)

The authors found it "very surprising that context caching resulted in a significant slowdown". Their conclusion, Flash without a cache, is the right product choice on these numbers. But "caching is slow" is not a safe reading, because the two paths do different work:

```python
                # Use the model with context cache if available
                if isinstance(video_resource, genai.caching.CachedContent):
                    model = genai.GenerativeModel.from_cached_content(
                        cached_content=video_resource
                    )
                    print("Using model with context cache")
                else:
                    model = self.model_flash
                    print("Using model without context cache but with analysis results")
```

This is step 4 (cell 26). With a cache, block generation runs on the cached Pro model with the whole video attached. Without one, it runs on Flash with *only the text timeline*. So a cached edit reads the video twice and an uncached edit reads it once. If the benchmark used this code, part of the extra 29.72 seconds on Pro is a second video read, not cache overhead. The opinion column is the fairer test, one video call each way: Pro is unchanged (+0.09 s), Flash is 1.8 times slower. The rows mixing Flash with a cache came from a variant the notebook does not show, and each cell is a single timing with no spread.

**Assessment.** The transferable idea is the narrow contract: a language model proposes parameters, deterministic code validates and executes. The transferable warning is that an A/B test must hold everything else constant. Why it won, in my reading, is product shape: a working demo, 118 waitlist sign-ups, and an output anyone can judge in seconds. The judges called it "a compelling vision for a complete product in just a single month". A competitor in the announcement thread complained that the notebook only captions, and the code agrees. What came next is instructive: the team became [Mosaic](https://mosaic.so), a Y Combinator company, and in its [2025 launch post](https://news.ycombinator.com/item?id=45980760) the founders say they dropped chat as the main interface because it was "a bottleneck rather than an accelerant" for heavy users.

### Sports Sponsorship: counting seconds on screen

**What it is.** For each brand visible in a broadcast, how many seconds was it on screen, in what kind of advert, from which industry and country? The inputs were two YouTube highlight reels (F1 Las Vegas 2024, 494 s; an NBA game, 597 s) and a 20-minute clip of Portugal against Spain in 2018. Gemini 1.5 Flash gets one call per video and must answer in a typed schema ([notebook](https://www.kaggle.com/code/oleksandrarsentiev/exploring-sports-sponsorship-ad-exposure-analysis), cell 9):

```python
class AdDisplayInfo(TypedDict):
    brand_name: str
    total_sec_displayed: int
    ad_type: Literal["on-site", "player", "broadcast", "other"]
    industry: Literal[
        "financial services",
        # ...
        "other"
    ]
    country: str
```

The closed vocabularies (four advert types, eleven industries) are what make the output chartable without cleaning. The weak field is `total_sec_displayed: int`. The model must find every appearance, time it, and add the times up, all inside one integer. When the integer is wrong, nothing shows where.

The author then caches the F1 video and re-asks about four brands one at a time. This is a useful check, but it measures *consistency*, not correctness: the same model looks at the same video again.

**What broke.** Two things, both reported honestly. The planned input was the full match, 1 h 40 min and about 1.7M tokens; it died on 503 and 504 timeouts, and it would not have fitted Flash's 1M window anyway. And durations wobble: the author's example is one brand at 15 seconds in one response and 10 in another, with lower temperature helping only "slightly".

![One brand on the car and on the helmet at the same moment: adding every interval gives 17 logo-seconds, merging the overlaps gives 12 seconds of screen time (times illustrative)](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-36.webp)

There is a third problem the notebook does not discuss. Its worked example teaches the model that 180 seconds on the car plus 60 on the helmet is 240 seconds of "player" exposure. If both are visible at once, that counts logo-seconds, not screen time. The author's own proposed fix solves both issues: ask for intervals and do the sum in code. It takes a few lines:

```python
# Toy: screen time from intervals. The times are invented, one brand in one clip.
car, helmet = [(90, 94), (110, 117)], [(92, 95), (112, 115)]   # seconds, start and end

def total(iv):
    return sum(e - s for s, e in iv)

def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))   # overlap: extend, do not add
        else:
            out.append((s, e))
    return out

print("logo-seconds (car + helmet):", total(car) + total(helmet))
print("screen time (merged):       ", total(merge(car + helmet)), merge(car + helmet))
```

```console
logo-seconds (car + helmet): 17
screen time (merged):        12 [(90, 95), (110, 117)]
```

**Assessment.** The winning part is the question: a clear buyer and an answer with units. The host praised "the novel approach to extracting marketing insights from video content". The method is a first draft. The final settings also undercut the check: a later cell overwrites the configuration, so the football run and the F1 re-queries ran at temperature 1 while the original F1 pass ran at 0.2. And with no TTL set, the cache lived for the default hour; by my arithmetic the four cached queries cost about 0.17 USD against 0.09 without a cache. Take the schema and the interval idea; leave the integer.

### Process Documentation: one recording, three documents

**What it is.** Robotic-automation projects start with a Process Definition Document, and nobody likes writing one. Here an expert records the screen while narrating a mock credit-offer process, and Gemini 1.5 Flash writes the paperwork:

1. **Document.** One video call returns JSON: name, description, a table of applications, numbered steps, exceptions. `python-docx` renders it into Word.
2. **Flowchart.** A second call receives only the step list from call 1, not the video, plus a full example of Draw.io XML, and returns a diagram file.
3. **Onboarding Q&A.** The recording is cached for 60 minutes and ten questions are asked against it. No transcript, no chunking, no retrieval index: the video is the knowledge base.

![One narrated screen recording becomes a Word process document, a Draw.io flowchart and cached onboarding Q&A](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-11.webp)

The best idea is in the output contract ([notebook](https://www.kaggle.com/code/futureofworkchannel/building-process-documentation-from-video-with-ai), cell 8):

```python
  "list_of_steps": [
    {
      "group_name": "[Description of the group of steps]",
      "numbering": "1.0",
      "time_stamp": "[Timestamp from the video when this step is executed]",
      "sub_steps": [
        # ...
      ]
    }
  ],
  # ...
  "clarifications": [
    "[Required clarification or question]",
    # ...
  ]
```

`time_stamp` makes every step auditable: a reviewer jumps to the second it came from. `clarifications` gives the model a legitimate place to write "I could not see this", which is a cheaper guard against invention than any instruction not to invent.

**The numbers, checked.** The headline is 14 hours of video for 1 USD. At 258 to 290 tokens per second and the under-128k price, 14 hours costs 0.98 to 1.10 USD, so the claim holds for short clips. Above 128k tokens per prompt (about 7 minutes of video) the price doubles and it is 2.19 USD; the notebook's own half-hour example falls there.

The caching claim ("significantly reduce the cost") does not survive a reading of the chart function in cell 21. It charges the cached-token rate once, on question 1, and never again, although every question re-reads the cache. Billing ten reads and one hour of storage, input side, per 1M video tokens:

| Model and tier | 10 questions uncached | Author's formula | All reads billed |
| --- | --- | --- | --- |
| Flash, up to 128k | 0.75 | 1.02 | **1.19** |
| Flash, over 128k | 1.50 | 1.04 | **1.38** |
| Pro, up to 128k | 12.50 | 4.81 | **7.63** |
| Pro, over 128k | 25.00 | 5.13 | **10.75** |

(USD; my recomputation from the published prices.) Pro caching pays clearly. Flash caching barely pays on long clips and loses on short ones, exactly as the break-even chart predicts for a one-hour TTL and ten queries. The clip used was the short "Offer Acceptation" recording, a tenth of the full file's size, so the losing row may well be the one that applied.

**Assessment.** It won, I infer, by solving a boring and expensive problem with files a manager already uses. The document step transfers directly. The flowchart does not: the author says its quality "is far from what is desired", and because it is built from the step list, any error in call 1 carries over silently. No output is scored: the ten answers sit beside ten reference answers with no grade.

### Did caching pay? Three answers, one formula

FrameCut found caching slower, KeepTrack found it 17% cheaper, Process Documentation claimed "significantly" cheaper. These are not contradictions. Cost depends on query count and TTL: three passes in 15 minutes is just past break-even, ten questions in an hour is near it, four brand queries in a default hour is a loss. Latency is separate: KeepTrack's one timing is 41% faster with a cache (52.38 against 88.29 seconds), FrameCut's is slower, and FrameCut's cached path does more work. With single timings on both sides, nobody in this contest measured cache latency well.

### The honorable mentions worth your time

Eight entries were named without a prize. Two contain the best science in the event.

**[From Prompt to Pull Request](https://www.kaggle.com/code/spitfire2nd/from-prompt-to-pull-request-benchmarking-gemini/notebook)** (spitfire2nd) asks whether a model can work on a library it does not know if you hand it the whole repository. The code of Melt UI, a Svelte component library, is trimmed to about 900,000 tokens by dropping lock files and dependencies, then cached. Twelve tasks are run on **Flash** and checked by hand. My tally from the evaluation cells:

| Category | Tasks | Did the job | Pattern |
| --- | --- | --- | --- |
| Write new components | 4 | 2 | Fails as the code gets longer (8 and 10+ lines to fix) |
| Debug user code | 2 | 2 | Correct diagnosis and fix, zero edits |
| Documentation | 3 | 2 | One ignored the actual request |
| Real GitHub issues | 3 | 1, plus 1 partly | Finds the right file, then patches the symptom |

The lesson: long context buys *finding and explaining*, not *writing*. The needle test agrees. Ten facts are hidden at different depths and must all be returned in one call. Pro was near perfect; Flash, tried when the author hit Pro's daily limit, fell to 46.67%. An early run found only one or two needles, and the cause was a bug that passed the wrong file. That is a good reminder to test the harness before blaming the model.

**[GitHub Profile Chat](https://www.kaggle.com/code/blackbigswan/github-profile-chat-analysis-and-insights)** (blackbigswan) found the most transferable failure: above about 100,000 input tokens Gemini struggled to emit valid nested JSON, chunk-and-reassemble failed, and it was far more stable when asked for "a single big analysis" than for "a list of analyses".

The others, briefly:

- *Wikipedia Video Director* (jobro1234) has the best token accounting: 34 images at exactly 34 x 258 = 8,772, a 403-second clip predicted at 118,885 and measured at 116,230, 197,888 in total, with the cache used to continue timed-out scripts.
- *Patent Analysis* (karnikakapoor) pre-filters with TF-IDF before caching about 323,000 tokens per analysis. *Storyboard Sculptor* (kavisekar) drew its own 54-scene storyboard as test data.
- *PODcast PROfessor* (abikalmukhiya) caches raw audio but fails beyond about two hours. *YouTube Actionable Insight Generator* (mechallenge) caches a channel's comments on Pro. *AI VTuber as Game Master* (feuera1225) runs a stateful game loop, with caching claimed but absent from the code.

**Why the four won (my inference).** All four used video and an output a non-expert would open, and all four called the cache in code. Rigour did not decide it: the best benchmark and the best accounting were honorable mentions.
## 4. AI Assistants for Data Tasks with Gemma: Gemma 1 at work

### What made it hard

Gemma 1 was weak at the named tasks. The pretrained 2B repeats itself, the instruction-tuned 2B "has no idea what it's doing" in an agent loop, and asked for a schema it called gravitational-wave data "computer vision". Kaggle's GPUs have 16 GB each, so a 7B model beside a second model had to run in 4-bit.

### Winners table

| Category | Team | Project | Fine-tune | Retrieval | The visible extra |
| --- | --- | --- | --- | --- | --- |
| Teach DS concepts | sitaberete | [Build AI Agents With Google's LLM Gemma](https://www.kaggle.com/code/sitaberete/build-ai-agents-with-google-s-llm-gemma) | QLoRA r8, published | FAISS over Wikipedia | Gemma 7B as a router, quizzes |
| Python Q&A | davidtroxellucla | [PyGEM](https://www.kaggle.com/code/davidtroxellucla/pygem-a-chatbot-for-python-questions-using-gemma) | LoRA r16, published | Chroma, top 1 | ROUGE at three stages |
| Summarise writeups | toshik | [Gemma meets LangChain](https://www.kaggle.com/code/toshik/gemma-meets-langchain-summarize-kaggle-writeups) | MindGemmap, published | none (map-reduce) | Text to mind-map model |
| Explain writeup concepts | nghihuynh | [Unleashing Gemma's Power by Prompt Engineering](https://www.kaggle.com/code/nghihuynh/unleashing-gemma-s-power-by-prompt-engineering) | none | none (whole writeup pasted) | Self-evaluation, Streamlit app |
| Kaggle platform Q&A | vbookshelf | [KaggleBot](https://www.kaggle.com/code/vbookshelf/kagglebot-gemma-7b-it-rag-w-few-shot-prompting) | none | FAISS plus rerank | 25-question manual evaluation |

Each won 10,000 USD. The numbers below come from the notebooks' public run logs, which the downloaded files leave out.

### PyGEM: the ablation the judges named

**What it is.** A Python question-answering bot on the 2B instruction model. Four question sets are pooled, and here is the unusual move: **90% of every set goes into the retrieval database, and only 10% is kept for training and testing**. Three Python textbooks join the database, which ends up with 92,885 chunks of 300 characters. For each question the single best chunk is put in the prompt. LoRA (rank 16, learning rate 8.5e-4, 375-token inputs) then trains on prompts that already contain their retrieved chunk. After removing 400 test and 600 validation questions, my count leaves 1,745 training prompts (the author says "around 2000"), and about 90% of the pool is one public set, `python-codes-25k`.

The split is a compute compromise: retrieval is cheap to fill, training is not. The same questions become *memory* on one side and *style lessons* on the other.

**The ablation.** ROUGE-L measures word overlap with a reference answer in order. On the same 400 held-out questions:

| Stage | Precision | Recall | F |
| --- | --- | --- | --- |
| Base 2B | 0.144 | 0.488 | 0.193 |
| Base + retrieval | 0.210 | 0.429 | 0.234 |
| Fine-tuned + retrieval | 0.440 | 0.433 | **0.405** |

![PyGEM's ROUGE-L at three stages: precision climbs from 0.144 to 0.440 while recall slips from 0.488 to 0.433](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-31.webp)

Tuning brings 0.171 of the 0.212 total gain, retrieval 0.041. (The author's text says retrieval added 0.02 to 0.03; that matches an older run whose screenshot is still in the notebook.) The two columns say more than F does. **Recall did not improve; precision tripled.** The base model already covered the reference but buried it in chatter. Tuning taught it to be brief in the house style.

You will not see this in the notebook, because its labels are swapped. The library expects `score(target, prediction)` and cell 20 passes them the other way round:

```python
    scorer = rouge_scorer.RougeScorer([rouge_type])
    all_recall = [scorer.score(y_hat[idx],y_true[idx])[rouge_type].recall for idx in range(len(y_hat))]
```

`y_hat` is the model's answer, sitting in the target slot, so what is called recall is precision. F is symmetric and unaffected. The table above has the labels corrected.

**A toy to see it.** The same effect in three made-up answers:

```python
# Toy: ROUGE-L on made-up answers. Shows why brevity raises precision, and F with it.
def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]

def rouge_l(pred, ref):
    p, r = pred.lower().split(), ref.lower().split()
    l = lcs(p, r)
    return l / len(p), l / len(r), 2 * l / (len(p) + len(r))

ref = "use a list comprehension to build the new list in one line"
answers = {
    "rambling": "sure here is a detailed answer to your question about python lists . first "
                "note that there are many options . you can use a list comprehension to build "
                "the new list in one line . let me know if you would like to see more examples "
                "or learn about loops and generators and when each of them is the right choice",
    "short":    "use a list comprehension to build the list",
}
for name, ans in answers.items():
    p, r, f = rouge_l(ans, ref)
    print(f"{name:9s} precision {p:.2f}  recall {r:.2f}  F {f:.2f}")
```

```console
rambling  precision 0.19  recall 1.00  F 0.32
short     precision 1.00  recall 0.67  F 0.80
```

The rambling answer contains the whole reference and scores less than half as well as the short one.

**Assessment.** The host singled out the before-and-after ROUGE, and the format deserves copying: same questions, one row per stage. It has one missing row, *fine-tuned without retrieval*, so nobody can say whether retrieval still helps after tuning. And ROUGE rewards wording, not working code. SCAPPY, an honorable mention below, ran the generated code instead and is the better measurement.

### KaggleBot: retrieval done carefully

**What it is.** vbookshelf answers questions about Kaggle from 14 text files, copied and split by hand into 187 chunks: one idea per chunk, each prefixed with its source. Retrieval has two stages. A small embedding model finds the 20 nearest chunks in a flat FAISS index. Then a **cross-encoder**, which reads the question and a chunk together instead of comparing two separate vectors, rescores those 20 and keeps three. Gemma 7B in 4-bit answers from those three, after three worked examples in the prompt. Nothing is fine-tuned.

![For "Who is the CEO of Kaggle?" the right chunk ranks sixth in vector search and first after reranking, where only the top three are kept](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-34.webp)

The worked query shows why the second stage exists. Vector search puts five other staff profiles above the CEO's: they are all short texts about people at Kaggle, so their vectors sit close together. The reranker scores the right one 9.22 and the runner-up 4.72. With three slots, the answer would have been cut without it. Without any retrieval, Gemma named Jeremy Howard. This is one query, not a retrieval metric.

**The evaluation.** Twenty-five questions, run end to end and shown in full. The author counts 22 correct. Checking the outputs against his corpus I get 21: nineteen correct, two proper refusals, and four errors. The errors teach more than the score:

- *"Who used to work at Microsoft?"* returned "Andrew, Brandon, and Prathamesh". The corpus has four such people. Andrew is not one of them: he leaked in **from a few-shot example**. And four people in four chunks can never fit in three slots. List questions break top-k retrieval.
- *"Are there any foodies?"* repeats a sentence from a few-shot answer word for word.
- Changing "there" to "their" in a question about cats added a dog owner to the answer, with the same chunks retrieved.

A final rule in code detects Gemma's stock refusal and swaps in a clean sentence (cell 97, trimmed):

```python
    text1 = 'I cannot answer this question'
    if text1 in response:
        revised_response = "Sorry, that information is not available."
    elif response.startswith("Sure"):
        colon_pos = response.find(":")
        if colon_pos != -1:
            revised_response = response[colon_pos+2:]
```

The author chose rules over more prompting because "often when you fix one thing you break something else".

**Assessment.** The host was "really impressed" by its accuracy and by "how well it knew when to decline". Refusal was tested on two questions. The author is more careful than the host: retrieval is "robust", generation "is not robust". That is the right split. Hand-made chunks and a reranker transfer to any small corpus, and few-shot examples need fictional names so that a leak is easy to spot. For how rerankers are trained, see the [reranker models post](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies).

### sitaberete: the agent that became a router

**What it is.** A long tutorial, about 8,900 words of prose with quizzes, that builds a "Data Science Instructor Crew": a Coder, a Librarian, and an agent in charge. Three 4-bit models share one GPU: Gemma 7B as the agent, a tuned 2B as the Coder, and a stock 2B that writes the Librarian's answers.

**The Coder.** QLoRA at rank 8 on 181 examples. About ten were seeded with Gemini, the rest drafted by Copilot autocomplete and reviewed by hand. Public sets were rejected because they teach task code, not *explained* code. The run is tiny: **11 optimizer steps in 175 seconds**. There is no comparison with the base model, and the author says good prompting of the stock model "can give pretty good results".

**The key trick: remove the loop.** The first version was a ReAct agent, which alternates thinking, calling a tool, and reading the result, with three tools. It picked sensible tools and then failed to use them. Asked for a house-price predictor, it called the Coder and told the user to "follow the steps outlined in the code above", which the user never sees. Prompt changes did not help. The fix is one flag (cell 95):

```python
@tool(return_direct=True) # Return answer directly to the user
def data_science_concept_definitions(query:str) -> str:
    """This tool contains definitions of data science concepts. Use this tool for theoretical questions. Don\'t rely on this tool for programming/code implementation tasks. The input is a query"""
    
    query = query.removesuffix(stop_word) # The agent was including the stop word
    return librarian.invoke(query)

# ...

programming_tool.return_direct = True # Return answer directly to the user
```

`return_direct=True` ends the loop as soon as a tool answers and sends that answer to the user. The 7B now makes one choice, theory or code, and writes nothing. `removesuffix` cleans up its habit of leaking the stop word into the tool input.

![Before: a three-tool ReAct agent gave incomplete answers. After: Gemma 7B-it only routes to a tuned coder or a RAG generator; the shipped version retrieves from Wikipedia only](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-12.webp)

The Librarian changed too. Chunks of the Python Data Science Handbook drifted with small rewordings, so the final version searches 7,377 short Wikipedia summaries, one per article, with no splitting.

**Assessment.** The router is the lesson that aged best: when a model cannot run a loop, give it one decision. The evidence is thin, three shown prompts and no routing accuracy, and the host's praise was as much for the teaching ("an excellent learning resource") as for the design. The author agrees that parts have dated: in December 2026 he called the methods in need of updates and promised a second version. For the wider design space, see [retrieval-augmented agents](/blog/machine-learning/ai-agent/retrieval-augmented-agents).

### toshik: map-reduce summaries and a model that draws

**What it is.** The most-voted of the five. The notebook gathers top solutions from a public link list, matches them to writeup texts and scores, and digests each with Gemma 2B. A writeup is cut into 1,000-character chunks; each is summarised (map); the summaries are summarised (reduce). For each competition, up to ten such summaries go back into Gemma for an overview and a comparison table. On a TPU, one competition takes under a minute once warm.

The visible extra is **MindGemmap**, a tuned 2B that turns a summary into a diagram. The trick is in the output format (cell 41):

```python
def create_mindmap(solution_md):
    dot_file = mind_gemmap.generate(f"""Generate a dot file to create a mindmap from the following text:

TEXT: {solution_md}

DOTFILE:
""", max_length=4096).split("DOTFILE:", 1)[1]
    try:
        graph = graphviz.Source(dot_file, format="png")
        display(graph)
    except:
        print('Failed to generate the mind map for this solution :(')
    return
```

A text model cannot draw, but it can write DOT, the plain-text language of Graphviz. The renderer doubles as a validator: malformed output raises an error and is reported. All nine maps in the public run rendered, with about ten nodes each.

![Map-reduce over 1,000-character chunks into one summary, and MindGemmap turning text into a mind map (node text illustrative)](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-14.webp)

**Where it breaks.** There is no evaluation, so I read the outputs. In the OTTO recommender summaries, "LB", which on Kaggle means leaderboard, became "landing page rank", and that invention then appeared in the comparison table as the solution's focus. The same table lists "LightGBM for image classification". A location-matching contest acquires "sentiment analysis". This is how map-reduce fails: every later step reads the earlier summary, never the source, so an error is promoted rather than corrected.

**Assessment.** Choosing a text format that already has a renderer is an excellent, reusable idea. The digests need a check against the source. The tune cannot be judged: neither its data nor its settings were published, and a rival who earned an honorable mention [asked in the winners thread](https://www.kaggle.com/competitions/data-assistants-with-gemma/discussion/499090) how "open" had been scored, "since I can't replicate his fine-tuning process because the dataset is not published". The host's reply did not address the dataset.

### nghihuynh: two drafts, one judge, and a misleading doubling

**What it is.** No tuning and no index. The user picks a Kaggle writeup, and the *whole text* goes into the prompt. For each question the model writes two answers, one with the writeup and one from memory; a third call shows it both and asks which is more relevant (cell 50, trimmed):

```python
            context_answer = self.context_lm.predict(question=request, 
                                                     context=clean_text)
            general_answer = self.general_lm.predict(question=request)
            
            final_answer = self._evaluate_text(request=request,
                                               context=clean_text,
                                               context_ans=context_answer, 
                                               general_ans=general_answer)
            match = re.search(r"A", final_answer)  # Search for "A"
```

This is the self-evaluation the host praised. The idea is sound: a grounded draft can be too narrow, an ungrounded one can be wrong. The last line undermines it. It accepts a capital "A" anywhere, so a verdict of "Answer: B" selects draft A.

**The prompt experiment.** Zero-shot against one-shot (one worked example in the prompt), extracting key techniques with the 4-bit 2B:

| Metric | Zero-shot | One-shot |
| --- | --- | --- |
| BLEU (single words) | 0.064 | **0.124** |
| ROUGE-L precision | **0.333** | 0.222 |
| Jaro-Winkler similarity | 0.333 | 0.335 |
| Gemma's own rating | 0.720 | 0.750 |

The notebook concludes that one-shot is "a more effective strategy". It mentions that BLEU doubled and not that ROUGE fell by a third. And the test set is *one writeup*, although the prepared reference file holds twenty.

BLEU is word precision times a penalty for answers shorter than the reference. Recomputing both parts from the printed texts shows what happened:

![BLEU split into its parts: matching words fall from 41 to 26 percent while the length penalty eases from 0.156 to 0.472, so the longer answer scores double](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-32.webp)

The one-shot answer is 80 words instead of 49, closer to the 140-word reference, so its penalty is milder. A *smaller* share of its words match. The extra lines include "Some Luck" and "Try Our Best", which are not techniques.

**Assessment.** The two-draft pattern transfers if you make the judge answer in a strict format. The metric lesson transfers further: when one number doubles and its neighbour falls, open the outputs. The Streamlit app is a prototype: its description and technique table call Gemma, but in the [published code](https://www.kaggle.com/datasets/nghihuynh/gemmabot) the chat box returns one of three canned greetings.

### The honorable mentions worth your time

**[SCAPPY](https://www.kaggle.com/code/kyushikmin/building-self-critic-python-agent-with-gemma)** (kyushikmin) has the best evaluation in the event. One Gemma 7B carries two small QLoRA adapters: the first writes Python, the second reads the code with its execution result, judges it pass or fail, and rewrites it, up to three times. It runs on 500 problems of the public MBPP benchmark, where code must pass tests:

| Model ([source](https://huggingface.co/gcw-ai/gemma-scappy-qatar-adapter)) | Passes the tests |
| --- | --- |
| Gemma 7B, stock | 44.4% |
| Gemma 7B, tuned | 48.4% |
| **SCAPPY (tuned + self-critic)** | **50.6%** |
| CodeLlama-Python 7B / 13B | 47.6% / 49.0% |
| WizardCoder 15B | 51.8% |
| GPT-3.5 | 52.2% |

Tuning adds 4.0 points and the critic 2.2. The critic also lifts code that runs without error from 93.2 to 96.6%. In counts, 17 more programs run and 11 more pass, so part of the repair only turns a crash into a wrong answer. The rows other than the two tuned ones are quoted from other papers, so prompts may differ.

**[KaggleQA](https://www.kaggle.com/code/penpentled/kaggleqa-react-with-kaggle-api)** (penpentled) solved the problem that made sitaberete retreat. It runs a ReAct loop over the live Kaggle API. Stock Gemma 2B failed at it, Gemini managed, so the author collected Gemini's traces and **tuned Gemma on them** with LoRA in 4-bit. That is knowledge distillation: a small model copies the *procedure* of a large one. Only worked examples are shown, no success rate. With sitaberete it makes a neat pair of answers to "my model cannot run a loop": remove the loop, or teach it.

The rest, briefly:

- **Fine-tune plus retrieval.** hserdaraltan compares untuned, LoRA, and LoRA with Pinecone retrieval; tarique7 tunes on about 2,000 pairs with FAISS; ianakoto tunes 7B on 8 TPU cores on synthetic questions aligned with forum questions.
- **Prompting.** woosungyoon ensembles three answers and chains refinements; jacoporepossi compares three ways of summarising long text (all at once, map-reduce, running refinement); astura catalogues failures and finds that question-style prompts beat a schema.
- **Stronger base.** inoueu1 found that none of its fine-tunes beat stock CodeGemma 7B and shipped that.
- abireltaief's notebook returned HTTP 403, so nothing about it is verified. The mid-point round also named lucamassaron's from-scratch retrieval system with a gemma.cpp path for CPU-only devices.

**Why the five won (my inference).** Each carried one extra that the host's citation names: the router, the ROUGE stages, the mind-map model, self-evaluation plus an app, a full manual evaluation. SCAPPY and KaggleQA had the stronger techniques. The visible extra beat the better experiment, twice in this event and again in Long Context.
## 5. Unlock Global Communication with Gemma: five ways to teach a language

### What made it hard

Gemma 2 already knew some of every eligible language. The Italian and Ancient Chinese notebooks name the same failure: **the base model drifts into English** in the middle of a reply, or invents words. Fixing that without breaking general skills is a forgetting problem. The second difficulty is measurement. Few of these languages had a ready benchmark, so teams built or sampled their own, and that is where most of the trouble in this section comes from.

### Winners table

| Place | Team | Language | Sizes | Tuning | Headline reported result |
| --- | --- | --- | --- | --- | --- |
| 1st | Alfaxad Eyembe, Mrina Eliseus: [Gemma 2 Swahili](https://www.kaggle.com/code/alfaxadeyembe/introducing-gemma-2-swahili) | Swahili | 2B, 9B, 27B | LoRA; QLoRA for 27B | MMLU sample, 2B 15.00 to 34.17% |
| 2nd | Justin Yang (zake7749): [Kyara](https://www.kaggle.com/code/zake7749/kyara-retrieval-augmentation-for-llm-fine-tuning) | Traditional Chinese | 2B, 9B | Full SFT, then full DPO | TMMLU+, 9B 54.77 to 59.87 |
| 3rd | Taha Alselwi: [ArGemma](https://www.kaggle.com/code/tahaalselwii/fine-tuning-gemma-for-arabic-argemma) | Arabic | 2B, 9B | LoRA r8, one adapter per task | Custom BLEU, 9B 0.4788 to 0.7714 |
| 4th | [Stefano Fiorucci (anakin87)](https://www.kaggle.com/code/anakin87/post-training-gemma-for-italian-and-beyond) | Italian | 2B, 9B | Spectrum partial fine-tune; DPO | Open ITA average, 9B 63.41 to 66.79 |
| 5th | Shiner (judith007): [Ancient Chinese Expert](https://www.kaggle.com/code/judith007/ancient-chinese-expert-gemma2-chatgpt/notebook?scriptVersionId=216814746) | Classical Chinese | 2B, 9B | LoRA r128 | Beats ChatGPT on 4 of 5 ACLUE categories |

(SFT is supervised fine-tuning on example answers; DPO, direct preference optimisation, trains on pairs of better and worse answers.) All five places paid 30,000 USD. The host ranked them without giving reasons, and [Google's recap](https://developers.googleblog.com/en/unlock-global-communication-gemma-projects/) gives only a short description of each.

![Base and tuned scores for the language winners, with test sizes attached: gains in blue, falls in red](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-33.webp)

### 1st: Gemma 2 Swahili, a family of models

**What it is.** The winner is a suite, not a single model: a 2B "preview" given continued pretraining on raw Swahili text, plus instruction-tuned 2B, 9B and 27B models. The five training and evaluation notebooks and five PDF reports are on [GitHub](https://github.com/Alfaxad/gemma2-swahili-models) with their outputs saved, which makes this the best-documented entry of the fourteen. It also means we can check it.

**The data.** Two public sets. Inkuba-Mono is a large corpus of plain Swahili; the team drew one million lines at random (60.7M tokens) for the preview. They profiled lengths first: the median line is 41 tokens and the 95th percentile 151, so a maximum length of 256 wastes little. The instruction models use the 67,017 Swahili pairs of [Bactrian-X](https://arxiv.org/abs/2305.15011) (16.3M tokens, 243 per pair on average), at a maximum length of 2,048.

**The training runs.** The write-up says rank 8 throughout. The logged runs say otherwise, and the logs are what produced the scores:

| | Preview 2B | 2B-IT | 9B-IT | 27B-IT |
| --- | --- | --- | --- | --- |
| Method | LoRA | LoRA | LoRA | 4-bit QLoRA |
| Rank / alpha | 8 / 32 | **6** / 32 | 8 / 32 | **64 / 16** |
| Trainable share | 0.12% | 0.09% | 0.10% | 0.33% |
| Steps (64 sequences each) | 2,500 | **1,000** | 400 | 150 |
| Share of its data seen | 16% | 96% | 38% | 14% |
| Learning rate | 2e-4 | 2e-4 | 2e-4 | 1.5e-4 |
| Logged time, one A100 40 GB | 7 h 36 | 8 h 03 | 9 h 03 | 10 h 35 |
| Loss, first to last logged | 3.67 to 3.01 | 1.92 to 1.51 | 1.87 to 1.25 | 1.80 to 1.21 |

(Bold marks a difference from the write-up, which lists 2B-IT at rank 8 and 2,500 steps and does not state the 27B's rank.) Read it as a budget table: each model got about one night on one GPU, and the number of steps was whatever fitted. The 27B saw a seventh of its data, and most of its loss drop came in the first 50 steps. No validation loss is logged, so whether more steps would have helped is unknown.

**The headline evaluation.** The [benchmarking notebook](https://github.com/Alfaxad/gemma2-swahili-models/blob/main/Notebooks/Gemma2_Swahili_Benchmarking.ipynb) tests each model on 120 Swahili MMLU questions and 200 sentiment texts. The last column asks how often a gap this large would appear if the two models were equally good (Fisher's exact test, my calculation):

| Test | Model | Base | Tuned | Gain | Chance of a gap this big |
| --- | --- | --- | --- | --- | --- |
| MMLU, 120 questions | 2B | 15.00% (18) | 34.17% (41) | +19.17 | 0.1% |
| | 9B | 43.33% (52) | 55.83% (67) | +12.50 | 7% |
| | 27B, 4-bit | 20.00% (24) | 54.17% (65) | +34.17 | below 0.1% |
| Sentiment, 200 texts | 2B | 49.00% | 66.50% | +17.50 | 0.1% |
| | 9B | 83.42% | 86.50% | +3.08 | 40% |
| | 27B, 4-bit | 87.50% | 88.50% | +1.00 | 88% |

![A 120-question sample, one cell per question: 2B 18 to 41 correct, 9B 52 to 67, 27B 24 to 65](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-16.webp)

One number should stop you: the untuned **27B scores 20%**, below the 25% that random guessing earns, and less than half of the untuned 9B. The team noticed, called it the "most surprising observation", and suspected 4-bit quantisation. The scoring code suggests something simpler.

**The key code: how an answer is scored.** From cell 25 of the benchmarking notebook:

```python
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=True,
            temperature=0.3,
            top_p=0.9
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract the predicted answer
        try:
            answer_part = response.split("### Jibu:")[-1].strip().upper()
            predicted_answer = next((char for char in answer_part[:1] if char in ['A', 'B', 'C', 'D']), 'INVALID')
        except:
            predicted_answer = 'INVALID'
```

- The prompt ends with `### Jibu:` ("Answer:") in the team's own template, not in Gemma's chat format.
- `max_new_tokens=1` gives the model exactly one token.
- That token is sampled, not greedy, so a rerun can change the score.
- If its first character is not A, B, C or D, the reply becomes `INVALID` and counts as wrong.

A model that knows the answer but opens with "The answer is B" scores zero. The tuned models were trained on exactly this template; the base models had never seen it.

![Two replies to the same question: "B" is counted, "The answer is B" is cut to one token and marked invalid; below, the invalid share in the logged predictions for each model](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-24.webp)

The notebook logs every tenth prediction. Among those 12 per run, 7 are invalid for the base 2B, 9 for the base 27B, and none for any tuned model. That is enough for a sanity check: suppose tuning taught *no knowledge at all*. What share of parseable replies would explain the base scores?

```python
# Toy, not the team's code. How much of a multiple-choice gain can come from format alone?
# Assume tuning changed NOTHING about knowledge: the base would score like the tuned
# model whenever it opens with a letter. Which share of parseable replies explains the base?
runs = {"2B": (41/120, 18/120, 5/12), "9B": (67/120, 52/120, 12/12), "27B": (65/120, 24/120, 3/12)}
# (tuned score, base score, share of parseable base replies among the 12 logged)

for size, (tuned, base, logged) in runs.items():
    needed = base / tuned
    print(f"{size:>3}: base {base:6.2%}  tuned {tuned:6.2%}  "
          f"parseable share needed {needed:4.0%}  logged {logged:4.0%}")
```

```console
 2B: base 15.00%  tuned 34.17%  parseable share needed  44%  logged  42%
 9B: base 43.33%  tuned 55.83%  parseable share needed  78%  logged 100%
27B: base 20.00%  tuned 54.17%  parseable share needed  37%  logged  25%
```

For the 2B and the 27B, format alone predicts the base score almost exactly. Twelve logged replies is a small sample, so this does not prove that no Swahili was learned. It does mean that the two largest gains in the table are not evidence that it was. The 9B is the only clean comparison, because its base always answered in the right format, and there the gain is 15 questions, borderline by the test above. (One more wrinkle: the 2B and 9B arms draw different random questions for base and tuned.)

**Two denominators in the sentiment test.** The 9B's odd 83.42% is not a multiple of half a point, so it cannot be a score over 200 texts. It is 166 of 199: one reply could not be parsed and was dropped. The 27B goes through a second function that divides by all 200. Its base had five unparseable replies.

![Gemma 2 27B on 200 sentiment texts: dividing by all replies gives a gain of 1.00 point, dividing by parseable replies gives a loss of 1.24](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-26.webp)

Under the rule used for the smaller models, the 27B goes from 89.74 to 88.50%, a small loss instead of a small gain. Neither is distinguishable from zero. The base 27B's strong sentiment score, in the same 4-bit setup, is also the best argument that quantisation did not break it on MMLU.

**What did not improve.** Translation, on 20 sentence pairs:

| Model | BLEU base | BLEU tuned | chrF base | chrF tuned |
| --- | --- | --- | --- | --- |
| 2B | 0.1044 | 0.0975 | 0.4433 | 0.4171 |
| 9B | 0.1726 | 0.1539 | 0.5044 | 0.4911 |
| 27B | 0.1818 | 0.1836 | 0.5391 | 0.5143 |

(Both metrics compare a translation with a reference; chrF works on characters and suits languages with rich word forms, such as Swahili.) chrF falls for all three sizes. The write-up mentions only a slight 9B dip. Twenty pairs, all from one biography where I could read them, are too few to conclude much in either direction.

**An extra trick with no test behind it.** "Adaptive Sentence-Boundary Completion" keeps generating until 90% of the token budget is used, then stops at the next full stop. It hides replies cut off mid-sentence. A likely root cause, from the code, is that the training text never ends with an end-of-sequence token, so the models never learn when to stop. Adding that token is the cheaper fix.

**Why it won (my inference).** The rubric's Useful and Robust criteria are both answered by breadth: four documented models, from a laptop size to a server size, with base-versus-tuned tables for each and every notebook public. No other language entry covered three sizes. Next to 2nd-placed Kyara, Swahili has the weaker method and much weaker evaluation, but a wider and easier artifact, for a language with fewer existing tools. The [co-author's companion notebook](https://www.kaggle.com/code/mrinaeliseus/gemma-2-swahili) carries the same suite.

**Assessment.** What transfers is the operational recipe: profile lengths, fit each size into one night on one GPU, publish the logs. A rank-6 adapter touching 0.09% of the weights reliably changes *how* a model answers in Swahili, which has real value for an assistant. What does not transfer is the claim of +34 points of knowledge. If you copy this evaluation, change three things: score the letter by comparing the probabilities of A, B, C and D instead of sampling one token, use the same questions for both arms, and report the invalid count. The later [Gemma impact hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners) show the same pattern of strong artifacts with thin measurement.

### 2nd: Kyara, looking things up until the question can be answered

**What it is.** Kyara's contribution is a way to manufacture grounded training data in Traditional Chinese. Justin Yang describes learning as walking a graph: a page is a node, a link is an edge, and you keep walking until you understand. The data generator does the same (cells 3 to 25 of the [notebook](https://www.kaggle.com/code/zake7749/kyara-retrieval-augmentation-for-llm-fine-tuning)):

1. **Ask.** An LLM plays a curious student reading an article. It writes a `thought` first and the queries second; the author found the thought-first questions more insightful.
2. **Retrieve.** Related pages are fetched. The notebook demonstrates this with a small FAISS index; the README says the real system used Qdrant.
3. **Rethink.** The LLM fills in four fields, in this order: `judgement`, `evidence` (quotations from the pages only), `is_answerable`, `followup_queries`.
4. **Recurse.** If `is_answerable` is false, the follow-up queries go back to step 2.
5. **Write.** The original article plus the collected evidence become the final answer.

![Kyara's walk in three snapshots: the first pages cannot answer the question, a follow-up query reaches one more page, and then the answer is written with its evidence](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-35.webp)

The field order is the mechanism. Judging before deciding forces the reasoning onto the page, and `is_answerable` is a stop condition the loop can test. Without it, a generator answers from whatever it happened to retrieve first.

**Preference data.** After SFT, DPO needs pairs. Kyara builds about 150,000 from three sources: a reward model picking best and worst from a pool of answers, LLM judges (GPT-4o, Gemini Flash 2.0, DeepSeek V3), and checkable tasks such as maths, where a right and a wrong final answer make the pair. The judge step has the detail worth copying (cell 41):

```python
judge_prompt_ab = judge_template.format(
    prompt=prompt,
    model_a_resp=model_a_resp,
    model_b_resp=model_b_resp,
)

judge_prompt_ba = judge_template.format(
    prompt=prompt,
    model_a_resp=model_b_resp,
    model_b_resp=model_a_resp,
)

ab_judgement = chatter.single_chat(judge_prompt_ab, do_sample=False)
ba_judgement = chatter.single_chat(judge_prompt_ba, do_sample=False)
```

The same two answers are judged twice with their positions exchanged. A pair is kept only if the same answer wins both times. Judges favour a position, and this removes it for the price of one extra call. Pairs whose rejected answer is hopeless are also dropped, because an easy negative teaches nothing.

**Training.** Full-parameter SFT from `gemma-2-2b-it` on one million conversations: 3 epochs, learning rate 2e-5, global batch 256 over 8 GPUs. Then full DPO: 1 epoch at 3e-7, with some SFT loss mixed in (`pref_ftx` 0.85) as an anchor. GPU type and hours are not stated. The [DPO fine-tuning post](/blog/machine-learning/large-language-model/fine-tuning-llm-with-dpo) covers the loss.

**Which model earned which score.** This matters, because the notebook's headline 2B is not the model its recipe produces:

![TMMLU+ scores: the recipe printed in the notebook lifts the 2B from 36.90 to 39.65; the headline 42.57 belongs to an earlier model trained on more data](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-28.webp)

The printed recipe is worth +2.75 points. The +5.67 belongs to Kyara-1.5, which the [README](https://github.com/zake7749/kyara) describes as trained on 3.6 million conversations and then refined on the best 500,000. The lite model's 20,118 answers [are public](https://huggingface.co/datasets/zake7749/kyara-lite-1M-DPO-TMMLUPLUS), and recomputing from them gives 39.65, exactly as reported. It is the only score in this post that can be fully reproduced from published predictions.

| Benchmark | Gemma 2 2B | Kyara-1.5 2B | Gemma 2 9B | Kyara-2.5 9B |
| --- | --- | --- | --- | --- |
| TMMLU+ (Taiwanese exams) | 36.90 | 42.57 | 54.77 | 59.87 |
| of which STEM | 37.45 | 45.24 | 58.12 | 66.98 |
| of which social science | 40.43 | 44.95 | 60.84 | 62.81 |
| MMLU-Redux (English) | 51.94 | 55.44 | **72.82** | 72.57 |
| GSM8K (school maths) | 51.63 | 54.21 | 87.41 | 90.60 |
| MATH level 5 | 4.3 | 8.88 | 19.42 | 28.71 |
| MT-Bench-TW (judged, out of 10) | 6.35 | 7.43 | 7.80 | 8.36 |

Two patterns. Gains are largest in STEM and smallest in social science, the group with most of the Taiwan-specific subjects: the data taught reasoning in Chinese more than it taught Taiwan. And there is a cost the notebook leaves out. For the 9B released a month later, the README shows AlpacaEval with length control *falling* from 48.41 to 38.33, ten points, while that model's MMLU-Redux dip has gone (73.04). A model tuned hard on exam-style data can become a worse conversationalist.

**Assessment.** The recursion with an explicit stop condition is the best idea in the language event, and it applies to any domain with documents and few question-answer pairs. No ablation separates it from the translated data or from DPO, so its share of the gain is unknown. The author's own caveats are the right ones: recursive synthetic data can amplify errors, and bad retrieval raises hallucination. Not everything is open: the weights and preference pairs are, the one-million SFT set is gated, and the full pipeline is not released. Of the five, this is the method I would copy first.

### 3rd: ArGemma, one adapter per task, and a leaking test set

**What it is.** ArGemma shards Gemma 2 9B over the eight cores of a Kaggle TPU and trains **four separate rank-8 adapters**: translation, summarisation, creative writing (stories, dialogues, letters), and "bridging" Classical Arabic to its modern form. All of them use AdamW at 1e-4, batch size 1, and one to three epochs. The author's reason for separate adapters is that shared weight changes across different tasks "could degrade the model's performance". His rule of thumb is to stop before training accuracy passes about 70%, because beyond it the model starts "generating words from another language".

![One Gemma 2 9B base with four task adapters; bridging inputs arrive with three retrieved passages prepended](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-18.webp)

**The key mechanism: retrieval inside the training data.** For bridging, every training example is preceded by its three nearest neighbours from a knowledge base of Quran commentary, proverbs, poetry and a lexicon (cell 58 of the [notebook](https://www.kaggle.com/code/tahaalselwii/fine-tuning-gemma-for-arabic-argemma), comments trimmed):

```python
for query in train_data_RAG:
    query_embedding = bi_encoder.encode(query, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, semantic_search_model, top_k=3)
    hits = hits[0]
    context = "Context: \n"
    for hit in hits:
        context += RAG_knowledge_base[hit['corpus_id']] + "\n\n"
    context += "-------------------------------------------------------------------------\n"
    context += query
    train_data_RAG_with_context.append(context)
```

The motive is good: if the model will see retrieved passages at inference, let it see them in training. The trap is in the first line of the loop. `query` is the whole training string, *answer included*, and the knowledge base is built from the same rows. The nearest neighbour of a string is usually itself. The model may then learn to copy the answer out of its context, which no user will ever provide. (I read this from the code; I did not run the retriever.) The fix is to embed only the question and exclude the example's own row.

**The numbers, and why not to trust them.**

| Task | Metric | 2B before / after | 9B before / after |
| --- | --- | --- | --- |
| Translation, 500 pairs both ways | Custom BLEU | 0.3094 / 0.7022 | 0.4788 / 0.7714 |
| Summarisation, 350 texts | ROUGE-1 F1 | 0.0099 / 0.5134 | 0.0838 / 0.4505 |

The BLEU is a custom one: weights 0.7, 0.2, 0.1 and 0 put most of the score on single words, so it is not comparable with standard BLEU-4. There is a bigger issue in the split (cell 19):

```python
    test_data = data.groupby("Type").apply(lambda x: x.sample(n=min(100, len(x)), random_state=42)).reset_index(drop=True)
    test_data = test_data.sample(frac=1, random_state=42).reset_index(drop=True)

    # Exclude test data from the training data
    train_data = data.drop(test_data.index).sample(frac=1, random_state=42).reset_index(drop=True)
```

`reset_index` renumbers the sampled test rows 0 to 1,599. The last line then drops rows 0 to 1,599 *of the original file*, not the sampled ones. I ran this split on the author's [public CSV](https://www.kaggle.com/datasets/tahaalselwii/the-arabic-english-sentence-bank-25k): 1,530 of the 1,600 test pairs are still in the training set, including 481 of the 500 behind the BLEU score.

![A 25,000-row file: the code removes the first 1,600 rows instead of the sampled test rows, so 481 of the 500 scored pairs stay in training](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-27.webp)

I cannot prove the published weights came from exactly this code, but if they did, the "after" scores are close to training-set scores. The bug is one line, easy to write and silent. Two habits catch it: split before you touch the index, and assert that the intersection of train and test is empty.

The summarisation score has a different problem: the reference is the *source article*, not a human summary, so it rewards copying. That may be why the tuned 2B outscores the tuned 9B.

**Human judgement.** Seventeen native speakers rated one story and one dialogue. Clarity was near unanimous (16 and 15 of 17); "reads like a human wrote it" was not (10 and 7 of 17). Two language experts gave the bridging outputs 8.0 to 9.5 out of 10. There was no base-model comparison.

**Assessment.** Adapters per task are a sound default when tasks are distinct and memory is short: each is tiny and can be retrained alone. The untested part is whether four beat one. Retrieval-aware training is a good idea carried out with two avoidable leaks. Compared with Kyara, which retrieves in order to *write better answers*, ArGemma retrieves in order to *teach the prompt format*. It is the only language winner documented as trained on Kaggle's own hardware, and it grew into a [2026 master's thesis](https://tezara.org/theses/1017295) that keeps the four-adapter design.

### 4th: Italian, the cleanest method for 17 dollars

**What it is.** Stefano Fiorucci post-trains Gemma 2 for Italian the way a lab would, on one rented GPU, and writes down every step. The [repo](https://github.com/anakin87/gemma-neogenesis) holds code, prompts, layer scans and side-by-side outputs. There are two released models: a 2B with the full recipe, and a 9B given only the preference step, starting from a stronger community model.

**Step 1: data with two filters.** Take an English instruction set and remove near-duplicates (83,341 rows left). Llama-3.1-70B translates each instruction, then grades its own translation; low grades are dropped. It translates the response and grades that from 1 to 5; anything under 3 is dropped. 69,890 rows survive, 84%. Joined with 15,000 existing Italian conversations, that is the SFT set. The weak spot is that translator and judge are the same model.

**Step 2: Spectrum, choosing which weights to train.** [Spectrum](https://arxiv.org/abs/2406.06623) scores every weight matrix by its signal-to-noise ratio and unfreezes the top 25% *within each type of matrix*. No adapters: the real weights move. The scan takes under five minutes. The code that applies it is short (cell 64 of the [notebook](https://www.kaggle.com/code/anakin87/post-training-gemma-for-italian-and-beyond)):

```python
    # freeze all parameters
    for param in model.parameters():
        param.requires_grad = False
    # unfreeze Spectrum parameters
    for name, param in model.named_parameters():
        if any(re.match(unfrozen_param, name) for unfrozen_param in unfrozen_parameters):
            param.requires_grad = True
```

Freeze everything, then thaw any tensor whose name is on the list. The repo publishes the list, so we can draw what was trained:

![Grid of Gemma 2 2B's 26 blocks and 7 matrix types with the 42 unfrozen matrices filled in, above a parameter bar showing that the unfrozen embedding table is larger than all of them together](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-29.webp)

Two surprises. The selection clusters: 24 of the 42 matrices sit in blocks 0 to 6. And the list also includes the embedding table, whose 590M parameters outweigh all 42 matrices together (467M). So "the top 25%" means **40.4% of the parameters** were trainable. The author does not mention it. It is not necessarily bad, since word embeddings are a plausible place for a language to live, but memory plans based on 25% will be wrong.

**Step 3: DPO with honest pairs.** About 62,000 preference pairs, half English to keep the old skills. Two details are worth stealing:

- *Do not assume the bigger model wins.* An existing set paired Claude 3 Opus with GPT-3.5 and always preferred Claude. Rescoring both with Llama-3.1-70B showed GPT-3.5 ahead in 7.4% of pairs. Those labels were simply backwards.
- *Break ties towards the shorter answer.* DPO drifts towards long replies. When the judge scores two samples equally (19% of the on-policy pairs), brevity decides (cell 104):

```python
def resolve_ties(row):
    """Handle ties by selecting the shortest response as chosen and the longest as rejected"""
    if row['best'] == "tie":
        return {'chosen': min(row['risposta_1'], row['risposta_2'], key=len),
                'rejected': max(row['risposta_1'], row['risposta_2'], key=len)}
    return {}
```

The on-policy pairs are two samples from his own SFT model, ranked by Llama-3.3-70B. Generating 50,000 of them took two hours on Kaggle's two free T4s.

**The ablation.** The only per-stage table among the language winners, on public Italian benchmarks:

| Model | MMLU | ARC | HellaSwag | Average |
| --- | --- | --- | --- | --- |
| Gemma 2 2B | 47.65 | 40.03 | 54.69 | 47.46 |
| + SFT | 47.77 | **41.15** | 55.66 | 48.19 |
| + SFT + DPO | 48.03 | 40.46 | **56.97** | **48.49** |
| Gemma 2 9B | 65.67 | 55.60 | 68.95 | 63.41 |
| SauerkrautLM 9B (his starting point) | 65.76 | 61.25 | 72.10 | 66.37 |
| + his DPO | 65.82 | 61.25 | 73.29 | **66.79** |

For the 2B, SFT brings +0.74 and DPO +0.29. The gain is mostly HellaSwag, which is about finishing sentences naturally: *fluency*. Factual knowledge (MMLU) barely moves, and DPO gives back more than half of what SFT gained on ARC. For the 9B, 2.96 of the 3.38 points were already in the model he started from. The author is candid that these multiple-choice tests cannot see what DPO is for, and that on-policy pairs gave no large improvement in his trials.

The side-by-side outputs in the repo show the real effect. Asked in Italian about Python static methods, the base answers entirely in English and the tune answers in Italian. The tuned answer also contains false statements: the language is fixed, the knowledge is not. His own advice is to pair the model with retrieval.

**Budget.** SFT took five hours and DPO ten on one A6000 at about 0.50 USD an hour. With 9 USD for translation, the final 2B cost **17 USD**. Earlier experiments are not included.

**What failed.** A learning rate of 2e-5 degraded the model; more than one epoch gave nothing; DPO at 5e-7 or 1e-6 changed nothing visible, so it ran at 5e-6. At 9B his SFT mix "revealed some limitations", so he skipped it.

**Assessment.** The most transferable recipe of the five: every step is named, cheap and reproducible, and the ablation tells you what each buys. It also sets expectations. Fifteen GPU hours bought one benchmark point and a model that stays in Italian. If your users complain about English leaking into replies, that is a bargain; if they complain about wrong facts, it is the wrong tool. Why 4th is not stated anywhere. The headline gain is small, and small honest gains lose to large loose ones on a results table.

### 5th: Ancient Chinese Expert, and a regression in plain sight

**What it is.** The entry targets Classical Chinese, the written language of pre-modern texts, about as far from modern Mandarin as Latin is from Italian. It starts with an audit of stock Gemma 2 2B (English creeps in, poems miss their structure), trains 2B and 9B LoRA adapters, and adds demos of idiom retrieval and few-shot prompting.

**The clever part: a bridge sentence.** Almost no data pairs Classical Chinese with English, and machine translators handle the classical side badly. But classical-to-modern pairs are common, and modern Chinese translates well. So translate only the easy side and keep the modern sentence in the answer (cell 30 of the [notebook](https://www.kaggle.com/code/judith007/ancient-chinese-expert-gemma2-chatgpt/notebook?scriptVersionId=216814746)):

```python
        new_sample['instruction'] = new_sample['instruction'].replace('翻译成现代文：', 'Transfer this ancient Chinese sentence into English:')
        new_sample['output'] = 'Simplified Chinese: ' + new_sample['output'] + '\nEnglish: '+english_output
```

The first line swaps the instruction from "translate into modern Chinese" to "into English". The second builds a two-part target. At inference the model writes the modern sentence first and then translates *that*, so one generation does the work of two passes. This pivot trick transfers to any language pair with a strong middle language.

**The recipe.** LoRA with rank 128 and alpha 256 on all attention and MLP projections, learning rate 1e-5, three epochs, batch of 64 through accumulation, on one A800. Hours are not reported.

**What was in the data.** The [published set](https://huggingface.co/datasets/TroyeML/Ancient_Chinese_Study_252k) has 252,656 rows, and counting them changes the story:

![Tuned minus base on the five ACLUE categories, next to the make-up of the training set: half of it is poems and couplets, 0.28% is the new English translation task](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-30.webp)

The self-made translation task is 710 rows, 0.28%. A fifth of the set is continuations of modern martial-arts novels, which are not classical at all. The clever part is a pinch of salt in the pot.

**The result, against the right baseline.** ACLUE is a multiple-choice benchmark of Classical Chinese; [guessing scores 25](https://arxiv.org/abs/2310.09550).

| Model | Lexical | Syntactic | Semantic | Inference | Knowledge |
| --- | --- | --- | --- | --- | --- |
| ChatGPT (2023, from the benchmark) | 34.53 | 43.00 | 36.40 | 41.23 | 33.61 |
| Gemma 2 9B, untuned | **45.80** | 52.40 | **51.40** | **47.22** | 36.26 |
| Tuned 9B | 44.13 | **58.20** | 45.30 | 38.43 | **39.60** |
| Tuned 2B | 31.47 | 34.00 | 29.10 | 35.56 | 30.15 |

The notebook opens with "beats ChatGPT". True in four of five categories. But the *untuned* 9B beats ChatGPT in all five. Tuning gained on punctuation (Syntactic, +5.80) and Knowledge (+3.34) and lost on Lexical, Semantic and Inference, for a plain average 1.48 points lower. The untuned row does appear, in cell 79, but the three losses are not discussed.

The most telling loss is Semantic, which tests couplets and next lines of poems. Poems and couplets are 47.5% of the training rows. My explanation is that *writing* short verse does not train *choosing* among four options, and 250,000 short generations erode the habit of answering questions. It is the reverse of the Swahili case, where tuning taught the test's format.

**The demos.** Idiom retrieval indexes the first 2,000 of 30,000 dictionary entries and is shown on two idioms, one of which the tuned model alone had misread. One prompt each in English, Japanese, Korean and French checks that other languages survive. These are illustrations, not tests.

**Assessment.** Keep the bridge sentence, and keep the habit of printing the untuned row even when it hurts. The dataset is the weak point: 99.3% comes from one existing collection, sorted by genre rather than by the skill being tested. For a low-resource language under a strict metric, compare the [Deep Past Akkadian post](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions).

### Five recipes side by side

| Team | Weights trained | SFT rate | Preference step | What moved most (my reading) |
| --- | --- | --- | --- | --- |
| Swahili 2B / 9B | 0.09 to 0.10% (LoRA) | 2e-4 | none | 2B: answer format; 9B: a borderline MMLU gain |
| Swahili 27B | 0.33% (QLoRA) | 1.5e-4 | none | Answer format |
| ArGemma | rank-8 LoRA | 1e-4 | none | Unknown: test pairs in training |
| Ancient Chinese | rank-128 LoRA | 1e-5 | none | Punctuation task; three categories fell |
| Italian 2B | 40.4% (Spectrum) | 5e-6 | DPO at 5e-6 | Fluency, staying in Italian |
| Kyara 2B | 100% | 2e-5 | DPO at 3e-7 | STEM reasoning in Chinese |

It is tempting to read "the more weights you touch, the lower the learning rate" from this table, and an earlier version of this post did. It holds only as a rough split: small adapters ran at 1e-4 or above, everything else at 2e-5 or below. Inside the second group it fails, since Kyara trained everything at four times the rate Italian used for 40%. For the adapter side, see [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft).

The stronger pattern is in the last column. Read against their own tables, **the short tunes mostly changed behaviour**: format, fluency, language choice. The one clear knowledge-and-reasoning gain, Kyara's, took a million or more conversations and full-weight training.
## 6. Across all three: the feature matrix

![Technique matrix across all 14 prize winners, with counts recounted from the cells](/imgs/blogs/kaggle-gemma-gemini-early-hackathons-winners-8.webp)

Recounted from the cells: fine-tuned 8, published a model 8, built their own dataset 9 (plus one partial, one unknown), measured before and after 8 (plus two partial), retrieval 7, an app or product 5, an agent or router 3 (plus Kyara's demo), caching 4, preference tuning 2.

**What separated winners.** Table stakes were a teaching notebook, the named technique stack and a shipped artifact. Beyond that, winners made one rubric word *visible*, while honorable mentions often had the better science.

**Eight measured before and after. How many of those measurements hold?** This is the row the matrix cannot show, so here it is in words:

| Entry | Headline | What the code or logs show | Verdict |
| --- | --- | --- | --- |
| Kyara | TMMLU+ up | Published predictions reproduce the 2B-lite score; the headline 2B is a different model | Holds, with the right label |
| Italian | +1.03 average | Per-stage table on public benchmarks | Holds, small |
| PyGEM | ROUGE-L doubled | Real, but the gain is precision; labels swapped | Holds, reinterpreted |
| Ancient Chinese | Beats ChatGPT | So does the untuned model, more often | True, wrong baseline |
| FrameCut | Caching is slower | The cached path also reads the video twice | Confounded |
| nghihuynh | BLEU doubled | One writeup; length effect; ROUGE fell | Does not hold |
| Swahili | MMLU +19 to +34 | One sampled token, unparseable counts as wrong | Mostly format |
| ArGemma | BLEU up 1.6 to 2.3 times | Test pairs in the training set, as coded | Cannot be used |

None of this suggests bad faith. These are contest projects by one or two people who published enough to be checked, which is more than most. The entries with no measurement at all simply cannot appear in the table.

**Where the entries disagree.**

- **Flash or Pro.** FrameCut's team judged Flash good enough for its videos and far faster; at about 900,000 tokens Flash's needle recall fell to 46.67% while Pro's stayed near perfect. Length decides.
- **Small-model agents.** sitaberete cut a Gemma 1 agent down to a router; penpentled made one work by distilling Gemini's traces. One decision needs no training; a loop does.
- **Tune or pick a stronger base.** PyGEM's tune doubled ROUGE-L; inoueu1's tunes lost to stock CodeGemma; most of the Italian 9B's gain came from its starting model. Check the shelf before you train.

## 7. The other 1,039 notebooks, grouped

With over 150 non-winners per event, the rest are grouped by my reading of each title; counts sum to each event's remainder. The Code tabs also hold starters, class assignments and forks, so these are published notebooks, not confirmed submissions.

**Data Assistants with Gemma: 411 of 426** ([Code tab](https://www.kaggle.com/competitions/data-assistants-with-gemma/code)).

- **Generic RAG, fine-tuning and chat assistants (135).** The winners' stack without their visible extra.
- **Python and coding Q&A, text-to-SQL (87)**, the most crowded named category.
- **Kaggle platform and writeup assistants (53)** and **data-science concept tutors (49)**, the other four categories.
- **Starter and model-loading notebooks (30)**, **placeholder or class-assignment titles (50)**, and **7 others** (question generation, prompt perturbation).

**Gemini Long Context: 330 of 341** ([Code tab](https://www.kaggle.com/competitions/gemini-long-context/code)).

- **Video and YouTube (34)**, the theme of all four winners.
- **Papers, legal, medical and long documents (34)**, **science and engineering (34)** and **government, policy and markets (15)**: one huge document, read whole.
- **Books, fiction and characters (33)**: chat with a novel or its characters.
- **Assistants and business tools (32)**, **data analysis and structured extraction (31)**, **code and repositories (23)**.
- **Audio and music (9)**, **learning and exam prep (6)**, and **79 other or placeholder titles**.

**Unlock Global Communication with Gemma: 298 of 304** ([Code tab](https://www.kaggle.com/competitions/gemma-language-tuning/code)).

- **Generic fine-tuning guides and language-agnostic tools (111)**: LoRA walkthroughs, dataset builders, translation demos.
- **South Asian languages (68)**, the largest family by far, against **Chinese, Japanese and Korean (35)**, **European (24)**, **Arabic, Persian, Turkish and Central Asian (17)**, **African (11)** and **Southeast Asian (4)**.
- **Placeholder titles (10)** and **18 others** (poetry generators, historical-text experiments).

Theme did not decide it (my inference): video and Python Q&A were crowded and still won, while the largest language family won nothing. The exhibit of section 2 did.

## 8. What did not work

| What was tried | What happened | Why, and what to do instead | Reported by |
| --- | --- | --- | --- |
| Gemma 1 7B ReAct agent, three tools | Right tools, answers pointing at text the user cannot see | Return the tool's answer directly | sitaberete |
| Base Gemma 2B doing ReAct | Failed | Distil a larger model's traces | penpentled |
| Fine-tuning a Python assistant | Lost to stock CodeGemma 7B | Try the specialised base first | inoueu1 |
| Few-shot examples with real names | Names leaked into answers | Use fictional names in examples | KaggleBot |
| Map-reduce digests with a 2B | Invented terms promoted from summary to table | Check each digest against its source | toshik (my reading) |
| A 2-hour cache for one query | 12 times the cost, 97% of it storage | TTL just above the job's length | KeepTrack |
| A 1.7M-token match; audio over 2 hours | Request timeouts | Clip or split the input | Sports Sponsorship; PODcast PROfessor |
| Nested JSON above about 100k tokens | Invalid output | Ask for one big analysis, or CSV | GitHub Profile Chat |
| Lower temperature for consistent seconds | Helped only slightly | Ask for intervals, sum in code | Sports Sponsorship |
| Bounding boxes inside a video pass | Boxes "all over the place" | One call per still frame | KeepTrack |
| Flowchart written straight as XML | "Far from what is desired" | Author suggests fine-tuning | Process Documentation |
| SFT at 2e-5 from an instruct model; extra epochs | Degraded; no benefit | 5e-6, one epoch | Italian |
| 9B tune on mostly generative classical text | Below its base on 3 of 5 multiple-choice categories | Train the skill you will test | Ancient Chinese (own table) |

## 9. Lessons that transfer

1. **Turn every rubric word into an exhibit.** "Informative" became a token count, "Robust" a base-versus-tuned table, "Efficient caching" a cost calculation. ([evaluation](https://www.kaggle.com/competitions/gemini-long-context/overview/evaluation))
2. **Before you believe a gain, read the scorer.** Count unparseable answers, check that both arms see the same questions, and test that train and test do not overlap. Two of the eight measured comparisons here fail one of these, and a third rests on a single document.
3. **Compare against your own base, always in the same table.** "Beats ChatGPT" and "worse than its own base" were both true of one entry.
4. **Do the cache arithmetic first.** Query count and TTL decide it. At Flash's prices for long prompts, a cache pays from the third query at 15 minutes and the ninth at one hour.
5. **Give the model a narrow contract and let code do the rest.** Overlay parameters for ffmpeg, DOT for Graphviz, intervals for a sum, a CSV that Python can validate.
6. **When a small model cannot run a loop, remove the loop or teach it.** Routing and distillation both worked.
7. **In low-resource tuning, data construction is the contribution.** Kyara's stop condition, the Italian double filter and the bridge sentence are worth more than any hyperparameter in this post.
8. **Expect a short tune to change behaviour, not knowledge.** Plan for retrieval if you need facts.

Related: [BigQuery AI hackathon](/blog/machine-learning/learn-from-kaggle/kaggle-bigquery-ai-hackathon-winners), [gpt-oss red-teaming](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings), [long-context inference and prefill cost](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve).

## References

The language event ranked its five winners; the other two named unranked winners. No scores were published, and every result is the team's own.

**Competition**

- [Data Assistants with Gemma, overview](https://www.kaggle.com/competitions/data-assistants-with-gemma)
- [Data Assistants, winners](https://www.kaggle.com/competitions/data-assistants-with-gemma/discussion/499090)
- [Data Assistants, mid-point picks](https://www.kaggle.com/competitions/data-assistants-with-gemma/discussion/487380)
- [Data Assistants, Code tab](https://www.kaggle.com/competitions/data-assistants-with-gemma/code)
- [Gemini Long Context, overview](https://www.kaggle.com/competitions/gemini-long-context)
- [Long Context, evaluation](https://www.kaggle.com/competitions/gemini-long-context/overview/evaluation)
- [Long Context, winners](https://www.kaggle.com/competitions/gemini-long-context/discussion/552419)
- [Long Context, Code tab](https://www.kaggle.com/competitions/gemini-long-context/code)
- [Unlock Global Communication with Gemma, overview](https://www.kaggle.com/competitions/gemma-language-tuning)
- [Unlock Global Communication, winners](https://www.kaggle.com/competitions/gemma-language-tuning/discussion/575770)
- [Unlock Global Communication, Code tab](https://www.kaggle.com/competitions/gemma-language-tuning/code)
- [Google's recap of the language winners](https://developers.googleblog.com/en/unlock-global-communication-gemma-projects/)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| Language, 1st | Alfaxad Eyembe, Mrina Eliseus | [notebook](https://www.kaggle.com/code/alfaxadeyembe/introducing-gemma-2-swahili) · [companion](https://www.kaggle.com/code/mrinaeliseus/gemma-2-swahili) | [GitHub](https://github.com/Alfaxad/gemma2-swahili-models) · [benchmark notebook](https://github.com/Alfaxad/gemma2-swahili-models/blob/main/Notebooks/Gemma2_Swahili_Benchmarking.ipynb) | PDF reports in the repo |
| Language, 2nd | Justin Yang (Kyara) | [notebook](https://www.kaggle.com/code/zake7749/kyara-retrieval-augmentation-for-llm-fine-tuning) | [GitHub](https://github.com/zake7749/kyara) | [published predictions](https://huggingface.co/datasets/zake7749/kyara-lite-1M-DPO-TMMLUPLUS) |
| Language, 3rd | Taha Alselwi (ArGemma) | [notebook](https://www.kaggle.com/code/tahaalselwii/fine-tuning-gemma-for-arabic-argemma) | in the notebook | [sentence bank](https://www.kaggle.com/datasets/tahaalselwii/the-arabic-english-sentence-bank-25k) · [thesis, 2026](https://tezara.org/theses/1017295) |
| Language, 4th | Stefano Fiorucci (Italian) | [notebook](https://www.kaggle.com/code/anakin87/post-training-gemma-for-italian-and-beyond) | [GitHub](https://github.com/anakin87/gemma-neogenesis) | none |
| Language, 5th | Shiner (Ancient Chinese Expert) | [notebook](https://www.kaggle.com/code/judith007/ancient-chinese-expert-gemma2-chatgpt/notebook?scriptVersionId=216814746) | in the notebook | [training set](https://huggingface.co/datasets/TroyeML/Ancient_Chinese_Study_252k) |
| Long Context, winner | kyle1373 (FrameCut) | [notebook](https://www.kaggle.com/code/kyle1373/framecut-a-natural-language-video-editor) | in the notebook | [Mosaic](https://mosaic.so) · [launch post](https://news.ycombinator.com/item?id=45980760) |
| Long Context, winner | Daniel Bourke (KeepTrack) | [notebook](https://www.kaggle.com/code/mrdbourke/keeptrack-use-gemini-to-keep-track-of-anything) | [GitHub](https://github.com/mrdbourke/gemini-long-context-window-kaggle) | [video](https://youtu.be/dbDgcFnlZlE) · [app](https://keeptrack.app) |
| Long Context, winner | oleksandrarsentiev (Sports Sponsorship) | [notebook](https://www.kaggle.com/code/oleksandrarsentiev/exploring-sports-sponsorship-ad-exposure-analysis) | in the notebook | none |
| Long Context, winner | futureofworkchannel (Process Documentation) | [notebook](https://www.kaggle.com/code/futureofworkchannel/building-process-documentation-from-video-with-ai) | in the notebook | none |
| Assistants, teach DS | sitaberete | [notebook](https://www.kaggle.com/code/sitaberete/build-ai-agents-with-google-s-llm-gemma) | in the notebook | none |
| Assistants, Python Q&A | davidtroxellucla (PyGEM) | [notebook](https://www.kaggle.com/code/davidtroxellucla/pygem-a-chatbot-for-python-questions-using-gemma) | in the notebook | none |
| Assistants, summarise | toshik | [notebook](https://www.kaggle.com/code/toshik/gemma-meets-langchain-summarize-kaggle-writeups) | in the notebook | none |
| Assistants, explain writeups | nghihuynh | [notebook](https://www.kaggle.com/code/nghihuynh/unleashing-gemma-s-power-by-prompt-engineering) | [app files](https://www.kaggle.com/datasets/nghihuynh/gemmabot) | none |
| Assistants, Kaggle Q&A | vbookshelf (KaggleBot) | [notebook](https://www.kaggle.com/code/vbookshelf/kagglebot-gemma-7b-it-rag-w-few-shot-prompting) | in the notebook | none |

**Honorable mentions and mid-point pick**

- [Teacher Gemma (woosungyoon)](https://www.kaggle.com/code/woosungyoon/teacher-gemma-heuristic-algorithm)
- [LlamaIndex and Pinecone (hserdaraltan)](https://www.kaggle.com/code/hserdaraltan/data-science-with-gemma-llamaindex-and-pinecone)
- [SCAPPY (kyushikmin)](https://www.kaggle.com/code/kyushikmin/building-self-critic-python-agent-with-gemma)
- [SCAPPY adapter and MBPP results](https://huggingface.co/gcw-ai/gemma-scappy-qatar-adapter)
- [Smart Python assistant (inoueu1)](https://www.kaggle.com/code/inoueu1/make-a-smart-python-assistant-with-gemma)
- [Text summarization (jacoporepossi)](https://www.kaggle.com/code/jacoporepossi/text-summarization-with-gemma)
- [Structured data from writeups (astura)](https://www.kaggle.com/code/astura/gemma-extracting-structured-data-from-write-ups)
- [Writeup agent (ianakoto)](https://www.kaggle.com/code/ianakoto/gemma-llm-kaggle-solution-writeup-agent)
- [Gemma on writeups (abireltaief)](https://www.kaggle.com/code/abireltaief/google-gemma-s-magic-on-kaggle-write-ups)
- [KaggleQA (penpentled)](https://www.kaggle.com/code/penpentled/kaggleqa-react-with-kaggle-api)
- [KaggleGPT (tarique7)](https://www.kaggle.com/code/tarique7/kagglegpt-powered-by-gemma)
- [Assistant from scratch (lucamassaron)](https://www.kaggle.com/code/lucamassaron/data-science-ai-assistant-with-gemma-2b-it)
- [AI VTuber as Game Master (feuera1225)](https://www.kaggle.com/code/feuera1225/ai-vtuber-as-game-master-unleashing-gemini-s-trpg)
- [GitHub Profile Chat (blackbigswan)](https://www.kaggle.com/code/blackbigswan/github-profile-chat-analysis-and-insights)
- [PODcast PROfessor (abikalmukhiya)](https://www.kaggle.com/code/abikalmukhiya/podcast-professor-enhancing-podcast-comprehension)
- [YouTube Insight Generator (mechallenge)](https://www.kaggle.com/code/mechallenge/youtube-actionable-insight-generator)
- [Wikipedia Video Director (jobro1234)](https://www.kaggle.com/code/jobro1234/wikipedia-video-director)
- [Storyboard Sculptor (kavisekar)](https://www.kaggle.com/code/kavisekar/storyboard-sculptor-gemini/notebook)
- [Patent Analysis (karnikakapoor)](https://www.kaggle.com/code/karnikakapoor/gemini-1-5-powered-patent-analysis)
- [From Prompt to Pull Request (spitfire2nd)](https://www.kaggle.com/code/spitfire2nd/from-prompt-to-pull-request-benchmarking-gemini/notebook)

**Prices and documentation**

- [Gemini API prices, 28 November 2024 (archived)](https://web.archive.org/web/20241128075715/https://ai.google.dev/pricing)
- [Vertex AI context caching, December 2024 (archived)](https://web.archive.org/web/20241210/https://cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview)
- [Gemini API context caching](https://ai.google.dev/gemini-api/docs/caching)

**Papers**

- [Spectrum (Hartford et al., 2024)](https://arxiv.org/abs/2406.06623)
- [Bactrian-X (Li et al., 2023)](https://arxiv.org/abs/2305.15011)
- [ACLUE (Zhang and Li, 2023)](https://arxiv.org/abs/2310.09550)

**Related posts on this blog**

- [How Kaggle's LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Gemma impact hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners)
- [Reranker models](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies)
- [Retrieval-augmented agents](/blog/machine-learning/ai-agent/retrieval-augmented-agents)
- [Fine-tuning with DPO](/blog/machine-learning/large-language-model/fine-tuning-llm-with-dpo)
- [Deep Past Akkadian translation](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [BigQuery AI hackathon](/blog/machine-learning/learn-from-kaggle/kaggle-bigquery-ai-hackathon-winners)
- [gpt-oss red-teaming](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings)
- [Long-context inference and prefill cost](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve)
