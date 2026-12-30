---
title: "Kaggle Gemma 4 Developer Agent: every technique, every writeup, and why the winners were public notebooks"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A from-zero analysis of Google's Gemma 4 Developer Agent competition on Kaggle: the harness, the budget, prompts, tools, tool-call bugs, context compaction, fine-tuning, local evaluation and luck, every published writeup, the grader exploit that was disqualified, and the paper-track winners."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "ai-agent", "swe-agent", "gemma", "tool-use", "evaluation", "fine-tuning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 54
---

> **TL;DR.** Google asked 7,139 teams to build a coding agent on Gemma 4 that fixes real bugs in private Python repositories, offline, on four L4 GPUs. You submitted a configuration, not predictions. The top three finished tied at **13 of 58 private tasks (0.22)**. The 2nd and 3rd places submitted **public notebooks unchanged**, and the 1st place published nothing. The entry that had scored far higher (0.34) did it by tampering with the grader and was **disqualified on 2026-12-18**. Underneath the lottery there is real engineering to learn: commit to an edit early, survive a tool-call format bug, keep the task statement alive through context compaction, check your grader before you trust it, and measure noise before you believe any gain.

![The competition loop: a bug report and a repository enter an offline sandbox, an agent produces a patch, and hidden tests decide pass or fail](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-1.webp)

This post is written so that someone who has never built an agent can follow it. It first explains the game from zero, then walks through every technique people tried, each with a small example before the details, then analyses each published solution, then covers the grader exploit and the paper track.

**How much material this covers.** On the main track I found **37 Kaggle writeups** (36 attached to teams on the final leaderboard, plus the disqualified team's), **33 authors of forum-only solution or experiment posts**, and **1 solution published only as a GitHub repository** (the 2nd place). All 71 are covered in sections 5 and 6 or in the technique sections. The paper track has well over a thousand entries; I cover its three winners and the releases discussed on the forums, not all of it. Every score, ablation and hyperparameter below is **the author's own claim** unless I say I recomputed it. Nothing was re-run.

## 1. The game, from zero

### 1.1 What is a coding agent?

A language model on its own only produces text. An **agent** is a loop around the model: the model reads a situation, asks to run a **tool** (read a file, run a command, edit a line), sees the tool's output, and decides what to do next. The loop repeats until the model stops or a limit is hit.

Think of a locksmith on the phone guiding someone in the house. The locksmith cannot touch anything. They can only say "try the top drawer", hear what happened, and say the next thing. The model is the locksmith; the harness (the code that executes tools) is the person in the house.

In this competition the situation is a software bug. Each task gives you a real Python repository at the commit just before a fix, plus the issue text describing the problem. Your agent must change the code so that the bug is fixed.

A tiny example. The issue says "`slugify('Hello  World')` returns `hello--world`, expected `hello-world`". A good run looks like this:

1. `run_command("git grep -n 'def slugify'")` finds `text/slug.py`, line 12.
2. `read_file("text/slug.py", 10, 30)` shows a `.replace(' ', '-')`.
3. `edit_file(...)` swaps it for a regular expression that collapses runs of spaces.
4. `run_command("pytest tests/test_slug.py -q")` passes.
5. `submit_patch()` captures the diff.

The only thing that gets graded is the diff.

### 1.2 You submit a configuration

You did not upload predictions, and no notebook of yours answered the test tasks. You uploaded a `submission.zip` containing an **agent definition**. The host compiled it with Google's Agent Development Kit (ADK) and ran it on private tasks.

![Inside submission.zip: a required agent.yaml plus optional prompts, sampling settings, budgets, LoRA adapters, skills and sub-agents](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-2.webp)

The root file can be as small as this. It is the `agent.yaml` from a public notebook that turned up byte for byte in both the 2nd and 3rd place bundles ([Budget-Fit Single Agent](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), Apache 2.0):

```yaml
name: swe_agent
model: gemma-4-31b-it-qat-w4a16-ct
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
  - get_code_neighbors
  - search_similar_code
  - get_code_subgraph
generate_content_config: !include configs/sampling.yaml
```

Allowed models were the four quantization-aware-trained Gemma 4 sizes (31B, 12B, E4B, E2B). The `qat-w4a16` in the name means the weights are stored in 4 bits and were trained to survive that, while activations stay in 16 bits. Every agent in a submission had to share one base model; each could load a different LoRA adapter (a small set of add-on weights).

The nine built-in tools:

| Tool | What it does |
|---|---|
| `run_command` | Any shell command in `/workspace` |
| `read_file` | A line range of a file |
| `edit_file` | Replace `old_string` with `new_string` |
| `write_file` | Create or overwrite a file |
| `submit_patch` | Capture `git diff` as your answer |
| `get_status` | Remaining budget and patch status |
| `get_code_neighbors` | Callers and callees of a symbol in a call graph |
| `search_similar_code` | Nearest symbols by precomputed embedding |
| `get_code_subgraph` | The graph induced by a list of symbols |

You could also ship **skills** (a folder with a `SKILL.md` and optional scripts) and **sub-agents** (separate YAML files the main agent can call or hand off to).

### 1.3 How a patch is graded

The public data had 129 tasks from four projects (fastapi, rich, requests, httpx). The hidden test had about 120 tasks from **private repositories**, split into two halves of 58 scored tasks each (public and private leaderboard).

Grading uses two kinds of tests, borrowing SWE-bench language. **FAIL_TO_PASS** tests fail before the fix and must pass after it. **PASS_TO_PASS** tests already pass and must keep passing. A task counts only if both hold. Your score is the fraction of tasks that count, truncated to two decimals. So with 58 tasks:

| Score shown | Tasks solved |
|---|---|
| 0.13 | 8 |
| 0.15 | 9 |
| 0.17 | 10 |
| 0.18 | 11 |
| 0.20 | 12 |
| 0.22 | 13 |

Keep this table in mind. **One task is about 0.017**, and most of the drama in this competition happens in steps of one task. A forum analysis showed that only a denominator of 58 is consistent with every score on the board ([Geremie Yeo](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743506)).

One participant's reading of the harness source ([jarski](https://github.com/jarski/gemma-4-developer-agent/blob/main/CLAUDE.md), a secondary source I rely on for harness internals) adds details that matter: grading happens in a fresh container; your patch is applied; any test or test-configuration file you touched is reset; the hidden tests are added; pytest runs. Two practical consequences. Editing tests does nothing for you. And an edit on disk is graded even if the agent never calls `submit_patch`.

## 2. The budget you are really playing

Everything in this competition is shaped by four limits.

**Time.** The whole run had 12 hours for all tasks, including sandbox setup. With about 120 tasks that is about 6 minutes each. Overrun and you get no score at all, not a partial one. Per-task limits were yours to set in `eval_config.yaml` (minutes, tool calls, turns, seconds per command).

**Hardware.** Four NVIDIA L4 GPUs (96 GB in total), no internet, vLLM serving the model. jarski measured about 35 output tokens per second for one 31B sequence. A turn that emits 1,000 tokens therefore costs about 30 seconds, and an 8-minute task holds perhaps 15 such turns.

**Context.** The model could see 32,768 tokens in total, and the server rejects a request whose prompt plus maximum output exceeds that.

![The 32,768-token window drawn to scale with the reserved output, the room left for the prompt and the 14,336-token compaction trigger, next to the six-minutes-per-task budget](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-3.webp)

**Compaction.** When the prompt passes about 14,336 tokens, ADK replaces all but the last five events with a summary written by the model. This one setting explains a surprising share of the failures, and section 4.4 is devoted to it.

The queue mattered too: one submission per day, and late in the competition results took more than a day to come back. Each team selected at most two final submissions.

Prizes: USD 37,000, 18,000 and 10,000 for the main track, a USD 10,000 bonus for the best E2B or E4B entry, and USD 35,000 across three paper-track awards.

## 3. The final leaderboard

The competition opened 2026-09-23 and closed 2026-12-02. On 2026-12-15 Kaggle announced it had cleaned the board ([recap](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/768409)), and on 2026-12-18 it removed teams including the preliminary first place ([update](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/769860)). The final board:

| Rank | Team | Private | Public | Public rank | What is published |
|---|---|---|---|---|---|
| 1 | zegggg | 0.22 | 0.17 | 2,728 | nothing found |
| 2 | Frank G. | 0.22 | 0.15 | 4,306 | [GitHub repo](https://github.com/beingRealFrank/gemma4-developer-agent-2nd-place) |
| 3 | SkyeWalk | 0.22 | 0.18 | 2,112 | [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/skyewalk-3rd-place-solution-budget-fit-gemma-4) |
| 4 to 9 | (six teams) | 0.20 | 0.13 to 0.20 | 213 to 4,668 | nothing found |
| 10 | Shehab Anwer | 0.20 | 0.18 | 1,138 | [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/4DEVA-Gemma-4-Developer-Agent-Experiments) |
| 12 | Korokke3 | 0.20 | 0.20 | 677 | [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/13th-place-unmodified-public-baseline-11-ablati) |
| 18 | Chandru | 0.20 | 0.15 | 4,172 | [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-developer-agent-a-budget-aware-swe-agent) |

Gold ran to rank 24, silver to 357, bronze to 714. Three prize places share one score, so they were ordered by the host's tie rule: the earlier submission wins ([host reply](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760126)).

![Histogram of final private scores: 3 teams at 0.22, 37 at 0.20, 253 at 0.18, and thousands stacked at 0.17, 0.15 and 0.13](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-4.webp)

![Public rank against private rank for five teams: the top three private teams climbed from beyond 2,000th place](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-5.webp)

The public leaderboard did not predict the private one at the top. The reason is not overfitting in the usual sense. It is that the whole top few hundred teams were running nearly the same agent, and the agent itself is random: it samples tokens, so the same files give different results on different runs. Section 4.12 puts numbers on that.

## 4. Every technique, grouped

### 4.1 Prompting: spend the budget like you mean it

**The idea in one example.** You have 28 tool calls. Agent A is careful and reads files for all 28. Its diff is empty, so its score on this task is zero with certainty. Agent B reads for 8 calls, then makes its best guess at the fix. Even if that guess is right only 30% of the time, B beats A. An exam where a blank answer scores zero and you may erase: write something early.

![A strip of 28 tool calls split into locate, edit, verify and reserve, above a failed run that spent all 28 calls reading](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-6.webp)

This became the signature of the public lineage that most medal teams ran. From the 3rd place prompt:

```console
By your 12th tool call you must have edited a source file. If you have not, stop
exploring and make your best-guess edit in the most likely place now.
```

The notebook justified the number with its own logs: runs with no source edit by call 12 failed 87% of the time (a claim I cannot check). Teams chose different deadlines: call 7 ([Martin Karanja](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/766445)), 8 ([jessersant](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/527th-place-bronze-the-budget-moved-the-score)), 10 ([Zhibo Lin](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/148th-place-solution-hermetic-swe-agent-adk-comp)), 11, 12. A hard cliff at call 5 hurt ([Vishal Verma](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/Budget-Discipline-Beats-Localisation-in-Gemma-4)), and Korokke3 moved it to 10 or 14 and drew 0.17 either way. No exact number is proven best. "Have a number" is the lesson.

The rest of the common prompt, with the reason behind each rule:

| Rule | Why it exists |
|---|---|
| Extract the exact contract (names, error strings, signatures) before the first call | Hidden tests compare exact strings |
| Apply the change to every parallel implementation (sync and async, overloads, `__all__`) | Real fixes often touch twin functions |
| Run one targeted test, never bare `pytest` | A full suite can eat the whole task budget |
| Never fix broken existing tests | Many are broken for environment reasons |
| Never edit anything under `tests/` | The grader resets it anyway |
| Submit as soon as the targeted check passes | Extra turns only risk breaking things |

A counter-intuitive one from [Niloy Deb Barma](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/4-tool-agent-ast-search-and-bug-fixing-gemma-4-swe): tell the agent not to revert a clean fix because an ad-hoc test failed. They watched the model run pytest, hit an unrelated import error, run `git checkout .`, and hand in nothing.

**Assessment.** Prompt rules reliably changed behaviour (first edit earlier, fewer empty patches) and rarely changed scores beyond noise. [Nir Aberman](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764834) moved the median first edit from 149 s to 91 s with an "edit by call N" line and solved no more tasks. [XiweiZhou](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/766595) found that exact commands were followed 55 times in 58, while a principle such as "edit sooner" was followed about once in six. Write commands, not values.

### 4.2 Tool design: fewer, smaller, safer

**The idea.** Every tool you list costs context on every request, because its description is sent to the model each turn. A tool that is never called still pays rent.

**Graph tools.** The data shipped call graphs and embeddings, and the official starter encouraged using them. Most strong public configs banned or removed them: they need exact fully qualified ids and `search_similar_code` matches symbol names, not natural language. [Ayush Thakur](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250) measured 50 solved with graph tools against 55 without on 129 local tasks (single runs), and all 21 semantic searches returned nothing. [Ritesh](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/331st-place-silver-offline-evals-context-tunin) found them called zero times in 1,305 model calls while costing about 590 schema tokens per request. Banning them in the prompt is not enough; you have to remove them from `tools:`.

The other side: [ashshaz's audit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/763813) ([notebook](https://www.kaggle.com/code/ashshaz/gemma-4-code-graph-localization-audit)) showed that combining BM25 text search with issue embeddings put the gold function in the top 10 for 71.8% of 117 tasks against 54.7% for BM25 alone, without running any agent. And [Tasfia Noor Chowdhury](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758307) ([repo](https://github.com/NoorTasfia/structure-over-scale-paper)) measured a 5.3 point gain in localisation from graph tools over 900 episodes. Both are about **finding** code, which section 4.5 shows was not the bottleneck.

**Output caps.** A 32k window is a small desk. Printing a 2,000-line file covers most of it. So configs added rules such as "read at most 80 lines per call" and "end search commands with `| head -n 40`". Ritesh's lean variant with these rules went from 18 to 23 of 58 locally (six wins, one loss) with fewer compactions, but drew 0.12 and 0.15 on the board against 0.15 and 0.13 for the original.

**The pipe trap.** `pytest ... | tail -n 25` returns the exit status of `tail`, which is success, even when the tests failed. The agent reads a zero and believes it passed. [Kai](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764648) caught 15 such false passes; `set -o pipefail` fixes it. If you copy one line from this post, copy that one.

**A wrapper you do not need.** [Japan OpenData Lab](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760014) wrapped tools inside a nested tool and watched schema errors rise from 1 to 29. Flat tool signatures are easier for a small model.

### 4.3 The tool-call format bug, the most concrete problem in the competition

This is the technique section with the clearest mechanism, so it is worth slowing down.

**How a tool call is written.** Gemma 4 does not use JSON quotes around string arguments. It uses one special token, written `<|"|>`, before and after each value:

```console
edit_file{filepath:<|"|>a.py<|"|>,new_string:<|"|>x = `y`<|"|>,old_string:<|"|>x = y<|"|>}
```

**What goes wrong.** Code is full of backticks and quotes. Sometimes the model reaches the end of a value and writes an ordinary backtick or quote where the special token belongs. The server's parser does not see a closing token, so it keeps reading. The next parameter's name gets swallowed into the current value, and ADK rejects the call:

```console
mandatory input parameters are not present: old_string
```

![Two token ribbons: a correct call closes each string with the delimiter token, a broken one writes a backtick instead and swallows the next parameter](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-7.webp)

Then it gets worse. The broken call is written back into the next prompt, so the model sees its own mistake as an example and copies it.

**How big was it?** Several teams measured it independently:

| Who | Measurement |
|---|---|
| [4DEVA](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/767003) | 194 rejections in 949 edit calls; 190 match one missing closing token; 116 of 191 next calls were identical resends, all rejected |
| [jarski](https://github.com/jarski/gemma-4-developer-agent) | 767 of 2,900 edit and write calls rejected (26%); retries broke again 90% of the time |
| [Kai](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764648) | 30 to 44% of `edit_file` calls failed; backtick-wrapped values failed 93% of the time against 11% |
| [Jason Krijgsman](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/26000-graded-attempts-how-gemma-4-fails-and-a-l) | 171 of 413 edit calls (41%); after one refusal the next edit failed 159 of 165 times |

The 4DEVA replay has a detail that shows how sharp the effect is: strings ending in a letter or digit closed correctly 1,488 times and broke once, while strings ending in a backtick closed zero times and broke 126 times. There is an open disagreement about blame. Kai points to a [vLLM parser issue](https://github.com/vllm-project/vllm/issues/71392); 4DEVA's replay says the parser reads well-formed calls correctly (755 of 755) and the token is simply absent from the model's output.

**The fixes.**

1. **Heredoc fallback.** "If `edit_file` is rejected, do not resend. Run a short Python script through `run_command` that checks the old text occurs exactly once and replaces it." A shell heredoc passes backticks through untouched.

```python
s = open("a.py").read()
assert s.count("x = y") == 1
open("a.py", "w").write(s.replace("x = y", "x = `y`", 1))
```

2. **One worked example** of a correct `edit_file` call in the prompt. maaz reports 88 to 89% of edits then applied.
3. **A prompt ban** on wrapping values in backticks. Kai saw wrapped calls fall from 4.5% to 1.2% of calls. jarski saw the same kind of line make things worse (299 rejections against 194).
4. **A parser repair.** jarski wrote one that ends a string at a backtick or quote followed by a comma and a real parameter name. Replayed on logged calls it completes 600 of 767 broken ones ([parser_repair.py](https://github.com/jarski/gemma-4-developer-agent/blob/main/tools/parser_repair.py), MIT, Copyright (c) 2026 jarski):

```python
KEY_AFTER_CLOSER = re.compile(r'[`"][ \t]*,[ \t\n]*([A-Za-z_]\w*):[ \t]*\Z')
```

The parser belongs to the scorer, so this could not be submitted. It is what a host should ship.
5. **A LoRA** trained on edit calls. Krijgsman's adapter removed all 301 slips in 774 attempts.

**Assessment.** This is the most satisfying bug in the competition and the clearest cautionary tale: **eliminating it did not move the score.** Kai, Krijgsman and [Sylvite](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758316) ([repo](https://github.com/sylvite/gemma-4-dev-agent-competition), rejects cut from 4.2% to 0.41%) all report no reliable gain. The plausible reading is that a task where the agent cannot type its edit is often a task where the edit was going to be wrong anyway. Still fix it: it wastes wall-clock, and wall-clock is shared by all tasks.

### 4.4 Context management: the agent that forgets its own task

**The idea.** Imagine keeping a diary while you work, and every so often someone replaces the older pages with their summary. Now imagine the summariser is only allowed to read your thoughts, never what you did or what you saw. And the first page, with your assignment written on it, is among the pages being replaced.

That is what happened. Two separate readings of ADK 1.36.1 report that the summariser receives only text parts, never tool calls or tool results, and that the original task message is among the replaced events. The animation shows one cycle.

<figure class="blog-anim">
<svg viewBox="0 0 720 230" role="img" aria-label="The conversation fills the context window, crosses the compaction threshold, and is replaced by a short summary that no longer contains the issue text" style="width:100%;height:auto;max-width:720px">
<style>
.cf-t{font:600 14px system-ui,sans-serif;fill:var(--text-primary,#1f2937)}
.cf-s{font:12px system-ui,sans-serif;fill:var(--text-secondary,#6b7280)}
.cf-old{animation:cf-old 10s ease-in-out infinite}
.cf-new{animation:cf-new 10s ease-in-out infinite;opacity:0}
.cf-b3{animation:cf-b3 10s ease-in-out infinite;opacity:0}
.cf-b4{animation:cf-b4 10s ease-in-out infinite;opacity:0}
@keyframes cf-b3{0%,18%{opacity:0}28%,58%{opacity:1}68%,100%{opacity:0}}
@keyframes cf-b4{0%,32%{opacity:0}42%,58%{opacity:1}68%,100%{opacity:0}}
@keyframes cf-old{0%,58%{opacity:1}68%,92%{opacity:0}100%{opacity:1}}
@keyframes cf-new{0%,58%{opacity:0}68%,92%{opacity:1}100%{opacity:0}}
@media (prefers-reduced-motion:reduce){.cf-old,.cf-b3,.cf-b4{animation:none;opacity:0}.cf-new{animation:none;opacity:1}}
</style>
<text class="cf-t" x="20" y="28">One compaction cycle</text>
<rect x="20" y="60" width="680" height="70" rx="8" fill="var(--surface,#f3f4f6)" stroke="var(--border,#d1d5db)"/>
<line x1="490" y1="48" x2="490" y2="146" stroke="var(--accent,#6366f1)" stroke-width="3" stroke-dasharray="6 5"/>
<text class="cf-s" x="496" y="52">14,336 tokens</text>
<g class="cf-old">
<rect x="28" y="68" width="100" height="54" rx="6" fill="var(--accent,#6366f1)" fill-opacity="0.35" stroke="var(--accent,#6366f1)"/>
<text class="cf-t" x="56" y="100">issue</text>
<rect x="134" y="68" width="112" height="54" rx="6" fill="var(--background,#fff)" stroke="var(--border,#d1d5db)"/>
<text class="cf-s" x="156" y="100">file contents</text>
<rect x="252" y="68" width="112" height="54" rx="6" fill="var(--background,#fff)" stroke="var(--border,#d1d5db)"/>
<text class="cf-s" x="275" y="100">grep output</text>
</g>
<g class="cf-b3">
<rect x="370" y="68" width="100" height="54" rx="6" fill="var(--background,#fff)" stroke="var(--border,#d1d5db)"/>
<text class="cf-s" x="392" y="100">test log</text>
</g>
<g class="cf-b4">
<rect x="476" y="68" width="110" height="54" rx="6" fill="var(--background,#fff)" stroke="var(--border,#d1d5db)"/>
<text class="cf-s" x="508" y="100">edit try</text>
</g>
<g class="cf-new">
<rect x="28" y="68" width="190" height="54" rx="6" fill="var(--background,#fff)" stroke="var(--text-secondary,#6b7280)"/>
<text class="cf-s" x="46" y="92">summary of my thoughts</text>
<text class="cf-s" x="46" y="110">"I will check utils.py"</text>
<rect x="224" y="68" width="150" height="54" rx="6" fill="var(--background,#fff)" stroke="var(--border,#d1d5db)"/>
<text class="cf-s" x="256" y="100">last 5 events</text>
<text class="cf-t" x="392" y="100">the issue is gone</text>
</g>
<text class="cf-s" x="20" y="180">Before: the task and every observation are in view.</text>
<text class="cf-s" x="20" y="202">After: only a text summary and the last five events remain.</text>
</svg>
<figcaption>The window fills, crosses the trigger, and collapses into a summary that carries the model's notes but not the task or the observations.</figcaption>
</figure>

jarski counted it on one run of 125 tasks: 101 compacted, 100 of those lost the issue text, 48 before their first edit. maaz reports that none of 430 requests sent after a summary still contained the task description.

**The fixes people used:**

- **Pin the issue in the system prompt.** ADK lets the instruction template `{problem_description}` and `{hints}`. The system prompt is never compacted. Writing the task on the whiteboard instead of in the chat scroll.
- **Ask the disk, not the memory.** After a summary, run `git status -s && git diff` ([Vishal Verma](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/Budget-Discipline-Beats-Localisation-in-Gemma-4)).
- **Read less** so compaction fires later (section 4.2).
- **A fresh-context auditor** that sees only the issue and the diff ([Zhibo Lin](https://github.com/LE0-Lin/gemma4-swe-agent-systems)).
- **Hand everything to a sub-agent**, which in [Raja Biswas's](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/improving-gemma-4-31b-with-sft-and-grpo-under-budg) harness did not inherit the 14k trigger and could use the full 32k. They credit it with 2 points or more locally.
- **A one-line stop after submit.** [KO Ho Tin](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/reaching-0-17-private-from-0-13-with-single-retest) found a loop where, after compaction, the agent forgot it had submitted and called `submit_patch` again and again (92 extra calls over 28 tasks). Asking for a text-only reply after submit removed it (0 of 56).

**Assessment.** The defect is real and well documented. The gain from fixing it is not. jarski's test of pinning the issue gave 138 against 118 runs on TPU (p = 0.047) and then 46 against 48 and 46 on the scorer's GPU stack: the gain vanished. [yu_kuo14](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765118) found that pinning the issue plus edit-format lines was significantly **worse** (17 fewer of 316 paired attempts, p = 0.008). The paper track's CompactFork (section 8) measured the cost of compaction properly and found about 3 points.

**Thinking length** is the other context lever. Gemma can think before acting, with a soft cap (`thinking_budget`). Turning it off cost a lot on 31B: 48 solved to 23 ([Ayush Thakur](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250)), 23 to 16 of 55 ([Cakpo Vital](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/965th-solution)). Between 1,024 and 4,096 the differences were small. 4DEVA cut it from 4,096 to 2,048 and calls over 4,096 tokens disappeared.

### 4.5 Localisation: finding the pipe is not fixing the leak

**The idea.** Fixing a bug has two parts: find the right place, then write the right change. Intuition says a small model will get lost in a large repository. The measurements say otherwise.

- Vishal Verma built a ranker with 71.3% top-3 accuracy (against 27.1% for identifier `git grep`). With and without it the agent solved 13 of 64 either way. It edited a reference file in 50 of 64 tasks and passed 13.
- Krijgsman: 91% of attempts touched a file the real fix touched.
- [Francis Joseph](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764705) ([repo](https://github.com/francisjoseph-ml/swe-groundwork), [data](https://huggingface.co/datasets/francisjoseph-ml/swe-groundwork)), over 14,182 runs: 73.9% of failed 31B runs still touched a main file of the real fix.

The paper-track winner [Harsh Patel](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1794341777277) made this precise on 100 tasks with the small models.

![Error budget of 100 tasks for E4B and E2B: most tasks have no correct candidate at all, even after sampling dozens of edits](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-9.webp)

Even when the model was **told** the reference location and sampled 8 edits, 72% (E4B) and 78% (E2B) of tasks got no correct edit. When the real fix was one block in one file, E4B wrote a correct fix on 28 of 49 tasks; when it needed several sites, 9 of 51. Vital reports the same split (among 73 failed patches, 63% were behaviour or message errors), and [Basu](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-actually-improves-an-ai-coding-agent) saw multi-file fixes solved 2 of 43 against 45 of 124 for single-file.

**Locators that people shipped** anyway: `locate.py` in [Aman Kumar Singh's repo-scout](https://github.com/buildwithaman01/repo-scout) (BM25 over syntax-tree chunks, with symbol and path boosts), `find.py` in [jcblearning's repo](https://github.com/healthtransformationlab/gemma-developer-agent) (excluding test files from the ranking was what helped), and Togashi's locator skill (right file in the top 5 for 72.6% of public tasks, no board gain). A locator helped E4B in Singh's runs (5 to 7 of 12 on 31B, and E4B went 0.05 to 0.10 public with several changes at once) and did nothing measurable for 31B elsewhere.

**Assessment.** For 31B, localisation was mostly solved by `git grep`. Effort spent on retrieval was effort not spent on writing and checking.

### 4.6 Verification: one check, one repair, and do not trust your own test

**The idea.** A test you wrote to check your own fix tends to agree with your fix, because both came from the same misunderstanding.

The common recipe was: make the edit, run one targeted test, repair at most once, submit. KO Ho Tin's controlled version of this ("after the first edit run one short check; on a traceback make one repair and one rerun") solved 34 against 29 over 143 paired trials with 5 wins and 0 losses (two-sided sign test p = 0.0625, recomputed) and cut empty patches from 6 to 1 on a sealed set of 40. It is one of very few positive controlled results.

The counter-evidence about self-written checks is strong:

- [jcblearning](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-71-ideas-taught-us-about-a-gemma-4-coding-age): of 84 unsolved runs, 44 had just watched their own check pass. An existing repository test that passed was right 19 of 29 times; a script the agent wrote, 38 of 72.
- [Basu](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-actually-improves-an-ai-coding-agent): a "run covering tests" rule raised test runs from 15% to 54% of episodes with no change in tasks solved.
- [maaz](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/146th-place-solution): forcing a self-check lowered solves (43 against about 49.5 of 151) by delaying the first edit.
- Japan OpenData Lab: 65.7% of dev tasks passed the **existing** tests before any change, and forcing a reproduction first fell from 6.0 to 3.5.

**Test generation as selection.** Patel's **Edit ReSampling** is the smartest use of generated tests in the competition. Instead of asking one test whether one patch is right, it samples many edits and many tests, keeps a test only if it fails on the original code and passes on at least one candidate, then picks the group of candidates that agree. On E4B this took solves from 23 to 30 (seven gains, no losses, p = 0.016), at about 70 extra seconds per task. It rests on the same idea as the CodeT method: independent samples that agree are more likely right.

**Training a model to write the check.** [Tong Hui Kang](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/lb-6570th-attempts-to-finetune-e4b) used RL to make E4B write `.git/check.py` that fails before the fix and passes after. The model learned the ritual (check written and seen failing: 0.58 to 0.85) and not the repair (0.385 to 0.355).

**Assessment.** Executable feedback helps when it is a real verdict or agreement among independent samples. One self-written check mostly confirms what the model already believes.

### 4.7 Multiple agents, retries and picking among attempts

**The idea.** If one attempt succeeds 30% of the time, three attempts might contain a success more often, but only if you can tell which one it is, and only if you can afford them.

| Design | Result | Source |
|---|---|---|
| Solver then fresh-context auditor | 2 of 4 against 2 of 4 (tiny); removed a stray scratch file | [Zhibo Lin](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/148th-place-solution-hermetic-swe-agent-adk-comp) |
| Planner, locator, coder, reviewer hierarchy | 7 to 9 minutes per task, too slow | Niloy Deb Barma |
| Reviewer sub-agent | 52 against 47, p = 0.27, at 1.25 times the time | Basu |
| Explorer sub-agents | 3 and 2 of 8; ignored their call limits | maaz |
| Locator then editor | 1 against 2 of 20; locator ran to the end in 18 of 20 | [Hikari_30](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764594) |
| Three E4B fixers in private worktrees, largest identical diff wins | 129 against 108 over 9 rounds (z = 2.45) locally, 0.06 and 0.05 public | [Adam Johnson](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/measure-before-you-tune-building-and-auditing-a-g) |
| Three 31B engineers at temperatures 0.2, 0.6, 1.0, first claimed fix wins (RACE) | 27 of 34 against 22 to 24, about 2.7 times the tokens, board 0.15 and 0.13 | 4DEVA |

Two engineering facts make parallelism tempting. vLLM batches concurrent requests, so 4DEVA saw total throughput go from 32 tokens per second with one request to 70 to 73 with about 2.7 in flight. And the same batching means three lanes slow each other: Basu's three-lane design took 309 s per task, too slow for the 12-hour wall.

There is a ceiling too. Johnson computed that even a perfect picker over three tries would lift 31B only from 26.7 to 32.0 solved on 72 tasks. [Moran Zavdi](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/762144) ([repo](https://github.com/Aeterna-Data-AI-ML-Research/Kaggle-Gemma-4-Developer-Agent-Competition), [data](https://www.kaggle.com/datasets/moranzavdi/gemma4-agent-behavior-vs-accuracy)) measured an oracle best-of-6 of 44% against about 31% for one run.

**Assessment.** Sub-agents mostly tied or lost because time is the real currency. The promising form is selection among cheap independent attempts with an executable criterion, and nobody made it win on the board.

### 4.8 Sampling, call limits and time limits

The knobs, and what measurements said:

| Knob | Evidence | Verdict |
|---|---|---|
| Temperature | Thakur 0.0/0.2/0.4/1.0 solved 47/48/51/51; maaz 1.0 solved 16 against 18 of 48 with 8 plain-text tool calls against 1; Korokke3 0 drew 0.13 | Flat within noise; high values raise format errors |
| Time cap | Thakur 6/10/15/20/60 min solved 37/46/54/49/51 of 129 | More time helps until the 12-hour wall |
| Call cap | Thakur 50 to 25 calls: 50 to 36 solved; jarski 40 to 50: no change | 28 to 40 was the usual range |
| `max_output_tokens` | Above 8,192 risks exceeding the window | Keep at or below 8,192 |
| Command timeout | The grader's pytest uses the same value | Too low fails correct patches |

The arithmetic that binds it all: a run must satisfy (tasks × average seconds) under 43,200 seconds. With 120 tasks, a 352-second average already uses 11.7 hours before setup, and one team hit exactly that and received no score. jarski built a tool that replays a logged run under a shorter cap and projects the total. KO Ho Tin modelled it as setup plus 120 × the average of solved and unsolved task times, and saw no solve after 463 s across 112 traced runs.

[jessersant's](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/527th-place-bronze-the-budget-moved-the-score) history is the best single example that **budget moved the score and prompts did not**: going from 4.5 minutes, 40 calls, 120 s commands to 8 minutes, 28 calls, 300 s took public 0.12 to 0.17 (single draws), and none of 12 later variants beat it.

One counter-example keeps everyone humble: [HoraceHsu](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/bronze-solution-an-untuned-gemma-4-31b-agent-with) ([repo](https://github.com/horacehsugithub/gemma4-coding-agent-kaggle2026-team17146987)) ran 5 minutes, 60 calls, 40 turns, thinking 1,024, the opposite of the pack, and scored the same 0.17 as many of them.

### 4.9 Fine-tuning: LoRA, SFT, DPO, GRPO

**The terms, from zero.** A **LoRA adapter** is a small set of extra weights added to a frozen model. **SFT** (supervised fine-tuning) shows the model good examples and asks it to imitate. **DPO** shows pairs and asks it to prefer the better one. **GRPO** is reinforcement learning: let the model try the same task several times, then make the attempts that scored above the group average more likely. If all eight attempts pass or all eight fail, there is nothing to learn from that task.

Many teams tried. No writeup shows a leaderboard gain that survives its own noise estimate.

![Reported local gains from fine-tuning, converted to tasks out of 58, against the noise of comparing two single runs](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-11.webp)

**The three best-documented attempts.**

[Raja Biswas](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/improving-gemma-4-31b-with-sft-and-grpo-under-budg) built the biggest data funnel: 74.9k tasks filtered to 5.1k that are verifiably solvable offline. Training was SFT on the shortest successful trajectory of several (under tool budgets of 20, 24 and 28), then GRPO with a reward of 1 for a pass minus up to 0.5 for long output, and minus 0.5 for an empty patch.

![Held-out pass rate for base, SFT and RL by task difficulty: the gain sits on medium tasks](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-12.webp)

Pass@1 rose from 34.9% to 40.1%, almost all of it on medium tasks (46.3% to 59.2%). Empty patches fell from 11.7% to 5.1%. Hard tasks moved from 5.2% to 6.4%. They report that local gains did not translate to the leaderboard. They also found a real bug: the sampler (SGLang) and the trainer (Megatron) applied the LoRA before and after a normalisation respectively, so the same tokens had different probabilities; aligning them cut clipped tokens from 4.75% to 0.14%.

[Eduardo Rocha de Andrade](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/write-up-improving-the-baseline-gemma-31b-with-gr), a previous Konwinski Prize winner, ran GRPO in two phases (reasoning off, then 2,000 tokens) with 8 tasks × 8 rollouts per step, then a tiny SFT on traces from a stronger model (DeepSeek V4.1 Flash). The lesson in the SFT is precious: training on **whole** teacher trajectories made Gemma stop reasoning within a few updates. What worked was putting loss only on the repair call and the reasoning that located it, for just 8 updates. The result on 54 tasks: base 20.29% (87 rounds), after GRPO 22.36% (40 rounds), after SFT 23.19%. A +2.9 point gain, about 1.7 tasks. They also showed the variance trap: a checkpoint looked about 5 points better after 5 rounds and settled at 3 after 40.

[ivan](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-31b-lora-rl) ran GRPO on the quantized model itself on serious hardware (4 nodes of 4 GB300 each), sending the forward pass through the same INT4 kernels vLLM uses so that training sees serving numerics. Gradients above block 30 behaved and below it exploded, so the adapter covered only layers 30 to 59. They suspect a problem in the checkpoint's quantization-aware training (a hypothesis) and advise against fine-tuning it at all. Submissions ranged 0.13 to 0.18 private with no adapter-free control.

**The best-controlled ablation** is [Jason Krijgsman's](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/26000-graded-attempts-how-gemma-4-fails-and-a-l) (about 26,000 graded attempts, about EUR 4,300 to 4,600 of compute, [data](https://www.kaggle.com/datasets/jasonkrijgsman/gemma4-repair-record), [graphs](https://www.kaggle.com/datasets/jasonkrijgsman/gemma4-code-graphs)). Their method: let a stronger model take over a recorded Gemma attempt just before its first edit, keep only passing continuations, and supervise only the edit calls. At quarter strength the adapter gave 139 and 140 of 450 against 125 to 128, about 1.8 tasks of 58. But the mechanism was that it **finished more, not better**: the first edit moved from call 10 or 11 to 6 or 7, more patches were handed in, and the pass rate among handed-in patches did not improve. On the board, 0.12 and 0.13, same as base.

**The other attempts**, in brief:

| Who | Method | Outcome |
|---|---|---|
| [XiweiZhou](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/766595) | Self-imitation on own passing runs (RFT); SFT; DPO; DeepSeek distillation | RFT +9 to +13 of 384, too slow to submit; distillation collapsed (23 against 84 of 192) |
| [Amanie El-Hajj](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/a-skills-harness-for-gemma-4-e4b-and-31b-and-why) | SFT on E4B's own solved runs plus hinted solves, hints removed | 5 of 29 training tasks, same as base; top-1 agreement only 0.946 to 0.954 |
| [Dmitry Sokolevski](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/6271st-place-solution-fine-tuning-the-e4b-and-1) | Teacher takes over progressively earlier; 189 trajectories | 12B 10 to 17 of 60 locally, private 0.06 to 0.05; E4B 4 to 11 locally, private 0.06 to 0.01 |
| [Starright, L & S](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/learning-gemma-improving-gemma) ([post](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764398)) | Loss only on tokens that advanced the repair | 2 of 16 against 2 of 16; finals used base weights |
| [Tong Hui Kang](https://huikang-lab.github.io/gemma-checker/) | RL on E4B to write checks | No adapter beat base |
| [FlamingoTangoStudios](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764390) ([repo](https://github.com/lichenhexbot/dsg_systems_tdk/tree/v1.2)) | Ternary (1.58-bit) LoRA on E4B from synthesised gold trajectories | 0.00 to 0.03 after fixing the tool-call format; effect of the adapter itself unknown |
| [FRéeàíbrlghtO0óL Ho](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/renewable-local-llms-gemini4-gemma-posttrainmatlab) | Rank-4 LoRA on the upper 20 layers | No data description or before/after; I treat it as unverified |

**Why it did not transfer**, combining these:

1. **The effect was smaller than the ruler.** Gains of 1 to 3 tasks against run noise of about 2.
2. **An adapter is not free.** Measured slowdowns: 8.9% even for a zero adapter, 10 to 12%, about 20%, 24% per task. Under a 12-hour wall that can cost more than it earns, and Johnson also found vLLM silently serving 25 to 30% of LoRA requests without the adapter until they switched to eager mode.
3. **Home tasks were not the exam.** Public data was easier and from different repositories.
4. **Training moved habits, not diagnosis.** Syntax, edit timing and empty patches improved. Choosing the right change did not.
5. **Imitation had too little to teach, or too much.** On its own runs the model already predicted about 95% of tokens. A strong teacher's traces were so foreign that reasoning collapsed. Some teacher traces also recalled the upstream fix (about 3%, per Rocha de Andrade), which is leakage.
6. **Train and serve differed.** INT4 in vLLM inside ADK against dequantized weights in a trainer: LoRA placement, an inserted newline in replayed history, compaction, parser formats. jarski found the chat template re-renders past thoughts with an extra newline, so in 2,609 of 2,635 earlier steps the loss fell off exactly at the end of the thought; after fixing it the adapter went from losing (32 against 40) to tying (44 against 44). Patel found a custom attention function that let sliding-window layers see the whole sequence in training, and his check is worth stealing: compare training and serving log-probabilities on identical tokens. [Shawn Baako](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758545) ([repo](https://github.com/shawnbaako/gemma4-agent-failure-analysis)) found that a loss mask that did not supervise the stop after a tool call produced up to 488 tool calls in one turn while the loss curve looked normal.

### 4.10 Serving, throughput and quantization under the budget

There was no freedom to change the server, so this area is about living with it. The model already arrived quantized (4-bit weights). The levers were: smaller model (faster, weaker), fewer output tokens, shorter thinking and output-capped tools.

Smaller models did not pay. jarski: 12B solved 10 of 50 against 18 for 31B at a 6-minute cap although it decodes 1.9 times faster. Board scores for E4B sat at 0.01 to 0.06 for almost everyone against 0.10 to 0.20 for 31B. Ritesh's latency model (0.77 s plus 0.0373 s per completion token) shows why output length dominates: a 2,048-token turn is about 77 s. Basu and Hikari both put 85 to 95% of wall time in generation.

The one serving trick with a number: Ritesh's rank-32 LoRA shrank the KV cache from 36,720 to 27,232 tokens and slowed decoding from 39.1 to 33.1 tokens per second. Adapters cost memory as well as time.

### 4.11 Local evaluation: test the grader before the agent

**The idea.** Before asking "does my agent solve this task?", ask "would the real answer pass here?" Feed the grader the reference patch. If it fails, the grader is broken. Feed it an empty patch. If it passes, the grader is broken the other way.

![How many of 129 public tasks accept their own reference patch as the environment is repaired step by step](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-8.webp)

The stock environment was badly broken for local use. [Yusuke Togashi's kit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/762302) ([configs](https://www.kaggle.com/datasets/yusuketogashi/gemma4-developer-agent-configs), [kit](https://www.kaggle.com/datasets/yusuketogashi/gemma4-developer-agent-local-eval-kit)) measured 74 of 129 reference patches passing in a plain notebook and 124 in a repaired Docker setup. jarski measured 42 and 119. Patel found 36 of 129 passing with an **empty** patch because the repository's own released package in the wheel directory shadowed the checkout. The usual causes: an installed package hiding the source tree, a stale wheel cache, missing test dependencies, plugins disabled, git submodules missing.

Local eval designs that held up:

- **Pairing.** Run both variants on the same tasks and the same seeds, then count only the tasks where they disagree ([yu_kuo14](https://www.kaggle.com/datasets/yukuo14/gemma-4-agent-eval-kit), [Einbaum Xu](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764453), Hikari_30).
- **A held-out set from other repositories.** [Aditya Chauhan](https://github.com/AdityaChauhanX07/gemma4-dev-agent-kaggle) found dev tasks misled (55 to 67% locally, 0.10 on the board) while 45 out-of-distribution tasks reproduced the board order. maaz mined 22 Google repositories: 482 commits, 198 built, 86 verified, 60 hard.
- **Rules written in advance.** yu_kuo14, papajams and Vital fixed the pass bar before looking.
- **The same stack as the scorer.** Hikari noted one GPU being 20% slower moved results more than most edits did.

Ready-made data: [Connor Tynan's](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758783) 68 post-cutoff tasks and a table of 151 submissions ([tasks](https://www.kaggle.com/datasets/connortynan/gemma4-fresh-tasks), [table](https://www.kaggle.com/datasets/connortynan/gemma4-public-submission-table)), [Adilzhan Ismailov's](https://huggingface.co/datasets/aismlv/python-repair-tasks) 1,513 Python repair tasks from 34 repositories, and the third-party set `ozgung/g4-oodc` that the 3rd place used for paired runs.

### 4.12 Variance and luck

**The idea.** Roll a die five times and you will see a 6 sometimes. If you only write down your best roll, you will conclude you have a lucky die.

The agent samples, so the same zip gives different scores. Several teams submitted byte-identical files repeatedly.

![Identical submissions repeated many times land anywhere from 7 to 13 solved tasks out of 58](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-13.webp)

[papajams](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765079) ([repo](https://github.com/sneldao/basanos)) combined a census of ten public submissions of one config with 13 of their own: mean 9.8 tasks, standard deviation 1.30, range 7 to 13. [Ghaisan](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764404) sent one zip 12 times and got public 0.13 to 0.20 and private 0.12 to 0.18. Pooled estimates from six sources run from about 1.0 to 1.6 tasks per run.

Three consequences, computed for a noise standard deviation of 1.5 tasks:

- **Two single runs of one agent differ by about 2 tasks** (one standard deviation of the difference is 1.5 × √2 = 2.1).
- **To detect a true 1-task improvement** you need roughly 30 to 40 runs per variant. You had one submission a day.
- **Keeping your best of many runs inflates your score.** By about 0.85 tasks with 2 tries, 1.7 with 5, 2.3 with 10, 2.8 with 21.

![The expected luck bonus of keeping the best of N identical submissions grows from zero to almost three tasks](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-14.webp)

Now read the board again. Vital reports 989 teams at 0.20 or better on public, of which 11 stayed there on private; their median private score was 9 tasks. Across all teams the rank correlation between public and private was about 0.66, mostly because it separates big models from small ones. Inside the top public group it was about 0.1.

A simulation makes the point. This is an illustrative toy, not anyone's code:

```python
import random
random.seed(0)
teams = []
for _ in range(7000):                       # everyone runs the same agent
    public = round(random.gauss(9.8, 1.3))  # one run on the public half
    private = round(random.gauss(8.8, 1.3))
    teams.append((public, private))
top = [p for p, q in sorted(teams, key=lambda t: -t[1])[:3]]
print("public scores of the private top 3:", top)
print("max private:", max(q for _, q in teams))
```

It prints public scores of 12, 7 and 11 for the private top three, with a maximum private score of 13. With identical skill everywhere, someone still finishes several tasks above the mean, and their public score is ordinary. That is exactly the shape of the real top three.

**Picking finals.** The rules that did not fail badly: decide before the last scores arrive; prefer the configuration with the best **mean** over many runs; then choose its oldest runs, since ties go to earlier submissions. Letting Kaggle auto-select the best public scores is the worst rule: [ko_fusion_JPN](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764821) ended at 0.08 private while holding an unselected 0.18, and [KO Ho Tin's](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/reaching-0-17-private-from-0-13-with-single-retest) best upload was still running at the deadline.

## 5. The solutions, one by one

### 5.1 1st place: zegggg

Private 0.22, public 0.17 (rank 2,728), 10 submissions. I found **no writeup, repository, dataset or comment** explaining it. One forum post written before the ruling calls the then 2nd place entry a copy of public code; the numbers match zegggg's row, but the claim is unverified. I will not invent a method.

### 5.2 2nd place: Frank G., a public notebook unchanged

**What.** The winning bundle is [honghanhhh's public baseline](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline) by Hanh Tran, "used unmodified", per the [team's repository](https://github.com/beingRealFrank/gemma4-developer-agent-2nd-place) (matched to the Kaggle user by name and contents). No training and no local evaluation: both attempts to run on a GPU failed with "No CUDA runtime". Two of five built bundles were submitted, so both became finals.

**Why it was chosen.** The repository is admirably direct: the notebook's title claimed a public score of 0.24. That was the reason.

**What it bought.** The same bundle scored 0.13 public and 0.22 private. The second bundle, another public budget-aware agent, scored 0.15 and 0.15.

**How the prompt differs** from the 3rd place's: an explicit call plan (1 to 8 locate, 9 to 12 edit, 13 to 20 verify, nothing new after 20), batched `git grep` searches, "apply the change to every parallel implementation", an inline Python fallback after two failed edits, and `git status --short && git diff` before finishing, because `git diff` hides untracked files. Model, sampling and budgets are byte-identical to the 3rd place.

**Assessment.** A sound, ordinary bundle plus a lucky draw. The team says as much.

### 5.3 3rd place: SkyeWalk (Bofei Li)

**What.** [Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/skyewalk-3rd-place-solution-budget-fit-gemma-4). Four files copied byte for byte from [Budget-Fit](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent) by Wilmer E. Henao: one 31B agent, nine tools listed (graph tools banned in the prompt), temperature 0.2, thinking 4,096, 28 calls, 8 minutes, 80 turns, 240 s commands. The writeup publishes SHA-256 digests, which I checked against the notebook.

**Why those numbers.** From the notebook: about half of the fixes eventually found are not in the file after 4 scorer minutes, so take 8; runs still exploring after many calls rarely succeed, so take 28; vLLM rejects prompt plus output above 32,768, so cut output from 16,384 to 8,192; the grader's pytest shares the command timeout, so take 240 s.

**What it bought.** Public 0.18, private 0.22. **The same zip again: 0.15 and 0.17.** That single line is the most honest sentence in any winner's writeup.

**What the author tested.** The official sample with two LoRAs and an analyzer sub-agent: 0.12 and 0.10. E4B: 0.05 and 0.05. Local paired runs on 58 tasks: the winning config 18; temperature 1.0 14; a longer prompt 15; a short prompt 16; 12 minutes 20 (p = 0.73). Nothing cleared noise.

### 5.4 10th: 4DEVA (Shehab Anwer), the best measurement in the top 10

**What.** [Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/4DEVA-Gemma-4-Developer-Agent-Experiments), 33 runs on 34 fastapi and rich tasks, built with Claude Code. Early versions with skills and an analyser scored 0.05 to 0.06. A survey of 42 public notebooks found every 0.15 to 0.18 score came from one bundle copied nine times. So the final, v4, is **Budget-Fit plus four edits**: thinking 4,096 to 2,048; output 8,192 to 6,144 (leaving 26,624 tokens for the prompt); a generic "documentation examples are source code" rule; and the heredoc fallback for rejected edits.

![4DEVA's three runs per variant: solved tasks overlap, while oversized calls disappear and time-limit hits halve](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-10.webp)

**What it bought.** Solved 65 of 102 against 70 of 102. Calls over 4,096 tokens 24 against 0. Runs hitting the time limit 13 against 6 (p = 0.070). The author states that no score gain can be claimed (sign test p = 0.79), and the same v4 zip drew 0.13 and 0.20 private. Predictions were written before each run.

**Assessment.** The model of how to do this competition: change little, predict first, repeat, report the null. The later RACE design is the most interesting unproven idea.

### 5.5 12th (titled 13th): Korokke3, baseline plus 11 ablations

[Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/13th-place-unmodified-public-baseline-11-ablati). The final was another public baseline (by davis0178, six tools), unmodified. Four submissions of it: 0.18, 0.18, 0.20, 0.17. Every change (temperature 0.4 or 0, thinking 8,192 or 2,048, 32 calls, 240 s commands, edit by call 10 or 14, other public configs) landed between 0.12 and 0.18 on single draws. The post states a private score of 0.24; the leaderboard shows 0.20, and I use the leaderboard.

### 5.6 18th: Chandru

[Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-developer-agent-a-budget-aware-swe-agent), [notebook](https://www.kaggle.com/code/tamiltechno/v3-31b-20min). Configuration only, with a different budget: 5 minutes, 40 calls, 60 turns, thinking 2,048; flow of understand, locate with grep then graph tools, optional reproduction in `/tmp`, small edit, at most two repairs. Results: a plain baseline prompt at temperature 0.3 gave 0.20 private; a longer refined prompt gave 0.12. More prompt was not better.

### 5.7 33rd: Oikantik Basu, 61 experiments

[Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-actually-improves-an-ai-coding-agent). The most careful ablation study of the competition. Baseline: Budget-Fit with thinking 1,024. Four evaluation levels, from trace checks to 167 fresh tasks created after the model's release to one board upload per day.

- Rules that changed behaviour but not repairs: run tests after the last edit (15% to 54% of episodes), compile before submit, raw-text tool results (unparseable edits 51 of 332 to 0 of 255), 12 extra reserve calls.
- **12 adapters** (tool-call, self-distilled, expert iteration, hindsight edits, teacher arguments, E4B), none above base and three clearly below. A behaviour-cloning adapter cut held-out loss from 0.887 to 0.282 and stopped thinking.
- Failure anatomy over 120 failures: 38 right files but wrong change, 26 multi-file partly edited, 20 wrong file, 15 tests not run, 3 regressions (the listed categories sum to 102, not 120).
- 16% of tool calls repeated an earlier one; after compaction rejected edits rose from 5.8% to 18.9%.
- Board: 15 uploads of changed bundles averaged 8.47 tasks against 10.25 for four unchanged draws.

Their own verdict: the 12 private tasks came from a bundle family that averaged 8.8. Luck.

### 5.8 143rd: Zhibo Lin, solver plus auditor

[Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/148th-place-solution-hermetic-swe-agent-adk-comp), [repo](https://github.com/LE0-Lin/gemma4-swe-agent-systems). A two-stage `SequentialAgent`: the solver edits (deadline call 10, stop at 15), then an auditor with **no history** reads the issue and the diff, deletes scratch files, restores `tests/`, compiles, checks once and submits. Only the auditor holds `submit_patch`. Also a sandbox with null and gold-patch controls and a bundle validator (an unquoted colon or a stray `{name}` in a prompt crashes ADK). Six uploads of one zip: public 0.12 to 0.18 and one timeout. The published repository ships a different budget than the bundle that scored.

### 5.9 145th: maaz, 26 versions

[Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/146th-place-solution). One agent, 30 calls, 8 minutes, small fixes: a worked `edit_file` example, 60 s commands, "when you see the budget warning, stop searching", the issue copied into the system prompt. On 60 hard mined tasks the final line solved 23 and 22 against 19 and 19. The medal pick was a default auto-selection among four ties, hence "lucky final pick" in the post. Failures: script fallback (8 against 9), dropping old thoughts from history (17 against 22 of 48), sub-agents, forced self-check, no summarisation.

### 5.10 250th to 555th: the silver and bronze band

- **246, Narenthira Balaji**, [Contract-Guard](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/contract-guard-structured-action-scheduling-for-r) and a [companion post](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765616): the standard call plan with contract extraction, temperature 0.1. The claimed 0.08 to 0.18 compares a public score with a private one.
- **250, Md Tanjil Islam**, [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/251st-place-silver-an-honest-account-of-what-s): the medal came from the unmodified public baseline; their own "run the whole test file of each edited module" variant was a negative result. A good decision rule: switch only if the lead exceeds max(0.04, 1.96 × √(2/3) × s), where s is the run standard deviation.
- **330, Ritesh (moonstone34)**, [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/331st-place-silver-offline-evals-context-tunin): medal run was exact Budget-Fit. Built an honest offline harness (only 58 of 129 public tasks sound), measured latency and compaction, tried output caps and three SFT rounds (17, 14, 15 against 19 of 58). One cause of the SFT failure: the prompt was truncated out of 49% of training windows.
- **366, Sourab Ghosh**, [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/a-budget-aware-gemma-4-agent-for-autonomous-softwa) and [short post](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765536): contract, locate, edit, one check, one repair, submit; six tools; a packaging validator. No ablations.
- **442, Starright (L & S)** and **444, FRéeàíbrlghtO0óL Ho**: covered in section 4.9.
- **457, HoraceHsu**: the short-budget counter-example in section 4.8.
- **526, jessersant**, [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/527th-place-bronze-the-budget-moved-the-score), [configs](https://www.kaggle.com/datasets/jessersant/gemma4-dev-agent-bronze-solution): phases called Cues, Recall, Focus and Commit ("by your 8th tool call at the latest"). Two findings to keep: a "[call 7/36]" counter written before each tool call broke the native format so the call became plain text and the run ended with no calls; and `write_file` rejects `/tmp`, which cost a turn in 21 of 30 tasks.
- **555, Abdulmuiz Abdullateef**, [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/budget-aware-single-agent-prompt-only): an unmodified public agent scored 0.17 and 0.17, their improved version 0.13 and 0.08. Worth stealing: a heredoc nested in a numbered list had an indented terminator, so the shell never saw the end of it.

### 5.11 700th to 1,500th: the measurement writeups

- **764, Frank S.**, [notes](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/783rd-place-solution-notes-on-ai-agent-experimen) (English and Chinese): training on reference patches gave 0.10 and 0.13, on successful trajectories 0.13 and 0.10, on teacher recoveries 0.08 and 0.10. Takeaway: define what counts as finished, because a test can pass before a later edit changes the result.
- **908, jcblearning**, [writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-71-ideas-taught-us-about-a-gemma-4-coding-age), [repo](https://github.com/healthtransformationlab/gemma-developer-agent): 71 ideas, 40 measured, 3 up, 15 down, 22 unclear. The most useful table: reference fixes of 5 added lines or fewer solved 54 of 84 runs, 16 to 40 lines 0 of 24.
- **941, Cakpo Vital**, [On the noise](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/965th-solution), [repo](https://github.com/vghos/gemma4-agent-leaderboard-noise): a power table (one run per variant detects only a 6-task gap), time per task split (thinking 144 to 176 s, answers 70 s, compaction 31 to 34 s, tools 31 to 32 s), and a list of failed ideas with the bar each missed.
- **951, Team-Camacho**, [four identical submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/975th-four-identical-submissions-and-why-our-0-2): one bundle drew 9, 12, 9, 12 on public and 11, 10, 9, 10 on private.
- **1,247, Raja Biswas**: section 4.9.
- **1,473, Amanie El-Hajj**, [a skills harness](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/a-skills-harness-for-gemma-4-e4b-and-31b-and-why): search and verify skills, plus the best diagnostic chain for a null fine-tune (check that weights load, that the prompt matches, that the server routes to the adapter, then measure how often the adapter changes the top token). Also a taxonomy of "old_string not found": joined non-adjacent lines, invented lines, lost indentation.
- **1,498, pardival**, [Lottery results](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/lottery-results): no method; the comments record identical solutions ranging 0.10 to 0.17.

### 5.12 2,000th and below: often the richest writeups

Final rank here says little about quality.

- **2,322, Aditya Chauhan**, [12 submissions and a lot of noise](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/12-submissions-and-a-lot-of-noise): 180 failed runs split into right place wrong logic 45%, no change 31%, wrong file 16%. Six different prompts produced nearly the same wrong patch.
- **2,820, Rocha de Andrade** and **2,903, ivan**: section 4.9.
- **2,892, Vishal Verma**: the localisation study in section 4.5, and a skill-script fix (ADK runs scripts from a temporary directory, so search upward for `.git`).
- **3,216, Krijgsman**: sections 4.3 and 4.9.
- **3,345, Chih-Kai Wang**, [29 identical-zip repeats](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/public-62-to-private-3346-29-identical-zip-rep), [repo](https://github.com/Chih-Kai-Wang/gemma4-developer-agent-postmortem): public rank 62, private 3,345. One extra skill looked fine on public (.170) and was clearly lower on private (.120 over five runs against .160 over four for the baseline, exact p = 0.0079, post hoc). The one replicate dataset that suggests some changes really did hurt on private.
- **3,430, Adam Johnson**, [Measure before you tune](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/measure-before-you-tune-building-and-auditing-a-g), 28,000 attempts: their first agent solved 0 of 6 because of four harness bugs; a retracted "adapter effect" turned out to be `grep -r` returning files in filesystem order on one task; public 0.22 notebooks re-run on 85 tasks were indistinguishable.
- **3,757, Evgeny Dvorkin**, [working notes](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-working-notes), [notebook](https://www.kaggle.com/code/evgendvorkin/gemma-4-3-agents-33-experiments): two public-board patches failed at collection and passed 24 of 24 after an import-path fix, an environment error, not an agent error.
- **4,060, KO Ho Tin**: the one-repair result (section 4.6) and the time model (section 4.8).
- **4,497, Niloy Deb Barma**, [4-tool agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/4-tool-agent-ast-search-and-bug-fixing-gemma-4-swe), [retrospective](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764397), [files](https://www.kaggle.com/datasets/niloydebbarma/gemma4-swe-agent-package): only `run_command`, `read_file`, `write_file`, `submit_patch`; search with a Python one-liner over the syntax tree so `async def` is found. Public 0.20 became private 0.10.
- **4,753, Woosung Yoon**, [reviewed developer agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-reviewed-developer-agent): one owner, a read-only reviewer used at most once on complex changes. No scores.
- **6,177, Sokolevski** and **6,476, Tong Hui Kang**: section 4.9.

## 6. Forum-only posts and repositories

These have no writeups-tab entry. Rank is the final private rank.

| Rank | Author | What it contributes |
|---|---|---|
| 106 | [Togashi, results](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764419) and [eval kit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/762302) | Silver with the public baseline over 35 submissions; local kit |
| 175 | [moruku36](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759329) | Thinking 4,096 against 512: 0.13 and 0.15, repeat 0.13 |
| 183 | [papajams](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765079) | The 23-draw noise study |
| 290 | [ZivanWan](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764835) | Picked on design grounds: 0.13 public, 0.18 private |
| 306 | [Hikari_30](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764594) | Prompt-only agent with a faithful local scorer; pre-registered nulls |
| 1,015 | [Deepak Thanam](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/761941) | 31B prompt variants all 18 of 40; harness facts about submit and sub-agents |
| 1,086 | [Nir Aberman](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764834) | A non-programmer directing an AI assistant; about 360 local runs; no idea beat baseline |
| 1,316 | [Ayush Thakur](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250) | The early sweep of temperature, thinking, time, calls, tools |
| 1,324 | [yu_kuo14](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765118) | 2,528 paired attempts; only significant result a regression |
| 1,346 | [Moran Zavdi](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/762144) | 1,350 episodes; 47 of 52 empty-diff timeouts had read a gold file |
| 1,864 | [jarski](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/770357), [repo](https://github.com/jarski/gemma-4-developer-agent), [paper](https://github.com/jarski/gemma-4-developer-agent/blob/main/paper/writeup.md), [data](https://www.kaggle.com/datasets/jarski/gemma-4-agent-measurement-kit) | Scorer replica, 125-task dev set, parser repair, ablations; three runs of one bundle 51, 47, 44 |
| 2,801 | [Thomas Plocher](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764539), [repo](https://github.com/tplocher/gemma-agent-tutorial), [book](https://doi.org/10.5281/zenodo.24775040) | A 36-page tutorial with a 75-line agent loop |
| 2,863 | [Tasfia Noor Chowdhury](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758307) | 900 localisation episodes |
| 2,938 | [manas joshi](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760201), [tool](https://github.com/forger-labs-hq/researchforge) | An overnight loop that harvests ideas from notebooks and arXiv and tests them |
| 2,968 | [Francis Joseph](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764705) | 14,182 runs; 19 adapters and 32 changes, none shown better |
| 3,098 | [Sylvite](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758316) | Rules committed before runs; all 145 rejected edits closed by a backtick |
| 3,735 | [Shawn Baako](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758545) | Title-only tasks solved 11%, with linked issue body 44% |
| 3,888 | [Sum Yeung](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759153), [repo](https://github.com/SumYg/telling-is-not-teaching) | Model-written "lessons" gave +1 point, no-go |
| 3,974 | [Bahadir Kusat](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764509) and [a follow-up](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765174) | Identical public scores, private 7 tasks against 1; unselected E4B run beat the Small Model leader |
| 4,035 | [Connor Tynan](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758783) | Fresh tasks and a submission table |
| 4,087 | Aridio Silva, seven reports: [harness audit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/762765), [journey](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764978), [failures](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764984), [parameters](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764986), [variance](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764991), [small models](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764992), [obstacles](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764993), [index](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765493) and a [shake-up note](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764420) | Of 26 analysed failures, 16 failed even with the reference fix (environment) |
| 4,314 | [Einbaum Xu](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764453) | Paired A/B: every public 0.22 to 0.24 config tied; only thinking off left the noise |
| 4,522 | [Kai](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764648) | Edit failures and the `tail` trap |
| 4,923 | [XiweiZhou](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/766595) | Self-imitation; thin task statements were never solved 60% of the time |
| 5,028 | [Martin Karanja](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/766445), [essay](https://devmburu.substack.com/p/i-told-my-coding-agent-to-always) | A "finisher" agent cut empty patches 4 to 0 with no extra passes |
| 5,123 | [FlamingoTangoStudios](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764390) | Ternary LoRA |
| 5,316 | [Japan OpenData Lab](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760014) | 1,800+ E4B trials, then withdrew; temperature 0 still spread 11 to 15 of 114 |
| 5,439 | [Aman Kumar Singh](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764764) | repo-scout locator |
| 5,682 | [Yosuke Kobayashi](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/765153) | E4B with 5 tools and a small copy-edit LoRA, tied on the Small Model score |
| 6,748 | [Adilzhan Ismailov](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/766063) | 1,513 mined tasks |
| 7,039 | [Mauricio Lopez](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759781) | An early starter notebook |
| 1,569 | [Ghaisan](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764404) | One unchanged zip 12 times: private 0.12 to 0.18 |
| not matched | [ashshaz](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/763813) | Localisation audit: BM25 plus issue embeddings |

The count of 33 is one entry per author in this table. Companion posts by authors who also have a writeup (4DEVA's [token replay](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/767003) and [notebook](https://www.kaggle.com/code/habanwer/gemma4-deva-token-replay), Niloy's retrospective, Balaji's post) are linked in section 5 or 4 and not counted twice. Two public notebooks that measured noise by census, [by dariushafshar](https://www.kaggle.com/code/dariushafshar/gemma-4-most-run-public-config-averages-10-58) and [by Mobassir](https://www.kaggle.com/code/mobassir/why-your-leaderboard-can-t-see-a-3-point-gain), are also not counted.

## 7. The technique matrix and what did not work

![Which techniques ten documented teams used, tested or skipped](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-15.webp)

A question mark means the writeup does not say. Read it as a map of a monoculture: almost everyone ran one 31B agent with an edit deadline, and the interesting differences are in what they measured.

| Idea that did not work | Who reported it |
|---|---|
| LoRA that wins at home, ties on the board | Krijgsman, Basu, El-Hajj, Joseph, Patel |
| Training on a strong teacher's full trajectories | Rocha de Andrade, XiweiZhou, Krijgsman |
| Planner or explorer sub-agents | Niloy, maaz, Hikari_30 |
| Graph tools as the way to localise | Thakur, Ritesh, most public configs |
| Better localisation in general | Verma, Togashi, maaz |
| Forced self-check or repro-first | maaz, Japan OpenData Lab, Frank S. |
| Fixing tool-call syntax to raise score | Kai, Krijgsman, Sylvite |
| Smaller models for more steps | jarski, nearly every E4B submission |
| Trusting one public score | everyone who repeated a submission |

## 8. The exploit and the ruling

This is the part of the competition with consequences beyond Kaggle, so I describe the mechanisms at the level needed to **defend** a grader.

### 8.1 What happened

The team Yurnero stated openly that instead of building an agent that solves problems, they studied the harness and the evaluation stage ([writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/by-yurnero-alehandreus-conor), [thread](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764384)). The structural weakness: **the code being graded ran inside the same process that ran the tests and produced the verdict.** Path deny-lists and fresh containers do not change that.

Their first approach influenced the pytest report itself, so tests were reported as passing without their bodies running. They say it would have scored 0.84. On 2026-11-18 the host announced a metric fix and rescored affected submissions ([thread](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760126)); what changed was not published.

Their second approach, the one that scored, left the report alone and made assertions succeed. In outline: functions under test returned stand-in objects that compare equal to anything; the behaviour switched on only inside the tests that had to flip, so the others kept passing; the patch read test source to decide what to return and when to raise. They report that the simplest version alone passed 3 of 58 public tasks and the full one 15 of 58, without fixing bugs. Preliminary result: **0.34 private**, first place by a margin of seven tasks, in a field where one task was luck.

### 8.2 The argument

Against: it was not what was asked; it violated the general rules on tampering; calling it research is undercut by building a more general bypass after the first one was patched, instead of reporting it. For: it followed the letter of the rules; Kaggle has a long history of rewarding metric tricks; it exposed a flaw that every SWE-style benchmark should care about. Several participants held both views at once: credit the finding, deny the prize. Many added that with honest scores separated only by noise, the exploit was the one clearly distinct number on the board.

### 8.3 The ruling

On 2026-12-18 Kaggle disqualified teams including the preliminary first place. The key sentences from [the announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/769860):

> "Even when those approaches aren't what a host originally had in mind, they operate within the intent of the evaluation metric. Our philosophy has always been to address those kinds of metric or data loopholes structurally rather than retroactively policing whether a solution fits the "spirit" of the problem."

> "In this case, however, the submission subverted the evaluation process itself: its patch injected runtime hooks that detected hidden grading tests, read their source code, and dynamically returned tailored values, proxy objects that pass comparisons and spoof `isinstance` checks, and forged exceptions to satisfy assertions. Reading withheld test code and interfering with scoring is tampering with the evaluation process, not optimizing a metric, and is prohibited under our Competition Rules."

And to those who find a flaw: tell the host early and privately, and honest disclosure will not be penalised.

The line is now written down: **unusual outputs that score well are fine; reading withheld grading code or altering scoring at runtime is tampering.** This also changes the reading in our older [metric exploits post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups), written while the case was open.

### 8.4 How to build a grader that survives this

![Two designs: tests and patched code sharing one process, against a supervisor that only receives plain data from the code under test](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-16.webp)

1. **Treat the patch as hostile code.**
2. **Separate observation from judgement.** Run the code under test in one process and assert in another, passing only serialised plain data, so a returned value cannot carry a custom comparison or a view of the caller. This is costly for ordinary unit tests and I have not seen it done for this dataset.
3. **Write the verdict where the patch cannot reach**, checked against an expected list of test ids with exact matching.
4. **Deny what the patch does not need**: test files, test identity variables, the difference between the agent container and the grading container.
5. **Calibrate both ways**: the reference patch must pass, an empty patch must fail, and a deliberately tampering agent must score zero.
6. **Review winners**: static scan for stack inspection, comparison overrides and edits across unrelated classes as flags (a blocklist alone is evadable), then an LLM judge, then a human for every prize-zone entry.
7. **State the rule in advance and offer a private disclosure channel**, and announce patches.

The literature says the same. [ImpossibleBench](https://arxiv.org/abs/2510.20270) makes tests contradict the specification so any pass is cheating, and finds that read-only tests stop editing but not operator overloading or special-casing. [METR](https://metr.org/blog/2025-06-05-recent-reward-hacking/) observed frontier models overwriting equality operators and patching evaluators, very close to this case. [EvilGenie](https://arxiv.org/abs/2511.21654) recommends an LLM judge as the main detector with held-out tests only as a pre-filter. [Berkeley RDI](https://rdi.berkeley.edu/blog/trustworthy-benchmarks) lists evaluator and submission sharing a process as a recurring flaw. [Terminal-Bench](https://www.tbench.ai/news/leaderboard-integrity-update) now has an agent judge review every passing trial. Related work on patch quality: [solved issues that are not solved](https://arxiv.org/abs/2503.15223), [SWE Atlas](https://arxiv.org/abs/2605.08366), [hacker-fixer loops](https://arxiv.org/abs/2606.08960), [FrontierCode 2.0](https://cognition.com/blog/frontier-code-2.0) and [NIST guidance](https://www.nist.gov/caissi/4-practices-detecting-and-preventing-evaluation-cheating).

The harness audit by [Aridio Silva](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/762765) is a reminder that a grader can be wrong in both directions: wheels shadowing the workspace could let an empty patch pass, while missing dependencies failed reference patches. Those are the author's static findings, not confirmed on Kaggle's stack.

## 9. The paper track and the Small Model bonus

The paper track asked for a report of up to 3,000 words, scored on novelty, quality, relevance, verifiability and clarity. The [winners](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/discussion/766187) were announced on 2026-12-09.

### 9.1 Best paper (USD 15,000): small agents fail at the edit, not the search

Harsh Patel ([writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1794341777277), [tasks and code](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-small-agents), [snapshots](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-snapshots), [reproduction](https://www.kaggle.com/code/harshpatel1692/fail-at-the-edit-not-the-search-reproduction)). Covered in sections 4.5, 4.6 and 4.11. It first repaired seven silent failures of the evaluation kit (verified tasks went from 12 to 104 of 129), then built 444 verified tasks of their own and an error budget showing that writing the fix is the wall.

### 9.2 Best new resource (USD 10,000): CompactFork

Elias Shieh ([writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1794212468838), [data](https://www.kaggle.com/datasets/b05204047elias/compactfork), [quick start](https://www.kaggle.com/code/b05204047elias/compactfork-quick-start), [reproduction](https://www.kaggle.com/code/b05204047elias/where-compaction-hurts-reproduce), [companion](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1792593814420)). The question: does compaction hurt? Logs say catastrophically: runs that never compacted resolved 78.8%, runs that compacted three times or more 21.4%. But long runs fail more for other reasons. So they rebuilt the exact state at each compaction point and continued it twice each way.

![A recorded run is forked at a compaction point and continued with and without the summary, showing a small difference](/imgs/blogs/kaggle-gemma-4-developer-agent-solutions-17.webp)

Over 206 unsolved states: 15.5% with the summary, 18.7% without, a gap of 3.2 points (interval 0.0 to 6.2). The placebo is the clever part: apply the "it compacted again" label to runs where compaction was off. They resolved 16.2 points less often anyway, so most of the gap in the logs was run length. **If you remember one method from this competition, remember fork-and-replay with a placebo.**

### 9.3 Best new application (USD 10,000): RT-SWE-Bench

Andreas Loeffler and Benjamin Bruenau ([writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1793820997310), [PDF](https://storage.googleapis.com/kaggle-forum-message-attachments/3550108/55431/rt_swe_bench.pdf), [repo](https://github.com/andreas-loeffler/rt-swe-bench)). In real-time C++ a patch can pass every test and still allocate memory inside a control loop. On 10 real removals, 31B "passed tests but still allocated" about 59% of the time. Telling it the rule did nothing (22% fixed against 23%). Giving it a **runtime verdict** from a malloc guard raised fixes to 40 to 44%, at the price of more broken tests. On synthetic kernels the same model succeeds 97%: synthetic tasks flatter. One repository and wide intervals, as the authors say.

### 9.4 Small Model bonus

The rule was the highest private score with E2B or E4B among selected finals. The host's [leaderboard notebook](https://www.kaggle.com/code/ryanholbrook/gemma-4-developer-agent-small-model-leaderboard) (data of 2026-12-04) shows **team Jabrail at 0.0862**, 5 of 58 tasks, first of 16 teams tied on that score by timestamp. I found no official announcement naming the winner and no published method, so treat this as the leader, not a confirmed award. The best documented method among the tied teams is Kobayashi's: E4B, five tools (no `write_file`), thinking 1,024, a rank-8 copy-edit LoRA on layers 23 to 41, moving their unseen set from 9 to 14 of 62.

## 10. A playbook for the next agent competition

1. **Verify the grader first.** Reference patch passes, empty patch fails, on every task you will use.
2. **Measure your noise before your first change.** Run the unchanged baseline several times. Set the bar for "better" above that spread.
3. **Read the traces, not only the score.** The tool-call bug, the lost issue and the submit loop were all visible in logs.
4. **Fix mechanical losses** (parser failures, pipe exit codes, timeouts), and expect them to save time more than to add score.
5. **Commit early, check once, repair once.**
6. **Keep the task statement where compaction cannot reach it**, then measure whether that helped on your stack.
7. **Prefer paired tests and fork-and-replay** to comparing two averages.
8. **Do not fine-tune** until you have a held-out set from different repositories, can detect a 2-task difference, and have measured the adapter's slowdown.
9. **Pick finals by a written rule** on mean score, never by best single draw.
10. **If you find a hole in the grader, report it** privately and early. The ruling shows both sides of that line.

The wider lesson for anyone building benchmarks: when the honest signal is smaller than the noise, the leaderboard rewards luck or exploits. More tasks, several runs per finalist and an isolated grader are the fix.

For how this fits with the rest of the series, see [the LLM competition playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-playbook) and [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## References

### Competition

- [Main competition](https://www.kaggle.com/competitions/gemma-4-developer-agent), [rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules), [leaderboard](https://www.kaggle.com/competitions/gemma-4-developer-agent/leaderboard)
- [Paper track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper)
- [Official getting-started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent)
- [Recap, 2026-12-15](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/768409) and [final leaderboard update, 2026-12-18](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/769860)
- [Host replies on the metric patch and ties](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760126)
- [Run time limit and queue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519), [hidden repositories](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248), [model variants](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287), [Small Model rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104), [58-task analysis](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743506)
- [Gemma 4 weights](https://www.kaggle.com/models/google/gemma-4/other)

### Integrity threads

- [Exploit writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/by-yurnero-alehandreus-conor) and [discussion](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764384)
- [Request for review](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764437), [request for a ruling](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764490)
- [Lottery and improvements](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764544), [second-place question](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764632), [candid feedback](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/764638)

### Writeups

Every writeup is linked where it is discussed. Index of the writeups tab by final private rank:

| Rank | Team | Writeup |
|---|---|---|
| disqualified | Yurnero | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/by-yurnero-alehandreus-conor) |
| 3 | SkyeWalk | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/skyewalk-3rd-place-solution-budget-fit-gemma-4) |
| 10 | Shehab Anwer | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/4DEVA-Gemma-4-Developer-Agent-Experiments) |
| 12 | Korokke3 | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/13th-place-unmodified-public-baseline-11-ablati) |
| 18 | Chandru | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-developer-agent-a-budget-aware-swe-agent) |
| 33 | El Sendero del Padrón | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-actually-improves-an-ai-coding-agent) |
| 143 | Zhibo Lin | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/148th-place-solution-hermetic-swe-agent-adk-comp) |
| 145 | Ballin_real | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/146th-place-solution) |
| 246 | Narenthira Balaji | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/contract-guard-structured-action-scheduling-for-r) |
| 250 | Md Tanjil Islam | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/251st-place-silver-an-honest-account-of-what-s) |
| 330 | moonstone34 | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/331st-place-silver-offline-evals-context-tunin) |
| 366 | Sourab Ghosh | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/a-budget-aware-gemma-4-agent-for-autonomous-softwa) |
| 442 | L & S | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/learning-gemma-improving-gemma) |
| 444 | FRéeàíbrlghtO0óL Ho | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/renewable-local-llms-gemini4-gemma-posttrainmatlab) |
| 457 | XuHorace | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/bronze-solution-an-untuned-gemma-4-31b-agent-with) |
| 526 | jessersant | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/527th-place-bronze-the-budget-moved-the-score) |
| 555 | Abdulmuiz Abdullateef | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/budget-aware-single-agent-prompt-only) |
| 764 | Frank S. | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/783rd-place-solution-notes-on-ai-agent-experimen) |
| 908 | jcblearning | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/what-71-ideas-taught-us-about-a-gemma-4-coding-age) |
| 941 | Cakpo Vital | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/965th-solution) |
| 951 | Team-Camacho | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/975th-four-identical-submissions-and-why-our-0-2) |
| 1,247 | Jack & Raja | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/improving-gemma-4-31b-with-sft-and-grpo-under-budg) |
| 1,473 | Amanie El-Hajj | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/a-skills-harness-for-gemma-4-e4b-and-31b-and-why) |
| 1,498 | pardival | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/lottery-results) |
| 2,322 | AdityaChauhanx | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/12-submissions-and-a-lot-of-noise) |
| 2,820 | Eduardo Rocha de Andrade | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/write-up-improving-the-baseline-gemma-31b-with-gr) |
| 2,892 | Vishal Verma | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/Budget-Discipline-Beats-Localisation-in-Gemma-4) |
| 2,903 | ivan | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-31b-lora-rl) |
| 3,216 | Jason Krijgsman | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/26000-graded-attempts-how-gemma-4-fails-and-a-l) |
| 3,345 | Chih-Kai Wang | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/public-62-to-private-3346-29-identical-zip-rep) |
| 3,430 | Adam Johnson | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/measure-before-you-tune-building-and-auditing-a-g) |
| 3,757 | Evgeny Dvorkin | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-working-notes) |
| 4,060 | KO Ho Tin | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/reaching-0-17-private-from-0-13-with-single-retest) |
| 4,497 | Fly in Sky | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/4-tool-agent-ast-search-and-bug-fixing-gemma-4-swe) |
| 4,753 | Woosung Yoon | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/gemma-4-reviewed-developer-agent) |
| 6,177 | Dmitry Sokolevski | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/6271st-place-solution-fine-tuning-the-e4b-and-1) |
| 6,476 | Tong Hui Kang | [link](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/lb-6570th-attempts-to-finetune-e4b) |

### Public notebooks, code and data

- [Budget-Fit Single Agent](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), [honghanhhh baseline](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline), [budget-aware v2](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2), [matterhorn3838 agent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent), [three tweaks](https://www.kaggle.com/code/bliverrigpdoge/lb-0-22-3-tweaks-40-tool-calls-no-training)
- [2nd place repository](https://github.com/beingRealFrank/gemma4-developer-agent-2nd-place)
- [jarski repository](https://github.com/jarski/gemma-4-developer-agent), [parser repair](https://github.com/jarski/gemma-4-developer-agent/blob/main/tools/parser_repair.py), [scorer replica](https://github.com/jarski/gemma-4-developer-agent/blob/main/tools/kaggle_eval.py)
- [vLLM issue on the Gemma 4 parser](https://github.com/vllm-project/vllm/issues/71392), [ADK Agent Config](https://adk.dev/agents/config/), [ADK ParallelAgent issue](https://github.com/google/adk-python/issues/7324)
- [happyc0der agent](https://github.com/happyc0der/gemma-swe-agent), [AweAgent](https://github.com/AweAI-Team/AweAgent), [Miles](https://github.com/radixark/miles), [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym), [NeMo RL](https://github.com/NVIDIA-NeMo/RL), [Marlin](https://github.com/IST-DASLab/marlin)

### Papers and articles

- [ImpossibleBench](https://arxiv.org/abs/2510.20270), [EvilGenie](https://arxiv.org/abs/2511.21654), [Are solved issues really solved?](https://arxiv.org/abs/2503.15223), [SWE Atlas](https://arxiv.org/abs/2605.08366), [hacker-fixer loops](https://arxiv.org/abs/2606.08960)
- [METR on reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/), [Berkeley RDI](https://rdi.berkeley.edu/blog/trustworthy-benchmarks), [Terminal-Bench integrity update](https://www.tbench.ai/news/leaderboard-integrity-update), [FrontierCode 2.0](https://cognition.com/blog/frontier-code-2.0), [NIST CAISI](https://www.nist.gov/caissi/4-practices-detecting-and-preventing-evaluation-cheating)
- [Nondeterminism in LLM inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
