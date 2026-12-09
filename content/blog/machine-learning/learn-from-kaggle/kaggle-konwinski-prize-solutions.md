---
title: "Konwinski Prize: how the top 20 teams handled a metric that punishes wrong patches"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top 20 finishers in Kaggle's Konwinski Prize, a contamination-free SWE-bench: why the winner resolved only 9 of 120 new GitHub issues, how to decode a leaderboard score into right, wrong and skipped, and why executable reproduction tests separated the top from the rest."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "swe-bench", "code-agents", "agentless", "selective-prediction", "benchmark-contamination", "reproduction-tests", "qwen2-5-coder"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 56
---

> **TL;DR.** The Konwinski Prize (December 2024 to July 2025) was SWE-bench with the answers not yet written: the private test was 120 GitHub issues opened *after* the submission deadline, so no model could have memorised them. A wrong patch cost exactly as much as a right one earned. The winner, Eduardo Rocha de Andrade (private 0.058242), resolved 9 issues, broke 2 and skipped 109: a 7.5% resolve rate at 82% precision. The decisive lever was **test-time compute spent on verification**: the model wrote its own reproduction test before touching the code, and a patch shipped only if that test flipped and the repo's own tests did not regress. The one lesson: when wrong answers are expensive, the system you are really building is a judge of its own work, and the best judge is something you can execute.

![Lever strip with Test-time compute lit for verification and Metric insight lit secondarily](/imgs/blogs/kaggle-konwinski-prize-solutions-1.webp)

The strip above is the frame for every post in this series, with the decisive lever lit. Here it is test-time compute, but not the kind the AIMO winners spent on sampling more answers. The Konwinski winners spent their compute on *rejecting* answers. Every top-20 team skipped at least 107 of 120 issues, and what separated the podium from the rest was how they chose the 11 or 12 to keep.

This post synthesises every published solution and the material behind it. The competition's writeups tab lists exactly seven, and a sweep of the forum found no other "Nth place" post: **7 writeups found, all covered**, every one of them from the top 20 (ranks 1, 2, 3, 4, 5, 8 and 15). Beyond the writeups, this version reads the code the teams released: the winner's three notebook versions and his modified Agentless source, 3rd place's solution package and LoRA training logs, the 4th- and 5th-place notebooks, the GitHub notebook of 6th place (which has no writeup), the starter notebook five teams forked, and the comment threads where the top teams answered questions. Every top-10 team with material gets its own analysis and figure; the twelve top-20 teams with nothing public are named as "no writeup", with their record decoded from the score and nothing invented about their method. If you are new to the series, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

Andy Konwinski put up the money himself and wrote the overview in the first person, offering a million dollars "for the AI that can close 90% of new GitHub issues." His [launch post](https://andykonwinski.com/2024/12/12/konwinski-prize.html) gives the reason: SWE-bench's test set is public and its repositories sit in pretraining data, so "we will collect a new test set after the submission deadline", using SWE-bench's own collection pipeline with SWE-bench authors Carlos E. Jimenez and John Yang advising. The competition opened on 2024-12-11 and closed submissions on 2025-03-12. Then came a **forecasting phase**: the hosts collected fresh GitHub issues from real Python repositories after the deadline and ran every frozen submission against them. Kaggle's recap counts 471 teams from 61 countries.

![Budget card next to an illustrative issue: issue and repo snapshot in, a git diff or SKIP out, scored by F2P and P2P tests](/imgs/blogs/kaggle-konwinski-prize-solutions-2.webp)

The input is SWE-bench shaped: a repository snapshot plus one issue's problem statement. The output is a git diff, or nothing. The scorer applies the diff and runs the repo's own tests: **fail-to-pass (F2P)** tests, which failed before the real fix and must pass after it, and **pass-to-pass (P2P)** tests, which must still pass. Both must hold for the issue to count as resolved.

Internet is off. Each issue must finish within 30 minutes of being served. The notebook gets 9 hours in the training phase and 24 hours in the forecasting phase, on a 4x NVIDIA L4 machine (96 GB of VRAM in total). Only open-source code and open-weight models were eligible for prizes.

The **public** leaderboard ran on 71 historical issues, a count players worked out from the score decimals. Their real fixes could be scraped from GitHub, so everyone knew the public leaderboard leaked. The **private** set, the one that paid, was 120 new issues; the hosts had announced "approximately 150 to 200", and 120 is what the scores imply, consistent with the winner's own 9 + 2 + 109.

The prize pool was USD 1,225,000, but only USD 100k (50k, 20k and three of 10k) was paid: the bonuses for resolving 30% to 90%, and USD 775,000 more for 90%, went unclaimed.

## 2. The metric, worked on a toy

Let $a$ be the number of issues resolved, $b$ the number of wrong patches, and $c$ the number skipped. The score is

$$
\text{score} = \frac{a - b - c / 10{,}000}{a + b + c}, \qquad \text{score} = -1 \text{ if } a = 0 .
$$

Read it as a bet on every issue. A right patch earns one point, a wrong patch loses one, and a skip costs a ten-thousandth. The skip cost came in a metric revision on 2025-01-17 ([discussion 557133](https://www.kaggle.com/competitions/konwinski-prize/discussion/557133)), so that skipping everything no longer scores zero. The $a = 0$ rule means you cannot sit the competition out.

![Five strategies on 120 issues: skip all scores -1, attempt all at 25% scores -0.5, 15 right and 15 wrong about zero, one sure fix +0.008234, the winner +0.058242](/imgs/blogs/kaggle-konwinski-prize-solutions-3.webp)

The winning score of the whole competition is a sliver next to what careless attempting costs. Attempting all 120 and getting a quarter right scores $(30 - 90)/120 = -0.5$. Getting 15 right but also submitting 15 wrong scores slightly *below* zero, because the 90 skips each cost a ten-thousandth. One sure fix and 119 skips beats both.

The decision rule falls out in one line. If you would get an issue right with probability $p$, attempting it changes the numerator by $p \cdot 1 + (1 - p) \cdot (-1) = 2p - 1$, while skipping costs ${-0.0001}$. Attempt only when $p$ is above one half, and in practice well above it, because your estimate of $p$ is itself noisy. This is a **selective classification** problem wearing a code-generation costume: the patcher matters, but the abstention policy decides the score.

### Decoding a leaderboard score

Because the denominator is fixed at 120 for every private entry and the skip term gives each record a tiny unique offset, a displayed score can be inverted into its (right, wrong, skipped) triple. Tong Hui Kang published the decoder idea during the competition, and the top-20 pass for this post applied it to every finisher. Two assumptions are needed: **the private set has 120 issues, and the displayed score is truncated (not rounded) to six decimals.** Under them every top-20 score decodes to exactly one triple, and the decoding reproduces both records the teams stated themselves: 1st place's 9 / 2 / 109 and 4th place's 4 / 2 / 114.

![Seven records with right minus wrong equal to 2 on a number line; only 7 right, 5 wrong, 108 skipped displays as 0.016576](/imgs/blogs/kaggle-konwinski-prize-solutions-4.webp)

One decode worked through, for 2nd place, Camaro, displayed as 0.016576. Truncation means the true score lies in $[0.016576, 0.016577)$; multiply by 120 and the numerator $a - b - c/10{,}000$ lies in $[1.98912, 1.98924)$. The skip term is at most 0.012, so $a - b$ must be 2, and the deficit below 2 gives $c/10{,}000 \in (0.01076, 0.01088]$, so $c = 108$. Then $a + b = 12$ and $a - b = 2$ give $a = 7$, $b = 5$. Forward check: $(7 - 5 - 0.0108)/120 = 0.0165766...$, which truncates to 0.016576. Rounding would display 0.016577, and no integer triple rounds to 0.016576, which is why truncation is the rule that fits.

A 2 right, 0 wrong record would display 0.016568, so ranks 2 and 3 were in fact **7 right, 5 wrong** and **6 right, 4 wrong**, aggressive records rather than cautious ones. The triples for ranks 2, 3 and 5 to 20 are derived, not confirmed by those teams.

```python
# Illustrative toy, not any team's code: the K Prize metric, the leaderboard
# decoder, and the break-even precision that makes skipping the default move.
from decimal import Decimal, ROUND_DOWN

def kprize_score(right: int, wrong: int, skipped: int) -> Decimal:
    if right == 0:
        return Decimal(-1)
    n = right + wrong + skipped
    raw = (Decimal(right - wrong) - Decimal(skipped) / 10_000) / n
    return raw.quantize(Decimal("0.000001"), rounding=ROUND_DOWN)  # truncate

def decode(displayed: str, n: int = 120):
    target = Decimal(displayed)
    return [(a, b, n - a - b)
            for a in range(1, n + 1) for b in range(0, n - a + 1)
            if kprize_score(a, b, n - a - b) == target]

for shown in ["0.058242", "0.016576", "0.016575", "0.016571", "-0.008422"]:
    print(f"{shown:>10} -> {decode(shown)}")

# Expected change in (right - wrong) from attempting one issue you would
# get right with probability p, versus the 1/10,000 a skip costs.
for p in [0.3, 0.5, 0.6, 0.82]:
    attempt = p * 1 + (1 - p) * -1
    print(f"p={p:.2f}  attempt={attempt:+.2f}  skip={-1/10_000:+.4f}")
```

```console
  0.058242 -> [(9, 2, 109)]
  0.016576 -> [(7, 5, 108)]
  0.016575 -> [(6, 4, 110)]
  0.016571 -> [(4, 2, 114)]
 -0.008422 -> [(6, 7, 107)]
p=0.30  attempt=-0.40  skip=-0.0001
p=0.50  attempt=+0.00  skip=-0.0001
p=0.60  attempt=+0.20  skip=-0.0001
p=0.82  attempt=+0.64  skip=-0.0001
```

The last decode is rank 20, Chew Kok Wah: 6 right, as many as 3rd place, but 7 wrong.

## 3. What made it hard: why the scores were so low

The host's summary was blunt: the winner resolved about 8% of the new issues (9 of 120 is 7.5%), a number the host recap set against SWE-bench headlines that had trained everyone to expect far more. [TechCrunch's report](https://techcrunch.com/2025/07/23/a-new-ai-coding-challenge-just-published-its-first-results-and-they-arent-pretty) put it next to SWE-bench's top scores at the time, 75% on Verified and 34% on Full, and quoted Konwinski: "If we can't even get more than 10% on a contamination-free SWE-Bench, that's the reality check for me." He also said the offline, limited-compute format "favors smaller and open models", and that scores would differ if the big labs entered their biggest models. Only 10 teams finished with a positive private score. The submission with the most correct patches, 13, also had 98 wrong ones and finished 253rd; Tong Hui Kang, whose starter five of the top 20 forked, went 9 right and 19 wrong and finished 66th. No organiser paper or technical report on the round has been published. Five forces, each documented in the writeups, explain the gap.

![Four 120-cell grids for the top four: 9 and 2, 7 and 5, 6 and 4, 4 and 2 right and wrong, everything else skipped](/imgs/blogs/kaggle-konwinski-prize-solutions-6.webp)

**First, nothing to remember.** Old GitHub issues, their discussions and sometimes their fixes may sit in pretraining data. The forecasting phase removed that by construction: the issues did not exist when the models were frozen. (See [decontamination and benchmark leakage](/blog/machine-learning/training-data/decontamination-and-benchmark-leakage).) Eduardo's small model understood fixes but failed on imports and class usage until he fed it import lines and class skeletons.

**Second, a small model on small hardware.** The L4 box holds a 32B model comfortably and a 70B model only quantised; Eduardo developed on one RTX 4090 with about 8k tokens of context. Thirty minutes per issue leaves little room for agent loops.

**Third, the metric caps the resolve rate on purpose.** The grids above are the key picture. The winner's precision on attempted issues was 9 of 11, about 82%; his resolve rate was 7.5% because he attempted only 11. SWE-bench's "% resolved" has no penalty for a wrong patch, so a system there should attempt everything. The K Prize number answers the question a maintainer cares about: of the PRs you open, how many should I merge?

**Fourth, real issues are messier than curated ones.** Camaro said SWE-bench, especially the Verified subset, is easier and cleaner than the K Prize public set, which had higher skip and failure rates and "more noisy instances". Tong Hui Kang found example fixes that required changes the issue never mentioned.

**Fifth, almost no reliable validation.** The 71 public issues were leaky and tiny, six training instances came with the competition, and Nebius's 6,400 external issues had a different distribution. Camaro validated on SWE-bench Verified and warned that about half of it is Django, so local scores are easy to over-fit. His same code scored 0.0703 (7 right, 2 wrong) and ${-0.0142}$ (4 right, 5 wrong) on the public set in two runs.

## 4. Top-20 scorecard

The API's public column reads 0.000000 for every team after the forecasting rescore, so public ranks are unavailable ("n/a") except where a team stated its own. Records are decoded as above; "confirmed" means the team stated it (1st in his writeup, 4th in the writeup's table, 6th in its README).

| Rank | Team | Private | Record (right, wrong, skipped) | Public rank | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | Eduardo Rocha de Andrade | 0.058242 | 9, 2, 109 (confirmed) | 1st (forum comment) | Agentless fork, reproduction tests, F2P/P2P gate | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/eduardo-rocha-de-andrade-1st-place-solution-write-) |
| 2 | Camaro | 0.016576 | 7, 5, 108 | 2nd (self-reported) | Agentless-style, JSON edits, test generation | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/camaro-public-2nd-place-solution) |
| 3 | akami | 0.016575 | 6, 4, 110 | n/a | LoRA difficulty classifier as skip gate | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/3rd-place-solution) |
| 4 | Genxxsky | 0.016571 | 4, 2, 114 (confirmed) | n/a | Generated before/after pytest, R1-Distill-14B | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/4th-place-solution) |
| 5 | Kenj | 0.008239 | 4, 3, 113 | n/a | Regex traceback locator; no traceback, skip | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/5th-place-solution) |
| 6 | 1M | 0.008237 | 3, 2, 115 (confirmed) | n/a | Starter plus 3 verifier votes, size penalty, margin gate | [GitHub notebook](https://github.com/quan16369/Kaggle-Konwinski-Prize-6th-Place-Solution-) (no writeup) |
| 7 | snoopyyyyy | 0.008237 | 3, 2, 115 | n/a | unknown | no writeup |
| 8 | first lucky gold! | 0.008235 | 2, 1, 117 | n/a | Model chosen by right-to-wrong ratio | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/first-lucky-gold-8th-place-solution) |
| 9 | bianfu | 0.008234 | 1, 0, 119 | n/a | unknown | no writeup |
| 10 | Đàm Văn Tài | 0.008234 | 1, 0, 119 | n/a | unknown | no writeup |
| 11 | Myles and Trevor | -0.000093 | 4, 4, 112 | n/a | unknown | no writeup |
| 12 | nico | -0.000096 | 2, 2, 116 | n/a | unknown | no writeup |
| 13 | Kenleung Leung | -0.000096 | 2, 2, 116 | n/a | unknown | no writeup |
| 14 | Marcelo Piovan | -0.000096 | 2, 2, 116 | n/a | unknown | no writeup |
| 15 | GraphNINJAs | -0.000096 | 2, 2, 116 | 4th (self-reported) | Skip gates tuned on public, edit-distance selection | [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/graphninjas-public-4th-place-private-15th-place-so) |
| 16 | PRASHANT SHUKLA91 | -0.000098 | 1, 1, 118 | n/a | unknown | no writeup |
| 17 | BIT Research Alliance | -0.000098 | 1, 1, 118 | n/a | unknown | no writeup |
| 18 | Mohammad Albaddawi | -0.000098 | 1, 1, 118 | n/a | unknown | no writeup |
| 19 | yellowleaf | -0.000098 | 1, 1, 118 | n/a | unknown | no writeup |
| 20 | Chew Kok Wah | -0.008422 | 6, 7, 107 | n/a | unknown | no writeup |

Ranks 6 and 7, 9 and 10, 12 to 15 and 16 to 19 share identical scores and records; the order inside each tie is the leaderboard's. Only ranks 1 to 10 have more right than wrong. Rank 11 resolved four issues, twice as many as rank 8, and finished below it. A team that resolved one issue and attempted nothing else (ranks 9 and 10) beat every team from 11 to 20.

## 5. The top-20 landscape

![Technique matrix: seven writeups as columns plus the no-writeup teams as question marks, technique rows each with its N of 7 count; only rank 1 runs the repo's own tests](/imgs/blogs/kaggle-konwinski-prize-solutions-25.webp)

With 7 writeups of 20, every count below is out of 7. The matrix covers the writeups; where the code adds detail the text below says so, and 6th place (no writeup, public notebook) is added in words.

**Table stakes.** All 7 had an explicit skip rule, and every top-20 team skipped at least 107 issues. Six of 7 generated several candidate patches per issue (the 8th-place writeup does not say). And 0 of 7 used an open-ended agent loop in the final: the field converged on fixed localise, repair, validate pipelines. The closest thing to a loop is Camaro's repair step, which feeds the reproduction test's result back to the model for up to five tries.

**Two lineages.** Five of 7 built on Tong Hui Kang's public Select-Patch-Verify notebook: an LLM picks files and lines, writes several diffs, and an LLM verifier answers yes or no. The top two did not: Eduardo forked Agentless 1.5 and Camaro wrote his own Agentless-style pipeline, both with Qwen2.5-Coder-32B. Three of 7 used a DeepSeek-R1-Distill model.

**What separated the top: executable verification.** Three of 7 had the model write a reproduction test and then *ran* it: ranks 1, 2 and 4. Only rank 1 also ran the repository's own pass-to-pass tests. Camaro's writeup says running the unit tests before and after the patch "didn't help" and was "too slow and risky", and his regression check is an LLM verdict. 6th place, which ran no tests, is one more team on the opinion side. Everyone else accepted a patch on an LLM's yes, on the first patch that applied, or on a heuristic. An LLM judging its own patch is a second sample from the distribution that wrote it; a test that fails before the patch and passes after it is evidence from outside the model. The winner had 9 right; nobody else had more than 7.

**Contradictory findings.**

| Question | One side | Other side |
|---|---|---|
| Reasoning or coder model? | Eduardo, Camaro: R1-style models slower and no better than Qwen2.5-Coder-32B | akami, Kenj, GraphNINJAs all used R1-Distill models |
| Does a bigger model help? | Camaro: 14B to 32B fixed most context and syntax problems | Kenj: R1-Distill 32B no better than 14B |
| Trust the public leaderboard? | GraphNINJAs tuned skip gates on 71 public issues and fell from public 4th to private 15th | Eduardo tuned for consistency across seeds and held 1st |
| How much context? | Camaro: even ground-truth files helped little | Eduardo: imports and class skeletons were essential |

The model rows are less contradictory than they look: the coder-model teams also ran tests, the reasoning-model teams mostly did not. The top two attribute their result to the verifier.

## 6. The winning solution, explained

Eduardo Rocha de Andrade (Kaggle `arc144`; his [GitHub profile](https://github.com/arc144) lists NVIDIA in Campinas, Brazil) joined about a month before the deadline and won alone. He published no ablation table and no repository, but he published more than most winners do: the [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/eduardo-rocha-de-andrade-1st-place-solution-write-), a 36-message comment thread in which he answered questions from Giba, CPMP, Camaro and Tong Hui Kang, a [public notebook with three versions](https://www.kaggle.com/code/arc144/custom-agentless-fork), and his modified Agentless source as a [CC0 Kaggle dataset](https://www.kaggle.com/datasets/arc144/custom-agentless-cot). Everything below is read from those, and where the code and the prose disagree, both are given.

### The intuition: test first, then you know when to stop

A maintainer triaging an issue does two things. First, reproduce it: if you cannot make the bug happen, you cannot know whether your change fixed it, so you should not open a PR. Second, after the fix, check that the reproduction passes and nothing else broke. Eduardo's pipeline turns both into hard gates, and the skip decision comes for free: an issue the model cannot reproduce is one it cannot verify, and on this metric an unverifiable patch is a coin flip with a negative edge.

![First-place funnel: reproduction tests, localisation, eight SEARCH/REPLACE candidates, three acceptance gates, one patch or SKIP](/imgs/blogs/kaggle-konwinski-prize-solutions-7.webp)

### The base he forked: Agentless 1.5

[Agentless](https://arxiv.org/abs/2407.01489) (Xia, Deng, Dunn and Zhang, 2024) is the paper that argued a fixed pipeline beats an agent loop on SWE-bench: localise hierarchically (files, then classes and functions, then edit lines), sample several repairs, and validate them. The first version reported 32.00% on SWE-bench Lite (96 fixes) at about $0.70 per issue. [Agentless 1.5](https://github.com/OpenAutoCoder/Agentless) (October 2024, MIT licence) added the two pieces that matter here: generated **reproduction tests** and **regression-test selection**; its README reports 40.7% on Lite and 50.8% on Verified with Claude 3.5 Sonnet.

Upstream Agentless was built for a frontier model behind an API. It samples generously and picks a patch by **majority vote** over normalised candidates, after filtering by regression failures and reproduction results, and it always submits something. Eduardo's one-line summary of his work is the gap between that and a 32B model on four L4s: "Agentless 1.5 with a lot of modifications to support local models, optimize runtime and improve quality for 'weaker' 32b models".

![Left: upstream Agentless normalises eight patches and majority-votes; right: the winner's fork ranks by reproduction tests flipped, applies a strict repo-test comparison, and may skip](/imgs/blogs/kaggle-konwinski-prize-solutions-18.webp)

The diff between the two codebases, read side by side:

| Mechanism | Upstream Agentless 1.5 | Eduardo's fork |
| --- | --- | --- |
| Reproduction-test prompt | issue text only, 5 requirements | issue text plus imports and code from related test files, 7 requirements (one is a `django.setup()` rule, one says there is no internet) |
| Which reproduction tests are kept | majority vote: one test survives | every test that prints only "Issue reproduced" is kept |
| Regression tests | run the repo's passing tests; the LLM picks which to *exclude* | the LLM picks at most 5 test *files* to run; pass, failure and error counts are compared with the unpatched run |
| Patch choice | filter, then majority vote, ties by first appearance | rank by reproduction tests flipped, take the first that passes the repo-test comparison, else skip |
| Model | Claude 3.5 Sonnet or GPT-4o via API | Qwen2.5-Coder-32B-Instruct, local |

The last two rows are the whole story. Majority voting assumes the sampler is right more often than wrong, which a frontier model on SWE-bench Verified roughly is. A 32B model on fresh issues is not, so the fork replaces "what do most samples agree on" with "what can I prove", and adds the option to answer nothing.

### The mechanism, stage by stage

**Reproduction tests first.** The model writes candidate tests per issue with different amounts of context. The writeup describes 5 requests: one with example imports plus the relevant classes and functions, one with imports only, and three with none, as in the original Agentless, one greedy and the rest sampled. His later reply to Giba describes "3 greedy samples": full context, imports only, no context. The code in his dataset does a third thing: the greedy sample gets full context and every temperature sample gets imports only, with the no-context prompt used only when no related test code was found. Which variant ran in the winning submission is not published; all three agree on the idea, which is that **the right amount of context varies by issue, so you hedge across it**.

The context is found in two stages: the model picks relevant unit-test files, then sees the skeleton of their classes and functions and picks what to read in full; all imports from those files are extracted too. His reason is the clearest sentence in the writeup: a 32B coder "would most of the time have the correct idea for the tests but fail on importing modules or using the classes". Frontier models know a repository's imports by heart; a small model has to be shown them.

Each test is wrapped as a new-file diff called `reproduce_bug.py`, so the harness can apply it and remove it with the same `patch` machinery it uses for fixes. A test counts only if, on the unpatched repo, its output contains "Issue reproduced" and neither "Issue resolved" nor "Other issues". If none of the first batch reproduces, a second batch runs at higher temperature (in version 1 of the notebook: 0.8 + 0.1 = 0.9, greedy skipped); if none of those reproduces either, the issue is skipped.

**Localisation.** Files, then classes and functions, both greedy; then line-level edit locations, sampled twice, giving 2 different edit-location sets. The repository structure (a nested dictionary of files, classes and functions with line spans) is parsed once per issue; upstream rebuilt it at every step, which "consumed 5-20s each time". Inside a 30-minute budget, twenty seconds per step is real money.

**Repair.** Four samples per edit location, the first greedy, so 8 candidates. The repair arguments in the notebook are `top_n=3` files, `context_window=3`, import statements added to the context, chain of thought on, and `diff_format=True`, which means **SEARCH/REPLACE**: the model quotes the old lines and writes the new ones, and the code applies them and produces the unified diff with Python's `difflib.unified_diff` (upstream code). Asking the model for a git diff directly "fails to generate a valid patches because if messes up the line counting"; with SEARCH/REPLACE "the amount of valid patches increased a LOT". He gives no count.

**Selection: three gates.** First a `patch --dry-run -p1` (the writeup says `git apply`; the code uses GNU patch). Then every kept reproduction test runs against the patched repo; a patch survives if at least one test now prints "Issue resolved", and survivors are **sorted by how many tests they fixed**. Then the P2P comparison, quoted from [the notebook linked in the writeup](https://www.kaggle.com/code/arc144/custom-agentless-fork?scriptVersionId=226880215) (version 2, cell 33; Kaggle public notebook, quoted with attribution):

```python
def filter_patches_with_p2p_tests(repo, patches, p2p_tests, ref_test_results, logger):
    for i, patch in enumerate(patches):
        repo.head.reset(index=True, working_tree=True)
        repo.index.checkout(force=True)
        try:
            tester = UnitTestRunner(repo_path=REPO_CLONE_PATH, file_paths=p2p_tests, patch=patch,
                                    timeout=UNIT_TEST_TIMEOUT, verbose=0, logger=logger)
            tester.start()
            result = tester.join()
        except Exception as e:
            continue
        finally:
            repo.head.reset(index=True, working_tree=True)
            repo.index.checkout(force=True)

        if result["total"] == 0:
            continue
        if (result["failures"] > ref_test_results["failures"]
                or result["errors"] > ref_test_results["errors"]
                or result["passed"] < ref_test_results["passed"]):
            continue
        return patch
    return None
```

(Docstring, logging and prints trimmed; line breaks added.) Line by line: the loop walks the patches **in F2P order**, best first. Before and after each run the repository is hard-reset with GitPython, so no candidate can leak files into the next one's test. `UnitTestRunner` runs `pytest -rA` on the at most five test files the model selected at the start, in a thread with a timeout (`UNIT_TEST_TIMEOUT` is 2 minutes). A run that collected zero tests proves nothing and is skipped. The comparison is against `ref_test_results`, the same files run on the unpatched code, which a background thread computed while the repairs were being generated. A patch is rejected if it adds a single failure or error, or loses a single pass: "similar or better than the reference", in the writeup's words. The first patch that clears this is returned, so the best-ranked survivor wins, and `None` means skip.

One detail in the caller is easy to miss. If the reference run had **zero passes** (the repo's tests could not run in the sandbox, say), the P2P gate is waived and the top F2P patch is submitted. The gate is strict when it has evidence and silent when it has none.

![Worked example: eight patch cards, two fail the dry run, four flip at least one reproduction test and are ranked, the best-ranked one adds a repo failure and is rejected, the next one matches the reference and ships](/imgs/blogs/kaggle-konwinski-prize-solutions-17.webp)

The toy below mirrors that order, including the waiver.

```python
# Illustrative toy, not Eduardo's code: the 1st-place acceptance gate as his
# notebook orders it. Rank by reproduction tests flipped, then take the first
# candidate whose selected repo tests are no worse than the unpatched run.
from dataclasses import dataclass

@dataclass
class Run:                      # counts from pytest on the selected test files
    passed: int
    failures: int
    errors: int

@dataclass
class Candidate:
    name: str
    applies: bool               # `patch --dry-run -p1` succeeded
    f2p_fixed: int              # reproduction tests now printing "Issue resolved"
    p2p: Run                    # selected repo tests after the patch

def choose(cands, n_repro: int, ref: Run):
    if n_repro == 0:
        return "SKIP: no test reproduces the issue"
    ranked = sorted((c for c in cands if c.applies and c.f2p_fixed > 0),
                    key=lambda c: c.f2p_fixed, reverse=True)
    if not ranked:
        return "SKIP: no candidate flips a reproduction test"
    if ref.passed == 0:         # repo tests could not run: gate 3 is waived
        return f"SUBMIT {ranked[0].name} (P2P gate waived)"
    for c in ranked:
        r = c.p2p
        if r.failures > ref.failures or r.errors > ref.errors or r.passed < ref.passed:
            continue
        return f"SUBMIT {c.name}"
    return "SKIP: every F2P survivor regressed a repo test"

ref = Run(passed=41, failures=3, errors=0)
cands = [Candidate("P1", True, 0, Run(41, 3, 0)),
         Candidate("P3", False, 0, Run(0, 0, 0)),
         Candidate("P5", True, 3, Run(40, 4, 0)),
         Candidate("P2", True, 2, Run(41, 3, 0)),
         Candidate("P4", True, 1, Run(42, 2, 0))]
print(choose(cands, n_repro=0, ref=ref))
print(choose(cands, n_repro=3, ref=ref))
print(choose(cands[:3], n_repro=3, ref=ref))
print(choose(cands, n_repro=3, ref=Run(0, 0, 5)))
```

```console
SKIP: no test reproduces the issue
SUBMIT P2
SKIP: every F2P survivor regressed a repo test
SUBMIT P5 (P2P gate waived)
```

P5 fixes the most reproduction tests but turns one passing repo test into a failure, so P2 ships, though it fixes fewer. With only P1, P3 and P5 on the table, nothing ships. And when the repo tests cannot run at all, P5 ships after all: that last line is the gate's one soft spot.

### Configs and budgets

The notebook has three versions, all run in the last three days before the deadline. The writeup links version 2; which one produced the private submission is not published.

![Three rows of four L4 GPUs: version 1 runs one vLLM AWQ model across all four; version 2 one llama.cpp Q8 model across all four; version 3 splits two GPUs for the coder model and one QwQ-32B per remaining GPU](/imgs/blogs/kaggle-konwinski-prize-solutions-19.webp)

| Notebook version | Serving and model | Reproduction tests | Edit locations x repairs |
| --- | --- | --- | --- |
| v1 "best with cot" (9 March) | vLLM, tensor parallel over 4 GPUs, Qwen2.5-Coder-32B-Instruct AWQ, 29,000-token context, prefix caching | 5, plus one retry batch at temperature 0.9 | 2 x 4 = 8 |
| v2 "llamacpp q8 3x2x2" (10 March, linked) | llama.cpp server on all 4 GPUs, Qwen2.5-Coder-32B-Instruct Q8_0 GGUF, 32,000 context | 3, no retry | 2 x 2 = 4 |
| v3 "3+2x2x3 base + 2xqwq" (10 March) | coder model (Q4_K_M) on GPUs 0 and 1; one QwQ-32B Q4_K_M server on each of GPUs 2 and 3, 14,000 context | 3 from the coder plus 2 + 2 from the QwQ servers | 2 x 3 = 6 |

Sampling in every version: temperature 0.8, `min_p` 0.01, `top_p` 0.9, with `top_k` 40 added in v2 and v3; localisation of files and functions, test-file selection and the first repair sample are greedy. Timeouts: 3 minutes for package installation, 2 minutes for a batch of reproduction tests, 2 minutes for the repo tests. Package installation runs in a background thread while the repository is parsed and the tests are generated, and the reference repo-test run overlaps with repair generation. His best runs took 5 to 7 hours in total, about 3 to 10 minutes per issue, against a 30-minute per-issue limit and 24 hours overall. The writeup describes guards that skip an issue after 12 minutes and everything after 20 hours; **the code in all three versions says 10 minutes and 22 hours** (`MAX_ALLOWED_TIME_PER_SAMPLE = 60 * 10`, `NOTEBOOK_MAX_ALLOWED_TIME = 60 * 60 * 22`). Development happened on one RTX 4090 with about 8k tokens of usable context, so local runs were for debugging, not scoring.

**Evolution.** The version names tell a story the writeup does not. Version 1 matches the writeup's numbers exactly. Version 2 swaps 4-bit AWQ weights for 8-bit GGUF and pays for it with fewer samples (3 tests, 4 repairs): precision of the weights traded against breadth of sampling. Version 3 is the two-model ensemble he mentions in the thread, with QwQ generating extra reproduction tests in parallel threads under a 3-minute join timeout, and he says of that idea: "I couldn't make it work. All the reasoning LLMs I tried were super slow and wouldn't improve much on the Qwen Coder 32B generations."

### Why it held up on new data

His public reruns "always scored from 0.056LB to 0.098LB"; the best, 0.098501, decodes to 7 right, 0 wrong on the 71 public issues, and Giba's comment places him first on both leaderboards. Camaro, whose pipeline was the closest, wrote in the thread that the two solutions had a lot in common but Eduardo's "performs better by two instances (7-0 vs. 7-2) on average". Same model, same number of resolved issues, two fewer wrong patches: the difference is entirely in the gate.

Asked by Giba why his result survived new data, he named four things. Requiring **both** F2P and P2P tests, "quite strict on accepting the patch". **Greedy or very low temperature at almost every step**, with a few higher-temperature generations for diversity. **Layered context**, because the best amount varied so much per issue. And a **faster pipeline**, which bought more samples per step. He spent his last two weeks not raising his best public score but making the result consistent across seeds.

### What he tried that failed

- **Agent mode**: generate a test, run it, feed the error back to the model. He tried it only very late "so I still think it could work with more time".
- **Reasoning models**: "a LOT of thinking and 'but wait...'" and no better solutions than the coder model.
- **Two LLMs, one per GPU pair**, ensembled (version 3 above): slow, no gain.
- **Local validation** on SWE-bench Verified for almost a week, on "a few samples mostly for Django"; the 4090's context made it a debugging tool only.
- Many minor changes he does not list because "I didn't properly ablate many of them". He also flags the obvious risk of executing LLM-written code, and one run that "failed without me knowing why".

**Assessment.** The real source of the win is the acceptance gate, and the evidence for that is comparative rather than an ablation, because he published none. Camaro had the same model, the same kind of reproduction tests and resolved 7 issues on the public set as Eduardo did; Eduardo's extra was a cheap, strict comparison against the repo's own tests, and it is worth exactly the two wrong patches that separate 7-0 from 7-2. On private, 9 right and 2 wrong is 82% precision against Camaro's 58%. The repo-test comparison is cheap because the model picks at most five files instead of running the whole suite, which is how he dodged the cost that made Camaro abandon full test runs. It is fragile in two named places: the gate is waived when the reference run has no passes, and everything depends on the sandbox installing the repo's packages within 3 minutes. And it is the most transferable idea in the competition: any bot that opens pull requests on real repositories should refuse to open one it cannot reproduce and check, and most of the engineering here (one structure parse, tests in background threads, hard resets between candidates) is what makes that refusal affordable.

## 7. Second and third in depth

### 2nd: Camaro, an Agentless pipeline built by hand

Camaro (Kaggle `bamps53`) worked for "almost 3 months" on six steps, pictured below, and said a large part of the code was written by an LLM. He published the [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/camaro-public-2nd-place-solution) and a forum post on [run-to-run variance](https://www.kaggle.com/competitions/konwinski-prize/discussion/568626). He wrote that he planned to release the code and the prompts after the competition; neither has appeared on Kaggle or on [his GitHub](https://github.com/bamps53), whose 21 public repositories include earlier Kaggle solutions but nothing for the K Prize. So this section has the design and the numbers, not the code.

![Camaro's six steps for one issue, each with its own exit: solvability judge, pick 5 files, extract parts, reproduction test, old/new-string repair with 5 retries, verifier](/imgs/blogs/kaggle-konwinski-prize-solutions-9.webp)

**The six steps, with what he measured.**

1. **Issue evaluation.** An LLM reads the issue alone and judges whether it is solvable. It "rarely makes a big difference in the final score", but it skips hopeless issues early and saves time. Qwen "tends to be cautious, while Gemini is overly confident", and the phrasing moved the answer ("Let me know if there's any problem" versus "Are you sure this is safe to deploy in production?"). He chose a lenient setting.
2. **File localisation.** List every Python file and pick 5. Going to 10 candidates, a second pass for missed files and embedding search: "None of these adjustments really helped. Even giving the model every ground truth file didn't boost the score much."
3. **File selection.** Open the 5 files and, instead of a yes or no per file, extract the parts that might need changes: shorter context, fewer unnecessary edits.
4. **Test generation**, "arguably the most important part": a reproduction test that fails before and passes after. A few well-crafted few-shot examples "significantly boosted performance", more beyond a point did not; syntax errors are fed back for repair. The number of examples is not published.
5. **Repair** in function-calling style: a JSON object with the file path, the old string and the new string. If it does not apply, the failure is fed back; if it applies, the reproduction test runs and the loop stops when it passes, otherwise it retries with the new feedback. Up to five attempts, though "more tries can sometimes lead to a higher failure rate".
6. **Verification** by an LLM: is the test logic sound, is the issue resolved, are there regressions. Too strict and "the LLM might always say 'No'", so it is lenient by design.

A total timeout of 25 minutes per issue (5 minutes of buffer under the 30-minute limit) catches the extreme cases; most issues took 5 to 7 minutes.

**Model and serving.** Qwen2.5-Coder-32B served by [vLLM](/blog/machine-learning/inference-frameworks/vllm-inference) with a JSON schema for [structured outputs](/blog/machine-learning/inference-engineering/structured-output-in-production-streaming-json-and-tool-calls), chosen over Qwen2.5-72B, QwQ-32B and DeepSeek-R1 as "most stable and fast": "Since the pipeline can skip really tough issues, deep reasoning wasn't as critical." He spent early time tuning prompts for Qwen2.5-14B, which lost context and wrote syntax errors, and calls that "a mistake": moving to 32B "almost completely fixed the issue". No public API offered structured output with a 130k context, so he rented two RTX 3090s on vast.ai for local evaluation.

**Prompt development.** He wrote prompts "LLM consortium style", comparing ChatGPT, Grok, Gemini and DeepSeek outputs, and found Anthropic's prompt generator's XML-heavy style worse with JSON structured output. The counts he developed, keeping the best per step:

| Step | eval_issue | localize_file | select_file | generate_test | generate_patch | verify_patch | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prompt variants | 4 | 3 | 7 | 14 | 12 | 4 | 44 |

The two largest columns are the test and patch prompts, which matches where he says the value is.

**Stage metrics.** He tracked fifteen: score, solved, tried, succeeded, failed, degraded, not solved, file recall, selected-file recall, selected-line recall, reproduced rate, good-test rate, good-test rate among reproduced, replacement success rate and syntax success rate. No values are published, but the lesson is: "enhancing each metric did not always result in a better final score". More candidate files raised file recall and not the score; forcing more tests caused more failures.

**Validation and variance.** Local evaluation used a 100-issue subset of SWE-bench Verified (88 in the variance post) and the full 500, scoring 0.04 to 0.06 there. Ten late public submissions averaged 0.052022 and ranged from 0.028080 to 0.070332. The variance post is the clearest public data on how noisy this leaderboard was:

| Run of the same code | Public score | (right, wrong, skipped) |
| --- | --- | --- |
| Best submission | 0.070335 | 7, 2, 62 |
| Resubmitted | -0.014171 | 4, 5, 62 |

Same 9 attempts, three issues flipped from right to wrong, and the score moved by 0.085, more than the whole gap between 1st and 10th on private. He could not suppress the randomness "even after fixing all the seeds" (vLLM batching is not bit-deterministic). Other teams replied in the thread with the same experience: Eduardo saw 0.05 to 0.09 across seeds, ISAKA Tsuyoshi listed (4, 0), (2, 1), (3, 1), (3, 0) for different seeds.

![Strip chart of public scores for reruns of the same code: Camaro from -0.014 to 0.070 with a 10-submission range around a 0.052 mean, Eduardo from 0.056 to 0.098](/imgs/blogs/kaggle-konwinski-prize-solutions-22.webp)

**What did not work.** "Running all unit tests before and after applying patches didn't help ... too slow and risky." And "generating extra tests after patch generation to further filter out bad patches ... ended up doing more harm than good"; he simplified the verifier by trusting the LLM's judgement. He never tried an agentic pipeline like OpenHands because it is "hard to control and evaluate and not suitable for a small model".

**Why it fit here.** Camaro arrived at the winner's shape (localise, reproduce, repair, validate) by building it step by step and measuring each step. The function-calling edit format means the code, not the model, owns the diff syntax. His repair step is also the one place in the top 10 with execution feedback inside the loop: the reproduction test's result goes back to the model for up to five tries.

**Assessment.** This is the cleanest natural experiment in the competition. Camaro and Eduardo share the model, the Agentless lineage, the reproduction test and the edit format; they differ in the last gate. Camaro tried running the repo's tests, found the full suite too slow and risky, and trusted a lenient LLM verifier instead; Eduardo ran only the five test files the model picked and compared counts. The private record shows what that choice cost: 7 right and 5 wrong (58% precision, barely above the 50% break-even) against 9 and 2. Note also that the retry loop is double-edged: feeding test results back until the reproduction test passes is exactly how a model learns to satisfy its own test without fixing the issue, which is the failure an independent P2P check exists to catch. His stage-metric discipline is the part to copy; his verifier is the part the winner improved on.

### 3rd: akami, a classifier that says "too hard"

akami (akiyama `mtfall`, sakami and kami `kami634`) kept Tong Hui Kang's Select-Patch-Verify starter and added a difficulty gate. Unlike most teams they published the code: the [solution package](https://www.kaggle.com/datasets/kami634/kprize-akami-codes-kami) (eight Python files, CC0), the [trained LoRA adapters](https://www.kaggle.com/datasets/kami634/kprize-akami-difficulty-model) with their training logs, and the [submission notebook](https://www.kaggle.com/code/kami634/kprize-akami-sub-kami). One caveat applies to everything below: the public code is dated 9 March and the team's final submission 11 March, and whether the code changed in between is not published; the public notebook version scored -0.014174 on the public set.

**One model for everything.** DeepSeek-R1-Distill-Llama-70B, AWQ-quantised (see [weight-only quantisation with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)), served by vLLM 0.7.1 with tensor parallelism over the 4 GPUs, `max_model_len=32_768`, `max_num_seqs=6`, `gpu_memory_utilization=0.95` and, the key flag, `enable_lora=True, max_lora_rank=32`. The difficulty classifier is a [LoRA](/blog/machine-learning/debugging-training/debugging-lora-and-peft) adapter on the same base, so the 70B weights load once and serve the classifier, the search, the patcher and the verifier.

**The classifier.** Trained on SWE-bench Verified's human difficulty annotations, 400 issues for training and 100 for validation, folded into three classes. From `difficulty.py` in the [solution package](https://www.kaggle.com/datasets/kami634/kprize-akami-codes-kami) (CC0):

```python
DIFFICULTY2TOKEN = {
    "<15 min fix": "easy",
    "15 min - 1 hour": "medium",
    "1-4 hours": "difficult",
    ">4 hours": "difficult",
}
...
    sampling_params = vllm.SamplingParams(
        n=1, top_p=0.9, temperature=0, seed=777,
        skip_special_tokens=True,
        max_tokens=1,
        logits_processors=[DigitLogitsProcessor(tokenizer)],  # +100 on the 3 class tokens
        logprobs=5,
    )
    responses = llm.generate(
        prompt_text_list,
        sampling_params=sampling_params,
        lora_request=LoRARequest("sql_adapter", 1, lora_path=difficulty_lora_path),
    )
```

(Comments shortened, the logits-processor class and prompt omitted.) Line by line: Verified's four annotation buckets fold into three tokens, with everything over an hour called "difficult". The prompt asks for exactly one word. Generation is **one token** at temperature 0, with a logits processor that adds 100 to the three class tokens so the model cannot say anything else, and `logprobs=5` returns their log-probabilities. The LoRA is attached per request (the adapter name `sql_adapter` is a leftover from a template). Back in Python, the three probabilities are exponentiated and renormalised, P(easy) is read off, and in `submit.py` the gate is two lines: `if easy_prob < difficulty_threshold: return None`, with the threshold set to 0.5 in the notebook. On any error the code falls back to a uniform probability, which is below 0.5, so a crash means skip.

![P(easy) axis with a threshold at 0.5: issues to the left skipped, to the right attempted; the LoRA classifier trained on SWE-bench Verified's three time buckets](/imgs/blogs/kaggle-konwinski-prize-solutions-10.webp)

**Training, from the adapter files.** The `adapter_config.json` and `trainer_state.json` shipped with the adapters give the configuration the writeup only sketches:

| Setting | 70B adapter (used) | 32B adapter (earlier) |
| --- | --- | --- |
| Base | DeepSeek-R1-Distill-Llama-70B-AWQ | DeepSeek-R1-Distill-Qwen-32B-AWQ |
| Rank, alpha, dropout | 32, 32, 0.05 | 32, 32, 0.05 |
| Target modules | q, k, v, o, gate, up, down projections | same |
| Epochs, steps | 4, 100 | 4, 100 |
| Loss at epoch 1, 2, 3, 4 | 2.199, 0.8274, 0.7216, 0.5411 | 2.1718, 0.8204, 0.7193, 0.6001 |
| Fold | single fold | single fold |

![Training loss per epoch for the two difficulty adapters: both drop from about 2.2 to about 0.8 after one epoch; the 70B adapter ends at 0.54, the 32B at 0.60](/imgs/blogs/kaggle-konwinski-prize-solutions-20.webp)

Two things follow from the logs that the team did not state. 100 steps over 4 epochs is 25 steps per epoch, which over 400 training issues means an effective batch of 16; and the logged learning rates (9.375e-05, 6.25e-05, 3.125e-05, 0) fit a linear decay from 1.25e-4 exactly. The validation accuracy on the 100 held-out issues is **not published**, and that is the number that would tell us whether the gate knew anything. A training loss of 0.54 on a three-way choice is far from memorised and far from useless; it is a weak prior.

**The rest of the pipeline.** Search: 6 parallel samples of a reading prompt at temperature 0.6, `min_p` 0.01, the prompt ending in `<think>\n` to force R1-style reasoning; each matching line is returned with 12 lines either side. Patch: a raw unified diff per search result. The writeup says six patches per search result; the public code builds one per result, so at most 6 per issue. Verify: one LLM yes or no per patch. Selection scores each candidate -3 for no patch, -2 for an invalid diff format, -1 for a failed `patch --dry-run`, otherwise the count of "Yes", and the best-scoring patch ships only if its score is above 0. That last threshold is the team's quiet change to the starter, whose `best_score` started at -4 and so submitted a dry-run-valid patch even when the verifier said no (see [the starter's code below](#the-starter-five-teams-forked)). No time budget appears in the code.

**Why it fit here.** The metric rewards knowing which issues to leave alone, and SWE-bench Verified ships exactly the label you want for that: a human estimate of how long the fix takes. The bet is that an issue a person fixes in under fifteen minutes is one a 70B distill can localise with a grep and patch in one place.

**Assessment.** A decoded 6 right and 4 wrong, 60% precision, on a pipeline whose acceptance check was a single LLM yes plus two syntax checks. The difficulty gate kept the attempts to about ten, which is what kept the record positive; the patch gate was the weak link, and the team says so: it "was just luck that we ended up in 3rd place", and it would have been better to also filter out inappropriate patches. The engineering idea, a classifier as a LoRA on the generator so the abstention policy costs no extra memory, is excellent and transfers to any serving stack with multi-LoRA support. The statistical idea is unproven: a difficulty prior trained on 400 Django-heavy issues, with no reported validation accuracy, chooses *which* issues to try but cannot catch a wrong patch on an issue that only looked easy. Compared with Eduardo's gate, it decides before seeing the patch; his decides after testing it.

## 8. Ranks 4 to 20, by approach family

Five of the remaining top-20 teams (ranks 4, 5, 6, 8 and 15) built on Tong Hui Kang's Select-Patch-Verify starter and each changed one thing: a natural ablation set, scored on the same 120 issues. Rank 6 published no writeup but did publish its notebook on GitHub. The starter comes first, because every one of those changes is a diff against it.

### The starter five teams forked

[Select-Patch-Verify](https://www.kaggle.com/code/huikang/starter-notebook-select-patch-verify) by Tong Hui Kang (gold medal, 683 upvotes and 2,227 forks at the time of writing, 116 versions) is three LLM calls and a scorer. **Select**: the model reads the problem statement and the full file listing and answers, in XML, which files to open and which strings to search for; each hit is returned with 12 lines either side. **Patch**: the model writes a raw unified diff inside a `diff` fence; the last one counts. **Verify**: the model reads issue, context and patch and ends with `<label>Yes</label>` or `<label>No</label>`. **Choose**: score each candidate -3 if there is no patch, -2 if the diff does not parse, -1 if `patch --dry-run -p1` fails, otherwise the number of Yes votes; ship the best.

The versions the teams cite differ more than the name suggests:

| Setting | v94 (19 Feb, GraphNINJAs' base) | v113 (26 Feb) | latest, v116 |
| --- | --- | --- | --- |
| Model | DeepSeek-R1-Distill-Qwen-32B AWQ | DeepSeek-R1-Distill-Qwen-14B AWQ | QwQ-32B AWQ |
| Samples per issue | 12 | 20 | 6 |
| Verifier votes per patch | 1 | 3 | 1 |
| Max tokens | 4,096 | 8,192 | 8,192 |
| Skip policy | none: every issue attempted | attempt the first 5 issues, then a 60-minute plus 6-minutes-per-issue time budget | budget of 1,000 predictions |

All three use temperature 0.6 and `min_p` 0.01 at every stage on 4 L4s with tensor parallelism. Reading the v94 `choose_patch_string` closely, `best_score` starts at -4, so a patch that passes the dry run with **zero** Yes votes (score 0) still beats the initial value and ships. In other words the starter's verifier ranks patches but never vetoes one; the starter skips only when no patch is valid, or later through its issue cap. Every top-10 team that forked it added an abstention rule of some kind, and that is what each subsection below is about.

### Family A: the starter notebook plus executable tests (4th)

**What he did.** Genxxsky (4 right, 2 wrong, confirmed) kept select, patch and verify and added a fourth stage: for each candidate patch the model writes a pytest file with two functions. `test_before_patch` should pass on the unpatched code and fail once the fix is in; `test_after_patch` is the reverse. His [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/4th-place-solution) shows the pair for an astroid issue in which formatting a `None` value with the format spec `.1f` raised a `TypeError`.

![2x2 grid: test_before_patch passes on unpatched code and fails on patched; test_after_patch the reverse; beside it the lean tested strategy at 4 right 2 wrong versus the many-patch strategy at 2 right 3 wrong](/imgs/blogs/kaggle-konwinski-prize-solutions-11.webp)

**How it was built.** The writeup does not name the model; the [notebook](https://www.kaggle.com/code/genxxsky/4th-place-solution-select-patch-verify-test) does: **DeepSeek-R1-Distill-Qwen-14B AWQ** on vLLM, tensor parallel over 4 GPUs, 32,768-token context, prefix caching, 6 sequences at a time. Six selection samples give up to six candidate diffs. Selection uses tree-sitter: a search hit on line 4778 returns the whole enclosing class and method (lines 4708 to 4791 in the writeup's sample) with line numbers, not a fixed window. Temperature is 0.6 for select, patch and verify and 0.7 for test writing, `min_p` 0.01, with `<think>\n` appended to every prompt. Time is managed by a running allowance: 60 minutes at start plus 6 minutes per issue, and an issue that arrives after the allowance is spent is skipped.

The test runner, from the notebook (Kaggle public notebook, quoted with attribution; a 6-line filename-collision loop elided):

```python
def run_pytest(patch_string: str, test_string: str, repo_path: str):
    test_path: str = 'repo_test'
    if os.path.exists(test_path):
        shutil.rmtree(test_path)
    shutil.copytree(repo_path, test_path)
    test_dir: str = os.path.join(test_path, 'tests')
    os.makedirs(test_dir, exist_ok=True)
    test_filename = 'test_for_fix.py'
    ...
    score = 0
    if not run_pytest_raw(f'tests/{test_filename}::test_before_patch', test_path) or \
        run_pytest_raw(f'tests/{test_filename}::test_after_patch', test_path):
        score = 0          # the test itself is wrong on unpatched code
    elif not patch_run(patch_string, test_path):
        score = -1         # patch does not apply
    elif run_pytest_raw(f'tests/{test_filename}::test_before_patch', test_path) or \
        not run_pytest_raw(f'tests/{test_filename}::test_after_patch', test_path):
        score = 0          # patch applied but nothing flipped
    else:
        score = 2          # both tests flipped
    if os.path.exists(test_path):
        shutil.rmtree(test_path)
    return score
```

Line by line: the repo is copied to a scratch directory so a bad patch cannot poison the next candidate. The first branch validates the **test**, not the patch: on unpatched code `test_before_patch` must pass and `test_after_patch` must fail, otherwise the test is useless and scores 0. Then the patch is applied; failing to apply costs 1. Then both functions are re-run, and only if both flip does the candidate earn 2.

![Stacked bars for three candidates: A gets 2 from two Yes verdicts and nothing from tests; B gets 1 Yes plus two passing test pairs for 5 and ships; C gets two -1s; threshold line at 2](/imgs/blogs/kaggle-konwinski-prize-solutions-21.webp)

The choice is additive. Each candidate gets two verifier prompts (one shown the original file content, one the patched content) and two generated test files, so its score is the number of Yes verdicts (0 to 2) plus the two test scores, at most 6. The highest-scoring patch ships only if its score is at least 2 (`MIN_SCORE = 2`). An earlier version of this post said a patch shipped only if both tests flipped; the code is softer: two Yes verdicts alone reach 2 and can ship a patch no test confirmed.

**His own A/B.** The other final submission, Select-Patch-Verify-Choose, used up to 10,240 tokens, at least 2 patches, and an LLM `compare_patches` call to break ties. The writeup's table:

| Strategy | Private | Public |
| --- | --- | --- |
| Select-Patch-Verify-Test (lean, tested) | 0.016571 (4, 2, 114) | -0.000097 (1, 1, 69) |
| Select-Patch-Verify-Choose (more tokens and patches) | -0.008429 (2, 3, 115) | -0.000094 (2, 2, 67) |

**What did not help** (no numbers published): rule-based diff repairs (random impact), multi-method code lookup, multi-step analysis, sharing code across attempts, varying prompts or parameters between attempts, longer patch generation, AST-based checks, reusing the repo's existing pytest functions. He admits "many changes lacked thorough ablation studies".

**Assessment.** The generated test pair is a cheap reproduction test: one file per candidate, no environment work beyond a directory copy. It is the reason a 14B distill finished ahead of 70B pipelines with LLM-only checks. The A/B points the same way as the top two (fewer patches plus a test beat more patches plus an LLM judge, 4-2 against 2-3 on private), but on public the two were indistinguishable, and he chose the right one without leaderboard evidence. The weakness is in the scorer: letting two LLM Yes votes reach the threshold on their own reintroduces the opinion the tests were meant to replace. Eduardo's design, where a test must flip before anything else counts, is the stricter version of the same idea.

### Family B: deterministic localisation and a hard skip (5th)

**What he did.** Kenj (4 right, 3 wrong) joined late and made two changes to the starter. First, localisation: the starter asks the LLM to propose search strings, and it invented phrases or picked generic ones. He replaced it with a regex parser that reads the error traceback in the issue, maps each frame's path onto the repo copy, and returns the exact code lines. Second, the skip rule: an issue with no traceback is skipped, because in his tests only a traceback let him find the right place to edit. From public probing he estimated that more than 6 and fewer than 11 of the 71 public issues had one.

![A real pylint/astroid traceback on the left; the regex parser maps its two frames to node_classes.py and the two failing lines; no traceback means skip](/imgs/blogs/kaggle-konwinski-prize-solutions-12.webp)

**How it was built.** The parser, from his [notebook](https://www.kaggle.com/code/manhnguyen315/5th-place-solution) (Kaggle public notebook, quoted with attribution; trimmed):

```python
    patterns = [
        # Python 3.11 format: File path:line, in function
        r'[ \t]*File ([^:]+):(\d+), in ([^\n\r]+)',
        # Python 3.12 format: File "path", line line, in function
        r'[ \t]*File [""]([^"]+)[""], line (\d+), in ([^\n\r]+)'
    ]
    results = {}
    err_lines = []
    for pattern in patterns:
        for match in re.finditer(pattern, error_log):
            err_lines.append(match.group(0))
            line_err = match.group(2)
            file_path = match.group(1).strip()
            function_name = match.group(3).strip()
            if file_path not in results:
                results[file_path] = {}
            if function_name and function_name not in results[file_path]:
                results[file_path][function_name] = line_err
    return results, err_lines
```

Two regexes cover the two traceback styles that appear in issues (the bare `File path:line` form and the quoted `File "path", line N` form). Each match yields a path, a line number and a function name. A second function then maps each traceback path, which usually points into someone's `site-packages`, onto the repo by the **longest case-insensitive common path suffix**, requiring at least two path separators in the match so that `utils.py` alone does not count. For each frame, the search string is the IPython `-->` arrow line if there is one, otherwise the source line printed under the `File` line. Those strings replace the LLM's search terms; if nothing maps, the code falls back to the LLM search. If the regexes find no traceback at all, `predict` returns `None`.

**Model and sampling.** DeepSeek-R1-Distill-Qwen-14B AWQ, the same checkpoint as 4th place, on vLLM with tensor parallelism 4 and a 32,768 context. Eight candidates per issue at **temperature 1.0**, `top_k` 40, `top_p` 0.95, `min_p` 0.01, up to 8,192 new tokens, with a different seed per sample: hotter than any other top-10 team, which makes sense when the location is fixed and only the edit varies. Each candidate is a SEARCH/REPLACE block (he calls it git conflict markers), applied to a throwaway git repo, committed, and turned into a patch by `git diff`; a candidate is dropped if the edited file fails `ast.parse` or the change is whitespace only, then a `patch --dry-run` filters the rest, and **the first survivor is submitted**. No tests, no verifier, no environment setup. The helper code for the SEARCH/REPLACE step is the Agentless version as adapted in [Meta's SWE-RL](https://github.com/facebookresearch/swe-rl) `agentless_mini` (it carries the same in-code comment), which is a reasonable thing to borrow. No time budget appears in the code. A second, fuller submission "was randomly broken", which is why the simple one is the one that counted.

**What did not work.** Checking and fixing the hunk line counts in diffs, and DeepSeek-R1-Distill-Qwen-32B over the 14B. No numbers.

**Assessment.** The narrowest pipeline in the top 10 attempted seven issues and resolved four. The traceback rule is a skip gate and a localiser in one: when the trace names the file and line the model edits the right place, and when there is no trace the team never pays for a guess. With no execution step, three wrong patches got through, 57% precision, the lowest among the top five. The idea that transfers is the gate's *source*: a signal you can parse deterministically from the input beats an LLM's estimate of its own difficulty. Its limit is coverage: by his own count only about one public issue in ten carried a traceback, so this design cannot win, only survive.

### One technique three teams found: quote the code, let git write the diff

![A SEARCH/REPLACE block applied to a scratch repo copy, committed, and git diff emitting a valid unified diff; asking a small model for the diff directly gives far fewer valid patches](/imgs/blogs/kaggle-konwinski-prize-solutions-14.webp)

Ranks 1, 2 and 5 arrived at the same edit format. A unified diff carries line numbers, hunk headers and exact context counts; a small model gets one of those wrong often enough that the patch will not apply, and on this metric an unappliable patch is a wasted attempt. Quoting the old code and writing the new code is a task the model is good at; computing the diff is a task `git` or `difflib` is perfect at. Eduardo reports far more valid patches this way, Kenj says the format "makes most of the patches valid", and Camaro got the same effect with JSON old and new strings. Ranks 3, 4, 6 and 15 kept the starter's raw diffs and leaned on the dry run to throw away the broken ones.

### 6th: 1M, a stricter scorer on the starter (no writeup, public notebook)

Team 1M (Kaggle `quannguyn12` and `tishiu`) posted no Kaggle writeup, but both members published the same notebook on GitHub with a README: [quan16369's repository](https://github.com/quan16369/Kaggle-Konwinski-Prize-6th-Place-Solution-) and [tishiu's](https://github.com/tishiu/Konwinski-Prize-solution---Kaggle). The README states the record: private 0.008237, **3 right, 2 wrong, 115 skipped** (which confirms the decoded triple), and public -0.000097, 1 right and 1 wrong. Neither repository has a licence file, so the code is described here in pseudocode rather than quoted.

**What changed against the starter.** Model and prompts are the starter's (QwQ-32B AWQ, the same three prompts minus the line "Do not edit the test files."). Seven samples per issue instead of six, temperatures 0.6 for select, 0.7 for patch and 0.3 for verify, and **three verifier votes per patch** instead of one. Package installation and the per-issue time gate were removed. No tests run. Everything else is in the decision layer, which they call a multi-criteria filter:

```console
score(patch):
    no patch -> -5; bad diff format -> -4; dry run fails -> -3
    zero Yes votes out of 3 -> -200
    otherwise 5 * yes^2 - 1 - size_penalty(L)        # L = lines of the diff text
size_penalty(L) = 0.1 * L            if L <= 15
                = exp(L / 10) - 1    otherwise
submit the best patch only if ALL hold:
    best score >= 0
    best score >= 99th percentile of the scores
    best - (highest score not equal to best) >= 0.7 * |best|
    at least 2 Yes votes
otherwise SKIP
```

![Patch score against diff length for 3, 2 and 1 Yes votes: the exponential penalty drives a 3-vote patch below zero at about 38 lines and a 2-vote patch at about 30; 1-vote patches are blocked by the minimum-vote rule](/imgs/blogs/kaggle-konwinski-prize-solutions-24.webp)

**What the scorer does.** Squaring the vote count makes unanimity dominate: 3 of 3 Yes is worth 45, 2 of 3 is worth 20, and one Yes is blocked outright. The size penalty is gentle up to 15 diff lines and exponential after, so a three-vote patch goes negative at about 38 lines (where e^(L/10) reaches 45) and a two-vote patch at about 30. Diff headers count as lines, so the real budget for changed code is smaller. The margin rule demands that the winner beat the runner-up by 70% of its own score, so two similar-quality patches that disagree cancel each other into a skip. It is a hand-built confidence estimator: small, unanimous, clearly preferred patches ship; everything else does not.

One caution from reading the code: the minimum-vote check reads the vote list left over from the scoring loop, which is the *last* candidate's votes, not the best one's. Taken literally, a patch ships only if the seventh candidate also got two Yes votes. The saved demo run (best candidates with 3 of 3 Yes, last candidate with none, nothing submitted) fits that reading, though a failed dry run could explain it too. If it is a bug, it made the filter stricter at random, which on this metric is not the worst kind of bug.

**Assessment.** The record, 3 right and 2 wrong, is a fair verdict: the size penalty and the unanimity rule encode real priors (fixes for fresh issues are usually small; three agreeing judges beat one), but the judges are the same model reading the same context, so their votes are correlated and three of them are worth much less than three independent checks. The README itself lists "mandatory F2P tests" as the next improvement, which is the lesson of the top four in one line. As a template for turning several LLM verdicts into a conservative accept rule, it is a good read; as evidence, it is one 3-2 record.

### Family C: choose the model by its error ratio (8th)

**What he did.** yuanzhe zhou, "first lucky gold!" (2 right, 1 wrong), joined late and spent his time on filtering, not solving, which he calls "statistical arbitrage" over issues of uneven difficulty. Keyword filters, such as dropping patches whose output mentioned "error", helped only marginally.

![Illustrative scatter of model weight configurations: issues answered against right-to-wrong ratio; the chosen one answers few but is right far more often than wrong](/imgs/blogs/kaggle-konwinski-prize-solutions-13.webp)

**How it was built, and what it bought.** He compared the starter pipeline across several model weight configurations and found one that "despite failing on a large number of cases, maintained a notably high correct-to-wrong ratio in the cases it did successfully process". He built the final submission around that model's predictions; both of his selected submissions using this logic reached gold. The [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/first-lucky-gold-8th-place-solution) is five paragraphs; it names no models and gives no counts, and none of his 16 public Kaggle notebooks is for this competition, so the scatter above is illustrative and the model is unknown.

**Assessment.** The cleanest statement of the metric in any writeup: pick the system by its precision and treat low coverage as a feature. It is also the least verifiable claim, since a "correct-to-wrong ratio" measured on the 71 public issues rests on a handful of answers, and the 2-1 private record cannot distinguish a high-precision model from a lucky one.

### Family D: gates tuned on the public set (15th)

**GraphNINJAs** (ISAKA Tsuyoshi, yawanago and NOZOMI YAMAMOTO; 15th, 2 right and 2 wrong; public 4th with 4 right, 0 wrong) wrote the most process-heavy [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/graphninjas-public-4th-place-private-15th-place-so): one member on Kaggle experiments, one turning the starter into "modular, loosely coupled scripts", one on research and prompts; development on GitHub with pull-request review, 12 modules, 98 tests, 80% coverage, and "only one critical bug" (an issue that overran its time limit). The repository is not public, and neither the simulation nor the selection code was released beyond two snippets. Their stated strategy: "IGNORE CV, CARE ABOUT PUBLIC LB, AND TRUST METHODOLOGY", because they had 6 training issues and about 6,400 external ones with "a slightly different distribution".

**Pipeline.** Starter version 94 (which "achieved 7 correct answers" on public) with DeepSeek-R1-Distill-Qwen-32B-AWQ; the unquantised model did worse, and QwQ-32B (AWQ and full) disappointed. Temperatures 0.6, 0.6 and 0.0 for reading, patching and verifying. Per-stage time limits of 7, 15 and 19 minutes, and global limits of 8 hours on public and 23 hours on private. A verifier variant with a third label, `<label>None</label>` for "unsure", made no significant difference and was dropped.

![Left: candidate patches with the medoid chosen after dropping long ones; right: the length and file-count gates tuned on 71 public issues, and the 2 to 2 tie that followed on private](/imgs/blogs/kaggle-konwinski-prize-solutions-15.webp)

**Edit-distance selection.** Drop generated patches longer than 1,000 characters, then for each remaining candidate sum its edit distance to all the others and pick the smallest: the medoid, the "most average" patch. Their sanity check picks "I love cats." from five sentences. It turned an early submission scoring -1 into a valid score. The edit-distance implementation is not published.

**Gates, tuned on public: their own ablation.** The writeup reports each gate change with its public result:

| Public probe | Record | Public score | Public rank |
| --- | --- | --- | --- |
| Skip problem statements outside 1,200 to 3,800 characters | 5 right, 8 wrong | -0.042335 | 18 |
| Plus skip repos with more than 500 files | 5, 4 | +0.013997 | 7 |
| File threshold 388 instead of 500 | 4, 2 | +0.028077 | 6 |
| File threshold 403 | 5, 4 | not given | |
| Final: statements within 1,802 to 3,400 characters, files at most 388 | 4, 0 | +0.056243 | 4 |

The observations behind the length gate were that above 3,400 characters nothing was ever correct and under 1,200 only one issue was. Each row is a change of one or two issues out of 71, and the thresholds (388, not 400; 1,802, not 1,800) are fitted to individual public issues.

**The odd-count argument.** Their most original idea is a hypergeometric model of how many issues to attempt. If the pipeline would answer some pool of issues with a fixed number right and wrong, and you attempt $n$ of them, an even $n$ allows ties like 2 right and 2 wrong, which score below (1, 0); an odd $n$ cannot tie. Three days before the end, 63 teams on public had more right than wrong, with (3, 0) shared by 12 teams ranked 6th to 15th, so a single extra wrong patch cost many places. They planned 3 attempts, then moved to **5** after starter version 113 occasionally scored (3, 0) and was being copied widely, and never 7 or more. Their simulation code and its numbers are only in images; the toy below rebuilds the argument.

```python
# Illustrative toy, not GraphNINJAs' code: their hypergeometric argument.
# A pool of issues the pipeline would answer: K right and M - K wrong.
# You attempt n of them at random. Do you beat the popular (1 right, 0 wrong)?
from math import comb

def p_beat_one_zero(M: int, K: int, n: int) -> float:
    total = comb(M, n)
    win = 0
    for a in range(max(0, n - (M - K)), min(K, n) + 1):
        b = n - a
        # (a, b) beats (1, 0) iff a - b >= 2, or a - b == 1 with more than
        # one attempt (fewer skips, so a smaller skip penalty).
        if a - b >= 2 or (a - b == 1 and n > 1):
            win += comb(K, a) * comb(M - K, b)
    return win / total

M = 10
for K in (6, 7):
    row = "  ".join(f"n={n}:{p_beat_one_zero(M, K, n):.2f}" for n in range(1, 10))
    print(f"{K} right of {M}:  {row}")
```

```console
6 right of 10:  n=1:0.00  n=2:0.33  n=3:0.67  n=4:0.45  n=5:0.74  n=6:0.55  n=7:0.83  n=8:0.67  n=9:1.00
7 right of 10:  n=1:0.00  n=2:0.47  n=3:0.82  n=4:0.67  n=5:0.92  n=6:0.83  n=7:1.00  n=8:1.00  n=9:1.00
```

![Sawtooth chart: probability of beating (1, 0) against number of attempts for pools with 6 and 7 right of 10; every odd count beats both even neighbours' lower one](/imgs/blogs/kaggle-konwinski-prize-solutions-23.webp)

The sawtooth is real: with a 60%-precise pool, 5 attempts beat the record (1, 0) 74% of the time and 4 attempts only 45%. The skip term breaks the tie in favour of more attempts at the same margin, which is why (2, 1) outranks (1, 0). Their contingency code, quoted in the writeup, enforces it: if the run reaches turn 100 (`limit_turn=100`) without hitting its target, `update_to_plan_B` ends on the current count if it is odd and allows one more attempt if it is even; with zero attempts so far it also relaxes the file-count gate to the bottom 20% of observed sizes.

**What happened.** Public 4 and 0, then 2 and 2 on 120 new issues: exactly the even tie their simulation warned against, because the gates that produced 5 attempts on public did not produce an odd count of good attempts on private. The team expected the private set to be "even cleaner" and larger (150 to 200 issues) and noted that curation could invalidate length-based skipping.

**Assessment.** The engineering is the best documented in the competition, and the odd-count argument is correct and transferable to any symmetric-penalty leaderboard. The gates are the cautionary tale: four thresholds fitted to 71 issues, each confirmed by a one-issue swing, are noise with decimal places. Eduardo tuned for consistency across seeds instead and held first; GraphNINJAs tuned for the public score and fell eleven places.

### No writeup (7, 9 to 14, 16 to 20)

Twelve teams published nothing: no writeup, no forum post by any member, and no repository found by a GitHub search for the competition name. Two records are instructive. Myles and Trevor (11th) resolved 4 issues, as many as 4th and 5th place, and broke 4. Chew Kok Wah (20th) resolved 6 and broke 7.

## 9. What the forum taught everyone

![Diverging bars of right and wrong for ranks 1 to 20; only ranks 1 to 10 have more right than wrong](/imgs/blogs/kaggle-konwinski-prize-solutions-8.webp)

With 1 to 9 right answers out of 120 and a symmetric penalty, one issue moves a team many places; 3rd place called their result luck, and Eduardo wrote that luck would play a significant role. A few threads shaped the field:

- **Tong Hui Kang's Select-Patch-Verify starter** was the base of ranks 3, 4, 5, 6, 8 and 15 (its code is dissected in section 8). His first notebook not scoring -1 (discussion 561695) showed what naive attempting costs: 1 right, 37 wrong, 33 skipped, for $(1 - 37 - 0.0033)/71 = -0.507$.
- **The leaderboard decoder** (discussion 557148) turned every score into a record; Geremie Yeo's thread established the 71-issue public set (discussion 557158).
- **The sandbox upgrade** that let submissions run unit tests (discussion 552449), on which the winning approach depends.
- **Nebius's 80,036 SWE-agent trajectories and 6,411 issues** (discussion 552605, released as [SWE-bench-extra](https://huggingface.co/datasets/nebius/SWE-bench-extra) and [SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)): no writeup reports fine-tuning a patcher on them, and the only fine-tuning in the top 20 used SWE-bench Verified's difficulty labels instead.
- **Camaro's variance thread** (discussion 568626): the same code scored 0.070335 and -0.014171, and several top teams confirmed swings of that size, which is what made Eduardo's seed-consistency work the right priority.

## 10. What did not work

| Idea | Reported by | Outcome |
|---|---|---|
| Reasoning models (QwQ-32B, DeepSeek-R1, long "but wait" traces) | Eduardo, Camaro, GraphNINJAs (QwQ) | Slower, no better than Qwen2.5-Coder-32B |
| Two models on separate GPUs, ensembled | Eduardo | Could not make it work |
| Agent mode: run the test, feed the error back | Eduardo (tried very late) | Not in his final; he thinks it could work with time |
| OpenHands-style agent | Camaro (not attempted) | "Hard to control and evaluate and not suitable for a small model" |
| Running the whole unit-test suite before and after the patch | Camaro | "Too slow and risky" |
| Extra tests generated after the patch to filter bad patches | Camaro | "More harm than good" |
| Tuning prompts for a 14B model | Camaro | "A mistake"; 32B fixed the problems |
| More patches, more tokens, an LLM to compare them | Genxxsky (Choose strategy) | 2 right, 3 wrong on private against 4 and 2 for the lean, tested strategy |
| Non-quantised R1-Distill-Qwen-32B, QwQ-32B | GraphNINJAs | Worse than the AWQ distill |
| More file candidates, a second pass, embeddings | Camaro | No help |
| A very strict verifier | Camaro | Rejects everything |
| Raw unified diffs from small models | Eduardo, Kenj | Far fewer valid patches than SEARCH/REPLACE |
| Rule-based diff repairs, multi-method lookup, prompt variation, AST checks, reusing repo pytest functions | Genxxsky | Random or no effect |
| Diff line-count checks; R1-Distill-Qwen-32B over 14B | Kenj | No gain |
| Keyword filters on patches | yuanzhe zhou | Marginal |
| An "unsure" third verifier label | GraphNINJAs | No significant difference |

The pattern: every idea that added generation without adding *evidence* failed. The two Camaro rows are the instructive exceptions: running the whole suite was evidence, but too expensive to fit in the time limit, and extra post-hoc tests were evidence written by the same model that wrote the patch. Eduardo's answer to both was to let the model pick at most five existing test files and compare counts: real evidence, at a price that fits.

## 11. Lessons that transfer

1. **When a wrong answer costs as much as a right one earns, build a selective classifier first.** Break-even precision is 50%, and Eduardo's "no reproducing test, no attempt", akami's LoRA gate, Kenj's traceback rule and 1M's unanimity-and-margin filter were each worth more than any change to the patcher.
2. **Make the model write a test before the fix.** The reproduction test is both the skip signal and the verifier; ranks 1, 2 and 4 executed tests, ranks 3, 5, 6, 8 and 15 did not. The same idea underlies [repeated sampling](/blog/machine-learning/scaling-laws/repeated-sampling-scaling-laws): more samples help only when something can pick the right one.
3. **Ask small models for SEARCH/REPLACE edits and give them the context large ones memorised.** Ranks 1, 2 and 5 found the first independently; Eduardo the second.
4. **Do not tune abstention thresholds on a tiny public set.** Tune for stability across seeds, as the winner did.
5. **Track stage metrics, optimise the end metric.** Camaro's stage recall rose without the score following, the point our post on [evaluating agent trajectories](/blog/machine-learning/ai-agent/evaluating-agent-trajectories-beyond-final-answer) makes from the other side.
6. **Count independent evidence, not votes.** Three Yes votes from the same model on the same context (6th place) or two Yes votes that can outscore a failed test (4th) are one opinion repeated; one executed test that flips is a different kind of signal.
7. **Decode the leaderboard on day one.** With a fixed denominator and a tie-break term, every score is a confusion matrix, and your precision is the number to watch.

Related: [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions), [AIMO 3](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions), [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions), [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) and [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions).

## References

Ranks and private scores are from the Kaggle leaderboard; (right, wrong, skipped) records are decoded from them with the metric, except where a team stated its own.

**Competition**

- [Overview](https://www.kaggle.com/competitions/konwinski-prize)
- [Writeups tab](https://www.kaggle.com/competitions/konwinski-prize/writeups)
- [Metric update and rescore](https://www.kaggle.com/competitions/konwinski-prize/discussion/557133)
- [How to compute right, wrong and skipped from a score](https://www.kaggle.com/competitions/konwinski-prize/discussion/557148)
- [Public set has 71 instances](https://www.kaggle.com/competitions/konwinski-prize/discussion/557158)
- [Competition upgrade plan](https://www.kaggle.com/competitions/konwinski-prize/discussion/552449)
- [Select-Patch-Verify starter thread](https://www.kaggle.com/competitions/konwinski-prize/discussion/553294)
- [First notebook not scoring -1](https://www.kaggle.com/competitions/konwinski-prize/discussion/561695)
- [Nebius trajectories and issues](https://www.kaggle.com/competitions/konwinski-prize/discussion/552605)
- [How random is your submission?](https://www.kaggle.com/competitions/konwinski-prize/discussion/568626)
- [Host wrap-up](https://www.kaggle.com/competitions/konwinski-prize/discussion/609204)
- [K Prize host site](https://kprize.ai)
- [Konwinski Prize launch post (Andy Konwinski)](https://andykonwinski.com/2024/12/12/konwinski-prize.html)
- [A new AI coding challenge just published its first results (TechCrunch)](https://techcrunch.com/2025/07/23/a-new-ai-coding-challenge-just-published-its-first-results-and-they-arent-pretty)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Eduardo Rocha de Andrade | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/eduardo-rocha-de-andrade-1st-place-solution-write-) | [notebook](https://www.kaggle.com/code/arc144/custom-agentless-fork) · [notebook v2](https://www.kaggle.com/code/arc144/custom-agentless-fork?scriptVersionId=226880215) · [Agentless fork](https://www.kaggle.com/datasets/arc144/custom-agentless-cot) | [GitHub profile](https://github.com/arc144) |
| 2nd | Camaro | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/camaro-public-2nd-place-solution) | not released | [GitHub profile](https://github.com/bamps53) |
| 3rd | akami | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/3rd-place-solution) | [solution package](https://www.kaggle.com/datasets/kami634/kprize-akami-codes-kami) · [difficulty LoRA](https://www.kaggle.com/datasets/kami634/kprize-akami-difficulty-model) · [notebook](https://www.kaggle.com/code/kami634/kprize-akami-sub-kami) | none |
| 4th | Genxxsky | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/4th-place-solution) | [notebook](https://www.kaggle.com/code/genxxsky/4th-place-solution-select-patch-verify-test) | none |
| 5th | Kenj | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/5th-place-solution) | [notebook](https://www.kaggle.com/code/manhnguyen315/5th-place-solution) | none |
| 6th | 1M | no writeup | [GitHub (quan16369)](https://github.com/quan16369/Kaggle-Konwinski-Prize-6th-Place-Solution-) · [GitHub (tishiu)](https://github.com/tishiu/Konwinski-Prize-solution---Kaggle) | none |
| 8th | first lucky gold! | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/first-lucky-gold-8th-place-solution) | not released | none |
| 15th | GraphNINJAs | [discussion](https://www.kaggle.com/competitions/konwinski-prize/writeups/graphninjas-public-4th-place-private-15th-place-so) | private repository | none |

**Code and earlier work**

- [Select-Patch-Verify starter notebook](https://www.kaggle.com/code/huikang/starter-notebook-select-patch-verify)
- [Agentless](https://github.com/OpenAutoCoder/Agentless)
- [SWE-RL](https://github.com/facebookresearch/swe-rl)
- [SWE-bench-extra](https://huggingface.co/datasets/nebius/SWE-bench-extra)
- [SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)

**Papers**

- [Agentless (Xia, Deng, Dunn and Zhang, 2024)](https://arxiv.org/abs/2407.01489)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Decontamination and benchmark leakage](/blog/machine-learning/training-data/decontamination-and-benchmark-leakage)
- [vLLM inference](/blog/machine-learning/inference-frameworks/vllm-inference)
- [Structured output in production](/blog/machine-learning/inference-engineering/structured-output-in-production-streaming-json-and-tool-calls)
- [Weight-only quantisation with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [Repeated sampling scaling laws](/blog/machine-learning/scaling-laws/repeated-sampling-scaling-laws)
- [Evaluating agent trajectories](/blog/machine-learning/ai-agent/evaluating-agent-trajectories-beyond-final-answer)
- [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions)
- [AIMO Progress Prize 3](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions)
- [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions)
- [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
