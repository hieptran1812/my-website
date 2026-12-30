---
title: "How Kaggle LLM competitions actually work: notebooks, hidden tests and the five levers that win"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "The orientation post for a 41-post series on every Kaggle LLM competition: what a code competition really scores, the offline notebook budget, evaluation APIs, shake-ups and ties, why LLM metrics break, the five levers that decided three years of winners, and an index of every competition with its published-writeup count."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "leaderboard", "evaluation", "test-time-compute", "retrieval", "synthetic-data", "metrics"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 21
---

Between 2023 and 2026 Kaggle ran more than twenty competitions where a large language model was the model, the judge, the objective or the thing being attacked. Tens of thousands of teams entered. The winners published what they did, and if you read those writeups side by side a pattern falls out that no single writeup states: **the model was almost never the edge.** Most top teams had access to the same open weights. What separated them was what they built around the model, inside a box that Kaggle defines very tightly.

![The lever strip: five levers, one lit per competition](/imgs/blogs/kaggle-llm-competitions-how-they-work-1.webp)

The figure above is the mental model for this whole series. There are five levers a team can pull: **data** (build a training set that looks like the hidden test), **retrieval** (bring the right text into the context), **model fit** (squeeze a bigger model into the notebook through distillation and quantisation), **test-time compute** (sample, vote, verify, retrain at inference) and **metric insight** (understand exactly what the scorer rewards). In each competition one lever decided the money, and it was a different lever almost every time. Every competition post in this series opens with this strip, lit for its winner.

This orientation post covers the contract Kaggle offers, the hardware box, how a hidden test is served, the two leaderboards and the three ways they mislead, why LLM metrics are fragile, and how the other 40 posts are organised. Section 7 is the index: every competition in the series, with the number of published writeups its post found and covered, and a link to that post. Every number comes from the series' verified writeup banks, built from Kaggle's own competition, leaderboard and discussion API, and from the competition posts themselves.

## 1. Two contracts: code competitions and hackathons

![Code competition versus hackathon: two scoring contracts](/imgs/blogs/kaggle-llm-competitions-how-they-work-2.webp)

In a **code competition** you never upload predictions. You upload a notebook, and Kaggle reruns it on its own machine, with internet off, against test data you never see. All six competitions in the first writeup bank (Science Exam, Detect AI Generated Text, Prompt Recovery, LMSYS, WSDM Cup and PII Detection) followed the same rules: freely available external data and pretrained models allowed, a maximum team size of 5 and 5 submissions per day. Some competitions go further and serve the test through an evaluation API. In AIMO Progress Prize 1 the problems "arrive one at a time in random order through a Python evaluation API", and the 50 private problems are served only at the final rerun.

![AIMO Progress Prize 1 serves 50 private problems one at a time in random order to a sealed notebook with the internet off; Konwinski gives 30 minutes per issue](/imgs/blogs/kaggle-llm-competitions-how-they-work-8.webp)

The figure is the whole consequence in one picture. Your notebook cannot look ahead, cannot batch the whole test set, and has to budget its clock per problem without knowing which problems are hard. It explains the math posts' tricks: stop sampling early when answers agree, and keep a time reserve for the end of the queue. The Konwinski Prize pushed this further still: each GitHub issue had to be resolved within 30 minutes of being served, so the budget was not just shared but capped per item.

In a **hackathon** there is no leaderboard. A team submits a writeup, a video and usually a notebook or demo, and judges score it against a published rubric. The Gemma 3n Impact Challenge (599 teams, a USD 150k prize pool) weighted Impact 40, Video 30 and Technical depth 30. The gpt-oss-20b red-teaming challenge split USD 500k into ten USD 50k awards and scored each finding on severity, breadth, novelty, reproducibility and methodological insight. Two consequences follow. Performance numbers in a hackathon writeup are the team's own claims, never re-measured by the judges. And winners announced unranked stay unranked in this series. The practical difference for a reader is large. In a code competition a 0.003 gap is a measurement; in a hackathon the rubric is the metric, and the post for each hackathon reads the rubric first, the way a competition post works the metric on a toy.

| | Code competition | Hackathon |
|---|---|---|
| What you submit | A notebook that Kaggle reruns | Writeup, video, notebook or demo |
| What is scored | Hidden test, by a formula | Your submission, by judges and a rubric |
| Who can check a number | The scorer, every submission | Nobody after the fact; claims are self-reported |
| What transfers to your job | Engineering under a hard budget | Problem framing and communication |
| Series tracks | B, C, D, E, G | F |

## 2. The notebook is the budget

The most important fact about a Kaggle LLM code competition is the box the notebook runs in. Everything clever that winners did responds to it.

![The budget card for four eras of Kaggle notebook hardware](/imgs/blogs/kaggle-llm-competitions-how-they-work-3.webp)

Notice how much the hardware changed and how little the clock did. For most of 2023 and 2024 the standard Kaggle accelerator was two T4s with 16 GB each, or a single P100, for 9 hours. LLM Science Exam participants said 70B models "can't fit a T4 or a P100 GPU", then ran them anyway. AIMO Progress Prize 2 moved to four L4s and a 5-hour cap. ARC Prize 2025 offered L4x4 machines with 96 GB, at roughly USD 50 of quota per submission, for 12 hours. AIMO Progress Prize 3 added H100 machines usable only for that competition, again under a 5-hour GPU limit, and ARC Prize 2026 added RTX Pro 6000 machines with 96 GB for its ARC-AGI-3 track.

Two details on the card are easy to miss. Kaggle obfuscates runtimes (by up to 15 minutes in Prompt Recovery and LMSYS, up to 30 minutes in AIMO 1) so timing a submission tells you little about the hidden test. And several competitions ran a separate **efficiency prize**: in Detect AI Generated Text the efficiency score added `RuntimeSeconds / 32400` to an accuracy term, and 32,400 seconds is exactly 9 hours. Speed was literally on the scoreboard.

![Detect AI efficiency runtime term on a 9-hour ruler: a full 9-hour run adds 1.0, 2 hours 0.222, 15 minutes 0.028, 8 minutes 0.015](/imgs/blogs/kaggle-llm-competitions-how-they-work-12.webp)

The ruler above makes the trade concrete with runs from the efficiency writeups themselves. The full formula was

$$
\text{Efficiency} = \frac{\text{AUC}}{\text{Benchmark} - \max\text{AUC}} + \frac{\text{RuntimeSeconds}}{32400}
$$

and lower is better. The 3rd efficiency team ran in 8 minutes, so its runtime term was ${480 / 32400 = 0.015}$. The 4th cut its notebook from 2 hours (a term of 0.222) to 15 minutes (0.028), a saving of about 0.19 on the scoreboard from runtime alone. On a CPU with a 9-hour denominator, deleting a model was worth more than tuning one.

Every competition post draws this card: GPU type and count, VRAM where the source states it, hours, internet off, hidden test size. When a winner distils, quantises or stops sampling early, the card is the reason. For the general techniques, [distillation for LLMs](/blog/machine-learning/large-language-model/distillation-in-llm) and [weight-only quantisation with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq) cover them outside the Kaggle setting.

## 3. Hidden tests, two leaderboards and the shake-up

During a code competition you see a **public leaderboard** computed on a slice of the hidden test. The money is paid on the **private leaderboard**, computed on the rest, revealed only at the end. The public slice is small by design: 20% of the test in LLM Science Exam, 15% in Prompt Recovery, 25% in PII Detection, 28% in Eedi. When the private ranking differs a lot from the public one, Kagglers call it a shake-up.

![Public rank versus private rank in three competitions](/imgs/blogs/kaggle-llm-competitions-how-they-work-4.webp)

The three panels above are three real outcomes. In Prompt Recovery the public top 10 was exactly the private top 10, just reordered. In LLM Science Exam, H2O won both boards, but the public second place finished 12th and the public sixth place rose to 2nd; one participant noted that MAP@3 on roughly 800 public questions "is a bit unstable". Detect AI Generated Text was one of the biggest shake-ups in Kaggle NLP: the public leader finished 9th, a public 4th finished 163rd, and the eventual 6th and 7th places climbed from public ranks 2,995 and 2,357.

There are two different causes hiding in those pictures. One is plain sampling noise, which you can reason about before you submit anything. Here is an illustrative toy, not any team's code: two models whose true accuracies differ by half a point, scored on a 4,000-item test with a 20% public slice.

```python
import numpy as np

rng = np.random.default_rng(0)

N_TEST = 4000          # hidden test items (toy)
PUBLIC_FRAC = 0.20     # share scored on the public leaderboard
ACC_A, ACC_B = 0.900, 0.905   # true accuracy: B really is better
TRIALS = 20_000

n_pub = int(N_TEST * PUBLIC_FRAC)
n_priv = N_TEST - n_pub
flips_pub = flips_priv = 0
for _ in range(TRIALS):
    # each item is right or wrong independently (a simplification)
    a_pub = rng.binomial(n_pub, ACC_A) / n_pub
    b_pub = rng.binomial(n_pub, ACC_B) / n_pub
    a_priv = rng.binomial(n_priv, ACC_A) / n_priv
    b_priv = rng.binomial(n_priv, ACC_B) / n_priv
    flips_pub += a_pub >= b_pub      # worse model ties or leads in public
    flips_priv += a_priv >= b_priv   # ... and on the private slice

print(f"public slice : {n_pub} items, worse model ties or leads {flips_pub / TRIALS:.1%}")
print(f"private slice: {n_priv} items, worse model ties or leads {flips_priv / TRIALS:.1%}")
```

Running it prints 38.2% for the 800-item public slice and 25.4% for the 3,200-item private slice. A half-point improvement is invisible on the public board more than a third of the time.

![Illustrative toy: models at 0.900 and 0.905 accuracy; the worse one ties or leads 38.2% of the time on an 800-item public slice and 25.4% on a 3,200-item private slice](/imgs/blogs/kaggle-llm-competitions-how-they-work-9.webp)

The picture shows why. The score gap between the two models is itself a random number, and its spread shrinks with the square root of the slice size. On 800 items the spread is wide enough that a good chunk of the mass sits at or below zero, where the worse model looks at least as good. Quadrupling the items halves the spread, so less of the mass crosses zero, but a quarter of it still does: even the private board is a noisy instrument at this effect size. That is why winning writeups, such as Eedi's top two, tell you to trust a local validation split over a small public board.

The second cause is worse: **fitting the public slice itself.** Detect AI Generated Text had the largest public share of the three (46%) and still the biggest shake-up, because the public leaders built TF-IDF vocabularies on the test essays and kept every choice that raised the public score.

![Illustrative noise moves teams one or two places; in Detect AI Generated Text public 1st finished 9th, 4th finished 163rd, 2,357th finished 7th and 2,995th finished 6th](/imgs/blogs/kaggle-llm-competitions-how-they-work-10.webp)

The two panels look different for a reason. Noise is symmetric: teams jitter up and down around their true order, and the jitter is small for the leaders because they are separated by more than the noise. Fitting is directional: the teams that tuned hardest to the public slice fall, and teams that ignored it rise from far down the board. General-purpose detectors trained on large, diverse data held up better. A bigger public slice does not protect you from fitting it; it only makes the fit more convincing while it lasts. The defence: pick final submissions by a local validation set you trust, and make one pick the robust model rather than the public-best one.

![AIMO Progress Prize 3 private scores out of 50: ranks 1 to 4 tied at 44.0 and ranks 5 to 20 tied at 43.5, from the notebook run twice](/imgs/blogs/kaggle-llm-competitions-how-they-work-11.webp)

AIMO 3 shows a third variant: **ties.** The private score was the notebook run twice, and ranks 1 to 4 tied at 44.0 out of 50 while ranks 5 to 20 tied at 43.5. A step of half a problem separates the prize money from sixteen other teams, and inside each step the order is set by tie-breaking, not by skill. When every top team runs the same open model from the same public notebook, as they did in AIMO 3, the leaderboard measures luck in sampling more than it measures method. The order among tied teams is noise, and the series says so instead of inventing a story about why 3rd beat 4th.

## 4. Why LLM metrics are fragile

A classical metric scores a label. Many LLM competitions had to score free text, an open-ended answer, or the opinion of another model, and every one of those scorers had a shape that clever teams could exploit.

Take LLM Prompt Recovery. The task was to recover the prompt that turned one text into another, and the score was the sentence-t5-base embedding cosine between your prompt and the true one, raised to the third power:

$$
\text{score} = \frac{1}{N}\sum_{i=1}^{N} \cos\!\left(e(\hat{p}_i),\, e(p_i)\right)^{3}
$$

where $e(\cdot)$ is the sentence-t5 embedding, $\hat{p}_i$ your predicted prompt and $p_i$ the true one. Cubing looks harmless. It is not.

![Toy cubed-cosine scores: bold guess versus bland mean prompt](/imgs/blogs/kaggle-llm-competitions-how-they-work-5.webp)

The toy numbers above show the effect. A bold guess that is right half the time (cosine 0.95) and wrong the other half (cosine 0.30) scores ${0.95^3 = 0.857}$ and ${0.30^3 = 0.027}$, for a mean of 0.442. A bland prompt that is never quite right but never far off, cosine 0.80 everywhere, scores ${0.80^3 = 0.512}$ on every item and wins. That is the mechanism behind the "mean prompt" that top Prompt Recovery teams relied on. It went further: the token string `lucrarea`, a Romanian word piece that sits near the end-of-sequence token in sentence-t5 space, pulled embeddings toward the centre and added roughly 0.05. All top-7 writeups used a mean prompt, `lucrarea`, or both. The winner, Khoi Nguyen, appended eight copies of it to model predictions and scored 0.7165.

Prompt Recovery is not an outlier. In the same three years:

| Competition | What the scorer rewarded | What teams found |
|---|---|---|
| LLM Prompt Recovery | Cubed cosine in one embedding space | Mean prompts and the `lucrarea` token |
| LMSYS Chatbot Arena | Log loss on human preference labels | A data leak; the private set was replaced with unpublished data and rerun |
| Drawing with LLMs | VQA and aesthetic scores from learned judges | Each of three metric versions got a reported exploit, starting with rendered text |
| You Can't Please Them All | Disagreement between hidden LLM judges | Essays engineered to split the judges |
| Konwinski Prize | correct minus wrong minus skipped/10⁴, over total | A wrong patch costs a full point, a skip almost nothing |
| Google Code Golf 2025 | Bytes saved per task | Places 1 to 3 were human golfers; the best LLM-driven team was 4th |

The Konwinski row deserves a worked example, because it is the cleanest case of a metric that decides the strategy before any model is chosen. The score is

$$
\text{score} = \frac{\text{correct} - \text{wrong} - \text{skipped}/10^{4}}{120}
$$

over 120 GitHub issues opened after the submission deadline.

![Konwinski winner's 120 issues: 9 resolved, 2 wrong, 109 skipped, score 0.058242; a wrong patch cancels a right one, a skip costs 1/10,000](/imgs/blogs/kaggle-llm-competitions-how-they-work-13.webp)

The winner, Eduardo Rocha de Andrade, resolved 9 issues, broke 2 and skipped 109, which gives ${(9 - 2 - 0.0109) / 120 = 0.058242}$, his exact private score. Read the balance in the figure: a wrong patch costs as much as a right patch earns, while skipping costs almost nothing. So a patch is worth submitting only when you believe it is right more than half the time, and the real product is a judge that says "skip". Every top-20 team skipped at least 107 of the 120 issues.

Reading the metric is an engineering skill, not cynicism, and hosts learned from each exploit too. It also means any honest account of a competition has to explain the metric with a worked example before it explains the winning model, which is why every post in this series has a "metric worked on a toy" section.

## 5. The five levers, across three years

Put every competition on one axis, in the lane of its deciding lever, and the era's story appears.

![Era timeline from July 2023 to 2026: 24 competitions at their end month in five lever lanes, ARC Prize 2026 in both model fit and test-time compute](/imgs/blogs/kaggle-llm-competitions-how-they-work-16.webp)

Read the lanes left to right. Across the 23 scored competitions the series has written up, the decisive lever was **data** 7 times, **test-time compute** 6 times, **metric insight** 5 times, **model fit** 3 times and **retrieval** twice; no lever holds a majority, which is the first lesson. In 2023 and early 2024 the winners were decided by **retrieval and data**: LLM Science Exam was won with retrieval over Wikipedia, and Detect AI Generated Text by whoever built a synthetic essay corpus that matched the hidden test. From 2024 the edge moved to **model fit**, getting more model into the fixed notebook: the LMSYS winners distilled a 70B model into Gemma-2-9B, and the WSDM Cup a few months later tested how much of that recipe carried over to many languages. Then **test-time compute** took over: AIMO 1 was won with tool-integrated reasoning and majority voting over 48 samples, ARC Prize 2024 by fine-tuning on each hidden task at inference time, and AIMO 3 by an untrained gpt-oss-120b with a carefully managed inference budget on a single H100. In 2025 and 2026 data came back in a new form: off-Kaggle pretraining on synthetic puzzles decided ARC Prize 2025, and solver-written reasoning traces decided the Nemotron challenge. ARC Prize 2026 then combined two levers: the winning ARC-AGI-2 score went from 24.03% a year earlier to 91.25%, by cutting a large mixture-of-experts model until it fit four L4s and then serving it fast enough to spend more tokens per task. Running alongside all of it is the **metric insight** lane from the previous section. Two dots in the figure carry a warning: in Santa 2024 the LLM was only the objective and classical search won, and in Code Golf human golfers took places 1 to 3. Being an LLM competition says nothing about whether the LLM is where the points are. Three dots (Prompt Recovery, ARC 2025 and ARC 2026) are drawn as year-long bars because their posts give no end month.

Each competition post re-derives its winner's lever from the writeups rather than trusting this map, and the [playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-playbook) recounts the lanes across all of them. The 16 judged hackathons sit outside the five lanes, because a panel, not a scorer, picks the winner. For the general case for spending compute at inference rather than in training, the [test-time compute scaling](/blog/machine-learning/scaling-laws/test-time-compute-scaling) post gives the background; the Kaggle versions are that idea under a 5-hour clock.

## 6. Why every competition post covers every writeup

The easy way to cover a Kaggle competition is to retell the first-place writeup, and it misleads. One team's writeup is an anecdote: what one team believed worked, confounded by its code, data and luck. A leaderboard decided by half a point, as section 3 showed, will happily make a mediocre idea look decisive.

Many writeups are evidence. If 14 of 17 top teams with writeups used the same retriever, that retriever is table stakes, not the winning idea. If the top 5 all did something that ranks 6 to 20 did not, that is the candidate for what actually separated them. If three teams report that the same trick failed, you can skip it. ![Illustrative technique matrix for ranks 1 to 10, two without writeups: table stakes 8 of 8, separator 5 of 8, tried and failed 3 of 8](/imgs/blogs/kaggle-llm-competitions-how-they-work-14.webp)

The matrix above is the tool that turns writeups into evidence. Teams are columns, techniques are rows, and each cell is filled, empty, or "?" when the team published nothing. A row filled everywhere is table stakes: you must do it to be in the race, but it does not explain the order. A row filled only on the left is a candidate separator. A row of crosses is a list of things you can skip. Read any single column on its own and you have one team's story, which is exactly the anecdote the matrix exists to discount.

The series' rule, as of December 2026, is therefore to cover **every published writeup at any rank**, not only the winner's: the top 10 in depth, each with a figure of its own mechanism, and every other writeup in at least a sentence, grouped by approach, with all of them linked in References. Each post states the count as "N writeups found, all covered". The earlier posts were scoped to the top 20 and are being brought up to this bar; section 7 marks which counts are still top-20 counts. So each competition post contains:

| Section | What it gives you |
|---|---|
| Scorecard of the top 20 | Rank, team, private score, public-rank move, key idea, and the writeup link or a plain "no writeup" |
| Technique matrix figure | Teams as columns, techniques as rows; filled, empty or "?" for unknown; counted as "N of M teams with writeups" |
| Table stakes vs separators | What everyone did, and what only the top 5 did |
| Winner rebuilt | The 1st-place pipeline from intuition to a toy version you could build |
| Top 10 in depth, the rest by family | What each team did, why it worked there, how it was built, what it bought; every lower-ranked writeup in a sentence |
| What did not work | Aggregated across all writeups, with who reported it |

Two honesty rules follow from that design. A team with no writeup is named as such and never given an invented method; its matrix cells stay "?". And every number derived in a post, from a percentage to an "N of M", is recomputed rather than copied, because the verify gates check structure and never arithmetic.

## 7. The series map: every competition, its writeups and its post

![Series map: 39 of 41 posts shipped across nine tracks; only the two Track G posts are not yet written; the AIMO 2 companion sits outside the 41](/imgs/blogs/kaggle-llm-competitions-how-they-work-17.webp)

The 41 posts are grouped by the kind of problem, not by date, so that competitions that teach the same lesson sit next to each other. 39 are published, plus a companion post on AIMO Progress Prize 2; the two Track G competitions are written only after they close. The tables below are the index. "Writeups" is the number of published solution writeups the competition's post found and covers. Every post now covers every writeup it found, at any rank. For hackathons the count is every published project, since every entry is a writeup.

![Published writeups per competition on a log scale: the 24 scored competitions have 7 to 64 writeups each, the 8 hackathon posts 225 to 22,347 projects each](/imgs/blogs/kaggle-llm-competitions-how-they-work-18.webp)

Scored competitions produce tens of writeups, mostly from the top of the board; hackathons produce thousands, because the writeup is the submission. That is why hackathon posts group the field by theme with counts, while scored posts give every team a sentence.

**A. Orientation (1).** This post.

**B. Knowledge, text and preference (7).**

| Competition and post | Writeups | Decisive lever |
|---|---|---|
| [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) | 48 found, all covered | Retrieval |
| [LLM Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions) | 41 found, all covered | Data |
| [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions) | 29 found (26 teams), all covered | Metric insight |
| [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) | 15 found, all covered | Model fit |
| [WSDM Cup Multilingual Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) | 9 found, all covered | Model fit |
| [PII Data Detection](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions) | 41 found, all covered | Data |
| [LLMs, You Can't Please Them All](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions) | 20 found, all covered | Metric insight |

**C. Math and reasoning (5, plus a companion).**

| Competition and post | Writeups | Decisive lever |
|---|---|---|
| [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) | 12 found, all covered | Test-time compute |
| [AIMO Progress Prize 2 (2025, companion)](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) | 16 found, all covered | Data |
| [AIMO Progress Prize 3](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) | 46 found, all covered | Test-time compute |
| [Eedi Mining Misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) | 30 found, all covered | Data |
| [MAP Charting Student Math Misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) | 31 found, all covered | Model fit |
| [NVIDIA Nemotron Reasoning Challenge](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions) | 37 found, all covered | Data |

**D. Abstraction, code and agents (6).**

| Competition and post | Writeups | Decisive lever |
|---|---|---|
| [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) | 11 found, all covered | Test-time compute |
| [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) | 11 found, all covered | Data |
| [ARC Prize 2026 (ARC-AGI-2, ARC-AGI-3, paper track)](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) | 64 found on the scored tracks, all covered; 706 paper-track writeups, all linked | Model fit plus test-time compute |
| [Konwinski Prize](/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions) | 7 found, all covered | Test-time compute |
| [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) | 14 found, all covered | Metric insight |
| [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) | 29 found, all covered | Metric insight |

**Companion deep-dives (ARC Prize 2026).** The two scored tracks each have a post of their own: [ARC-AGI-2](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions) (44 writeups found, all covered, every top-20 team with its own figure) and [ARC-AGI-3](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions) (24 writeups found, all covered, ranks 1 to 10 one section each).

**E. Generation, search and extraction (5).**

| Competition and post | Writeups | Decisive lever |
|---|---|---|
| [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) | 19 found, all covered | Test-time compute (search) |
| [Drawing with LLMs](/blog/machine-learning/learn-from-kaggle/kaggle-drawing-with-llms-solutions) | 22 found, all covered | Metric insight |
| [Jigsaw Agile Community Rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions) | 26 found, all covered | Test-time compute |
| [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions) | 23 found, all covered | Retrieval |
| [Deep Past, Akkadian to English](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions) | 38 found, all covered | Data |

**F. Hackathons (8 posts, 16 events).** Judged by a panel, so the column counts every published project.

| Event(s) and post | Writeups | What won |
|---|---|---|
| [Red-teaming gpt-oss-20b](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings) | 601 found, all covered | Methodology |
| [Gemma 3n, MedGemma and Gemma 4 Good impact challenges](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners) | 3,060 found (598, 866 and 1,596), all covered | Impact and video |
| [OpenAI to Z](/blog/machine-learning/learn-from-kaggle/kaggle-openai-to-z-challenge-winners) | 225 found (5 winners in depth), all covered | Labelled data |
| [Google Tunix Hack](/blog/machine-learning/learn-from-kaggle/kaggle-tunix-hack-reasoning-winners) | 313 found (15 winners in depth), all covered | Reward design |
| [BigQuery AI](/blog/machine-learning/learn-from-kaggle/kaggle-bigquery-ai-hackathon-winners) | 273 found, all covered | Rubric fit |
| [Data Assistants with Gemma, Gemini Long Context, Unlock Global Communication with Gemma](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners) | 1,073 published notebooks, all covered | One checkable extra |
| [Measuring Progress Toward AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners) | 1,062 found (15 prize entries in depth), all covered | Protocol design |
| [Nano Banana, Gemini 3, Gen AI and Agents Intensive capstones, Vibe Coding Agents](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) | 22,347 found, all covered | A checkable output |

**G. Late additions (2).** The [Gemma 4 Developer Agent competition](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-4-developer-agent-solutions) (closed 2026-12-02) now has its post. Name That LLM (closes 2027-01-13) does not yet; it is written once its winners publish.

**H. Cross-cutting techniques (6).** [RAG under a notebook budget](/blog/machine-learning/learn-from-kaggle/kaggle-llm-rag-under-a-notebook-budget), [synthetic data as the edge](/blog/machine-learning/learn-from-kaggle/kaggle-llm-synthetic-data-as-the-edge), [fitting big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus), [the test-time compute playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook), [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups) and [LLMs as classifiers](/blog/machine-learning/learn-from-kaggle/kaggle-llm-as-classifier-fine-tuning-recipes). Each pulls one lever across every competition where it mattered.

**I. Capstone (1).** [The playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-playbook): which lever to pull first in a new competition, and the people who kept winning.

**Companion.** [LLM 20 Questions](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions) (20 writeups found, all covered) is a game, so it lives in the Game-Agents series, which has its own orientation post, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

If you are short on time, read the seven Track B posts in order: between them they show four of the five levers winning within about two years. If you have a specific problem, pick the competition whose budget card looks most like your hardware, then the Track H post for the lever you think you need.

## When to reach for this series, and when not to

Reach for it when you face a problem with a hard compute budget, a hidden evaluation set and a metric you did not design, which describes most production LLM work: the levers transfer directly. Read the competition post whose budget card looks most like your hardware, and the Track H post for the lever you think you need.

Do not reach for it to choose a frontier model or to learn what unlimited compute can do. Some winning tricks (a metric token, a leak, a test-fitted vocabulary) are lessons about evaluation design, not recipes, and the series labels them so.

## References

**Competition**

- Knowledge, text and preference: [LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam), [LLM Detect AI Generated Text](https://www.kaggle.com/competitions/llm-detect-ai-generated-text), [LLM Prompt Recovery](https://www.kaggle.com/competitions/llm-prompt-recovery), [LMSYS Chatbot Arena](https://www.kaggle.com/competitions/lmsys-chatbot-arena), [WSDM Cup Multilingual Chatbot Arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena), [PII Detection](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data), [LLMs You Can't Please Them All](https://www.kaggle.com/competitions/llms-you-cant-please-them-all)
- Math and reasoning: [AIMO Progress Prize 1](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize), [AIMO Progress Prize 2](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2), [AIMO Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3), [Eedi](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics), [MAP](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings), [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)
- Abstraction, code and agents: [ARC Prize 2024](https://www.kaggle.com/competitions/arc-prize-2024), [ARC Prize 2025](https://www.kaggle.com/competitions/arc-prize-2025), [ARC Prize 2026 ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2), [ARC Prize 2026 ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3), [ARC Prize 2026 paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track), [Konwinski Prize](https://www.kaggle.com/competitions/konwinski-prize), [Google Code Golf 2025](https://www.kaggle.com/competitions/google-code-golf-2025), [NeuroGolf 2026](https://www.kaggle.com/competitions/neurogolf-2026)
- Generation, search and extraction: [Santa 2024](https://www.kaggle.com/competitions/santa-2024), [Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms), [Jigsaw Agile Community Rules](https://www.kaggle.com/competitions/jigsaw-agile-community-rules), [Make Data Count](https://www.kaggle.com/competitions/make-data-count-finding-data-references), [Deep Past](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)
- Hackathons: [Red-teaming gpt-oss-20b](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming), [Gemma 3n Impact Challenge](https://www.kaggle.com/competitions/google-gemma-3n-hackathon), [MedGemma Impact Challenge](https://www.kaggle.com/competitions/med-gemma-impact-challenge), [Gemma 4 Good](https://www.kaggle.com/competitions/gemma-4-good-hackathon), [OpenAI to Z](https://www.kaggle.com/competitions/openai-to-z-challenge), [Tunix](https://www.kaggle.com/competitions/google-tunix-hackathon), [BigQuery AI](https://www.kaggle.com/competitions/bigquery-ai-hackathon), [Data Assistants with Gemma](https://www.kaggle.com/competitions/data-assistants-with-gemma), [Gemini Long Context](https://www.kaggle.com/competitions/gemini-long-context), [Unlock Global Communication with Gemma](https://www.kaggle.com/competitions/gemma-language-tuning), [Measuring AGI](https://www.kaggle.com/competitions/kaggle-measuring-agi), [Nano Banana](https://www.kaggle.com/competitions/banana), [Gemini 3](https://www.kaggle.com/competitions/gemini-3), [Gen AI Intensive capstone 2025Q1](https://www.kaggle.com/competitions/gen-ai-intensive-course-capstone-2025q1), [Agents Intensive capstone](https://www.kaggle.com/competitions/agents-intensive-capstone-project), [Vibe Coding Agents capstone](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project)
- Ongoing and companion: [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent), [Name That LLM](https://www.kaggle.com/competitions/name-that-llm), [LLM 20 Questions](https://www.kaggle.com/competitions/llm-20-questions)

**Writeups by rank**

- LLM Science Exam, 1st, Team H2O LLM Studio: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422)
- LLM Detect AI Generated Text, 1st: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295)
- LLM Detect AI Generated Text, efficiency track 3rd, Beat TFIDF: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471216)
- LLM Detect AI Generated Text, efficiency track 4th, SuperFei: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471788)
- LLM Prompt Recovery, 1st, Khoi Nguyen: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343)
- LMSYS Chatbot Arena, 1st, BlackPearl: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- WSDM Cup Multilingual Chatbot Arena, 1st, whitefebruary: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902)
- Eedi, 1st, MTH 101: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution)
- Eedi, 2nd, CQYR: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution)
- AIMO Progress Prize 1, 1st, Numina: [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution)
- AIMO Progress Prize 3, 1st, Exalted Joseph: [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/1st-place-solution-for-the-aimo3-competition)
- Konwinski Prize, 1st, Eduardo Rocha de Andrade: [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/eduardo-rocha-de-andrade-1st-place-solution-write-)
- ARC Prize 2024, 1st, the ARChitects: [paper](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf)
- Google Code Golf 2025, 1st, Code Golf International: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/cgi)
- Google Code Golf 2025, 2nd, jailctf merger: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/solution)
- Google Code Golf 2025, 3rd, ox jam!: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/3rd-place-submission-ox-jam)
- Google Code Golf 2025, 4th, FuunAgent (best LLM-driven team): [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/parallel-sampling-rule-based-prompt-generation)
