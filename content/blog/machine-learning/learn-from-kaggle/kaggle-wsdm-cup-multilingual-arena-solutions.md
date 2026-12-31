---
title: "WSDM Cup Multilingual Chatbot Arena: what the top 20 carried over from LMSYS, and what multilinguality changed"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "The LMSYS sequel went binary, multilingual and out-of-time. Eight of the top twenty teams published, almost all ran a distilled Qwen2.5-14B, and 0.008 accuracy separated 1st from 20th. Every published idea, and the few that moved the needle."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "preference-modeling", "knowledge-distillation", "pseudo-labeling", "multilingual", "vllm", "quantization", "chatbot-arena"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 58
---

Six months after the LMSYS Chatbot Arena competition closed, Kaggle ran it again with three changes. The target went binary: ties were removed, so the model only had to say whether response A or response B won. The metric went from log loss to plain accuracy. And the data went multilingual, with a final test set made of Arena battles that did not exist yet when submissions closed. The WSDM Cup 2025 drew 950 teams and produced the most compressed leaderboard in this series: the winner scored 0.716092, second place 0.716047, and the 20th team 0.708127.

That compression is the story. When the previous competition's winners open-source their code and checkpoints, the starting line moves for everyone. What separated teams was not a new idea about preference modelling. It was how much model you could fit into two T4 GPUs, how clean your labels were, and where you spent the last hour of the clock.

> **TL;DR**
> - **Winner:** whitefebruary (Michael Pieler and Max), 0.716092 accuracy, by stacking LMSYS 1st place's distillation recipe on LMSYS 2nd place's padding-free inference engine, with Qwen2.5-14B as the student and five Qwen2.5-72B folds as teachers.
> - **Decisive lever:** model fit. A 14B model distilled from 72B teachers, run fast enough to afford a second pass on the rows it was unsure about. Synthetic multilingual data was the second lever.
> - **The one lesson:** a sequel is won by whoever reuses the last competition's open winners fastest and then fixes their labels. Eight of the nine teams that published trained on soft or pseudo labels.

![The lever strip: of Data, Retrieval, Model fit, Test-time compute and Metric insight, model fit is lit as the decisive lever and data as the secondary one](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-1.webp)

The strip above is the frame this series uses: every competition is decided by one of five levers. Here the lit one is model fit (distil a big judge into a small one, quantise it, run it inside the notebook), with data second because the top two teams both generated tens of thousands of new multilingual battles. This post reads best after [the LMSYS Chatbot Arena solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions); if the notebook format is new to you, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## The task in 60 seconds

Imagine sitting next to someone using Chatbot Arena. They type one prompt, often not in English. Two anonymous chatbots answer side by side, and the person clicks the one they prefer. Your job is to guess which one they clicked, for thousands of battles, without seeing who answered.

Formally: each row has a `prompt`, a `response_a` and a `response_b`; predict `winner`, either `model_a` or `model_b`. Conversations are single turn. Training rows also carry `model_a`, `model_b` (the chatbot names) and `language`; test rows do not.

![The notebook budget drawn to scale: two T4 GPUs with 16 GB each and no internet, a 4.75 hour training-phase limit against a 12 hour forecasting limit, and roughly 10,000 historical test rows against up to 25,000 new ones](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-2.webp)

The budget card above is the constraint every technique answers to. Submissions were Kaggle notebooks with the internet off. In the training phase a notebook had 4.75 hours to score about 10,000 historical battles. After the deadline on 2025-02-03, selected notebooks were re-run once, with a 12 hour limit, on newly collected Arena battles, "at most 25,000 rows". That re-run produced the private leaderboard. Third place budgeted 265 and 690 minutes for the two phases and measured about 70,000 tokens per minute for a 14B model on the two T4s.

Those numbers make the problem concrete. If rows averaged 3,000 tokens, one pass over 25,000 of them would take around 1,070 minutes of prefill alone. Everyone had to truncate, sort, quantise and choose.

![An illustrative training row: a short German prompt, a concise German answer A, a long English answer B, the winner column as target, and the model and language columns marked as training-only](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-3.webp)

The row above is illustrative, not from the dataset. The prompt is German; A answers in German and stops, B answers in English at length. A human who asked in German probably prefers A, and a model that learned "longer wins" from English battles gets it wrong. The bottom strip shows the input format nearly every top team converged on: prompt and both responses concatenated, each truncated from the middle so the opening and ending of every field survive.

The training file had about 48,000 rows. Outside data was fair game, and every serious team used a lot of it: the LMSYS 55k and 33k Arena sets, preference datasets such as UltraFeedback, and open-model response sets posted to the forum. Prizes totalled USD 50,000, from USD 12k for first to USD 8k for fifth.

## The metric: accuracy, and why it compresses everything

LMSYS used log loss over three classes, which rewards calibrated probabilities. WSDM used accuracy over two:

$$
\text{accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\left[\hat{y}_i = y_i\right], \qquad \hat{y}_i = \begin{cases} A & \text{if } p_i(A) \geq 0.5 \\ B & \text{otherwise} \end{cases}
$$

Here $N$ is the number of test rows, $y_i$ the human's choice and $p_i(A)$ the model's probability that A won. Everything the model knows about a row collapses into which side of 0.5 it lands on.

![A toy batch of eight rows scored for accuracy: five correct gives 0.625, and nudging one prediction from 0.51 to 0.49 flips it and lifts accuracy to 0.750](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-4.webp)

In the toy batch above, five of eight rows are right, so accuracy is ${5/8 = 0.625}$. Row 1 at $p(A) = 0.90$ and row 8 at $p(A) = 0.51$ count exactly the same. Nudge row 8 to 0.49 and the prediction flips to B, the truth, and accuracy jumps to ${6/8 = 0.750}$. All of the action lives near 0.5.

The top teams exploited two consequences. Calibration work from LMSYS stopped paying: temperature scaling cannot change a single prediction. And the rows near 0.5 are the only rows where extra compute can change the score. A second model applied to a row scored 0.95 is wasted; applied to a row at 0.52, it is the whole game. Eight of the nine published solutions spend extra compute only where the model is unsure (seven say so in the writeup; fourth place's code shows it).

The flip side is noise. Ranks 1 to 20 span ${0.716092 - 0.708127 \approx 0.008}$ accuracy. If the forecasting set was near its 25,000-row ceiling (its actual size was never confirmed), that is about 200 rows. First and second differ by 0.000045, about one row in 22,000.

## What made it hard

**The notebook, not the cluster.** Training was unconstrained (4th used 40 A100s), but inference had to fit on two T4s. A Qwen2.5-72B judge was the best model anyone trained, and nobody could run it at test time.

**Labels from strangers.** Arena votes are noisy, so some training labels are plain wrong.

**Multilinguality with an English-heavy supply.** The extra labelled data that made LMSYS work is mostly English, so multilingual pairs had to be generated and pseudo-labelled.

**A test set from the future.** The private board came from battles collected after the deadline on a live public Arena, a true out-of-time test that made the public board a weak guide. A forum thread worried that competitors could vote in that Arena; the concern was never resolved in public.

## The top-20 scorecard

The leaderboard API returns `0.000000` for every public score in this competition, so its "public rank" is an artefact of sorting zeros and no rank movement can be computed. The public column below uses only scores teams reported in their own posts.

| Rank | Team | Private (accuracy) | Public, self-reported | Key idea | Source |
|---|---|---|---|---|---|
| 1 | whitefebruary (Michael Pieler, Max) | 0.716092 | n/a | 72B teachers distilled into Qwen2.5-14B; padding-free inference | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902) |
| 2 | zhudong1949 (solo) | 0.716047 | 0.709 | LMSYS checkpoints; 95k pseudo-labels; English then multilingual | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948) |
| 3 | PLaMo 1000000B (RihanPiggy, solo) | 0.714967 | n/a | A/B-token causal LM under vLLM; self-distillation | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584) |
| 4 | HKUST-GZ DSA KiMi Lab (HengweiDAI, solo) | 0.714067 | 0.703 | Per-stage losses; GPTQ 8-bit chosen by CV | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568522) |
| 5 | Just doing (five members) | 0.712627 | 0.706812 | LoRA r=64; hard then soft labels | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856) |
| 6 | Oh Your Mercy Never Fails | 0.712582 | n/a | 560k pairs pseudo-labelled by a 9B | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567600) |
| 7 | Team Turing (Trushant Kalyanpur, Raja Biswas) | 0.712222 | n/a | Cascade 9B, 14B, then 32B or 24B | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589) |
| 8 | sayoulala | 0.712042 | n/a | LMSYS 1st-place author | no writeup |
| 9 | quenn | 0.711817 | n/a | unknown | no writeup |
| 10 | tascj | 0.711817 | n/a | LMSYS 2nd-place author | no writeup |
| 11 | Evalthon | 0.711412 | n/a | unknown | no writeup |
| 12 | monsaraida (solo) | 0.710872 | n/a | QLoRA r=8; snip marker; model-name head | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614) |
| 13 | x-creative | 0.710737 | n/a | unknown | no writeup |
| 14 | Takoi | 0.709432 | n/a | unknown | no writeup |
| 15 | KYRL | 0.709252 | n/a | unknown | no writeup |
| 16 | Tilbur | 0.708802 | n/a | unknown | no writeup |
| 17 | yukichi0403 | 0.708667 | n/a | unknown | no writeup |
| 18 | zxc123cc | 0.708442 | n/a | unknown | no writeup |
| 19 | Shaomu & Shiyi | 0.708172 | n/a | unknown | no writeup |
| 20 | RankMe | 0.708127 | n/a | unknown | no writeup |

Eight of twenty teams published: ranks 1 to 7 and 12 (7th's post is on the forum though the API lists no link). Ranks 9 and 10 share a displayed score; gold went to the top 11. Searching the whole board, the writeups tab and all 123 forum topics turned up one more: **34th place, nkcs (0.705157)**. That makes **9 writeups found, all covered** in this post: seven from the top 10 in depth, 12th and 34th in a shorter section, and ranks 8 to 10 marked "no writeup".

## The landscape

![Technique matrix for the nine teams with writeups, with a recounted N of 9 per technique](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-9.webp)

The matrix above is the most useful single picture of this competition. Counts are out of the nine teams that published; a "?" cell means the writeup does not say, and it is not counted as a yes. The matrix is built from the writeups alone. Reading released code changes one cell: fourth place's public notebook does run a gated second pass, so the "extra compute on uncertain" count is eight of nine, not seven.

**Table stakes:**

- **Qwen2.5-14B-Instruct as the main model.** Six writeups name it (1st, 3rd, 5th, 6th, 7th, 12th); 4th says only "a 14B model", though its dataset class is named `qWenSFTDataset`. Second place kept the LMSYS-trained Gemma-2-9B and ArmoRM-Llama3-8B it started from. Gemma-2-9B, the LMSYS workhorse, survives in four finals (2nd, 6th, 7th, 34th), and in 6th only as a helper. *Why here:* 14B is the largest model that runs in fp16 or 8-bit on two 16 GB T4s with time left for a second pass, and Qwen2.5 is stronger than Gemma-2 outside English. *Assessment:* a budget decision, not an insight; seventh place's table shows 9B and 14B within 0.003 of each other on validation, so the choice matters less than what the model is trained on. Second place finished 0.000045 behind the winner with Gemma and Llama.
- **LMSYS data as extra labels:** nine of nine; 2nd inherited it through its checkpoints. *Why here:* the same Arena, the same voters, 55k more votes; it is the closest thing to more competition data. *Assessment:* free and decisive, worth +0.0026 in fifth place's ladder; the one technique no team could skip.
- **Soft or pseudo labels:** eight of nine; only 12th stayed on hard labels. *Why here:* one crowd vote per battle is a noisy label, and accuracy rewards getting the majority side of each battle, which a soft label estimates better than a single vote. *Assessment:* the real lever of the competition. Third place's self-distillation and sixth place's 0.693 from pseudo-labels alone both say most of the gain comes from relabelling, and it transfers to any crowd-labelled dataset.
- **Both A/B orders in training**, often in the same batch or gradient step. *Why here:* LLM judges favour a position, and a model that sees both orders of the same battle together cannot learn that bias as a shortcut. Twelfth place found the swap helped only when both orders shared a batch. *Assessment:* cheap (it doubles the data, not the model) and worth +0.0029 to +0.0074 in fifth place's ladder; standard practice for any pairwise model.
- **Extra compute on uncertain rows only:** eight of nine (seven by writeup, plus 4th from its code). *Why here:* accuracy only changes when a prediction crosses 0.5, so a second opinion on a row at 0.9 is wasted time on a fixed clock. *Assessment:* the toy in the winner's section shows a 33% gate recovering the full gain of swapping every row; it is how 1st, 2nd, 3rd, 4th, 6th, 7th, 12th and 34th all spent their spare hours, and it is the same idea as routing in a production model cascade.

**What separated the top 3.** Two things appear only at the very top: an engineered inference path (tascj's padding-free kernels for 1st and 2nd, vLLM for 3rd's causal LM) that bought room for a 14B model plus a second pass, and deliberate label cleaning (1st hand-corrected some teacher-human disagreements; 3rd distilled soft labels). Yet 1st to 6th spans only 0.0035.

**Where the writeups contradict each other:**

| Question | Yes | No |
|---|---|---|
| Swapped-order TTA used? | 1st, 3rd, 4th (in code), 12th (on uncertain rows); KYRL's lhwcv | 6th: "no measurable impact" |
| 70B distillation worth it? | 1st, 4th; 6th for Gemma | 6th for Qwen2.5-14B; 3rd (reports self-distillation matched); 5th used only its own stage-1 soft labels |
| A second epoch? | 4th, CV up | 5th, LB down |
| Longer context? | 3rd used about 6,144 input tokens | 5th: 8,192 hurt LB; 6th: nothing past 2,500 |
| Chain of thought? | 5th +0.003, not shipped; 3rd +0.001 to 0.002 with timeouts | 1st, 6th |
| Merging? | 1st: linear merge of full fine-tunes | 6th: LoRA merge degraded badly |

With a spread this small, a +0.002 on one team's CV and a -0.003 on another's public board are both inside the noise of a 10,000-row public set.

## The winning solution, explained

The intuition: in LMSYS, sayoulala won by distilling giant teachers into a small student, and tascj placed second with an inference engine fast enough to run big models in time. Whitefebruary (Michael Pieler and Max) took both, swapped in a stronger and more multilingual base, Qwen2.5-14B-Instruct, and added what LMSYS did not need: multilingual training data that looked like the test. Their writeup is short, about 700 words, and reports no stage-by-stage CV or leaderboard numbers. This section therefore takes hyperparameters from their public training repository and says plainly where a number is missing.

![First place's pipeline: preference pretraining, five 72B teacher folds on 80k cleaned rows, distillation into Qwen2.5-14B with extra soft-labelled data sets drawn to scale, a linear merge, and a two-pass inference with the second pass on the 33% most uncertain rows](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-6.webp)

The pipeline above has three training stages and two inference passes.

Beyond the writeup, two artefacts are public: the [training repository](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/README.md) (MIT licence) and the [inference notebook](https://www.kaggle.com/code/orangeaugust/lmsys2?scriptVersionId=220505454). The repository holds data preparation, training, labelling and merging, but no inference code. I read both without running them. Neither publishes an ablation table or GPU hours, so what follows is configuration and mechanism, not measured gains.

**Stage 1, preference pretraining.** Student (Qwen2.5-14B-Instruct) and teacher (Qwen2.5-72B-Instruct) first train on `mlabonne/orpo-dpo-mix-40k` (40k) and `opencsg/UltraFeedback-chinese` (50k) with a two-class `ForSequenceClassification` head according to the writeup. The repository as published defaults to `arch="lm"` in [run.sh](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/run.sh#L19), and its stage-1 commands do not override it, so the released pretraining reads the " A" and " B" logits of a causal LM instead; which one produced the winning weights cannot be checked. Training is full-parameter under DeepSpeed ZeRO-3: 50 warm-up steps, linear decay to 10% of a peak learning rate of 4e-6, and gradient clipping raised to 64, a setting borrowed from LMSYS 2nd and 3rd place. The repo's launch lines use 8,192 tokens for the student and 6,144 for the teacher. Fields are truncated proportionally from the middle, and both A/B orders sit in the same gradient step, so the model sees "A beats B" and "B beats A" for the same battle at once and cannot cheaply learn to favour a position.

Why preference data first: the two Arena sets come to 80k rows after cleaning, and a 72B model fine-tuned from a chat checkpoint on 80k noisy votes mostly learns the noise. Pretraining on 90k curated preference pairs gives both models a generic sense of "which answer is better" before they see Arena taste, and the Chinese UltraFeedback set is the first multilingual move.

**Stage 2, the teachers.** Five folds of Qwen2.5-72B train on the Arena 55k set (57k rows) plus the 48k competition rows, about 80k after dropping ties, multi-turn conversations and duplicate prompts or responses. The teacher input adds the **model names** before each response, and the teacher head is two layers deep (`arch=class-2layers` in the repo) where the student keeps one linear layer. A teacher that knows it is judging a 405B model against a 7B model has a strong prior on who wins. The names exist in train only, so the student cannot read them at test time, but it learns from soft labels shaped by them. This is the LMSYS 1st-place pattern: put privileged information into the teacher, never into the student.

**Stage 3, cleaning, then distillation.** Each teacher labels its held-out fold, averaging both A/B orders, so every one of the 80k rows gets an out-of-fold soft label. Then comes the step no other top team took: the team **manually reviewed the rows where the teachers disagreed most with the human label and corrected the mislabelled pairs**. The writeup does not say how many rows they read or how many they changed, but the repository does list the changes. [prepare_teacher_data.py](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/stage2/prepare_teacher_data.py#L86-L217) carries a hard-coded dictionary under the comment "these samples were found to be mislabeled with 100% confidence": 121 distinct row ids (125 entries, a few repeated). Against about 80,000 rows that is 0.15%. The corrections are applied by id before the five-fold split, so the validation folds are corrected too.

![The winner's 121 hand-corrected ids drawn against an 80,000-row set: a little over one cell in eight hundred](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-22.webp)

The figure above puts that to scale. It is a much smaller intervention than the idea suggests: the team changed only the rows they were certain about.

![Reviewing the rows where the teacher and the human disagree: in a simulated 80,000-row set with 3% clerical mislabels, the top 1% by disagreement is 33.4% mislabels against a 3.0% base rate](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-18.webp)

The figure above shows why that review pays. A crowd vote is one noisy draw of what a typical voter prefers, plus clerical errors such as a misclick. A teacher trained on the other 64k rows predicts the typical voter. When it says 0.97 for A and the vote says B, either a close call went the unlikely way or the vote is wrong. In the simulation below, with 3% of votes flipped by mistake, the top 1% of rows by disagreement is a third mislabels, eleven times the base rate. In the simulation, reading 800 rows by hand would fix a few hundred labels that GPU training would otherwise learn as truth. The simulation is mine; the team's published list has 121 corrections, and nobody measured what they were worth.

Next they soft-labelled about 230k further rows with all five teachers averaged: the Arena sets again, this time with ties and the first turns of multi-turn conversations (106k); `lmsys/chatbot_arena_conversations` (33k); PPE-Human-Preference-V1 (16k, kept although they suspected it correlated with the leaderboard, "fearing others would"); the Llama-3-70b and gpt-4o-mini battle sets (1k each); nbroad's open-model sets (25k); and their own 50k synthetic set.

That synthetic set is where multilinguality enters. Prompts from lmsys-chat-1m were scored for complexity the way Arena-Hard does it and kept only at 3 or above, while matching the competition's language mix (50% non-English) and its spread across the eight MT-Bench categories. Responses were sampled uniformly from Llama-3.1-405B-Instruct-FP8, Llama-3.3-70B, Qwen2.5-72B and Athene-V2-Chat under vLLM. Four strong models answering hard prompts produce close battles, the kind the test is full of and that a 1B-versus-72B pair never teaches.

![Temperature 0.25 sharpens the teacher: logits 0.40 and -0.10 give p(A) 0.622 at T=1 and 0.881 at T=0.25, and the distillation loss is 0.095, 0.352 and 1.098 for a student that agrees, is unsure, or opposes](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-20.webp)

**The loss.** The repo's training script makes "CE + KL + cosine" precise: total = (0.5 x CE + KL + cosine) / 2.5. CE uses the human label where one exists and the teacher's argmax otherwise; KL and cosine compare student and teacher probabilities after dividing both sets of logits by a temperature T = 0.25. A temperature below 1 sharpens, as the figure shows: a teacher at 0.622 for A becomes 0.881. The soft label still says "this is close", but the student is pulled harder toward the teacher's side than plain probability matching would pull it, and four fifths of the weight sits on the two teacher terms. The students train at learning rate 2e-6 with 4,096 tokens. The final model is an equal-weight average of two full-parameter students, one trained on everything and one without the synthetic set and nbroad's sets.

The released line is short enough to quote ([train.py](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/train.py#L352-L356)):

```python
                loss_ce = nn.CrossEntropyLoss()(logits, torch.tensor(batch["labels"]).to(model.device))
                loss_div = divloss_fn(F.log_softmax(logits / T, dim=1), F.softmax(logit_targets / T, dim=1))
                loss_cos = cosloss_fn(F.softmax(logits / T, dim=1), F.softmax(logit_targets / T, dim=1), torch.ones(logits.shape[0]).to(model.device))

                loss = (mix_factor * loss_ce + loss_div + loss_cos) / (mix_factor + 2.0)
```

Line by line: the first is ordinary cross-entropy on the hard label. The second is the KL term between student and teacher at temperature `T`, without the usual $T^2$ rescaling, so at $T = 0.25$ its gradient scale is set by the temperature alone. The third compares the two tempered probability vectors by cosine. The last is the weighted mean with `mix_factor` = 0.5.

Two other details in the code are worth copying. [Middle truncation](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/format.py#L111-L135) keeps any field shorter than a third of the budget whole and splits the remainder between the longer ones in proportion, so a short prompt is never cut to make room for a long answer. And the final students are launched with `use_all=true` at 4,096 tokens ([stage 3 notes](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/stage3/README.md)): no rows are held out, so the submitted pair has no clean validation score.

One caveat about reproduction. As published, [collect_labels.py](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/stage3/collect_labels.py#L13-L127) never calls its five-teacher averaging helper, loads the same list of paths for several datasets, and leaves the old rows as five concatenated per-teacher copies that the next script deduplicates by keeping the first. These look like release clean-up slips and say nothing reliable about the run that won, but someone rerunning the repository would not get the labels the writeup describes.

**Inference.** tascj's padding-free sequence concatenation, ported to Qwen2.5, spends no compute on pad tokens.

![Padding versus packing: four rows of 620, 1,480, 3,900 and 2,210 tokens padded to 3,900 fill 15,600 slots with 47% waste; packed end to end they fill 8,210 slots](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-19.webp)

Arena rows vary wildly in length, so this matters: in the four-row batch above, padding wastes 47% of the slots. The [notebook](https://www.kaggle.com/code/orangeaugust/lmsys2?scriptVersionId=220505454) shows the serving settings: `max_length` 3,072 in both passes (below the 4,096 the students trained at), fp16, the layers of one model split across the two T4s as a pipeline, and unpadded packing with up to 8,192 tokens per micro-batch. A vLLM branch is still in the code but not selected. Pass 1 runs the merged model on every row. Pass 2 runs the full-data model on the A/B-swapped input for the 33% of rows where pass 1 was least certain, and averages the two with equal weight; "least certain" is the smallest `max(p) - 0.5`. The toy below runs all three mechanisms on simulated data with numpy only; it is illustrative, not the team's code (theirs is linked in References):

```python
# Illustrative toy of 1st place's three mechanisms. Simulated data, not the team's code.
import numpy as np
rng = np.random.default_rng(0)
sig = lambda z: 1 / (1 + np.exp(-z))
logit = lambda p: np.log(p / (1 - p))

# 1) The distillation loss from their train.py: (0.5*CE + KL + cosine) / 2.5 at T = 0.25
def soft(z, T):
    e = np.exp((z - z.max()) / T); return e / e.sum()
def distill_loss(student_z, teacher_z, hard, T=0.25, mix=0.5):
    ce = -np.log(soft(student_z, 1.0)[hard])
    ps, pt = soft(student_z, T), soft(teacher_z, T)
    kl = np.sum(pt * (np.log(pt) - np.log(ps)))
    cos = 1 - ps @ pt / (np.linalg.norm(ps) * np.linalg.norm(pt))
    return (mix * ce + kl + cos) / (mix + 2.0), ce, kl, cos
teacher = np.array([0.40, -0.10])            # averaged teacher logits for (A, B)
print("teacher p(A) at T=1: %.3f, at T=0.25: %.3f" % (soft(teacher, 1)[0], soft(teacher, 0.25)[0]))
for name, s in [("agrees ", np.array([0.30, -0.20])), ("unsure ", np.array([0.0, 0.0])), ("opposes", np.array([-0.30, 0.20]))]:
    tot, ce, kl, cos = distill_loss(s, teacher, hard=0)
    print(f"student {name} p(A)={soft(s,1)[0]:.3f}  CE={ce:.3f} KL={kl:.3f} cos={cos:.3f}  total={tot:.3f}")

# 2) Reviewing rows where an out-of-fold teacher disagrees most with the human vote
n = 80_000                                   # the size of their cleaned teacher set
q = sig(rng.normal(0, 1.6, n))               # how much a typical voter prefers A
vote = (rng.random(n) < q).astype(int)       # one human vote per battle
bad = rng.random(n) < 0.03                   # 3% clerical mislabels, flipped
vote[bad] = 1 - vote[bad]
teacher_p = sig(logit(q) + rng.normal(0, 0.6, n))
disagree = np.abs(teacher_p - vote)
for frac in (0.01, 0.03):
    k = int(n * frac); top = np.argsort(-disagree)[:k]
    print(f"review top {frac:.0%} ({k} rows): {bad[top].mean():.1%} are mislabels (base rate {bad.mean():.1%})")

# 3) Uncertainty-gated swap pass on 33% of rows
m = 25_000
q = sig(rng.normal(0, 1.6, m)); truth = (rng.random(m) < q).astype(int)
bias = 0.15                                  # the model slightly prefers whichever answer is shown first
p1 = sig(logit(q) + bias + rng.normal(0, 0.5, m))      # normal order
p2 = sig(logit(q) - bias + rng.normal(0, 0.5, m))      # swapped order, mapped back to p(A)
acc = lambda p: ((p >= 0.5).astype(int) == truth).mean()
unsure = np.argsort(np.abs(p1 - 0.5))[: int(m * 0.33)]
gated = p1.copy(); gated[unsure] = (p1[unsure] + p2[unsure]) / 2
full = (p1 + p2) / 2
print(f"one pass: {acc(p1):.4f}  swap on 33%: {acc(gated):.4f} (1.33x cost)  swap on all: {acc(full):.4f} (2x cost)")
changed = (gated >= 0.5) != (p1 >= 0.5)
print(f"rows whose answer the gated pass flipped: {changed.sum()}, all inside the 33% slice: {np.isin(np.where(changed)[0], unsure).all()}")

# 4) Padding versus packing for one batch of four rows
lens = np.array([620, 1480, 3900, 2210])
print(f"padded: {len(lens) * lens.max()} token slots, {lens.sum()} real, waste {1 - lens.sum() / (len(lens) * lens.max()):.0%}; packed: {lens.sum()} slots, waste 0%")
```

Run with `python3 -I winner_toy.py`:

```console
teacher p(A) at T=1: 0.622, at T=0.25: 0.881
student agrees  p(A)=0.622  CE=0.474 KL=0.000 cos=0.000  total=0.095
student unsure  p(A)=0.500  CE=0.693 KL=0.328 cos=0.204  total=0.352
student opposes p(A)=0.378  CE=0.974 KL=1.523 cos=0.734  total=1.098
review top 1% (800 rows): 33.4% are mislabels (base rate 3.0%)
review top 3% (2400 rows): 23.1% are mislabels (base rate 3.0%)
one pass: 0.7328  swap on 33%: 0.7412 (1.33x cost)  swap on all: 0.7411 (2x cost)
rows whose answer the gated pass flipped: 1729, all inside the 33% slice: True
padded: 15600 token slots, 8210 real, waste 47%; packed: 8210 slots, waste 0%
```

Three things to read off it. The loss punishes a student that opposes the teacher more than eleven times as hard as one that agrees (1.098 against 0.095), while the CE term alone only doubles (0.974 against 0.474): the teacher terms do the steering. Disagreement ranking concentrates errors, and the concentration fades as the review widens (33.4% in the top 1%, 23.1% in the top 3%), so the first few hundred rows are the ones worth a human's time. And the gate on the most uncertain third recovers the whole gain of swapping every row (0.7412 against 0.7411) for two thirds of the cost, because a swap can only flip rows that were near 0.5 to begin with. These are simulated numbers; the team did not publish the gain of its own second pass.

**Compute.** The repo lists 8 H100s as the requirement and used 32 (four nodes) to speed up the 72B teacher runs; total GPU hours are not reported. Nor is the notebook's runtime, but it fitted a 14B full-weight model in fp16 on two T4s inside 4.75 hours (12 in the forecasting phase), with a third of the rows scored twice.

**What did not work.** A separate critique model, trained on 20k GPT-4o critiques filtered for agreement with human votes, meant to give the teachers chain-of-thought: soft labels made with critiques were "repeatedly worse". Qwen2.5-72B with AWQ under vLLM for pass 2: only 5% of rows fitted in time, and the leaderboard looked "significantly worse". Layer pruning gemma-2-27b or Qwen2.5-14B by activation similarity, to fit a bigger model: the same as or worse than plain gemma-2-9b. A penalty forcing the embeddings of the two orders to match, which would have made pass 2 unnecessary: not adopted. The pattern: every attempt to buy more model at test time lost to a smaller model with better labels.

**Why it beat rank 2, honestly.** It barely did. 0.716092 against 0.716047 is a gap of 0.000045, about one battle in 22,000, so one or two rows on a 25,000-row test. No writeup measures what caused a gap that small, and a reseeded run of either pipeline would move more than that. What can be said is that the top two reached the same place by different routes. Whitefebruary paid for label quality: 72B teachers with privileged model names, a human pass over disagreements, hard synthetic battles. Zhudong1949 paid for distribution match: inherited LMSYS judges, 74k generated pairs leaning non-English, and a curriculum that ended on the test's language mix. Both beat third place by about 0.0011, roughly 28 rows, and that margin is the one worth explaining: both of them shipped labels cleaner than the crowd's.

**Assessment.** My reading is that most of the gain sits in Stage 3, the labels, though no ablation isolates it. Third place's finding that self-distillation matched 72B distillation (below) says soft labels carry most of the effect by themselves; the 72B teachers add privileged information on top, worth something but not measured here. The manual review is the cheapest transferable idea in the post: no GPU, on the order of a hundred certain corrections, and it applies to any dataset labelled by crowds or by click logs. The 72B teachers are the least transferable: 32 H100s for a fraction of a point, out of reach for most teams and most production budgets. The padding-free engine is pure engineering that makes everything else fit; reusable, but tied to the architecture it is ported to. Including PPE is a competition hedge, not a technique. Compared with second place's route, this one is costlier and more general: second place's curriculum needs a previous winner's checkpoints to start from, this recipe needs only GPUs. The released corrections are 0.15% of rows, so treat the review as hygiene rather than the source of the margin. For real work, the recipe to copy is a teacher with privileged features, out-of-fold soft labels, a human review of the top disagreements, synthetic data matched to the production prompt mix, one student, and a gated second pass.

## 2nd and 3rd place in depth

### 2nd: zhudong1949, the multilingual curriculum

The solo second place missed first by 0.000045 by a different route. He started from **tascj's LMSYS-trained gemma2-9b and ArmoRM-Llama3-8B checkpoints**, swapped their three-class heads for two-class ones, and kept tascj's full fine-tuning framework with proportional middle truncation.

His first submission soft-labelled nbroad's v1 and v2 open-model sets (21k; v3 was too close in quality to label reliably) and ensembled gemma on the normal order with llama on the swapped order at 3.3:1 by the writeup (the released [notebook and labelling script](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/prepare_pseudo_label_vllm_74k.py#L17) use 3.2:1): 0.709 public, 0.708 private.

The winning submission added 74k pairs he generated. He split deduplicated lmsys-chat-1m prompts into English (424k) and other languages (103k), then sampled three batches that leaned further away from English each time.

![Second place's three generated batches to scale: non-English share 70%, 78%, 95%, then English-first, multilingual-last epochs](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-10.webp)

The bars above are the batches: 7k non-English plus 3k English, then 21k plus 6k, then 36k plus 2k, a non-English share of 70%, 78% and 95%. He drew on a pool of 13 models under vLLM, giving each prompt two of them picked at random ([sampling script](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/sample_prompt_vllm_v1.py#L33)), from Llama-3.2-1B up to Qwen2.5-72B and Llama-3.3-70B, including DeepSeek-R1-Distill-Qwen with think sections removed. That spread of model sizes is deliberate: a battle between a 1B and a 72B answer teaches "obvious winner", a battle between two 70B answers teaches the subtle cases. He pseudo-labelled with his submission-1 pair (gemma on the normal order, llama on the swapped order) and dropped rows whose two probabilities were within 0.03, the pairs his own judge could not separate.

Then a curriculum. He re-pretrained the LMSYS checkpoints on the 95k pseudo-labelled rows (starting again from the LMSYS weights "to avoid pseudo-label noise", rather than continuing from submission 1), then fine-tuned on the full WSDM data for two epochs: **epoch 1 on an English subset (90% of the English rows), epoch 2 on a multilingual subset (the other 10% of English plus every other language)**. The last thing the model saw was the multilingual mix, which is the test's mix. At inference llama re-scores only rows where $|p_a - p_b| \lt 0.8$, combined 2.5:1 (gemma to llama). Public 0.709, private 0.716: the public board could not tell his two submissions apart, and the future test could.

**What the repository adds.** The [code](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/readme.md) (Apache-2.0) states the hardware, four A100 80GB cards, and the settings the writeup leaves out. Gemma trains full-parameter at 2.5e-6 with 10% warm-up and a linear decay to 0.001 of the peak, 4,096 tokens, soft-label cross-entropy, and a two-layer MLP head in place of one linear layer ([config](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/configs/stage3/m0_lmsys_mid2_final_step.py#L36)). The first-round labels averaged three teachers, gemma-2-9b, gemma-2-27b and llama3-8b, and dropped rows with $|p_a - p_b|$ of 0.02 or less ([script](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/prepare_pseudo_label_hf_21k.py#L11-L25)). The curriculum is a few lines in [main_step.py](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/main_step.py#L193-L198):

```python
    for curr_epoch in range(max_epochs):
        model.train()
        if curr_epoch == 0:
            _train_loader = train_loader
        else:
            _train_loader = train_loader2
```

The loop swaps the data loader after the first epoch. One learning-rate schedule spans both epochs ([same file](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/main_step.py#L175-L181)), so the multilingual epoch runs entirely on the decaying half: the model sees the test-like mix last and with small steps. The final split is 25,211 English rows, 90% in epoch 1 and the rest with all other languages in epoch 2. One overlap the writeup does not mention: the third generated batch reuses the first 7,000 non-English prompts of the first ([v3 script](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/sample_prompt_vllm_v3.py#L11-L12)), so the distinct non-English prompts are about 57,000, not 64,000.

Why it worked here: he never trained a 72B teacher, yet he got the teacher's effect by inheriting LMSYS-trained judges and feeding them data shaped like the new test. What it bought, by his own numbers: 0.008 private between submission 1 and submission 2, whose changes include the 74k generated multilingual pairs, the re-pretraining, the curriculum, final training on all of the WSDM data instead of four folds of five, and the ensemble weight. Dropped along the way: Qwen2.5-72B distillation (only one fine-tuning cycle fitted his GPUs), Skywork reward models as labellers or backbones, Skywork 80K data, Bradley-Terry loss and multi-loss weighting.

**Assessment.** The 0.008 private gain is the largest single measured jump any top team reported, but it bundles at least five changes, and he published no ablation that splits them. My reading is that the data carries most of it: the curriculum only reorders rows the model already sees, while the 74k pairs add battles in the languages the test is heavy in. The 0.03 drop threshold is a cheap, sensible filter: a pair his own judge calls 0.51 against 0.49 teaches nothing but noise. Cost against payoff is the best on the board. Generating 74k pairs with 13 open models under vLLM and fully fine-tuning two 8 to 9B models (plus one gemma-2-27b teacher for the first round of labels) is a fraction of first place's 32-H100 teacher runs, for the same score to four decimals. The fragility is the selection: the public board scored both submissions 0.709, so he picked submission 2 on reasoning, not evidence, and a less principled competitor could have picked the other. Against first place's synthetic set the contrast is instructive: first used four strong models on hard prompts to make close battles, second used thirteen models from 1B to 72B to cover the whole range of quality gaps. Both worked. What transfers to real work is the warm start (begin from the strongest public checkpoint for your domain, not from a base model) and the curriculum's last step, ending training on data distributed like production.

### 3rd: PLaMo 1000000B, the causal-LM reformulation

Third place made the most consequential engineering choice of the competition. Instead of a classification head he trained a **causal language model** and read the logits of exactly two tokens, "A" and "B", borrowing the pattern from Eedi's first-place reranker. The point was serving: a causal LM runs under vLLM with paged attention, continuous batching and prefix caching, which a custom classification head does not get for free (the [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive) covers those).

![An A/B-token causal LM: of the whole vocabulary's logits at the last position, only A and B are read and softmaxed into p(A)](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-11.webp)

The picture above is the whole trick, and four of the nine writeups (3rd, 4th, 5th, and 7th's Gemma members) used it. The model is asked a question in plain language and answers with one token. Of the roughly 150k logits at the last position, only two matter; a softmax over just those two is $p(A)$. Training is ordinary language modelling restricted to that one position: his custom `SFTTrainer.compute_loss` takes the A and B logits and applies cross-entropy (or a distillation loss) to them alone.

The template asks which response is best, answer with the letter only, and includes a `<Language>` field filled by fastText language ID. Prompt, A and B are each capped at 2,048 tokens, so the input tops out near 6,144. The final pair was Qwen2.5-14B-Instruct, post-pretrained on UltraFeedback-binarized plus data collected by tascj's LMSYS team, and Phi-4 without post-pretraining, each trained on the LMSYS 55k and 33k sets plus WSDM.

![Third place's fold-0 CV: the 1.4e-4 learning-rate collapse to 0.508, and distillation lifting Qwen2.5-14B to 0.7135 and 0.7169](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-12.webp)

His CV table, drawn above, holds two lessons. First, the learning-rate cliff is sharp: Qwen2.5-14B at 1e-4 scored 0.7051 on fold 0, and at 1.4e-4 the loss spiked and accuracy collapsed to 0.508, a coin flip. Second, the distillation gain is about labels, not teacher size. Distillation from Qwen2.5-72B and Athene-V2-Chat at temperature 5 with soft-loss weight 0.9 reached 0.7135, more teachers 0.7169. Then the surprise: he reports that **self-distillation from the 14B's own logits matched 72B distillation**. He gives no number for it, and the released configs distil from the large teachers, not from the 14B. In his words, "maybe it is the effect of label cleaning brought by soft logit that really matters." KL alone was enough; adding a cosine term gave no clear gain.

![Third place's clock over length-sorted rows: Qwen2.5-14B on all, swap pass on 25%, Phi-4 on the shortest 60% with length-based weights](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-13.webp)

He quantised with auto-round (sequence length 6,144, 512 calibration samples, 3,000 iterations) and planned the clock like a scheduler, as the lanes above show. Rows are sorted by length. Qwen-14B scores everything; a swap pass covers 25% of rows, helped by vLLM's prefix cache (about 70k to 74k tokens per minute on the two T4s). The rest of the 265 or 690 minutes goes to Phi-4, which got through about 60% of the rows in the training phase, shortest first. Its ensemble weight follows the prompt-length quantile: 0.5 up to the median, 0.15 from the median to the third quartile, and a planned 0.1 above that which never ran, because Phi-4 never reached those rows. His LB probes showed Phi-4 good on short prompts and bad on long ones, so the clock and the weighting agree.

Why it worked here: the reformulation turned a serving problem into one vLLM already solves, and the freed time bought a second model and a swap pass. What it bought: 0.714967, third, as a solo entrant without a 72B model at test time. He chose his final submission by leaderboard score, and because that score was unstable he trained the same model with different seeds and linearly merged the weights, a robustness choice for a test nobody could see. He gave up one idea: a Qwen2.5-3B model writing a chain of thought about the user's task, worth +0.001 to 0.002 but timing out.

**Assessment.** The reformulation carries no accuracy by itself: a two-class head and two token logits express the same function. Its value is throughput, and throughput bought the swap pass and Phi-4, which together are most of what separates this solo entry from the 4th-to-7th cluster. The self-distillation result is the most important experiment published in this competition, because it moves the credit for distillation from the teacher's size to the soft labels' smoothing, and it costs one extra inference pass over your own training set instead of a 72B training run. The fragile parts are two. The learning-rate window is narrow (1e-4 fine, 1.4e-4 a coin flip), so anyone reproducing this should sweep downward first. And the Phi-4 length weights were tuned on leaderboard probes, which is exactly the kind of choice a future-collected test can punish; it held here. Compared with first place, he matched the student (Qwen2.5-14B), replaced the 72B teachers with self-distillation and a second model family, and finished 0.0011 behind. For real work this is the most transferable architecture on the board: an LLM judge that answers with one constrained token on a standard serving stack is how many production evaluators already run.

## 4th to 7th place in depth

#### What third place's repository and tables show

The [repository](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/model.py#L16-L30) (Apache-2.0) settles how small the training footprint was. Students and teachers alike are trained as 4-bit NF4 QLoRA with LoRA r = 64 and alpha 32 on all seven linear module types, 8-bit paged AdamW, one epoch, batch 2 with 4 accumulation steps ([14B config](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/config/d002-qwen25-14b-listwise-choice-loss.yaml)). The released 14B and Phi-4 recipe distils from two teachers at temperature 5 with weight 0.45 each, leaving 0.1 on the hard label; the DeepSeek-R1 variant uses five teachers. The teacher logits come from teachers trained on all the data and applied to that same data ([operation notes](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/operation/README.md)), so unlike the winner's labels they are in-sample. The core of it is in [trainer.py](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/trainer.py#L70-L86):

```python
    def calc_soft_loss(self, inputs, outputs, name, logits_target):
        unique_ids = inputs["unique_id"].cpu()
        shuffles = inputs['shuffle'].cpu()
        ids = [self.idx_to_id[unique_id.item()] for unique_id in unique_ids]
        teacher_logits_all, teacher_logits_tta_all, temperature, distill_weight = self.teacher_logits_dict[name]
        teacher_logits = []
        for id_str, shuffle in zip(ids, shuffles):
            if not shuffle:
                teacher_logit = teacher_logits_all[id_str]
            else:
                teacher_logit = teacher_logits_tta_all[id_str]
            teacher_logits.append(teacher_logit)
        teacher_logits = torch.stack(teacher_logits, dim=0)
        teacher_logits = teacher_logits.to(outputs.logits.device)

        soft_loss = self.distill_loss(F.log_softmax(logits_target / temperature, dim=-1), F.softmax(teacher_logits / temperature, dim=-1)) * (temperature ** 2)
        return soft_loss, distill_weight
```

The first lines look each row up by id in a precomputed table of teacher logits. The `shuffle` branch is the important part: when the student sees A and B swapped, it is matched against the teacher's prediction for the swapped order, not against a mirrored copy of the normal one. The last line is the KL term with the $T^2$ factor that the winner's code omits.

His [writeup and comments](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584) give the full distillation ladder on fold 0, trained on WSDM data only:

| Teachers and (temperature, soft weight) | Fold-0 CV |
| --- | --- |
| no distillation | 0.7051 |
| (1, 0.5) | 0.7062 |
| (3, 0.5) | 0.7076 |
| (10, 0.5) | 0.7082 |
| (5, 0.5) | 0.7103 |
| (5, 0.7) | 0.7121 |
| (5, 0.9) | 0.7135 |
| more teachers, two runs | 0.7169, 0.7165 |

![Third place's distillation ladder on fold 0: CV rises with soft-loss weight and again with more teachers](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-24.webp)

The chart above shows a steady climb: temperature matters a little, weight on the teacher matters more, and extra teachers add about 0.003. **Assessment:** the direction is consistent across six settings, which is more convincing than any single step. Each step is one fold of about 9,700 rows, so a gap of 0.001 is about ten rows.

The learning-rate cliff is also narrower in scope than it looks. Phi-4 did not collapse at 1.4e-4; that was its best run (0.7016). Below the cliff, Qwen2.5-14B moved between 0.7000 and 0.7059 across five rates with no trend.

He also published a quantisation ablation, run on a 3B model with 8-bit AutoRound ([quantize.py](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/quantize.py#L42-L65)):

![Third place's quantisation settings as dots, with the final setting run four times spread over 0.0047](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-23.webp)

Unquantised scored 0.6811. The settings tried ranged from 0.6747 (2,048 tokens, 256 samples, 500 iterations) upward, and the final setting, run four times, gave 0.6765 to 0.6812. **Assessment:** longer calibration sequences and more iterations seem to help, but the same setting varies by 0.0047 between runs, so most neighbouring rows of that table cannot be told apart. It is the best direct measurement of noise any team published here, and a reason to repeat a quantisation run before believing it.

Serving, from [run_inference.py](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/run_inference.py#L21-L27), is fp16 or 8-bit under vLLM with a 6,656-token model length and prefix caching. A logits processor adds 100 to the two letter tokens so that both always appear in the top two:

```python
class DigitLogitsProcessor(LogitsProcessor):
    def __init__(self, keep):
        self.allowed_ids = keep
        
    def __call__(self, input_ids, scores):
        scores[self.allowed_ids] += 100
```

The same bias on both ids leaves their difference, and so the two-way softmax, unchanged. Two more things from the repository qualify the writeup's robustness step: the [merge file](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/merge/linear.yml) averages six 14B checkpoints with unequal weights that differ by data variant as well as seed, and a [second one](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/merge/gradient-slerp.yml) interpolates the distilled model with the base model. It does not say which was submitted.

### 4th: HKUST-GZ DSA KiMi Lab, a loss for each stage

**What.** HengweiDAI, solo, 0.714067, built on sayoulala's LMSYS pipeline and an A/B-token causal LM. The judge prompt lists the input tags, asks to "Return only one letter: A or B", and ends in `' Choice: '`; the score is the A logit against the B logit at that position.

![Fourth place's whole-vocabulary loss then A-versus-B loss, and five folds all rising from epoch 1 to epoch 2](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-14.webp)

**How.** The figure above shows his distinctive idea, a different loss per stage. Post-pretraining on UltraFeedback and `C4AI-Community/multilingual-reward-bench` used cross-entropy of the answer token **against the whole vocabulary**, with AB and BA orders in the same batch at 1,024 tokens. Fine-tuning on LMSYS (ties removed) plus WSDM used cross-entropy **between the A and B logits only**, AB order, 2,048 tokens. He reports the wide loss "can raise the upper limit" but needs more steps. Three teachers, Athene-V2-Chat, Llama-3.1-Nemotron-70B and Qwen2.5-72B, trained the same way, produced soft labels for a 14B student, and a second epoch lifted every fold: from 0.7184, 0.7108, 0.7134, 0.7044 and 0.7085 to 0.7209, 0.7153, 0.7145, 0.7091 and 0.7115, gains of 0.0011 to 0.0047. Training ran on 40 A100 80GB cards from his lab. At inference, vLLM with tensor parallelism 2 generates one token with `allowed_token_ids` set to the two letters plus `logprobs`, because a plain top-N request can miss both letters.

**What the notebook shows.** The [public inference notebook](https://www.kaggle.com/code/daihengwei/wsdm-vllm-gen-inference-pb714) adds three things the writeup leaves out. The served model is GPTQ 8-bit with group size 128. The inference context is up to 10,000 tokens, far above the 2,048 used in training, and an over-long response is cut from the end rather than the middle. And there is a swap pass, gated and budgeted against the clock:

```python
    test['hard'] = abs(test['predsA']-test['predsB'])
    test = test.sort_values("hard",ascending=True)
    number_regen = int(ratio*len(test))
    regen_test = test.copy()[:number_regen]
    regen_test = regen_test.sort_values("lengths",ascending=True)
    regen_responses = llm.generate(regen_test['reverse_prompt_list'], sampling_params, use_tqdm=True)
```

Rows are ranked by how close the two probabilities are, the closest `ratio` of them are re-run in B/A order (shortest first), and the two results are averaged. `ratio` is the time left, minus a reserve of 10/285 of the budget, divided by the time pass 1 took.

![Fourth place's budgeted swap pass: the time left after pass 1 decides how many of the closest rows are run again](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-27.webp)

The figure above uses illustrative timings to show the arithmetic. **Assessment:** this is the most robust gating rule published here, because the share of rows re-scored adjusts itself to an unknown test size instead of being fixed in advance. Its gain was not reported. Also note that the writeup's first tip is to use chain-of-thought as the initial prompt, while the notebook's system prompt says not to give explanations; no training code is public to settle what that tip refers to.

**Why it worked and what it bought.** The quantisation choice is the lesson: fp16 CV 0.714, GPTQ 8-bit CV 0.713, AWQ 4-bit CV 0.710. AWQ won the public board (0.708 against 0.703); he shipped GPTQ on CV, and private agreed (0.714 against 0.709). That decision alone is worth half a point of accuracy, more than separates 4th from 9th. A ranking model, a fourth teacher (Llama-3.3-70B, under 0.0005 difference) and dropping the 5 to 10% of rows where six 70B models disagreed most with the label all changed nothing.

**Assessment.** Of his reported gains, two are measured and one is not. The second epoch is measured: averaging his five folds, CV rose from 0.7111 to 0.7143, +0.0032 by my count (he summarises it as about +0.002). The quantisation choice is measured: +0.005 private for GPTQ over AWQ. The whole-vocabulary pretraining loss, his signature idea, comes with no number at all, only the claim that it "can raise the upper limit"; a plausible reading is that it keeps the language-model head calibrated over the full vocabulary so the A and B logits stay meaningful, but until someone ablates it, it should get no credit. Two comparisons with other teams sharpen the picture. His second epoch helped while fifth place's hurt; he trained on teacher soft labels, they on hard and lightly smoothed ones, and soft targets are slower to overfit. His difficult-sample filter, which dropped the rows where six 70B models disagreed with the label, changed nothing, while first place corrected similar rows by hand. Dropping throws away the signal with the noise; correcting keeps the row. Cost: 40 A100s is the heaviest hardware anyone reported, for fourth place. What transfers is the quantisation lesson, which is a production lesson verbatim: choose the serving format on held-out accuracy, not on whatever metric happens to be visible.

### 5th: Just doing, the plain recipe done carefully

**What.** Five members, 0.712627, three posts. Qwen2.5-14B-Instruct as a causal LM, following the Eedi first-place pattern, beat a Gemma-2 model and DeepSeek-R1-Distill-Qwen-14B (+0.001 CV but -0.003 LB; they suspect a one-token answer wastes a reasoning model).

![Fifth place's public LB ladder to scale, from zero-shot 0.6254 to 0.706812, the first fine-tune with middle truncation the largest step](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-15.webp)

**How.** The prompt lists eight judging criteria (completeness, accuracy, clarity, concision, examples, tone, reasoning, format) and ends "Which response is more likely to be selected by a user? (A or B)", with the query and both responses truncated from the middle. Data: WSDM 48k plus LMSYS 55k and 33k plus nbroad's open-model sets, deduplicated and doubled by swapping, about 2 x 120k rows. Stage 1 trains a **LoRA r=64, alpha 128** with hard labels, separate learning rates of 1e-5 for the LoRA A matrices and 5e-5 for B, batch 16, 4,096 tokens, one epoch, about 12 hours on six A100s. Stage 2 smooths labels to 0.05 and 0.95, adds the open-model sets with stage-1 soft labels, and takes about 16 hours. Inference: vLLM in fp16 with CPU offload, one generated token, A logit against B logit. The writeup mentions 8,192 tokens for prompt plus output, but the [linked notebook](https://www.kaggle.com/code/linchenyu/5th-place-solution) truncates inputs at 4,096 (with `max_model_len` 8,000 across two T4s), runs no swap pass and applies no number-count tie-break.

**What it bought.** Their ladder, drawn above, is the best ablation published in this competition. The first step, from zero-shot (0.6254) to a LoRA fine-tune with middle truncation (0.6938), is +0.068, more than every later step combined; most of it is the fine-tuning itself, since the same fine-tune with left truncation scored 0.6907, so the cut position is worth +0.0031. Extra data added +0.0026, swap on top of it +0.0074 (on WSDM data alone swap was worth +0.0029), and the open-model soft labels +0.0029. The tie-break rule (prefer the response with more numbers when the logits nearly tie) added 0.0001. Random few-shot (0.6910) and DPO plus BCE (0.689) both scored below the 0.6938 they would have replaced. **Why it worked here:** no 70B teacher, no custom engine, no distillation, and they finished 0.0035 behind the winner, under 90 rows on a 25,000-row test. The gap between a careful plain recipe and the best possible one was this small.

**Assessment.** The ladder shows where a plain recipe's accuracy comes from: fine-tuning the judge at all, then data, then order augmentation, then soft labels, each worth a few thousandths. Middle truncation is cheap and right for Arena-style text, where a response's opening states its answer and its ending summarises, and it wins by 0.003 over cutting the tail; first, second and twelfth place cut from the middle too. The swap step is interesting for its size: +0.0074 once the LMSYS data was in, against +0.0029 without, which suggests swapping matters more as the data mix grows more varied. The tie-break on number counts is a pleasant story with a measured gain of 0.0001, one row in ten thousand; it carries nothing. The roadmap post records the team's earlier path, from a Gemma-2-9B QLoRA at 0.661 through a LightGBM blend at 0.685 to Qwen2.5-14B on vLLM at 0.690, which says the backbone swap was worth more than all the hand-made features. Cost: two training runs of 12 and 16 hours on six A100s, a small fraction of the top two's budgets. Compared with fourth place, which used 70B teachers and 40 A100s, they lost 0.0014. For real work, this is the template to start from, and the "did not work" list (longer context, two epochs and DPO loss all hurt the leaderboard) is a useful warning that more of a good thing is not free.

#### What fifth place's repository shows

The team's [repository](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/readme.md) (MIT) includes about 55 run directories. Stage 1 and 2 use AdamW8bit, weight decay 0.01, gradient clip 16, cosine schedule with 2% warm-up, batch 4 per device and 4,096 tokens on A100 80GB cards. The logged 14B runs are unquantised, although the shipped [stage-2 config](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/conf/ranker_listwise/conf_rank_stage2.yaml#L31) sets `use_bnb: true`, so running it as published gives 4-bit QLoRA.

"Stage 2 with soft labels" is stronger than smoothing. In [ranker_model.py](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/ranker_listwise/ranker_model.py#L175-L179), whenever a row carries teacher logits the hard cross-entropy is thrown away:

```python
        if teacher_logits is not None:
            teacher_targets = teacher_logits
            teacher_targets = torch.softmax(teacher_targets.detach() / temperature, dim=-1)
            distillation_loss = -torch.mean(torch.sum(torch.log_softmax(logits, dim=-1) * teacher_targets, dim=-1))
            loss =  distillation_loss  # alpha = 0.5, beta = 0.5
```

The guard picks rows with stored logits, the softmax turns them into a target at temperature 1, and the loss is cross-entropy against that target alone, despite the comment about alpha and beta. Hard-labelled rows are converted to logits that give 0.95 and 0.05. So this is distillation from their own stage-1 model, without a large teacher.

Truncation is also more specific than "from the middle". [ranker_dataset.py](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/ranker_listwise/ranker_dataset.py#L295-L299) splits the remaining budget into fixed head and tail shares:

![Fifth place's truncation budget: the prompt keeps 15% and 5%, each response 30% head and 10% tail](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-25.webp)

The strips above show the shares: head to tail is 3:1 in every field, and the responses get twice the prompt's budget each. A field is cut only if it exceeds its share. The repository also shows work the writeup summarises briefly: many January runs train with a chain-of-thought auxiliary loss (half A/B loss, half language-model loss on the reasoning text), some against Qwen2.5-72B, and a few use r = 128, which the writeup says there was no time to try properly.

The full public leaderboard table, from the [detail post](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856):

| Change | Public LB |
| --- | --- |
| zero-shot | 0.6254 |
| middle cut, 0.7 DPO + 0.3 BCE | 0.689 |
| left cut, LoRA | 0.6907 |
| random few-shot | 0.6910 |
| middle cut, LoRA | 0.6938 |
| plus LMSYS and 33k | 0.6964 |
| WSDM only, middle cut, swap | 0.6967 |
| chain-of-thought multi-task | 0.6973 |
| all data plus swap | 0.7038 |
| plus number-count tie-break | 0.7039 |
| plus open-model sets, soft labels | 0.7068 |

### 6th: Oh Your Mercy Never Fails, pseudo-labels at scale

**What.** Five members, 0.712582. The core was data volume: about **560k** pseudo-labelled pairs after removing short responses.

![Sixth place's 560k pseudo-labelled pool drawn about twelve times the 48k competition rows](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-16.webp)

**How.** The pool, drawn to scale above, came from three places: the LMSYS 3rd-place team's generated data, lmsys-chat-1m prompts answered through commercial APIs, and about ten open DPO datasets such as RLHFlow. A fine-tuned Gemma-2-9B labelled all of it; fine-tuned Llama-3.3-70B and Qwen2.5-72B labellers were slightly better but far slower. Separately, those two 70B-class teachers were distilled with KL, cross-entropy or their equal average. The final models were LoRAs trained directly on **4-bit** Qwen2.5-14B and Gemma-2-9B at 2,500 tokens (3,072 gave nothing). Qwen scores every row; Gemma is consulted where Qwen was unsure, filling the 12-hour budget.

**Why it worked and what it bought.** Pseudo-labels alone, with no competition data at all, scored above 0.693 public, so the cheap labeller transferred most of what the competition data teaches. The DPO sets' own labels were useless for training, but their prompts and responses were good raw material once relabelled by a model that had learned Arena taste. Distillation helped Gemma measurably and Qwen not at all. Their "did not work" list is the longest here (see the section below).

**Assessment.** The 0.693 from pseudo-labels alone is the number to remember: 560k rows labelled by a 9B model, and zero competition rows, already reach the level of a decent fine-tune on the real data. That makes the pool the main carrier of this solution, and the choice of a 9B labeller over a 70B one the main economy: they report the 70B labellers as only slightly better and far slower, and at 560k rows "far slower" is the difference between one labelling run and none. The weakness is that the writeup gives almost no other numbers, no CV per stage, no gain from the Gemma second opinion, no final public score, so the share of each later step is unknown. Their distillation finding agrees with third place from a different angle: a 72B teacher helped the weaker Gemma-2-9B and did nothing for Qwen2.5-14B, which already sits near what the labels can teach. Training LoRAs directly on 4-bit weights saved memory and was safe; merging LoRAs into the weights was not, and they never found why; a common cause is merging an adapter trained against 4-bit weights into differently quantised or full-precision weights. Compared with second place, which also generated data, they went for volume (560k, cheap labeller) where second went for targeted language mix (74k, two-model labeller) and finished 0.0035 lower. For real work: when you have a good small judge, label everything you can find, and save the big models for the rows the small one finds hard.

**What the partial repository shows.** A team member published [early experiment code](https://github.com/Lizhecheng02/Kaggle-Multilingual_Chatbot_Arena/blob/main/README.md) (no licence file). It does not contain the final 4-bit distillation pipeline, so treat it as history. It shows an mDeBERTa baseline at about 0.645 CV, Gemma-2-9B classifiers with LoRA r = 32 or 64 at 2,048 to 3,072 tokens, one intermediate run resuming from a model trained on 150k pseudo-labelled LMSYS rows whose checkpoint name records CV and public scores of 0.695, a script referring to a fine-tuned gpt-4o-mini judge, and translation-augmented Arena data for rare languages that the writeup never mentions.

A silver-medal team offers a useful counterpoint to the 560k pool. [l1ghtsource's repository](https://github.com/l1ghtsource/wsdm-cup-2024) (50th) reports 600,000 pseudo-labels that added nothing as soft labels, and suggests why: their Gemma-2-9B base had already been trained on LMSYS data. **Assessment:** pseudo-label volume pays when the labeller knows something the student does not.

### 7th: Team Turing, the cascade

**What.** Trushant Kalyanpur and Raja Biswas, 0.712222, built in a three-week sprint. Their inference is a cascade where each larger model sees fewer rows.

![Seventh place's cascade: gemma-2-9b on every row, Qwen2.5-14B on the next 35%, a 32B or 24B model on the top 15%](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-17.webp)

**How.** Gemma-2-9b (fp16, 4,096 tokens) scores every row in 6.5 minutes per 512 rows; uncertainty is ${1 - |p - 0.5|}$. The next 35% most uncertain rows go to Qwen2.5-14B (fp16, 3,072 tokens, 10.5 minutes per 512) at weight 1.0; the top 15% go to Qwen2.5-32B GPTQ (20 minutes per 512) in one submission or Mistral-Small-24B GPTQ (16.4 minutes) in the other, at weight 1.5, both at 2,048 tokens. Gemma members read A/B token logits trained with a combined language-model and reward-modelling loss ([arXiv 2406.10216](https://arxiv.org/abs/2406.10216)); the others used a plain linear classification head, kept simple for generalisation. Besides WSDM, LMSYS and PPE labels, they pseudo-labelled about 60k open pairs and **100k pairs they generated from WildChat-1M and lmsys-chat-1m prompts, cluster-sampled to match the Arena Explorer topic mix**, using fine-tuned Qwen2.5-72B and Llama-3.1-Nemotron-70B.

**Why it worked and what it bought.** The timings make the economics plain: a 32B pass costs about three times a 9B pass per row, so it can only be afforded on a slice, and the slice it can change is the uncertain one. Designed for an unseen test, it finished seventh after three weeks.

**What the published notebook does.** Their [inference notebook](https://www.kaggle.com/code/conjuring92/wsdm-7th-place-solution) differs from the writeup in several places, and may not be the exact selected submission. The large third model gets weight 1.25, not 1.5. The 14B share is 30%, not 35%, and the shortest 20% of rows are sent to 14B as well. Any row whose base probability is already 0.35 or more from 0.5 goes back to the base model, overriding everything else:

```python
    hardest_mask = df.index < int(n * cfg.hardest_pct)
    hard_mask = (df.index >= int(n * cfg.hardest_pct)) & (df.index < int(n * (cfg.hardest_pct + cfg.hard_pct)))
    short_mask = df["seq_len"] <= df["seq_len"].quantile(cfg.short_pct)
    # Apply routing
    df["model"] = "base"
    df.loc[hardest_mask, "model"] = "xlarge"
    df.loc[hard_mask | (short_mask & (df["model"] == "base")), "model"] = "large"
    # override ---
    df["model"] = df.apply(lambda x: "base" if x['proximity'] >= 0.35 else x['model'], axis=1)
```

The rows are already sorted by distance from 0.5, so the first two masks slice by uncertainty; the third adds cheap short rows; the last line cancels any second model for confident ones.

![Seventh place's published routing on simulated rows: uncertain rows go to larger models, short ones also get 14B, confident ones never do](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-26.webp)

The scatter above shows the effect on simulated rows: the realised shares depend on the data, not only on the three percentages. The notebook also runs the 14B pass with responses swapped, so that member supplies order diversity as well as model diversity at no extra cost. The 32B model is served through vLLM's embedding task, with the classification weight applied in numpy afterwards. All three truncate from the left, and the context lengths are 4,096, 3,072 and 2,048.

The attached [code dataset](https://www.kaggle.com/datasets/conjuring92/wdsm-utils-v08) (licence listed as unknown) contains training code without its configuration files. Its Gemma members read `logit(B) - logit(A)` and add a language-model loss over a generated analysis block, produced with vLLM, with optional distillation from the reasoning view of a row to the plain view. Whether the submitted checkpoints used this cannot be checked, but it means chain of thought may have shipped as a training-only target even though no team generated reasoning at inference.

![Seventh place's single-model validation accuracy: gemma-2-2b 0.676, gemma-2-9b 0.702, Qwen2.5-14B 0.699, Qwen2.5-32B 0.701, Mistral-Small-24B 0.704, and the 72B and 70B pseudo-labellers 0.704 and 0.693](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-21.webp)

Their model table, redrawn above, is the most useful single-model comparison any team published here. Trained on the same data (competition rows plus 30k labelled and 120k pseudo-labelled), gemma-2-9b reached 0.702 validation accuracy, Qwen2.5-14B 0.699, Qwen2.5-32B 0.701 and Mistral-Small-24B 0.704. Public scores exist only for the two smaller ones, both 0.696. The 72B labeller, trained on competition data only, scored 0.704. Going from 2B to 9B bought 0.026 (the 2B also saw less data); going from 9B to anything larger bought at most 0.002, and sometimes lost.

**Assessment.** That table explains both why the cascade works and why it is worth little more than a swap pass. Larger models are not much more accurate on average; what they offer is different errors, and different errors only help where the base model is unsure. So the cascade's value is ensembling on the hard half, and its cost is load time and three serving configurations. Compared with first place's design (one model, a swapped second pass on 33%) it spends similar extra compute on a similar slice, with model diversity in place of order diversity, and finished 0.0039 behind, about 97 rows; the writeups do not let us say which choice caused the gap, since first place's labels were also better. The engineering choices are sound and transferable: the uncertainty score ${1 - |p - 0.5|}$ is simple and monotone, the timing table lets you plan the slice sizes in advance, and mixing head types (token logits for Gemma, a linear head for the rest) is a cheap source of diversity. The 100k cluster-sampled generated pairs are the transferable data idea: sample prompts to match the topic distribution you will be tested on, which is what production traffic sampling should do anyway. A cascade is also how real serving systems route requests between a cheap and an expensive model, so of all the inference designs here, this is the one closest to production.

### Ranks 8 to 10: no writeup

**sayoulala (8th)** won LMSYS and reopened that code mid-competition "for fairness"; 4th built on it. **quenn (9th)**, a team of four, published nothing we could find. **tascj (10th)** placed second in LMSYS; his code and checkpoints started both 1st and 2nd here. The two people whose work shaped the top of this board finished 8th and 10th on it, and neither wrote up what they changed. I found no repository, model or blog for this competition from ranks 8 to 11, and no technical report or paper from any participant.

## Beyond the top 10: the other two writeups

Both remaining writeups are lean single-model recipes.

- **12th, monsaraida, 0.710872.** One Qwen2.5-14B-Instruct, **QLoRA rank 8**, learning rate 2e-4, one epoch, 2,048 tokens, two stages (UltraFeedback and DPO pretraining, then Arena data). Middle truncation inserts a literal `(snip 123 chars)` marker carrying the number of characters cut, which improved accuracy; an auxiliary head predicts the model names at loss weight 0.1, using training-only columns as free signal; swapped pairs helped only in the same batch, and a swapped second pass covered the 40% of rows closest to 0.5. **Assessment:** this is the most information-efficient recipe on the board, a rank-8 QLoRA on one model, 0.0052 behind the winner (about 130 rows). The snip marker is a clever, cheap idea: it tells the model how much was cut, so a response truncated from 9,000 characters is not judged as if it were short, and the model-name auxiliary head is first place's privileged-teacher idea done without a teacher. Neither comes with a published number, so their shares are unknown. Both transfer directly to any long-text classifier.
- **34th, nkcs, 0.705157.** Gemma-2-9b-it with QLoRA (learning rate 2e-4, 3,074 tokens) in five stages: train on the LMSYS sets, then WSDM, pseudo-label nbroad's set and `orpo-dpo-mix-40k`, retrain on those with soft labels ("hard labels did not yield satisfactory results"), and finish on WSDM. Inference uses length-based dynamic batching and swap TTA only where the two probabilities differ by less than 0.25. **Assessment:** a sound but conventional pipeline, and the quote about hard labels is its one finding worth keeping: even at rank 34, soft labels were the step that made the recipe work. The 0.011 gap to the winner (about 270 rows) is roughly what Gemma-2-9B QLoRA without a teacher or a second model costs on this task.

One more account sits outside Kaggle. The Data Analytics Lab team (35th, 0.705067) wrote a [Japanese article](https://zenn.dev/dalab/articles/d0e6938bf50db1) with the only untuned-to-tuned ladder I found outside the top writeups, on Qwen2.5-14B (local score, then public):

| Step | Local | Public LB |
| --- | --- | --- |
| AWQ, no fine-tuning | 0.5966 | 0.601 |
| detailed prompt | 0.6139 | 0.614 |
| auto-round quantisation | 0.6185 | 0.622 |
| LoRA on LMSYS only | 0.6809 | 0.675 |
| LoRA on WSDM | 0.6942 | 0.688 |

Swap augmentation, longer inputs and a Gemma-2-9B second look at the uncertain rows then took their public score to about 0.70. **Assessment:** fine-tuning is worth far more than any later step, about 0.07 locally over the best untuned setup, which matches the shape of fifth place's ladder.

![Where the second pass went: horizontal bars for 1st, 3rd, 7th, 12th and 2nd place, each full width for the base model with an overlaid segment showing the share of rows that got extra compute, from 15% to 60%](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-7.webp)

The bars above line up the uncertainty gates across the board: one cheap pass on everything, an expensive pass only where it can change the answer.

## What the forum taught everyone

The most influential thread was sayoulala reopening his LMSYS winning code (93 votes): from week one, the LMSYS winners' recipes were everyone's baseline. Nicholas Broad posted three multilingual open-model response sets; 1st and 2nd used them. CV-versus-LB threads argued over trusting a noisy board, and a GPU survey made the compute gap explicit. No leak was reported.

![Self-reported public scores against private scores for five submissions: 2nd place's two submissions start level and split, 4th place's AWQ and GPTQ lines cross, and 5th place rises](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-8.webp)

**The shake-up, from the teams' own numbers.** With API public scores wiped, the chart above uses only scores teams wrote down. Private ran 0.006 to 0.011 above public for the three submissions these teams chose, which suggests the forecasting set was easier or differently distributed. And the public board mis-ranked at least two decisions. Second place's two submissions tied at 0.709 public and split to 0.708 and 0.716 private. Fourth place's quantisation choice is cleaner still: AWQ 4-bit scored 0.708 public and 0.709 private; GPTQ 8-bit scored 0.703 public and 0.714 private. He picked GPTQ because its CV (0.713 against 0.710) said so, despite a 0.005 public deficit. For why the two methods diverge, see [weight-only quantization with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq).

## What did not work

Aggregated from all nine published writeups, each with what was tried, why it plausibly failed here, and whether the verdict travels.

- **Chain of thought or critiques (1st, 3rd, 5th, 6th).** First place trained a critique model on 20k GPT-4o critiques; soft labels made with them were "repeatedly worse". Third's 3B task-description model gained +0.001 to 0.002 but timed out; fifth's CoT multi-task gained +0.0035 on public (0.6973 against 0.6938) and was not shipped because they could not explain it; sixth saw no improvement. *Why:* the target is a crowd's taste, often decided by length, tone or format, and a reasoned critique argues about correctness instead. *Assessment:* a solid negative for one-token preference judges under a time cap; not evidence against reasoning judges in general, where the clock is looser.
- **A 72B judge in the notebook (1st).** Qwen2.5-72B with AWQ under vLLM covered only 5% of rows in time. *Why:* two T4s cannot hold a 72B model at useful speed. *Assessment:* the 72B model was every team's best teacher and nobody's judge; distil it, do not serve it.
- **Layer pruning and order-invariant embeddings (1st).** Pruned gemma-2-27b or Qwen2.5-14B were no better than gemma-2-9b; forcing matched embeddings for both orders was not adopted. *Why:* pruning by activation similarity removes capacity the task needs, and order bias is cheaper to average away than to train away. *Assessment:* both are reasonable research ideas that lost to a simpler alternative already in hand.
- **Skywork reward models and data, Bradley-Terry loss (2nd).** Skywork-Reward-Gemma-2-27B as labeller, Skywork-Reward-Llama-3.1-8B as backbone and the Skywork 80K preference set all failed to help, as did Bradley-Terry and multi-loss weighting. *Why:* general reward models encode curated-annotator taste, not Arena voters'; Bradley-Terry adds nothing over a two-class softmax when there are exactly two options. *Assessment:* the transferable lesson is that a reward model is only as good as its match to your raters.
- **Learning rate 1.4e-4 on Qwen2.5-14B (3rd).** Accuracy collapsed from 0.7051 to 0.508 after a loss spike. *Assessment:* a hyperparameter cliff, not a technique; sweep from below.
- **A fourth teacher, dropping high-disagreement rows, AWQ 4-bit (4th).** Llama-3.3-70B as a fourth teacher changed less than 0.0005; dropping the 5 to 10% most disputed rows changed nothing; AWQ lost 0.005 private to GPTQ. *Why:* teachers trained the same way on the same data make correlated errors, and dropping disputed rows removes signal along with noise. *Assessment:* teacher count saturates fast; correct labels rather than drop them; pick quantisation on CV.
- **Few-shot, DPO plus BCE, 8,192-token training, two epochs (5th).** Random few-shot scored 0.6910 and DPO plus BCE 0.689, both below the 0.6938 baseline; longer training context and a second epoch lowered the public score (numbers not published). *Why:* examples in the prompt eat the context the responses need; the DPO term optimises a different objective; a second epoch on hard labels memorises vote noise. *Assessment:* the epoch result contradicts fourth place's, and the difference is soft against hard labels; the rest are safe negatives.
- **DeepSeek-R1-Distill-Qwen-14B as the judge (5th, 12th).** Fifth saw +0.001 CV and -0.003 public. *Why:* a reasoning model asked for one token cannot use its reasoning. *Assessment:* solid for this setup.
- **LoRA merge, swap TTA, GPT-3.5 labellers, mDeBERTa (6th).** Merging LoRAs degraded badly; swap TTA showed "no measurable impact" on their sequence classifiers; a GPT-3.5 fine-tuned on 10k samples and 2 to 32-shot GPT-3.5 judging gave unsatisfactory labels; mDeBERTa was too small. *Assessment:* the swap-TTA result is the odd one out, contradicted by 1st, 3rd and 12th; a likely explanation is that their models already trained on both orders and their second model (Gemma) already supplied the diversity a swap would add.
- **Language-ID auxiliary head (12th).** No gain, while the model-name auxiliary head helped. *Why:* the language is visible in the text itself, the model names are not. *Assessment:* an auxiliary target helps only when it carries information the input does not.

Two patterns run through this list. Reasoning did not help a one-token judge at inference: four teams tried chain of thought and none reports generating it in the submission (seventh place's code has it as an optional training-only target, unverified). And the 72B model was always the best teacher but never a usable judge inside the notebook.

## Lessons that transfer

**1. A sequel starts from the previous winners' open code.** 1st, 2nd and 4th all built on LMSYS 1st or 2nd place code and weights. Spend week one reproducing them on the new data.

**2. Soft labels clean labels.** Third place reports that self-distillation matched 72B distillation, and first place hand-fixed teacher-human disagreements. With crowd votes as labels, a teacher's probability is often closer to the truth than the vote; [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals) explains why soft targets carry more signal.

**3. Synthesise data to match the test, on purpose.** 1st matched language share, difficulty and MT-Bench categories; 7th cluster-sampled to the Arena topic mix; 2nd tilted batches toward non-English and trained English before multilingual.

**4. Spend extra compute only where the decision is close.** Eight of nine published solutions gated a second pass on uncertainty.

**5. Reformulate for your serving stack.** A causal LM emitting one of two tokens gets vLLM's batching and prefix cache. Three of the top five went that way.

**6. When the test comes from the future, pick by CV.** Fourth place's GPTQ choice and 2nd's tied submissions both show the public board ranking decisions wrongly.

### If you enter a competition like this

- Reproduce the previous competition's top two public solutions in week one.
- Write the inference budget as tokens per minute on the target hardware, then count affordable passes.
- Truncate from the middle, sort by length, keep both A/B orders in the same batch.
- Train a teacher with everything the test lacks (model names included); distil it into the largest student the notebook runs.
- Read the rows where teacher and human disagree most; some are wrong labels.
- Gate every second pass on the margin around 0.5, and choose the final submission by CV.

## References

Ranks and private scores come from the Kaggle leaderboard API (its public scores are wiped to zero), and every public score quoted is one the team reported in its own writeup.

**Competition**

- [Overview](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)
- [Writeups tab](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/writeups)
- [Forum](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion)
- [LSMSY 1st Solution and Code (sayoulala)](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/554766)
- [CV vs LB thread](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/552368)
- [8.5k Open Model Samples](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/552166)
- [13k more open model samples](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/556059)
- [Final dump from giant open models](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/557746)
- [Concerns about the possibility of manipulation](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/551090)
- [Survey on public ranking vs GPU resource](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/561080)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | whitefebruary | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902) | [repo](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/README.md) · [notebook](https://www.kaggle.com/code/orangeaugust/lmsys2?scriptVersionId=220505454) · [synthetic 50k set](https://huggingface.co/datasets/reciprocate/kaggle-lmarena-synth-50k) | none found |
| 2nd | zhudong1949 | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948) | [repo](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/readme.md) | none found |
| 3rd | PLaMo 1000000B | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584) | [repo](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution) | none found |
| 4th | HKUST-GZ DSA KiMi Lab | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568522) | [notebook](https://www.kaggle.com/code/daihengwei/wsdm-vllm-gen-inference-pb714) | none found |
| 5th | Just doing | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856) · [roadmap](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567724) · [overview](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567617) · [code](https://github.com/lcy80366872/kaggle-project/tree/main/wsdm) · [notebook](https://www.kaggle.com/code/linchenyu/5th-place-solution) | [repo](https://github.com/lcy80366872/kaggle-project/tree/main/wsdm) · [notebook](https://www.kaggle.com/code/linchenyu/5th-place-solution) | none found |
| 6th | Oh Your Mercy Never Fails | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567600) | [early experiments](https://github.com/Lizhecheng02/Kaggle-Multilingual_Chatbot_Arena/blob/main/README.md) | none found |
| 7th | Team Turing | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589) | [notebook](https://www.kaggle.com/code/conjuring92/wsdm-7th-place-solution) · [code dataset](https://www.kaggle.com/datasets/conjuring92/wdsm-utils-v08) | none found |
| 8th to 11th | sayoulala, quenn, tascj, Evalthon | no writeup | none found | none found |
| 12th | monsaraida | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614) | none found | none found |
| 34th | nkcs | [discussion](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568535) | none found | none found |
| 35th | Data Analytics Lab | none on Kaggle | none found | [article](https://zenn.dev/dalab/articles/d0e6938bf50db1) |
| 50th | l1ghtsource | none cited | [repo](https://github.com/l1ghtsource/wsdm-cup-2024) | none found |

**Code and earlier work**

- [1st place run.sh L19](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/run.sh#L19)
- [1st place prepare_teacher_data.py L86-L217](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/stage2/prepare_teacher_data.py#L86-L217)
- [1st place train.py L352-L356](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/train.py#L352-L356)
- [1st place format.py L111-L135](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/format.py#L111-L135)
- [1st place stage3 notes](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/stage3/README.md)
- [1st place collect_labels.py L13-L127](https://github.com/maxreciprocate/kaggle-lmarena-1st-place/blob/6e18da5/stage3/collect_labels.py#L13-L127)
- [2nd place prepare_pseudo_label_vllm_74k.py L17](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/prepare_pseudo_label_vllm_74k.py#L17)
- [2nd place sample_prompt_vllm_v1.py L33](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/sample_prompt_vllm_v1.py#L33)
- [2nd place m0_lmsys_mid2_final_step.py L36](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/configs/stage3/m0_lmsys_mid2_final_step.py#L36)
- [2nd place prepare_pseudo_label_hf_21k.py L11-L25](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/prepare_pseudo_label_hf_21k.py#L11-L25)
- [2nd place main_step.py L193-L198](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/main_step.py#L193-L198)
- [2nd place main_step.py L175-L181](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/main_step.py#L175-L181)
- [2nd place sample_prompt_vllm_v3.py L11-L12](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution/blob/c918b2d/scripts/sample_prompt_vllm_v3.py#L11-L12)
- [3rd place model.py L16-L30](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/model.py#L16-L30)
- [3rd place d002-qwen25-14b-listwise-choice-loss.yaml](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/config/d002-qwen25-14b-listwise-choice-loss.yaml)
- [3rd place operation notes](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/operation/README.md)
- [3rd place trainer.py L70-L86](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/trainer.py#L70-L86)
- [3rd place quantize.py L42-L65](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/quantize.py#L42-L65)
- [3rd place run_inference.py L21-L27](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/run_inference.py#L21-L27)
- [3rd place linear.yml](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/merge/linear.yml)
- [3rd place gradient-slerp.yml](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution/blob/e8212b51ae0bc1591479fea7d9ce3d2bb87ded35/lmsys/training/merge/gradient-slerp.yml)
- [5th place readme.md](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/readme.md)
- [5th place conf_rank_stage2.yaml L31](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/conf/ranker_listwise/conf_rank_stage2.yaml#L31)
- [5th place ranker_model.py L175-L179](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/ranker_listwise/ranker_model.py#L175-L179)
- [5th place ranker_dataset.py L295-L299](https://github.com/lcy80366872/kaggle-project/blob/77a3b964fd8bbb46af5387cc8877d3130e625939/wsdm/ranker_listwise/ranker_dataset.py#L295-L299)
- [LMSYS 1st place solution (sayoulala)](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- [LMSYS 2nd place solution (tascj)](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685)
- [tascj's LMSYS training code](https://github.com/tascj/kaggle-lmsys-chatbot-arena)

**Papers**

- [Regularizing Hidden States Enables Learning Generalizable Reward Model for LLMs (Yang et al., 2024)](https://arxiv.org/abs/2406.10216)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [LMSYS Chatbot Arena solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
- [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive)
- [Weight-only quantization with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)
