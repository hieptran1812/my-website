---
title: "MAP Charting Student Math Misunderstandings on Kaggle: how the top 20 classified misconceptions when label noise was the ceiling"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top-20 MAP solutions: why the winner made one submission all competition, how a shared-prefix attention mask and INT8 kernels put two 32B models on a pair of T4s, why synthetic data failed until a teacher relabelled it, and why 0.00171 separated 1st from 20th."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "text-classification", "label-noise", "map-at-k", "quantization", "lora", "knowledge-distillation", "ensembling", "education"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 62
---

> **TL;DR.** Winner: **tascj, solo, private MAP@3 0.94919**, 14th on the public leaderboard, with exactly **one submission** in three months. Decisive lever: **model fit.** He fully fine-tuned Qwen3-32B and GLM-Z1-32B as "suffix classifiers" that score only the 8 to 12 labels a question can take, then ran 32B models on two T4s with INT8 kernels and layer-by-layer weight streaming. The lesson: when labels are noisy and the top 20 sit inside 0.00171 of each other, the team with a validation signal it can trust beats the teams chasing the public leaderboard. Every top-20 writeup that named a backbone used a Qwen-family model, and the winner himself saw no real difference between ways of framing the task. Across the top 10 the most repeatable gains came from soft labels made by a stronger teacher (up to +0.004 private), showing the model the other answer choices, and averaging unlike models.

![The five-lever strip with Model fit lit as decisive and Metric insight half-lit](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-1.webp)

The strip above is the series' mental model: five places a Kaggle LLM competition can be won. MAP was won on **model fit**, with **metric insight** half-lit: the test set uses the same 15 questions as train, so half of each label is free and the rest is a short per-question list. Data, the lever that decided [DAIGT](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions) and the sibling [Eedi misconception competition](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions), helped the 2nd and 7th place teams, but only after a teacher model relabelled it (section 9).

[MAP](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings) ran from 2025-07-10 to 2025-10-15, hosted by Vanderbilt University and The Learning Agency on Eedi diagnostic questions: 1,857 teams, 2,175 competitors, 39,742 submissions, USD 55,000 across six places. The notebook format is explained in the series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

A student answers a multiple-choice maths question and writes a sentence or two explaining why. Annotators tag the explanation. Your model reproduces the tag. It sounds like a weekend text-classification project, and it turned into a three-month fight over the fourth decimal place.

![The notebook budget: two T4 GPUs, nine hours, internet off, about 16,000 hidden rows split half public and half private, 36,696 training rows over 15 questions](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-2.webp)

The budget card sets the physics: **two NVIDIA T4s**, at most **9 hours**, **internet off**, about **16,000 hidden rows** scored **50% public, 50% private**. The T4 is the binding constraint. It has no bfloat16 support, and the 1st-place writeup measured an unstable **~20 TFLOPS** of FP16 in practice against **65** on the datasheet. Training happens anywhere; the winner used one A100 80GB or an RTX Pro 6000 Blackwell.

Training data is **36,696 rows** (13th place's count; the winner deduplicated to 35,960) over only **15 QuestionIds**, and Chris Deotte showed early that the test set uses the same 15. Each question has just 2 to 4 possible misconceptions, so 4 to 6 candidate labels once `Correct` and `Neither` are counted.

![A triangle split into nine small triangles with six shaded, the question and four choices, two student cards with their labels, and the anatomy of the label False_Misconception:WNB](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-3.webp)

The redrawn sample appears in several writeup prompts. "What fraction of the shape is not shaded?" A triangle is cut into 9 equal small triangles, 6 shaded; the answer is 1/3. A student who picks 1/3 and writes "There is 9 triangles and 3 aren't shaded" is tagged `True_Correct:NA`. A student who picks 3/6 and writes "3 of the triangles are not shaded and 6 are shaded so therefore it is 3/6" compares part to part instead of part to whole, the `WNB` misconception, so the label is `False_Misconception:WNB`.

| Label part | Values | Who decides it |
| --- | --- | --- |
| `True` / `False` | was the chosen answer right? | the answer key, so **derivable by rule** |
| `Correct` / `Misconception` / `Neither` | what the explanation shows | the annotator, the hard part |
| misconception name | `WNB`, `Incomplete`, ... or `NA` | the annotator, from a short per-question list |

That gives **65 combined labels**, or **37** once True/False is added back by rule. For the triangle question the candidate set seen in train is four: `Correct`, `Neither`, `Misconception:Incomplete`, `Misconception:WNB`. Nearly every top-20 team exploited that structure.

## 2. The metric, with a worked toy score

You submit up to three ranked guesses per row. A hit at guess $k$ scores $1/k$, a miss scores 0, averaged over rows:

$$
\mathrm{MAP@3} = \frac{1}{N}\sum_{i=1}^{N} \sum_{k=1}^{3} \frac{\mathbb{1}[\hat{y}_{i,k} = y_i]}{k}
$$

where $N$ is the number of rows, $y_i$ the true label of row $i$ and $\hat{y}_{i,k}$ your $k$-th guess.

![Four toy rows with the true label at guess 1, 2, 3 and missing, scoring 1, one half, one third and zero for a mean of 0.458, plus the 0.00091 gap between 1st and 6th translated into about 15 rows](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-4.webp)

The toy scores four rows at 1, 0.5, 0.333 and 0, a mean of **0.458**. Now the real leaderboard through the same lens: the private set is about 8,000 rows, so moving one row's true label from guess 2 to guess 1 adds 0.5 / 8,000 = **0.0000625**. The gap between 1st (0.94919) and 6th (0.94828) is **0.00091**, about **15 rows** making that move. Six prize places were decided by the equivalent of 15 student explanations.

Guesses 2 and 3 are not wasted: `Correct` and `Neither` are plausible for almost any row, so an unsure model still banks half a point. The fight is over rare misconceptions ranked 4th or lower. The toy below (illustrative, not any team's code) shows the cheapest fix the top 20 used: zero every label never seen with this question.

```python
# Illustrative toy, NOT any team's code: MAP@3 plus the per-question label mask.
import numpy as np

LABELS = ["Correct:NA", "Neither:NA", "Misconception:Incomplete",
          "Misconception:WNB", "Misconception:Additive", "Misconception:Duplication"]
# Labels ever seen with this QuestionId in train (the 4th-place candidate set).
SEEN = {"q_triangle": {"Correct:NA", "Neither:NA",
                       "Misconception:Incomplete", "Misconception:WNB"}}

def map_at_3(truth, ranked):
    """Mean over rows of 1/position of the true label in the top 3, else 0."""
    score = 0.0
    for t, guesses in zip(truth, ranked):
        for pos, g in enumerate(guesses[:3], start=1):
            if g == t:
                score += 1.0 / pos
                break
    return score / len(truth)

def top3(probs, qid=None):
    p = probs.copy()
    if qid is not None:                       # zero labels never seen for this question
        p *= np.array([lab in SEEN[qid] for lab in LABELS], dtype=float)
    return [LABELS[i] for i in np.argsort(-p)[:3]]

truth = ["Correct:NA", "Misconception:WNB", "Neither:NA", "Misconception:Incomplete"]
probs = np.array([
    [0.70, 0.20, 0.05, 0.03, 0.01, 0.01],    # easy: right at guess 1
    [0.10, 0.30, 0.05, 0.25, 0.28, 0.02],    # WNB at guess 3, behind an impossible label
    [0.45, 0.30, 0.10, 0.05, 0.05, 0.05],    # Neither at guess 2
    [0.30, 0.25, 0.12, 0.08, 0.05, 0.20],    # Incomplete at 4th behind an impossible label
])
raw = [top3(p) for p in probs]
masked = [top3(p, "q_triangle") for p in probs]
print("raw    MAP@3 =", round(map_at_3(truth, raw), 4))   # 0.4583
print("masked MAP@3 =", round(map_at_3(truth, masked), 4)) # 0.5833
```

Masking promotes WNB from guess 3 to 2 and pulls Incomplete into the top 3, lifting the toy from 0.4583 to 0.5833. On real data the gain is far smaller, because a good model rarely ranks an impossible label high, but at a 0.00091 spread "far smaller" still decides medals.

## 3. What made it hard

None of the three hard parts was the model's reading ability.

**Label noise set a ceiling.** Deotte's forum thread asked whether public LB 0.950 was a "resistance level", and no team reached 0.955 public. The winner writes that validation scores "vary a lot using different seeds", mostly because of `Neither` labels; 13th place calls the labels "subjective with inconsistent annotation". There were outright errors too: 12 rows of QuestionId 31778 marked `True` for answer 9 when the answer is 6, and 6 rows marked `False` for the right answer. [Finding label noise](/blog/machine-learning/debugging-training/garbage-in-finding-label-noise) is the debugging companion.

How much noise? The winner's [repository](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings) ships his deduplicated training table, so I measured it. I lowercased every explanation, stripped spaces and most punctuation, and looked for rows with the same question, the same chosen answer and the same resulting text.

![Left, two identical student explanations carrying different tags. Right, bars of the 156 disagreeing pairs: Misconception versus Neither 99, Correct versus Neither 44, two different misconceptions 9, Correct versus Misconception 4](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-20.webp)

That gives 1,542 matching pairs. In **156 of them (10.1%) the two rows carry different tags**, and **143 of those 156 involve `Neither`**. The winner's one-word diagnosis was right. Two cautions: he had already removed exact duplicates that shared a label, so this overstates the noise rate, and very short sentences are over-represented among matches. Still, no model reading only the text can be right on both rows of such a pair at guess 1.

**The organisers' own papers explain where the near-duplicates come from.** The [dataset paper](https://aclanthology.org/2025.aimecon-wip.3.pdf) says the full set has 52,463 explanations, and that **14,368 of them (27%) are synthetic**: machine paraphrases of real answers, written with Coedit-XL, half of them given a random spelling error and half fully lowercased. That total matches the 36,696 training rows plus roughly 16,000 hidden rows. Human raters scored both kinds. 24% of explanations were double-coded, with Cohen's kappa between 0.70 and 0.90. Good agreement for education research, but well short of what a fight over the fourth decimal needs. I found no top-20 writeup that mentions the paraphrases, though 5th and 10th place reacted to the symptom by keeping identical or near-identical explanations in one fold. If you split folds at random here, some validation rows are paraphrases of training rows, and your score is optimistic.

**A lookup table gets most of the score.** Rank the labels by frequency for each (question, chosen answer) pair, ignore the student's sentence entirely, and the training table scores MAP@3 **0.839** (in-sample, my calculation). The organisers' [follow-up paper](https://aclanthology.org/2026.aimecon-main.33.pdf) quotes a benchmark of 0.80. So all the language modelling in this competition lives between about 0.84 and 0.95.

**The tail is almost empty.** Of the 65 labels, 40 have fewer than 100 rows and 24 have fewer than 10; five rare `True_Misconception` labels appear exactly once. `True_Misconception` as a whole is 1.1% of rows. That is why several teams wrote synthetic data for it, and also why that data could never move the average much.

**Small models were already close.** Deotte's threads showed a 1B encoder (Ettin) at public 0.940 to 0.942, near a Gemma2-9B baseline. The medal zone lived in the last 1% of the score range.

**The public leaderboard showed three decimals and was noisy anyway.** Seed noise of about ±0.002 (13th place's measurement) swamped most real improvements. Deotte later submitted one model with several seeds and saw 0.945, 0.946 and 0.947 on private.

![Dumbbell chart of public rank versus private rank for the top 20, with tascj rising from 14 to 1, Kelvin from 99 to 20, and iws falling from 3 to 13](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-5.webp)

Ranks moved a lot while scores barely moved. The public 1st finished 3rd; iws fell from 3rd to 13th, RAG from 5th to 17th; Kelvin rose from 99th to 20th. The winner climbed from 14th, and the leaderboard API confirms the folk tale: **tascj made 1 submission**, about 5.5 hours before the deadline, against 202 for 2nd place and 286 for 3rd.

## 4. The top-20 scorecard

Scores and ranks come from Kaggle's leaderboard API; ties (9/10, 11/12) keep API order. Ranks 1 to 13 took gold.

| Rank | Team | Private | Public rank | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | tascj | 0.94919 | 14 | Suffix classification, shared-prefix mask; full FT Qwen3-32B + GLM-Z1-32B; W8A8 + layer-wise T4 inference | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution) |
| 2 | looking for remote job | 0.94890 | 2 | 80k LLM-written rows for rare labels; soft labels from 4 teachers | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd) |
| 3 | monsaraida & Masaya | 0.94866 | 1 | Regularised Qwen3-14B classifier + Qwen2.5 CausalLM over the question's options | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/3rd-place-solution) |
| 4 | THLUO | 0.94835 | 13 | Pointwise Yes/No reranker with few-shot examples per candidate | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/4th-place-solution-single-model-pb-0-948-lb-0-951) |
| 5 | Naoism | 0.94830 | 24 | Diversity ensemble of 7B to 14B models, two from public notebooks | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution) |
| 6 | Manan Jhaveri | 0.94828 | 22 | 37-class "Qwen-semble"; pseudo-labelled duplicates | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution) |
| 7 | S T I T Y | 0.94820 | 10 | Label-token logits; ~50k synthetic rows; 32B soft labels | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-7th-public-10th-place-solution) |
| 8 | Takashi Someya | 0.94818 | 18 | Reconstructed a to d options; symbol labels; 50 models | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution) |
| 9 | kanto-kaggler | 0.94801 | 28 | Two 32B CausalLMs x 5 folds, added label tokens, AWQ | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/9th-place-solution) |
| 10 | Liwen Zheng | 0.94801 | 17 | 15 classifiers; focal + smoothed CE; head served via vLLM embed | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/10th-place-solution) |
| 11 | sayoulala | 0.94797 | 4 | unknown | no writeup |
| 12 | Eisuke Okuda | 0.94797 | 19 | 14B students distilled from 72B teachers; rubric-based CV | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/12th-place-solution) |
| 13 | iws | 0.94792 | 3 | Classifier + listwise 32B/72B; chosen on synthetic holdout | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map-competition-13th-place-gold-medal-solution) |
| 14 | AnnieGo & kyoumonemui | 0.94790 | 20 | unknown | no writeup |
| 15 | You've Already Won | 0.94786 | 12 | Qwen3 + Phi-4 family; shared Neither label | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/15th-place-solution-writeup) |
| 16 | Takoi | 0.94775 | 7 | unknown | no writeup |
| 17 | RAG | 0.94767 | 5 | unknown | no writeup |
| 18 | Chris Deotte | 0.94756 | 9 | "Pyramid" cascade; ~1,000 models trained | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/18th-place-pyramid-ensemble) |
| 19 | Hacker | 0.94752 | 70 | unknown | no writeup |
| 20 | Kelvin | 0.94748 | 99 | unknown | no writeup |

Fourteen of the twenty published a writeup. For the other six we know scores and nothing about methods.

## 5. The top-20 landscape

![Technique matrix: twenty rank columns with six shaded as no writeup, eleven technique rows, and per-row counts such as 13 of 13 known used a Qwen model and 2 of 14 used an uncertainty cascade](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-6.webp)

The matrix recounts eleven techniques across the 14 writeups. A "?" means the writeup does not say and is excluded from the denominator: "8 of 9 known" means 8 used it, 1 did not, 5 were silent.

**Table stakes.** Every team that named a backbone used a **Qwen-family model** (13 of 13 known). **Quantised inference** was universal where stated (9 of 9), **vLLM** nearly so (9 of 11). Most fine-tuned with **LoRA or QLoRA** at learning rates of 1e-4 to 2e-4 for 1 to 4 epochs; only 4 of 13 known did full fine-tuning anywhere. And they exploited the shared questions: 9 of 13 known derived True/False by rule, and 8 of 9 scored only the labels the question can take.

**What separated the top 5 from 6 to 20.** With 0.00091 between 1st and 6th, read these as tendencies.

| Pattern | Top 5 | Ranks 6 to 20 |
| --- | --- | --- |
| Formulation | 1st suffix classification, 3rd per-question options, 4th pointwise reranker: **only the question's candidates** are scored | mostly 37- or 65-way classifiers or label-token CausalLMs |
| Model size | 1st to 4th all had a 32B+ member | 6th, 8th, 12th took gold at 14B or smaller |
| Noise handling | soft labels (2nd, 4th) or regularisation plus multi-seed validation (1st, 3rd) | ensembles of standard classifiers |
| Exception | 5th: nothing above 14B, a diversity ensemble picked on public LB | |

**Contradictions** (section 9 resolves some of them). Showing the other answer choices in the prompt was worth +0.003 to +0.004 for Masaya (3rd) and appears in the 1st, 2nd, 7th, 8th, 13th and 18th place prompts, yet **lowered** the leaderboard for 15th and did nothing for 12th. LLM-written training data was central for 2nd and 7th, worth at most ~0.001 for 8th, and dropped by 12th, 13th and 18th. Rerankers were 4th place's whole solution and failed for 9th and 10th. Qwen2.5 beat Qwen3 for 9th and 13th; the reverse held for 15th. At this noise level, one team's ablation is one sample, not a finding.

## 6. The winning solution, explained

tascj published a writeup, the [submission notebook](https://www.kaggle.com/code/tascj0/map-submit), the full [training repository](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings) (Apache-2.0) and the [optimizer](https://github.com/tascj/offload_adam) that made it affordable. The quoted code below comes from those.

### 6.1 Suffix classification: score the candidates, not the vocabulary

You do not need the model to *generate* a label; you need it to *compare* 8 to 12 known candidates. Build one prompt, the "prefix": question, choices, correct answer, the question's common misconceptions, the student's answer and explanation. Append each candidate label as a "suffix" in submission format, such as `False_Correct:NA`. The last token's hidden state goes through `Linear(hidden, 1)`, giving one logit per candidate; softmax and cross-entropy over the candidates is the loss.

Run naively, that encodes the long prefix once per candidate. tascj packs one sequence, `prefix ++ suffix0 ++ suffix1 ++ ...`, with a FlexAttention mask so each suffix token sees the prefix and its own earlier tokens, never another suffix.

![A ten-by-ten attention mask: four prefix tokens lower-triangular, three two-token suffixes that each see the full prefix and themselves but not each other, with the last token of each suffix feeding a linear scorer](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-7.webp)

A suffix row is filled across the prefix columns and its own diagonal block, empty over other suffixes. In his [dataset class](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings/blob/main/map_modules/data/dataset_v1.py) the packing is a short loop:

```python
# tascj, map_modules/data/dataset_v1.py (Apache-2.0), excerpt
input_ids = [prefix]
offset = prefix.size(0)
position_ids = [torch.arange(offset)]
suffix_ids = [torch.full_like(prefix, -1)]

suffix_id = 0
for candidate in data["label_candidates"]:
    suffix_text = f"{candidate}{self.tokenizer.eos_token}"
    suffix = self.tokenizer(
        suffix_text, return_tensors="pt", add_special_tokens=False,
    ).input_ids[0]
    input_ids.append(suffix)
    position_ids.append(torch.arange(offset, offset + suffix.size(0)))
    suffix_ids.append(torch.full_like(suffix, suffix_id))
    suffix_id += 1

last_tokens = torch.tensor([_.size(0) for _ in input_ids]).cumsum(0)[1:] - 1
```

Line by line:

- `suffix_ids` tags each token with its owner: -1 for the shared prefix, 0, 1, 2 and so on for the candidates. The mask needs nothing else.
- `position_ids` is the subtle part. **Every suffix restarts at the same `offset`**, so each candidate believes it directly follows the prefix. Without that, candidate 9 would sit about 60 positions further away than candidate 1, and the order of the list would leak into the scores.
- `last_tokens` records where each suffix ends. Only those hidden states reach the scoring layer.

The model file then turns the tags into a mask: `causal & (same_suffix | key_is_prefix) & same_doc`. The last term matters because a whole batch of 32 rows is concatenated into one long sequence with no padding. Here is the same rule as a boolean matrix, with the cost line using token counts I measured by running his dataset class with the Qwen3 tokenizer on 3,000 training rows:

```python
# Illustrative toy, NOT the 1st-place code: the shared-prefix suffix mask as a boolean matrix.
import numpy as np

def suffix_mask(prefix_len, suffix_lens):
    # suffix_id = -1 for prefix tokens, i for tokens of candidate suffix i
    suffix_id = np.array([-1] * prefix_len +
                         [i for i, n in enumerate(suffix_lens) for _ in range(n)])
    q = np.arange(len(suffix_id))[:, None]   # query positions (rows)
    k = np.arange(len(suffix_id))[None, :]   # key positions (columns)
    causal = q >= k
    key_is_prefix = suffix_id[None, :] == -1
    same_suffix = suffix_id[:, None] == suffix_id[None, :]
    return causal & (same_suffix | key_is_prefix)

prefix_len, suffix_lens = 4, [2, 2, 2]
for row in suffix_mask(prefix_len, suffix_lens).astype(int):
    print("".join("#" if x else "." for x in row))

# Score positions: the last token of each suffix feeds Linear(hidden, 1).
ends = np.cumsum([prefix_len] + suffix_lens)[1:] - 1
print("score tokens:", ends.tolist())

# Typical row, measured with the winner's own dataset class and the Qwen3 tokenizer:
P, S, C = 152, 8, 9                          # prefix tokens, tokens per suffix, candidates
print("packed:", P + C * S, " unpacked:", C * (P + S),
      " ratio:", round(C * (P + S) / (P + C * S), 1))
```

```console
#.........
##........
###.......
####......
#####.....
######....
####..#...
####..##..
####....#.
####....##
score tokens: [5, 7, 9]
packed: 224  unpacked: 1440  ratio: 6.4
```

Averaged over those 3,000 rows, the packed form is 225 tokens and the naive form 1,469, a saving of **6.5 times**. Two side effects matter as much as speed. The model can never put mass on a misconception the question cannot take, so the section 2 mask is built into the architecture. And every candidate is scored by the same head, so a rare misconception gets the same treatment as `Correct` instead of being one of 65 output rows the softmax barely trains.

**What the code reveals.** The candidate list always contains both the `True_` and the `False_` version of each label: four fixed candidates plus two per misconception, hence 8, 10 or 12. So the winner **did not** use the free True/False rule that most of the top 20 used. His prompt states the correct answer, and the model learns the prefix by itself.

**Assessment.** It is an elegant formulation, but it did not win the competition. Asked in the comments why he preferred it, tascj answered that he had "tested several different modeling paradigms and didn't observe significant performance differences between them". He liked that it feeds the candidates in as text and does not care about their order. Compare 4th place, whose Yes/No reranker also scores candidates one by one but pays for the prefix 4 to 6 times. The idea transfers well to any task with a short, input-dependent candidate list: intent routing, tool selection, ICD coding after retrieval.

### 6.2 Validation you can trust: seeds, loss, and one submission

The winner calls this "the most critical aspect of this competition". Single-seed validation was "highly unstable and misleading". He ran 5 folds x 5 seeds with Qwen3-8B, found a 3-seed ensemble stable, and from then on judged every idea on the **hardest fold** (the one with the lowest score) with a **3-seed ensemble**. His published table, reproduced from the [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution):

| Model | 3-seed loss | Single-seed losses | 3-seed MAP@3 | Single-seed MAP@3 |
| --- | --- | --- | --- | --- |
| R1-Distill-Qwen-7B | 0.2716 | 0.2809, 0.2871, 0.2835 | 0.9444 | 0.9426, 0.9428, 0.9421 |
| Qwen3-8B | 0.2677 | 0.2813, 0.2777, 0.2756 | 0.9455 | 0.9433, 0.9450, 0.9437 |
| GLM-Z1-9B | 0.2627 | 0.2783, 0.2762, 0.2761 | 0.9469 | 0.9455, 0.9433, 0.9452 |
| R1-Distill-Qwen-14B | 0.2621 | 0.2782, 0.2698, 0.2738 | 0.9464 | 0.9421, 0.9443, 0.9450 |
| Qwen3-14B | 0.2614 | 0.2707, 0.2744, 0.2695 | 0.9477 | 0.9442, 0.9451, 0.9461 |
| Qwen3-32B | 0.2589 | 0.2687, 0.2718, 0.2700 | 0.9484 | 0.9465, 0.9451, 0.9454 |
| GLM-Z1-32B | 0.2560 | 0.2713, 0.2681, 0.2682 | 0.9480 | 0.9450, 0.9463, 0.9462 |
| Qwen3-32B + GLM-Z1-32B | 0.2530 | | **0.9496** | |

![Dot chart of single-seed and 3-seed MAP@3 for seven models from 7B to 32B, with seed spread as wide as a model-size step and the two-family 32B ensemble at 0.9496](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-8.webp)

R1-Distill-Qwen-14B's three seeds span 0.9421 to 0.9450, a **0.0029** spread, exactly as wide as the 3-seed gap between Qwen3-8B (0.9455) and Qwen3-32B (0.9484). How often would one seed have fooled him? His table is enough to answer. Take every pair of models, play every single-seed result of one against every single-seed result of the other, and count how often the winner disagrees with the 3-seed ranking.

```python
# tascj's published validation table: (3-seed loss, single-seed losses, 3-seed MAP@3, single-seed MAP@3)
from itertools import combinations, product
T = {
 "R1-Qwen-7B":  (.2716, [.2809, .2871, .2835], .9444, [.9426, .9428, .9421]),
 "Qwen3-8B":    (.2677, [.2813, .2777, .2756], .9455, [.9433, .9450, .9437]),
 "GLM-Z1-9B":   (.2627, [.2783, .2762, .2761], .9469, [.9455, .9433, .9452]),
 "R1-Qwen-14B": (.2621, [.2782, .2698, .2738], .9464, [.9421, .9443, .9450]),
 "Qwen3-14B":   (.2614, [.2707, .2744, .2695], .9477, [.9442, .9451, .9461]),
 "Qwen3-32B":   (.2589, [.2687, .2718, .2700], .9484, [.9465, .9451, .9454]),
 "GLM-Z1-32B":  (.2560, [.2713, .2681, .2682], .9480, [.9450, .9463, .9462]),
}
duels = wrong_loss = wrong_map = 0
for a, b in combinations(T.values(), 2):          # 21 pairs of models
    for i, j in product(range(3), repeat=2):      # 9 single-seed match-ups each
        duels += 1
        wrong_loss += (a[1][i] - b[1][j]) * (a[0] - b[0]) <= 0
        wrong_map  += (a[3][i] - b[3][j]) * (a[2] - b[2]) <= 0
print(f"{duels} single-seed duels")
print(f"wrong winner by loss : {wrong_loss} ({wrong_loss/duels:.0%})")
print(f"wrong winner by MAP@3: {wrong_map} ({wrong_map/duels:.0%})")
```

```console
189 single-seed duels
wrong winner by loss : 22 (12%)
wrong winner by MAP@3: 36 (19%)
```

One comparison in five picks the wrong model when judged by MAP@3, against one in eight by loss. That supports his advice to **trust loss over MAP@3** when they disagree, which he himself called "not a rigorous conclusion" when a reader pushed back. The reason is simple: MAP@3 only moves when a label changes rank, while the loss uses every probability. (The 3-seed ranking is itself noisy, so read these rates as rough.)

The table also prices each lever:

![Step chart of validation MAP@3 from one Qwen3-8B seed at 0.9440 through three seeds, 14B, 32B and a second 32B family at 0.9496](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-19.webp)

Averaging three seeds of an 8B model gains 0.0015 and lands at 0.9455. A single Qwen3-32B seed averages 0.9457. **Three seeds of an 8B are worth about one seed of a 32B**, with 24B parameters to run instead of 32B. Moving to 32B and then adding a second family pays a further 0.0041 in total. No step is large; the winner's skill was in telling that each one was real.

Multi-seed ensembles were also "much better" than multi-fold ones, so the final models trained on all the data. With that yardstick the public leaderboard had nothing to add, which is why one submission was enough. [Cross-validation done wrong](/blog/machine-learning/debugging-training/cross-validation-done-wrong) is the general version of this argument.

**Assessment.** This is the part I would copy first. It costs 3 times the training per experiment, which is why Chris Deotte, who knew the trick, skipped it: some of his 32B runs already took 36 hours for 5 folds on one A100. tascj made it affordable by dropping to **one fold and one epoch**. Three seeds on one fold is 3 runs; 5-fold cross-validation is 5 runs and still mixes seed noise with fold difficulty.

### 6.3 Training a 32B on one GPU

Training was full-parameter, not LoRA. The [release configs](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings/tree/main/configs/release) are almost boring:

| Setting | Value |
| --- | --- |
| Epochs, batch | 1 epoch, 32 rows (16 for the two auxiliary-loss models) |
| Learning rate | peak 1e-5; linear ramp over the first 10% of steps, linear decay after |
| Precision | bf16 weights, stochastic rounding on update, gradient checkpointing |
| Hardware (README) | GPU with 96 GB or more, host RAM of 144 GB or more; the writeup says one A100 80 GB also works |

The host RAM figure makes sense once you see where Adam lives. A 32B model in bf16 fills about 65 GB. Adam's two moment buffers would add another 130 GB at the same precision, and no single GPU holds that. `offload_adam`, built during the [WSDM Cup](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions), keeps both moments in pinned host memory. A hook that fires just before a layer's backward pass starts copying that layer's moments to the GPU. A second hook fires when the gradient is ready, runs the Adam step on the GPU, frees the gradient and ships the moments back. Transfers overlap with the rest of the backward pass, so little time is lost. [DeepSpeed ZeRO and offload](/blog/machine-learning/distributed-training/deepspeed-zero-and-offload) covers the idea at cluster scale.

**The three data formats.** The six final models are two families x three variants. Variant 0 uses the bold-markdown prompt above. Variant 1 uses plain text and spells each label out as `True`, newline, `Explanation: Misconception - WNB`. Variant 2 adds the auxiliary loss. Changing the format along with the seed is a cheap way to decorrelate ensemble members.

**The auxiliary loss.** Qwen3-235B-A22B-Thinking saw each training row **with its true label** and wrote a short justification, a job the README puts at 1 h 45 min on four A100s. In training, one extra suffix holds the true label plus that justification, and an ordinary next-token loss on it is added to the classification loss with weight 1. At inference the extra suffix is dropped, so it costs nothing. It showed "some improvement" for R1-Distill-7B and "minimal effect" on Qwen3-8B; he rates it marginal. Asking a model to explain a label it was given also teaches it to rationalise the wrong ones, and section 3 showed there are plenty. That may be why the gain was small.

### 6.4 Two 32B families on two T4s

The plan was six 32B models on hardware that cannot hold one in FP16.

- **Compute.** Short prefill-only workloads are dominated by `nn.Linear`. LMDeploy's W8A8 INT8 kernels sustained **40+ TFLOPS** on the T4 against ~20 for FP16. Every model was quantised with SmoothQuant (alpha 0.75), and ensemble validation was "almost identical". His [conversion script](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings/blob/main/sq_convert.py) sets one scale per input channel, `act_scale**0.75 / weight_scale**0.25`. Activations are divided by it and weights multiplied by it, so the product is unchanged while activation outliers shrink into INT8 range. [SmoothQuant and activation quantisation](/blog/machine-learning/edge-ai/llm-quantization-activations-smoothquant-kv-cache) explains the alpha.
- **Memory.** Even in INT8 a 32B model is about 32 GB against a T4's 16 GB. So only **2 transformer layers** ever sit on the GPU.

![Timeline of one T4: two layer slots alternate, one computing layer k over 640 rows while the other loads layer k plus 1 from disk](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-18.webp)

The core of the [notebook](https://www.kaggle.com/code/tascj0/map-submit) is this loop:

```python
# tascj, map-submit notebook, excerpt (inner arguments condensed)
for layer_idx in range(self.num_layers):
    for m_idx, (hidden_states, block_mask, position_embeddings) in enumerate(
        zip(hidden_statess, block_masks, position_embeddingss)
    ):
        hidden_states = curr_layer(hidden_states, block_mask, position_embeddings)
        hidden_statess[m_idx].copy_(hidden_states)

    with torch.cuda.stream(self.h2d_stream):
        next_layer_idx = (layer_idx + 1) % self.num_layers
        for k, v in self.layers_weights[next_layer_idx].items():
            next_states[k].copy_(v, non_blocking=True)
    torch.cuda.synchronize()
    # alternate
    curr_layer, next_layer = next_layer, curr_layer
    curr_states, next_states = next_states, curr_states
```

The outer loop walks **layers**, the inner loop walks **data**: 40 micro-batches of 16 rows all pass through layer k before anyone touches layer k+1. The GPU kernels are queued asynchronously, so while they run, a second CUDA stream copies the next layer's weights from a memory-mapped file into the spare slot. `synchronize()` waits for both, then the slots swap names. Batch size is what hides the disk: he needed 640 rows on Kaggle's slow storage and only 32 with local NVMe.

**Does the arithmetic work?** Each T4 handles 8,000 rows x 225 tokens = 1.8 million tokens. A dense 32B model needs roughly 2 FLOPs per parameter per token, so about 64 GFLOP each, or 1.15e17 in total. At 40 TFLOPS that is 48 minutes. He reports about **65 minutes** for 16,000 rows on both GPUs, so the disk really is mostly hidden. (The writeup does not say the 65 minutes is per model; this estimate implies it is.) Six models would take about 6.5 hours, inside the 9-hour limit. At FP16 speed they would not fit.

**What went wrong.** Kaggle's `/tmp` is copy-on-write with a cap, so deleted files free no space. Storing layer checkpoints there crashed his runs. The published notebook shows the workaround: layers 0 to 36 of Qwen3 go to `/kaggle/working`, layers 37 to 63 to `/tmp`. Only **4 of the 6** models made the final ensemble. The public notebook has cells for exactly four, variants 1 and 2 of each family, with the variant 1 cells commented out in the current version. If that matches the winning run, the plain variant 0 models never took part, and half of the winning ensemble carried the "marginal" auxiliary loss.

**Assessment.** The systems work is what turned "bigger is better" from a validation result into a submission. It transfers directly to offline batch scoring on small GPUs, where latency does not matter. It is useless for interactive serving, since a single row still has to wait for 64 layer loads. He was also reusing code: the kernels and streaming came from the WSDM Cup, which is why he dared to submit once, 5.5 hours before the deadline. Compare 3rd place, which got 72B onto the same T4s through vLLM CPU offload at 190 minutes a pass, and 10th, which used GPTQ 4-bit with vLLM.

**Why he beat rank 2 by 0.00029.** Not through a secret signal: the gap is about 5 rows moving from guess 2 to guess 1. What he did have was the lowest-variance estimate in the field, two strong 32B families, and no decision fitted to the public half. He told a commenter he had not studied other solutions closely but noticed that many teams trained for 2 or 3 epochs. On labels this noisy, one epoch leaves less time to memorise them. That is a hypothesis, not an ablation he ran.

## 7. 2nd and 3rd in depth

### 2nd: looking for remote job (HZM and Baiph), denoise with soft labels

2nd on both leaderboards. Their framing: an easy classification scored by a ranking metric, so labels are ambiguous and the job is to **denoise**.

![2nd place: a hard one-hot label versus a soft label averaged from four teachers](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-9.webp)

HZM's best private single model took four steps. Commercial LLMs (GPT-4, GPT-5, Claude Sonnet, Gemini, Seed, Doubao) wrote **80k** explanations for the 30-plus thin labels, each prompted with contrastive examples of the same misconception on the same and a different problem, under both `True_` and `False_`. Four teachers (Phi-4-reasoning-14B, Qwen3-32B, Mistral-12B, Qwen2.5-72B) trained on train.csv labelled that data, and their 5-fold out-of-fold averages became soft labels for the real rows. Qwen3-14B then trained with a modified TRL `SFTTrainer`: generation loss on the hard label letter plus cross-entropy between option-token logits and the soft label, over all 65 options lettered A to BM. Fold-0 CV 0.955, public 0.950, private 0.946. New to soft targets? Start with [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals).

Baiph merged to 37 classes, had DeepSeek write a one-line description of every misconception as lettered options, and showed the question's four choices. A nuance the summaries miss: his table puts the three models trained on the 80k synthetic data in "submission 2" and his non-synthetic members in "submission 1 (best)"; the team writes that extra data plus distillation helped single models "but there is no benefit after fusion". The final fusion was four 37-class and four 65-class models at equal weight, all cast as multiple-choice generation so vLLM could serve them in time.

**What Baiph's table shows.** He published every member with its training data, which allows two like-for-like comparisons:

| Model, training split | Without 80k rows (public / private) | With 80k rows and distillation (public / private) | Private change |
| --- | --- | --- | --- |
| Qwen2.5-32B-AWQ, fold 1 | 0.948 / 0.944 | 0.949 / 0.947 | +0.003 |
| Qwen3-14B-AWQ, fold 1 | 0.948 / 0.943 | 0.950 / 0.945 | +0.002 |

His best single model of all was QwQ-32B with the extra data: 0.949 public, **0.948 private**, in 40 minutes. On the public board the seven models are packed between 0.948 and 0.950 and look interchangeable. On private they spread from 0.943 to 0.948, and the three trained on extra data average 0.9467 against 0.9445 for the other four.

**The loss, in code.** HZM's [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd) prints the trainer. Its core is five lines (condensed here):

```python
# HZM, SFTChoiceTrainer.compute_loss, condensed from the 2nd-place writeup
loss = outputs.loss                                  # ordinary next-token loss on the hard letter
logits_target = shift_logits[i][target_idx][target_token_id]   # 65 option tokens, one row i
logits_target = torch.stack(all_rows_of_logits_target)
soft_loss = F.cross_entropy(logits_target, inputs["soft_label"])
loss = loss + soft_loss
```

The hard loss competes over the whole vocabulary and teaches the model to answer with a letter. The soft loss looks at only the 65 option tokens at the answer position and compares them with the averaged teacher distribution. Both have weight 1, so a row whose tag disagrees with four teachers gets pulled in two directions and ends up in between. That is the intended denoising.

**Assessment.** The soft labels carry this solution, not the 80k rows by themselves; section 9 lines up the evidence from five teams. The cost is high: four teachers, one of them 72B, trained once on everything and again in 5 folds, plus API bills for 80k generations. The team's own caveat is the most useful line in the writeup: the gain on single models vanished after fusion. Both tricks reduce variance, so an ensemble has already collected most of what distillation offers. If you can serve only one model, copy this recipe. If you can serve eight, spend the effort elsewhere. Against the winner, the trade is data and teachers in place of 32B fine-tuning and custom inference, for a private score 0.00029 lower.

### 3rd: monsaraida & Masaya, the public leader

**monsaraida** trained a LoRA Qwen3-14B sequence classifier, chosen over ten bases including gemma-2-9b, three maths models, Mixtral-8x7B and a pruned gpt-oss. Showing **all choices plus the selected one** gained over +0.001; a per-question "common mistakes" hint list, +0.0003. A 65-class main head shared training with True/False, Category and 36-class misconception heads. Against noise: **R-Drop** (over +0.001 CV), **AWP** (slight), **EMA** (stability). On the T4, fp16 instead of bf16 was 2x faster and dropping max-length padding another 2x, so **4x**, spent on more ensemble members; a second stage re-inferred the least confident 50%.

**Masaya** used CausalLMs that answer with a letter from **only that question's options** (Correct, Neither, its 2 to 4 misconceptions), True/False added back by rule: +0.002 to +0.003 and about 3x faster. Listing the other answer choices added +0.003 to +0.004. LoRA r=16, alpha 32, all seven projections, 2 epochs, LR 1e-4.

| Model | CV (fold 0) | Public | Private | Inference |
| --- | --- | --- | --- | --- |
| Qwen2.5-14B-AWQ | 0.9469 | 0.943 | 0.942 | 30 min |
| Qwen2.5-32B-AWQ | 0.9498 | 0.949 | 0.944 | 60 min |
| Qwen2.5-72B-GPTQ | n/a | 0.950 | 0.946 | 190 min |
| Qwen2.5-72B-GPTQ with EMA | n/a | 0.950 | **0.948** | 190 min |
| Qwen2.5-32B-AWQ, no choices in prompt | 0.9474 | 0.945 | 0.941 | 60 min |

![3rd place: private score against inference minutes from 14B to 72B](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-10.webp)

The 72B was merged, GPTQ-quantised and CPU-offloaded, and only low top-1-probability rows went to it, cutting its time to about an hour. The EMA 72B was the best private single model and was left out because its public score looked weaker: the public-LB trap the winner avoided.

![The effect of listing the other answer choices, for a 32B and a 72B model, on public and private scores](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-21.webp)

The table leaves out one row worth seeing: the 72B **without** choices scored 0.946 public and 0.940 private. So listing the other options was worth +0.004 public for both sizes, and on private +0.003 for the 32B and **+0.006** for the 72B. Without the options the 72B was no better than the 32B. This is the cleanest ablation any top team published, because it changes one line of the prompt and repeats on two models. A misconception such as `Longer_is_bigger` is only visible next to the shorter number that was the right answer.

**What the slides add.** Both members presented the solution at a Kaggle meetup, and the [slides](https://speakerdeck.com/monsaraida/kaggle-map-3rd-place) are richer than the writeup:

| Final ensemble member | Stage | CV | Public | Private |
| --- | --- | --- | --- | --- |
| Qwen2.5-32B CausalLM (Masaya) | all rows | 0.949 | 0.949 | 0.944 |
| Qwen2.5-72B CausalLM, AutoRound to GPTQ format | Masaya's pipeline | | 0.950 | 0.946 |
| Qwen2.5-32B CausalLM + EMA (joint) | Masaya's pipeline | 0.950 | 0.951 | 0.945 |
| Three Qwen3-14B multi-task classifiers (monsaraida) | all rows, then the least confident 50% | 0.948 to 0.949 | 0.949 to 0.950 | 0.944 to 0.945 |
| **Ensemble** | | | 0.954 | **0.948** |

- **The complicated version lost.** Their public-best submission ran **11 models** with extra passes on hard samples: 0.95443 public, 0.94860 private. The simpler blend above scored 0.94866. Weeks of cascade engineering bought public rank 1 and nothing on private. Deotte's pyramid, built on the same idea, also dropped.
- **They skipped synthetic data on purpose.** Masaya reasoned that the task was closed (same questions, same labels) and that matching the style of real answers would be hard.
- **Scale of the search.** monsaraida counts about 2,000 trained variants, about 6 million lines of largely duplicated generated code and about 300 hours of his own time, using GPT-5 for design and Cursor for implementation. tascj, by contrast, submitted once.

**The threshold.** Masaya sent a row to the 72B when the smaller models' top probability was below **0.95**. Raising it to 0.98 cost much more time for a "minimal" gain, so 0.95 kept the pass to 1 to 1.5 hours.

**Assessment.** Three things carried the gain: the choices line, the per-question label list, and merging two people whose models failed differently. The regularisers (R-Drop, AWP, EMA) add about 0.001 of CV each at best, below the seed noise tascj measured, though EMA was worth +0.002 private on the 72B in a single run. The prompt changes cost nothing and transfer anywhere the model is judging a choice: always show it the alternatives. The letter-to-label mapping per question is less portable, and Masaya reports that keeping a fixed letter per label did not work.

## 8. Ranks 4 to 10, one by one

For each team: what they built, how it ran, why it fit this data, and what it bought. All seven finished within 0.00034 of each other on private, so "what it bought" is the team's own ablation, not a ranking argument.

### 4th: THLUO, a pointwise reranker that reads examples

**What.** A solo entry built around one strong single model: a **pointwise Yes/No reranker**, borrowed from the Eedi 1st place, that judges one candidate diagnosis at a time.

![4th place: the prompt_v2 ladder](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-11.webp)

**How.** Labels were cut from 65 to 37 by rule, then to the 4 to 6 candidates each question shows in train. Each prompt holds one candidate and asks "Does this diagnosis is correct? (Yes/No)"; all candidates of a row share a batch, with cross-entropy over their Yes logits. The distinguishing idea, **prompt_v2**, puts up to 6 real explanations for *every* candidate into the prompt. Backbone Qwen3-Reranker-8B, distilled from Qwen2.5-Math-72B, served with vLLM; the QuestionId 31778 rows were fixed in train.

**Why it worked.** A student's sentence is easier to judge against real examples of each misconception than against a bare label name, and pointwise scoring never wastes capacity on labels the question cannot take.

**What it bought.** Distillation and the few-shot prompt together moved CV from 0.9473 to 0.9493 and private from 0.943 to 0.946, at the cost of inference rising from 40 minutes to 4 hours. His best single model (full data, 2 epochs) scored 0.949 private, above his final blend (0.94835), because the Qwen3-32B-AWQ partner was weaker on private. Retrieving *similar* explanations instead of random ones, chain of thought, and a listwise ranker all failed. [Reranker models](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies) covers pointwise versus listwise.

**The full ladder.** THLUO reported five decimals, which makes his the best-resolved ablation in the top 10:

![Step chart of the 4th place private score from 0.94270 to 0.94873 across four changes, then down to 0.94835 for the blend](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-22.webp)

| Step | CV | Public | Private | Inference |
| --- | --- | --- | --- | --- |
| Prompt v1, 1 epoch | 0.9473 | 0.94419 | 0.94270 | 40 min |
| + distillation from Qwen2.5-Math-72B | 0.9480 | 0.94674 | 0.94502 | 40 min |
| + prompt v2 (examples per candidate) | 0.9493 | 0.94875 | 0.94617 | 4 h |
| + train on all data | | 0.95014 | 0.94737 | 4 h |
| + second epoch | 0.9499 | 0.95120 | **0.94873** | 4 h |
| Prompt v1, Qwen3-32B-AWQ, distilled, all data | 0.9502 | 0.94955 | 0.94655 | 2.5 h |
| Final blend of the last two | 0.9518 | 0.95211 | 0.94835 | 6.5 h |

Read down the private column. Distillation gave **+0.00232 at no inference cost**, the largest single step. The few-shot prompt everyone remembers gave +0.00115 and made inference six times slower. Training on the last 20% of the data gave +0.00120 and a second epoch +0.00136. His CV ranked the 32B above his 8B; private ranked it 0.00218 below.

**The last-minute accident.** The version trained for two epochs on all data overflowed to NaN when converted to float16, because vLLM on a T4 has no bfloat16. With the deadline close, he took the 2-epoch model from local validation, added the validation fold and trained 2 more epochs. That patched model is his best. Deotte's fix for the same problem was to keep the weights in bf16 and run only the arithmetic in fp16.

**Why the candidates must share a batch.** He explains in the comments that the loss is a softmax over one row's 4 to 6 candidates, so all of them must be present. Packing several rows per batch did not help; he suspects that groups of different sizes produce losses on different scales.

**Assessment.** An excellent single model on 8B parameters. Alone it would have placed 3rd (0.94873, between 0.94890 and 0.94866). Its weakness is cost: 4 hours for one 8B model, because each candidate is a separate long prompt. The winner's packed suffixes solve the same scoring problem with one prefix. Combining the two, examples in the prefix plus packed suffixes, is the experiment I would most like to see.

### 5th: Naoism, diversity over a best model

**What.** No member above 14B; the thesis was that the remaining errors sit in rare `True_Misconception` rows and ambiguous explanations, and any one model's quirks bias exactly those.

![5th place: six members, two label schemes, one ensemble above all of them](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-12.webp)

**How.** Six members (Gemma2-9B twice, Qwen2.5-14B twice, Qwen3-8B, DeepSeek-Math-7B) mixed **37- and 65-class heads** on purpose, each with its own prompt; two were **unmodified public notebooks**. CV used StratifiedGroupKFold grouped by explanation text with spaces and periods removed, because identical explanations inflated scores. Once single models reached ~0.947 public, CV and LB stopped correlating, so membership was picked on public LB with near-uniform weights.

**Why it worked.** Averaging probabilities from models that err differently cancels idiosyncratic mistakes on ambiguous rows, which is where the points were.

**What it bought.** Every member scored 0.938 to 0.943 private; the ensemble scored 0.94830. He calls the public-LB selection a gamble that paid.

**The member table.** From the [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution):

| Member | Classes | Training | Public | Private | Weight |
| --- | --- | --- | --- | --- | --- |
| Gemma2-9B | 37 | LoRA | 0.946 | 0.943 | 0.25 |
| Qwen2.5-14B, augmented data | 37 | QLoRA | 0.946 | 0.943 | 0.25 |
| Gemma2-9B | 65 | QLoRA | 0.947 | 0.942 | 0.25 |
| Qwen2.5-14B | 37 | QLoRA | n/a | n/a | 0.1 |
| Qwen3-8B (public notebook) | 65 | full FT | 0.942 | 0.938 | 0.1 |
| DeepSeek-Math-7B (public notebook) | 65 | QLoRA | 0.944 | 0.940 | 0.25 |

The best member scores 0.943 and the blend 0.948: **about +0.005 from averaging alone**, the largest ensemble gain in the top 10. Compare 8th place, whose fifty models score 0.944 to 0.946 each and blend to the same 0.948. Naoism's members are weaker but come from three model families, two label schemes and several authors.

**The augmentation.** For the thin `True_Misconception` labels he sampled 10% of the rows where a wrong answer came with a named misconception, changed only the chosen answer to the correct one, and relabelled the row `True_Misconception`. It went into one member. He calls the accuracy gain minimal and keeps it for diversity.

**Assessment.** The cheapest gold here, and the least reproducible decision process. He refused a 0.949 single model because it did not lift the public blend, ignored CV for ensembling, and says himself that he is "not certain" the diversity hypothesis was right. With seed noise near 0.002, picking on public could easily have gone the other way, as it did for 15th. What protected him was restraint: few members and near-equal weights leave little room to overfit. The transferable part is the averaging of unlike models, not the way they were chosen.

### 6th: Manan Jhaveri, the "Qwen-semble" and recycled duplicates

**What.** A pure 37-label classification ensemble whose best idea was in the data, not the model.

![6th place: conflicting duplicates dropped, pseudo-labelled, added back](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-13.webp)

**How.** QLoRA (rank 128) sequence classifiers on Qwen3-Embedding-8B, Qwen3-14B and Qwen2.5-14B, max length 160. Conflicting duplicates (same answer and explanation, different labels) were dropped, then **pseudo-labelled by the ensemble and added back**. About 50 rule-based augmentations per category (digits for words, "plus" to "+", typos) and 100 to 120 GPT-4o rows for each of the 10 rarest labels filled the tail.

**Why it worked.** A duplicate with two labels teaches the model nothing but confusion; one consistent label from an ensemble turns it into signal.

**What it bought.** Best single 0.949 public with the pseudo-labelled duplicates. A 0.945 member trained on augmentation looked weak alone, yet removing it always hurt; ~10k augmentations, 65 labels and focal loss did not help.

**The data ladder.** The [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution) lists seven members:

| Member | Data | Public |
| --- | --- | --- |
| Qwen3-Embedding-8B | deduplicated | 0.946 |
| Qwen3-14B | deduplicated | 0.947 |
| Qwen2.5-14B | deduplicated | 0.947 |
| Qwen3-Embedding-8B | + augmented | 0.945 |
| Qwen3-Embedding-8B | + pseudo-labelled duplicates + synthetic | **0.949** |
| Qwen3-14B | + pseudo-labelled duplicates + synthetic | 0.948 |
| Qwen3-14B, same recipe, **new seed** | same | 0.943 |

The cleaned data is worth +0.003 on the 8B and +0.001 on the 14B. Then look at the last row. The same recipe with a different seed fell by 0.005, more than any technique in the table gained. Adding that poor model to the blend still gave his best public and private scores.

**What the repository shows.** The [code](https://github.com/mananjhaveri/MAP-Charting-Student-Math-Misunderstandings-6th-place-solution) (MIT) contains something the writeup does not describe. The "augmented" rows are not just reworded. Each one also **swaps the student's answer for another option**:

```python
# Manan Jhaveri, src/train.py (MIT), excerpt from get_aug_samples
for idx, row in train_df.iterrows():
    for opt in questionwise_options[row["QuestionId"]]:
        if opt == row["MC_Answer"]:
            continue
        new_row = dict(row)
        new_row["MC_Answer"] = opt
        new_row["is_correct"] = 1 if row["is_correct"] == 0 else 0
        aug_df.append(new_row)
```

For every training row the loop makes one copy per remaining option, keeps the explanation and the 37-class label, and flips the correctness flag. Later the text gets one small edit (such as "+" to "plus") and 50 copies per label are sampled.

![One wrong answer fans out into three copies with other options; the code stamps all three as correct although only one is](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-23.webp)

The intent is sensible: the misconception lives in the explanation, so the label should survive a change of answer. But the flip is wrong in one case. When a **wrong** answer is swapped for **another wrong** answer, the row still gets `Correct: Yes`. With three wrong options per question, two of the three copies made from a wrong answer carry a false flag. I cannot tell whether it hurt. It may be part of why the augmented model scored 0.945 alone, and why it was different enough to help the blend.

**Cost.** The solution document in the repository gives 3 epochs at batch size 12, learning rate 1.5e-4 for the 8B and 6e-5 for the 14B, 3.5 hours per 8B run and 5 to 6 hours per 14B run on an A100, and 15 to 20 hours of his own time per week.

**Assessment.** Relabelling contradictory rows is the idea to steal. It is cheap, it targets exactly the noise measured in section 3, and it needs no external data. 2nd place reached the same goal with soft labels for every row. The hard version is simpler but throws away the ambiguity, since a row that is truly 60/40 becomes 100/0. How much of the +0.003 came from the duplicates and how much from the 1,000 or so synthetic rows is unknown, because he only tested them together.

### 7th: S T I T Y, label-token logits and 50k synthetic rows

**What.** Five members, three pipelines, one formulation: give every label a token and train cross-entropy **directly on those token logits**.

![7th place: label-token logits and the synthetic funnel](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-14.webp)

**How.** Only the question's relevant candidates went into the prompt. For every (True/False, question, misconception) group with 5 or more rows, GPT-4.1 or GPT-5-mini wrote new explanations from 3 real references: ~200,000 generated, ~50,000 used unfiltered ([dataset](https://www.kaggle.com/datasets/isakatsuyoshi/map-synthetic-dataset)). Targets mixed 50% original label with 50% out-of-fold Qwen2.5-32B soft labels, so the synthetic labels were never trusted outright. Members: Gemma-2-9B, Qwen2.5-32B-AWQ, R1-Distill-Qwen-32B and sinchir0's full-FT Qwen3-8B.

**Why it worked.** Label-token logits score like a classifier head but run at vLLM generation speed, which bought ensemble room on the T4s.

**What it bought.** Synthetic data gave +0.002 to +0.005 LB on a Gemma2-9B baseline and mixed results elsewhere; the Gemma plus Qwen-32B pair reached 0.952 public, 0.948 private.

**The experiment that explains synthetic data.** The best evidence is not in the writeup. It is in team member yukichi's [slides](https://speakerdeck.com/yukichi0403/map-7thplacesolution) (Japanese), which test the same 50,000 rows on the same Qwen2.5-Math-7B:

| Training data | Public | Private |
| --- | --- | --- |
| Competition rows only | 0.94664 | 0.94196 |
| + 50k synthetic rows with their intended labels | 0.94112 | **0.93823** |
| + 50k synthetic rows, **relabelled by a 32B teacher** | 0.94993 | **0.94613** |

The same sentences **lost 0.0037** with one set of labels and **gained 0.0042** with the other. The team found the cause by running a model trained on real data over the synthetic rows: against the intended labels it scored a MAP@3 of only about 0.7. GPT had written textbook examples of each misconception, while the human raters are messier than any definition. The teacher translated the clean rows into the raters' dialect.

The recipe: train Qwen2.5-32B on the competition data; use its out-of-fold predictions for real rows and its predictions for synthetic rows; then train the student with half ordinary cross-entropy and half distillation loss. The writeup adds that for external rows only the teacher's output was used.

**The final members,** also from the slides:

| Member | Synthetic data | Public | Private |
| --- | --- | --- | --- |
| Qwen2.5-32B, no misconception descriptions | yes | 0.94968 | 0.94708 |
| Gemma2-9B, no descriptions | yes | 0.95038 | 0.94646 |
| Qwen2.5-32B, with descriptions | yes | 0.94940 | 0.94625 |
| Gemma2-9B, with descriptions | yes | 0.95059 | 0.94528 |
| R1-Distill-Qwen-32B | no | 0.94894 | 0.94494 |
| R1-Distill-Qwen-32B | yes, only rows the teacher agrees with | 0.95080 | 0.94585 |
| Qwen3-8B, full FT | no | 0.94824 | 0.94536 |

The descriptions were one-sentence explanations of each misconception, written by Claude from examples. Both private comparisons go **against** them, by about 0.001, which is within noise.

**Two implementation details worth more than an ensemble member.** sinchir0, who shared his [training code](https://github.com/sinchir0/map-charting-student-math-misunderstandings), reports +0.005 on both CV and LB from using **existing single tokens** (symbols such as ■ and □) as labels in place of newly added special tokens. A new token starts with an untrained embedding and output row, and 36,000 examples spread over 65 labels is little data to learn it. He also reports +0.007 to +0.008 from keeping a checkpoint slightly **later** than the lowest eval loss. That is the opposite advice to the winner's "trust loss". The two can coexist: tascj compares finished models, while sinchir0 is choosing when to stop one.

**Assessment.** The most instructive solution after the winner's. The label-token trick is now standard practice, and 8th used the same symbols. The lasting lesson is the 0.7 check: before training on generated data, score it with a model trained on real data. If they disagree, the generator's idea of the label is not your annotators' idea, and more rows will make things worse.

### 8th: Takashi Someya, the hidden options rebuilt

**What.** Fifty CausalLMs whose prompts show something the data hid: the other answer choices.

![8th place: the reconstructed answer options and single-token labels](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-15.webp)

**How.** He recovered each question's a to d options from student explanations and rewrote questions as "Which number is the greatest? (a) 6 (b) 6.2 (c) 6.079 (d) 6.0001". Labels became 65 single-token symbols. LoRA r 16 on Qwen2.5-7B, Qwen2.5-14B-AWQ, Qwen3-8B and Qwen3-14B-AWQ; batch size and learning rate swung CV so much that he grid-searched them. About 30,000 gpt-5 and o3 rows targeted cells with low out-of-fold MAP. Final: 10 settings x 5 folds.

**Why it worked.** A misconception is a wrong choice made for a reason; seeing the distractors lets the model compare what was picked with what was not.

**What it bought.** Each member scored 0.944 to 0.946 private, the ensemble 0.948; synthetic data at most ~0.001. The LB-best ensemble beat the CV-best on private.

**The ten settings.** All ten scored 0.949 public, so his [table](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution) sorts them by private and by whether they used synthetic rows:

| Backbone | Without synthetic (private) | With synthetic (private) |
| --- | --- | --- |
| Qwen2.5-7B | not reported | 0.944, 0.945, 0.946 |
| Qwen2.5-14B-AWQ | not reported | 0.946 |
| Qwen3-8B | 0.945 | 0.944, 0.945, 0.946 |
| Qwen3-14B-AWQ | 0.945 | 0.945 |

On the two backbones where he ran both, synthetic data changed nothing. He used the intended labels, with no teacher relabelling, and that fits what the 7th-place team measured. A 7B model matching a 14B also says that size was not his limit.

**Training details.** 3 epochs of AdamW, batch size 12, learning rate 2e-4, cosine schedule, LoRA r=16 and alpha=16, on a single RTX 6000 Ada. Changing LoRA rank or alpha did nothing useful; small changes in batch size or learning rate caused "large swings". Given the winner's seed numbers, some of those swings were probably seeds.

**Assessment.** Targeting synthetic rows at weak cells, chosen by low out-of-fold MAP or low count, is the right way to spend a generation budget, and it still bought at most 0.001. The gain that counts is the rebuilt option list, which 3rd place priced at +0.003 to +0.006 private. Fifty models is a brute-force answer to seed noise: 10 settings x 5 folds blend to 0.948, only 0.002 above the best member. The winner got further with four.

### 9th: kanto-kaggler, two 32B families and AWQ

**What.** The simplest strong recipe in the top 10: two 32B CausalLMs, 5 folds each, plain logit average.

![9th place: AWQ at one sixth of the time, and the two-family gain](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-16.webp)

**How.** Built on sinchir0's notebook: 65 added label tokens, QLoRA with the head and label embeddings trainable. Qwen2.5-32B-Instruct (r 32) and R1-Distill-Qwen-32B (r 64), 2 epochs on a Colab A100. Known annotation errors were fixed by row id. Inference ran in vLLM at 460 minutes for 10 models.

**Why it worked.** Two strong families disagree more usefully than two seeds of one; quantisation choice decided whether ten 32B models fit at all.

**What it bought.** Each family's 5 folds scored 0.946 private; both together 0.948. Moving from bitsandbytes to AWQ kept accuracy at about one sixth of the time, and swapping in two 72B models scored *below* ten 32Bs.

**The results table** from the [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/9th-place-solution):

| Model | Valid (fold 0) | Public | Private |
| --- | --- | --- | --- |
| Qwen2.5-32B, one fold | 0.950182 | 0.946 | 0.944 |
| Qwen2.5-32B, 5 folds | | 0.950 | 0.946 |
| R1-Distill-Qwen-32B, one fold | 0.947956 | 0.948 | 0.945 |
| R1-Distill-Qwen-32B, 5 folds | | 0.950 | 0.946 |
| Both, 10 models | | 0.950 | **0.948** |

Two readings. Fold 0 ranked the two backbones one way and both leaderboards ranked them the other. And the second family added **+0.002 private while the public score did not move**, so a team selecting on public would have dropped it.

**What the public code and article add.** Team member Rick published an [article](https://zenn.dev/mkj/articles/1f374627377474) (Japanese) and a [repository](https://github.com/tomokazu-rikioka/kaggle_map) of about 30 numbered experiments: full fine-tunes of 7B to 9B models first, then LoRA on 14B, four pointwise-reranker attempts, several rounds of soft-label training, then the 32B folds that shipped. Each fold took 220 minutes on the A100. He also tested the soft-label idea at equal size, a 32B student learning from a 32B teacher on the same rows: no change on public, +0.001 on private. Mixing five 32B and two 72B models scored below ten 32Bs, and a 72B pass took about 150 minutes.

**The trap with new tokens.** This team added 65 special tokens, the approach sinchir0 found worse. They made it work by training those rows explicitly: `modules_to_save=["lm_head"]` for the output side and `trainable_token_indices` for the 65 new embeddings. The article warns that without this LoRA leaves the new tokens at their random start and training does not progress.

**A detail others skipped.** The labels `Wrong_Fraction` and `Wrong_fraction` are the same misconception with different capitals, used by different questions. They merged the two for training and restored the right spelling by QuestionId afterwards. 15th tried the same and saw no gain.

**Assessment.** Proof that a plain recipe with two strong families reaches gold, 0.00118 behind the winner. The prompt has no options and no candidate list, and the article says adding them lowered accuracy, the opposite of 3rd's result. With 65 labels in the output layer the model may already have learned each question's options from 36,000 rows, though that does not explain why 3rd gained. AWQ made it possible: at bitsandbytes speed the ten models would have needed about 46 hours.

### 10th: Liwen Zheng, a classifier head served by vLLM

**What.** Fifteen 65-class classifiers (5 folds x Qwen3-Reranker-8B, Qwen3-Embedding-8B, Qwen2.5-32B), a first medal.

![10th place: backbone in vLLM embed mode, head outside](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-17.webp)

**How.** Loss mixed focal loss with label-smoothed cross-entropy, with **per-class weights switched on only after the first ~33% of steps**. For serving, the merged 32B backbone was split from its head, GPTQ-quantised to 4 bits, run in vLLM with `task="embed"` and last-token pooling, and the FP16 head applied outside. Members were blended on logits.

**Why it worked.** Classification heads are accurate but usually slow on T4s; embed mode gives them vLLM's batching. The delayed weights stop rare classes from destabilising early training.

**What it bought.** One 8B 0.942 private, 8B x 5 folds 0.946, all fifteen 0.948. Pointwise and listwise rerankers on top did not help.

**The results ladder** from the [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/10th-place-solution):

| Setting | Public | Private |
| --- | --- | --- |
| One 8B model | 0.946 | 0.942 |
| Two 8B backbones x 5 folds | 0.950 | 0.946 |
| Qwen2.5-32B x 5 folds | 0.950 | 0.947 |
| All 15 | 0.951 | **0.948** |

Averaging ten 8B models gained 0.004 private. Five 32Bs then beat ten 8Bs by 0.001, and mixing sizes added one more. Folds do for him what seeds did for the winner.

**The split, in code.** The serving trick is small enough to show (condensed from the writeup):

```python
# Liwen Zheng, condensed from the 10th-place writeup
base_model, classifier_head = full_model.model, full_model.score   # split once, offline
# ... GPTQ-quantise base_model to 4 bits, keep classifier_head in FP16 ...
llm = LLM(model=quantized_path, quantization="gptq", dtype="half", task="embed",
          override_pooler_config={"pooling_type": "LAST", "normalize": False})
emb = np.stack([np.array(o.outputs.embedding) for o in llm.embed(prompts)])
logits = classifier_head(torch.from_numpy(emb).to("cuda"))
```

vLLM believes it is serving an embedding model. `LAST` pooling returns the final token's hidden state, exactly what a sequence classifier feeds its head, and `normalize: False` is essential because unit-length vectors would throw away the scale the head was trained on. HZM of 2nd place commented that he had tried the same idea and failed.

**The loss.** 70% focal loss (gamma 2) and 30% cross-entropy with 0.1 label smoothing are the defaults in the code he posted in the comments. The "warmup" of the class weights is a switch, not a ramp: the code returns no weights until a third of the steps have passed, then applies them in full. Early on, then, a label with a single row cannot dominate the updates.

**The published notebook does something extra.** The writeup describes a weighted logit blend with weight 2 for each 32B fold. The [public notebook](https://www.kaggle.com/code/zhengliwen/map-final-clean) instead scores each label as 0.6 x weighted probability + 0.3 x agreement (the weighted share of models that list the label) + 0.1 x the highest single-model probability. That function comes from a popular community ensemble, and 6th used it too. The 2:1 weights match the writeup; the blend formula does not. If you reproduce this solution, test both.

**Cost.** The 8Bs trained on one RTX 4090. A 32B fold took about 5 hours on two 40 GB L20s, or 3 on two A100s.

**Assessment.** A first medal, solo, and the most reusable engineering after the winner's. Any fine-tuned classifier with an LLM backbone can be served this way today without patching vLLM. The modelling is ordinary by comparison, and he says as much: "clean splits + balanced training + many modest models beat heavier pipelines". Focal loss is the weakest link. 6th and 15th tried it without benefit and he shows no ablation.

## 9. Across the top 10: what actually paid

Single ablations are noisy here, but several teams tested the same ideas independently. Lined up, they agree more than the writeups suggest.

### Soft labels, not synthetic text

![Bars of private score change in matched comparisons: soft-label recipes gain between 0.001 and 0.0042, hard-labelled synthetic rows gain nothing or lose 0.0037](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-24.webp)

| Team | Student, teacher | Extra rows? | Labels on them | Private change |
| --- | --- | --- | --- | --- |
| 7th | Qwen2.5-Math-7B, no teacher | 50k synthetic | intended (hard) | **-0.0037** |
| 8th | Qwen3-14B, no teacher | up to 30k synthetic | intended (hard) | 0.000 |
| 9th | 32B, 32B teacher | none | soft on real rows | +0.001 |
| 2nd | Qwen3-14B, four teachers | 80k synthetic | soft | +0.002 |
| 4th | Qwen3-Reranker-8B, 72B teacher | none | soft on real rows | +0.0023 |
| 2nd | Qwen2.5-32B, four teachers | 80k synthetic | soft | +0.003 |
| 7th | Qwen2.5-Math-7B, 32B teacher | 50k synthetic | soft | **+0.0042** |

12th place adds a range: distilling 72B teachers into 14B students on real rows was worth +0.003 to +0.005, without naming the metric.

Three patterns stand out. Synthetic rows with their intended labels never helped on private in these comparisons. Soft labels always did, even with no new rows. And the gain is larger when the teacher is clearly stronger than the student: +0.0042 for a 7B taught by a 32B, +0.001 for a 32B taught by a 32B. This also settles an apparent contradiction in the writeups. Synthetic data "worked" for 2nd and 7th because they relabelled it, and it "failed" for 12th, 13th and 18th, none of whom describes relabelling it. These are different models and settings, so treat it as strong circumstantial evidence, not a controlled trial.

### Everything else, priced

| Technique | Best evidence | Private gain | My reading |
| --- | --- | --- | --- |
| Show the other answer choices | 3rd, on 32B and 72B | +0.003, +0.006 | real and free; 9th, 12th and 15th saw none |
| Average 5 folds of one model | 9th | +0.001 to +0.002 | reliable; the first thing to buy |
| Average unlike models | 5th: 0.943 to 0.948 | about +0.005 | reliable; grows with how different the members are |
| Add a second strong family | 9th; 1st saw +0.0012 in validation | +0.002 | better than more seeds |
| Few-shot examples per candidate | 4th | +0.00115 | real, but 6x the inference time |
| 8B to 32B | 1st: +0.0029 in validation (3 seeds) | n/a | real, but only visible with several seeds |
| 32B to 72B | 3rd: +0.002; 13th: no gain | 0 to +0.002 | rarely worth 3x the time |
| Cascade to big models on hard rows | 3rd's 11-model version, 18th | none | wins on public, not on private |

The cascade result deserves a thought. Sending uncertain rows to a bigger model works when uncertainty means "this needs more capability". Here it mostly meant "the annotators themselves would disagree", and a 72B cannot predict a coin flip. That is my explanation, not something either team tested.

Every row sits below or near the ±0.002 that one seed can move a score. That is the best argument for the winner's method: with a noise floor this high, the scarce resource is not ideas but the ability to tell which ones work.

## 10. Ranks 11 to 20

**12th, Eisuke Okuda (gold): the teacher is the solution.** He fine-tuned Qwen2.5-72B-Instruct and Qwen2.5-Math-72B as sequence classifiers (QLoRA r=64, 4 folds, 2 epochs), then distilled them into five Qwen2.5-14B students that differ only in the weight of the distillation loss, all with EMA at decay 0.999 and 3 epochs. The students run without quantisation headaches and carry the 72Bs' knowledge, a neat answer to the T4 limit. Distilling further down, into a 1B encoder, scored 0.002 to 0.004 worse. His other idea was a rubric prompt that has an LLM score each explanation for relevance, reasoning and errors. It was meant to generate `True_Neither` samples and failed at that. But MAP@3 differed across the score groups, so he used the score to **rebuild the CV split** and balance difficulty between folds. *Assessment:* the best cost-to-score ratio among the 14B teams. It also contradicts 3rd place: adding the answer choices did not help him.

**13th, iws (gold by 0.00002, public 3rd): choose models without the leaderboard.**

| Model | Task | Public | Private |
| --- | --- | --- | --- |
| Qwen3-14B-Base, two seeds | classification | 0.949, 0.948 | 0.943, 0.944 |
| Qwen3-32B, two seeds | listwise choice | 0.949, 0.948 | 0.943, 0.943 |
| Qwen2.5-72B, two seeds | listwise choice | 0.947, 0.949 | 0.945, 0.945 |
| **Ensemble** | | 0.952 | **0.947** |

Public ranks these almost at random; private clearly prefers the 72B. He trained on all rows with no validation split, so he compared approaches on **held-out synthetic data**, where listwise models consistently won, and gave them a little more weight (1.0 against 0.9). After the deadline he found that Qwen2.5-32B matches the 72B, so the 72B's advantage over Qwen3-32B was about the family, not the size. *Assessment:* a synthetic holdout is a creative yardstick, though 7th's slides show how far such data can sit from the real labels, and he notes its weak correlation with the leaderboard. A useful detail for anyone serving Qwen2.5-72B on two GPUs: the MLP width of 29,568 was padded to 29,696 so that vLLM could split the quantised tensors.

**15th, You've Already Won: gold thrown away at selection.** Five people, four sub-reports, a public [repository](https://github.com/T3pp31/map-charting-student-math-misunderstandings) (no licence file, so described here, not quoted). Two ideas stand out. First, **asymmetric labels**: error analysis showed that `Neither` answers sound alike on every question, while `Correct` answers are specific to one question. So `Neither` became one shared class and `Correct` was split into 15, one per question, for the team's best CV of 0.9496. Second, a **masked loss** that computes the softmax only over labels the question allows. That is the winner's candidate restriction in a plain classifier, about ten lines in a custom `compute_loss`. It raised CV and did nothing on the leaderboard. One member tested 62 model and size combinations; Phi-4 and Phi-4-reasoning-plus reached 0.948 public at 14B, level with or above the 32B Qwens' 0.946. *Assessment:* the modelling was gold level. More than 15 unselected submissions scored 0.948 private or better, and the team blames weights tuned to the public board. Equal weights over all their models would have been enough. It is the exact mirror image of the winner's single submission.

**18th, Chris Deotte: the contrasting entry.**

<figure class="blog-anim">
<svg viewBox="0 0 760 410" role="img" aria-label="Chris Deotte's pyramid ensemble: small models score all test rows, then medium, large and extra-large models re-score the most uncertain 50%, 10% and 6% of rows with weights 2x, 4x and 8x" style="width:100%;height:auto;max-width:860px">
<style>
.mp-t{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.mp-s{font:14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.mp-l{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.mp-bar{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.mp-tick{stroke:var(--border,#d1d5db);stroke-width:1}
.mp-hi{fill:var(--accent,#6366f1);opacity:.55;transform-box:fill-box;transform-origin:right center;animation:mp-shrink 16s ease-in-out infinite}
.mp-lad{fill:var(--accent,#6366f1);opacity:.75}
.mp-row{fill:var(--accent,#6366f1);opacity:0}
.mp-st{opacity:0}
.mp-static{opacity:0}
@keyframes mp-shrink{0%,22%{transform:scaleX(1)}25%,47%{transform:scaleX(.5)}50%,72%{transform:scaleX(.1)}75%,97%{transform:scaleX(.06)}100%{transform:scaleX(1)}}
@keyframes mp-w1{0%,22%{opacity:1}25%,97%{opacity:0}100%{opacity:1}}
@keyframes mp-w2{0%,22%{opacity:0}25%,47%{opacity:1}50%,100%{opacity:0}}
@keyframes mp-w3{0%,47%{opacity:0}50%,72%{opacity:1}75%,100%{opacity:0}}
@keyframes mp-w4{0%,72%{opacity:0}75%,97%{opacity:1}100%{opacity:0}}
@keyframes mp-r1{0%,22%{opacity:.14}25%,97%{opacity:0}100%{opacity:.14}}
@keyframes mp-r2{0%,22%{opacity:0}25%,47%{opacity:.14}50%,100%{opacity:0}}
@keyframes mp-r3{0%,47%{opacity:0}50%,72%{opacity:.14}75%,100%{opacity:0}}
@keyframes mp-r4{0%,72%{opacity:0}75%,97%{opacity:.14}100%{opacity:0}}
.mp-a1{animation:mp-w1 16s ease-in-out infinite}
.mp-a2{animation:mp-w2 16s ease-in-out infinite}
.mp-a3{animation:mp-w3 16s ease-in-out infinite}
.mp-a4{animation:mp-w4 16s ease-in-out infinite}
.mp-b1{animation:mp-r1 16s ease-in-out infinite}
.mp-b2{animation:mp-r2 16s ease-in-out infinite}
.mp-b3{animation:mp-r3 16s ease-in-out infinite}
.mp-b4{animation:mp-r4 16s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.mp-hi,.mp-st,.mp-row{animation:none}.mp-hi{transform:none}.mp-st,.mp-row{opacity:0}.mp-static{opacity:1}}
</style>
<text class="mp-t" x="40" y="30">Pyramid ensemble (18th place): bigger models only see the hardest rows</text>
<text class="mp-s" x="40" y="56">all test rows, sorted by current uncertainty (most uncertain on the right)</text>
<rect class="mp-bar" x="40" y="68" width="680" height="46" rx="6"/>
<rect class="mp-hi" x="40" y="68" width="680" height="46" rx="6"/>
<line class="mp-tick" x1="380" y1="64" x2="380" y2="118"/>
<line class="mp-tick" x1="652" y1="64" x2="652" y2="118"/>
<line class="mp-tick" x1="679" y1="64" x2="679" y2="118"/>
<text class="mp-s" x="40" y="134">0%</text>
<text class="mp-s" x="362" y="134">50%</text>
<text class="mp-s" x="612" y="134">10%</text>
<text class="mp-s" x="684" y="134">6%</text>
<text class="mp-l mp-st mp-a1" x="40" y="164">Stage 1: small models score 100% of rows, weight 1x</text>
<text class="mp-l mp-st mp-a2" x="40" y="164">Stage 2: medium models re-score the most uncertain 50%, weight 2x</text>
<text class="mp-l mp-st mp-a3" x="40" y="164">Stage 3: large models re-score the most uncertain 10%, weight 4x</text>
<text class="mp-l mp-st mp-a4" x="40" y="164">Stage 4: an extra-large model re-scores the top 6%, weight 8x</text>
<text class="mp-l mp-static" x="40" y="164">Four stages: 100% (1x), 50% (2x), 10% (4x), 6% (8x) of rows</text>
<rect class="mp-row mp-b1" x="30" y="180" width="700" height="34" rx="6"/>
<rect class="mp-row mp-b2" x="30" y="220" width="700" height="34" rx="6"/>
<rect class="mp-row mp-b3" x="30" y="260" width="700" height="34" rx="6"/>
<rect class="mp-row mp-b4" x="30" y="300" width="700" height="34" rx="6"/>
<text class="mp-l" x="40" y="202">1 small models, 1x</text>
<text class="mp-l" x="40" y="242">2 medium models, 2x</text>
<text class="mp-l" x="40" y="282">3 large models, 4x</text>
<text class="mp-l" x="40" y="322">4 extra-large model, 8x</text>
<rect class="mp-lad" x="260" y="186" width="460" height="22" rx="4"/>
<rect class="mp-lad" x="490" y="226" width="230" height="22" rx="4"/>
<rect class="mp-lad" x="674" y="266" width="46" height="22" rx="4"/>
<rect class="mp-lad" x="692" y="306" width="28" height="22" rx="4"/>
<text class="mp-s" x="40" y="360">uncertainty is recomputed after every stage, so each subset is re-picked</text>
<text class="mp-t" x="40" y="392">CV 0.951, public 0.952, private 0.947</text>
</svg>
<figcaption>Chris Deotte's 18th-place pyramid: each stage re-scores a smaller, harder slice of the test rows with a bigger model and a larger weight.</figcaption>
</figure>

Deotte trained about 1,000 models over three months, on about four A100s every day, across sequence classification, single-token CausalLM, shuffled multiple choice and a three-head model, on backbones from 1B to 72B. The submission spends compute where uncertainty is, the opposite of the winner's two validated 32B families: CV 0.951, public 0.952, private 0.947. His synthetic-data verdict: "mostly not" an improvement.

Three details from the comments are worth keeping:

- **How to rank uncertainty.** He compared several measures on CV and entropy over the class probabilities won, ahead of 1 minus the top probability and the gap between the top two.
- **How unstable the score is.** Post-deadline submissions of the *same* model with different seeds scored 0.945, 0.946 and 0.947 on private. Hill climbing for ensemble weights picked different models each time he retrained with new seeds.
- **The three-head model.** One head predicts the six categories, a second the misconception when the answer is right, a third when it is wrong; a head only receives loss when its part applies. It scored no better than the others but can predict category and misconception pairs never seen in training, which would matter outside Kaggle.

His [public single model](https://www.kaggle.com/code/cdeotte/single-model-cv-0-949-lb-0-949-wow), an R1-Distill-Qwen-32B at CV 0.949, renames two labels in the prompt: `Correct` becomes "Correct explanation (regardless of whether response is correct)" and `Neither` becomes "Not an explanation". Cheap clarity for two confusing labels.

*Assessment:* a superb study of the design space and a warning about its returns. A thousand models and a cascade finished 17 places behind four models chosen with a stable yardstick. He knew about multi-seed validation and skipped it because of cost, assuming the ensemble would play the same role. Averaging many models does reduce the variance of the prediction. It does not reduce the variance of your decisions about which models to include.

**No writeup.** **sayoulala (11th), AnnieGo & kyoumonemui (14th), Takoi (16th), RAG (17th), Hacker (19th) and Kelvin (20th)** published nothing the leaderboard links or the forum contains. Their methods are unknown and their matrix columns are shaded; Kelvin's +79 and Hacker's +51 rank climbs stay unexplained.

## 11. The other 17 writeups, ranks 22 to 243

**31 writeups found, all covered**: the 14 above, plus 17 more that the leaderboard links. One line each, grouped by approach; scores are the teams' own.

**One model, done well.** [22nd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/place-22-with-only-1-model) (Martin Kovacevic Buvinic, public 69th) used a single Qwen3-14B QLoRA classifier, 4 folds x 2 seeds, with all answer options and the question's possible misconceptions in the prompt. He argued that averaging seeds imitates a panel of annotators, chose his submission on out-of-fold score, and climbed 47 places. His writeup includes code for adversarial weight perturbation, which raised his CV too late to submit. [243rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-948-public-and-0-945-private-using-single-mo) (Skill Issue) trained one Qwen2.5-14B on ~70k rows, adding 38k scraped from the Diagnostic Questions site and relabelled where 8 of 12 LLMs agreed: 0.948 public, 0.945 private.

**Classifier ensembles with per-question filtering.** [24th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-8th-private-24th-missing-a-gold-solution) (D | I | L | L | X, public 8th) blended a Qwen3-Reranker-8B scoring 65 option tokens through a vLLM logits processor with four 8-bit seq-cls models and a x3 rare-class boost. [30th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/rank-30-solution) (LYZ) rank-blended a 5-fold Qwen2.5-14B classifier with per-question 6-way CausalLMs: 0.951 public, 0.947 private. [31st](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-31st-public-5th-solution-multi-head-ar) (Yannan Chen, public 5th) gave one Qwen 32B a global 37-label head plus 15 per-question heads. [45th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/45th-place-silver-medal-a-multi-llm-ensemble-a) (Jatin Mehra_666) averaged six 4B to 8B classifiers with True/False filtering: 0.947 private. [74th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-29-private-75-approach-simple-blend-of-mu) (Mathing misconception, public 29th) hill-climbed eight 65-class models. [180th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map3-competition-lb) (WOOSUNG YOON) trained small models on label subsets: 0.949 public, 0.945 private. [203rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-32private-214th-place) (Urvish, public 32nd) used five LoRA r8 models with back-translation for rare classes.

**Augmentation and synthetic data.** [26th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/26th-place-solution) (Fosca) swapped in another question's explanation labelled Neither, +0.001 to +0.002 per model across 11 backbones. [55th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/21-public56-private-solution-data-augmentation) (Goose, public 21st) rebuilt option letters and added typo and number-form noise, +0.001 to +0.002 CV. [98th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/100th-place-bronze-solution-43rd-on-public-lb) (Seki & Tada) added Gemini 2.5 Pro explanations for hard minority labels to a public disagreement ensemble.

**Generation targets and adapter merging.** [63rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/upshake-319-places-gemini-fewshot-labels) (Jerry, public 366th) found few-shot Gemini 2.5 Pro alone reached 0.9077 MAP@3 and used its top 3 as targets for a Qwen3-4B decoder, about +0.0005 CV. [229th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-945-merging-lora-adapters) (Bilzard) merged fold LoRAs by concatenation: +0.0030 against +0.0044 for a seed ensemble, at 1/N the inference cost, the opposite of 9th's failed merge.

**Public notebooks plus post-processing.** [110th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-946-public-notebook-postprocessin) (¯\\\_(ツ)\_/¯) zeroed any misconception never seen with that question and answer: 0.946 private. [111th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-001-gain) (Overfit O'Clock) swapped vote scoring for weighted logit averaging in a public 4-model ensemble: 0.945 to 0.946 private.

**Not a solution.** [105th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mic-drop) (Prashant Kikani) links a short post on the winner's single last-day submission.

## 12. What the forum taught everyone

- **"Does Test Data Have Questions Different Than Train Data?"** (Deotte, [discussion 589400](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/589400)): same 15 questions, True/False derivable, the QuestionId 31778 errors. This thread made 37-class models and per-question masks standard.
- **"Is Public LB 0.950 a Resistance Level?"** ([discussion 591054](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/591054)): the noise ceiling, named early.
- **Public notebooks became ensemble members.** Deotte's Gemma2-9B classifier, jaytonde's DeepSeek-Math-7B and sinchir0's full-FT Qwen3-8B notebook seeded at least 5th, 7th, 9th and 10th.
- **"The Rise of the 1-Shot Submit"** (hengck23, [discussion 611998](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/611998)): the post-mortem on the winner's single submission.
- **"Why Are Gold Medal Teams Skipping Qwen3 for Qwen2.5?"** ([discussion 612201](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/612201)): never settled.

### After the competition

**The organisers' summary.** The [2026 AIME-Con paper](https://aclanthology.org/2026.aimecon-main.33.pdf) by the hosts interviewed winning teams and names three obstacles: noisy labels, class imbalance and compute. It confirms that `Neither` was the hardest label for the models. Its most practical number: the top 1,000 private submissions all score above 0.941, within about 0.007 of the winner. The authors read that as an invitation to deploy a smaller, "balanced" model. I agree. For a teacher-facing tool, the distance between 0.942 and 0.949 is less important than knowing when a tag is uncertain.

**A distillation follow-up.** A May 2026 [preprint](https://arxiv.org/abs/2605.14752) reports 0.9585 for a two-stage distillation of Qwen3-4B, against 0.9497 for its fine-tuned 72B teacher and 0.9472 for the same 4B without distillation. Removing the second stage drops it to 0.9493. The direction agrees with section 9: soft labels help most on this data. Do not compare 0.9585 with the leaderboard, though. It comes from a local evaluation on 7,339 rows, which is 20% of the public training set, and paraphrase pairs can straddle such a split.

## 13. What did not work

From the 14 writeups; "failed" means no leaderboard gain for that team, not a law.

| Idea | Reported failing | Note |
| --- | --- | --- |
| Chain of thought before the label | 4th (biggest time sink), 13th | |
| Listwise reranker | 4th, 10th | worked for 13th |
| Pointwise or pairwise rerank on a classifier | 9th, 10th; pairwise too slow for 3rd | |
| Retrieved similar explanations in the prompt | 4th | random per-label examples did work |
| 70B to 72B under the time limit | 9th, 13th | 3rd's EMA 72B was its best private single |
| Llama-3.3-70B, Gemma, Mistral, gpt-oss-20b | 3rd, 9th; gemma-2-9b unstable for 15th | Gemma2-9B worked for 5th, 7th |
| LLM synthetic training data | 12th, 13th, 18th; 7th with hard labels | worked for 2nd, 7th once a teacher relabelled it |
| Added special tokens as labels | 7th (existing tokens +0.005) | 9th made them work by training their embeddings |
| Soft labels from an equal-size teacher | 9th on public | +0.001 on private |
| 11-model cascade on hard rows | 3rd | best on public, below the simpler blend on private |
| ~10k rule-based augmentations | 6th | ~50 per category helped |
| Two-stage or hierarchical Category then Misconception | 6th, 10th | |
| Focal, bootstrapping or smoothing losses | 6th; inconsistent for 15th | worked for 10th |
| Correct-vs-Neither swap post-processor | 15th | |
| Merging fold LoRAs; distilling into ~1B encoders | 9th; 12th | |
| Flipping True/False on QuestionId 31778 at inference | 3rd | 4th, 9th, 10th fixed train rows instead |

## 14. Lessons that transfer

1. **When labels are noisy, build the yardstick before the model.** The winner judged changes on a hardest-fold, 3-seed ensemble and on loss; 13th used a synthetic holdout. Both say public LB would have misled them. (1st, 13th.)
2. **Shrink the output space to what this input can be.** Scoring only the question's candidates was faster and more accurate for 3rd and 4th, who also derived True/False by rule. The winner restricted candidates too, but let the model learn True/False. (1st, 3rd, 4th.)
3. **Score many candidates against one shared prefix.** A suffix mask or prefix caching encodes context once. (1st.)
4. **Old GPUs reward systems work.** INT8 kernels at 40+ TFLOPS versus ~20, layer streaming, fp16 not bf16, no padding turned 14B budgets into 32B budgets. (1st, 3rd.)
5. **Spend big-model compute only on rows that need it.** Masaya's 72B on low-confidence rows and Deotte's pyramid. (3rd, 18th.)
6. **Soft labels beat louder hard labels.** Teacher soft targets handled noise for 2nd, 4th, 7th and 12th, most of all when the teacher was much stronger than the student. (2nd, 4th, 7th, 12th.)
7. **Test generated data with a model trained on real data.** 7th found their synthetic labels scored about 0.7 on such a check, relabelled them, and turned a loss of 0.0037 into a gain of 0.0042. (7th.)
8. **Read the dataset paper.** 27% of the explanations are machine paraphrases of others, which affects how you split folds. No top-20 writeup I read mentions it.

### If you enter a competition like this

- Read the data thread first: what overlaps between train and test, and what does it make free?
- Measure seed variance on day one; if it exceeds the gains you hope for, validate on multi-seed ensembles.
- Trust validation loss over a noisy ranking metric when comparing models.
- Group near-duplicate texts into the same fold before trusting any score.
- Restrict outputs per input, in the architecture if you can.
- Profile the inference GPU early: dtypes, real TFLOPS, disk (`/kaggle/working`, not `/tmp`).
- Use synthetic data for rare classes with soft labels, and expect it to help single models more than ensembles.
- Pick final submissions from your offline yardstick.

## 15. References

Ranks and scores come from Kaggle's leaderboard API; data statistics were computed from the training table in the winner's repository.

**Competition**

- [Overview](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings)
- [Does test data have different questions?](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/589400)
- [Is public LB 0.950 a resistance level?](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/591054)
- [The rise of the 1-shot submit](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/611998)
- [Why are gold teams skipping Qwen3?](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/612201)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | tascj | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution) | [training repo](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings) · [notebook](https://www.kaggle.com/code/tascj0/map-submit) · [offload_adam](https://github.com/tascj/offload_adam) · [dataset class](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings/blob/main/map_modules/data/dataset_v1.py) · [configs](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings/tree/main/configs/release) · [SmoothQuant script](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings/blob/main/sq_convert.py) | n/a |
| 2nd | looking for remote job | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd) | n/a | n/a |
| 3rd | monsaraida & Masaya | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/3rd-place-solution) | n/a | [slides](https://speakerdeck.com/monsaraida/kaggle-map-3rd-place) |
| 4th | THLUO | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/4th-place-solution-single-model-pb-0-948-lb-0-951) | n/a | n/a |
| 5th | Naoism | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution) | n/a | n/a |
| 6th | Manan Jhaveri | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution) | [repo](https://github.com/mananjhaveri/MAP-Charting-Student-Math-Misunderstandings-6th-place-solution) | n/a |
| 7th | S T I T Y | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-7th-public-10th-place-solution) | [sinchir0 repo](https://github.com/sinchir0/map-charting-student-math-misunderstandings) · [synthetic dataset](https://www.kaggle.com/datasets/isakatsuyoshi/map-synthetic-dataset) | [slides](https://speakerdeck.com/yukichi0403/map-7thplacesolution) |
| 8th | Takashi Someya | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution) | n/a | n/a |
| 9th | kanto-kaggler | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/9th-place-solution) | [repo](https://github.com/tomokazu-rikioka/kaggle_map) | [article](https://zenn.dev/mkj/articles/1f374627377474) |
| 10th | Liwen Zheng | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/10th-place-solution) | [notebook](https://www.kaggle.com/code/zhengliwen/map-final-clean) | n/a |
| 12th | Eisuke Okuda | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/12th-place-solution) | n/a | n/a |
| 13th | iws | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map-competition-13th-place-gold-medal-solution) | n/a | n/a |
| 15th | You've Already Won | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/15th-place-solution-writeup) | [repo](https://github.com/T3pp31/map-charting-student-math-misunderstandings) | n/a |
| 18th | Chris Deotte | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/18th-place-pyramid-ensemble) | [notebook](https://www.kaggle.com/code/cdeotte/single-model-cv-0-949-lb-0-949-wow) | n/a |
| 22nd | Martin Kovacevic Buvinic | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/place-22-with-only-1-model) | n/a | n/a |
| 24th | D, I, L, L, X | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-8th-private-24th-missing-a-gold-solution) | n/a | n/a |
| 26th | Fosca | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/26th-place-solution) | n/a | n/a |
| 30th | LYZ | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/rank-30-solution) | n/a | n/a |
| 31st | Yannan Chen | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-31st-public-5th-solution-multi-head-ar) | n/a | n/a |
| 45th | Jatin Mehra_666 | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/45th-place-silver-medal-a-multi-llm-ensemble-a) | n/a | n/a |
| 55th | Goose | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/21-public56-private-solution-data-augmentation) | n/a | n/a |
| 63rd | Jerry | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/upshake-319-places-gemini-fewshot-labels) | n/a | n/a |
| 74th | Mathing misconception | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-29-private-75-approach-simple-blend-of-mu) | n/a | n/a |
| 98th | Seki & Tada | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/100th-place-bronze-solution-43rd-on-public-lb) | n/a | n/a |
| 105th | Prashant Kikani | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mic-drop) | n/a | n/a |
| 110th | ¯\\\_(ツ)\_/¯ | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-946-public-notebook-postprocessin) | n/a | n/a |
| 111th | Overfit O'Clock | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-001-gain) | n/a | n/a |
| 180th | WOOSUNG YOON | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map3-competition-lb) | n/a | n/a |
| 203rd | Urvish | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-32private-214th-place) | n/a | n/a |
| 229th | Bilzard | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-945-merging-lora-adapters) | n/a | n/a |
| 243rd | Skill Issue | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-948-public-and-0-945-private-using-single-mo) | n/a | n/a |

**Papers**

- [Detecting Math Misconceptions, the dataset (Rittle-Johnson et al., 2025)](https://aclanthology.org/2025.aimecon-wip.3.pdf)
- [Automated Approaches for Scoring Math Misunderstandings (Crossley et al., 2026)](https://aclanthology.org/2026.aimecon-main.33.pdf)
- [Cognitive-Uncertainty Guided Knowledge Distillation (Liu et al., 2026)](https://arxiv.org/abs/2605.14752)

**Related posts on this blog**

- [DAIGT](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions)
- [Eedi misconception competition](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Finding label noise](/blog/machine-learning/debugging-training/garbage-in-finding-label-noise)
- [Cross-validation done wrong](/blog/machine-learning/debugging-training/cross-validation-done-wrong)
- [WSDM Cup](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions)
- [DeepSpeed ZeRO and offload](/blog/machine-learning/distributed-training/deepspeed-zero-and-offload)
- [SmoothQuant and activation quantisation](/blog/machine-learning/edge-ai/llm-quantization-activations-smoothquant-kv-cache)
- [Knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)
- [Reranker models](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies)
