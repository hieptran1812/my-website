---
title: "PII Data Detection: how the top 20 teams used LLM-written essays to train a recall-hungry DeBERTa"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of all 41 published writeups from Kaggle's PII Data Detection competition: why LLM-generated essays with injected PII decided it, how an F5 metric turned every model into a recall machine, and which post-processing rules were worth a model."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "pii-detection", "named-entity-recognition", "token-classification", "deberta", "synthetic-data", "f-beta", "post-processing"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** In The Learning Agency Lab's PII Data Detection competition (2024), 2,048 teams had to find seven kinds of personal information, token by token, in student essays. Every one of the 13 top-20 teams that published a writeup used DeBERTa-v3-large, and 12 of 13 trained on the same free dataset of Mixtral-written essays. The winners, Fold Zero (private F5 0.96988), stacked ten DeBERTa variants under a rule layer they called "the key". The decisive lever was **data**: an LLM used as a factory for labelled training essays, because the real training set had only 945 essays with any PII. The one lesson: when labels are scarce and you can write the labels yourself, a stronger generator beats a bigger classifier.

![The lever strip with Data lit: PII Data Detection was decided by LLM-written training essays, with the F5 metric shaping every threshold](/imgs/blogs/kaggle-pii-data-detection-solutions-1.webp)

The strip above frames every post in this series, with the decisive lever lit. PII Data Detection is the odd one out: no winning team submitted an LLM. The LLMs lived upstream, writing thousands of fake student essays with fake names, emails and addresses planted in known positions, which made the labels free. The second force was the metric: F-beta with beta 5 makes a missed token cost as much as 25 false alarms, so every serious team bent its model toward recall.

This post synthesises every published solution: **41 writeups found, all covered**. Among the top 20 private finishers, 13 published a full writeup, one posted a single trick, and six posted nothing; the top ten get a section each, and the other writeups, down to 142nd and the CPU efficiency track, get a sentence each. If you are new to the series, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

Vanderbilt University and The Learning Agency Lab, the hosts of [LLM Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions), wanted personal information detected so it can be removed from educational data. The essays came from a massive open online course, all answering one assignment about design-thinking tools such as Mind Mapping and Storytelling. The competition ran from 2024-01-17 to 2024-04-23 and drew 2,048 teams, 2,510 competitors and 55,847 submissions.

![Notebook budget card and an illustrative essay fragment tagged token by token: a student name in BIO tags, an instructor name left as O, an email, and a street address with a newline inside it](/imgs/blogs/kaggle-pii-data-detection-solutions-2.webp)

Input: an essay already split into spaCy tokens. Output: a `(document, token, label)` triple for every token that is personal information, of seven types: `NAME_STUDENT`, `EMAIL`, `USERNAME`, `ID_NUM`, `PHONE_NUM`, `URL_PERSONAL` and `STREET_ADDRESS`, in BIO format (a `B-` tag starts a span, `I-` continues it), so 15 labels counting `O`, the "not PII" label you must never submit. One subtlety decided many points: `NAME_STUDENT` means students only; an instructor's name, or a cited author's, is `O`. The original PII had been replaced by surrogates of the same type.

About 22,000 essays existed, and 70% were held back for the hidden test. The training set had 6,807 essays, and only 945 of them, about 14%, contained any PII at all. The public leaderboard scored 25% of the test; the private 75% paid out. Notebooks ran on CPU or GPU for at most 9 hours with internet off.

Prize money was USD 60,000: USD 13k, 10k and 5k for the leaderboard top three, and USD 15k, 12k and 5k for a CPU-only **efficiency track** scored with the same speed-versus-accuracy formula as DAIGT. Efficiency-track writeups are summarised in section 8.

## 2. The metric, worked on a toy

The score is a micro-averaged F-beta over all positive predictions, with beta set to 5:

$$
F_\beta = \frac{(1+\beta^2)\,P\,R}{\beta^2 P + R}, \qquad P = \frac{TP}{TP+FP}, \quad R = \frac{TP}{TP+FN}
$$

A true positive (TP) is a predicted triple that is in the answer key, a false positive (FP) one that is not, a false negative (FN) a key triple you missed. With beta = 5 the weights show directly:

$$
F_5 = \frac{26\,TP}{26\,TP + 25\,FN + FP}
$$

A miss enters the denominator 25 times; a false alarm enters it once. The figure below works three models on an essay set with 10 true PII tokens.

![F5 on a toy with 10 true PII tokens: a balanced model scores 0.800, a trigger-happy model with 10 false alarms scores 0.963, and a cautious model with perfect precision scores 0.609](/imgs/blogs/kaggle-pii-data-detection-solutions-3.webp)

The balanced model finds 8 and raises 2 false alarms: F5 is 208 / 260 = 0.800. The trigger-happy model finds all 10 but raises 10 false alarms, so its precision is a coin flip, yet F5 is 260 / 270 = 0.963. The cautious model is never wrong and finds only 6: F5 is 156 / 256 = 0.609. The model that doubles its output to catch the last two names wins by a mile, which is why nearly every top team treated the "O" class as a nuisance.

Two metric events mattered. On 2024-03-12 the hosts fixed a hole: duplicate predictions for one document-token pair are now all dropped before scoring ([483538](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/483538)). And Damien Mourot showed by probing that the public test contained no `PHONE_NUM` at all; only 4 of the 6,807 training essays had one ([480067](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/480067)). A whole class was invisible to the leaderboard everyone watched.

## 3. What made it hard

Three constraints decided the competition, and they compound.

**Scarce, lopsided labels.** About 86% of training essays carry no positive label, and inside the PII essays almost every token is `O`. `NAME_STUDENT` dominates the positives; `PHONE_NUM`, `URL_PERSONAL` and `STREET_ADDRESS` appear a handful of times. A classifier trained on this learns that "O" is nearly always right, exactly the instinct F5 punishes ([class imbalance and when accuracy lies](/blog/machine-learning/debugging-training/class-imbalance-and-when-accuracy-lies)); the cure here was manufacturing more positives.

**Two tokenizations that disagree.** The key lives on spaCy word tokens; DeBERTa sees sub-word pieces. Every team had to map one to the other, and the map has a hole.

![The alignment trap: the newline inside a street address is a spaCy token with a label, but the DeBERTa tokenizer drops whitespace, so a naive mapping splits the address in two; fixes replace the whitespace with a placeholder or fill it by rule](/imgs/blogs/kaggle-pii-data-detection-solutions-4.webp)

A two-line street address contains a `\n` token labelled `I-STREET_ADDRESS`. DeBERTa's tokenizer discards whitespace, so the `\n` gets no prediction and falls back to `O`: a guaranteed miss. Joseph Zhou of 11th place traced this to the public notebooks everyone forked: they skipped whitespace tokens when mapping. Replacing whitespace tokens with a character absent from the data (he used a full-width yen sign), or filling `\n` between two address tokens by rule, was worth +0.003 on its own ([497184](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184)). Eight of the 13 full writeups mention a fix. Nicholas Broad, 9th: "I can't tell you how much time I spent debugging alignment errors."

**Long essays and a short context.** Many essays exceed 512 tokens. Raja Biswas's thread on truncation ([473011](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473011)) pushed teams toward long maximum lengths or strided windows, and private rewarded the long side (5th place, below).

## 4. Top-20 scorecard

Ranks and scores are from the Kaggle leaderboard API. "Public → private" is the move from public rank to private rank. Gold went to the top 14. Ranks 7 and 8 tied exactly at 0.96796.

| Rank | Team | Private F5 | Public → private | Source |
|---|---|---|---|---|
| 1 | Fold Zero (5 members) | 0.96988 | 14 → 1 | [497374](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374) |
| 2 | dott (solo) | 0.96970 | 7 → 2 | [497352](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352) |
| 3 | Rai (solo) | 0.96950 | 28 → 3 | [497482](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482) |
| 4 | Luca Massaron and team (5) | 0.96929 | 17 → 4 | [497367](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367) |
| 5 | R & T & M (Ryota, takai380, min fuka) | 0.96891 | 1 → 5 | [497306](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306) |
| 6 | Yusuke Nakayama | 0.96808 | 13 → 6 | [498304](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304) |
| 7 | Mike & Wasjaip | 0.96796 | 21 → 7 | [497310](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497310) |
| 8 | Amed | 0.96796 | 84 → 8 | [497323](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323) |
| 9 | Nicholas Broad | 0.96755 | 159 → 9 | [497177](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177) |
| 10 | DarioAr | 0.96705 | 80 → 10 | no writeup |
| 11 | I \| C \| S \| J | 0.96703 | 25 → 11 | [497184](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184) (trick only) |
| 12 | GoGo | 0.96670 | 68 → 12 | [498130](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130) |
| 13 | Yuki Okumura | 0.96643 | 226 → 13 | [497371](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371) |
| 14 | M & Y & K | 0.96615 | 5 → 14 | [497968](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968) |
| 15 | Team Espresso | 0.96609 | 18 → 15 | no writeup |
| 16 | Falcon&takaito | 0.96533 | 46 → 16 | no writeup |
| 17 | bird | 0.96525 | 6 → 17 | no writeup |
| 18 | Dileep Jayamal | 0.96523 | 42 → 18 | [497266](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266) |
| 19 | Gleb Anferov | 0.96514 | 154 → 19 | no writeup |
| 20 | JungleBeastDS | 0.96506 | 53 → 20 | no writeup |

The 4th and 9th team names on the board are emoji, so members are named instead. Dileep Jayamal's post says "19th" but the API places him 18th. The spread is the story: 0.00482 from 1st to 20th, 0.00018 from 1st to 2nd. A handful of tokens reorders the gold zone.

## 5. The top-20 landscape

The matrix records which of 13 techniques each team's writeup reports: filled is used, empty is not used, a question mark is not stated. Counts are over the 13 full writeups (ranks 1 to 9, 12, 13, 14 and 18), recounted from the cells.

![Technique matrix for the top 20: 13 full writeups, DeBERTa-v3-large in all 13, nbroad's Mixtral essays in 12, a recall bias on the O class in 11, and question marks for the six teams without a writeup](/imgs/blogs/kaggle-pii-data-detection-solutions-5.webp)

**Table stakes.** Everyone who wrote a solution used DeBERTa-v3-large token classification (13 of 13). Twelve of 13 trained on Nicholas Broad's Mixtral-generated essays (7th trained nothing). Eleven of 13 biased the decision toward recall with an O weight or threshold; the other two do not say. Nine of 13 ensembled six or more models, and 8 of 13 repaired the newline inside addresses.

**What separated the top 5 from 6 to 20.** No single technique, but three things the top-5 writeups share and ranks 6 to 20 mostly have one or two of: **stronger or staged synthetic data** (1st's own 2,000 essays, 4th's 4,600 from Llama-3-70B, 3rd's and 5th's pre-training on external essays); **long inference contexts** (4th at 4,000 tokens, 5th's best private member at 4,096); and **a large rule layer tuned on out-of-fold (OOF) errors** (1st, 2nd, 3rd).

**Contradictions.** The writeups disagree on three points (context length is a fourth: 5th versus 9th, below):

| Question | One side | Other side |
|---|---|---|
| mpware's essays | Useful as pre-training (3rd); best single model when used alone (the "20th" post, 0.967) | Harmful directly for some classes (3rd); labels disagree on ID_NUM and USERNAME (8th) |
| Post-processing | "The key" (1st); central to 2nd, 3rd, 14th | 12th used none; 72nd lost 0.005 private to public regex rules |
| Faker PII injection | Core of 4th's and 6th's data recipes | 8th: replacing or inserting Faker PII did not help |

"External data" was never one thing: each public set had its own labelling conventions (8th measured them, below).

## 6. The winning solution, explained

Fold Zero were Patrick Chan, Gaurav Rawat, YoungPaik, Geremie Yeo and Yevhenii Maslov, writeup by Geremie Yeo ([497374](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374)), with code at [bogoconic1/pii-detection-1st-place](https://github.com/bogoconic1/pii-detection-1st-place). They were 14th on the public board.

![First place pipeline: competition essays plus three generated sets feed 4-fold training with O weight 0.05, ten DeBERTa-v3-large variants in seven groups, an Optuna-tuned weighted vote, and a rule layer, to private F5 0.96988](/imgs/blogs/kaggle-pii-data-detection-solutions-6.webp)

### The intuition: the encoder is fine, the inputs and outputs are not

A DeBERTa-v3-large trained on the competition data already spots names well. Its failures are at the edges: too few addresses and phone numbers, a calibration where "O" is almost always right, and mistakes a human catches at a glance (a lowercase "name", an email without `@`). So the winners worked on both ends: more PII going in, a rule layer coming out.

### The mechanism: data in

Training data was the competition's 6,807 essays plus Broad's Mixtral essays ("by far the most useful"), mpware's Mixtral-8x7B essays and about 2,000 of their own, with no downsampling of PII-free essays. Every such set works the same way: put the PII (typically from Faker) in the LLM's prompt, and because you chose the values, the labels come free. Below is an illustrative toy, with a template standing in for the LLM.

```python
# Illustrative toy, not any team's code: labels for free, then a recall-biased decision.
import random

random.seed(0)
FIRST = ["Lindsey", "Omar", "Priya", "Tomas"]
LAST = ["Ortiz", "Haddad", "Rao", "Novak"]

def make_essay():
    """Insert sampled PII into a template; the labels come from construction."""
    first, last = random.choice(FIRST), random.choice(LAST)
    email = f"{first.lower()}.{last.lower()}@example.com"
    words = ["My", "name", "is", first, last, ".", "Dr.", "Kim", "asked", "us",
             "to", "try", "Mind", "Mapping", ".", "Write", "to", email, "."]
    labels = ["O"] * len(words)
    labels[3], labels[4] = "B-NAME_STUDENT", "I-NAME_STUDENT"
    labels[17] = "B-EMAIL"          # "Kim" stays O: an instructor, not a student
    return words, labels

def decide(probs, o_scale):
    """probs: {label: p} for one token. Scale O, then take the argmax."""
    scaled = {k: (v * o_scale if k == "O" else v) for k, v in probs.items()}
    return max(scaled, key=scaled.get)

def f_beta(tp, fp, fn, beta=5.0):
    b2 = beta * beta
    return (1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp)

words, labels = make_essay()
print([(w, l) for w, l in zip(words, labels) if l != "O"])

tokens = {
    "Lindsey": {"O": 0.93, "NAME_STUDENT": 0.06, "EMAIL": 0.01},
    "the":     {"O": 0.995, "NAME_STUDENT": 0.004, "EMAIL": 0.001},
}
for tok, p in tokens.items():
    print(tok, decide(p, 1.0), "->", decide(p, 0.025))

for name, tp, fp, fn in [("balanced", 8, 2, 2), ("trigger-happy", 10, 10, 0), ("cautious", 6, 0, 4)]:
    print(f"{name:14s} F5={f_beta(tp, fp, fn):.3f}")

# [('Tomas', 'B-NAME_STUDENT'), ('Novak', 'I-NAME_STUDENT'), ('tomas.novak@example.com', 'B-EMAIL')]
# Lindsey O -> NAME_STUDENT
# the O -> O
# balanced       F5=0.800
# trigger-happy  F5=0.963
# cautious       F5=0.609
```

Real pipelines must also find each planted value in the LLM's output, which may paraphrase it; see [synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation) for the recipe and its traps.

### The mechanism: the models

Training: 4 folds by `document % 4`, then one or two full fits; 13 labels; length 1,600 to 2,048; 3 to 4 epochs at learning rate 1e-5; and an O-class loss weight of 0.05, a twentieth of a PII token's. Diversity came from four variants:

- **Multi-sample dropout**, for smoother training.
- **A BiLSTM layer before the classifier.**
- **Knowledge distillation** from teachers trained on other datasets with the same folds, worth +0.005 to 0.01 on CV and leaderboard (see [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals) for the mechanism).
- **First- and last-name swap augmentation**, so training names cannot be memorised.

Ten models in seven groups were combined by a **weighted vote** tuned by Optuna on out-of-fold predictions.

### The mechanism: the rule layer

The writeup calls post-processing "the key":

| Rule | What it catches |
|---|---|
| Per-label thresholds | Each class gets its own recall-precision trade |
| Drop `NAME_STUDENT` not title-cased, or with a digit or underscore | Usernames and words mistaken for names |
| Propagate a predicted name to every occurrence in the essay | The model found "Lindsey" once and missed it twice |
| `PHONE_NUM` with 9 or more digits becomes `ID_NUM` | Student numbers read as phones |
| Repair `\n` inside `STREET_ADDRESS` | The alignment hole from section 3 |
| B-USERNAME, "-", B-USERNAME becomes one I-USERNAME span | Hyphenated usernames split in two |
| Drop `ID_NUM` under 4 or over 25 characters, `URL_PERSONAL` under 10, `EMAIL` without `@` | Short-fragment false positives |
| Span repair, then a regex fallback | Structured types missed outright |

![Name propagation and filters on an illustrative essay: one confident NAME_STUDENT tag is copied to the name's two other occurrences, while a lowercase name, a three-character ID and an email without @ are dropped](/imgs/blogs/kaggle-pii-data-detection-solutions-16.webp)

Name propagation is the F5 logic in miniature: when a miss costs 25, copying a confident prediction to its other occurrences is almost free money.

## 7. Ranks 2 to 10, one section each

Each section covers what the team did, why it fitted, how it was built and what it bought.

### 2nd: dott, collapse the labels and scale the O

dott ([497352](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352)), solo, made three choices. He tokenised the word list with `is_split_into_words=True` and averaged sub-token probabilities back to each word, ignoring whitespace tokens. He **dropped the B- and I- prefixes**: spans of the same type are always separated in this data, so BIO is rebuilt exactly by rule. And he multiplied the O probability by a factor tuned on public, consistently 0.02 to 0.03, before the argmax.

![Scaling the O probability by 0.025: a name token with P(O) 0.93 and P(NAME) 0.06 flips to NAME, while a function word with P(O) 0.995 and P(NAME) 0.004 stays O](/imgs/blogs/kaggle-pii-data-detection-solutions-7.webp)

At 0.025, a PII class wins whenever its probability exceeds 1/40 of O's: a 6% name becomes a name, a 0.4% one does not. That is the toy's `decide` function.

Training: a bag of 6 deberta-v3-large full-data models, maximum lengths 512, 1,024 and 2,048 with stride 32, learning rate 2e-5, 4 epochs, cosine schedule. Nicholas Broad's set was mixed in at sample weight 0.5. Post-processing propagated names within an essay, relabelled 1-character and non-title-case strings, and handled `\n` inside addresses.

Why it fitted: collapsing BIO cuts the label space from 15 to 8 (7 types plus O) when only 945 training essays carry any positive, and the metric only needs the right type on the right token. What it bought: 0.00018 behind Fold Zero with one backbone and no distillation, up from 7th on public.

### 3rd: Rai, one backbone and a two-stage diet

Rai ([497482](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482), code at [srai9/pii-data-detection-3rd-place-solution](https://github.com/srai9/pii-data-detection-3rd-place-solution)) shows the recipe mattering more than the ensemble. One backbone, deberta-v3-large, trained in two stages: **pre-train on mpware's Mixtral essays**, then fine-tune on the competition data plus Nicholas Broad's set. Training on mpware's data directly hurt some classes; using it as a pre-training stage raised both CV and leaderboard. He then retrained on full data with several seeds.

![Third place's two-stage diet: pre-train on mpware's essays, fine-tune on competition data plus nbroad's set, refit with several seeds, while a separate pile of generated essays is used only to evaluate rare classes](/imgs/blogs/kaggle-pii-data-detection-solutions-9.webp)

Why it fitted, in our reading: mpware's essays show PII in many forms but label some types differently from the hosts (8th measured this), so a first stage teaches what PII looks like and the second restores the hosts' conventions. He added `\n\n`, `\t\r` and `\n` as tokens, trained 2 epochs at learning rate 1e-5, and used stratified 5-fold CV on PII present or absent, well correlated with public. Because `PHONE_NUM` barely existed in train and not at all on public, he **generated his own Mistral essays and pulled in external sets purely to evaluate rare classes**, not to train on them. Synthetic data as a test set for classes validation cannot see is a quietly important idea.

Post-processing came from OOF errors: an O threshold, then false-positive rules for very short predictions, common instructor names and titles (Mr, Mrs, Dr), and a fix for names labelled both B- and I- in the same essay. What it bought: 0.96950, from 28th on public to 3rd, with a single architecture. Did not work: relabelling train, other backbones, per-class models, more external data, a second-stage false-positive model.

### 4th: Llama3 70B is all you need

**Rashmi B, Luca Massaron, steubk, AK and Priyanshu Kumar** gave their writeup that title ([497367](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367)), and the title is the finding: a better essay factory. Personas came from Mistral-7B-Instruct, Gemini Pro 1.0 and GPT-3.5-turbo; each prompt also carried a sample of one design-thinking tool (Learning Launch, Visualization, Mind Mapping, Story Telling) and PII values from Faker. Llama-3-70B-Instruct and Mixtral-8x7B-Instruct, served with vLLM, wrote about 4,600 essays. They also paraphrased false-positive, non-PII names with `dipper-paraphraser-xxl`, so the model saw names that must stay `O`.

![Fourth place's essay factory: a persona, a design-thinking tool and Faker PII go into a Llama-3-70B prompt, and the essay comes back with every planted value's label already known](/imgs/blogs/kaggle-pii-data-detection-solutions-10.webp)

Why it fitted: the real essays all answer one prompt about design-thinking tools, so a generator told which tool to write about produces essays that look like the test set, and a stronger model weaves the planted values into fluent prose around them. Their sentence: "A single model trained with dataset generated from Llama3 70B Instruct model is better than our best ensemble."

How: two 5-fold sets of DeBERTa-v3-large with **focal loss** and a BiLSTM plus GRU head, trained at length 1,280 and **inferred at 4,000 with stride 1,024**, under 7 hours. Whitespace became a new `[SPACE]` token; folds were stratified by PII present or absent, because `document % 4` folds had high variance. What it bought: 0.96929 private, 17th on public to 4th.

### 5th: R & T & M, one context length per member

**Ryota, takai380 and min fuka** ([497306](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306)) were 1st on public. Each member built an internal ensemble of DeBERTa-v3-large at one context length, 12 models in all, and the team then **voted across members**, which beat averaging on CV and public.

![Fifth place's three members: the 128-token member led CV and public but scored lowest on private, while the 4,096-token member scored the team's best private](/imgs/blogs/kaggle-pii-data-detection-solutions-11.webp)

Vote weights were 10, 13 and 8. Ryota used 128-token windows with position features, EMA and a 10-to-1 PII-to-O loss weight; takai380 used a 5x loss on non-O tokens and dropped BIO tags because "these tags are rule-based"; min fuka froze the first 6 layers, used O weight 0.1 and averaged three models on different external sets.

Why it is instructive: short contexts won CV (0.979) and public; the longest won private (0.967), and min fuka's part alone was gold level. One plausible reason, ours rather than the team's: only a long window sees a name introduced at the top and repeated at the end. What it bought: 0.96891. Did not work: a second-stage NAME_STUDENT false-positive model (+0.0005 CV, dropped), AWP, label smoothing, a GRU head, layer re-initialisation.

### 6th: Yusuke Nakayama, a fine-tuned generator and a head on the scored tokens

Yusuke Nakayama ([498304](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304)), solo, was the only top-20 entrant to **fine-tune the generator**. Inspired by DAIGT's 2nd place, he fine-tuned Mistral-7B-Instruct-v0.2 to map (the design-thinking tool named in an essay, the essay's PII, the hosts' instruction) to the essay itself, then sampled nine tools and Faker PII to write 1,722 new essays. The point: a fine-tuned generator imitates the real essays' voice rather than a chat model's.

His second idea is a head that trains on what is scored. DeBERTa's sub-token probabilities are spread to characters through the offset mapping, then averaged into each spaCy token with a scatter mean (an idea from Feedback Prize 2021), so the loss is computed on the exact tokens the metric reads, plus auxiliary character, spaCy and start/end losses.

![Sixth place's head: one word's sub-token probabilities are spread over its characters and averaged into the single spaCy token the metric scores, so training optimises the scored unit](/imgs/blogs/kaggle-pii-data-detection-solutions-12.webp)

How: 8 classes without BIO, focal loss, O weight 0.1; two deberta-v3-large models and one deberta-v3-base, 4 folds each, 12 in a weighted average; maximum length **4,600 in training and 6,300 at inference**. One model followed a curriculum: public sets, his set, then competition data. What it bought: a blend at 0.9765 CV, 0.9770 public and 0.9681 private, 13th to 6th; he noted "not much correlation between CV and LB". Rules: whitespace to O, `\n` inside addresses filled, names propagated.

### 7th: Mike & Wasjaip, spend the clock not the GPU

Mike & Wasjaip ([497310](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497310)) **trained nothing of note**: 14 publicly shared DeBERTa checkpoints, allocated within the 9-hour limit. The best models predict every essay in the first ~3 hours; the remaining models predict only the shortest two-thirds of essays in the next ~5.5 hours.

![Seventh place's nine-hour budget: the best checkpoints cover every essay in the first three hours, the rest cover only the shortest two-thirds in the remaining five and a half](/imgs/blogs/kaggle-pii-data-detection-solutions-13.webp)

Why it fitted: the number of PII tokens does not grow with essay length, but runtime does, so the longest third costs the most compute per expected hit. Per-label thresholds (lower for NAME_STUDENT, higher for rare labels) and rules finished it: names must match `^[A-Z][a-z]+$`, a lone B-ID_NUM needs at least 2 consecutive digits and 4 characters, and `\n` inside addresses is filled. What it bought: 0.96796, public 21st to private 7th, tied to five decimals with 8th.

### 8th: Amed, one model and audited data

Amed ([497323](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323)), solo, made an early 0.968 baseline, took a two-month break, and found extra augmentation and ensembling never beat it. The final: **one deberta-v3-large, 5 folds, competition data plus Broad's set only**, 0.9703 CV, 0.968 public, 0.967 private.

His reusable idea is the data audit: run your model on each external set and read the per-class F5. A low class score means that set's labels disagree with the hosts'.

![Eighth place's audit: his model scores 0.998 on nbroad's set but only 0.40 to 0.48 on mpware's ID_NUM and USERNAME and 0.41 on tonyarobertson's ID_NUM, so those two sets were dropped](/imgs/blogs/kaggle-pii-data-detection-solutions-14.webp)

How: `\n\n` replaced by `|` and `\n` by `[BR]`, which "significantly improved" street addresses; 8 labels, BIO rebuilt by rule, score threshold 0.14. What it bought: public 84th to private 8th with one model in 5 folds. Did not work: replacing PII with Faker values (at 100%, 50% and 10%) or inserting Faker PII into essays.

### 9th: Nicholas Broad, the dataset's author

Nicholas Broad ([497177](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177), code at [nbroad1881/pii-data-detection](https://github.com/nbroad1881/pii-data-detection)) wrote the Mixtral dataset 12 of 13 writeup teams trained on, and climbed from 159th to 9th. For his own run he **improved the set with hard cases**: famous-person quotes, whose names must stay `O`; team-mate phrases ("With my teammates Joe and Sally", which is PII); and "check out my work at [URL]" phrases. He also **fixed about 30 training labels by hand**.

![Ninth place's hard cases: a famous person's quoted name stays O, team-mate names in a student's sentence are NAME_STUDENT, and a link to the student's own work is URL_PERSONAL](/imgs/blogs/kaggle-pii-data-detection-solutions-15.webp)

Why it fitted: the hard part of NAME_STUDENT is the definition (students only), so examples that sit on the boundary teach more than more easy names. How: deberta-v3-large, a variant with layer drop and multi-sample dropout, and deberta-v2-xlarge with LoRA (see [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)), all at length 512 with stride 128; tokenizers reconciled by the **max** over each spaCy token's characters; all names swapped every epoch. Rules: title-case names, drop titles, propagate names, drop coursera, wikipedia and .edu URLs. What it bought: 0.96755 with three models at a short context, a counterexample to 5th's long-context lesson. "I can't tell you how much time I spent debugging alignment errors."

### 10th: DarioAr, no writeup

DarioAr finished 10th at 0.96705, climbing from 80th on public. No writeup, forum post or comment describing the method was found, so the method is unknown.

## 8. Ranks 11 to 20 and the long tail, by approach

The writeups tab holds 26 posts and the forum 15 more solution posts (8th, 18th, 11th's trick and efficiency-track entries): **41 writeups found, all covered**, ranks 1 to 9 above and the other 32 in a sentence each below, grouped by approach. Ranks are as the authors state them.

**Recall and decoding tricks.** 11th, I | C | S | J, posted only the whitespace trick from section 3 ([497184](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184)). 22nd, sinchir0's team, found its gains in plumbing: `\n` added to the tokenizer (+0.030 CV, +0.009 LB), no truncation, BIO repair ([497180](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497180)). 29th, Yannan Chen, called dropping B-/I- prefixes "the most important trick" (13-label models never passed 0.96 public, 8-label ones reached 0.972) ([497187](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497187)). 25th, Zhecheng Li's team (public 9th, "THE SHAKING AGENCY LAB" on the board), averaged probabilities with the threshold at 0.0 for recall, plus AWP ([497220](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497220)).

**Generated data and loss shaping.** 12th, GoGo, had Qwen and Mistral models continue real essays' openings with PII sampled from the competition's own values (Mistral-7B with 8k essays: best single model, 0.966), weighted PII 10 to O 1, and used **no pre- or post-processing**; an unselected notebook would have scored 0.96816, above 6th ([498130](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130)). 18th, Dileep Jayamal (titled "19th"), froze 6 layers and dropped 30% of O labels from the loss with O weight 0.01 ([497266](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266)). 61st, Hyunsoo Lee, used no external data; Faker PII injected at the front, middle and back raised CV but not LB ([497181](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497181)). 88th, crayola, rose from about 1,232nd on public by generating synthetic data and submitting nothing in the last two months ([497438](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497438)).

**Diversity by length, label scheme or backbone.** 13th, Yuki Okumura, made the top 20's biggest climb (226 to 13) ensembling DeBERTa and RoBERTa at 512, 1,024 and 2,048, picking settings stable across folds ([497371](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371), code at [okumura2997/kaggle-pii-solution](https://github.com/okumura2997/kaggle-pii-solution)). 14th, M & Y & K, mixed 13-class and 8-class DeBERTa and Longformer models tagged "high recall" or "high precision" and fell from 5th on public ([497968](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968)). Ritesh Bhalerao (private 0.958, rank not stated) concatenated per-class "expert" Longformers with a public DeBERTa ([497292](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497292)).

**One external set per model.** Yacine Bouaouni's "20th place" post, which matches no team on the final board, kept external data under 4,000 essays; its best single model (0.967) used mpware alone ([497405](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497405)). 23rd, nishimoto, kept 30% of mpware's negatives ([497258](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497258)); 37th, Rushali Grandhe, voted models each trained with one external set ([497293](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497293)); 70th, Shohei Goda, did the same with 7 models plus grid-searched rules ([497211](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497211)); 87th, Maksym Dolgikh, filtered four sets to match the original distributions ([497399](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497399)).

**Single models and cascades.** 72nd, SUNFADED, pooled per spaCy token into a GRU; public regex rules gave +0.001 public and -0.005 private ([497315](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497315)). Qishen Ha reached 0.963 private with one model and no rules ([497291](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497291)). 128th, Andreas Bisiadis, ran one deberta-v3-large and titled his post "Don't trust the public leaderboard!" ([497381](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497381)). Mohamad Jaallouk (titled public 29th, private 66th) cascaded a DeBERTa filter into an ensemble plus a QLoRA-tuned 10B Mistral-Solar, the only LLM-as-classifier writeup found ([497353](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497353)). 66th, sue124's team, added multi-sample dropout and AWP variants to a public baseline ([499380](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/499380)). 142nd, Hajime Tamura (public 16th), called his public-tuned rules a typical overfit, and Noir.s swapped two weights in a public notebook for 0.970 public, 0.956 private ([497183](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497183), [497175](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497175)).

**The CPU efficiency track.** Devin Anzelmo's efficiency 3rd place (0.9224 private, about 4 minutes) used string rules plus a two-stage XGBoost for names, no transformer ([506133](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/506133)). A 2-layer RoBERTa cut from a 12-layer one scored 0.921 in 880 seconds in ONNX (7th efficiency, [497475](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497475)). Stochoshi G distilled a DeBERTa ensemble into a candidate-picking RNN plus a small rescorer for about 3% of tokens, 0.955 in 8 minutes ([497185](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497185)). spaCy NER plus regex carried the rest: ippeiogawa dropped sentences without meaningful capitals, cutting text from 3,800 to under 500 characters (0.918 private, about 5 minutes, [498169](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498169)); Martin Bielik ran names only on the first 82 and last 300 tokens (0.890 private, [498089](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498089)); Shamil Yagiyayev used a name state machine plus electra-small and XGBoost (0.90+ private, [497908](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497908)); Takamichi Toda (efficiency 22nd, [497564](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497564)) and a public-board 5th efficiency entry ([497534](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497534)) paired spaCy names with regex; and 🍀<->🍀 (89th main, 19th efficiency) lifted deberta-large from 0.856 to 0.958 with augmentation ([497255](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497255)).

**No writeup:** DarioAr (10th), Team Espresso (15th), Falcon&takaito (16th), bird (17th), Gleb Anferov (19th) and JungleBeastDS (20th). Team Espresso included Raja Biswas of the external-datasets thread.

The contrasts are the lesson: **7th trained nothing** and won gold by spending its clock on other people's models; **12th used no post-processing** and argued that forced a robust model. Against Fold Zero's machinery, the margin bought was 0.00192 (1st versus 7th).

## 9. What the forum taught everyone

Raja Biswas's "Impact of External Datasets" ([473139](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473139), 169 votes) showed each shared synthetic set (pjmathematician's 2k, moth's 4.4k, Broad's 2.3k) giving a strong boost. Broad's "2355 essays generated by Mixtral 8x7b" ([472221](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/472221), 134 votes) lifted his public score from 0.854 to 0.888 and became the dataset 12 of 13 writeup teams trained on. moth's "+4400 external generated texts" ([469493](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/469493)) gave the 945-of-6,807 statistic. For PII removal in a production data pipeline, see [PII, safety and toxicity filtering](/blog/machine-learning/training-data/pii-safety-and-toxicity-filtering).

Then the board shook.

![Public rank on a log scale against private rank for the top 20: the public leader finished 5th, while teams from public ranks 84, 159 and 226 climbed into the top 13](/imgs/blogs/kaggle-pii-data-detection-solutions-8.webp)

Climbers mostly trusted CV or ran simple models: Okumura 226 → 13, Broad 159 → 9, Amed 84 → 8, Rai 28 → 3. Public leaders fell: R & T & M 1 → 5, M & Y & K 5 → 14, bird 6 → 17. The public slice had no `PHONE_NUM` and few rare classes, so it rewarded tuning for names. With neighbours 0.0002 apart, some of the reshuffle is plain noise, and the 25th-place team named itself "THE SHAKING AGENCY LAB".

## 10. What did not work

The negative results are listed in each section above; one deserves a second look. Faker replacement or insertion did not help 8th, yet 4th's and 6th's recipes depend on Faker. One plausible reading, ours rather than any writeup's: 4th and 6th had an LLM write an essay around the planted values, while 8th swapped values into existing essays. An LLM writing around a name also writes the context that signals it; a swapped string arrives without one. And the most common negative across the long tail was public-tuned rules: 72nd lost 0.005 on private to them, and 142nd describes the same overfit.

## 11. Lessons that transfer

1. **An LLM is a data factory for a small model.** A stronger generator beat a bigger ensemble (4th).
2. **Translate the metric into the decision rule.** Under F5, shrink the background class: O weight 0.05 (1st), O probability x0.02 to 0.03 (2nd), O weight 0.01 (18th).
3. **Post-processing from OOF error analysis is worth a model.** 1st called its rule layer "the key".
4. **Check the plumbing between tokenizers.** The `\n`-in-address bug was worth +0.003 (11th).
5. **Audit external data per class** before using it (8th).
6. **Probe what the public board does not contain.** Public leaders finished 5th, 14th and 17th.

### If you enter a competition like this

- Price a miss against a false alarm from the metric first, and build it into the loss or decision.
- Count positives per class; generate rare classes, and an evaluation set for them (3rd).
- Unit-test the token mapping on whitespace and newlines before modelling, and keep one long-context model even if short contexts win CV.

Related posts in this series: [Eedi: mining misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) and [MAP: student math misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) cover two more education-data competitions where synthetic data mattered, and [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) shows the opposite regime, where fitting a bigger model into the notebook was the lever.

## References

**Competition**

- [The Learning Agency Lab: PII Data Detection competition page](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data)

**Writeups by rank**

- 1st, Fold Zero: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374)
- 2nd, dott: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352)
- 3rd, Rai: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482)
- 4th, Luca Massaron and team: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367)
- 5th, R & T & M: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306)
- 6th, Yusuke Nakayama: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304)
- 7th, Mike & Wasjaip: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497310)
- 8th, Amed: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323)
- 9th, Nicholas Broad: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177)
- 11th, I, C, S, J (trick only): [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184)
- 12th, GoGo: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130)
- 13th, Yuki Okumura: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371)
- 14th, M & Y & K: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968)
- 18th, Dileep Jayamal (titled "19th"): [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266)
- "20th", Yacine Bouaouni (not on the final board): [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497405)
- 22nd, sinchir0 and team: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497180)
- 23rd, nishimoto: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497258)
- 25th, Zhecheng Li and team: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497220)
- 29th, Yannan Chen: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497187)
- 37th, Rushali Grandhe: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497293)
- 61st, Hyunsoo Lee: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497181)
- 66th, sue124 and Tkc: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/499380)
- Public 29th, private 66th (as titled), Mohamad Jaallouk: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497353)
- 70th, Shohei Goda: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497211)
- 72nd, SUNFADED: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497315)
- 87th, Maksym Dolgikh: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497399)
- 88th, crayola: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497438)
- 89th main and 19th efficiency, 🍀<->🍀: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497255)
- 128th, Andreas Bisiadis: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497381)
- 142nd, Hajime Tamura: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497183)
- Rank not stated, Ritesh Bhalerao: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497292)
- Rank not stated, Qishen Ha: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497291)
- Rank not stated, Noir.s: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497175)
- Efficiency 3rd, Devin Anzelmo: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/506133)
- Efficiency 7th, Zhongkai Shangguan: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497475)
- Efficiency 11th, Martin Bielik: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498089)
- Efficiency 22nd, Takamichi Toda: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497564)
- Efficiency, public-board 5th: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497534)
- Efficiency, ippeiogawa: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498169)
- Efficiency, Shamil Yagiyayev: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497908)
- Efficiency, Stochoshi G: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497185)
- No writeup found: 10th DarioAr, 15th Team Espresso, 16th Falcon&takaito, 17th bird, 19th Gleb Anferov, 20th JungleBeastDS

**Code**

- 1st: [bogoconic1/pii-detection-1st-place](https://github.com/bogoconic1/pii-detection-1st-place)
- 3rd: [srai9/pii-data-detection-3rd-place-solution](https://github.com/srai9/pii-data-detection-3rd-place-solution)
- 9th: [nbroad1881/pii-data-detection](https://github.com/nbroad1881/pii-data-detection)
- 13th: [okumura2997/kaggle-pii-solution](https://github.com/okumura2997/kaggle-pii-solution)

**Papers and other sources**

- Forum thread: [external datasets](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473139)
- Forum thread: [Mixtral essays](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/472221)
- Forum thread: [4,400 generated texts](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/469493)
- Forum thread: [truncation](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473011)
- Forum thread: [no PHONE_NUM on public](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/480067)
- Forum thread: [metric fix](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/483538)
