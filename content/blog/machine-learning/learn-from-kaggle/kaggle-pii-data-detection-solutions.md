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
readTime: 59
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

How much each table-stakes technique was worth, as far as the writeups say:

- **DeBERTa-v3-large token classification.** What: a 435M-parameter encoder labelling every sub-token. Why here: long inputs, fast inference inside 9 hours, and nothing else tried (Longformer, RoBERTa, Gemma-2B, causal LMs) beat it. Assessment: not an edge, a floor; the spread among teams using the same backbone was 0.005.
- **Broad's Mixtral essays.** What: 2,355 generated essays with planted PII. Why here: they multiplied the positive examples of a set where 86% of essays had none, with labels matching the hosts' conventions (8th's audit scored 0.998 on it). Assessment: the single most valuable public artifact of the competition; its author's own score moved from 0.854 to 0.888 public on adding it.
- **Recall bias on O.** What: an O loss weight of 0.01 to 0.1, or P(O) scaled by 0.02 to 0.03, or a P(O) threshold. Why here: F5 prices a miss at 25 false alarms. Assessment: free, essential, and the one choice every top team made; the variants are near-equivalent, and what separated teams was whether the threshold was tuned on OOF or on public.
- **Large ensembles.** What: six to fourteen DeBERTa models. Why here: noisy labels and tiny classes make single models unstable. Assessment: worth less than it looks: 8th's single 5-fold model and 3rd's single backbone both finished above ensembles of ten or more.
- **The address newline fix.** What: a placeholder token or a fill rule for `
` inside STREET_ADDRESS. Why here: a tokenizer artefact the public notebooks shared. Assessment: +0.003 for a one-line fix, the best return per hour in the competition, and a reminder to unit-test tokenizer alignment before modelling.

**What separated the top 5 from 6 to 20.** No single technique, but three things the top-5 writeups share and ranks 6 to 20 mostly have one or two of: **stronger or staged synthetic data** (1st's own 2,000 essays, 4th's 4,600 from Llama-3-70B, 3rd's and 5th's pre-training on external essays); **long inference contexts** (4th at 4,000 tokens, 5th's best private member at 4,096); and **a large rule layer tuned on out-of-fold (OOF) errors** (1st, 2nd, 3rd).

**Contradictions.** The writeups disagree on three points (context length is a fourth: 5th versus 9th, below):

| Question | One side | Other side |
|---|---|---|
| mpware's essays | Useful as pre-training (3rd); best single model when used alone (the "20th" post, 0.967) | Harmful directly for some classes (3rd); labels disagree on ID_NUM and USERNAME (8th) |
| Post-processing | "The key" (1st); central to 2nd, 3rd, 14th | 12th used none; 72nd lost 0.005 private to public regex rules |
| Faker PII injection | Core of 4th's and 6th's data recipes | 8th: replacing or inserting Faker PII did not help |

"External data" was never one thing: each public set had its own labelling conventions (8th measured them, below).

## 6. The winning solution, explained

Fold Zero were Patrick Chan, Gaurav Rawat, YoungPaik, Geremie Yeo and Yevhenii Maslov, writeup by Geremie Yeo ([497374](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374)), with training code at [bogoconic1/pii-detection-1st-place](https://github.com/bogoconic1/pii-detection-1st-place) and inference at [pii-1st-place-solution](https://www.kaggle.com/code/yeoyunsianggeremie/pii-1st-place-solution). They were 14th on the public board. The account below follows the writeup and the team's answers in its comments, then checks it against what else they published: the training code (MIT licence), the inference notebook and a short [walkthrough video](https://www.youtube.com/watch?v=v98oFyLj0CA) on Kaggle's channel. Where they report no number, this section says so.

![First place pipeline: competition essays plus three generated sets feed 4-fold training with O weight 0.05, ten DeBERTa-v3-large variants in seven groups, an Optuna-tuned weighted vote, and a rule layer, to private F5 0.96988](/imgs/blogs/kaggle-pii-data-detection-solutions-6.webp)

### The intuition: the encoder is fine, the inputs and outputs are not

A DeBERTa-v3-large trained on the competition data already spots names well. Its failures are at the edges: too few addresses and phone numbers, a calibration where "O" is almost always right, and mistakes a human catches at a glance (a lowercase "name", an email without `@`). So the winners worked on both ends: more PII going in, a rule layer coming out, and in between an ensemble that lets each model keep its own idea of where "O" stops.

### The mechanism: data in

Training data was the competition's 6,807 essays plus Broad's Mixtral-generated essays ("by far the most useful!"), mpware's Mixtral-8x7B essays and about 2,000 of their own, written with a public essay-generation notebook by minhsienweng and released as `external_data_v8.json` (which also contains Broad's set). PII-free essays were **not** downsampled. Every such set works the same way: put the PII (typically from Faker) in the LLM's prompt, and because you chose the values, the labels come free. Below is an illustrative toy, with a template standing in for the LLM.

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

**Assessment:** the data recipe is the same one 12 of 13 writeup teams used, so it is the price of entry rather than the edge. Fold Zero's own 2,000 essays were "used for some training runs", not all, and the writeup gives no ablation for them; what the comments do credit is the *order* in which datasets were used, which is the distillation story below.

### The mechanism: the models

Training: 4 folds by `document % 4`, then one or two full fits per experiment; 13 labels (BIO kept, unlike 2nd place); maximum length 1,600 to 2,048; 3 to 4 epochs at learning rate 1e-5; and an O-class loss weight of 0.05, a twentieth of a PII token's. The README lists the hardware: 8 NVIDIA A100 40GB. Training time and inference runtime are not reported. Diversity came from four variants of the same backbone, each with its reported effect where one exists:

- **Multi-sample dropout** ([Inoue, 2019](https://arxiv.org/abs/1905.09788)): several dropout masks on the final hidden state, losses averaged. The writeup says it gave "a better-fitted train curve and less of spikes". Asked in the comments what it bought, the team answered: the same public score, **+0.004 on private**. That is the cleanest ablation in the post, and a reminder that a variant the public board scores as neutral can carry a private gain.
- **A BiLSTM layer before the classifier.** Smoother training and good CV-to-LB correlation, but it produced NaN losses until the LSTM was initialised by hand (Xavier for input weights, orthogonal for recurrent weights, zero bias) and checkpoints were saved with `save_safetensors=False`. No score delta reported; it was kept for diversity.
- **Knowledge distillation** ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)), the variant the team calls "the magic model". Some models had been trained on disparate datasets; the best multi-sample-dropout model became a teacher for a student trained on a *different* dataset with the *same* folds, so the teacher's out-of-fold soft labels never leak. The loss, quoted in the writeup: weighted cross-entropy on hard labels times alpha, plus KL divergence between student and teacher at temperature 3, scaled by T squared, times (1 - alpha); alpha started at 0.5 and was "slowly reduced". In the comments the team describes the winning run as training first on mpware's and their own set, then a second time on Broad's set plus the competition data. Reported gain: **+0.005 to 0.01 on CV and LB**. More background in [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals).
- **First- and last-name swap augmentation**, used in one run (`exp073`). The motivating case is document 7779, where "Leroy" is both a B- and an I-NAME_STUDENT; swapping teaches that position, not the string, decides the prefix. No delta reported.

![Temperature 3 flattens the teacher's distribution so the student also learns that I-NAME_STUDENT was the runner-up; Fold Zero reported +0.005 to 0.01 from distillation](/imgs/blogs/kaggle-pii-data-detection-solutions-18.webp)

The figure uses made-up teacher logits for one "Leroy" token. At temperature 1 the teacher's top label leads the runner-up by 0.412 in probability; at temperature 3 the lead shrinks to 0.111, so the KL term now spends real gradient on the second guess. Why distillation worked here, in our reading: the noisy, convention-laden external sets (8th measured how far mpware's ID_NUM and USERNAME labels sit from the hosts') are better consumed as a teacher's *opinion* than as hard labels, and the temperature passes on exactly the information "this is a name, and if not B- then I-" that matters where 13 BIO labels split a scarce class in two. It is the same move as 3rd place's two-stage diet (pre-train on mpware, fine-tune on competition plus Broad), reached by a different route.

### The mechanism: the weighted vote

Ten models in **seven groups** were combined by a weighted vote, not a probability average. Each group first turns its own probabilities into hard labels with per-label thresholds on P(O): the argmax is taken over the PII labels, and the token keeps that label if P(O) is below the label's threshold, otherwise it is O. Thresholds were picked per label and per model from the grid 0.1, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99. Then each group's yes vote counts with its weight, and the token is PII when the sum clears a vote threshold. Weights and threshold were tuned by Optuna on out-of-fold predictions; the team posted the values for their best selected private submission, which the toy below uses (the per-group thresholds and the probabilities are made up).

```python
# Illustrative toy of 1st place's decision layer. The group weights and the vote
# threshold are the values Fold Zero published; the per-group thresholds and the
# probabilities are made up.

WEIGHTS = {"custom-model-23": 2.314, "custom-model-distil": 8.743, "exp073": 4.958,
           "custom-model-bilstm": 2.070, "exp076": 4.596, "basic-model-2": 9.942,
           "custom-model-2": 2.551}
VOTE_THR = 14.721

def group_says_pii(p_o, o_thr):
    """A group calls the token PII when P(O) falls below that group's own threshold."""
    return p_o < o_thr

def vote(p_o_by_group, thr_by_group):
    yes = [g for g in WEIGHTS if group_says_pii(p_o_by_group[g], thr_by_group[g])]
    score = sum(WEIGHTS[g] for g in yes)
    return score, score >= VOTE_THR, yes

thr = {g: t for g, t in zip(WEIGHTS, [0.90, 0.99, 0.95, 0.90, 0.95, 0.99, 0.85])}
print(f"total weight {sum(WEIGHTS.values()):.2f}, vote threshold {VOTE_THR} "
      f"= {VOTE_THR / sum(WEIGHTS.values()):.1%} of it")

token_a = {"custom-model-23": 0.97, "custom-model-distil": 0.95, "exp073": 0.96,
           "custom-model-bilstm": 0.93, "exp076": 0.97, "basic-model-2": 0.98,
           "custom-model-2": 0.90}
token_b = {"custom-model-23": 0.80, "custom-model-distil": 0.999, "exp073": 0.90,
           "custom-model-bilstm": 0.85, "exp076": 0.97, "basic-model-2": 0.995,
           "custom-model-2": 0.70}
for name, tok in [("A (two heavy groups agree)", token_a), ("B (four light groups agree)", token_b)]:
    s, ok, yes = vote(tok, thr)
    print(f"token {name}: yes={yes} score={s:.2f} -> {'PII' if ok else 'O'}")

# Name propagation: one confident tag becomes three.
essay = ["Lindsey", "wrote", "this", ".", "Lindsey", "used", "Mind", "Mapping", ";", "Lindsey", "agreed"]
pred = ["NAME_STUDENT"] + ["O"] * 10
names = {w for w, p in zip(essay, pred) if p == "NAME_STUDENT"}
prop = ["NAME_STUDENT" if w in names and w.istitle() else p for w, p in zip(essay, pred)]
print("before:", sum(p != "O" for p in pred), "tags; after:", sum(p != "O" for p in prop), "tags")

def f5(tp, fp, fn):
    return 26 * tp / (26 * tp + 25 * fn + fp)
print(f"F5 with 1 of 3 found: {f5(1, 0, 2):.3f}; with 3 of 3: {f5(3, 0, 0):.3f}")
```

```console
$ python3 -I vote.py
total weight 35.17, vote threshold 14.721 = 41.9% of it
token A (two heavy groups agree): yes=['custom-model-distil', 'basic-model-2'] score=18.69 -> PII
token B (four light groups agree): yes=['custom-model-23', 'exp073', 'custom-model-bilstm', 'custom-model-2'] score=11.89 -> O
before: 1 tags; after: 3 tags
F5 with 1 of 3 found: 0.342; with 3 of 3: 1.000
```

![First place's weighted vote with its published weights: the two heavy groups (8.74 + 9.94) clear the 14.72 bar, four light groups (11.89) do not](/imgs/blogs/kaggle-pii-data-detection-solutions-17.webp)

The figure rounds the weights to two decimals, so token A reads 18.68 there and 18.69 in the toy, which sums the published weights before rounding. The published weights are a result in themselves: the distilled group (8.74) and a plain group (9.94) together hold 53% of the total weight. No single group can call a token PII on its own, the two heavy groups together always can, and the four lightest groups together (11.53) never can: a light, diverse model can tip a close call but cannot overrule the strong ones. Why vote rather than average? The team's answer in the comments: each model has a different optimal threshold, and pushing a model past its own optimum "only outputs more false positives which will drop the F5 score drastically"; they tried averaging early and voting with only 2 to 3 groups, and neither worked as well.

### The mechanism: the rule layer

The writeup calls post-processing "the key towards improving our CV and LB", derived "mostly from patterns observed from mistakes in the OOF predictions":

| Rule | What it catches |
|---|---|
| Per-label thresholds | Each class gets its own recall-precision trade |
| Drop `NAME_STUDENT` not title-cased, or with a digit or underscore | Usernames and words mistaken for names |
| Propagate a predicted name to every occurrence in the essay | The model found "Saman" once and missed it elsewhere (document 2722) |
| `PHONE_NUM` with 9 or more digits becomes `ID_NUM` | Student numbers read as phones |
| Repair `\n` inside `STREET_ADDRESS` | The alignment hole from section 3 |
| Three consecutive B-USERNAME with a hyphen or dot in the middle: the 2nd and 3rd become I-USERNAME | Usernames split at punctuation |
| Drop `ID_NUM` under 4 or over 25 characters, `URL_PERSONAL` under 10, `EMAIL` without `@` | Short-fragment false positives |
| Span repair for `NAME_STUDENT` and `ID_NUM`, then a regex fallback | Structured types missed outright |

![Name propagation and filters on an illustrative essay: one confident NAME_STUDENT tag is copied to the name's two other occurrences, while a lowercase name, a three-character ID and an email without @ are dropped](/imgs/blogs/kaggle-pii-data-detection-solutions-16.webp)

The one number the team gave: asked which trick mattered most, they answered that post-processing "by far" did, boosting a single model by **+0.01 on public LB**. That is at least as large as distillation's gain and roughly 50 times the 0.00018 gap to 2nd place. Name propagation is the F5 logic in miniature: the toy's essay goes from 0.342 to 1.000 when one confident tag is copied to the name's other two occurrences, because a miss costs 25 and a false alarm 1. To hedge against the rules overfitting, two of the three final submissions used the full rule layer and one a more conservative version.

### What the published code and video add

The writeup gives deltas without baselines. The team's [video](https://www.youtube.com/watch?v=v98oFyLj0CA) supplies the baselines; the numbers here are read from its auto-generated captions, so treat the last digit with care.

| Configuration | CV | Public | Private |
|---|---|---|---|
| Best single model (pre-train on external, fine-tune on competition), 4 folds | 0.978 | 0.974 | 0.966 |
| Final ensemble | 0.980 | not stated | 0.96988 |
| Gain from all post-processing rules | not stated | +0.009 | +0.007 |

![First place from best single model to final ensemble: CV 0.978 to 0.980, private 0.966 to 0.96988, with post-processing alone worth 0.009 public and 0.007 private](/imgs/blogs/kaggle-pii-data-detection-solutions-19.webp)

Read the columns together. The ensemble adds 0.002 on CV but about 0.004 on private, so its value shows mainly on data the team never tuned on. The rules are worth 0.007 on private, roughly 39 times the 0.00018 margin over 2nd place. The video also reports that two runs with identical settings could differ by 0.01 on the leaderboard, which is as large as the post-processing gain itself and larger than any single modelling trick. That is the strongest argument for their ten-model vote: it averages out seed noise that no amount of single-model tuning can.

The [published ensemble](https://www.kaggle.com/code/yeoyunsianggeremie/pii-1st-place-solution) also lists what each group is and where its per-label thresholds sit (order: EMAIL, ID_NUM, NAME_STUDENT, PHONE_NUM, STREET_ADDRESS, URL_PERSONAL, USERNAME).

| Group | Models | Weight | Thresholds on P(O) |
|---|---|---|---|
| basic-model-2 | 2 full fits | 9.942 | .5 .6 .8 .5 .5 .5 .8 |
| distilled | folds 0 and 1 | 8.743 | .5 .6 .8 .5 .5 .5 .8 |
| exp073 | 1 | 4.958 | .5 .9 .9 .6 .6 .5 .9 |
| exp076 | 1 | 4.596 | .5 .9 .9 .6 .6 .5 .9 |
| custom-model-2 | 2 full fits | 2.551 | .5 .6 .8 .5 .5 .5 .8 |
| custom-model-23 | 1 full fit | 2.314 | .5 .6 .8 .5 .5 .5 .8 |
| BiLSTM | fold 3 | 2.070 | .5 .6 .8 .5 .5 .5 .8 |

A token may take a PII label when P(O) is below the threshold, so a higher number means more recall. There are only two distinct threshold rows: exp073 and exp076 run far more aggressive than the rest on ID_NUM, NAME_STUDENT and USERNAME. So "per label and per model" tuning collapsed in practice to two profiles, which is less to overfit than the description suggests. Inference tokenises without truncation or stride, one essay at a time.

**The distillation loss, as released.** From [`distillation.py`](https://github.com/bogoconic1/pii-detection-1st-place/blob/c91a0d552dfdcfd651f6c6e057f1fa339c291167/distillation.py#L932-L953):

```python
with torch.no_grad():
    teacher_outputs = self.teacher_model(**inputs)

teacher_logits = teacher_outputs.logits
logits = outputs.logits
loss_fct = torch.nn.CrossEntropyLoss(
    weight=self.class_weights.to(self.args.device)
)

loss_student = loss_fct(
    logits.view(-1, self.model.config.num_labels), labels.view(-1)
)
distillation_loss = (
    torch.nn.KLDivLoss()(
        F.log_softmax(logits / self.temperature, dim=-1),
        F.softmax(teacher_logits / self.temperature, dim=-1),
    )
    * self.temperature**2
)
loss = loss_student * self.alpha + distillation_loss * (1 - self.alpha)
```

Line by line: the teacher runs without gradients on the same batch; the hard-label term is weighted cross-entropy, where the O weight lives; the soft term compares both distributions at temperature 3 and multiplies by 9 to restore gradient scale; `alpha` mixes them. Two details matter. First, `KLDivLoss()` with no argument uses `reduction='mean'`, which divides by every element (batch, sequence and all 13 labels), not by the number of tokens, so the soft term is 13 times smaller than the per-token KL the formula implies. Second, that call applies no mask, so padding positions count too. In the released file `alpha` stays at 0.5, with no sign of the "slowly reduced" schedule. None of this makes the reported +0.005 to 0.01 wrong, but it means the distillation signal was much gentler than the written loss suggests, and anyone copying it with `batchmean` is running a different experiment.

**Name propagation, as released.** From [`src/piidd_postprocessing.py`](https://github.com/bogoconic1/pii-detection-1st-place/blob/c91a0d552dfdcfd651f6c6e057f1fa339c291167/src/piidd_postprocessing.py#L418-L432), called with a frame already filtered to NAME_STUDENT predictions:

```python
def postprocess_same_name(df, doc2tokens, doc_id):

    same_names = []
    doc_piis = set(df["token_str"].unique())
    for i in range(len(doc2tokens[str(doc_id)])):
        cur = doc2tokens[str(doc_id)][i]
        if len(cur) > 1 and cur in doc_piis:
            if len(same_names) > 0 and same_names[-1][1] == i - 1:
                same_names.append([doc_id, i, "I-NAME_STUDENT", cur, 0])
            else:
                same_names.append([doc_id, i, "B-NAME_STUDENT", cur, 0])
```

It collects the strings ever tagged as a name in the essay, scans every token, and tags each exact match longer than one character, choosing `I-` when the previous token was also matched. There is no confidence condition: one weak prediction is enough to tag every copy. That is correct under F5 and would be harsh under precision-weighted scoring.

**Where the code and the writeup differ.** These are worth knowing before copying the recipe:

| Writeup says | Released code or config shows |
|---|---|
| PII-free essays were not downsampled | the exp073 and exp076 configs keep only 20% of them |
| Freezing layers did not work | the same two configs freeze 6 layers |
| Learning rate 1e-5, 3 to 4 epochs | configs use 2e-5 to 8e-5 and 3 to 10 epochs |
| O-class weight 0.05 | not applied in exp073 and exp076, which train with the default unweighted loss |

The released repository may not be the exact state of every submitted run, but the safe reading is that the seven groups differed in training data, sampling and freezing as well as in architecture. That is more real diversity than "four variants of one backbone". The regex fallback for phone numbers also has a bug as released: the loop that records matched spans sits outside the loop over matches, so only the last phone number found in an essay is added. The notebook's rule layer goes further than the writeup's table, for example dropping ID_NUM strings that parse as dates and titles such as Dr, Mr, Ms and Mrs tagged as names.

### What did not work, and why they beat 2nd place

The writeup lists nine failures: MLM pre-training on essays; freezing layers (which 5th and 6th used successfully, so this is about their setup, not a law); repairing I-URL_PERSONAL predictions; causal-LM inference ("too slow"); training or inference with stride (4th, by contrast, inferred at 4,000 tokens with stride 1,024); Longformer and LLM backbones; label-specific models; augmenting with rare or multinational names; and pseudo-labelling the test set. On the label-specific NAME_STUDENT model the comments add the reason: it missed the same hard names as the all-label models ("Miriam, Cobus Mpanza, Bk Bk, Art Street") and so "didn't add diversity".

Why did this beat dott's simpler bag by 0.00018? Honestly, a margin of a few tokens on 75% of the test is not evidence that one recipe is better. What the writeups do show is where the two differ: dott averaged six full-data models of one architecture and applied one global O scale tuned on public; Fold Zero tuned every threshold and weight on out-of-fold predictions, added a distilled member and three architectural variants, and ran a bigger rule layer. The first design is cheaper; the second is less exposed to the public board, which held no `PHONE_NUM` at all.

**Assessment:** roughly, the rule layer carried the most (+0.01 public on a single model, +0.009 public and +0.007 private for the full set in the video), distillation the next (+0.005 to 0.01), and the variants supplied the diversity the vote needs (+0.004 private for multi-sample dropout). The machinery is fragile in one specific way, Optuna weights and per-label thresholds tuned on four folds of a small positive set, and the team hedged it explicitly with a conservative submission. What transfers to real PII redaction is the shape rather than the numbers: generate labelled data, distill noisy sources instead of mixing them, decide per class against the cost of a miss, and write rules from your own error list, not from a public notebook.

## 7. Ranks 2 to 10, one section each

Each section covers what the team did, why it fitted this data and metric, and a closing assessment: how much of the result the idea carries, what it cost, and whether it travels.

### 2nd: dott, collapse the labels and scale the O

dott ([497352](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352), inference at [piid-2nd-place-solution](https://www.kaggle.com/code/dott1718/piid-2nd-place-solution)), solo, called his solution "in the end not very complicated", and the writeup bears that out: three decisions, each cheap.

**Words, not sub-words.** He fed the competition's own word list to the tokenizer with `is_split_into_words=True` and averaged the sub-token probabilities back to each word. Whitespace tokens were ignored by the tokenizer and defaulted to O. This sidesteps most of the alignment bugs other teams spent weeks on, because the unit the model predicts is the unit the metric scores.

**Drop B- and I-.** He trained on 7 PII classes plus O instead of 13 plus O, because in this data "whitespaces and other words always separate the consequent PII items", so the BIO prefixes can be rebuilt exactly by rule. Why it fits: with only 945 essays carrying any positive, splitting NAME_STUDENT into B- and I- halves the examples per class for no information the metric cannot recover. 5th's takai380, 6th, 8th and 29th made the same call; 29th measured it (13-label models never passed 0.96 public, 8-label ones reached 0.972).

**Scale O, then argmax.** He multiplied P(O) by a coefficient "tuned on public LB scores, but consistently 0.02-0.03" before the argmax.

![Scaling the O probability by 0.025: a name token with P(O) 0.93 and P(NAME) 0.06 flips to NAME, while a function word with P(O) 0.995 and P(NAME) 0.004 stays O](/imgs/blogs/kaggle-pii-data-detection-solutions-7.webp)

At 0.025, a PII class wins whenever its probability exceeds 1/40 of O's: a 6% name becomes a name, a 0.4% one does not. That is the first toy's `decide` function, and it is F5 written as a decision rule: a miss costs 25 false alarms, so a class one-fortieth as likely as O is worth predicting.

Models: a bag of 6 deberta-v3-large models trained on full data, maximum lengths 512, 1,024 and 2,048 with stride 32, batch 8, learning rate 2e-5 over 4 epochs with cosine annealing and 1 warmup epoch, AdamW. Broad's set was mixed in at sample weight 0.5. Other backbones "performed worse on CV and LB"; augmentations "seemed promising on public LB and CV" but did not make the best submission. Post-processing: name propagation within an essay, then relabelling 1-character and non-title-case strings to O (a lone "." predicted as a name had been propagated through whole essays), and forcing `\n` to STREET_ADDRESS. He notes `\n` occurred only twice in the training data, both inside addresses, and guesses the hosts' surrogate addresses introduced it; forcing it fixes two tokens per address (the `\n` itself and the following B- that becomes I-).

**Assessment:** this is the best cost-to-score ratio in the top 10. One architecture, no distillation, no stacking, 0.00018 behind first and up from 7th on public. The O scale carries most of the recall gain and is free; the 7-class trick is a real modelling improvement that transfers to any NER task whose spans never touch. The one weak spot is that the coefficient was tuned on public, which lacked PHONE_NUM; the fact that it sat in a narrow 0.02 to 0.03 band is what made it safe.

**From the published notebook and weights.** dott released the [six checkpoints](https://www.kaggle.com/datasets/dott1718/piid-modelweights) (MIT) and the inference notebook, but deliberately no training code. The bag is one model at 512 tokens, three at 1,024 and two at 2,048, and probabilities are pooled over every window of every model for each word. The whole decision layer of the [notebook](https://www.kaggle.com/code/dott1718/piid-2nd-place-solution) fits in a few lines:

```python
probs[:,0] *= scaler                      # column 0 is O, scaler = 0.02
preds_df["preds"] = probs.argmax(-1)
# ... merge back to tokens, missing words become O
test_chunk_df.loc[test_chunk_df["tokens"] == "\n", "preds"] = 5   # STREET_ADDRESS
test_chunk_df.loc[(test_chunk_df["preds"] == 1)
                  & (~test_chunk_df["tokens"].str.istitle()), "preds"] = 0
# propagate: max class id per (document, string); if it is 1, every copy is a name
```

The comments document what the code cannot: the same model with different seeds scored anywhere from 0.960 to 0.974 on the public board, CV and LB were too unstable to fit per-class thresholds, and moving from 512 to 1,024 tokens helped more than a shorter stride. He published no ablation table. Two subtleties sit in the code. Propagation fires only when the highest class id for that string is 1 (NAME_STUDENT), so a string also predicted as a URL or username somewhere in the essay is not propagated. And the writeup says 1-character strings are relabelled O, while the notebook tests only `istitle()`, which a single capital letter passes. The 0.014 seed spread is the number to remember: it is why a single global scale, rather than seven tuned thresholds, was the sensible choice.

### 3rd: Rai, one backbone and a two-stage diet

Rai ([497482](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482), whose linked training repository is no longer online) shows the recipe mattering more than the ensemble. One backbone, deberta-v3-large, trained in two stages: **pre-train on mpware's Mixtral essays**, then fine-tune on the competition data plus Broad's set. In his words, mpware's set "was very useful but using it directly reduced the model's performance for some of the classes. However, using it for pre-training increased both CV and LB." He then retrained on full data with several seeds.

![Third place's two-stage diet: pre-train on mpware's essays, fine-tune on competition data plus nbroad's set, refit with several seeds, while a separate pile of generated essays is used only to evaluate rare classes](/imgs/blogs/kaggle-pii-data-detection-solutions-9.webp)

Why it fitted, in our reading: mpware's essays show PII in many surface forms but label some types differently from the hosts (8th measured this: his model scored 0.40 on mpware's ID_NUM and 0.48 on its USERNAME), so a first stage teaches what PII looks like and the second restores the hosts' conventions. It is the same idea Fold Zero reached through distillation.

Details: `\n\n`, `\t\r` and `\n` added as new tokens ("helpful"); learning rate 1e-5, batch 2 with gradient accumulation 2, warmup 0.1, 2 epochs; stratified 5-fold CV on PII present or absent, well correlated with public. The second idea is about **validation, not training**: because `PHONE_NUM` and other classes had zero or few examples in train and on public, neither CV nor the board could say how the model did on them. He generated his own Mistral essays and pulled in external sets purely to evaluate those classes, "definitely helpful". Post-processing came from OOF errors: an O threshold as in the public notebooks, then false-positive rules for very short predictions, common instructor names and titles (Mr, Mrs, Dr), and a fix for names that appear as both B- and I- in one essay (the same "Leroy" case Fold Zero augmented for). Did not work: relabelling train, other backbones, per-class models, more external data, a second-stage false-positive model.

**Assessment:** 28th on public to 3rd on private with one architecture is the strongest evidence in the competition that the data schedule matters more than model count. The stage order costs nothing extra at inference. The synthetic evaluation set is the idea most worth stealing for production PII work, where the rare classes (phone numbers, addresses) are exactly the ones a validation split never contains. What is not reported: any number for the gain from pre-training alone, so its share of the 0.96950 cannot be separated from the rules.

**What survives of the code.** Rai's own repository now returns 404. A [third-party copy](https://github.com/zhanyi0119/pii-data-detection-3rd-place-solution) (MIT) matches the writeup and the author's two public datasets, [final weights](https://www.kaggle.com/datasets/rai555/pii-model-with-mp-pretrain-fulldata) and the [stage-1 checkpoint](https://www.kaggle.com/datasets/rai555/pii-data-detection-3rd-place-add-data), but it cannot be verified as the original, so read what follows with that caveat. Its config trains both stages at 1,024 tokens for 2 epochs, infers at 2,560, and decodes by taking the best PII class unless P(O) reaches 0.9875, a far more recall-hungry setting than the thresholds most teams reported:

```python
preds_without_O = raw_preds[:,:,:13].argmax(-1)
O_preds = raw_preds[:,:,13]
threshold = cfg.train_params.pred_thresh
preds2 = np.where(O_preds < threshold, preds_without_O , preds)
```

Line one picks the best of the 13 PII labels ignoring O; line two reads P(O), stored last; the final line overrides the plain argmax wherever O is not almost certain ([source](https://github.com/zhanyi0119/pii-data-detection-3rd-place-solution/blob/8c712d4de11983b0be13542aff342b1adea971e9/code/train.py#L207-L212)). The log shipped with the final weights shows the effect, F5 with plain argmax against F5 with the rule:

| Fold | Argmax | O rule at 0.9875 |
|---|---|---|
| 3 | 0.979 | 0.987 |
| 4 | 0.953 | 0.973 |

These are not out-of-fold scores, because the run trains on all data including the validation fold, and the log's run id does not clearly match the final checkpoints. The direction is credible, the size is not a measurement. The copy also shows that the "new tokens" are placeholder strings substituted into the word list for the three whitespace forms, and that none of the instructor-name or title rules in the writeup are in it.

### 4th: Llama3 70B is all you need

**Rashmi B, Luca Massaron, steubk, Aman Kapoor and Priyanshu Kumar** gave their writeup that title ([497367](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367)), and the title is the finding: a better essay factory. Personas came from Mistral-7B-Instruct, Gemini Pro 1.0 or GPT-3.5-turbo; each prompt also carried a sample of one design-thinking tool (Learning Launch, Visualization, Mind Mapping, Story Telling) and PII values from Faker. Llama-3-70B-Instruct and Mixtral-8x7B-Instruct, served with [vLLM](https://github.com/vllm-project/vllm), wrote about 4,600 essays. Non-PII samples where the model had flagged instructor or character names were paraphrased with [dipper-paraphraser-xxl](https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl) and added back, so the model saw names that must stay `O`.

![Fourth place's essay factory: a persona, a design-thinking tool and Faker PII go into a Llama-3-70B prompt, and the essay comes back with every planted value's label already known](/imgs/blogs/kaggle-pii-data-detection-solutions-10.webp)

Why it fitted: the real essays all answer one prompt about design-thinking tools, so a generator told which tool to write about produces essays that look like the test set, and a stronger model weaves the planted values into fluent prose around them. Their sentence: "A single model trained with dataset generated from Llama3 70B Instruct model is better than our best ensemble." Of the public sets, only Broad's worked for them.

How: two 5-fold sets of DeBERTa-v3-large, 10 models, with [focal loss](https://arxiv.org/abs/1708.02002) and a BiLSTM plus GRU head, 3 epochs, batch 1 or 2, learning rate 1e-5 or 2e-5, written in plain PyTorch. They trained at length 1,280 and **inferred at 4,000 with stride 1,024**, under 7 hours. Two details carry numbers: models trained with stride were "restricted to 0.967 on public", and training beyond 1,280 did not work. Every string for which `.isspace()` is true became a new `[SPACE]` token, which they call "high impact", and Unicode was normalised with `unidecode` so the two token mappings agreed. Folds were stratified by PII present or absent, because `document % 4` folds had high variance. Tried and dropped: a BERT classifier to filter false-positive names (teachers, fictional characters), an XGBoost validator on logit features, Longformer-base and Gemma-2B backbones, CoNLL-2003 NER pre-training.

**Assessment:** the generator upgrade carries this result, by the team's own single-model-beats-ensemble comparison, though no number is given for it. Its cost is real (a 70B model served for thousands of essays) but one-off and outside the 9-hour limit, which makes it the most transferable lever in the competition: if you can afford one strong generator run, it pays more than another five encoders. Train short, infer long is the second lesson and is cheap. Their failed false-positive filters tell the same story as 3rd's and 5th's: under F5, a model that removes predictions has to be almost perfect to pay.

**What the team published.** More than the writeup: the [Llama-3 dataset](https://www.kaggle.com/datasets/rashmibanthia/pii-llama3-70b-external-dataset) (MIT), [five fold weights](https://www.kaggle.com/models/rashmibanthia/pii-data-detection-deberta-v3-large) (MIT), an [inference notebook](https://www.kaggle.com/code/rashmibanthia/pii-data-detection-deberta-v3-large-4th-rank) and a [dataset comparison notebook](https://www.kaggle.com/code/rashmibanthia/pii-external-dataset-comparison-eda). No training code. The dataset file holds 4,632 essays, mean 812 tokens, and **every one contains PII**, against 945 of 6,807 in the competition train set. It has 13,257 names and exactly 6,522 each of the other six types, which points to a fixed bundle of values planted per insertion.

![PII density: 945 of 6,807 competition essays contain PII, about 14 percent, while all 4,632 Llama-3 essays do](/imgs/blogs/kaggle-pii-data-detection-solutions-21.webp)

The prompt has three parts: a system message casting the model as a fictitious student persona in a design-thinking course, a task naming one tool with a required length and section list (at least 800 words, seven to ten paragraphs), and a full one-shot sample reflection for that tool. The one-shot example is probably what makes the style match, more than the model size alone, though the team ran no ablation to separate the two.

The released model card says 1,280 tokens, 3 epochs, batch 1, learning rate 1e-5 for all five folds. The notebook runs those five at up to 5,000 tokens with no stride, averages logits, and applies an O threshold of 0.85 and a single filter that drops the token "Dr". The writeup describes ten models, 4,000 tokens with stride 1,024 and more rules, so this is not the full scoring submission. Its head is also more specific than "BiLSTM and GRU": two parallel 2-layer bidirectional branches on the backbone output, mixed by a fixed 0.5 weight that is not learned.

```python
lstm_output_new = self.lstm_weights * lstm_output + (1 - self.lstm_weights) * gru_output
logits = self.fc(lstm_output_new)
```

Here `lstm_weights` is a parameter created with `requires_grad=False`, so the head is a plain average of the two recurrent outputs. It is a cheap way to smooth a head's noise; nothing published says it beat a linear layer.

### 5th: R & T & M, one context length per member

**Ryota, takai380 and min fuka** ([497306](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306)) were 1st on public. Each member built an internal ensemble of DeBERTa-v3-large at one context length, 12 models in all, and the team then **voted across members**, which beat averaging on CV and public. AMP at inference fitted more models into the time limit.

![Fifth place's three members: the 128-token member led CV and public but scored lowest on private, while the 4,096-token member scored the team's best private](/imgs/blogs/kaggle-pii-data-detection-solutions-11.webp)

| Member | Train / inference length | Vote weight | CV | Public | Private |
|---|---|---|---|---|---|
| Ryota | 128 / 128 | 10 | 0.979 | 0.973 | 0.960 |
| takai380 | 512 / 512 | 13 | 0.977 | 0.975 | 0.965 |
| min fuka | 1,536 / 4,096 | 8 | not reported | 0.972 | 0.967 |

**Ryota**: 6 models at 128 tokens with train overlap 96 and eval overlap 64, absolute and relative position features (a 128-token window otherwise does not know where in the essay it sits), EMA, the backbone frozen for epoch 1 for faster convergence, loss weight 1 for O and 10 for PII, some models without B/I prefixes, and a staged diet: Broad, mpware and pjmathematician's sets first, then competition plus Broad. **takai380**: 512 tokens, stride 128, 5x loss on non-O tokens, no BIO tags ("these tags are rule-based and not data-driven"), and name rules: reject names that are not a capital followed by lowercase, and drop a name preceded by an article ("The Marias") unless "'s" follows. His single model 3 scored 0.969 private, above the team ensemble. **min fuka**: embeddings and the first 6 layers frozen, learning rate 2e-5, 3 epochs, batch 8 with accumulation 2, O weight 0.1, three models each on a different external set (mpware and two of valentinwerner's fixed-tokenisation sets), logits averaged, inference at 4,096 with stride 384, no rules at all: 0.972 public, 0.967 private, 0.968 with takai's rules.

Why it is instructive: short contexts won CV and public; the longest won private, and min fuka's part alone was gold level. One plausible reason, ours rather than the team's: only a long window sees a name introduced at the top and repeated at the end, and the context that says "this is the student" often sits far from the name. Did not work: a second-stage NAME_STUDENT false-positive model (+0.0005 CV, dropped "to avoid the complexity"), AWP, label smoothing, a GRU head, layer re-initialisation.

**Assessment:** diversity by context length is a sound ensemble idea, but the vote weights (10, 13, 8) were set where CV and public pointed, which here meant toward the short member that fell furthest on private. The table is the single most useful dataset in this competition for anyone choosing a context length: a 0.007 private gap between 128 and 4,096 tokens, invisible on the public board. The transfer lesson: when a property of the input (document length) differs in kind between short and long models, keep the long model even if validation does not ask for it.

**Ryota's repository.** One member published full training code, [nocchi1/kaggle-pii-5th-place-solution](https://github.com/nocchi1/kaggle-pii-5th-place-solution) (MIT); nothing was found for the other two members' parts, and the repo carries no score logs. The position features from the table are two numbers per token, `token_idx / document length` and `token_idx / 3298` (the longest document), projected up and added to the last two hidden states ([`model.py`](https://github.com/nocchi1/kaggle-pii-5th-place-solution/blob/4e2587da1aeb69de7c5a8de4a0fd9689b834e235/src/model/model.py#L78-L88)):

```python
def forward(self, input_ids, attention_mask, positions):
    x_pos = self.pos_emb(positions)
    x_bb = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
    x_bb = torch.cat(x_bb.hidden_states[-self.use_hidden_states :], dim=-1)
    x = x_bb + x_pos
    x = self.layer_norm(x)
    if self.lstm_type != "none":
        x, _ = self.lstm(x)
        x = self.dropout(x)
    x = self.head(x)
    return x
```

`pos_emb` is a linear layer from 2 inputs to the concatenated hidden size; `torch.cat` joins the last layers; adding before the LayerNorm lets a 128-token window know whether it is at the top of an essay (where names live) or in its last paragraph. The head is then a small 128-unit MLP, with an optional one-layer GRU in one config. The six configs vary only a few things: 13 or 8 labels, window 128 or 512, which external sets, GRU or not, EMA and a second stage trained after dropping most external data. All use a backbone learning rate of 1e-6 against 1e-4 for the head, and a sampler that up-weights windows containing PII, which the writeup does not mention. Positions and the sampler are both compensation for the short window: they restore context and class balance that 128 tokens destroy. A long-context model needs neither, which fits min fuka's private score.

The code also differs from the text in small ways: the README counts 13 models in the final vote where the writeup says 12, and the download script pulls a different third external set from the one the writeup names. Its post-processing is stricter than the writeup suggests: it drops phone numbers with fewer than 10 digits and street addresses under 10 characters.

### 6th: Yusuke Nakayama, a fine-tuned generator and a head on the scored tokens

Yusuke Nakayama ([498304](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304)), solo, was the only top-20 entrant to **fine-tune the generator**. Inspired by DAIGT's 2nd place, he fine-tuned Mistral-7B-Instruct-v0.2 on pairs from the training data: input = the design-thinking tool the essay is about, the essay's PII and the hosts' task instruction; output = the essay. He then sampled tools from nine (Visualization, Storytelling, Mind Mapping, Learning Launch, Brainstorming, Persona, Value chain analysis, Journey Mapping, Ethnography) and Faker PII, and generated 1,722 essays over several prompts. The point: a fine-tuned generator imitates the real essays' voice and PII placement rather than a chat model's.

His second idea is a head that trains on what is scored. DeBERTa's sub-token probabilities are spread to characters through the offset mapping, then averaged into each spaCy token with `scatter_reduce_(reduce="mean")` (an idea from Feedback Prize 2021), so the loss is computed on the exact tokens the metric reads.

![Sixth place's head: one word's sub-token probabilities are spread over its characters and averaged into the single spaCy token the metric scores, so training optimises the scored unit](/imgs/blogs/kaggle-pii-data-detection-solutions-12.webp)

Loss: 8 classes without BIO, focal loss with O weight 0.1, plus auxiliary character-level and spaCy-level losses, plus BCE losses on the start and end positions of each span at all three levels. Models: model 1, deberta-v3-large on competition plus mpware without the custom head; model 2, deberta-v3-large with a curriculum (all public sets for 1 epoch, his generated set for 1 epoch, then competition data only) and all six losses; model 3, deberta-v3-base on competition data only. Each 4 folds, 12 in a weighted average; 3 epochs; maximum length **4,600 in training and 6,300 at inference**; learning rate 2e-5 for the backbone and 1e-4 for the head. Rules: whitespace tokens to O, `\n` between address tokens to I-STREET_ADDRESS, names propagated.

| Model | CV | Public | Private |
|---|---|---|---|
| 1: large, comp + mpware | 0.9702 | 0.9757 | 0.9625 |
| 2: large, curriculum + custom head | 0.9706 | 0.9694 | 0.9675 |
| 3: base, comp only | 0.9533 | 0.9416 | 0.9517 |
| Weighted blend | 0.9765 | 0.9770 | 0.9681 |

**His training runs are public.** No code, blog or generated essays turned up, but Nakayama's Kaggle account holds timestamped dumps of training runs with their arguments and fold scores, for example [this large-model run](https://www.kaggle.com/datasets/nakayamar/20240427-050250) and the [deadline-day ensemble](https://www.kaggle.com/datasets/nakayamar/20240423-135929). The saved ensemble config gives the three models **equal** weights of 0.3333, not the tuned weights the word "weighted" implies (the unpublished inference notebook could differ). The config shows 4,600 tokens, 5 frozen layers, focal gamma 0.5 and no post-processing during training.

His dumps also contain runs made after the deadline that work as an ablation study. We computed the mean of the per-fold best F5 from each run's JSON; they are single-seed, without post-processing, never scored on the leaderboard, and fold spread is wide enough that gaps under about 0.005 are noise.

| deberta-v3-large run | Mean F5 |
|---|---|
| Scored-token head, auxiliary and start/end losses | 0.9680 |
| Same head and auxiliary losses, no start/end | 0.9621 |
| Plain head | 0.9627 |
| Pre-train on generated essays, then fine-tune, 4,600 tokens | 0.9563 |
| Same, 1,024 tokens | 0.9343 |

![Sixth place's post-deadline runs: start and end losses gain about 0.006, the custom head alone does not beat a plain head, and cutting length from 4,600 to 1,024 tokens costs 0.022](/imgs/blogs/kaggle-pii-data-detection-solutions-20.webp)

Three readings. The start and end losses gained 0.006 on the large model but only 0.0002 on deberta-v3-base, so it is borderline. The scored-token head **without** them did not beat a plain head, at either size. And context length is the only large effect: 0.022 from 4,600 down to 1,024 tokens, which corroborates 5th's finding from an independent codebase.

**Assessment:** the competition-time table makes the case better than the prose: model 2, the one with the generated data and the scored-token head, was 0.0063 worse than model 1 on public and 0.0050 better on private, and alone it carries almost all of the blend's private score. He noted "not much correlation between CV and LB", and picking the blend anyway is what kept him in gold. Fine-tuning the generator is more work than prompting one, but it is the version most likely to transfer to private data, where no chat model knows the house style. The custom head is a clean fix for the tokenizer mismatch, but his own later runs suggest the gain comes from the span losses and the long window more than from the head itself, at the cost of a training loop nobody else can reuse off the shelf.

### 7th: Mike & Wasjaip, spend the clock not the GPU

Mike & Wasjaip ([497310](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497310), notebook [fork-of-the-lalab-pii-data](https://www.kaggle.com/code/mikhailgolubchik/fork-of-the-lalab-pii-data)) **trained nothing of note**: 14 publicly shared DeBERTa checkpoints from three public datasets, allocated within the 9-hour limit. The best models predict every essay in the first ~3 hours; the remaining models predict only the shortest two-thirds of essays in the next ~5.5 hours.

![Seventh place's nine-hour budget: the best checkpoints cover every essay in the first three hours, the rest cover only the shortest two-thirds in the remaining five and a half](/imgs/blogs/kaggle-pii-data-detection-solutions-13.webp)

Why it fitted, in their words: "the number of PII tokens does not depend so much on the length of the text. And the prediction time depends on the length of the text." Transformer runtime grows at least linearly with length, so the longest third of essays costs the most compute per expected PII token, and the ensemble is widest where each extra model is cheapest. Per-label thresholds: lower for NAME_STUDENT, higher for rare labels, on the reasoning that a model trained on few examples of a class would over-predict it at a low threshold. Rules: names must match `^[A-Z][a-z]+$`; a B- token with no following I- is dropped if too short, and a lone B-ID_NUM needs at least 2 consecutive digits and 4 characters (multi-token spans skip these filters); `\n` and other unlabelled tokens inside an address are filled. The writeup gives no per-model or ablation scores.

**What the published notebook shows.** A copy of the submission notebook is on GitHub ([Michael-Golubchik's repo](https://github.com/Michael-Golubchik/pii-detection-removal-from-educational-data); [wasjaip's](https://github.com/wasjaip/The-Learning-Agency-Lab---PII-Data-Detection) has the same code). Neither has a licence, so this is paraphrase. The 14 entries carry integer weights from 5 down to 1, summing to 25; essays run at up to 3,500 tokens with truncation and no stride. The averaged probability of each PII class is zeroed below 0.10 for names and 0.15 for everything else, and any class that survives wins the token whatever P(O) says. Some checkpoints use a different label set (first name, last name, street and so on) that the code folds into the competition's labels by summing probabilities.

![Seventh place's time budget: the writeup describes about 3 hours for all essays and 5.5 for short ones, while the published code sets limits of 5 hours and 8 hours 30 minutes](/imgs/blogs/kaggle-pii-data-detection-solutions-22.webp)

The code does not match the writeup's timing: the limit for all-essay models is 5 hours, not 3, and short-essay models stop at 8 h 30 min. Those are ceilings, so the real runtime could be shorter. It also computes regex emails and phone numbers and then leaves them out of the submission. A comment from the team reports 0.958 private for a version with more post-processing, including those regexes, against 0.968 submitted. That one unplanned ablation says their restraint was worth about 0.01, the same size as the winner's entire rule layer, with the opposite sign.

**Assessment:** 0.96796, public 21st to private 7th, tied to five decimals with 8th, with no training run. That is a result about the competition as much as about the team: by April the public checkpoints were strong, and the remaining edge was in the decision layer and the time budget. The length-aware allocation is the transferable idea, a scheduling trick for any batch inference job where value per item does not scale with cost per item. The weakness is the one 72nd and 142nd fell into: per-label thresholds set by intuition rather than OOF, which worked here but come with no evidence they would again.

### 8th: Amed, one model and audited data

Amed ([497323](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323)), solo, made an early baseline at 0.968 public and 0.964 private, took a two-month break, and on return found that more augmentation and more ensemble members never beat it. The final: **one deberta-v3-large, 5 folds, competition data plus Broad's set only**: CV 0.9703 (computed on competition data only), 0.968 public, 0.967 private.

His reusable idea is the data audit: run your best model on each external set and read the per-class F5. A low class score on an easy-looking set means that set's labels disagree with the hosts', not that the model is weak.

![Eighth place's audit: his model scores 0.998 on nbroad's set but only 0.40 to 0.48 on mpware's ID_NUM and USERNAME and 0.41 on tonyarobertson's ID_NUM, so those two sets were dropped](/imgs/blogs/kaggle-pii-data-detection-solutions-14.webp)

The numbers: Broad's set 0.998 overall with every class above 0.99; mpware 0.883 overall, with USERNAME 0.48 and ID_NUM 0.40; tonyarobertson 0.923 overall, with ID_NUM 0.41 and URL_PERSONAL 0.82. After reading examples he trained only on competition plus Broad. Preprocessing: labels aligned from `tokens`, `full_text` and the token labels only, because the provided whitespace column could misalign them (he notes even the hosts' labels carried some misalignment noise); `\n\n` replaced by `|` and `\n` by `[BR]`, which "significantly improved" street addresses. Output: 8 labels, then a rule-based BIO rebuild (code in the post) that fills a one-token gap flanked by two tokens of one PII class (class index 6 in his code) and keeps a token only if its score exceeds 0.14. Did not work: replacing PII with Faker values (at 100%, 50% and 10%) or inserting Faker PII into essays at the training distribution, neither improving CV.

**Assessment:** one model in 5 folds, 84th on public to 8th on private, 0.0019 behind the winner's ten-model ensemble. The audit is cheap (one inference pass per candidate set) and is the most directly reusable practice in this post for anyone mixing labelled data from different sources. The open question is the counterfactual: 3rd and 1st show mpware *could* help when staged or distilled, so the audit's verdict "drop it" is right for mixing and possibly wrong for pre-training.

We found no code, dataset or model from Amed for this competition on GitHub, Hugging Face or Kaggle, so the writeup is the whole record.

### 9th: Nicholas Broad, the dataset's author

Nicholas Broad ([497177](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177), code at [nbroad1881/pii-data-detection](https://github.com/nbroad1881/pii-data-detection)) wrote the Mixtral dataset 12 of 13 writeup teams trained on, and climbed from 159th to 9th. For his own run he **improved the set with hard cases**: quotes by famous people, whose names are not PII; team-mate phrases ("With my teammates Joe and Sally", where the names are PII); and "please check out my work at my site [URL]" phrases. "You can easily prompt the model to add this to the essays." He also **fixed about 30 training labels by hand**.

![Ninth place's hard cases: a famous person's quoted name stays O, team-mate names in a student's sentence are NAME_STUDENT, and a link to the student's own work is URL_PERSONAL](/imgs/blogs/kaggle-pii-data-detection-solutions-15.webp)

Why it fitted: the hard part of NAME_STUDENT is the definition (students only), so examples that sit on the boundary teach more than more easy names. Models: deberta-v3-large; deberta-v3-large with layer drop and multi-sample dropout; deberta-v2-xlarge with LoRA as the writeup puts it (see [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)); all at length 512 with stride 128. Because v2 and v3 tokenize differently, predictions were mapped to characters and each spaCy token took the **max** over its characters, a more recall-friendly choice than 6th's mean. He tuned settings on 4 folds, then trained on all data, with a callback swapping every name for a new one each epoch. Rules: names title-cased and only A-Z, a-z and "."; titles (dr, mr, miss) removed with the next token turned into B-; names propagated within a document; an orphan I- becomes B-; coursera, wikipedia and .edu URLs dropped; phone predictions with more than 6 digits become ID_NUM; a phone-number regex. "It can be really annoying making sure the mappings align properly. I can't tell you how much time I spent debugging alignment errors."

**Assessment:** 0.96755 with three models at 512 tokens, a counterexample to 5th's long-context lesson, which suggests the hard-case data did work that context length did elsewhere. No ablation separates the improved data from the 30 hand fixes or the name-swap callback, so the shares are unknown. The transferable point is the cheapest one in the post: write the boundary cases of your label definition into the generator prompt. The public version of his dataset moved the whole field; the private improvements moved him 150 places.

**What the repository shows.** [Broad's repo](https://github.com/nbroad1881/pii-data-detection) (Apache-2.0) is the richest in the top 10: training, inference, post-processing, the generation notebooks, hand corrections to `train.json` (28 distinct essays) and written error analysis. The name-swap callback is short ([`utils.py`](https://github.com/nbroad1881/pii-data-detection/blob/70aa9a106a9f7a8e224febb4319b1ff42a02ded8/piidd/training/utils.py)):

```python
for token, label in zip(example["tokens"], example["provided_labels"]):
    if "NAME_STUDENT" in label:
        if label[0] == "B":
            if token not in mapping:
                mapping[token] = random.choice(first_names).title()
        elif label[0] == "I":
            if token not in mapping:
                mapping[token] = random.choice(last_names).title()
```

A `B-` token maps to a random first name and an `I-` token to a random surname, consistently within the mapping, so a name repeated through an essay stays the same person. The committed basic configs do not switch it on, so the repo does not prove it was in the final runs. The generation side explains the hard cases: each [Mixtral prompt](https://github.com/nbroad1881/pii-data-detection/blob/70aa9a106a9f7a8e224febb4319b1ff42a02ded8/piidd/data_generation/mixtral.ipynb) combines an assignment instruction and a persona with guidelines such as "Mention somewhere in the essay how your {relation} {name_str} helped you" and a decoy line naming a famous person who "inspired you", drawn from a list of about 740 names. A Claude 3 Haiku notebook does the same with placeholders for personal and public URLs. His public [dataset](https://www.kaggle.com/datasets/nbroad/pii-dd-mistral-generated) (Apache-2.0) is the 2,355-essay set everyone used; the improved final set is not on the pages checked.

The configs train at 512 tokens with stride 128, newline added as a token, layer drop 0.1 and only 30% of PII-free essays. In a comment on his writeup he says adding repeated names was the largest post-processing gain, about **+0.01**, the same size the winners report for their whole rule layer. The code also disagrees with the text in places: the config for the v2-xlarge model has LoRA off (the LoRA config is for DeBERTa-v1-xlarge), the URL filter is defined but never called, and the phone rule tests for more than 4 characters without punctuation, not 6 digits.

### 10th: DarioAr, no writeup

DarioAr finished 10th at 0.96705, climbing from 80th on public. No writeup, forum post or comment describing the method was found, and neither was any code, dataset or model under DarioAr's Kaggle, GitHub or Hugging Face names, so the method is unknown.

## 8. Ranks 11 to 20 and the long tail, by approach

The writeups tab holds 26 posts and the forum 15 more solution posts (8th, 18th, 11th's trick and efficiency-track entries): **41 writeups found, all covered**, ranks 1 to 9 above and the other 32 in a sentence each below, grouped by approach. Ranks are as the authors state them.

**Recall and decoding tricks.** 11th, I | C | S | J, posted only the whitespace trick from section 3 ([497184](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184)). 22nd, sinchir0's team, found its gains in plumbing: `\n` added to the tokenizer (+0.030 CV, +0.009 LB), no truncation, BIO repair ([497180](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497180)). 29th, Yannan Chen, called dropping B-/I- prefixes "the most important trick" (13-label models never passed 0.96 public, 8-label ones reached 0.972) ([497187](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497187)). 25th, Zhecheng Li's team (public 9th, "THE SHAKING AGENCY LAB" on the board), averaged probabilities with the threshold at 0.0 for recall, plus AWP ([497220](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497220)).

**Generated data and loss shaping.** 12th, GoGo, had Qwen and Mistral models continue real essays' openings with PII sampled from the competition's own values (Mistral-7B with 8k essays: best single model, 0.966), weighted PII 10 to O 1, and used **no pre- or post-processing**; an unselected notebook would have scored 0.96816, above 6th ([498130](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130)). 18th, Dileep Jayamal (titled "19th"), froze 6 layers and dropped 30% of O labels from the loss with O weight 0.01 ([497266](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266)). 61st, Hyunsoo Lee, used no external data; Faker PII injected at the front, middle and back raised CV but not LB ([497181](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497181)). 88th, crayola, rose from about 1,232nd on public by generating synthetic data and submitting nothing in the last two months ([497438](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497438)).

**Diversity by length, label scheme or backbone.** 13th, Yuki Okumura, made the top 20's biggest climb (226 to 13) ensembling DeBERTa and RoBERTa at 512, 1,024 and 2,048, picking settings stable across folds ([497371](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371), code at [okumura2997/kaggle-pii-solution](https://github.com/okumura2997/kaggle-pii-solution)). His [configs](https://github.com/okumura2997/kaggle-pii-solution/tree/3f8638e279ce05475d32e255bee4110f2b4f82ad/configs) add what the writeup omits: the five final models freeze 6 or 12 layers, use focal loss with gamma 2, and each trains on **one** external set (mpware or Broad's) rather than a merge, so his diversity was data source as much as length and backbone. 14th, M & Y & K, mixed 13-class and 8-class DeBERTa and Longformer models tagged "high recall" or "high precision" and fell from 5th on public ([497968](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968)). Ritesh Bhalerao (private 0.958, rank not stated) concatenated per-class "expert" Longformers with a public DeBERTa ([497292](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497292)).

**One external set per model.** Yacine Bouaouni's "20th place" post, which matches no team on the final board, kept external data under 4,000 essays; its best single model (0.967) used mpware alone ([497405](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497405)). 23rd, nishimoto, kept 30% of mpware's negatives ([497258](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497258)); 37th, Rushali Grandhe, voted models each trained with one external set ([497293](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497293)); 70th, Shohei Goda, did the same with 7 models plus grid-searched rules ([497211](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497211)); 87th, Maksym Dolgikh, filtered four sets to match the original distributions ([497399](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497399)).

**Single models and cascades.** 72nd, SUNFADED, pooled per spaCy token into a GRU; public regex rules gave +0.001 public and -0.005 private ([497315](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497315)). Qishen Ha reached 0.963 private with one model and no rules ([497291](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497291)). 128th, Andreas Bisiadis, ran one deberta-v3-large and titled his post "Don't trust the public leaderboard!" ([497381](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497381)). Mohamad Jaallouk (titled public 29th, private 66th) cascaded a DeBERTa filter into an ensemble plus a QLoRA-tuned 10B Mistral-Solar, the only LLM-as-classifier writeup found ([497353](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497353)). 66th, sue124's team, added multi-sample dropout and AWP variants to a public baseline ([499380](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/499380)). 142nd, Hajime Tamura (public 16th), called his public-tuned rules a typical overfit, and Noir.s swapped two weights in a public notebook for 0.970 public, 0.956 private ([497183](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497183), [497175](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497175)).

**The CPU efficiency track.** Devin Anzelmo's efficiency 3rd place (0.9224 private, about 4 minutes) used string rules plus a two-stage XGBoost for names, no transformer ([506133](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/506133)). A 2-layer RoBERTa cut from a 12-layer one scored 0.921 in 880 seconds in ONNX (7th efficiency, [497475](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497475)). Stochoshi G distilled a DeBERTa ensemble into a candidate-picking RNN plus a small rescorer for about 3% of tokens, 0.955 in 8 minutes ([497185](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497185)). spaCy NER plus regex carried the rest: ippeiogawa dropped sentences without meaningful capitals, cutting text from 3,800 to under 500 characters (0.918 private, about 5 minutes, [498169](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498169)); Martin Bielik ran names only on the first 82 and last 300 tokens (0.890 private, [498089](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498089)); Shamil Yagiyayev used a name state machine plus electra-small and XGBoost (0.90+ private, [497908](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497908)); Takamichi Toda (efficiency 22nd, [497564](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497564)) and a public-board 5th efficiency entry ([497534](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497534)) paired spaCy names with regex; and 🍀<->🍀 (89th main, 19th efficiency) lifted deberta-large from 0.856 to 0.958 with augmentation ([497255](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497255)).

**No writeup:** DarioAr (10th), Team Espresso (15th), Falcon&takaito (16th), bird (17th), Gleb Anferov (19th) and JungleBeastDS (20th). Team Espresso included Raja Biswas of the external-datasets thread.

The contrasts are the lesson: **7th trained nothing** and won gold by spending its clock on other people's models; **12th used no post-processing** and argued that forced a robust model. Against Fold Zero's machinery, the margin bought was 0.00192 (1st versus 7th).

## 9. What the forum taught everyone

Raja Biswas's "Impact of External Datasets" ([473139](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473139), 169 votes) showed each shared synthetic set (pjmathematician's 2k, moth's 4.4k, Broad's 2.3k) giving a strong boost. Broad's "2355 essays generated by Mixtral 8x7b" ([472221](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/472221), 134 votes) lifted his public score from 0.854 to 0.888 and became the dataset 12 of 13 writeup teams trained on. moth's "+4400 external generated texts" ([469493](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/469493)) gave the 945-of-6,807 statistic. For PII removal in a production data pipeline, see [PII, safety and toxicity filtering](/blog/machine-learning/training-data/pii-safety-and-toxicity-filtering).

**After the competition: the corpus.** The organisers describe the source data in a [dataset paper](https://educationaldatamining.org/edm2024/proceedings/2024.EDM-posters.88/2024.EDM-posters.88.pdf) (Holmes et al., 2024) with [cleaning code](https://github.com/langdonholmes/CRAPII): 22,688 course essays, 31.2% containing PII of 14 types (the competition scores 7), annotated by two people plus an adjudicator with 83% agreement before adjudication, then given surrogate values. That agreement figure is context for the label fixes competitors made by hand. The paper reports no results for the winning solutions, and we found no organiser or academic source that does. A [later study](https://arxiv.org/abs/2501.09765) (Ji et al.) benchmarks de-identifiers on the same corpus:

| Model | Precision | Recall | F5 |
|---|---|---|---|
| Presidio (transformer) | 0.209 | 0.837 | 0.750 |
| Azure AI Language | 0.246 | 0.921 | 0.833 |
| GPT-4o-mini, prompted | 0.659 | 0.778 | 0.773 |
| GPT-4o-mini, fine-tuned | 0.604 | 0.959 | 0.938 |
| Fine-tuned plus a verifier with reasoning | 0.760 | 0.865 | 0.860 |

These are **not** comparable with the leaderboard: a different split, four entity types and entity-level exact match rather than token micro-F5. The pattern does carry over: both verifier stages raised precision and lost recall, and F5 fell, which is the same result the top teams got from their second-stage false-positive filters.

Then the board shook.

![Public rank on a log scale against private rank for the top 20: the public leader finished 5th, while teams from public ranks 84, 159 and 226 climbed into the top 13](/imgs/blogs/kaggle-pii-data-detection-solutions-8.webp)

Climbers mostly trusted CV or ran simple models: Okumura 226 → 13, Broad 159 → 9, Amed 84 → 8, Rai 28 → 3. Public leaders fell: R & T & M 1 → 5, M & Y & K 5 → 14, bird 6 → 17. The public slice had no `PHONE_NUM` and few rare classes, so it rewarded tuning for names. With neighbours 0.0002 apart, some of the reshuffle is plain noise, and the 25th-place team named itself "THE SHAKING AGENCY LAB".

## 10. What did not work

The negative results are scattered through the sections above. Grouped by idea, with what each was, why it failed here, and how much weight the failure deserves:

**Second-stage false-positive filters.** What: a separate model that re-reads each predicted name and removes the ones it thinks are not students. 3rd tried one; 5th's masked-token binary classifier gained only +0.0005 CV and was dropped; 4th tried a BERT classifier over FICTIONAL_CHARACTER, TEACHER_NAME and OTHER sentences, and an XGBoost validator on logit and context features. Why it failed: under F5 a filter that wrongly removes one true name costs 25 times what it gains by removing one false alarm, so it must be close to perfect, and 4th names the other reason, the labels themselves were noisy. Assessment: a general lesson for any recall-weighted metric. Spend the effort on recall and write narrow rules for the false positives you can see; do not add a learned gate in front of the metric.

**Label-specific models.** What: one model per PII type, other types turned into O. Tried by 1st and 3rd. Why it failed: per the 1st-place comments, the NAME_STUDENT specialist missed the same hard names as the all-label models, so it added no diversity, and a specialist never learns that a username is not a name. Assessment: the per-class idea works when classes share nothing; here they share context, and the scarce classes are too small to train alone.

**Faker swapped into real essays.** What: 8th replaced real surrogate PII with Faker values (at 100%, 50% and 10%) or inserted Faker PII at the training distribution; 61st inserted it at the front, middle and back. Neither helped LB. Yet 4th's and 6th's recipes depend on Faker. Our reading: 4th and 6th had an LLM write an essay around the planted values, so the surrounding prose explains them ("My name is", "reach me at"); a string swapped into an existing essay arrives without that context. Assessment: the transferable rule is that synthetic PII is worth what its context is worth.

**Pre-training and freezing tricks.** What: MLM pre-training on essays (1st), CoNLL-2003 NER pre-training (4th), layer freezing (1st). The first two did not help; 1st's writeup lists freezing as a failure, yet two of its released configs freeze 6 layers, and it worked for 5th's min fuka (first 6 layers) and 6th (5 layers) at longer contexts. Assessment: the general-purpose pre-training brought nothing DeBERTa-v3 did not already know; freezing is a memory and stability trade that depends on batch size and length, not a rule either way.

**Other backbones.** What: Longformer, Gemma-2B, causal-LM inference, RoBERTa. Every top-10 team that tried them dropped them; 1st found causal-LM inference "too slow" for the 9-hour budget. Only 13th kept RoBERTa-large as an ensemble member. Assessment: DeBERTa-v3-large ([He et al., 2021](https://arxiv.org/abs/2111.09543)) was, in 1st's words, "fast in inference and good at both LB and CV", which is the whole case under a 9-hour limit; this was not a competition where a bigger model won.

**Strides, more data, pseudo-labels.** 1st found training or inference with stride did not work, while 4th's best setting was inference at 4,000 tokens with stride 1,024 and 4th's stride-trained models stuck at 0.967 public: stride helps at inference on long windows, not as a training crutch. 3rd found "more external data" did not help, consistent with 8th's audit. 1st's test-set pseudo-labelling did not help either; no reason is given, though a recall-biased teacher writing its own false positives into the labels is one candidate.

**Public-tuned rules.** The most common negative across the long tail: 72nd's public regex rules gave +0.001 public and -0.005 private, and 142nd describes the same overfit. Assessment: rules were worth +0.01 to the winner because they came from OOF errors; the same kind of rule tuned on a 25% public slice without PHONE_NUM lost points. The source of the rule decides its sign.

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

Related posts in this series: [Eedi mining misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) and [MAP student math misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) cover two more education-data competitions where synthetic data mattered, and [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) shows the opposite regime, where fitting a bigger model into the notebook was the lever.

## References

Ranks and private F5 scores come from the Kaggle leaderboard API; methods, settings and numbers come from each team's writeup, its comment thread and the public code, datasets and talks listed below.

**Competition**

- [Overview](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data)
- [Metric fix for duplicate predictions](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/483538)
- [No PHONE_NUM on the public test](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/480067)
- [Truncation and long essays](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473011)
- [Impact of external datasets](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/473139)
- [2355 essays generated by Mixtral 8x7b](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/472221)
- [+4400 external generated texts](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/469493)
- [11th place trick, whitespace tokens](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184)
- [20th place (as titled), Yacine Bouaouni](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497405)
- [22nd place, sinchir0's team](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497180)
- [23rd place, nishimoto](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497258)
- [25th place, Zhecheng Li's team](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497220)
- [29th place, Yannan Chen](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497187)
- [37th place, Rushali Grandhe](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497293)
- [61st place, Hyunsoo Lee](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497181)
- [66th place, sue124's team](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/499380)
- [Public 29th, private 66th, Mohamad Jaallouk](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497353)
- [70th place, Shohei Goda](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497211)
- [72nd place, SUNFADED](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497315)
- [87th place, Maksym Dolgikh](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497399)
- [88th place, crayola](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497438)
- [89th main and 19th efficiency](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497255)
- [128th place, Andreas Bisiadis](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497381)
- [142nd place, Hajime Tamura](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497183)
- [Expert Longformers, Ritesh Bhalerao](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497292)
- [Single model, Qishen Ha](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497291)
- [Public-notebook overfit, Noir.s](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497175)
- [Efficiency 3rd, Devin Anzelmo](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/506133)
- [Efficiency 7th, pruned RoBERTa](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497475)
- [Efficiency, distilled RNN, Stochoshi G](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497185)
- [Efficiency, ippeiogawa](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498169)
- [Efficiency 11th, Martin Bielik](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498089)
- [Efficiency, Shamil Yagiyayev](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497908)
- [Efficiency 22nd, Takamichi Toda](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497564)
- [Efficiency, public-board 5th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497534)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Fold Zero | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374) | [repo](https://github.com/bogoconic1/pii-detection-1st-place) · [notebook](https://www.kaggle.com/code/yeoyunsianggeremie/pii-1st-place-solution) | [video](https://www.youtube.com/watch?v=v98oFyLj0CA) |
| 2nd | dott | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352) | [notebook](https://www.kaggle.com/code/dott1718/piid-2nd-place-solution) · [weights](https://www.kaggle.com/datasets/dott1718/piid-modelweights) |  |
| 3rd | Rai | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482) | [third-party copy](https://github.com/zhanyi0119/pii-data-detection-3rd-place-solution) · [weights](https://www.kaggle.com/datasets/rai555/pii-model-with-mp-pretrain-fulldata) · [stage 1](https://www.kaggle.com/datasets/rai555/pii-data-detection-3rd-place-add-data) |  |
| 4th | Llama3 70B is all you need | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367) | [notebook](https://www.kaggle.com/code/rashmibanthia/pii-data-detection-deberta-v3-large-4th-rank) · [weights](https://www.kaggle.com/models/rashmibanthia/pii-data-detection-deberta-v3-large) · [dataset](https://www.kaggle.com/datasets/rashmibanthia/pii-llama3-70b-external-dataset) · [EDA](https://www.kaggle.com/code/rashmibanthia/pii-external-dataset-comparison-eda) |  |
| 5th | R & T & M | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306) | [repo (Ryota)](https://github.com/nocchi1/kaggle-pii-5th-place-solution) |  |
| 6th | Yusuke Nakayama | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304) | [run dump](https://www.kaggle.com/datasets/nakayamar/20240427-050250) · [ensemble](https://www.kaggle.com/datasets/nakayamar/20240423-135929) |  |
| 7th | Mike & Wasjaip | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497310) | [notebook](https://www.kaggle.com/code/mikhailgolubchik/fork-of-the-lalab-pii-data) · [repo](https://github.com/Michael-Golubchik/pii-detection-removal-from-educational-data) · [repo](https://github.com/wasjaip/The-Learning-Agency-Lab---PII-Data-Detection) |  |
| 8th | Amed | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323) |  |  |
| 9th | Nicholas Broad | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177) | [repo](https://github.com/nbroad1881/pii-data-detection) · [dataset](https://www.kaggle.com/datasets/nbroad/pii-dd-mistral-generated) |  |
| 12th | GoGo | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130) |  |  |
| 13th | Yuki Okumura | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371) | [repo](https://github.com/okumura2997/kaggle-pii-solution) |  |
| 14th | M & Y & K | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968) |  |  |
| 18th | Dileep Jayamal | [discussion](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266) |  |  |

**Code and earlier work**

- [vLLM](https://github.com/vllm-project/vllm)
- [dipper-paraphraser-xxl](https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl)
- [CRAPII cleaning code](https://github.com/langdonholmes/CRAPII)

**Papers**

- [The Cleaned Repository of Annotated PII (Holmes et al., 2024)](https://educationaldatamining.org/edm2024/proceedings/2024.EDM-posters.88/2024.EDM-posters.88.pdf)
- [Enhancing the de-identification of PII in educational data (Ji et al., 2025)](https://arxiv.org/abs/2501.09765)
- [DeBERTaV3 (He, Gao and Chen, 2021)](https://arxiv.org/abs/2111.09543)
- [Multi-sample dropout (Inoue, 2019)](https://arxiv.org/abs/1905.09788)
- [Distilling the knowledge in a neural network (Hinton, Vinyals and Dean, 2015)](https://arxiv.org/abs/1503.02531)
- [Focal loss for dense object detection (Lin et al., 2017)](https://arxiv.org/abs/1708.02002)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [LLM Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions)
- [Class imbalance and when accuracy lies](/blog/machine-learning/debugging-training/class-imbalance-and-when-accuracy-lies)
- [Synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)
- [Knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [PII, safety and toxicity filtering](/blog/machine-learning/training-data/pii-safety-and-toxicity-filtering)
- [Eedi mining misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions)
- [MAP student math misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions)
- [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
