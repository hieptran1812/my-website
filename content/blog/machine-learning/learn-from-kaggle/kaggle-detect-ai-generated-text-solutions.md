---
title: "LLM Detect AI Generated Text: how the top 20 teams won by building the right data"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "All 41 DAIGT solution writeups on Kaggle, the top 10 in depth: why a diverse synthetic corpus beat every clever model, how typo noise flipped from signal to attack, and why the public leaderboard leaders collapsed in the shake-up."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "ai-text-detection", "synthetic-data", "deberta", "tf-idf", "data-augmentation", "domain-adaptation", "roc-auc"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** In LLM Detect AI Generated Text (DAIGT, 2023 to 2024), 4,358 teams had to tell student essays from LLM essays with almost no generated training data. The winners (Udbhav Bamba, Raja Biswas and Nicholas Broad, private AUC 0.987824) said it plainly: "the modeling approach was less important", because a 160k-row training mix built for diversity made several single models score above 0.970. The decisive lever was **data**. The one lesson: when the hidden test comes from generators you cannot see, the winning move is to cover the space of generators, decoding settings and noise, not to fit the leaderboard you can see.

![The lever strip with Data lit: DAIGT was decided by a training set that matched the hidden essays](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-1.webp)

The strip above is this series' frame: five levers (data, retrieval, model fit, test-time compute, metric insight), the decisive one lit. The winners' best single model was a 7B LLM, but 2nd place used only DeBERTa, and 6th and 8th fine-tuned no neural network at all. What they shared was a training set that looked more like the hidden test than anyone else's.

It also had one of the biggest shake-ups in Kaggle NLP: the public leader finished 9th, and a forensics researcher who spent four or five days on it jumped from public rank 2,995 to private 6.

This post covers all 41 published team writeups: ranks 1 to 9 in depth (10th published none), the rest of the top 20 in a paragraph each, and the 27 below it in one sentence each. If you are new to the series, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

Vanderbilt University and The Learning Agency Lab asked: was this middle or high school essay written by a student or by an LLM? You output a probability that each essay is generated. From 2023-10-31 to 2024-01-22 it drew 4,358 teams, 5,264 competitors and 110,052 submissions.

![Notebook budget card and an illustrative obfuscated essay: two human-only train prompts, a hidden multi-prompt test with injected character noise](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-2.webp)

The data is the trap. Roughly 10,000 essays were written in response to 7 prompts. The training set covered only 2 of them, and it was "nearly all" human: a handful of generated examples and a line telling you that "you may wish to generate more essays". The hidden test of about 9,000 essays came from the other prompts and from "multiple, unknown generative models". The public leaderboard scored 46% of the test; the private leaderboard, which paid out, scored the rest.

The budget: a CPU or GPU notebook, up to 9 hours, internet off, external data allowed, 3 final submissions. Prize money totalled USD 110,000 across two tracks. The leaderboard track paid USD 20k, 10k, 8k and 7k for 1st to 4th and USD 5k each for 5th to 7th. A separate **efficiency track** for CPU-only notebooks paid USD 20k, 10k, 8k, 7k and 5k, scored by a formula that trades AUC against runtime:

$$
\text{Efficiency} = \frac{\text{AUC}}{\text{Benchmark} - \max\text{AUC}} + \frac{\text{RuntimeSeconds}}{32400}
$$

Lower is better (Benchmark is the sample submission's AUC, so the first term is negative). The efficiency writeups, ranks as their authors state them, are in section 9.

Two early discoveries reshaped the problem. Nicholas Broad showed the training essays were exact matches for essays in the public **PERSUADE 2.0** corpus (also behind the Feedback Prize competitions) and listed its 15 prompts ([452172](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/452172)); Carl McBride Ellis then identified which 7 the test used. The human side was public. The generated side, which models the hosts used and how they sampled them, was the unknown.

## 2. The metric, worked on a toy

The score was ROC AUC on your generated probability. AUC has a simple reading: pick one generated essay and one human essay at random, and AUC is the probability that your model scores the generated one higher.

$$
\text{AUC} = \frac{1}{|G|\,|H|} \sum_{g \in G} \sum_{h \in H} \mathbf{1}\left[s(g) > s(h)\right]
$$

Here $G$ is the set of generated essays, $H$ the set of human essays, $s(\cdot)$ your score, and ties count one half.

![ROC AUC on a toy: 4 generated and 4 human scores, 13 of 16 pairs correctly ordered, AUC 0.8125](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-3.webp)

Take four generated essays scored 0.90, 0.80, 0.55, 0.30 and four human essays scored 0.60, 0.40, 0.20, 0.10. There are ${4 \times 4 = 16}$ pairs. The two top generated scores beat all four humans (8 pairs). The essay at 0.55 beats three humans but loses to the one at 0.60. The essay at 0.30 beats two and loses to two. That is ${8 + 3 + 2 = 13}$ correct pairs, so AUC $= 13/16 = 0.8125$.

The actual values never enter: replace every score by its rank and nothing changes. Two consequences:

- **Calibration is irrelevant.** Output 0.51 for every generated essay and 0.49 for every human one, and you score a perfect 1.0.
- **Rank averaging is the natural ensemble.** Models with very different score scales (an SVM margin, a softmax, a log-probability statistic) blend cleanly once converted to ranks. The winners did exactly that.

The leaderboard was also extremely compressed at the top: the 1st place's 0.987824 and the 20th's 0.932606 are 0.055 apart. In pair terms, 0.988 means roughly 1 mis-ordered pair in 80.

## 3. What made it hard

Three things, each of which ended up defining a family of solutions.

**No labelled positives, and an unknown generator distribution.** Radek Osmulski's 500 shared essays were the first positives, and Darek Kłeczek's DAIGT V2 and V4 datasets became most teams' base. But any dataset you generate encodes your models, prompts and sampling; fit it too well and you detect *your* LLM, not the hosts'.

**No trustworthy validation.** 4th: the models "all had perfect CV scores". 8th: CV "always close to 1". 13th: "practically none". A validation set generated by your own pipeline measures nothing about the hosts' generators.

**Injected character noise.** The test essays contained artificial character-level obfuscations that do not appear in PERSUADE; 4th place concluded they were "completely random" insertions and replacements. The hosts never published the process.

![Typo noise as signal, then as attack: human typos separate classes in train, injected noise erases that in test, and the fix injects typos into 30 percent of generated essays and lets a BPE tokenizer turn them into features](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-4.webp)

Typos were the easiest signal: students make them, LLMs do not, and a "Find Typos" thread scored 0.714 by counting them. The obfuscation put typos into generated essays too, so "typo means human" became systematically wrong. The field split two ways: **remove** the noise (spell checkers, a T5 deobfuscator, Levenshtein correction) or **train through** it (inject typos into generated training essays so they stop carrying the label). Removing it was the riskier bet.

## 4. Top-20 scorecard

Ranks and scores are from the Kaggle leaderboard API. "Public → private" is the move from public rank to private rank.

| Rank | Team | Private AUC | Public → private | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Udbhav Bamba, Raja Biswas, Nicholas Broad (4 emoji) | 0.987824 | 9 → 1 | 160k diverse "datamix"; five model types, rank-averaged | [473295](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295) |
| 2 | Guanshuo Xu | 0.983412 | 17 → 2 | DeBERTa pretrained on 500k SlimPajama pairs, adapted on student-mimicking essays | [470395](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395) |
| 3 | nlp team | 0.974994 | 15 → 3 | DeBERTa on up to 1.2M continuations + pseudo-labelled TF-IDF | [470333](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333) |
| 4 | Ertugrul & Chase | 0.973915 | 3 → 4 | BPE TF-IDF with typo augmentation + Mistral probability features + DeBERTa | [470179](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179) |
| 5 | Linguistic Ninjas | 0.972147 | 22 → 5 | 1.7M rows; test-time distillation into short-context students | [470093](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093) |
| 6 | Davide Cozzolino | 0.969132 | 2,995 → 6 | Phi-2 entropy statistics, One-Class SVM on human essays only | [471831](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831) |
| 7 | Hao Mei | 0.965133 | 2,357 → 7 | Base-model generations; one DeBERTa-v3-large | [470643](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643) |
| 8 | Abdullah Meda | 0.956501 | 1,031 → 8 | GPT-2 perplexity + GLTR features on 800k rows | [470224](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224) |
| 9 | LLMLab | 0.947710 | 1 → 9 | ~60% TF-IDF + deobfuscation + DeBERTa/RoBERTa | [470255](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255) |
| 10 | IC2 | 0.947353 | 1,880 → 10 | unknown | no writeup |
| 11 | Data Driven Poets | 0.944266 | 1,033 → 11 | unknown | no writeup |
| 12 | Uesugi Erii | 0.942678 | 168 → 12 | 820k RefinedWeb rows; TF-IDF 0.85 : DeBERTa 0.15 | [470396](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396) |
| 13 | RB | 0.938988 | 41 → 13 | Transformers only, ~45k rows | [470593](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593) |
| 14 | takaito | 0.936732 | 117 → 14 | TF-IDF + untuned OpenAI detector feature + pseudo-labels | [470193](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193) |
| 15 | FakeDetectLab | 0.935624 | 13 → 15 | unknown | no writeup |
| 16 | 冲冲冲！ | 0.934437 | 2,635 → 16 | unknown | no writeup |
| 17 | Magus | 0.933942 | 7 → 17 | unknown | no writeup |
| 18 | ai galvatron | 0.933833 | 66 → 18 | Adversarial data selection; TF-IDF + 7B LLMs | [470061](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061) |
| 19 | Darek Kłeczek | 0.932794 | 39 → 19 | Robustness-first blend by the DAIGT dataset author | [470181](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181) |
| 20 | Shimataro | 0.932606 | 44 → 20 | unknown | no writeup |

Gold went to the top 18. Of the top 20, only ranks 1 to 5, 9, 15 and 17 started in the public top 25.

## 5. The top-20 landscape

![Technique matrix for the top 20: 14 teams with writeups, which techniques each used, unknowns shown as question marks for the 6 teams without a writeup](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-5.webp)

The matrix counts techniques across the 14 top-20 writeups; the 6 teams without one stay unknown, not guessed.

**Table stakes.** A DeBERTa-family classifier (10 of 14), DAIGT V2/V4 as starting data, and no CV anyone trusted, so robustness was decided by reasoning.

**What separated the top 5 from 6 to 20.** First, scale and diversity of *their own* generated data: 7 of 14 generated more than 100k rows, including four of the top five (4th instead merged about 700k public rows). The same 7 used web text (Pile, SlimPajama, RefinedWeb) as human/AI pairs, popularised by James Day's thread ["0.963 with BERT"](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/465882), where about 500k Pile continuations from 12 LLMs lifted a DeBERTa from roughly 0.75 to 0.80 to 0.958 to 0.963. Second, an explicit **domain-adaptation** step that pulled the general detector back toward student essays: student-mimicking generators (2nd), test-time distillation (5th), or confident pseudo-labels on the test set (1st, 3rd, 4th).

**A different road to gold.** Ranks 6 and 8 fine-tuned no neural model, feeding frozen-LM statistics to a classical classifier; 14th used an off-the-shelf detector the same way.

**Where the leaderboard misled.** Test-vocabulary TF-IDF, a vectoriser fit on the test essays themselves, appears in 8 of 14 finals (7th only as a tie-breaker), but only 3rd and 4th among the top five kept it, both beside large transformers. The heaviest TF-IDF users (9th at about 60% weight, 12th at 85%) finished behind every top-8 team built on generated data or frozen-LM statistics.

**Contradictory findings.** The writeups disagree on four things:

| Question | Said yes | Said no | Context from the writeups |
|---|---|---|---|
| Fine-tune an LLM on PERSUADE to generate student-like essays? | 1st, 2nd | 12th (quality dropped), 13th | 13th used an *Instruct* model; 2nd used base models |
| Fine-tune a 7B LLM as the classifier? | 1st (best single model, 0.984) | 12th (0.642 LB), 13th (0.69 private) | 1st had the 160k diverse mix; 12th had 82k rows |
| Correct the typos before classifying? | 3rd (only above 15 errors), 9th, 19th | 8th, 12th (hurt) | 9th: fix *systematic* errors, inject random ones |
| MLM pretraining on test text? | 1st (from-scratch DeBERTa-small) | 7th (0.689), 13th | 1st only for one tiny ensemble member |

## 6. The winning solution, explained

The 1st-place team published two writeups: a short one by Raja Biswas ([470121](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470121)) and a comprehensive one by Nicholas Broad ([473295](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295)), with code at [rbiswasfc/llm-detect-ai](https://github.com/rbiswasfc/llm-detect-ai). Their thesis fits in one sentence from the writeup: "The modeling approach was less important, as we had multiple single models in the 0.970+ range due to the quality of the dataset." Each individual model "would have been in the gold medal range".

![First place: a 160k datamix of about 40k human and 120k generated essays feeds five models whose private AUCs range from 0.943 to 0.984, rank-averaged to 0.987824](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-6.webp)

### The intuition: cover the space, then plug the holes

The hosts' generators are an unknown region of text space. You cannot sample it, but you can surround it with many model families, samplers and kinds of noise, so wherever it sits is close to something you trained on. The team built the mix incrementally, each round plugging the previous model's blind spots.

### The mechanism: the datamix

About 160k rows, about 40k of them human:

- **Human text:** all 15 PERSUADE prompts (not just the test's 7), plus ELLIPSE, NarrativeQA, Wikipedia, NLTK Brown, IMDB reviews and the human side of the GPT-2 output dataset.
- **Generated text, four sources:** proprietary LLMs (gpt-3.5, gpt-4, claude, cohere, gemini, palm); open LLMs (llama, falcon, mistral, mixtral); existing sets (DAIGT V2 subset, OUTFOX, Ghostbuster data and others); and **LLMs fine-tuned on PERSUADE** (mistral, llama, falcon, deci-lm, t5, pythia, BLOOM, GPT2), conditioned on essay metadata, trained with one prompt held out to force new styles, or generating one discourse span at a time.
- **Decoding diversity:** contrastive search, guidance scale, typical_p, high temperature, large top-k, prompts with and without source texts, rewrites and fill-in-the-blank.
- **Attack augmentations** on a random subset: character delete/insert/swap, spelling correction, synonyms, obfuscation, back-translation, random capitalisation, sentence swaps; plus a heavily normalised copy to resist character attacks.

The last bullet is the answer to section 3's dilemma. The team did not try to remove the hosts' noise; they made noise uninformative by putting it on both classes.

### The models

| Model | Private | Public | Note |
|---|---|---|---|
| Mistral-7B-v0.1 (Q)LoRA, sequence classification | 0.984 | 0.966 | `r=64`, `lora_alpha=16`, dropout 0.1, targets q/k/v/o; most ensemble weight |
| Ghostbuster re-implementation | 0.974 | 0.957 | Llama-7B + TinyLlama-1.1B token probabilities, 100 features, SVM + Random Forest on RAPIDS |
| Unsupervised (Ahmet Erdem's similarity baseline) | 0.971 | 0.957 | Mistral-confident weak labels, mean instead of min aggregation |
| DeBERTa-v3-large, classification or pairwise ranking loss | 0.963 | 0.961 | Continuous labels: essays from instruction-tuned LLMs get a label below 1 |
| DeBERTa-v3-small trained from scratch at inference | 0.943 | 0.942 | Tokenizer and MLM pretraining on train + test, then 1 epoch on datamix + Mistral pseudo-labels |

The **from-scratch DeBERTa-small** is transductive: its tokenizer and pretraining see the test essays, so the injected noise becomes part of its vocabulary.

### The ensemble

Each model's test scores were converted to ranks from 1 to $n$, the ranks averaged with light weights set by public leaderboard and intuition, most weight on Mistral. Here is an illustrative toy of the two ideas that generalise from this solution, typo augmentation on generated essays and rank averaging. This is not the team's code.

```python
# Illustrative toy, not any team's code: typo augmentation + rank-average ensemble.
import random
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

LETTERS = "abcdefghijklmnopqrstuvwxyz"

def add_typos(text: str, rate: float = 0.02, seed: int = 0) -> str:
    """Randomly insert, delete or replace characters, like the hosts' obfuscation."""
    rng = random.Random(seed)
    out = []
    for ch in text:
        r = rng.random()
        if r < rate / 3:            # delete
            continue
        elif r < 2 * rate / 3:      # replace
            out.append(rng.choice(LETTERS))
        elif r < rate:              # insert after
            out.extend([ch, rng.choice(LETTERS)])
        else:
            out.append(ch)
    return "".join(out)

def augment(texts, labels, frac=0.30, seed=0):
    """Put typos on a fraction of GENERATED essays so typos stop meaning 'human'."""
    rng = random.Random(seed)
    return [add_typos(t, seed=i) if y == 1 and rng.random() < frac else t
            for i, (t, y) in enumerate(zip(texts, labels))]

def rank_average(score_lists, weights):
    """AUC only sees order, so blend ranks, not raw scores."""
    ranks = [rankdata(s) / len(s) for s in score_lists]
    return np.average(np.vstack(ranks), axis=0, weights=weights)

y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
llm_logits = np.array([4.1, 2.3, 0.2, -0.5, 0.9, -1.0, -2.2, -3.0])  # unbounded
svm_margin = np.array([0.8, 0.9, 0.4, 0.7, 0.1, 0.5, -0.3, -0.9])    # different scale, different mistakes
blend = rank_average([llm_logits, svm_margin], weights=[0.5, 0.5])
print(roc_auc_score(y, llm_logits), roc_auc_score(y, svm_margin), roc_auc_score(y, blend))
# 0.875 0.9375 0.96875: each model misorders a different pair, so the rank blend beats both
```

The `frac=0.30` default mirrors 4th place's choice; 1st applied its attacks to an unstated "random subset". **What it bought:** public 9 to private 1, 0.987824, with the best single model (Mistral-7B, 0.984) still beaten by the rank blend.

## 7. Ranks 2 to 10 in depth

Each solution: what the team built, how, why it suited this test, and what it bought.

### 2nd: Guanshuo Xu, pretrain broad, adapt narrow

**What.** Guanshuo Xu ([470395](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395)) started late and worked solo. After DeBERTa on shared data gave "nearly perfect CV but much lower and unstable public LB", he split the problem: machine text in general, then machine text imitating a student.

**How.** Following James Day, he generated about 500k human/AI pairs from SlimPajama with various LLMs and trained DeBERTa-v3-large on them. That **pretraining** step alone scored 0.916 public and 0.967 private. For the **adaptation** step he fine-tuned LLMs on student essays with the no-code H2O LLM Studio, so they mimicked students down to citations and typos, generated essays with them, and fine-tuned the classifier on those: about 0.94 public, 0.98 private. The final submission averaged 2 DeBERTa-v3-large and 1 DeBERTa-large, plus the same three fine-tuned on DAIGT V4.

![Second place in three steps: SlimPajama pretraining at 0.916 public and 0.967 private, student-mimicking adaptation at about 0.94 and 0.98, final ensemble at 0.967 and 0.983](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-9.webp)

**Why it fit.** The test prompts reference source articles he could not find, so the hosts' essays could look very student-like. Web text alone is general but out of domain; essays alone teach your own generators. Pretraining gave generality, adaptation the domain.

**What it bought.** Public rank 17 to private rank 2, **0.983412**, with nothing but DeBERTa models. The telling detail: blending with a 0.961-public TF-IDF kernel gave his best public score and a lower private one, and he did not select it.

### 3rd: nlp team, scale plus a careful blend

**What.** Yevhenii Maslov's writeup ([470333](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333)) reports two routes, one that failed and one that worked, which makes it the closest thing this competition has to a controlled experiment.

**How.** The first route was **hard-example mining**: each iteration added the 500 human and 500 generated samples the previous model got most wrong, checked the leaderboard every fourth iteration, and stopped when it stopped improving. The second was **continuations of Pile and SlimPajama text by about 35 open-source LLMs**, filtered and sampled under three temperature scenarios. Three DeBERTa-v3-large models trained on 500k, 1M and 1.2M rows, at 256 tokens for training and 1,512 for inference. A TF-IDF pipeline added 1k confident test pseudo-labels ($p \lt 0.01$ or $p > 0.99$). The blend used TF-IDF only where the transformers were uncertain (scores between 0.1 and 0.9), and a UMAP nearest-neighbour step rescaled scores within $[0.9, 1.1]$. A T5 deobfuscator ran only on texts with more than 15 errors.

![Third place as a slope chart: hard-example mining went from 0.927 public to 0.845 private, while DeBERTa on a million web-text continuations went from 0.956 to 0.967](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-10.webp)

**Why it fit.** The miner stopped on the public leaderboard, so every iteration selected for the public split; the continuations route bet that 35 generators would cover the hosts'.

**What it bought.** The best mined model: 0.927 public, **0.845 private**. The best continuation model, at about 1M rows: **0.956 public, 0.967 private**. The pseudo-labels left public flat and lifted the TF-IDF side's private score from 0.893 to 0.927. Together: public 15 to private 3, 0.974994.

### 4th: Ertugrul & Chase, combined arms

**What.** Four detectors, each reading the essay a different way, blended by hand ([470179](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179), Chase Bowers' part in [471934](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471934)).

**How.** (1) TF-IDF n-grams of length 3 to 7 over a [BPE tokenizer](/blog/machine-learning/large-language-model/bpe-tokenizer) trained on the data, a trick Ertugrul Demir had shared in the forum, over DAIGT V2, with random typos injected into 30% of generated essays. (2) Mistral-7B softmax statistics, for example the 10th percentile of token log-probabilities, each scored by AUC on a DAIGT V2 sample, then classifiers retrained on the TF-IDF model's pseudo-labels of the test. (3) A Longformer that predicts which *source dataset* an essay came from. (4) DeBERTa-v3 on about 700k public rows: 1 epoch at 1,024 tokens, early layers frozen, batch 4, about 30 hours on a consumer GPU (LoRA "didn't go well"), used to settle rows where the others were uncertain.

![Fourth place as four lenses on one essay: BPE TF-IDF with typo injection, Mistral-7B log-probability percentiles, a Longformer predicting the source dataset, and DeBERTa-v3 on 700k rows for uncertain rows](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-11.webp)

**Why it fit.** No validation existed: the models "all had perfect CV scores". When you cannot measure which model is right, the defence is several models whose errors are unlikely to coincide. The typo injection, meanwhile, neutralised the hosts' noise in the TF-IDF arm. Final weights were set by "common sense", deliberately not by public leaderboard.

**What it bought.** Public 3 to private 4, **0.973915**: the only public top-5 team that held. It is also the only top-5 finisher that generated no large dataset of its own, which shows how far careful use of public data and diverse views could go.

### 5th: Linguistic Ninjas, distil the teacher on the test set

**What.** The most original idea in the top 20 ([470093](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093), code [jday96314/AiContentDetection](https://github.com/jday96314/AiContentDetection)): a strong detector labels the unlabelled test essays, and small students learn from those labels on the test text itself.

**How.** The data pools included PERSUADE (26k human, 327k generated), Pile completions (512k a side), SlimPajama completions (233k a side) and 125k human "Tricky Crawl" texts, generated with vLLM on consumer GPUs with sampling randomised per request (temperature 0 to 2, top-p 0.5 to 1). The teacher (1 DeBERTa and 2 Mamba-790m models at 1,024 tokens, trained on 1.7M examples) soft-labels the test set. Two students that read only 128 and 256 *characters* are fine-tuned on random test chunks to imitate it, then predict overlapping chunks with a stride of half a chunk.

![Fifth place as a four-frame strip: a 1.7M-row teacher soft-labels test essays, essays are cut into 128 and 256 character chunks, students learn the teacher's scores on those chunks, overlapping chunk predictions are averaged](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-12.webp)

**Why it fit.** The teacher knows web text; the test is noisy student essays. Distilling on test text adapts the detector to that vocabulary and noise without a label, and short chunks force local cues that survive the shift.

**What it bought.** The full-context DeBERTa scored 0.970 private; the students reached **0.977** with a teacher without Mamba, enough for 3rd, but the team selected the version with Mamba (0.972) and finished 5th from public 22.

### 6th: Davide Cozzolino, model only the human side

**What.** A multimedia-forensics professor who spent "only four or five days" ([471831](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831), code [davin11/entropy-based-text-detector](https://github.com/davin11/entropy-based-text-detector)) built an anomaly detector for *human* text and never trained on a generated essay.

**How.** Microsoft's Phi-2, which beat the other LLMs he tried, gives every token an entropy (how uncertain the model was) and a surprisal (how unexpected the actual token was). From 38 candidate statistics, chosen by single-feature AUC on DAIGT V2, he kept five: median entropy, median surprisal, mean characters per word, standard deviation of surprisal and 5th percentile of entropy. An RBF One-Class SVM (`nu=0.05`) was fit **on the human essays in `train.csv` only**. Feature extraction took 18 minutes for 1,378 essays on a P100; the whole pipeline about 20.

![Sixth place on a feature plane: human essays cluster inside a One-Class SVM boundary drawn only from human text, generated essays fall outside; 3 features scored 0.902 private, 5 features 0.968](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-13.webp)

**Why it fit.** His forensics prior: a model of authentic data generalises to forgeries it has never seen. The human side was a stable public corpus; the generated side was what nobody could see, and a one-class model cannot overfit a generator it never met.

**What it bought.** Public 2,995 to private 6, **0.969132**, the largest climb in the gold zone. His submission log is a lesson in public-split blindness: going from 3 to 5 features left public unchanged at 0.873 and lifted private from 0.902 to 0.968 (his document prints 0.968132; the API records 0.969132).

### 7th: Hao Mei, generate with base models

**What.** In his first competition, Hao Mei ([470643](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643), code [Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution](https://github.com/Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution)) distrusted TF-IDF from the start and called his "magic sauce" generating only with **non-instruction-tuned** models.

**How.** About 400k SlimPajama continuations plus 25k PERSUADE-style essays from base Falcon-7B, Mistral-7B and Llama-2-7B, at temperature 0.8 to 1.2, top_p 0.8 to 0.98 and frequency penalty 0 to 0.3. The essay prompt was a fake exam sheet: "(100 points) [instruction] ... around 500 words", a header with name, grade and date, one real PERSUADE essay, then a fresh header with a same-gender name and the same grade for the base model to continue. Ten generations per seed essay, filtered by embedding similarity and Levenshtein distance to the seed, length and repetition. One DeBERTa-v3-large trained at 512 tokens and inferred at 1,024, about 8 hours per run on a 3090.

![Seventh place's fake exam sheet: a real student essay under a header, then a new header with an illustrative name that a base model continues as if it were the next student](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-14.webp)

**Why it fit.** The few host-provided generated essays lacked the ChatGPT answer format, and RLHF tends to collapse output styles. A base model continuing an exam sheet writes like the next student, not like an assistant.

**What it bought.** His ablation: DeBERTa-v3-base on PERSUADE-style data only 0.869 public / 0.875 private; adding SlimPajama 0.921 / 0.920; v3-large at 512 tokens **0.942 / 0.965** (at 1,024: 0.922 / 0.957). Public 2,357 to private 7, 0.965133.

### 8th: Abdullah Meda, perplexity and GLTR, no fine-tuning

**What.** Abdullah Meda ([470224](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224)) used classic detection-paper features from a frozen GPT-2 and a scikit-learn VotingClassifier, about 10 minutes per submission.

**How.** Text- and sentence-level **perplexity** from GPT-2 small, medium and large, plus **GLTR** counts: how many of an essay's tokens fall in the model's top 10, top 100, top 1,000 or beyond. Machine text sits mostly in the top ranks; human text wanders.

![Eighth place: tokens coloured by GPT-2 rank bucket (illustrative), and the private AUC staircase from 0.506 on 44k rows to 0.956 with 800k rows, GLTR features and GPT-2 large](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-15.webp)

**Why it fit.** These features describe text under a fixed language model, not anyone's training generator, so there was little to overfit.

**What it bought.** The ablation is the lesson: perplexity from GPT-2 small scored 0.506 private on DAIGT V2 (44k rows) and 0.656 on an 800k-row public dataset; GLTR on 800k rows jumped to 0.918; both together 0.926; GPT-2 medium 0.953; large **0.956**. Fine-tuning RoBERTa detectors on the same 800k rows reached CV 0.98 but only 0.674 private. Public 1,031 to private 8, 0.956501.

### 9th: LLMLab, public first, private ninth

**What.** Darragh, David Austin and Dieter ([470255](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255)) led the public board with a TF-IDF-heavy blend plus transformers trained on 200k to 700k diverse rows from open 7B to 70B models and commercial APIs.

**How.** Final weights, per darraghdog: 20% DeBERTa-v3-large on 160k/110k LLM/human rows, 10% RoBERTa-large on the same, 10% DeBERTa-v3-large on that plus about 500k SlimPajama continuations, and **about 60% on TF-IDF models**. Two extras: statistical and reverse-engineered **deobfuscation**, and a cluster post-process (pairs of highly similar essays are almost always both generated).

![Ninth place's blend as one bar: about 60 percent TF-IDF, 40 percent transformers; deobfuscation gave plus 0.006 public and minus 0.001 private](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-16.webp)

**Why it fit, and where it did not.** Test-fit TF-IDF is strong on essays it has seen; their 0.99 public came from blending it with DeBERTa "and magic happened". David Austin's nuance is worth keeping: remove *systematic* mistakes, but *inject* random ones, because random noise may be distributed differently in train and test.

**What it bought.** Deobfuscation: +0.006 public, -0.001 private; cluster post-process about +0.001. The best single BERT-type model scored 0.96 public but 0.915 private. Public 1 to private 9, 0.947710; their selected submission used their own data rather than public-script data ("Just as well we did that").

### 10th: IC2, no writeup

IC2 climbed from public 1,880 to private 10 (0.947353) and published nothing; the method is unknown.

## 8. Ranks 11 to 20

- **12th, Uesugi Erii** ([470396](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396)) built 820k RefinedWeb rows: a random prefix as prompt, the true remainder as human, Mistral and Llama-2 continuations as generated, both cut to the same random length so length could not leak the label. His blend was TF-IDF 0.85 : DeBERTa 0.15, knowingly using what he called "feature leakage".
- **13th, RB** ([470593](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593)) used transformers only (DeBERTa-xlarge, DeBERTa-v3-large, RoBERTa-large) on about 45k rows: 0.957 public, 0.938 private. Her TF-IDF blend scored 0.97 public but 0.927 private, and she chose the transformers.
- **14th, takaito** ([470193](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193)) fed an **untuned** `roberta-large-openai-detector` (tuning overfit) as a feature beside public TF-IDF features into LightGBM and XGBoost, plus per-prompt pseudo-labels.
- **18th, ai galvatron** ([470061](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061)) selected training data adversarially (a small model trained on 10% of the public sets keeps the hardest of the other 90%), then blended 0.4 TF-IDF with 0.6 Mistral/Llama-7B models.
- **19th, Darek Kłeczek** ([470181](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181)), author of the DAIGT datasets, built a robustness-first blend: TF-IDF learners, a readability ranking, DeBERTa-v3-large and Mistral-7B QLoRA.
- **No writeup:** 11th Data Driven Poets, 15th FakeDetectLab, 16th 冲冲冲！, 17th Magus and 20th Shimataro (all forum pages scanned). Data Driven Poets and 冲冲冲！ climbed from public 1,033 and 2,635, like 6th to 8th, which is suggestive but proves nothing.

## 9. Every other writeup

The writeups tab plus a scan of all 614 forum topics turned up **41 team writeups: 14 in the top 20 and 27 below it, all covered** (one sentence each here, every link in References). Five more "solution" posts were only links, demos or reactions.

**Public TF-IDF notebooks, tweaked.** [21st Secret Sauce](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470148): BPE TF-IDF, DistilRoBERTa and iterative pseudo-labels, 0.986 public, selected 0.932 private (best unselected 0.957). [23rd SprAut23333](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470153): SentencePiece TF-IDF into five learners plus DistilRoBERTa, 0.927 private. [25th Junrui Wang](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470134): typo correction, BPE TF-IDF, LoRA Mistral-7B on hard samples, 0.927. [34th ML@Berkeley](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470353): public voting ensemble plus a random forest and external abstracts, 0.92. [42nd Jie Wu](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470290): public 0.963 TF-IDF blended with an LSTM-Transformer-CNN, DistilRoBERTa and the unsupervised baseline, 0.918. [98th crayola](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470178): about 75% TF-IDF plus fastText and DistilBERT, 0.970 public, 0.909 private. [113th by its title (107th on the API), rei endo](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470460) re-ranked TF-IDF within predicted prompts, 0.907 to 0.909. [121st Zhecheng Li](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471050): TF-IDF only, best private 0.929. [55th Kirderf](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470208), [74th Vignesh](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470237) and [373rd Yuekai Xu](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470075) reweighted public notebooks (74th added Levenshtein correction and climbed from public 1,130).

**Transformers in the blend.** [24th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470077): DeBERTa-v3-large on over 600k essays at 0.35 weight beside TF-IDF, 0.927 private. [29th ACEs](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470256): DeBERTa-v3-large on 900k rows at 1,024 tokens plus TF-IDF, DistilRoBERTa and an LSTM-Transformer-CNN. [191st Murat Cihan Sorkun](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470306): a 15-model rank-and-probability blend whose final submission landed one minute late. [283rd](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470449): an unselected run with nlpaug keyboard typos on generated essays scored 0.935 private, gold-zone level.

**Efficiency track (CPU only).** All five efficiency writeups trimmed the public BPE TF-IDF notebook: [1st Kelvin](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471898) gained from curated student essays, [2nd Zaakcii Ru](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471201) dropped CatBoost (0.917 private), [3rd Beat TFIDF](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471216) (team overview [here](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471309)) ran in 8 minutes, [4th SuperFei](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471788) cut 2 hours to 15 minutes, [5th Neko](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471980) kept 10 DAIGT V2 sources, and [7th yellowleaf](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/479428) lost private score by removing the boosted trees.

**Post-mortems of the fall.** [Public 16th to 2,254th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470198): character n-grams up to 29 pushed public from 0.956 to 0.974, then collapsed. [Public 11th to 2,797th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470135): training data tuned to the public board. [Public 21st to 1,940th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470219) logged each hypothesis's public and private delta. [364th, batprem](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470122), author of the most-forked TF-IDF notebooks, overfit to 0.963 public. [130th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470086) found CatBoost the least overfit learner; [1620th Rushali Grandhe](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470197) added DeBERTa predictions and readability features to TF-IDF.


## 10. What the forum taught everyone

![Public rank against private rank on a log scale: TF-IDF leaders fell from the public top 10, while general detectors climbed from public ranks above 1,000 into the top 20](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-7.webp)

Shared work moved the field: Radek's essays, Darek's DAIGT datasets, James Day's continuations, Ertugrul Demir's tokenizer thread, Ahmet Erdem's unsupervised baseline (adopted by 1st). Alejandro Mosquera asked early whether TF-IDF's "unreasonable" strength was an artefact of this test set. The shake-up said yes: LLMLab fell from 1 to 9, Secret Sauce 2 to 21, CPMP 4 to 163 and J.M 5 to 105, while 6th, 7th and 8th climbed from public 2,995, 2,357 and 1,031. CPMP's post-mortem, ["The curse of early success"](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470154): 0.970 public from a test-fit vocabulary meant the score never asked him to build general data or models.

![Training-data scale against private AUC: beyond about 100k rows more rows did not buy rank, and first place had the most diverse mix rather than the largest](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-8.webp)

Scale mattered up to a point (8th's 44k-to-800k jump), then stopped: 5th trained on 1.7M rows, 1st on 160k. Past roughly 100k rows, what you generated beat how much.

## 11. What did not work

Across the writeups, every idea that fit the public test or the training generator more tightly tended to fail: hard-example mining with leaderboard stopping (3rd, 0.845 private), test-vocabulary tokenizers tuned to public (8th, CPMP), spelling correction and deobfuscation (8th and 12th found it hurt), fine-tuned 7B classifiers on small data (12th at 0.642, 13th at 0.69 private), instruct models fine-tuned to mimic PERSUADE (12th, 13th), MLM pretraining on test (7th at 0.689, 13th), 1,024-token training (7th, 13th), and a reward model, pairwise ranking and a token-level NER detector (19th). Whatever made the detector more general held.

## 12. Lessons that transfer

1. **Build the training set; the model is secondary.** Coverage beats volume ([synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)); deduplicate against your eval data ([deduplication at scale](/blog/machine-learning/training-data/deduplication-at-scale)).
2. **Pretrain broad, then adapt narrow.** 2nd adapted with student-mimicking generators, 5th by distilling on the test set ([knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)).
3. **Train through adversarial noise.** Put typos on generated training text so noise stops carrying the label (1st, 4th).
4. **Keep one model that never sees your generated data**, a one-class or frozen-LM-statistics detector, as a robustness anchor (6th, 8th).
5. **For AUC, ensemble ranks**, and decide final weights by a written argument when CV is meaningless (1st, 4th).
6. **Select a submission you would defend on unseen prompts**, not your public best (2nd, 13th). A 7B classifier ([LoRA and QLoRA](/blog/machine-learning/reinforcement-learning/lora-qlora-for-rlhf)) comes only after the data is right.

Other levers, same lens: [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) (retrieval), [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions) (metric insight), [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) and the [WSDM Cup multilingual arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) (model fit).

## References

**Competition**

- [LLM - Detect AI Generated Text competition page](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)
- Ranks and scores: Kaggle leaderboard API, pulled 2026-10-28; writeups list re-checked 2026-12-05
- [Writeups tab](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups)

**Writeups by rank**

- 1st, Udbhav Bamba, Raja Biswas, Nicholas Broad: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295), [part 2](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470121)
- 2nd, Guanshuo Xu: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395)
- 3rd, nlp team: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333)
- 4th, Ertugrul & Chase: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179), [part 2](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471934)
- 5th, Linguistic Ninjas: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093)
- 6th, Davide Cozzolino: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831)
- 7th, Hao Mei: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643)
- 8th, Abdullah Meda: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224)
- 9th, LLMLab: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255)
- 12th, Uesugi Erii: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396)
- 13th, RB: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593)
- 14th, takaito: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193)
- 18th, ai galvatron: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061)
- 19th, Darek Kłeczek: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181)
- 10th, 11th, 15th to 17th, 20th: no writeup

**Writeups below the top 20**

- 21st, Secret Sauce: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470148)
- 23rd, SprAut23333: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470153)
- 24th, KimSeungHee and danielchae: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470077)
- 25th, Junrui Wang: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470134)
- 29th, ACEs: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470256)
- 34th, ML@Berkeley NMEP: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470353)
- 40th, Kelvin (1st efficiency prize): [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471898)
- 42nd, Jie Wu: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470290)
- 47th, SuperFei (4th efficiency): [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471788)
- 55th, Kirderf: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470208)
- 74th, Vignesh: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470237)
- 98th, crayola: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470178)
- 113th by title (107th on the API), rei endo: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470460)
- 121st, Zhecheng Li: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471050)
- 130th, detect or correct: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470086)
- 191st, Murat Cihan Sorkun: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470306)
- 283rd, compleX: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470449)
- 316th, Beat TFIDF (3rd efficiency): [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471216), [team overview](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471309)
- 364th, batprem: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470122)
- 373rd, Yuekai Xu: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470075)
- 327th, Neko (5th efficiency): [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471980)
- 1597th, yellowleaf (7th efficiency): [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/479428)
- 1620th, Rushali Grandhe: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470197)
- 1940th, rho-guy: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470219)
- 2254th, stefanoclss: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470198)
- 2797th, Dylan Liu: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470135)
- 2nd efficiency, Zaakcii Ru: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471201)

**Code**

- 1st: [rbiswasfc/llm-detect-ai](https://github.com/rbiswasfc/llm-detect-ai)
- 5th: [jday96314/AiContentDetection](https://github.com/jday96314/AiContentDetection)
- 6th: [davin11/entropy-based-text-detector](https://github.com/davin11/entropy-based-text-detector)
- 7th: [Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution](https://github.com/Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution)

**Papers and other sources**

- Forum thread: [PERSUADE match](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/452172)
- Forum thread: [Radek's 500 essays](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/452155)
- Forum thread: [James Day](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/465882)
- Forum thread: [Custom tokenizers](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/458522)
- Forum thread: [CPMP](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470154)
- Forum thread: [Secret Sauce](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470148)
