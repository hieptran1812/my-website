---
title: "Deep Past Challenge: LLMs as data engineers, ByT5 as the translator"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "Kaggle's Akkadian-to-English translation challenge was won by teams that used frontier LLMs to turn scanned scholarship into clean parallel text, then trained a small byte-level ByT5 on it. All 38 published writeups, the top 10 in depth, and what transfers."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "machine-translation", "byt5", "low-resource-nlp", "synthetic-data", "ocr", "minimum-bayes-risk", "data-engineering"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 58
---

> **TL;DR.** The Deep Past Challenge asked for English translations of Old Assyrian clay tablets, transliterated into Latin script, from a notebook with 9 hours of compute and no internet. DataTech Club won with 42.8957 private, ahead of KE WU (41.9311) and darraghdog with conjuring92 (41.5091). All 17 top-20 teams with a writeup shipped **ByT5**, a small byte-level encoder-decoder, and at least 15 of them used a **frontier LLM or vision-language model as the data engineer**. Only 2 let a decoder LLM translate in the final submission. **The one lesson:** when labelled data is tiny but unlabelled scholarship is large, spend the LLM budget building the training set and the notebook budget on a small specialist.

![The lever strip: Deep Past was decided by data built with LLMs, with candidate selection by MBR as the second lever](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-1.webp)

Most competitions in this series are about getting a large model to reason inside a Kaggle box. Deep Past inverted that: the large models worked offline as OCR engines, aligners, translators and drill writers, and what entered the box was a 0.6B to 3.7B parameter ByT5. The series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), explains the notebook format. **38 writeups found, all covered:** 36 on the competition's writeups tab plus 2 forum-only posts; the top 10 get a section each, the rest one sentence each.

## 1. The task in 60 seconds

![The budget card: 9 hours offline, about 4,000 hidden test sentences, roughly 1,500 translated documents, and about 900 scholarly PDFs to mine](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-2.webp)

Around four thousand years ago, merchants from Assur traded tin and textiles with Anatolia and wrote to each other on clay tablets in Old Assyrian, a dialect of Akkadian. Most surviving tablets have been transliterated (each cuneiform sign written as a Latin-script syllable); far fewer are translated. The Deep Past Initiative ran this competition from 2025-12-16 to 2026-03-23.

The input is one transliterated sentence; the output is its English translation. The host supplied about 1,500 document-level translations (5th place counted 1,561), more than 8,000 untranslated transliterations, and the OCR text of roughly 900 scholarly publications, many of them German and Turkish editions. A mid-competition data update changed the files, so team-reported data sizes do not line up. It was a code competition: internet off, 9 hours, and the writeups that mention hardware ran on two T4s. 14th place counts about 4,000 test sentences, 34% of which scored the public board. 2,674 teams made 68,346 submissions for USD 50,000 in prizes.

![An illustrative tablet in Old Assyrian letter style: hyphenated syllables, a Sumerogram for silver, a sign index, diacritics and a gap marker](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-3.webp)

The figure is a sample I constructed in Old Assyrian letter style, not a competition row. Hyphens join the syllables of one word. Uppercase words such as KÙ.BABBAR are Sumerograms, signs borrowed from Sumerian (here, silver). Numbers glued to syllables are sign indices. Diacritics carry meaning: š is not s. And `<gap>` marks broken clay, which the translation must keep.

## 2. The metric, with a worked toy score

The score is the geometric mean of two corpus-level SacreBLEU metrics:

$$
\text{score} = \sqrt{\text{BLEU} \times \text{chrF++}}
$$

**BLEU** counts word 1-grams to 4-grams of the hypothesis found in the reference, with a brevity penalty. **chrF++** counts character n-grams plus word 1-grams and 2-grams, weighting recall twice as much as precision, so a word with one wrong accent still earns partial credit.

![The metric on a toy corpus: dropping diacritics scores 73.9, swapping silver for tin scores 84.5, and a faithful paraphrase scores 37.0](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-4.webp)

```python
# Illustrative toy, not the host's scoring code: sqrt(BLEU x chrF++) with SacreBLEU.
import math
from sacrebleu.metrics import BLEU, CHRF

refs = ["Thus says Aššur-idī: say to Pūšu-kēn.",
        "I paid 1 mina of silver to your messenger."]

systems = {
    "A: drops diacritics": ["Thus says Assur-idi: say to Pusu-ken.",
                            "I paid 1 mina of silver to your messenger."],
    "B: wrong commodity":  ["Thus says Aššur-idī: say to Pūšu-kēn.",
                            "I paid 1 mina of tin to your messenger."],
    "C: paraphrase":       ["Aššur-idī says this: tell Pūšu-kēn.",
                            "I gave your messenger 1 mina of silver."],
}

bleu, chrf = BLEU(), CHRF(word_order=2)   # word_order=2 makes it chrF++
for name, hyps in systems.items():
    b = bleu.corpus_score(hyps, [refs]).score
    c = chrf.corpus_score(hyps, [refs]).score
    print(f"{name:22s} BLEU={b:5.1f}  chrF++={c:5.1f}  score={math.sqrt(b * c):5.1f}")
```

```console
A: drops diacritics    BLEU= 70.7  chrF++= 77.3  score= 73.9
B: wrong commodity     BLEU= 81.1  chrF++= 88.0  score= 84.5
C: paraphrase          BLEU= 23.3  chrF++= 58.8  score= 37.0
```

System B paid in tin instead of silver and still beat System A, which kept the meaning but dropped accents. System C, a good translation in different word order, lost half its score. The metric rewards the reference's surface form, so normalising orthography, keeping diacritics byte-exact and matching the references' house style were worth more than fluency.

## 3. What made it hard

**The labelled data was tiny and at the wrong granularity.** Training pairs were whole documents; the test was single sentences. Akkadian puts the verb last and translations reorder clauses, so splitting is not mechanical.

**The real data was locked in scans.** The publications held tens of thousands of translated tablets, but as page images and noisy OCR, often with transliteration and translation on different pages, in German or Turkish.

**The box was small and offline.** Nine hours on two T4s. Even Qwen2.5 32B and 72B, post-trained by Logistic A, finished 24th.

The resolution: use expensive models offline to build data, and ship a cheap, narrow model. ByT5 fit. It reads raw UTF-8 bytes with no learned vocabulary, so š, subscripts and editorial brackets never become odd subword pieces (see [how tokenizer choice shapes a model](/blog/machine-learning/large-language-model/designing-choosing-tokenizer-llm)), and its sizes let a team pick the largest model its decode budget allowed.

## 4. The top-20 scorecard

Scores are from the Kaggle API (2026-10-28). Seventeen of the 20 published a writeup. vinpro's "20th" post is API rank 19 and Karl's "21th" is API rank 20; this post uses API ranks throughout.

| Rank | Team | Private | Public rank (score) | Move | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | DataTech Club | 42.8957 | 1 (41.6694) | = | Gemini reads pages; 11 ByT5-XL, MBR | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353) |
| 2 | KE WU | 41.9311 | 3 (41.0478) | up 1 | One ByT5-large; LLM alignment | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684345) |
| 3 | How I Learned to Stop Worrying | 41.5091 | 2 (41.6451) | down 1 | Synthetic drills; Qwen3-8B judge | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425) |
| 4 | Wisdom and Vitaly | 40.8899 | 8 (39.9734) | up 4 | Gemini pairs; chrF++ MBR | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685925) |
| 5 | ebi & okumura | 40.8077 | 4 (40.4156) | down 1 | VLM extractor; staged training | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684847) |
| 6 | M & J & M | 40.7360 | 7 (40.0310) | up 1 | Context sampling; 15-model MBR | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684231) |
| 7 | Yurnero | 40.4372 | 6 (40.2765) | down 1 | ~36k samples; ByT5-XL | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684215) |
| 8 | Hrithik Reddy | 40.2797 | 5 (40.3472) | down 3 | Open-weight; noisy then clean | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684329) |
| 9 | Eleftheria 14 | 40.1770 | 11 (39.5449) | up 2 | 30+ cleaning passes; gap augmentation | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685928) |
| 10 | Kelvin | 39.9717 | 19 (38.5589) | up 9 | CPT, SFT, pseudo-label; MADLAD | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684211) |
| 11 | kwa | 39.8929 | 12 (39.4983) | up 1 | Multilingual pre-training | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684429) |
| 12 | Ha-ar-pì-im | 39.7225 | 15 (38.9239) | up 3 | NotebookLM extraction | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684866) |
| 13 | DataBoom | 39.6175 | 22 (38.4482) | up 9 | Test-time source repair | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686956) |
| 14 | H&B&Z | 39.5518 | 21 (38.4536) | up 7 | Qwen3-14B; online learning | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684236) |
| 15 | It's showtime! | 39.2971 | 10 (39.6487) | down 5 | Kimi K2 extraction; ByT5 + Qwen3 | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684819) |
| 16 | John Doe #2 | 39.2743 | 14 (39.1694) | down 2 | no writeup | no writeup |
| 17 | lost in transliteration | 39.1371 | 16 (38.7083) | down 1 | no writeup | no writeup |
| 18 | JoJoImpact | 39.1357 | 20 (38.5569) | up 2 | no writeup | no writeup |
| 19 | vinpro | 38.9826 | 18 (38.6004) | down 1 | Denoising pre-training; soup | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684381) |
| 20 | Karl | 38.9230 | 23 (38.3640) | up 3 | One ByT5-base; Gemini labels | [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684267) |

![Public versus private rank for the top 20: the podium barely moved, while Kelvin, DataBoom and H&B&Z climbed 7 to 9 places](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-5.webp)

The board is tight: 1st beat 2nd by 0.96 points, and the top 20 spans 3.97 (42.8957 minus 38.9230). The podium held; the big moves happened in the middle.

## 5. The top-20 landscape

![The top-20 technique matrix: all 17 documented teams shipped ByT5 and 15 used an LLM to build training data, but only 2 let an LLM translate](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-6.webp)

Counts are over the 17 teams with a writeup; "?" cells make them floors. Each row is a technique, what it did here, and how much weight it deserves.

- **ByT5 in the final submission: 17 of 17** (largest size: 8 XL, 4 large, 5 base). Byte-level input sees š, ṣ, ṭ and subscript digits as real characters instead of rare subword fragments, and the metric's chrF half scores characters. *Assessment:* the one unanimous choice; mT5 and NLLB were 1 to 1.5 points worse for 8th. Size helped when data was clean (7th, 1st) and not always otherwise (6th's XL lost to large).
- **An LLM or VLM built the training data: at least 15 of 17.** Gemini in 8; 8th and 15th used open-weight models only. It worked because the parallel text existed in scholarship and only needed reading, aligning and translating out of German and Turkish. *Assessment:* this is where the points were. 6th measured +4.6 private from external data before any modelling trick; 1st and 2nd changed nothing else of substance.
- **Noisy pre-training before clean fine-tuning: 9 of 17.** Pseudo-labels: 9. Synthetic data: 8. The large noisy stage teaches vocabulary and morphology, the small clean stage teaches the scholars' style. *Assessment:* worth +3.5 for 5th from a weak start and +0.7 for 3rd from a strong one; 1st skipped it because their corpus was too dirty, and 20th measured the reverse ordering, so it helps only as much as its corpus is clean.
- **Multi-model ensembles: 9 of 17. MBR selection: 8.** The candidate most similar to the rest is the one least likely to carry an idiosyncratic error. *Assessment:* about +0.6 to +1.6 private where measured (10th, 1st), and more when the models differ in family, data or tokenizer (9th, 10th) than when they are checkpoints of one run. Weight averaging shipped by 5 and failed for 2 others; it is a cheap substitute that sometimes beats single checkpoints (4th, 5th) but never matched MBR over distinct models.
- **A decoder LLM translating in the final ensemble: 2 of 17** (14th, 15th); 3rd used one only as a judge. *Assessment:* decoder fine-tunes were "decent enough for a gold zone" (7th) but below ByT5 for every team that compared, and a 9-hour, two-T4 notebook pays heavily for a 14B decoder. The judge role was a better use of the LLM.
- **RL, DPO or minimum risk training tried: 5 of 17**; it helped only 14th, whose translator was an LLM. *Assessment:* sentence-level rewards from chrF or BLEU are noisy at this data size, and a seq2seq model already near its data ceiling has little to gain; not worth the engineering here.

What separated the top 5 was the scale and cleanliness of extracted data more than model size: 1st, 4th and 5th read **page images** with a multimodal model, while most of 6 to 20 fed OCR text to an LLM. Yet 19th and 20th, single ByT5-base models on Gemini pseudo-labels, landed within 4 points of 1st.

## 6. 1st: DataTech Club, data quality dictates everything

![DataTech Club's pipeline: GLM-OCR maps tablets to page ranges, Gemini-3.0-pro reads the page images into sentence pairs, and 11 ByT5-XL models each emit 10 candidates for an MBR selector](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-7.webp)

DataTech Club (guoqingu, hongori, leechengju, xiakie), four students from a ShanghaiTech University club, finished first on both boards: 41.6694 public and 42.8957 private. Their writeup is titled "Data Quality Dictates Everything", and the title is the method. The model is the same ByT5-XL that eight of the top 20 shipped; what nobody else had was a training set built tablet by tablet from page images, then cleaned by asking the model itself which rows it could not reproduce.

### The data pipeline, in four sources

**What.** They **discarded train.csv entirely** and rebuilt the parallel data from host-provided and self-collected PDFs. For structured books (the AKT series, ICK 4, Larsen 2002, Michel 2020, POAT), **GLM-OCR** layout analysis plus regular expressions on chapter headings built a `chapter_dict` per book: tablet name to page range (GLM-OCR's design is in [the GLM-OCR training recipe](/blog/machine-learning/frontier-models/glm-ocr-training-recipe)). Then **Gemini-3.0-pro-preview** received the prompt, the tablet name and that tablet's page images, and returned sentence-level transliteration and translation pairs, translating German and Turkish editions to English in the same call. Short open-access texts scattered over the web went through a vibe-coded front end: screenshot, paste, pick a preset prompt, batch the API calls.

The prompts (written in Chinese) encode four pieces of Assyriology. Segment by **logical sentence, anchored on the English**, never by tablet line, because scribes broke words across lines. Expect **3D continuation**: a clause runs from obverse to lower edge to reverse, so a missing half is in the next lines. Remember **SOV against SVO**: the English verb that opens a sentence sits in the last lines of the Akkadian block. Use **anchors**: Sumerograms such as KÙ.BABBAR (silver) and AN.NA (tin), numbers, and personal and divine names, which are spelled consistently on both sides.

On top of the extracted books came two LLM-made sources. **llmlabel**: untranslated texts from the OARE database, minus anything already OCR'd, translated by Gemini with dictionary lookups and retrieved similar examples in the prompt (21,759 pairs from 3,946 tablets; trained alone it scored 35.0 public, 37.1 private). **synth1**: a coverage-gap analysis between the dictionary and the training set found words the model had never seen, and an LLM given 100 example sentences and 5 missing words wrote 5 to 10 pairs using them (9,685 pairs). **synth2**: free synthesis from 100 random training sentences (4,972 pairs).

### The key trick: let the fitted model audit the data

![Out-of-fold self-check: each fold's model translates its own training rows, and rows it cannot reproduce are sent back for re-extraction](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-20.webp)

**What.** The first OCR set, **data1**, was finished on 8 March: 29,908 sentence pairs from 4,472 tablets, with no manual cleaning. They then trained 4-fold models on it and had each fold's model translate **its own training fold**. A model should fit its training rows well, so a row whose prediction stays far from the reference is a likely extraction error. Rows with a cross-fold average geo score (the competition metric, per sentence) **below 20** flagged 740 tablets, which were re-extracted by the LLM and checked by hand: **data2**, 30,931 pairs from 4,476 tablets. A second rule caught what the first misses, pairs whose source and target lengths differ by more than 100 characters or whose transliteration exceeds 500 characters: 131 tablets re-extracted, giving **data3**, 34,146 pairs from 4,837 tablets.

A toy of the score-and-threshold step, with invented rows:

```python
# Illustrative toy, not DataTech Club's code: flag training pairs the fitted model cannot reproduce.
import math
from sacrebleu.metrics import BLEU, CHRF

bleu = BLEU(effective_order=True)
chrf = CHRF(word_order=2)

def geo(hyp, ref):
    b = bleu.sentence_score(hyp, [ref]).score
    c = chrf.sentence_score(hyp, [ref]).score
    return math.sqrt(b * c)

# (reference translation in the extracted data, what the out-of-fold models produced)
rows = [
    ("Thus says Aššur-idī: say to Pūšu-kēn.",
     "Thus says Aššur-idī: say to Pūšu-kēn."),
    ("I paid 2 minas of silver to your messenger.",
     "I paid 2 minas of silver to your messenger."),
    ("The tin and the textiles are under your seal.",
     "The tin and textiles are under your seal."),
    # misaligned: the English belongs to the NEXT sentence on the page
    ("Witnessed by Ennam-Aššur, son of Šu-Ištar.",
     "Send me the silver as soon as you hear this."),
    # truncated: the extractor dropped the second clause
    ("He owes 15 shekels.",
     "He owes 15 shekels of silver; he will pay within 10 weeks."),
]
for ref, hyp in rows:
    s = geo(hyp, ref)
    flag = "FLAG re-extract" if s < 20 else "keep"
    print(f"{s:5.1f}  {flag:15s} {ref}")
```

```console
100.0  keep            Thus says Aššur-idī: say to Pūšu-kēn.
100.0  keep            I paid 2 minas of silver to your messenger.
 76.4  keep            The tin and the textiles are under your seal.
  6.4  FLAG re-extract Witnessed by Ennam-Aššur, son of Šu-Ištar.
 34.8  keep            He owes 15 shekels.
```

**Why it worked here.** A misaligned pair is the dominant failure of LLM extraction, and it is exactly the error a fitted model cannot memorise, because the same source tokens elsewhere in the data point to a different English. The threshold turns that inconsistency into a work queue of 740 tablets instead of 4,472. The toy also shows the filter's blind spot: the truncated row scores 34.8 and survives, because a prefix of the right answer still shares most n-grams. That is the case the second, length-based rule was written for.

### Training, selection and inference

![The 11 ByT5-XL models, one per data mix: every single model lands in the gold zone, and the MBR ensemble adds about 1.6 private over the best of them](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-19.webp)

**What.** 11 ByT5-XL models on different mixes of the six sources: 10 with the stock `Seq2SeqTrainer` at batch 64 for 3 epochs, one (K) with a loss weighted by data quality at batch 48 for 4 epochs. Checkpoints were picked at 3 epochs by **validation loss, not validation BLEU or chrF**, because the validation set's style differs from the hidden test and metric gains after 3 epochs were memorised format. They moved from ByT5-base to large to XL only about 10 days before the end, and note that the move paid off on the public board on the condition that the data was large and clean enough not to overfit. Compute: one A100 for the base models, 8 H20 GPUs for XL.

The single-model table carries the ablations. Adding llmlabel helped every OCR version: data1 40.4 to 41.2 private (A to B), data2 40.9 to 41.3 (C to D), data3 40.6 to 41.6 (E to F). The out-of-fold cleanup from data1 to data2 is worth +0.5 private (A 40.4, C 40.9); data3 did not add more as a single model (E 40.6). The synthetic sets added nothing alone (D 41.3, G 41.3) or cost a point (F 41.6, H 40.6), and the quality-weighted loss was the weakest model at 40.0, against 41.2 for the same data unweighted (I). The writeup says the weaker models were kept in the final ensemble; it does not report a leave-one-out ablation, so their marginal value in the ensemble is not known. In float16, one checkpoint (data2 plus llmlabel plus synth2) scored 42.0 private, which alone would have beaten 2nd place's 41.93.

![110 candidates per sentence: 11 models each give 4 beam outputs and 6 samples at three temperatures, and a weighted MBR scorer picks one](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-21.webp)

**How.** Each model produces 10 candidates: beam search at size 8 keeps 4, and sampling at temperatures 0.60, 0.80 and 1.05 adds 2 each. After a shared post-processing step, a **weighted MBR** selector (adapted from a public notebook) scores every candidate by its agreement with the others on chrF++, BLEU and Jaccard, plus a length reward, and keeps the most central one. Models were pre-compiled to **CTranslate2 int8_float32**, which saved about 30 minutes; the test was sorted by length, descending; MBR ran in parallel on the 4 CPU cores; and inference ran data-parallel on two T4s for almost the full 9 hours. Their note: more quantized models beat fewer full-precision ones.

![MBR on a toy pool: the candidate that agrees most with the others wins, and the tin outlier and the reordered sample lose](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-18.webp)

The selection step, simplified to a single chrF++ utility:

```python
# Illustrative toy, not any team's code: minimum Bayes risk (MBR) selection.
from sacrebleu.metrics import CHRF

chrf = CHRF(word_order=2)

def mbr_pick(candidates):
    best, best_u = None, -1.0
    for i, hyp in enumerate(candidates):
        others = [c for j, c in enumerate(candidates) if j != i]
        u = sum(chrf.sentence_score(hyp, [o]).score for o in others) / len(others)
        print(f"  {u:5.1f}  {hyp}")
        if u > best_u:
            best, best_u = hyp, u
    return best

candidates = [
    "I paid 1 mina of silver to your messenger.",      # beam, model 1
    "I paid 1 mina of silver to your messengers.",     # beam, model 2
    "I have paid 1 mina of silver to your messenger.", # beam, model 3
    "I paid 1 mina of tin to your messenger.",         # sample, T=0.8
    "Your messenger paid me 1 mina of silver.",        # sample, T=1.0
]
print("MBR pick:", mbr_pick(candidates))
```

```console
   82.1  I paid 1 mina of silver to your messenger.
   78.6  I paid 1 mina of silver to your messengers.
   80.6  I have paid 1 mina of silver to your messenger.
   66.1  I paid 1 mina of tin to your messenger.
   60.2  Your messenger paid me 1 mina of silver.
MBR pick: I paid 1 mina of silver to your messenger.
```

**What it bought.** The full 11-model MBR ensemble scored 41.5 public and **43.2 private**, about 1.6 above the best single int8 model (F, 41.6). They did not select it. One selected submission added repeated n-gram cleanup (n from 2 to 7) and scored 41.6 public, 42.8 private, which is the score that won; the other, a conservative full-precision ensemble of the top 4 checkpoints, scored 41.2 and 42.4. The cleanup bought 0.1 public and cost 0.4 private, which the author reads as proof of his rule: preprocess the training data as carefully as possible, post-process the output as little as possible, because a post-processing rule tuned on 34% of the test is a shake-up bet.

### What they tried and dropped

The writeup lists these without scores: decoder-only translators (Qwen, translate-gemma); continued pre-training, dropped because the pre-training corpus was poor and hard to clean; multilingual training with akka-to-en, de and tr prefixes; source context; test-time training on ByT5's own test outputs; preprocessing that standardised Sumerian spellings, determinatives and parenthetical glosses; and post-processing with `onomasticon.csv` name normalisation. The author points readers to other teams' writeups (10th for CPT, 14th for transductive learning) for the evidence he did not collect.

### Why it beat 2nd place

KE WU (2nd) also won on data, with one ByT5-large and about 90,500 pairs built from text-layer OCR and LLM alignment. DataTech differed in three places. Their unit was the **tablet on the page image**, so Gemini saw layout, superscripts and facing-page translations that text OCR flattens. They **audited the extraction with the model** and re-extracted 871 flagged tablets instead of filtering blind. And they **ensembled 11 XL models through MBR**, worth 1.6 private over their best single int8 model. The gap to 2nd is 0.96 private, so the ensemble alone covers it, but the float16 single model at 42.0 says the data would have won anyway.

**Assessment.** The data pipeline carries most of the win and transfers directly: a multimodal model reading pages per logical unit, a model-in-the-loop audit that turns "is this pair wrong?" into a ranked queue, and validation loss as the checkpoint signal when the validation set is not the test. The 110-candidate MBR is competition engineering; it is worth about a point and a half here and costs 9 GPU hours per test pass, a trade that makes sense on a leaderboard and rarely in production, where one distilled model would ship. The fragile parts are the ones they named: LB-tuned post-processing, and the synthetic sets, which were neutral to harmful as single-model data and justified only as ensemble diversity that the writeup does not measure.

### Published outside the writeup: notebooks, checkpoints and one ablation

DataTech Club released no repository and the training data is shared only on request, but they did put code and weights on Kaggle: a [training notebook](https://www.kaggle.com/code/guoqingu/train-byt5) (which the author calls an example), a [data cleaner](https://www.kaggle.com/code/guoqingu/cleaner), the [inference notebook](https://www.kaggle.com/code/guoqingu/t4-ct2-byte-t5-mbr-ensemble), a dozen ByT5-XL checkpoints (for example [this one](https://www.kaggle.com/datasets/guoqingu/byt5-xl-0321-data2-all1452), about 13.9 GB, licence unstated) and the [quality-weighted model](https://www.kaggle.com/models/hongori/byt-5-weighted-bs48-epoch4). The [writeup's comment thread](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353) and a [ShanghaiTech news item](https://www.shanghaitech.edu.cn/en/2026/0430/c1260a1121534/page.htm) add the rest.

**Configs and budget.** The training notebook runs `google/byt5-xl` on 8 GPUs, batch 8 per device, 3 epochs, learning rate 2e-4 with linear decay to 1.33e-4, weight decay 0.01, gradient checkpointing, maximum length 1024, FP16 off and TF32 on. In the comments they report a 9:1 split on every dataset, 4-fold cross-validation on some, the lowest evaluation loss always at epoch 3, and a total LLM API bill of roughly USD 100 to 200 or less, held down with regex text anchoring and manual screenshots. SIST, the university's information science school, supplied the compute.

**The weighted-loss ablation.** The comments give the numbers the writeup left out. The per-sample mean token loss was multiplied by a source weight: 1.3 to 1.4 for high-quality OCR (AKT, ICK 4), 1.0 for other English OCR, 0.8 for Turkish and German OCR, 0.5 to 0.7 for LLM-labelled and synthetic rows and 0.45 for poor OCR.

| Ensemble (best unselected submission) | Public | Private |
| --- | --- | --- |
| Without the weighted model | 41.4 | 43.0 |
| With the weighted model | 41.6 | 43.2 |

The weighted model scored slightly lower on its own and still added 0.2 to the ensemble. That is a textbook diversity gain, though one pair of submissions at this resolution is close to noise. Note also that 43.2 was never selected: the official result is 42.8957.

**What the inference code does.** The notebook converts each model to CTranslate2 `int8_float32`, uses one thread per T4, sorts test rows by length and interleaves them across the two GPUs. Candidates come from 8-beam search keeping 4, plus sampling with `top_p` 0.92. The sampling loop, from the public notebook (Kaggle's default licence for public notebooks is Apache 2.0):

```python
    all_sample_texts = [[] for _ in range(batch_size)]
    for temperature in SAMPLE_TEMPERATURES:
        for _ in range(NUM_SAMPLE_PER_TEMP):
            sample_results = translator.translate_batch(
                source_tokens,
                beam_size=1,
                num_hypotheses=1,
                sampling_topk=0,
                sampling_topp=MBR_TOP_P,
                sampling_temperature=temperature,
                repetition_penalty=REPETITION_PENALTY,
                max_decoding_length=MAX_NEW_TOKENS,
                max_input_length=MAX_LENGTH,
            )
            for i, result in enumerate(sample_results):
                all_sample_texts[i].append(_decode_ct2_tokens(result.hypotheses[0], tokenizer))

    pools = [beam_texts[i] + all_sample_texts[i] for i in range(batch_size)]
```

`SAMPLE_TEMPERATURES` is 0.60, 0.80 and 1.05 with 2 draws each, so each model gives 6 samples on top of 4 beams. `beam_size=1` with `sampling_topk=0` turns the call into pure nucleus sampling, and the last line concatenates the two lists into one pool per sentence, capped at 200. The selector then scores candidates with 0.55 chrF++, 0.25 BLEU and 0.20 Jaccard, plus 0.10 times a Gaussian length bonus centred on the pool's median word count. That is not the competition metric (a geometric mean of BLEU and chrF++), and it won anyway: with 100-odd candidates the ranking is dominated by agreement, whatever the similarity function.

**Two ways the public notebook differs from the writeup.** It runs 10 models, not 11: the weighted model's line is commented out, so this is not the 43.2 submission as published. And the post-processing function applied to every candidate has a bug that we found by reading it (we did not run it):

```python
    processed_text = text.replace("ḫ", "h").replace("Ḫ", "H")
    processed_text = unicodedata.normalize("NFKC", text)
    processed_text = text.lower()
    processed_text = re.sub(r'[āâ]', 'a', text)
    # ... more lines, each reading `text` again ...
    processed_text = re.sub(r'\{[^}]+\}', '', text)
    processed_text = re.sub(r'\([^)]*\)', '', text)
```

Every line reads the untouched input `text` and overwrites `processed_text`, so lowercasing, accent stripping and determinative removal are all thrown away. Only the last assignment, which deletes parentheticals, survives into the later steps.

![Each post-processing step reads the original text and overwrites the output, so only the final parenthesis removal survives](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-25.webp)

**Assessment.** The bug is probably harmless or even helpful: a function that had really lowercased every translation would have cost BLEU and chrF++ dearly. It is a reminder that winning code is not audited code, and that "post-processing helped" or "did nothing" in a writeup can mean that most of it never executed.

## 7. 2nd to 10th, one by one

### 2nd: KE WU, one model and two LLM alignment pipelines (41.9311)

![KE WU's data: Breaker cut 1,558 documents into 9,378 sentence pairs, Fixer re-anchored 1,416 documents into 11,302, and the Generator was dropped](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-9.webp)

**What.** KE WU, solo, never touched the model: vanilla ByT5-large, "every point of improvement came from building a larger, cleaner training corpus." He partitioned the host's texts by set arithmetic and gave each set its own LLM job. The **Breaker** (texts with a full translation but no sentence file) handed an LLM the full transliteration, per-word OARE dictionary entries (normalised form, lemma) and the full English, and had it split the English into chunks with a `word_range` of start and end word indices: 1,558 documents to 9,378 pairs. The **Fixer** (the host's sentence file, whose fragments were often misaligned) used those fragments only as hints and re-anchored them on OARE word indices and line numbers: 1,416 documents to 11,302 pairs. The **Generator** wrote pseudo-translations for untranslated texts from morphological tags alone (G-stem, 3ms, preterite); it hurt the score and was dropped.

The biggest single gain was external: **~60,654 pairs from 149 sources** he located and OCR'd himself (AKT volumes, Turkish journals such as ArAn and Belleten, French HAL papers, monographs). By language the pairs were Turkish 27,089, English 21,683, French 6,436 and German 5,413; non-English editions were translated during extraction, so every pair stays Akkadian to English. Each non-English source was extracted three times on different dates, and all three renditions were kept as free paraphrase augmentation; English papers, extracted once, were boosted 2x to compensate. When the same tablet appeared in English and Turkish, only the English was kept. Orthography was normalised on the source side (sz to š, subscripts 2 and 3 to acute and grave accents, ḫ to h, determinatives to `{d}`, `{ki}`).

**How.** Consecutive sentences concatenated into chunks up to 768 bytes, ByT5-large's source length; Adafactor, learning rate 7e-5, effective batch 128, 16 epochs on ~90,522 pairs, epoch 15 kept. One stability fix is worth stealing: `group_by_length` made consecutive batches all-long or all-short and the gradient size swung with them, and setting Adafactor's β1 to 0.9 (momentum on) smoothed it without losing the throughput.

**Why it worked here.** The test was cut by sentence, and the host's own sentence file was misaligned. Word indices give the LLM a physical anchor, so it partitions a known English text rather than inventing one; the Generator, the one pipeline with no English to partition, is the one that failed. The three-times extraction is a cheap form of back-translation-style diversity on the target side.

**What it bought.** He rates the Breaker/Fixer pipeline and PDF mining "high", normalisation and 768-byte chunks "medium". A later run on ~100,143 pairs posted 42.4 in one column and 40.4 in the other; he submitted the run with the smaller public/private gap. Note that the writeup's labels look swapped against the board (it reports the submitted run as 41.9 public, 41.0 private; the board shows 41.05 public, 41.93 private), so which of 42.4 and 40.4 was private is uncertain. Name post-correction with an 18k-entry fuzzy matcher and word-level dictionary pairs gave nothing.

**Assessment.** The cleanest data-only result in the competition: one unmodified model, 0.96 behind a team running 11 XL models. The Breaker/Fixer pattern, constrain the LLM to cut and label a text that already exists, transfers to any alignment job and is far safer than asking it to generate. Against 1st, he read text layers where DataTech read page images, and he did not ensemble; his own closing note is that the next point was in more external data, not the model.

#### Published outside the writeup: cleaning code, data and a single-model notebook

KE WU published the [text-normalisation code](https://www.kaggle.com/datasets/wukeneth/text-normalization) and a [training dataset](https://www.kaggle.com/datasets/wukeneth/akkadian-v9-experi-dataset) (metadata says 96,849 train and 968 eval rows, matching neither of the writeup's run sizes of about 90.5k and 100.1k), both CC0, plus the [inference notebook](https://www.kaggle.com/code/wukeneth/submission-word-dict). The notebook is a single ByT5-large with no MBR: batch 16 sorted by length, 4 beams, maximum length 768, **repetition penalty 1.2**. In [the comments](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684345) he says the segmentation LLM was commercial ("such as gpt-5.4"), that GLM-OCR and Qwen-VL were tried and lost, and that the step from 39+ to 40+ came from adding sources he found himself, one example being *Women of Assur and Kanesh*.

The gap handler shows how much care the source side needed. It protects single `x` signs inside sign groups before turning runs of them into a large-gap token (CC0):

```python
    def protect_x(m):
        return m.group(0).replace('x', '___X___')

    for _ in range(3):
        text = re.sub(r'([a-zA-ZšŠṣṢṭṬḫḪ0-9]-x|x-[a-zA-ZšŠṣṢṭṬḫḪ0-9]|x-x)', protect_x, text)
        text = re.sub(r'(___X___-x|x-___X___)', protect_x, text)

    text = re.sub(r'(x[\s-]*){2,}', ' <big_gap> ', text)
    text = re.sub(r'\bx\b', ' <gap> ', text)
    text = text.replace('___X___', '<gap>')
```

An `x` is an unreadable sign. Joined to a readable sign by a hyphen (`ma-x`) it marks one missing sign inside a word, so the loop hides it behind a placeholder, repeating three times to handle chains. What is left unprotected and repeated becomes `<big_gap>`, an isolated `x` becomes `<gap>`, and the placeholders are restored as `<gap>`. **Assessment:** this distinction is invisible to a generic cleaner and it decides what the model is allowed to translate around.

### 3rd: darraghdog and conjuring92, a synthetic curriculum and an LLM judge (41.5091)

![The 3rd-place curriculum: Claude-written drills for continued pre-training, scholarly pairs for fine-tuning, and a Qwen3-8B judge picking between ByT5-Large and ByT5-XL](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-10.webp)

**What.** They asked what a model must know about Old Assyrian before it sees scholarly translations, and had **Claude 4.5 Sonnet** write it. **Vocabulary drills**: ~1k lemmas from the CAD and eSAD dictionaries, ~3k lemma-sense pairs, 32 synthetic sentences each, ~90k examples. **Polysemy mixes**: up to 4 examples of different senses of one lemma concatenated into one pair, ~60k. **Grammar drills**: ~500 rules extracted from Kouwenberg's 2017 grammar, each applied to seed sentences from real tablets with a minimal edit (tense, person, mood, clause), ~50k. **Slot-fill templates**: 600+ templates such as "{PN1} owes {AMT} of refined silver to {PN2}" filled from the onomasticon, ~150k. Plus name-versus-word contrastive pairs for ~60 ambiguous forms, weight-conversion drills and synthetic tablets. See [synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation).

Real data: train.csv plus the sentence file, deduplicated to ~2,700 tablets and split by Gemini 3 Pro with chain of thought (~17k pairs, judged 85% high quality); Kültepe PDFs rendered at **576 DPI** and sent in 10-page overlapping chunks to Gemini 3 Pro (3.3k tablets, ~36k pairs, after 24+ prompt iterations; without an explicit "include ALL lines", Gemini skipped damaged tablets and lost ~30% of pairs); ~20k pairs from OCR text; ~35k Gemini translations of untranslated texts, where switching from 80 random few-shots to the 8 nearest by NV-Embed raised the self-judged high-quality rate from 61% to 82%.

**How.** Continued seq2seq pre-training on all drills plus real pairs (batch 128, 3 epochs, 18k steps, a 3.6k-step warmup then constant rate, gradient clipping at 0.3, adversarial weight perturbation), then fine-tuning on scholarly pairs plus 27.7k pseudo-labels and 5k carried-over drills, with EMA, label smoothing and name swaps; beam 8. The CPT checkpoint was chosen at **step 14k by an LLM reading the translations**: steps 0 to 6k fixed almost everything, 6k to 14k refined rare vocabulary, and from 14k to 18k as many sentences degraded as improved, with rare names drifting to frequent neighbours. A fine-tuned **Qwen3-8B pairwise reward model** picked the better of ByT5-Large and ByT5-XL per sentence.

**Why it worked here.** Scholar translations are few and formulaic, so a model trained only on them memorises formulas. Drills teach vocabulary, sense and morphology from thousands of variations, and the scarce real pairs then only teach style. A pairwise judge is an easier task than translation, which is why an 8B model can referee two specialists.

**What it bought.** ByT5-Large, private: 40.3 with no CPT; 40.4 with CPT alone (drills teach nothing about style); **41.0 with CPT then fine-tuning (+0.7)**; 41.4 with carry-over drills and upsampled competition tablets; pseudo-labels moved public (40.8 to 41.2) but not private; name swaps cost 0.2 private. The writeup reports no score for the reward model alone; the final 41.51 is 0.1 above their best single-model row.

**Assessment.** The curriculum is the most transferable idea in the competition, and the authors say so: it is how you would teach any model a new language or post-cutoff facts. Here it was worth about +1.1 private (40.3 to 41.4), comparable to what 5th got from plain span-corruption pre-training on untranslated text (+3.5 from a much weaker start), so the drills are not obviously better than cheap CPT, just more controllable. The LLM-chosen checkpoint is clever and fragile. The judge is expensive for a 0.1 that the writeup does not isolate; MBR would likely have done as well.

#### Published outside the writeup: a repo, a wiki, datasets and two blog posts

This is the richest public record after 9th place: a [reproduction repo](https://github.com/darraghdog/deep_past_challenge_3rd_place) with a [wiki](https://darraghdog.github.io/deep_past_challenge_3rd_place/) generated from its notes, the [inference notebook](https://www.kaggle.com/code/conjuring92/dpc-a08-inference-rm), the [checkpoints](https://www.kaggle.com/models/conjuring92/dpc_byt5_xl), the [extracted data](https://www.kaggle.com/datasets/darraghdog/akkadian-3rd-place-training-data) and [pretraining mixes](https://www.kaggle.com/datasets/conjuring92/dpc-mix-pretrain-a05), and Darragh's posts on [how he worked](https://darragh.bearblog.dev/i-stopped-coding-for-11-weeks-and-still-placed-3rd-on-kaggle/) and on [the repo-as-wiki afterwards](https://darragh.bearblog.dev/i-got-it-wrong-the-agent-needs-a-brain/). The repo has no licence file, so its mechanisms appear here as descriptions only.

**Training configs** from the repo, all on an 8x H100 node with BF16, maximum length 1024, gradient clipping 0.3 and betas 0.9 and 0.98:

| Run | Epochs | Learning rate | Adversarial weights (AWP) | EMA | Name swap |
| --- | --- | --- | --- | --- | --- |
| Continued pre-training, ByT5-large | 3 | 6e-5 | yes | no | 0 |
| Continued pre-training, ByT5-XL | 3 | 5e-5 | no | no | 0 |
| Fine-tune large, from step 14k | 4 | 6e-5 | yes | 0.9992 | 0.3 |
| Fine-tune XL, from step 8k | 3 | 4e-5 | no | 0.9995 | 0.3 |

The judge is Qwen3-8B with a rank-32 LoRA over three classes (A, B, equal), 3 epochs, EMA 0.998. A results comment in its config records accuracy of 0.71 in one run and 0.80 in another, with per-class figures from 0.46 to 0.84. So the referee is wrong often, which explains the guard in the inference notebook (Apache 2.0 by Kaggle's default):

```python
    b_threshold = cfg.b_threshold
    df["pick"] = np.where(df["prob_B"] >= b_threshold, "B", "A")
    df["translation"] = np.where(df["pick"] == "B", df["translation_b"], df["translation_a"])
```

Model A (ByT5-large) is the default and model B (ByT5-XL) wins only when the judge gives it at least 0.65 probability; a tie or a hesitation keeps A. Each model runs 8-beam search once, with no real MBR, and the weight-soup model has a config whose launch is commented out. **Assessment:** this is a gated fallback, not a ranker. It can only move a sentence when the judge is confident, which bounds the damage of a weak judge and also bounds the gain, consistent with the 0.1 we could attribute to it.

**The name swap**, in pseudocode: with probability p, find onomasticon names in the source, skip ambiguous tokens, pick a replacement among names with a single spelling, replace it in source and target, and keep the change only if the target side matched. The writeup says it cost 0.2 private, yet the final configs still set it to 0.3.

**How it was built.** Darragh says he wrote no code: Claude Code did, while he handled quality checks and decisions. His post reports 10,593 user messages, 266,631 agent messages, 30,636 tool calls across 332 sessions, 16 custom skills and a `CLAUDE.md` of 681 lines, and he notes these totals include other projects. One skill had Gemini Pro blind-judge samples from each new data source, which is the same model-as-auditor idea as DataTech's out-of-fold check. He found Gemini stronger than Claude on Old Assyrian review. Raja adds in the [thread](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425) that a long warmup with tight clipping and AWP absorbed the initial gradient shock better than a short warmup with almost none.

### 4th: Wisdom and Vitaly, page images by hand and a mixed candidate pool (40.8899)

![4th place: Gemini read 15 to 20 page images at a time into 14.5k pairs, and 10 candidates from four models went through chrF++ MBR](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-11.webp)

**What.** They checked that all of train.csv lived inside the host's PDFs and discarded it the day the PDFs appeared. Barjamovic's *Historical Geography of Anatolia* was first processed with Tesseract and PyMuPDF, which cost two weeks of fixing superscripts, quotes and hallucinations in one book; they then switched to **Gemini 3.1 Flash in the AI Studio web UI** (no API), 15 to 20 page images per request, returning JSON pairs with superscripts in braces and subscripts marked. Turkish and German editions (AKT 1 to 4, 7, 9, 10, Hecker) went through Google Sheets' `=GOOGLETRANSLATE()` formula. Sentences were split by heuristics (punctuation, ~34 words, paragraph breaks) and unsure splits were corrected with Gemini: **14.5k training pairs plus 392 validation** (AKT 6d held out). Every transliteration style was mapped to one form at character and word level (for example GUŠKIN to KÙ.GI), on test too.

**How.** mT5-Large, ByT5-Large, ByT5-XL in bf16 (Large validated slightly better than XL) and a ByT5-Large at dropout 0.2, with length penalty 1.7 at evaluation and inference. Within each model, **weight averaging** of top checkpoints (for example 50/50 of two) beat any single checkpoint on their eval score. At inference, 10 candidates (mT5-L 3, ByT5-XL 1, ByT5-L 3, ByT5-L dropout 3; beams 5 to 6) went to **chrF++ MBR**: each candidate's mean chrF++ against every other, highest wins. Post-processing was limited to Unicode fractions.

**Why it worked here.** The web UI cost nothing per call, and a 15-page batch lets the model see a transliteration and its translation on facing pages. Mixing a subword model with byte-level ones gives MBR candidates whose errors differ, which is when consensus helps most; the dropout variant adds a third error profile at no extra data cost.

**What it bought.** Up 4 places, from 8th public to 4th private (39.97 to 40.89, +0.92), which fits a team that refused to tune post-processing on the board (their LB-tuned rules "tanked" public). No per-component ablation is reported. Capitalising names from the lexicon failed ("a-na" is both a name and a preposition), as did re-splitting to match the host's sentence file. A 9,237-chunk pseudo-labelled set was built on the last day and never trained.

**Assessment.** The least-engineered extraction in the top 5, by hand in a chat UI, and it finished 1.0 behind 2nd with only 14.5k pairs, less than half of 1st's OCR set alone (34,146). That is the strongest evidence here that pair quality beats pair count. The weight averaging and dropout variant are cheap and transferable; the hand pipeline does not scale past a few books.

#### Published outside the writeup: a repo with data and notebooks

Wisdom (Anaphase21) posted [training and inference notebooks with the CSVs](https://github.com/Anaphase21/Deep-Past-Challenge-2026); Vitaly's [model datasets](https://www.kaggle.com/datasets/vitalykudelya/dpc26-models-2) are public. There is no licence, so nothing is copied. The files fill several gaps:

- The training run is mT5-large for 45 epochs, batch 5 with 6 accumulation steps, learning rate 1.2e-4 cosine, warmup 800, FP16 off.
- The CSVs count 14,532 training rows, plus a 198-row and a 193-row split that together make the writeup's 392 (one row overlaps). A further file folds the 193 "test" rows back into training, and the folder name says one model was trained that way.
- The XL model that the code labels `mt5_xl_bf16` is in fact ByT5-XL (its `config.json` says so), with dropout 0.2. The writeup is right and the label is wrong.
- The source prefix in code is "translate Old Assyrian transliteration to English", slightly longer than the writeup's.

The model folder names also record a local weight-averaging ladder, in their own metric units, which the writeup only summarised:

| Checkpoint folder | Local score |
| --- | --- |
| Single ByT5-large checkpoint | 52.45 |
| Weight average of two large checkpoints, 0.5 and 0.5 | 53.64 |
| Same, with older and newer data mixed | 53.93 |
| Newest data, mixed | 54.04 |

**Assessment.** The first step, +1.2 from averaging two checkpoints, is by far the largest, and these are folder-name scores on a local split that does not match the board, so read them as ordering only.

### 5th: ebi & okumura, an engineered extractor and a measured ladder (40.8077)

![Two ablation ladders: 5th place climbed from 35.4 to 40.8 mostly through pre-training and synthetic data, and 20th from 31.1 to 38.9](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-8.webp)

**What.** A four-phase VLM extractor: **Qwen3.5-Plus (397B)** detects excavation numbers on page images; those are linked to the host's transliteration and translation files by alias matching ("Kt n/k 594" against "Kt. n/k 594", museum numbers); extraction then runs with layout-specific prompts (side by side or sequential), stitching multi-page tablets, fixing misordered pages and re-prompting failures; finally **Gemini 3.1 Flash Lite** translates Turkish and German with Levenshtein-retrieved few-shots. Output: **~20,251 pairs** from 20 volumes, about **USD 15** of API calls through OpenRouter. A length-ratio window of 0.3 to 4.0 filters failures. External: the EvaCun/ORACC corpus, 45k pairs.

**How.** One ByT5-XL in three stages: T5 span-corruption pre-training on untranslated transliterations, fine-tune on EvaCun, fine-tune on PDF pairs; then pseudo-labels plus **back-translation** of 10,000 English sentences written by Qwen3.5-27B through a reverse English-to-Akkadian model; then PDF pairs with **tablet context**, up to two previous lines in `[context]` tags. Four folds were **weight-averaged into one model**, run in CTranslate2 (~5x faster than Hugging Face; int8 costs about 0.1). They patched CTranslate2's tensor-parallel bug to fit ByT5-XXL on two T4s but had no time to train it.

**Why it worked here.** Linking each tablet to its catalogue entry before extraction means the transliteration comes from the host's clean file and only the translation is read off the page, so OCR errors never touch the source side. Span corruption on untranslated text teaches the encoder Old Assyrian surface forms for free, which is the cheapest possible pre-training.

**What it bought.** The cleanest ladder in the competition (private): PDF data only 35.4; + CPT 38.9 (**+3.5**); + EvaCun 39.7 (+0.8); + tablet context 39.8 (+0.1); + synthetic 40.7 (+0.9); + 4-fold weight average 40.8 (+0.1). Scaling back-translation from 10k to 100k gave -0.1 public, +0.3 private. Token-level validation loss tracked the board, so it was their offline metric.

**Assessment.** The engineering benchmark of the top 10: an auditable, cheap extractor and one model with every gain measured. Pre-training carries most of it, and the size of that step says their PDF-only baseline was data-starved, not that CPT is worth 3.5 everywhere (3rd measured +0.1 for CPT alone on a stronger base). An LGBM reranker gained +0.2 on CV and nothing on the board, a fine-tuned LLM reranker nothing anywhere, and per-step logit averaging stopped helping once models reached about 37. Against 1st, one averaged model finished 2.1 behind an 11-model MBR pool built on similar page-image data.

#### Published outside the writeup: the whole code package

Not linked in the writeup text, but public under CC0: a [code package](https://www.kaggle.com/datasets/ebinan92/akkadian-v2-pkg) holding extraction, preprocessing, augmentation, pre-training, training, rerankers and inference as a wheel, the [20,251 extracted pairs](https://www.kaggle.com/datasets/yukiokumura1/deep-past-challenge-pdf-derived-parallel-corpus), the [final models](https://www.kaggle.com/datasets/yukiokumura1/byt5-xl-final-ft), and even the [ablation checkpoints](https://www.kaggle.com/datasets/yukiokumura1/ablation-byt5-xl-baseline), so the ladder above can be re-measured by anyone. The [inference notebook](https://www.kaggle.com/code/ebinan92/5th-solution) is public too.

Code defaults (actual run flags may differ): span-corruption noise density 0.15, mean span 20 bytes, 40 epochs at 1e-4, selected on evaluation loss; fine-tuning 30 epochs at 1e-4 with warmup 0.1 and training length 2048. The context mechanism behind the +0.1 row is short:

```python
    prefixes: list[str] = []
    for i in range(len(inputs)):
        ctx_parts: list[str] = []
        for j in range(1, num_prev + 1):
            prev_idx = i - j
            if prev_idx < 0 or group_keys[prev_idx] != group_keys[i]:
                break
            ctx_parts.append(inputs[prev_idx])
        if ctx_parts:
            ctx_parts.reverse()  # oldest first
        prefixes.append(build_context_prefix(ctx_parts, max_bytes))
```

For each row it walks backwards up to `num_prev` rows, stops at the first row from a different tablet (the `group_keys` check), restores reading order, and wraps the lines in `[context]` tags, trimming the oldest first when over the byte budget. At inference the notebook sets 2 previous lines and 1024 bytes, 8 beams keeping the first, length penalty 1.3, float32 with CTranslate2 tensor parallelism over both T4s, and caps new tokens at 1.7 times the input length. Unlike 6th, this context is causal and fixed: only earlier lines, never random ones.

Two places where code and writeup differ: the extraction scripts default to `gpt-5.4-mini` for translating Turkish and German, not the Gemini 3.1 Flash Lite the writeup names (a command-line override may have been used), and they sample each page several times and pick a chrF++ consensus, a detail the writeup omits. **Assessment:** that consensus-over-samples step is MBR applied to data extraction, and it is probably part of why a USD 15 extraction was clean enough to finish 5th.

### 6th: M & J & M, dynamic context sampling and 15 models (40.7360)

![Dynamic context sampling: each training example draws a random number of neighbouring sentences, sometimes from elsewhere in the document](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-12.webp)

**What.** PDFs were triaged into three types, each with its own path: **image** (an OCR layer with visible artifacts), **text** (a clean PyMuPDF layer with fixable per-book character rules) and **broken text** (treated as image). For image types, a tuned, parallelised **GLM-OCR** pass, regex headings, an LLM on heading plus image, then a **second image-and-text pass** for fine-grained correction. For every train.csv document they scraped per-word definitions from oare.byu.edu, giving a dictionary for most training words; an LLM used it to split documents into sentence pairs and to pseudo-label untranslated texts with per-word glosses in the prompt. A long cleaning rule set covered both sides.

**How.** The signature trick is **dynamic context sampling**: for each training example the number of context sentences K follows a Zipf draw up to 10, the split between left and right is random, and 20% of the time the context comes from elsewhere in the same document; the prompt says "translate TARGET only, use CONTEXT only as reference", at training and inference. Regularisers: R-Drop (alpha 0.8), PGD adversarial embedding noise (3 steps, epsilon 0.5), EMA. Inference: 15 models (large, XL and base on four data versions, cleaning variants, a name-augmented model, five folds of the best base), 4 beams times 4 outputs each, **MBR without sampling**, 208 minutes on two T4s.

**Why it worked here.** LLM-split sentence pairs are sometimes off by a clause. If the model always sees some neighbouring text, a misplaced clause is still in view; randomising the amount means no context length is baked in, which matters because test sentence boundaries were unknown.

**What it bought.** Their data ladder (ByT5-large, private): cleaned train.csv only 34.3; + Turkish-to-English 37.0 (+2.7); + quality publications 38.9 (+1.9); + 5-epoch pre-training on all publications 39.5 (+0.6); ByT5-**base** trained on everything formally 39.9; the 15-model ensemble **40.7** (+0.8). Notably XL on data v3 scored 38.3 private against large's 38.9. The writeup gives no isolated number for context sampling.

**Assessment.** Data carries 5.6 of their 6.4 points; the ensemble the rest. Context sampling is the most reusable trick for any pipeline trained on automatically aligned pairs, but it is unmeasured here, so its weight is a judgement call. Weight averaging was worse than single models for them (it helped 4th and 5th), and sampling inside MBR hurt, against 1st, who sampled at three temperatures; the difference is likely 1st's 11 XL models making a large pool robust to a few noisy samples. XL scoring below large on the same v3 data (38.3 against 38.9) is the opposite of 7th's size ladder and suggests XL overfit their noisier mix.

#### Published outside the writeup: code, data, logs and the 15 inference notebooks

The author's [28 GB dataset](https://www.kaggle.com/datasets/wscmisx/dpc-allmodels-datas-codes) (Apache 2.0) has the cleaning notebooks, per-model training notebooks, training logs and weights; the [cleaning functions](https://www.kaggle.com/code/wscmisx/dpc-clean-function) and the [15-model MBR notebook](https://www.kaggle.com/code/wscmisx/final-dpc-ensemble-mbr-infer) are public notebooks. The ByT5-base run: 5 epochs, learning rate 2e-4 times the square root of 2, 300 warmup steps, DeepSpeed ZeRO-2, EMA 0.999 from step 250, R-Drop alpha 0.8, PGD 3 steps with epsilon 0.5 on the embeddings, Zipf context up to 10 with random-context probability 0.20, and 73,857 training examples. The MBR selector (Apache 2.0):

```python
        unique_candidates = list(set([c for c in candidates if c]))
        ...
        for hyp in unique_candidates:
            total_score = 0.0
            for ref in unique_candidates:
                if hyp != ref:
                    total_score += sentence_level_score(hyp, ref)
            expected_score = total_score / max(1, n_unique - 1)
            if expected_score > best_score:
                best_score = expected_score
                best_candidate = hyp
```

`sentence_level_score` is the square root of sentence BLEU times sentence chrF++, so the utility matches the competition metric. The `set()` call is the detail the writeup does not mention: it collapses duplicates, so a translation produced by 12 of the 15 models counts once, the same as a stray one. Standard sample-based MBR keeps duplicates, because frequency is the probability estimate. **Assessment:** this selects the most central of the distinct outputs and discards a free popularity signal. Keeping duplicates is a one-line experiment none of the public material reports.

Their training log also shows EMA weights slightly **below** the raw ones offline (47.63 against 47.98 on the local score), while the writeup lists EMA among the gains without an ablation. The local scores sit near 48 while the board sat near 39, the usual optimism of a train-derived hold-out here.

### 7th: Yurnero, size matters (40.4372)

![Yurnero's data grew about 4 times to 36k samples, half of them pseudo-labels, and model size ordered small, base, large, XL](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-13.webp)

**What.** A self-described "short note" with no numbers beyond data sizes. After many hours of manual sentence alignment in a spreadsheet with little gain ("but I can read and understand Akkadian quite well by now"), Yurnero grew the training set about 4 times to **~36k samples**: ~6k from translating the Turkish AKT volumes to English, ~6k from 19 other PDFs (Innaya, Barjamovic 2011, Stratford 2010 and 16 more), and ~18k from deduplicating the untranslated texts against everything else, splitting them into ~30-word strings and **pseudo-labelling** them.

**How.** One ByT5-XL, 3 epochs, with experiments run on ByT5-large for speed. Causal LLM fine-tunes (Mistral, Qwen) were worse than ByT5 "but decent enough for a gold zone"; other T5 variants were much worse; T5-Gemma was released too late to try.

**Why it worked here.** Pseudo-labels from a good model are noisy but stylistically consistent, and at ~18k they doubled the data in the test's register. The 30-word chunks work because Old Assyrian sentences mostly end in a verb and start at anchors such as um-ma, šu-ma, ma-na, KIŠIB and IGI, which also makes alignment easy for a human who knows the language.

**What it bought.** The cleanest qualitative size result in the competition: ByT5-small far below base, base far below large, large slightly below or equal to XL. 40.27 public (6th) to 40.44 private (7th), a stable board, which fits a pipeline with no post-processing and no ensemble. The writeup reports no ablation for each data source.

**Assessment.** The minimal recipe, and it finished 7th: external PDFs, translated foreign editions, pseudo-labels, one XL model. That makes it the baseline every other top-10 method should be measured against: the gap from 7th to 1st (2.46 private) is what LLM page-image extraction, model-audited data and an 11-model MBR were worth together. His remark that LLM translators were "gold-zone decent" also corroborates 24th's Qwen route. The weak point is transparency: without per-source numbers, the pseudo-label half's contribution is a guess, and 20th's ablation (+4.0 from Gemini pseudo-labels) is the nearest evidence.

### 8th: Hrithik Reddy, open weights and a one-epoch polish (40.2797)

![Hrithik Reddy's two stages: 350k noisy pairs for 3 epochs, then 65k curated pairs for exactly one epoch, with three pages read at once](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-14.webp)

**What.** In his first Kaggle competition, a **100% open-weight stack**, replicable on one A100 or two RTX 6000s. Publications were first normalised to English with Mistral 14B, later redone with **GPT-OSS-120B** (fp4) and better few-shots, giving ~350k noisy pairs (dictionary entries, fragments). For PDFs with regular layout, **GLM-OCR** then a (previous, current, next) page window into GPT-OSS-120B, because at least 40% of translations spill onto the next page. For columnar PDFs, OCR merged the columns, so a VLM read them: **GLM-4.7V-Flash** for throughput (Qwen3.5-VL 35B was better by eye but slower, and when he got it fast under vLLM, its data scored worse on the board).

**How.** ByT5-XL (NLLB and mT5 were 1 to 1.5 points worse). Stage 1: ~350k noisy pairs, 3 epochs, global batch 128 in bf16. Stage 2: **~65k curated pairs for exactly one epoch in fp32**; more epochs caused collapse and board drops.

**Why it worked here.** The noisy stage teaches vocabulary and names from dictionary entries and fragments; one short clean pass then sets the output style without time to overfit 65k pairs. The three-page window exists because a translation that starts on one page and ends on the next is otherwise cut in half, and text OCR of the PDFs into his publication pipeline had measurably lowered the board.

**What it bought.** He calls the two stages "the biggest single contributor" and what pushed him past 40, but gives no score for one-stage training. 40.35 public (5th) to 40.28 private (8th).

**Assessment.** Proof that the frontier APIs were not required: open models finished 0.6 behind 4th and 2.6 behind 1st with no commercial calls. The two-stage noisy-then-clean schedule is the same idea as 3rd's CPT and 5th's span corruption, and the one-epoch limit is a practical rule for small clean sets. His failure list is the most useful in the competition: dictionary and RAG pseudo-labelling with open models, name and commodity augmentation, automated and manual alignment, LLM post-processing, and four RL methods (DPO, minimum risk training, PPO, GRPO) all failed; and his 500-pair CV scored 42 to 43.5 for all 40+ models, uncorrelated with the board, which is why his selection was board-driven and carries the usual risk.

#### Published outside the writeup: the source repo

The [rank 8 repository](https://github.com/Hrithik2212/Kaggle-DPC-NMT-Akkadin2English-Rank8) has the extraction, training, DPO and minimum-risk scripts but no licence, so only descriptions follow. Extraction used GLM-OCR, gpt-oss-120b through a local server (temperature 0.7, medium reasoning), Mistral's 14B model for the first pass and a Qwen 35B vision model for columnar pages (the script's default is Qwen3.5-35B where the writeup names GLM-4.7V-Flash). Stage 1 in the script is 5 epochs (writeup: 3) with adafactor at 5e-5; stage 2 is fp32 at 2e-5 for 1 epoch, matching the writeup. A script also averages every checkpoint of a run, and evaluation loads that average with greedy decoding and repetition penalty 1.4; whether the final submission did so is not stated.

The reinforcement scripts explain the failures. Minimum risk training draws 12 samples (temperature 1.2), uses **sentence BLEU only** as the reward (the geometric mean is computed but not used), subtracts the per-input minimum, weights with a softmax of 0.3 times log probability, and trains ByT5-large. DPO used about 700 pairs. **Assessment:** "RL failed" here means these settings failed: a BLEU-only reward on short sentences is very sparse, and 700 preference pairs is tiny. It does not show that a chrF++-weighted objective on more data would fail.

### 9th: Eleftheria 14, thirty cleaning passes and source-grounded MBR (40.1770)

![Gap augmentation, illustrative: an aligned span is deleted on both sides and replaced by matching gap tokens](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-15.webp)

**What.** ~95k pairs from ~950 publications via the **Gemini batch API** (a JSON schema keeping the original-language translation plus an English version and a completeness flag; Gemini Vision for scans without a text layer), ~163k real pairs in all with AKT volumes, OARE sentences and a Neo-Assyrian corpus. Then **30+ cleaning passes**: Claude Opus judges a sample, the systematic error class gets a programmatic fix plus an **invariant test**, everything reruns. Gemini also made ~124k **gap-augmented** pairs: with a per-pair glossary of known alignments (KÙ.BABBAR = silver), it deletes an aligned span from both sides and inserts matching `<gap>` tokens (equal counts, no adjacent gaps). An entity-swap set (~40k used) swapped names, commodities and numbers.

**How.** Four deliberately different **ByT5-base models in FP32** (BF16 "blurs" š and s): A, a soup of three checkpoints; B, two-stage with a gap fine-tune; C, joint gap training at a higher rate with the encoder frozen after epoch 5; D, an 80/20 real-to-augmented mix. Each trained 6 to 10 hours on a DGX Spark. Inference: a **translation memory** returns gold for the ~5% of test sources that exactly match train; 12 beams, top 4 per model; then **source-grounded MBR**, utility = α chrF consensus + β lexicon coverage + γ SG, base weights 0.35, 0.10 and 0.55, where SG checks that the source's numbers, Sumerograms, divine names and gaps appear in the candidate.

![Checkpoints versus models: one model's checkpoints fell from 39.6 public to 38.4 private, while four diverse models rose from 39.2 to 40.1](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-16.webp)

**Why it worked here.** An LLM extractor fails in classes (a dropped break, a changed number, a truncated line), so fixing a class once with a test fixes thousands of pairs. Gap augmentation teaches that missing clay stays missing in English, which the metric rewards. SG-MBR breaks ties with facts the source can verify, not just popularity among candidates.

**What it bought.** "Diverse training runs generalise; diverse checkpoints of the same run don't." Model B's three-checkpoint MBR scored 39.6 public, 38.4 private; the four-model SG-MBR scored 39.2 public, **40.1 private**. The writeup's +2.58 is measured from model A alone (37.6 private); against the best single-model result (38.4) the gain is +1.7. CV was useless here too: hold-out chrF rose 4 points with no board gain.

**Assessment.** The best-documented writeup in the competition and the most transferable engineering: LLM-judged error classes with invariant tests is how a data pipeline should be maintained anywhere. SG-MBR is an inexpensive way to put domain knowledge into selection and is the clearest improvement on plain MBR among the top 10. The limit is model size: four base models, while every team above had a large or XL model in its final submission, which probably explains most of the 2.7 to 1st.

#### Published outside the writeup: a full Apache-2.0 repo

Eleftheria 14's [repository](https://github.com/Eleftheria14/Deep_Past_Gold_Solution) is the most complete artefact of the competition: extraction, cleaning, augmentation, training, lookups, 91 invariant tests, a [model card](https://github.com/Eleftheria14/Deep_Past_Gold_Solution/blob/main/MODEL_CARD.md), the [training pairs](https://www.kaggle.com/datasets/eleftheria14/akkadian-english-translation-pairs), the [four checkpoints](https://www.kaggle.com/models/eleftheria14/source-grounded-ensemble-v1) and the [submission notebook](https://www.kaggle.com/code/eleftheria14/4-model-source-grounded-mbr-chrf-35-10-55). Compute: a DGX Spark and an H100, about 30 GPU hours in total, and about 3 hours of T4 inference for 4,000 sentences. Its score table is the closest thing to an ensemble ablation anyone published:

| Submission | Public | Private |
| --- | --- | --- |
| Model A alone (average of epochs 3, 5, 6) | 37.7 | 37.6 |
| Model B alone (gap training) | 38.9 | 37.3 |
| Model C, 3 checkpoints, chrF MBR | 39.0 | 37.9 |
| Model B, 3 checkpoints, chrF MBR | 39.6 | 38.4 |
| B and D, chrF MBR | 39.4 to 39.8 | 38.4 to 38.6 |
| A, B, C and D, source-grounded MBR | 39.2 | 40.18 |

![Public against private score for each 9th place submission: only the four distinct models jump upward on private](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-22.webp)

The jump arrives only with the fourth distinct model **and** the grounded selector together; the table cannot separate the two, which the writeup's framing tends to blur. Also note model B: better than A on public, worse on private.

The other measured results from the [solution write-up](https://github.com/Eleftheria14/Deep_Past_Gold_Solution/blob/main/docs/solution_writeup.md): ByT5-large did not beat base (one run), and sampling-based MBR gained 2.95 on 200 local samples while losing 2.7 on the board. The model card also claims FP16 or BF16 training cost 12+ points, without a run table.

One cleaning repair is worth reading, because it fixes OCR's habit of dropping diacritics without a dictionary (Apache 2.0, [source](https://github.com/Eleftheria14/Deep_Past_Gold_Solution/blob/main/cleaning/repairs/source_ocr.py#L67-L93)):

```python
    for tok, count in token_freq.items():
        if count > min_rare or tok.isupper() or '<' in tok:
            continue
        for i, ch in enumerate(tok):
            if ch == 's':
                candidate = tok[:i] + 'š' + tok[i+1:]
                cf = token_freq.get(candidate, 0)
                if cf >= min_common and cf / max(count, 1) >= min_ratio:
                    replacements[tok] = candidate
                    break
```

Only rare tokens are candidates (`count > min_rare` skips the rest; all-caps Sumerograms and tags are exempt). For each `s`, try `š` and accept it if that spelling is both common and many times more frequent than the rare one; the same loop then runs for `t` to `ṭ`. The corpus acts as its own spelling dictionary. **Assessment:** cheap, transferable to any OCR'd text, and risky exactly where a rare word is real.

The selector's weights are not fixed, despite the writeup saying none were hand-tuned:

```python
        alpha = base_alpha + (1.0 - verifiable) * 0.30
        gamma = base_gamma + verifiable * 0.20
        rare_shift = min(rare_fraction, 0.5) * 0.50
        alpha -= rare_shift
        gamma += rare_shift
        total = alpha + beta + gamma
        alpha /= total
```

When the source has few checkable facts (`verifiable` near 0) consensus gains weight; when it has many numbers, names and Sumerograms, or many rare words, the source-grounding term gains it. All these constants are hand-set.

Three things in the code differ from the writeup. The GitHub notebook takes 2 beam and 2 **dropout-on** candidates per model (`model.train()` during generation), while the latest Kaggle-hosted version takes 4 beams and 2 dropout; the writeup lists only beams. Inference loads the FP32-trained weights as `float16`. And the data counts differ slightly between the writeup, model card and provenance file. Dropout-on decoding is a zero-training way to get extra candidates that sit near the model's mode, the opposite trade from high-temperature sampling.

### 10th: Kelvin, three stages and a third model family (39.9717)

![Kelvin's three models and their MBR ensemble: 38.5 public and 39.9 private, above every single model](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-17.webp)

**What.** External data from host grammar references and Kültepe tablet PDFs; **GLM-OCR (0.9B)** per page; then the **Gemini, GPT and Claude APIs** for sentence alignment, OCR noise removal and normalisation, with the same cleaning applied to the untranslated corpus before pseudo-labelling. One held-out fold was kept out of every stage for validation.

**How.** Three stages per model. (1) **Continued pre-training** for 3 epochs on document-level Akkadian text, official plus cleaned external. (2) Sentence-level supervised fine-tuning; CPT then SFT "consistently outperformed direct fine-tuning." (3) The best single model pseudo-labels `published_texts` at sentence level, and all three models retrain on the union. The three are ByT5-Large (37.4 public, 39.3 private), ByT5-XL (37.6, 39.2) and **MADLAD-400-3B-MT** (37.3, 38.9), combined by MBR.

**Why it worked here.** Pre-training on whole documents lets the model see full tablets before learning to cut them into sentences. MADLAD is a different family with a different tokenizer and training corpus, so its errors decorrelate from ByT5's, and MBR rewards that diversity even when the added model is the weakest single.

**What it bought.** The ensemble scored 38.5 public and **39.9 private**, +0.6 private over the best single (ByT5-Large 39.3) and +0.9 public. It is also the joint-biggest climb in the top 20, from 19th public to 10th private. The writeup reports no CPT ablation and no compute budget.

**Assessment.** A textbook pipeline (CPT, SFT, pseudo-label, ensemble) that lands where textbook pipelines land: 2.9 behind 1st. The two transferable points are that the weakest single model (MADLAD) is worth adding for diversity, which matches 9th's finding, and that CPT on document-level text helped him while 1st dropped CPT for corpus quality: CPT helps when its corpus has been cleaned, which Kelvin did with three LLM APIs. The large public-to-private climb says his board selection was not overfit, but it also means his public score could not have guided him.

## 8. Every other writeup, by approach

**Ranks 11 to 20.** *11th kwa* pre-trained on multilingual publication pairs and used the metric itself as MBR utility. *12th Ha-ar-pì-im* extracted everything in NotebookLM, added ~11k template pairs and ended with a LoRA. *13th DataBoom* used public Akkadian corpora plus **test-time source repair**, regexes moving corrupted test transliterations toward the training distribution. *14th H&B&Z* made Qwen3-14B the translator, with RL and a **transductive online-learning** loop alternating between LLMs and ByT5 on test pseudo-labels. *15th It's showtime!* extracted ~31k pairs with Kimi K2 and ensembled five ByT5 with three Qwen3 models. *19th vinpro* did denoising pre-training, mixed then gold data, a soup and fuzzy name matching. *20th Karl* shipped one ByT5-base; Gemini-3 Pro pseudo-labels were worth +4.0. 16th, 17th and 18th published no writeup (18th released a repository, covered below).

**ByT5 with extraction and MBR ensembles.** *25th FX-6300*: contextual ByT5-large with a chi-square chunker and closed-model pseudo-labels. *26th No regrets.*: ByT5-base on one RTX 4090, Gemini-3.0 data, data volume as the only reliable lever. *48th Giovanny Rodríguez*: a seven-phase curriculum from dictionary pairs to PDF pairs. *50th Musa Peker*: CPT, two-stage validation and MBR. *51st Aaron Bornstein's team*: task-adaptive pre-training and four ByT5-base under MBR. *60th ikgm*: ~10,700 pairs and cross-family MBR after mBART-50 and NLLB plateaued. *73rd less submissions*: their own ByT5 plus three public models under metric-based MBR. *161st Taimo*: Gemini Vision grew ~1,500 rows to ~36,750 for a 4-fold mT5-large, rising about 220 places. *450th Jeki Wan Taufik #2*: two ByT5 over a mixed-decoding candidate pool. Two forum-only posts match no team: kirito1sasa's "17th" (Optuna-weighted MBR) and guoyihao's "36th" (~80k Hugging Face samples, base plus large).

**Domain pre-training.** *22nd epikt*: CPT on ~1M DeepSeek-augmented pairs, then GRPO with no SFT. *28th nawta*: ByT5-XL CPT on dictionaries with KL-anchored LoRA, finding CV and board inversely correlated. *31st Luke Li*: word-level DAPT on ~510k pairs. *33rd Neural Scribes*: no LLMs, ~69k Akkademia pairs first. *90th xavier fernando*: span-masking pre-training.

**Other routes.** *24th Logistic A* post-trained Qwen2.5 32B and 72B on ~55k Gemini pairs with their autonomous agent Qgentic-AI. *69th kyotoman* hand-curated train.csv from 1,561 to 2,600 records. *105th Meta Learners* ensembled four Helsinki-NLP and four ByT5-base models in under 33 minutes. *106th perpetual motion machine* logged how most data additions lowered a 33.1 baseline. *1879th Amritha Sudheer* fine-tuned NLLB-200 and found `<gap>` silently deleted at decode.

### Public material from outside the top 10

**18th, team JoJoImpact (TaiE64).** No writeup, but a [repository](https://github.com/TaiE64/Kaggle-DeepPast-Akkadian2English) with PDF extraction scripts and notes, and [ByT5-XL weights](https://huggingface.co/TaiE64/OA2Eng-ByT5XL-V4-14000) (3.74B parameters, BF16). Final private 39.1357; the best submission it did not select scored 39.4779 private with 36.9959 public. Notes list continued pre-training for 10 epochs at 1e-3 and label smoothing 0.1; training code is not included and no licence is declared.

**24th, Logistic A.** Their agent, [Qgentic-AI](https://github.com/bogoconic1/Qgentic-AI), is public: a planner with a research subagent, an idea pool stored as one file per idea, an LLM safety judge on every shell command and an LLM watching training logs. The team reports 38.6113 and 6 days of work, two people writing the design while the agent ran experiments, about 55,000 Gemini-extracted pairs and Qwen2.5 32B and 72B with LoRA on 8x B200. The repo holds the general agent only: no competition goals or run logs, no licence, and it was updated after the competition.

**28th, nawta.** The [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684537) is a small ablation study in itself, with [weights on Hugging Face](https://huggingface.co/nawta/expJ00-ft-fold0):

| Setup | Local CV | Public LB |
| --- | --- | --- |
| ByT5-XL starting checkpoint, no fine-tuning | 12.4 | 38.0 |
| 400-step pre-training plus 5-epoch fine-tune | 40.5 | 35.0 |
| 1,600-step pre-training (English included) plus fine-tune | 43.7 | 37.6 |
| Same with transliteration-only corpus | 44.2 | 36.7 |
| KL-anchored LoRA | not reported | 37.1 |
| ByT5-base, heavy fine-tuning | 53.3 | 29.2 |

The starting checkpoint already had public Akkadian pre-training, so "no fine-tuning" is not zero Akkadian. The headline is real all the same: local CV ranked these runs almost backwards, and model size from base to XL was worth 14.4 public points in their setup.

**After the competition.** The host's [challenge page](https://www.deeppast.org/challenge/intro/) repeats the results and announces a sign-recognition sequel from tablet images, and its [thank-you post](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685051) adds no technical analysis. We found no winners' paper. There is, however, a controlled study on the competition corpus: La Rosa, Choi and Siu, [What improves Akkadian machine translation, and what only seems to?](https://aclanthology.org/2026.mrl-1.11.pdf) (MRL 2026), with [code](https://github.com/larosafrancesco289/akkadian-mt). It is not a leaderboard analysis (own hold-outs, scores not comparable), but it runs three seeds where competitors ran one:

| Factor | Result |
| --- | --- |
| Training data 25, 50, 75, 100% (ByT5-base) | 19.03, 27.81, 33.55, 36.46 |
| ByT5-small, base, large | 29.11, 36.46, 38.55 |
| External mix of about 29k pairs, three seeds | +1.11, -1.37, -1.70 |
| Dictionary glosses, ByT5-large, three seeds | -0.96, -0.14, -1.25 |

**Assessment.** It agrees with the board on data and size, and warns that "external data helps" depends entirely on which external data: a 29k-pair mix was noise there, while curated page-image extraction won the competition.

## 9. What did not work

- **RL on seq2seq.** DPO (8th, 9th, 20th), minimum risk training (8th, 11th), PPO and GRPO adapted for seq2seq (8th): optimise a sentence-level reward, usually chrF or the competition metric, directly. For 9th, DPO raised the eval score and lowered the board. Sentence-level rewards from one reference are noisy, and the models were limited by data, not by the training objective. Only 14th gained, and their translator was a Qwen3 LLM with an RL recipe built for decoders. *Assessment:* a dead end for small seq2seq models on small data; spend the effort on data.
- **Sampling inside MBR.** Adding temperature samples to the candidate pool hurt 6th, and 9th measured +2.95 on 200 local samples but **-2.7 on the board**. Samples add diversity but also fluent errors, and with a small pool one confident wrong sample can pull the consensus. 1st sampled at three temperatures and won, with 110 candidates from 11 XL models. *Assessment:* sampling is safe only when the pool is large enough to outvote it; with 4 to 16 candidates, use beams.
- **Checkpoint soups and multi-checkpoint MBR.** Weight averaging was worse than single models for 6th and 15th, and 9th's three-checkpoint MBR scored 39.6 public, 38.4 private, against 40.1 private for four distinct models. Checkpoints of one run share their errors, so averaging or voting across them buys little real diversity and overfits public selection. It did help 4th and 5th as averaging. *Assessment:* fine as a cheap stabiliser; never a substitute for distinct models.
- **Decoder LLM translators.** Fine-tuned Qwen, Llama and Mistral were below ByT5 for 6th, 7th and 8th, and 1st dropped Qwen and translate-gemma. A 14B decoder costs far more of the 9-hour T4 budget than a 3.7B ByT5-XL, and subword tokenizers mangle transliteration. 24th's Qwen2.5 72B route is the counter-example, and it finished outside the top 20. *Assessment:* the LLM earned its keep upstream, as data engineer or judge, not as the translator.
- **Raw-text pre-training without cleaning.** 9th's domain-adaptive pre-training on ~820k raw Akkadian lines improved the encoder (61% name copying on novel names against 29%) but caused repetition loops, 34.6 against 38.5. 1st dropped CPT because the corpus was too dirty. 5th and 10th, who pre-trained on cleaned or catalogue-linked text, gained. *Assessment:* pre-training quality matters more than its size; cleaned span corruption on in-domain text is the safe version.
- **Post-processing tuned on the public board.** 1st's repeated n-gram cleanup bought 0.1 public and cost 0.4 private; 4th's LB-tuned rules lowered public outright; 2nd's 18k-entry name matcher and 4th's lexicon-based name capitalisation gave nothing. A rule tuned on 34% of the test fits that 34%. *Assessment:* keep post-processing to deterministic format fixes (fractions, gap tokens) that hold for every row.
- **Rerankers.** 5th's LGBM reranker gained +0.2 on CV and nothing on the board; their fine-tuned LLM listwise reranker gained nothing anywhere. With beams this close, features like beam confidence carry little signal. *Assessment:* MBR or a pairwise LLM judge (3rd) did this job better.
- **Local CV as the selection signal.** 8th's 500-pair CV scored 42 to 43.5 for all 40+ models; 9th's hold-out chrF rose 4 points with no board gain. Training-set slices share the training set's style, unlike the test. 1st and 5th instead selected on validation loss, which tracked the board. *Assessment:* when the metric on a hold-out disagrees with the board, try the loss before trusting either.

**What the controlled study says about preprocessing.** Six popular ideas, three seeds each, from the MRL 2026 paper above:

| Intervention | ByT5-small | ByT5-base |
| --- | --- | --- |
| Strip determinatives | +0.39 | -0.42 |
| Tag Sumerograms | -0.00 | -0.80 |
| Dictionary glosses | +0.55 | -0.43 |
| Genre conditioning | -0.21 | -1.16 |
| Numeral normalisation | +0.35 | -0.52 |
| Retrieval augmentation | +0.65 | -0.65 |

![Six preprocessing ideas barely move ByT5-small and all hurt ByT5-base, while doubling the data adds far more](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-23.webp)

Every idea that looks helpful on the small model hurts the base one, and all are under 1.2 points, against +8.65 for doubling the data from half to full. *Assessment:* a gain from a preprocessing trick on a small proxy model should not be assumed to survive scaling.

**Post-processing and selection bugs.** A post-competition audit by a bronze finisher, [YOIMIYA66](https://github.com/YOIMIYA66/kaggle-solutions/tree/main/deep-past-akkadian) (MIT), shows how loosely written regex rules corrupt numbers: two lack a left boundary and the third makes the unit optional and swallows the space:

| Input | Output of the submitted rules |
| --- | --- |
| `10.5 shekels` | `1½ shekels` |
| `11/12 shekel` | `115 grains` |
| `1/12 mina` | `15 grainsmina` |

![Three quantities corrupted by loosely anchored post-processing regexes](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-24.webp)

The same audit found the MBR utility fell back to half the larger of BLEU and chrF++ when either was zero, which on a synthetic three-candidate pool flips the pick from "five shekels" to "five minas"; the effect on score was never measured. *Assessment:* test post-processing on quantities and fractions before trusting it; with DataTech's dead assignments above, that is two public notebooks whose text rules did not do what they appear to.

## 10. Lessons that transfer

1. **Put the frontier model in the data pipeline, not the notebook.** At least 15 of 17 did; 2 shipped one as translator.
2. **Read page images when layout carries meaning.** 1st, 4th and 5th linked tablets to pages and let a multimodal model read them.
3. **Teach fundamentals, then style.** Pre-training before clean fine-tuning was worth +3.5 for 5th and +0.7 for 3rd; 20th found the reverse, so check it.
4. **Match the metric's surface form.** Byte-level models and normalised orthography beat fluent paraphrase.
5. **Select across diverse models, not checkpoints of one run** (9th).
6. **Keep post-processing minimal** (1st, 4th).

The sibling post on [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions) covers another competition decided by data, and the general playbook for scans is in [OCR, chart and document data](/blog/machine-learning/training-data/ocr-chart-and-document-data).

## References

Ranks and scores are the final private leaderboard from Kaggle's API, pulled 2026-10-28; method details come from each team's own writeup.

**Competition**

- [Overview](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)
- [Writeups tab](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/writeups)
- [Deep Past Initiative](https://www.deeppast.org)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | DataTech Club | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353) | [inference](https://www.kaggle.com/code/guoqingu/t4-ct2-byte-t5-mbr-ensemble), [training](https://www.kaggle.com/code/guoqingu/train-byt5) | [university news](https://www.shanghaitech.edu.cn/en/2026/0430/c1260a1121534/page.htm) |
| 2nd | KE WU | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684345) | [notebook](https://www.kaggle.com/code/wukeneth/submission-word-dict), [cleaning](https://www.kaggle.com/datasets/wukeneth/text-normalization) |  |
| 3rd | darraghdog and conjuring92 | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425) | [repo](https://github.com/darraghdog/deep_past_challenge_3rd_place), [inference](https://www.kaggle.com/code/conjuring92/dpc-a08-inference-rm) | [wiki](https://darraghdog.github.io/deep_past_challenge_3rd_place/), [blog](https://darragh.bearblog.dev/i-stopped-coding-for-11-weeks-and-still-placed-3rd-on-kaggle/) |
| 4th | Wisdom and Vitaly | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685925) · [training notebook](https://github.com/Anaphase21/Deep-Past-Challenge-2026/blob/main/code/DPC26_Training.ipynb) · [submission notebook](https://www.kaggle.com/code/anaphase21/vitaly-deep-past-challenge-submission-code-a93e45) | [repo](https://github.com/Anaphase21/Deep-Past-Challenge-2026) |  |
| 5th | ebi & okumura | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684847) · [synthetic data](https://www.kaggle.com/datasets/yukiokumura1/deep-past-challenge-back-translated-synthetic-data) | [package](https://www.kaggle.com/datasets/ebinan92/akkadian-v2-pkg), [notebook](https://www.kaggle.com/code/ebinan92/5th-solution) |  |
| 6th | M & J & M | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684231) · [cleaning notebook](https://www.kaggle.com/code/wscmisx/dpc-clean-function) · [inference notebook](https://www.kaggle.com/code/wscmisx/final-dpc-ensemble-mbr-infer) | [code and data](https://www.kaggle.com/datasets/wscmisx/dpc-allmodels-datas-codes) |  |
| 7th | Yurnero | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684215) |  |  |
| 8th | Hrithik Reddy | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684329) | [repo](https://github.com/Hrithik2212/Kaggle-DPC-NMT-Akkadin2English-Rank8) |  |
| 9th | Eleftheria 14 | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685928) · [code](https://github.com/Eleftheria14/Deep_Past_Gold_Solution) | [repo](https://github.com/Eleftheria14/Deep_Past_Gold_Solution) | [model card](https://github.com/Eleftheria14/Deep_Past_Gold_Solution/blob/main/MODEL_CARD.md) |
| 10th | Kelvin | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684211) |  |  |
| 11th | kwa | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684429) |  |  |
| 12th | Ha-ar-pì-im | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684866) |  |  |
| 13th | DataBoom | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686956) |  |  |
| 14th | H&B&Z | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684236) |  |  |
| 15th | It's showtime! | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684819) |  |  |
| 19th | vinpro | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684381) |  |  |
| 20th | Karl | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684267) |  |  |
| 22nd | epikt | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684206) |  |  |
| 24th | Logistic A | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684189) | [agent](https://github.com/bogoconic1/Qgentic-AI) |  |
| 25th | FX-6300 | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684368) |  |  |
| 26th | No regrets. | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684213) |  |  |
| 28th | nawta | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684537) |  | [weights](https://huggingface.co/nawta/expJ00-ft-fold0) |
| 31st | Luke Li | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684419) |  |  |
| 33rd | Neural Scribes | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684910) |  |  |
| 48th | Giovanny Rodríguez | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684203) |  |  |
| 50th | Musa Peker | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684246) |  |  |
| 51st | Aaron Bornstein's team | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684243) |  |  |
| 60th | ikgm | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686304) |  |  |
| 69th | kyotoman | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684274) |  |  |
| 73rd | less submissions | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684235) |  |  |
| 90th | xavier fernando | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684278) |  |  |
| 105th | Meta Learners | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684422) |  |  |
| 106th | perpetual motion machine | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684187) |  |  |
| 161st | Taimo | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685251) |  |  |
| 450th | Jeki Wan Taufik #2 | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/704840) |  |  |
| 1879th | Amritha Sudheer | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/699983) |  |  |
| "17th" (unmatched) | kirito1sasa | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684332) |  |  |
| "36th" (unmatched) | guoyihao | [discussion](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684265) |  |  |
| 18th | JoJoImpact | none | [repo](https://github.com/TaiE64/Kaggle-DeepPast-Akkadian2English) | [weights](https://huggingface.co/TaiE64/OA2Eng-ByT5XL-V4-14000) |

**Other sources:** [MRL 2026 controlled study](https://aclanthology.org/2026.mrl-1.11.pdf) and its [code](https://github.com/larosafrancesco289/akkadian-mt); [YOIMIYA66 post-competition audit](https://github.com/YOIMIYA66/kaggle-solutions); [host challenge page](https://www.deeppast.org/challenge/intro/); [host thank-you post](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685051).

**Related posts on this blog**

- [How Kaggle LLM competitions actually work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Designing and choosing a tokenizer for your LLM](/blog/machine-learning/large-language-model/designing-choosing-tokenizer-llm)
- [GLM-OCR's training recipe](/blog/machine-learning/frontier-models/glm-ocr-training-recipe)
- [Synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)
- [OCR, chart, and document data](/blog/machine-learning/training-data/ocr-chart-and-document-data)
- [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions)
