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
readTime: 20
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

Counts are over the 17 teams with a writeup; "?" cells make them floors.

- **ByT5 in the final submission: 17 of 17** (largest size: 8 XL, 4 large, 5 base).
- **An LLM or VLM built the training data: at least 15 of 17.** Gemini in 8; 8th and 15th used open-weight models only.
- **Noisy pre-training before clean fine-tuning: 9 of 17.** Pseudo-labels: 9. Synthetic data: 8.
- **Multi-model ensembles: 9 of 17. MBR selection: 8.** Weight averaging shipped by 5; 2 others say it failed.
- **A decoder LLM translating in the final ensemble: 2 of 17** (14th, 15th); 3rd used one only as a judge.
- **RL, DPO or minimum risk training tried: 5 of 17**; it helped only 14th.

What separated the top 5 was the scale and cleanliness of extracted data more than model size: 1st, 4th and 5th read **page images** with a multimodal model, while most of 6 to 20 fed OCR text to an LLM. Yet 19th and 20th, single ByT5-base models on Gemini pseudo-labels, landed within 4 points of 1st.

## 6. 1st: DataTech Club, data quality dictates everything

![DataTech Club's pipeline: GLM-OCR maps tablets to page ranges, Gemini-3.0-pro reads the page images into sentence pairs, and 11 ByT5-XL models each emit 10 candidates for an MBR selector](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-7.webp)

**What.** DataTech Club (guoqingu, hongori, leechengju, xiakie) **discarded train.csv** and rebuilt the training data from host-provided and self-collected PDFs. For structured books (the AKT series, ICK 4, Larsen 2002, Michel 2020, POAT), **GLM-OCR** layout analysis plus regular expressions mapped each tablet to its page range (GLM-OCR's design is in [the GLM-OCR training recipe](/blog/machine-learning/frontier-models/glm-ocr-training-recipe)). Then **Gemini-3.0-pro-preview** read the page images per tablet and emitted sentence-level pairs, translating German and Turkish editions on the way. The prompts segment by logical sentence, anchored on the English, which is how the test was cut. Awkward sources went through a quickly built screenshot-to-API front end.

**How.** 11 ByT5-XL variants on different data mixes (10 at batch 64 for 3 epochs, one with a data-quality-weighted loss), each producing 10 candidates by beam search and sampling at several temperatures, with a community **minimum Bayes risk (MBR)** selector, all through CTranslate2 int8 on two T4s in almost the full 9 hours.

![MBR on a toy pool: the candidate that agrees most with the others wins, and the tin outlier and the reordered sample lose](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-18.webp)

MBR picks the candidate with the highest average similarity to all the others:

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

**Why it worked here.** chrF++ as the agreement function aims selection at the metric that grades it, and byte-level XL models are cheap enough on T4s to afford 110 candidates per sentence. **What it bought:** first on both boards. Their best submission was unselected (41.5 public, 43.2 private); the selected one added repeated n-gram cleanup (41.6, 42.8). Their principle: post-process as little as possible, because rules tuned on the public board are the main shake-up risk.

## 7. 2nd to 10th, one by one

### 2nd: KE WU, one model and two LLM alignment pipelines (41.9311)

![KE WU's data: Breaker cut 1,558 documents into 9,378 sentence pairs, Fixer re-anchored 1,416 documents into 11,302, and the Generator was dropped](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-9.webp)

**What.** KE WU, solo, never touched the model: vanilla ByT5-large. He partitioned the texts by set arithmetic. The **Breaker** handed an LLM the full transliteration, per-word OARE dictionary entries and the full English, and had it split the English into sentence chunks with word-index ranges: 1,558 documents to 9,378 pairs. The **Fixer** rebuilt the host's corrupt sentence fragments using OARE word indices as anchors: 1,416 documents to 11,302 pairs. The **Generator**, pseudo-translations from morphological metadata, hurt the score and was dropped. The biggest single gain was **~60,654 external pairs from 149 sources** he located and OCR'd himself, with non-English editions translated during extraction, English papers boosted 2x, and orthography normalised (sz to š, subscripts to accents, determinatives to `{d}`).

**Why it worked here.** The test was cut by sentence, and the host's own sentence file was misaligned; word indices give an LLM a physical anchor, so it splits rather than invents. Turkish and German editions of the same tablets added Akkadian surface forms without a second target language, and a prefer-English dedup stopped one tablet from teaching two conflicting translations.

**How.** 768-byte chunks of consecutive sentences, Adafactor, effective batch 128, 16 epochs on ~90,522 pairs. **What it bought:** a later run with more data reached 42.4 public but 40.4 private; he submitted the run with the steadier public/private gap.

### 3rd: darraghdog and conjuring92, a synthetic curriculum and an LLM judge (41.5091)

![The 3rd-place curriculum: Claude-written drills for continued pre-training, scholarly pairs for fine-tuning, and a Qwen3-8B judge picking between ByT5-Large and ByT5-XL](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-10.webp)

**What.** They asked what a model must know about Old Assyrian before it sees scholarly translations, and had **Claude 4.5 Sonnet** write it: vocabulary drills (~3k lemma-sense pairs from CAD and eSAD, 32 sentences each, ~90k), polysemy mixes (~60k), grammar drills from ~500 rules in Kouwenberg's 2017 grammar (~50k), and slot-fill templates. Real data came from Gemini 3 Pro reading Kültepe PDFs at 576 DPI (~36k pairs) and OCR text (~20k). See [synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation).

**Why it worked here.** Scholar translations are scarce and stylistically uniform, so a model trained only on them memorises formulas. Drills teach vocabulary, sense disambiguation and morphology from thousands of variations first, and the scarce real pairs then only have to teach style. The judge works because two strong models disagree on a minority of sentences, and a pairwise comparison is an easier task than translation.

**How.** Continued seq2seq pre-training on the drill mix (3 epochs, checkpoint at 14k steps chosen by LLM qualitative analysis, since names regressed after that), then fine-tuning on scholar pairs, beam 8. A fine-tuned **Qwen3-8B pairwise reward model** chose between ByT5-Large and ByT5-XL per sentence. **What it bought:** their ByT5-Large ablation goes from 40.3 private (no CPT) to 41.0 with CPT then fine-tuning, and 41.4 with carry-over drills.

### 4th: Wisdom and Vitaly, page images by hand and a mixed candidate pool (40.8899)

![4th place: Gemini read 15 to 20 page images at a time into 14.5k pairs, and 10 candidates from four models went through chrF++ MBR](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-11.webp)

**What.** They noticed all of train.csv lived inside the host's PDFs and discarded it. After two weeks fixing Tesseract errors in one book, they switched to **Gemini 3.1 Flash in the AI Studio web UI**, 15 to 20 page images at a time, for 14.5k training pairs plus 392 validation; non-English editions went through a Google Sheets translate formula. Every transliteration style was mapped to one form, on test too.

**Why it worked here.** The web UI cost nothing per call, and batches of pages let the model see a transliteration and its translation even when they sit on facing pages. Mixing a subword model (mT5) with byte-level ones gives MBR candidates that err differently, which is when consensus helps most.

**How.** mT5-Large, ByT5-Large, ByT5-XL and a dropout-0.2 ByT5-Large gave 10 candidates (3, 3, 1, 3) to **chrF++ MBR**; averaging two top checkpoints beat either. **What it bought:** up 4 places on private. Capitalising names from the lexicon failed ("a-na" is both a name and a preposition).

### 5th: ebi & okumura, an engineered extractor and a measured ladder (40.8077)

![Two ablation ladders: 5th place climbed from 35.4 to 40.8 mostly through pre-training and synthetic data, and 20th from 31.1 to 38.9](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-8.webp)

**What.** **Qwen3.5-Plus** detects excavation numbers on page images, links them to the catalogue by alias matching, extracts with layout-specific prompts, stitches multi-page tablets and re-prompts failures: ~20,251 pairs for about USD 15. Gemini 3.1 Flash Lite translated Turkish and German.

**Why it worked here.** Linking each tablet to its catalogue entry before extraction means the transliteration comes from the host's clean file and only the translation is read from the page, so OCR errors never touch the source side. A length-ratio window of 0.3 to 4.0 caught the remaining extraction failures cheaply.

**How.** One ByT5-XL: span-corruption pre-training on untranslated texts, then the EvaCun corpus, then PDF pairs with up to two previous lines as context; back-translation of 10,000 Qwen3.5-27B English sentences; four folds weight-averaged; CTranslate2. **What it bought:** the ladder above, with pre-training alone worth +3.5 and synthetic data +0.9. Rerankers added nothing.

### 6th: M & J & M, dynamic context sampling and 15 models (40.7360)

![Dynamic context sampling: each training example draws a random number of neighbouring sentences, sometimes from elsewhere in the document](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-12.webp)

**What.** PDFs were triaged into image, clean-text and broken-text types, each with its own path (GLM-OCR plus an image-and-text correction pass for scans). Word definitions scraped from OARE formed a dictionary that guided an LLM's sentence splitting and pseudo-labelling.

**Why it worked here.** LLM-split sentence pairs are sometimes misaligned by a clause. If the model always sees some neighbouring text, a misplaced clause is still in view, and the prompt tells it to translate only the target. Randomising the amount means no single context length is baked in.

**How.** **Dynamic context sampling**: the number of context sentences follows a Zipf draw up to 10, split left and right at random, with 20% random same-document context, so misalignment and unknown test lengths stop hurting. Plus R-Drop, adversarial embedding noise and EMA; 15 models, 4 beams each, MBR without sampling, 208 minutes on two T4s. **What it bought:** private 34.3 on cleaned train.csv alone, 39.9 with all data, 40.7 ensembled.

### 7th: Yurnero, size matters (40.4372)

![Yurnero's data grew about 4 times to 36k samples, half of them pseudo-labels, and model size ordered small, base, large, XL](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-13.webp)

**What.** After hours of manual alignment in a spreadsheet with little gain, Yurnero grew the data about 4 times to ~36k: ~6k Turkish-to-English pairs, ~6k from 19 other PDFs, and ~18k pseudo-labelled 30-word chunks of untranslated texts.

**Why it worked here.** Pseudo-labels from a good model are noisy but stylistically consistent, and at ~18k they doubled the data in the test's register. Sentences mostly end in a verb and start at anchors such as um-ma or KIŠIB, which is why chunked pseudo-labels align well enough.

**How.** One ByT5-XL, 3 epochs, iterated on large. **What it bought:** the cleanest size result: small far below base, base below large, large about equal to XL. Mistral and Qwen fine-tunes were worse.

### 8th: Hrithik Reddy, open weights and a one-epoch polish (40.2797)

![Hrithik Reddy's two stages: 350k noisy pairs for 3 epochs, then 65k curated pairs for exactly one epoch, with three pages read at once](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-14.webp)

**What.** In his first Kaggle competition, only open-weight models: GLM-OCR plus a previous, current and next page window into **GPT-OSS-120B**, because at least 40% of translations spill onto the next page; GLM-4.7V-Flash for columnar books.

**Why it worked here.** The noisy stage teaches vocabulary and names from dictionary entries and fragments; one short clean pass then sets the output style without time to overfit 65k pairs. The three-page window exists because a translation that starts on one page and ends on the next is otherwise cut in half.

**How.** ByT5-XL on ~350k noisy pairs for 3 epochs, then ~65k curated pairs for exactly one epoch in fp32; more caused collapse. **What it bought:** he calls the two stages his biggest contributor. DPO, minimum risk training, PPO and GRPO all failed, and his 500 held-out pairs scored 42 to 43.5 for every model, uncorrelated with the board.

### 9th: Eleftheria 14, thirty cleaning passes and source-grounded MBR (40.1770)

![Gap augmentation, illustrative: an aligned span is deleted on both sides and replaced by matching gap tokens](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-15.webp)

**What.** ~95k pairs via the Gemini batch API, then **30+ cleaning passes**: Claude Opus judges a sample, the systematic error class gets a programmatic fix plus an invariant test, and everything reruns. Gemini also produced ~124k **gap-augmented** pairs (equal gap counts, no adjacent gaps).

**Why it worked here.** An LLM extractor fails in classes (a dropped break, a changed number, a truncated line), so fixing a class once with a test fixes thousands of pairs. Gap augmentation teaches the model that a missing stretch of clay stays missing in English, which the metric rewards and scholars need.

**How.** Four diverse ByT5-base models in FP32 (BF16 "blurs" š and s), and **source-grounded MBR** that checks the source's numbers, Sumerograms, divine names and gaps appear in the candidate.

![Checkpoints versus models: one model's checkpoints fell from 39.6 public to 38.4 private, while four diverse models rose from 39.2 to 40.1](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-16.webp)

**What it bought:** "Diverse training runs generalise; diverse checkpoints of the same run don't." The writeup quotes +2.58 over the single model; the rounded private scores give 1.7, so it likely uses another baseline.

### 10th: Kelvin, three stages and a third model family (39.9717)

![Kelvin's three models and their MBR ensemble: 38.5 public and 39.9 private, above every single model](/imgs/blogs/kaggle-deep-past-akkadian-translation-solutions-17.webp)

**What.** GLM-OCR per page, then Gemini, GPT and Claude for alignment, noise removal and normalisation.

**Why it worked here.** Pre-training on document-level text first lets the model see whole tablets before learning to cut them into sentences, and CPT then fine-tuning consistently beat direct fine-tuning in his runs. MADLAD is a different family with a different tokenizer, so its errors decorrelate from ByT5's.

**How.** Per model: 3 epochs of continued pre-training on document-level Akkadian, sentence-level fine-tuning, then pseudo-labelling untranslated texts and retraining. MBR over ByT5-Large (39.3 private), ByT5-XL (39.2) and **MADLAD-400-3B** (38.9), added for diversity. **What it bought:** 39.9 private, and the joint-biggest climb in the top 20, 19th public to 10th.

## 8. Every other writeup, by approach

**Ranks 11 to 20.** *11th kwa* pre-trained on multilingual publication pairs and used the metric itself as MBR utility. *12th Ha-ar-pì-im* extracted everything in NotebookLM, added ~11k template pairs and ended with a LoRA. *13th DataBoom* used public Akkadian corpora plus **test-time source repair**, regexes moving corrupted test transliterations toward the training distribution. *14th H&B&Z* made Qwen3-14B the translator, with RL and a **transductive online-learning** loop alternating between LLMs and ByT5 on test pseudo-labels. *15th It's showtime!* extracted ~31k pairs with Kimi K2 and ensembled five ByT5 with three Qwen3 models. *19th vinpro* did denoising pre-training, mixed then gold data, a soup and fuzzy name matching. *20th Karl* shipped one ByT5-base; Gemini-3 Pro pseudo-labels were worth +4.0. 16th, 17th and 18th published no writeup.

**ByT5 with extraction and MBR ensembles.** *25th FX-6300*: contextual ByT5-large with a chi-square chunker and closed-model pseudo-labels. *26th No regrets.*: ByT5-base on one RTX 4090, Gemini-3.0 data, data volume as the only reliable lever. *48th Giovanny Rodríguez*: a seven-phase curriculum from dictionary pairs to PDF pairs. *50th Musa Peker*: CPT, two-stage validation and MBR. *51st Aaron Bornstein's team*: task-adaptive pre-training and four ByT5-base under MBR. *60th ikgm*: ~10,700 pairs and cross-family MBR after mBART-50 and NLLB plateaued. *73rd less submissions*: their own ByT5 plus three public models under metric-based MBR. *161st Taimo*: Gemini Vision grew ~1,500 rows to ~36,750 for a 4-fold mT5-large, rising about 220 places. *450th Jeki Wan Taufik #2*: two ByT5 over a mixed-decoding candidate pool. Two forum-only posts match no team: kirito1sasa's "17th" (Optuna-weighted MBR) and guoyihao's "36th" (~80k Hugging Face samples, base plus large).

**Domain pre-training.** *22nd epikt*: CPT on ~1M DeepSeek-augmented pairs, then GRPO with no SFT. *28th nawta*: ByT5-XL CPT on dictionaries with KL-anchored LoRA, finding CV and board inversely correlated. *31st Luke Li*: word-level DAPT on ~510k pairs. *33rd Neural Scribes*: no LLMs, ~69k Akkademia pairs first. *90th xavier fernando*: span-masking pre-training.

**Other routes.** *24th Logistic A* post-trained Qwen2.5 32B and 72B on ~55k Gemini pairs with their autonomous agent Qgentic-AI. *69th kyotoman* hand-curated train.csv from 1,561 to 2,600 records. *105th Meta Learners* ensembled four Helsinki-NLP and four ByT5-base models in under 33 minutes. *106th perpetual motion machine* logged how most data additions lowered a 33.1 baseline. *1879th Amritha Sudheer* fine-tuned NLLB-200 and found `<gap>` silently deleted at decode.

## 9. What did not work

- **RL on seq2seq:** DPO (8th, 9th, 20th), minimum risk training (8th, 11th), PPO and GRPO (8th). Only 14th gained, on an LLM.
- **Sampling inside MBR:** hurt 6th; 9th measured +2.95 locally and -2.7 on the board.
- **Checkpoint soups:** worse for 6th and 15th.
- **Decoder LLM translators:** below ByT5 for 6th, 7th and 8th.
- **Raw-text pre-training:** 820k raw lines caused repetition loops for 9th.
- **Post-processing tuned on the public board** (1st, 4th).

## 10. Lessons that transfer

1. **Put the frontier model in the data pipeline, not the notebook.** At least 15 of 17 did; 2 shipped one as translator.
2. **Read page images when layout carries meaning.** 1st, 4th and 5th linked tablets to pages and let a multimodal model read them.
3. **Teach fundamentals, then style.** Pre-training before clean fine-tuning was worth +3.5 for 5th and +0.7 for 3rd; 20th found the reverse, so check it.
4. **Match the metric's surface form.** Byte-level models and normalised orthography beat fluent paraphrase.
5. **Select across diverse models, not checkpoints of one run** (9th).
6. **Keep post-processing minimal** (1st, 4th).

The sibling post on [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions) covers another competition decided by data, and the general playbook for scans is in [OCR, chart and document data](/blog/machine-learning/training-data/ocr-chart-and-document-data).

## References

**Competition**

- [Deep Past Initiative machine translation competition page](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)
- [Competition writeups tab](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/writeups)
- [Deep Past Initiative (host)](https://www.deeppast.org)

**Writeups by rank**

- 1st DataTech Club: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353)
- 2nd KE WU: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684345)
- 3rd How I Learned to Stop Worrying: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425)
- 4th Wisdom and Vitaly: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685925)
- 5th ebi & okumura: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684847)
- 6th M & J & M: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684231)
- 7th Yurnero: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684215)
- 8th Hrithik Reddy: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684329)
- 9th Eleftheria 14: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685928)
- 10th Kelvin: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684211)
- 11th kwa: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684429)
- 12th Ha-ar-pì-im: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684866)
- 13th DataBoom: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686956)
- 14th H&B&Z: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684236)
- 15th It's showtime!: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684819)
- 19th vinpro: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684381)
- 20th Karl: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684267)
- 22nd epikt: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684206)
- 24th Logistic A: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684189)
- 25th FX-6300: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684368)
- 26th No regrets.: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684213)
- 28th nawta: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684537)
- 31st Luke Li: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684419)
- 33rd Neural Scribes: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684910)
- 48th Giovanny Rodríguez: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684203)
- 50th Musa Peker: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684246)
- 51st Aaron Bornstein's team: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684243)
- 60th ikgm: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/686304)
- 69th kyotoman: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684274)
- 73rd less submissions: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684235)
- 90th xavier fernando: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684278)
- 105th Meta Learners: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684422)
- 106th perpetual motion machine: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684187)
- 161st Taimo: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685251)
- 450th Jeki Wan Taufik #2: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/704840)
- 1879th Amritha Sudheer: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/699983)
- Unmatched forum posts: [kirito1sasa "17th"](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684332), [guoyihao "36th"](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684265)

**Code**

- 4th: [training notebook (GitHub)](https://github.com/Anaphase21/Deep-Past-Challenge-2026/blob/main/code/DPC26_Training.ipynb), [submission notebook](https://www.kaggle.com/code/anaphase21/vitaly-deep-past-challenge-submission-code-a93e45)
- 5th: [back-translated synthetic data](https://www.kaggle.com/datasets/yukiokumura1/deep-past-challenge-back-translated-synthetic-data)
- 6th: [cleaning notebook](https://www.kaggle.com/code/wscmisx/dpc-clean-function), [ensemble MBR inference notebook](https://www.kaggle.com/code/wscmisx/final-dpc-ensemble-mbr-infer)
- 9th: [GitHub repo](https://github.com/Eleftheria14/Deep_Past_Gold_Solution)
