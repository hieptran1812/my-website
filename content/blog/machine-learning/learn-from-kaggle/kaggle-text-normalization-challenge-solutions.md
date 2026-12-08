---
title: "Kaggle Text Normalization 2017: how the English and Russian winners taught a speech engine to read"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "Every published writeup from Google's two 2017 Text Normalization challenges, English and Russian, taken apart: why a token-class cascade with a context layer won English, why a plain neural translator plus a dictionary won Russian, how a leaked test set turned the contest into a six-day sprint, and what the eleven writeups say about rules versus seq2seq at the front end of text-to-speech."
tags: ["kaggle", "audio", "speech", "learn-from-kaggle", "competition", "text-normalization", "text-to-speech", "seq2seq", "gradient-boosting", "data-leakage"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** In late 2017 Google's Text Normalization Research Group ran two twin Kaggle competitions, English (260 teams) and Russian (162 teams), each paying 25,000 US dollars. The task is the very first step of every text-to-speech system: rewrite each written token into the words a speaker would say, so `"$3.5"` becomes "three point five dollars" and `"145"` becomes "one hundred forty five". Scoring was exact-match accuracy per token. **The English winner, sergey.kozub (0.99822), predicted a class for each token from the token alone, corrected it with a second classifier that looks at the neighbouring words (worth 0.0015, more than the whole gap from 1st to 10th), and then formatted the output string by rule.** **The Russian winner, Lesha u. Zubr (0.99464), did the opposite: it fed whole sentences to an off-the-shelf neural translator and patched its output with a dictionary.** A bug let the original test set overlap public data, so Kaggle swapped in a fresh test set on November 14 and the final ranking was decided in six days. **The lesson:** at the front end of speech, most of the work is knowing when *not* to change a token, and the rest is a long tail of rules, context and one stubborn hard case per language.

![Recipe strip comparing the English winner sergey.kozub and the Russian winner Lesha u. Zubr across six slots](/imgs/blogs/kaggle-text-normalization-challenge-solutions-2.webp)

The recipe strip above is the mental model for the whole post: the two winners fill almost every slot differently. One is a classifier cascade that never writes free text, the other a translator that writes every word. We walk through why both won, using all 11 published writeups plus three shorter team comments.

There is no sound in this entry of the audio series. It belongs here because no speech engine can talk until something has decided how to *say* "2017-11-14", and this is the only Kaggle contest that ever benchmarked that step. The series opener "How Kaggle audio competitions work" covers the mechanics, and [preparing transcripts and speakers for TTS training](/blog/machine-learning/training-data/tts-transcription-normalization-and-speakers) shows where normalization sits in a real TTS data pipeline.

## The task, by ear

Picture a radio newsreader handed a stock ticker. The page says `"Q3 rev +12%, call 555-0142 by 9:30 pm"`. Nobody reads that aloud character by character. The newsreader silently turns it into "third quarter revenue up twelve percent, call five five five, oh one four two, by nine thirty p m". That silent rewrite is **text normalization**: converting written tokens (a token is one unit of text after splitting a sentence, usually a word, a number or a punctuation mark) into their spoken words.

![Two illustrative token strips with copied tokens grey and changed tokens circled, and the normalizer at the start of a TTS chain](/imgs/blogs/kaggle-text-normalization-challenge-solutions-1.webp)

The text card above is this post's version of the series' sound card. Each sentence is a row of tiles: the written form on top, the spoken form underneath. Grey tiles are tokens that stay exactly as written. The coloured, circled tiles are the targets, the few tokens a model actually has to rewrite. The strip on the right shows why this matters for audio: normalization is the first box in a text-to-speech chain (text, then normalizer, then pronunciation, then an acoustic model that predicts sound, then a waveform), so an error here is spoken aloud no matter how good the voice is. The [primer on waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) covers the later boxes; this post stays at the first one.

What one training sample looks like, in the competition's own terms:

- The data comes as sentences already split into tokens. Each row has a `before` column (the written token) and an `after` column (what to say).
- Tokens that stay the same are marked in the spoken column with a special value meaning "copy me", written `<self>`. The data description also shows `sil`, a pause marker, as an output value.
- Training rows also carry a `class` column: one of 16 token types such as PLAIN (ordinary word), PUNCT, DATE, CARDINAL (a counting number), ORDINAL, DECIMAL, MEASURE, MONEY, TIME, TELEPHONE, ELECTRONIC (URLs and emails), LETTERS (an abbreviation read letter by letter), VERBATIM and DIGIT. The rules say this column "is intentionally omitted from the test set". So at test time you see only the token and its neighbours.
- The Russian data adds one twist: Latin-script words are transliterated letter by letter into Cyrillic, each with a `_trans` suffix, so "Julius" is written as seven Cyrillic letters, each followed by `_trans`. We come back to that later, because it is where Russian points were lost.

The data was not invented for Kaggle. It is a subset of the public corpus released by Richard Sproat and Navdeep Jaitly alongside their paper [RNN Approaches to Text Normalization: A Challenge](https://arxiv.org/abs/1611.00068), hosted at [github.com/rwsproat/text-normalization-data](https://github.com/rwsproat/text-normalization-data). The reference spoken forms come from the organisers' own system, not from human readers, a fact one Russian competitor summarised sharply: "this competition is about matching the competition-makers' RNN code, not creating correct russian". That is our first framing: you are not graded on what a human would say. You are graded on matching one specific system's conventions exactly.

## What made it hard

Three things decided this competition.

**1. Most tokens are trivial, so accuracy is crowded at the top.** Ordinary words and punctuation are copied unchanged, and they are the large majority of tokens. A copy-only model already scores high, so the leaderboard lives in the third decimal place. The English top 10 spans 0.99724 to 0.99822, a range of 0.00098, which is fewer than ten tokens per 10,000.

**2. The hard tokens are ambiguous without context.** "1990" can be a year ("nineteen ninety") or a quantity ("one thousand nine hundred ninety"). "x" can be the letter or "by" (as in "3 x 4"). "-" can be silent or "to" (as in "10-20"). "St" can be "saint" or "street". A token alone does not tell you; the neighbouring words do.

**3. The test set leaked, so the competition restarted near the end.**

![Timeline of the leak: stage 1 test overlapping public data, fresh stage-2 test on November 14, deadline November 20](/imgs/blogs/kaggle-text-normalization-challenge-solutions-4.webp)

### The leak and the two stages

The timeline above tells the story. In [the English "Leakage?" thread](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/39112) competitors noticed that the training set was "only a small part of" the public GitHub corpus. Sproat confirmed: "The training set here is a subset of the other one. The test set is, of course, different." It turned out not to be. On September 21 he wrote in [the Russian forum](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/39815): "there is a problem with the test data in that it is a subset of the data that was already released on GitHub ... due to a bug in the procedure for generating new data ... we have agreed to turn this into a Two-Stage Competition. We will produce a new test set ... completely non-overlapping with the data you've seen." He also kept the door open: "You may continue to use the GitHub data in addition to the official training data".

So during stage 1 the public leaderboard was meaningless: a lookup into the public corpus could score near perfectly. A rank-110 English competitor in [topic 39485](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/39485) called his early 0.9997 public score a "leakage solution, worthless to you." Will Cukierski then announced in [topic 42505](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/42505) that a new test set would arrive on November 14, that "we are not requiring a model upload at the end of the first stage", and that "You must submit using the new test set during the last week of the competition in order to receive a ranking." The final deadline was November 20.

Two consequences shaped every writeup: honest local validation mattered more than usual, and the public corpus stayed legal as extra training data (the Russian 1st and 2nd places both used it). The [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups) post catalogues the same pattern in newer contests.

## The metric on a toy example

The [evaluation page](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/overview/evaluation) defines the score as "prediction accuracy (the total percent of correct tokens). The predicted and actual string must match exactly in order to count as correct". Its own example: if the input is "145" and you predict "one forty five" but the answer is "one hundred forty five", that "is counted as a single error."

Written as a formula, with $N$ the number of test tokens, $\hat{y}_i$ your predicted spoken string for token $i$, and $y_i$ the reference string:

$$\text{accuracy} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\left[\hat{y}_i = y_i\right]$$

The indicator $\mathbb{1}[\cdot]$ is 1 when the two strings are identical character for character and 0 otherwise. There is no partial credit.

![Exact-match metric on ten illustrative tokens: two near misses give 8 out of 10](/imgs/blogs/kaggle-text-normalization-challenge-solutions-3.webp)

The worked example above uses ten illustrative tokens: "He paid `$3.5` for 145 g of tea on Monday". Six of them are copies. Two predictions are wrong: "145" read as "one forty five" (a perfectly understandable reading that a listener would accept) and "g" left as "g" instead of "grams". The score is 8 / 10 = 0.80. Two lessons fall out. A near miss is a full miss, so formatting conventions (hyphens, "and", word order) are worth as much as understanding. And because copies dominate, the useful way to read the leaderboard is as **errors per 10,000 tokens**: $(1 - 0.99822) \times 10{,}000 = 17.8$ for the English winner, and $(1 - 0.99464) \times 10{,}000 = 53.6$ for the Russian winner.

## The scorecard

Teams, scores and public ranks below come from Kaggle's final private leaderboard. "Public rank" is the stage-2 public board, which was about 1% of the test data, so the public-to-private moves are noisy. The writeup links are in the References.

**English (260 teams)**

| Rank | Team | Private accuracy | Public rank | Approach family | Writeup |
| --- | --- | --- | --- | --- | --- |
| 1 | sergey.kozub | 0.99822 | 1 | token classifier + context classifier + rule formatter | two forum comments |
| 2 | x0x0w1 | 0.99805 | 2 | no writeup | - |
| 3 | Yibing | 0.99786 | 5 | no writeup | - |
| 4 | alijs | 0.99776 | 3 | context statistics + regex + LightGBM | yes |
| 5 | flowlight | 0.99769 | 7 | no writeup | - |
| 6 | toshif | 0.99753 | 8 | no writeup | - |
| 7 | Lesha u. Zubr | 0.99749 | 4 | no English writeup | - |
| 8 | Chetan Bhat | 0.99746 | 6 | no writeup | - |
| 9 | Shujian Liu and team | 0.99739 | 10 | no writeup | - |
| 10 | Tomohiko Itano | 0.99724 | 9 | no writeup | - |

**Russian (162 teams)**

| Rank | Team | Private accuracy | Public rank | Approach family | Writeup |
| --- | --- | --- | --- | --- | --- |
| 1 | Lesha u. Zubr | 0.99464 | 1 | sentence-level neural translation + dictionary | GitHub README |
| 2 | Dmitriy Umerenkov | 0.99282 | 4 | convolutional seq2seq on public corpus | yes |
| 3 | Pavel Pleskov | 0.99269 | 5 | context lookup + hand rules | yes |
| 4 | sergey.kozub | 0.99240 | 8 | no Russian writeup | - |
| 5 | Dmitry Labutsky | 0.99212 | 7 | no writeup | - |
| 6 | AInstein | 0.99212 | 3 | XGBoost gate + memory-network seq2seq | yes |
| 7 | yuriorlov | 0.99170 | 6 | no writeup | - |
| 8 | thousandvoices | 0.99082 | 2 | no writeup | - |
| 9 | arccosmos | 0.99029 | 9 | no writeup | - |
| 10 | vecxoz | 0.99012 | 10 | no writeup | - |

![Wrong tokens per 10,000 for ranks 1 to 10, English and Russian](/imgs/blogs/kaggle-text-normalization-challenge-solutions-5.webp)

Read the chart above as two very different races. English is a photo finish: the 1st and 10th teams differ by 9.8 wrong tokens per 10,000. Russian has a runaway winner: 53.6 against 71.8 for 2nd, so Lesha u. Zubr made about 25% fewer errors than anyone else (53.6 / 71.8 = 0.75). Russian is also roughly three to four times harder at every rank (53.6 against 17.8 at the top, 98.8 against 27.6 at 10th). The writeups tell us why: rich case endings on numbers and dates, and transliteration.

Two names appear on both boards: Lesha u. Zubr (Russian 1st, English 7th) and sergey.kozub (English 1st, Russian 4th). Two Russian teams slid hard from public to private: thousandvoices 2nd to 8th, AInstein 3rd to 6th.

**Coverage.** I found **11 published writeups (5 English, 6 Russian), all covered below**, plus three shorter method descriptions that are not counted as writeups: Yair Beer's forum comment (English 14th), a rules-only comment by Daaaaaan (Russian 13th), and a GitHub README by Tom Aarsen that claims 12th in English, which I could not verify (the final leaderboard's 12th is a different team, "Qi Zhang", at 0.99488). English ranks 2, 3, 5, 6, 8, 9 and 10 published nothing, so the English analysis rests on the 1st and 4th places plus the deeper ranks; we do not guess at the silent teams' methods.

## English 1st place: sergey.kozub, a classifier that learned to look sideways

Sergey Kozub never wrote a standalone post. His method is two comments in the 4th-place thread ([comment 247080](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963#247080) and [comment 247209](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963#247209)), and they are short. Here is the whole design in his words: "1st is a classifier based on token only; 2nd is a context-aware classifier (i.e. checks adjacent words) and is build on top of 1st". "Then I just format the output string based on the class."

**The intuition.** Splitting "what kind of thing is this?" from "how do I say it?" turns generation into classification plus deterministic writers. Once you know "1990" is a DATE, saying it is a function you write and test once. The hard part is the classes a token alone cannot settle.

![The token 1990 read as a year or a number depending on its neighbours](/imgs/blogs/kaggle-text-normalization-challenge-solutions-6.webp)

**The mechanism.** The figure above shows the cascade on one token (the sentences are illustrative). Layer 1 sees only "1990" and guesses DATE, which is the right call most of the time. Layer 2 sees "paid 1990 dollars", recognises a quantity, and flips the class to CARDINAL. The formatter then writes "one thousand nine hundred ninety". The context layer is worth, in his words, "0.0015 to the final score". That is 15 tokens per 10,000, more than the entire 9.8-token spread of the English top 10. The same 4-digit trap shows up in at least three other English writeups, which is why we gave it its own figure.

What the comments do not tell us: the classifier family (gradient boosting, neural net or rules), the features, the context width, or the formatter's internals. All of that is "not stated", and we will not guess it.

**Decision log, English 1st (sergey.kozub)**

| Step | What the writeup says |
| --- | --- |
| Observation | Local validation looked far better than the leaderboard: "I've ran local CV that resulted in 0.9990 score, the public leaderboard score was much less" |
| Hypothesis | The gap is unseen words, not missing layers: he chose to work on "better generalization (e.g. for unknown words)" instead of "building 3rd layer (that could be validated locally)" |
| Experiment | A token-only classifier, then a context-aware classifier on top of it, then rule formatting per class |
| Evidence | The context layer "adds 0.0015 to the final score" |
| Decision | Validate on the leaderboard, knowingly: "This is dangerous, however, as one could easily overfit when looking just at LB score." |

The observation is the classic sign that validation is easier than test; our guess (not his) is that any split of the training data shares vocabulary, while the fresh stage-2 test brought new words. He spent effort where validation could not see and accepted leaderboard feedback with eyes open. It worked (public 1st, private 1st). The 4th place reports the same temptation as a regret.

## Russian 1st place: Lesha u. Zubr, normalization as translation

Alexei Mokeev, Natalia Mokeeva and Kyle Richardson published their winning Russian system as code with three READMEs at [github.com/amokeev/ru_norm_kaggle](https://github.com/amokeev/ru_norm_kaggle), plus a short [University of Stuttgart IMS news item](https://www.ims.uni-stuttgart.de/). The news item frames it in one line: "their solution learns normalization patterns using state-of-the-art techniques from the emerging field of neural machine translation."

**The intuition.** Translation turns a sentence in one language into another; normalization turns written Russian into spoken Russian. Same job, and machine translation in 2017 was a mature toolbox. So skip classes and rules, feed whole sentences in, and let the model learn the conventions, including the case endings that make Russian numbers hard.

![Russian 1st place: neural translation of the whole sentence, then copy-on-unknown and a single-answer dictionary](/imgs/blogs/kaggle-text-normalization-challenge-solutions-8.webp)

**The mechanism.** The figure walks the two steps (the sentence is an English stand-in, labelled as such). Step one is a standard [OpenNMT](https://opennmt.net/) encoder-decoder, the Lua Torch version. An encoder-decoder reads the input sequence into hidden vectors, then a decoder writes the output one word at a time. The exact configuration from the README: "hidden layer sizes for encoder and decoder: 500; number of layers in encoder and decoder : 1; embeddings size: 500; optimization: ADAM, with initial LR 0.0002; Learning rate decay of 0.7 at every epoch after epoch 9; no regularization of any kind", with "the training runs for 13 epochs", sequences capped at 200, and separate 25,000-word vocabularies for input and output. That is a small model by any standard.

Step two is the part that made it a winner rather than a demo. A translator with a 25,000-word vocabulary cannot spell a word it has never seen; it emits an unknown-word marker. So post-processing does two things: "copying missed out of the vocabulary words/values from the input", and "loading the dictionary and replacing values from it". The dictionary rule is precise: "the dictionary contains keys, that there were never seen to have two distinct values. So the assumption is that these keys are always normalize to the same value." In other words, whenever the training data plus the external public corpus has only ever seen one spoken form for a written token, trust that over the neural net. Building the external dictionary needed "at least 512Gb of RAM and multiple CPUs". The output of this step is, per the README, "equal to the winning submission".

Why did it work? Our reading: the neural net handles context-dependent endings that rules struggle with, and the dictionary removes its characteristic failure, a fluent but wrong rewrite of something that should never change.

**Decision log, Russian 1st (Lesha u. Zubr)**

| Step | What the source says |
| --- | --- |
| Observation | not stated |
| Hypothesis | Treat normalization as neural machine translation (IMS news) |
| Experiment | OpenNMT, 1 layer, 500 hidden units, Adam at 0.0002, decay 0.7 after epoch 9, 13 epochs, no regularization |
| Experiment | Post-processing dictionary from train plus external data ("at least 512Gb of RAM") |
| Evidence | not stated (no validation or leaderboard numbers in the READMEs) |
| Decision | Final submission = translation plus post-processing: "restored.pp.csv ... equal to the winning submission" |

The honest gap: the team never published what each step bought. We know the final score (0.99464 private, public 1st) and nothing about how much the dictionary added. The README also admits a shortcut: merging the two dictionaries "is not 100% correct as it doesn't care about key duplication, but that's what I did at the time."

## Russian 2nd place: Dmitriy Umerenkov, a convolutional translator fed more data

Dmitriy Umerenkov's [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43917) is the most quantitative in either competition. He also treated the task as translation, but with Facebook's [fairseq](https://github.com/facebookresearch/fairseq) fully convolutional sequence model, using "en-fr architecture described in" [Gehring et al., ConvS2S](https://arxiv.org/abs/1705.03122). A convolutional seq2seq replaces the recurrent network with stacked convolutions, which train much faster on a GPU because every position is processed in parallel.

![Russian 2nd place data recipe: copies thinned to 10%, digits kept as single symbols](/imgs/blogs/kaggle-text-normalization-challenge-solutions-9.webp)

The figure shows the two data decisions that defined his system. First, subsampling: "I used 8 files from full Russian data set ... including all non-self tokens and 10% of self tokens. Total size of training set was about 5M examples." Keeping every token that changes and only one in ten that does not rebalances the data toward the hard cases. Second, the input vocabulary: BPE (byte-pair encoding, which splits rare words into frequent pieces so the model never meets a fully unknown word) with "a 20K BPE dictionary for source items, taking care not to include any digits in BPE." Keeping digits as single symbols means "2017" always reaches the model as four separate digits, so the model can learn place value instead of memorising number chunks. The target side used about 2K BPE pieces.

Training was "17 hours (13 epoch) on a single Tesla V100 (AWS p3.2xlarge instance)" and "did not converge fully as I was running out of time." No ensemble and "No post-processing was used on model output."

**Decision log, Russian 2nd (Dmitriy Umerenkov)**

| Step | What the writeup says |
| --- | --- |
| Observation | Error analysis: "The majority of errors I saw when doing error checking where due to wrong transliteration" |
| Hypothesis | A ConvS2S translator with more data will generalise (en-fr architecture) |
| Experiment | 8 public-corpus files, all changing tokens plus 10% of copies, about 5M examples; 20K source BPE without digits |
| Evidence | On English, retraining "with more data 3M examples - > 5.5M examples" moved the score "0.9875-> 0.9888" |
| Evidence | Surprise: after "spending all the time optimizing the model on English data", English scored 0.9890 while the Russian model "got 0.9928" |
| Decision | Ship a single model, no post-processing, not fully converged |

Where he disagreed with the winner: both used neural translation, but only the winner wrapped it in a dictionary. The gap (53.6 against 71.8 errors per 10,000) cannot be pinned on the dictionary alone, since architectures and data differ too, but it fits the idea that pure seq2seq leaves easy points on the table. And the same recipe scored 0.9890 in English, far below the English top 10.

## Russian 3rd place: Pavel Pleskov, a lookup table with a five-word memory

Pavel Pleskov titled his [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/44034) "rule-based system", and it is the purest example of the non-neural school. It starts from a public kernel: "I used statistical approach proposed by @ZFTurbo at the beginning of the competition". ZFTurbo himself finished 11th in Russian.

**The intuition.** If the training data has seen the exact phrase around a token before, copy what it said then. A token with two words on each side is usually unambiguous: "in 1990 the war" has only one plausible reading.

<figure class="blog-anim">
<svg viewBox="0 0 900 400" role="img" aria-label="A five-word window slides over a sentence; each target token is answered by a 5-word context, then a shorter context, then rules" style="width:100%;height:auto;max-width:880px">
<title id="tn1-title">Five-word context lookup with fallback</title>
<desc id="tn1-desc">A five-token window slides over an illustrative sentence. For the token 5 the full five-word context is found in the training table and the tile reads five. For km the five-word context is missing, so a shorter three-word context answers kilometers. For 2017 no context matches, so the rules fallback (num2words) answers twenty seventeen.</desc>
<style>
.tn1-tile{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.tn1-tok{font:600 17px ui-monospace,SFMono-Regular,Menlo,monospace;fill:var(--text-primary,#1f2937);text-anchor:middle}
.tn1-out{font:600 15px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle;opacity:0}
.tn1-lbl{font:500 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.tn1-row{font:500 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.tn1-box{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.tn1-hit{fill:var(--accent,#6366f1);opacity:0}
.tn1-miss{fill:#ef4444;opacity:0}
.tn1-win{fill:none;stroke:var(--accent,#6366f1);stroke-width:3}
@keyframes tn1-slide{0%,30%{transform:translateX(0)}33%,63%{transform:translateX(88px)}66%,100%{transform:translateX(264px)}}
@keyframes tn1-o1{0%,12%{opacity:0}18%,94%{opacity:1}100%{opacity:0}}
@keyframes tn1-o2{0%,48%{opacity:0}54%,94%{opacity:1}100%{opacity:0}}
@keyframes tn1-o3{0%,84%{opacity:0}89%,94%{opacity:1}100%{opacity:0}}
@keyframes tn1-h1{0%,4%{opacity:0}8%,26%{opacity:.25}30%,100%{opacity:0}}
@keyframes tn1-m1{0%,35%{opacity:0}38%,44%{opacity:.25}47%,67%{opacity:0}69%,73%{opacity:.25}75%,100%{opacity:0}}
@keyframes tn1-h2{0%,44%{opacity:0}47%,60%{opacity:.25}63%,100%{opacity:0}}
@keyframes tn1-m2{0%,74%{opacity:0}76%,79%{opacity:.25}81%,100%{opacity:0}}
@keyframes tn1-h3{0%,80%{opacity:0}83%,94%{opacity:.25}97%,100%{opacity:0}}
.tn1-mv{animation:tn1-slide 15s ease-in-out infinite}
.tn1-a1{animation:tn1-o1 15s ease-in-out infinite}
.tn1-a2{animation:tn1-o2 15s ease-in-out infinite}
.tn1-a3{animation:tn1-o3 15s ease-in-out infinite}
.tn1-b1{animation:tn1-h1 15s ease-in-out infinite}
.tn1-c1{animation:tn1-m1 15s ease-in-out infinite}
.tn1-b2{animation:tn1-h2 15s ease-in-out infinite}
.tn1-c2{animation:tn1-m2 15s ease-in-out infinite}
.tn1-b3{animation:tn1-h3 15s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.tn1-mv,.tn1-a1,.tn1-a2,.tn1-a3,.tn1-b1,.tn1-c1,.tn1-b2,.tn1-c2,.tn1-b3{animation:none}.tn1-a1,.tn1-a2,.tn1-a3{opacity:1}}
</style>
<text class="tn1-lbl" x="58" y="28">illustrative sentence, an English stand-in for Russian; the window = 2 words before, the target, 2 words after</text>
<rect class="tn1-tile" x="58" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="146" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="234" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="322" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="410" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="498" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="586" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="674" y="48" width="80" height="44" rx="6"/>
<rect class="tn1-tile" x="762" y="48" width="80" height="44" rx="6"/>
<text class="tn1-tok" x="98" y="76">we</text>
<text class="tn1-tok" x="186" y="76">ran</text>
<text class="tn1-tok" x="274" y="76">5</text>
<text class="tn1-tok" x="362" y="76">km</text>
<text class="tn1-tok" x="450" y="76">in</text>
<text class="tn1-tok" x="538" y="76">2017</text>
<text class="tn1-tok" x="626" y="76">with</text>
<text class="tn1-tok" x="714" y="76">dr</text>
<text class="tn1-tok" x="802" y="76">Lee</text>
<rect class="tn1-win tn1-mv" x="54" y="42" width="440" height="56" rx="9"/>
<text class="tn1-out tn1-a1" x="274" y="122">five</text>
<text class="tn1-out tn1-a2" x="362" y="122">kilometers</text>
<text class="tn1-out tn1-a3" x="538" y="122">twenty seventeen</text>
<text class="tn1-lbl" x="58" y="166">lookup order for the target token (training table built from the train file)</text>
<rect class="tn1-box" x="58" y="180" width="784" height="54" rx="8"/>
<rect class="tn1-hit tn1-b1" x="58" y="180" width="784" height="54" rx="8"/>
<rect class="tn1-miss tn1-c1" x="58" y="180" width="784" height="54" rx="8"/>
<text class="tn1-row" x="76" y="212">1. full 5-word context seen in train? e.g. "we ran 5 km in" gives 5 = five</text>
<rect class="tn1-box" x="58" y="244" width="784" height="54" rx="8"/>
<rect class="tn1-hit tn1-b2" x="58" y="244" width="784" height="54" rx="8"/>
<rect class="tn1-miss tn1-c2" x="58" y="244" width="784" height="54" rx="8"/>
<text class="tn1-row" x="76" y="276">2. else a shorter context: "5 km in" gives km = kilometers</text>
<rect class="tn1-box" x="58" y="308" width="784" height="54" rx="8"/>
<rect class="tn1-hit tn1-b3" x="58" y="308" width="784" height="54" rx="8"/>
<text class="tn1-row" x="76" y="340">3. else rules (num2words): 2017 = twenty seventeen</text>
<text class="tn1-lbl" x="58" y="388">highlight = the step that answers; red flash = context not found, fall back one step</text>
</svg>
<figcaption>Context lookup in the style of Pleskov (Russian 3rd, building on ZFTurbo's public baseline) and MKKK (Russian 20th): the window slides one target at a time; a seen 5-word context answers directly, otherwise a shorter context, otherwise the rules.</figcaption>
</figure>

The animation shows the lookup sliding across an illustrative sentence. For each target, the five-word window (two words before, the target, two words after) is checked against a table built from training data: "Looking for 5 word sequences from the test set - 2 words before and 2 after". If the 5-gram is known, its stored answer wins; if not, a shorter context is tried, and finally the rules take over. Pleskov also skipped "punctuation, dashes and some short words with almost disambiguous values".

The rules are the other half: parsing dates written either with a spelled-out Russian month or in numeric form such as "02.10.15", "Parsing URLs for 'easy' cases", "Parsing numbers like '978-5-104935-25-2' and using num2words package for all other cases", and a "custom dictionary for endings" such as the dollar sign or the Russian abbreviation for kilometres per hour. [num2words](https://github.com/savoirfairelinux/num2words) is a Python package that spells numbers in many languages.

**Decision log, Russian 3rd (Pavel Pleskov)**

| Step | What the writeup says |
| --- | --- |
| Observation | A public statistical baseline already works: "statistical approach proposed by @ZFTurbo" |
| Experiment | Widen the context: 5-word sequences, 2 before and 2 after |
| Experiment | Transliteration: phonetic mapping via the CMU dictionary "did not work out well"; the transliterate package "scored around 15% accuracy on the train set" |
| Evidence | "After adding 40+ rules manually on top of that I achieved 50% accuracy." |
| Decision | Rule system with num2words and a custom endings dictionary |

The disagreement with the top two is total: no neural network at all, and it finished 0.00013 behind the convolutional translator (73.1 against 71.8 errors per 10,000). In a field where neural models were the obvious fashion, a careful lookup plus rules was within 1.3 errors per 10,000 of second place.

### Transliteration: where the Russian points were lost

![Julius transliterated letter by letter with _trans suffixes; hand rules lift accuracy from 15% to 50%](/imgs/blogs/kaggle-text-normalization-challenge-solutions-10.webp)

The figure above shows why both the 2nd and 3rd places named transliteration as their worst problem. When a Russian sentence contains a Latin-script word like "Julius", the reference spells it out as Russian letters, letter by letter, each marked `_trans` (Cyrillic shown romanized in the figure). Which Cyrillic letter represents an English sound is a convention, not a rule, and the reference follows one specific system. Pleskov's numbers measure the difficulty: an off-the-shelf package got about 15% of these tokens right, and 40 hand rules lifted it to 50%. "Custom transliteration was my biggest pain." Umerenkov saw the same thing in his error analysis. Ksenia (17th, below) tried a neural transliterator and found its output "mostly correct, many of them didn't exactly match the target", which is the exact-match metric biting again.

## Build a baby version

Before the remaining writeups, here is the shape most English solutions share, as a toy you can run. It is **illustrative**, written for this post, and not any team's code. Layer 1 memorises spoken forms from training data keyed on the previous word, trusted only when confident. Layer 2 is regex rules that spell numbers. Anything left is copied.

```python
# Illustrative toy, not any team's code: a three-layer normalizer cascade.
import re
from collections import Counter, defaultdict

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

def cardinal(n):                      # 0..9999 is enough for the toy
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + cardinal(n % 100))
    return cardinal(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + cardinal(n % 1000))

def year(n):                          # 1990 -> nineteen ninety
    return cardinal(n // 100) + " " + cardinal(n % 100)

# Layer 1: memorise (prev word, token) -> spoken form from training pairs, with a confidence.
train = [("in", "1990", "nineteen ninety"), ("in", "1990", "nineteen ninety"),
         ("the", "dr", "doctor"), ("paid", "1990", "one thousand nine hundred ninety")]
table = defaultdict(Counter)
for prev, tok, out in train:
    table[(prev, tok)][out] += 1

def normalize(prev, tok, min_conf=0.9):
    seen = table.get((prev, tok))
    if seen:                                          # layer 1: confident lookup
        out, k = seen.most_common(1)[0]
        if k / sum(seen.values()) >= min_conf:
            return out, "lookup"
    if re.fullmatch(r"\d{4}", tok):                   # layer 2: regex rule
        return (year(int(tok)) if prev in {"in", "since", "by"} else cardinal(int(tok))), "rule"
    if re.fullmatch(r"\d+", tok):
        return cardinal(int(tok)), "rule"
    return "<self>", "copy"                           # layer 3 here: copy unchanged

for prev, tok in [("in", "1990"), ("paid", "1990"), ("since", "2017"), ("for", "145"), ("the", "dr"), ("a", "tea")]:
    print(f"{prev:>5} {tok:>5} -> {normalize(prev, tok)}")

gold = ["<self>", "<self>", "three point five dollars", "<self>", "one hundred forty five", "grams"] + ["<self>"] * 4
pred = ["<self>", "<self>", "three point five dollars", "<self>", "one forty five", "g"] + ["<self>"] * 4
print("accuracy =", sum(g == p for g, p in zip(gold, pred)) / len(gold))
```

```console
   in  1990 -> ('nineteen ninety', 'lookup')
 paid  1990 -> ('one thousand nine hundred ninety', 'lookup')
since  2017 -> ('twenty seventeen', 'rule')
  for   145 -> ('one hundred forty five', 'rule')
  the    dr -> ('doctor', 'lookup')
    a   tea -> ('<self>', 'copy')
accuracy = 0.8
```

Notice how the toy fails in exactly the way the writeups describe. The year rule only fires after "in", "since" or "by"; a year after any other word becomes a cardinal. Real systems replaced that hand-written word list with a learned context classifier (kozub, alijs's LightGBM, InfiniteWing's extra model), which is the whole point of the 0.0015.

## Ranks 4 and beyond, grouped by approach

Every remaining writeup, grouped by family, with its own numbers.

### Cascades of lookup, rules and boosted trees

**alijs (English 4th, 0.99776).** The [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/writeups/alijs-4th-place-solution) describes three sequential layers, "each with different approach and tasks", where "each layer is run on top of previous layer's output".

![Three stacked sieves: confident lookup, regular expressions, LightGBM for ambiguous leftovers](/imgs/blogs/kaggle-text-normalization-challenge-solutions-7.webp)

Layer 1 of the sieve above: "I collected statistics from training data about possible transformations for each word, taking into account also it's preceding and following words. And I calculated 'confidence' level for each such transformation", used only "If statistical model was 'confident enough'". It catches plain words and rewrites like "dr" to "doctor". Layer 2: regular expressions for "dates, times, numbers, phones, URLs". Layer 3: "several LightGBM models for deciding on ambiguous cases", mostly binary choices "like whether 'x' transforms to 'x' or 'by' and whether '-' is '-' or 'to'". Because layer 1 sees context, it "even managed to handle some year vs 4-digit-number, cases which I missed in general." No per-layer scores were reported, and it was all built after he "started to look at this competition only week before the end". His regrets are the best part: "I've missed some trivial cases ... Like that 4 digits could actually be a number not a year", and "I also used too simple local validation and took some decisions based on public LB (which was only 1% of data!)." He finished public 3rd and private 4th.

**InfiniteWing (English 21st).** The [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43901) stacks four pieces on a public lookup kernel ("bigdata-trick-or-treat-lb-0-9954", whose title cites LB 0.9954). First, an XGBoost class predictor modelled on the public "XGboost With Context Label Data (ACC: 99.637%)" kernel. Second, an "extra xgboost model to predict a 4 digit number is 'DATE' or 'CARDINAL'", the 4-digit trap again. Third, hand-written normalisers for "MEASURE, DATE, MONEY, DECIMAL, CARDINAL, and DIGIT", each reaching "from 98.9% to 99.7% acc"; the decimal writer handles cases like "0.21 million" and a leading "." read as "point o two one". Fourth, an XGBoost for the binary "-" and ":" choice (dash or "to"), at "~98% precision and ~99.3% recall". What did not work: "my customized normalize function can't handle some rare case, such like Sept. 21th 2017."

**Yair Beer (English 14th, team The Beers; a comment, not counted as a writeup).** His comment in the same thread names three files: one for "the general class classifying", one for "the algorithms for each class", and "postfix.py for cases that were hand picked". The class model was a CNN with class accuracy "About 99.8%", and train and old-test mean errors of "about 0.007/0.03". His failure: "I had some overfitting in the numbers (deciding between cardinal, ordinal or date) and romans (deciding between cardinal and ordinal). I think it cost me a bit." His lesson in three words: "Always have evaluation".

**Tom Aarsen (claimed English 12th, UNVERIFIED).** His [README](https://github.com/tomaarsen/TTSTextNormalization) describes a gradient boosted tree that "classifies the token as one of 16 different types of tokens", then converts "based on the predicted token type", reporting "99.590%". The rank does not match the final leaderboard.

### Neural classifiers over transformation classes

**robertkag (English 19th, 0.99327).** Robert's [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/44049) (mirrored on [robert604.github.io](https://robert604.github.io/)) changes what a class means. Instead of the 16 given token types, "I categorized the dataset into about 40 classes where each class represents one type of transformation", sorted into "Same replace" (copy), "Single replace" (a dictionary lookup) and "Multi replace" (context decides, as in "st" to "saint" or "street"). Some patterns, such as "'19 July 1946'", are caught by regex and never reach the classifier.

![Output masking: invalid classes cannot win once valid ones get a large constant before softmax](/imgs/blogs/kaggle-text-normalization-challenge-solutions-12.webp)

The figure above shows his neatest trick (the probabilities are illustrative). Each token is split into up to 10 sub-tokens (words, numbers, punctuation), embedded together with a word2vec vector, and fed to "an LSTM based neural net" with an encoder, decoder and attention, written in PyTorch. Before the softmax, he adds "a large positive constant to the raw probabilities of the valid classes", so a class that cannot apply to this token can never win; he reports this "means an increase in classification accuracy". For imbalance, a second model updates on only a random percentage of the dominant class's tokens, and at inference "the predictions from the first model are used for 'same replacement', while predictions for all other classes are taken from the second model." Training: Adam, "A batch size of 64", "10 epochs", "about 6 hours to train two models on a GTX1060 gpu", validated on 20% of the data. Building the replacement dictionaries from the public GitHub data "was an improvement over making the dictionaries using only the train set". His regret: no time for fine-tuning.

### Neural seq2seq models that write the answer

**SVJ24 and DataGeek (English 50th; the post title says 54th).** Their [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/44019) rejects the given classes: "Rather than using the provided class variable we created our own regex based categorization", because "ordinal and cardinal are not very different and the underlying patterns can be easily learnt by a single model."

![Per-category local accuracy for the English 50th-place team, with electronic tokens at 79.23%](/imgs/blogs/kaggle-text-normalization-challenge-solutions-13.webp)

The chart above is their own per-category local validation. Tokens with digits go to a "character level 3 layer BLSTM encode decoder model"; letter-only abbreviations to a second one; proper nouns and "the rest" to further seq2seq models. Each token is fed with "previous two tokens and the next to tokens", capped at "10 + len(before token) + 10" characters. Punctuation and 50K clean words (from the NLTK Brown corpus and the Stanford treebank) are copied. Electronic tokens (URLs) used rules only and scored 79.23%, far below everything else. Two lessons from them: "with more epochs the accuracy continued to increase", and "training on similar tokens speeds up the training compared to handling all tokens at one go." The whole system took "5-6 days".

**AInstein (Russian 6th, 0.99212).** Subhojeet Pramanik and Aman Hussain's [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43926) uses a gate before a neural writer.

![Russian 6th place: an XGBoost change gate in front of a memory-network seq2seq](/imgs/blogs/kaggle-text-normalization-challenge-solutions-11.webp)

As drawn above, an XGBoost model looks at "a word and 2 context words to the left and right" and decides "whether the word needs to be changed or not". Only tokens that need changing reach a seq2seq model with "a memory augmented neural network as its core architecture", a Differentiable Neural Computer (DNC: a recurrent network with an external memory it learns to read and write). Its input is a character sequence in the format of the Sproat and Jaitly paper. It "trained for 4 epochs on Tesla K80 Google Cloud GPU using the Google Free Tier" with "the exact same parameters as specified in the original research paper". Their own diagnosis of the slide from public 3rd to private 6th: "We could not complete the hyper parameter optimization for the seq2seq Layer due to unavailability of resources".

**Ksenia (Russian 17th).** Her description sits in the [Sharing solutions? thread](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43912). XGBoost predicts token classes, with one new class added: she "changed PLAIN --> TRANS for transliteration tokens (using regex)". Then "separate RNNs for ordinals, cardinals, dates and measures", each a seq2seq trained on trigrams (the token plus one neighbour on each side) with "2x128 hidden layers" and SGD. The clever move is number factorisation: she "translated numbers to english ones as english and russian factorization are very similar and trained RNNs on modified input", which "eliminated errors when NN got numbers incorrectly". The date RNN "got almost all endings correctly". Static dictionaries and fixed rules handled LETTERS, TELEPHONE and some PLAIN tokens. What failed: neural transliteration (close but not exact) and hyperparameter tuning, which "didn't help much".

### Lookup and rules only

**MKKK-WeOnlySpeakChinese (Russian 20th, 0.98590).** The [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43880) is titled, in effect, "n-gram works even for non-Russian speakers", and the team is exactly that. "We used ngram and that's all we have": a 1-gram baseline and a 2-gram to 5-gram lookup, both built from training plus the public corpus ([code](https://github.com/Shujian2015/kaggle-text-norm-ru)). They tried it on English: "Does not as good as in Ru." Their rationale for Russian: "there are a lot of error in the dataset so I believe using n-gram is good for Ru."

**Daaaaaan (Russian 13th; a comment, not counted as a writeup).** In the same thread he "tried to see if I could hard-code the entire thing without machine-learning techniques", and found the hardest part was "choosing when to put a date in the nominative or genitive", the case-ending problem that a translator learns from data.

## The technique matrix

![Technique matrix of 13 teams against 8 techniques](/imgs/blogs/kaggle-text-normalization-challenge-solutions-14.webp)

The matrix above puts every team with a described method in one grid (filled = used, empty = not used, ? = not stated). Three readings stand out. **Rules are everywhere:** 9 of 13 teams wrote hand rules or regex, including teams that also ran neural models; only the two pure translators and the n-gram team avoided them. **Context is close behind** (8 of 13 confirmed, and nobody is confirmed to have ignored it), which is the 4-digit lesson generalised. **Seq2seq that writes the whole answer** appears in 5 of 13, concentrated in Russian, where case endings make a "classify then format" design painful. The one competition with a neural winner is the one where rules were hardest to write.

## What did not work

Aggregated from the writeups, with who reported each:

| What failed | Who reported it | Their words or numbers |
| --- | --- | --- |
| Trusting the public leaderboard | alijs (EN 4th); sergey.kozub (EN 1st) flagged the risk | public LB "was only 1% of data!"; "one could easily overfit when looking just at LB score" |
| 4-digit tokens assumed to be years | alijs (EN 4th); Yair Beer (EN 14th) | "4 digits could actually be a number not a year"; "overfitting in the numbers (deciding between cardinal, ordinal or date)" |
| Phonetic transliteration via the CMU dictionary | Pavel Pleskov (RU 3rd) | "only 134,000 words) it did not work out well" |
| Neural transliteration | Ksenia (RU 17th) | "mostly correct, many of them didn't exactly match the target" |
| Rare date formats in hand normalisers | InfiniteWing (EN 21st) | "can't handle some rare case, such like Sept. 21th 2017" |
| Rules for URLs | SVJ24 and DataGeek (EN 50th) | Electronic category 79.23% against 98% to 100% elsewhere |
| Under-trained models | Umerenkov (RU 2nd), SVJ24 (EN 50th), AInstein (RU 6th) | "did not converge fully"; "with more epochs the accuracy continued to increase"; hyperparameter search not finished |
| Tuning on one language and porting | Umerenkov (RU 2nd) | English 0.9890 after "spending all the time optimizing the model on English data" |
| N-gram lookup on English | MKKK (RU 20th) | "Does not as good as in Ru." |

## Lessons that transfer

1. **Decide what not to change first.** Strong systems filtered copies early (AInstein's gate, Umerenkov's 10% subsample, alijs's confident lookup) or overrode the model when a token has one known answer (Zubr's dictionary).
2. **Context is worth more than model choice in English.** kozub's context layer bought 0.0015, more than the whole top-10 spread. If a token's reading depends on its neighbours, give the model the neighbours before you give it more capacity.
3. **Wrap a neural generator in deterministic guards.** The Russian winner is seq2seq plus copy-on-unknown plus a single-answer dictionary.
4. **Match the language to the architecture.** English, with simple number grammar, rewarded classify-then-format; Russian, with case endings, rewarded translators. The same ConvS2S that placed 2nd in Russian scored 0.9890 in English.
5. **Expect one stubborn hard case per language and measure it separately.** Transliteration in Russian (15% to 50% with hand rules), URLs in English (79.23%). Per-category validation, as SVJ24 reported, points the effort at the right place.
6. **When the leaderboard is tiny or broken, build your own validation.** The stage-2 public board was about 1% of the data. Two writeups that leaned on it said so as their main regret or risk.

### If you enter a competition like this

- Split validation by sentence, and include tokens unseen in training so your validation feels as hard as a fresh test.
- Report accuracy per class or per category, not only overall; the hard tail is invisible in a 0.997 average.
- Build the copy decision first, as a dedicated gate or confidence threshold.
- Give every model at least one word of context on each side; check the 4-digit, "x", "-" and "st" cases by hand.
- If you generate text with a neural model, add copy-on-unknown and a single-answer dictionary on top.
- Read the external-data rules and leak threads early; here the public corpus was allowed and decisive.

Same-wave siblings "TensorFlow Speech Commands", "Freesound 2018" and "Freesound 2019" move from text to sound. For where a normalizer's output goes next, see [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment) and [the Whisper deep dive](/blog/machine-learning/speech-to-text/whisper-under-the-hood).

## References

**Competition**

- [Text Normalization Challenge, English Language (Kaggle)](https://www.kaggle.com/competitions/text-normalization-challenge-english-language)
- [Text Normalization Challenge, Russian Language (Kaggle)](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language)
- [Evaluation page (English)](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/overview/evaluation)
- [English forum: "Leakage?" (topic 39112)](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/39112)
- [English forum: early leakage score (topic 39485)](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/39485)
- [Russian forum: test set overlap and two-stage decision (topic 39815)](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/39815)
- [Russian forum: stage-2 schedule (topic 42505)](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/42505)
- [Russian forum: official external data thread (topic 39122)](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/39122)

**Writeups by rank, English**

- 1st, sergey.kozub: [comment 247080](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963#247080) and [comment 247209](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963#247209)
- 4th, alijs: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/writeups/alijs-4th-place-solution) ([forum topic 43963](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963))
- 14th, Yair Beer (comment): [discussion 43901](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43901)
- 19th, robertkag: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/writeups/robertkag-19th-place-solution) ([forum topic 44049](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/44049)); [robert604.github.io](https://robert604.github.io/)
- 21st, InfiniteWing: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/writeups/infinitewing-21-solution) ([forum topic 43901](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43901))
- 50th, SVJ24 and DataGeek: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/writeups/svj24-datageek-seq2seq-solution-54th-place) ([forum topic 44019](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/44019))
- Claimed 12th, Tom Aarsen (UNVERIFIED): [TTSTextNormalization README](https://github.com/tomaarsen/TTSTextNormalization)

**Writeups by rank, Russian**

- 1st, Lesha u. Zubr: [github.com/amokeev/ru_norm_kaggle](https://github.com/amokeev/ru_norm_kaggle); [University of Stuttgart IMS](https://www.ims.uni-stuttgart.de/) news item, 2018-01-25
- 2nd, Dmitriy Umerenkov: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/writeups/dmitriy-umerenkov-2nd-place-solution-fully-convolu) ([forum topic 43917](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43917))
- 3rd, Pavel Pleskov: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/writeups/pavel-pleskov-3rd-place-rule-based-system) ([forum topic 44034](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/44034))
- 6th, AInstein: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/writeups/ainstein-6th-place-solution-differentiable-neural-) ([forum topic 43926](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43926))
- 13th, Daaaaaan (comment) and 17th, Ksenia: ["Sharing solutions?" thread, topic 43912](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43912)
- 20th, MKKK-WeOnlySpeakChinese: [writeup](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/writeups/mkkk-weonlyspeakchinese-n-gram-works-even-for-non-) ([forum topic 43880](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43880))

**Code**

- [amokeev/ru_norm_kaggle](https://github.com/amokeev/ru_norm_kaggle) (Russian 1st)
- [ppleskov/Text-Normalization-Challenge-Russian-Language](https://github.com/ppleskov/Text-Normalization-Challenge-Russian-Language) (Russian 3rd)
- [Shujian2015/kaggle-text-norm-ru](https://github.com/Shujian2015/kaggle-text-norm-ru) (Russian 20th)
- [robert604/text_normalization](https://github.com/robert604/text_normalization) (English 19th)
- [tomaarsen/TTSTextNormalization](https://github.com/tomaarsen/TTSTextNormalization) (claimed English 12th)
- [OpenNMT](https://opennmt.net/), [fairseq](https://github.com/facebookresearch/fairseq), [num2words](https://github.com/savoirfairelinux/num2words)

**Papers and other sources**

- Sproat and Jaitly, [RNN Approaches to Text Normalization: A Challenge](https://arxiv.org/abs/1611.00068) (the data's source paper)
- [rwsproat/text-normalization-data](https://github.com/rwsproat/text-normalization-data) (the public corpus)
- Gehring et al., [Convolutional Sequence to Sequence Learning](https://arxiv.org/abs/1705.03122) (ConvS2S, used by Russian 2nd)
