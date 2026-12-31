---
title: "Kaggle Bengali.AI Speech Recognition: why cleaning the labels beat every model choice"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 30 published writeups from Bengali.AI Speech Recognition (2023): 1,200 hours of crowdsourced Bengali read speech, a test set from 17 unseen domains, and how the top teams won by filtering noisy transcripts, fine-tuning Whisper or wav2vec2, decoding with n-gram language models and putting the punctuation back."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "speech", "asr", "whisper", "wav2vec2", "ctc", "kenlm", "label-noise", "bengali"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 57
---

> **TL;DR.** Bengali.AI Speech Recognition (July 17 to October 17, 2023, 744 teams, USD 53,000) gave competitors about 1,200 hours of Bengali sentences read aloud by about 24,000 volunteers into their phones, and tested them on about 20 hours from 18 domains (TV drama, audiobooks, talk shows, sermons, online classes), 17 of which never appear in training. The score was word error rate, averaged per domain. **chimege won (private WER 0.372, 0.040 ahead of 2nd)** with a single Whisper-medium, a new Bengali tokenizer, three rounds of throwing away training clips the model could not transcribe, pseudo-labelled YouTube audio, and four punctuation models. All ten teams we cover in depth cleaned the labels; they disagreed only on where to cut. **The lesson:** when the training transcripts are noisy and the test audio is foreign, the decisive work happens in the data and in the text around the model, not in the model.

The recipe strip below is the series' running summary, filled with the winner's choices. Five slots look like a strong 2023 ASR baseline. The **Labels** slot is what separated first from second, and the **Inference** slot hides a second surprise: a text model that only adds commas and full stops was worth more than any acoustic trick.

![Rank 1 recipe strip: six slots from front end to inference filled with chimege's choices for Bengali.AI Speech Recognition](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-2.webp)

**30 writeups found, all covered.** Ten get full sections: ranks 1 to 5, 7 and 10, plus ranks 11, 14 and 17, because ranks 6 (Jonatas Grosman), 8 (Darragh & Dieter) and 9 (depressed engineer) published nothing we could find. The other twenty get a technique paragraph each. If spectrograms are new to you, start with the series opener, [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work), and the primer on [representing sound as waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception). This post is the third speech entry, after [TensorFlow Speech Commands](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions) (12 words) and [Text Normalization](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions) (the text side of speech).

## 1. The task by ear

Picture a court stenographer trained for a year in one quiet room, listening to volunteers read printed sentences slowly into a microphone. On the first day of the real job, they are sent to transcribe a soap opera with background music, a preacher in a reverberant hall, a talk show where people interrupt each other, and an online lecture over a bad laptop microphone. They know the language perfectly. They have never heard it spoken like this.

That is the competition. **Automatic speech recognition (ASR)** means turning audio of someone talking into the words they said. The input is a recording; the output is a sentence of Bengali text, with punctuation.

![Sound card: a short clean training clip of one person reading into a phone versus a longer test clip from an unseen domain with a music bed, room noise and a second voice](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-1.webp)

The sound card above is the key picture. A **spectrogram** is a picture of sound: time runs left to right, pitch runs bottom to top, and darkness means loudness. Speech shows up as a stack of horizontal stripes (the harmonics of the voice) that bend as the pitch moves and break wherever there is a consonant or a pause. Left: a training clip from **MaCro**, the crowdsourced set (one reader, one phone, a quiet room, a few seconds). Right: a test clip from one of the unseen domains, where steady horizontal bands of music sit on top of the speech, room noise fills the gaps, and a second voice overlaps the first. The words are the same language. The picture is not.

The numbers behind the card, from the competition pages:

| | Training | Test |
|---|---|---|
| Size | about 1,200 hours from about 24,000 people (paper: 1,177.94 h, 22,645 speakers) | about 20 hours, almost 8,000 MP3 files (an average of about 9 s each) |
| Source | volunteers in India and Bangladesh reading sentences | 18 domains, 17 out-of-distribution |
| Labels | `split=train`: cleaned by an algorithm; `split=valid`: reviewed by people | normalized with `bnUnicodeNormalizer` |
| Format | read speech | 32 kHz, 48 kbps, mono MP3 |

The host's [dataset paper, OOD-Speech](https://arxiv.org/abs/2305.09688), describes the 17 test sources (TV drama, audiobooks, talk shows, online classes, Islamic sermons among them). The data page warned that the private test could hold domains absent from the public test, and gave one example clip per domain in an `examples/` folder.

## 2. What made it hard

Three facts decided this competition, and every top writeup is an answer to one of them.

**The training transcripts were noisy.** Only the `valid` split was checked by people. The `train` split was "algorithmically cleaned", which in practice meant many clips whose transcript did not match the audio: a reader skipped a word, read a different sentence, or submitted near-silence. A model trained on wrong transcripts learns to be wrong. The winner's writeup says it in one line: Whisper "is very sensitive to the annotation noise. So fixing the annotation noise, is the most crucial part of this competition." Halfway through, the host released per-clip quality metadata ([topic 433469](https://www.kaggle.com/competitions/bengaliai-speech/discussion/433469)): the word error rate of two reference recognizers on each clip (`ykg_wer` from a public "YellowKing" model, `ggl_wer` from Google's), a predicted audio quality score `mos_pred` (MOS means mean opinion score, a 1 to 5 rating of how good audio sounds), and per-speaker error rates. Most teams used it.

![The cleaning ruler: each top team's cut on the per-clip WER axis, from chimege keeping only clips under 15% to Camphora keeping clips under 75%](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-5.webp)

The ruler above lines up every team's cut on one axis. Read it as "how much of a reference model's disagreement with the label are you willing to tolerate before you call the label wrong?" chimege kept only clips its own model transcribed at under 15% WER; Camphora kept anything under 75% according to a model trained on the reviewed split; benedikt.d and Bengal Tigers dropped above 50%; qdv206 and hanx cut by fraction (worst 10%, best 70%). The illustrative histogram behind the ticks shows why any cut helps: most clips cluster at low error, and a long right tail is mostly bad labels.

**The test audio came from somewhere else.** A model that has only heard read speech has never heard music under a voice, laughter, a crowd, or a speaker who mumbles. Teams attacked this from both ends: bring the training audio closer to the test (augmentation, external corpora, YouTube), or bring the test audio closer to training (denoising). The first worked. The second mostly did not (section 7).

**Clip length did not match.** Several winners noticed that training clips were short single sentences while test clips ran longer. qdv206 (2nd) concatenated short clips "to make length distribution of training set closer to OOD test set"; chimege merged short clips into about 70,000 long ones; DarioAr's handling of clips over 30 seconds was worth 0.05 WER on its own. Long audio also has to be cut into windows at inference, which the animation in section 5 shows.

How foreign is "foreign"? The dataset paper publishes baseline word error rates per test domain, which is the closest thing to a map of where the competition was hard. Its Wav2Vec2 baseline (trained on OpenSLR, fine-tuned on part of the reviewed MaCro split) scored 0.38 on in-distribution MaCro test audio, 0.80 on stage drama and on adverts, and 0.74 on cartoons. A Whisper-small baseline in the same table is better on 16 of the 18 rows (all except news and Puthi literature), although the paper's prose does not discuss it.

![Dot plot of word error rate per test domain for the dataset paper's Wav2Vec2 and Whisper-small baselines; Whisper-small is better everywhere except news presentation and Puthi literature](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-21.webp)

The plot is a hint the winners could have read on day one: the gap between the two model families is largest where the audio is least like reading (poem recital 0.71 against 0.38, stage drama 0.80 against 0.58). The same paper reports that the out-of-domain test clips average 17.82 seconds and 34.42 words, against 4.35 seconds for MaCro training clips, and that 28.03% of their words are out of vocabulary. Those three numbers are the reason for clip merging, long-form decoding and large language models later in this post. The paper's split is not necessarily the same files as Kaggle's public and private test, so read it as a guide, not as a leaderboard.

The constraints that did *not* bite are worth listing too, because they shaped what was possible:

| Assumption a newcomer brings | Reality in this competition |
|---|---|
| Inference time is the tight budget | 9 hours on GPU or CPU, internet off; Kaggle's RAM ran out first for big language models |
| Pretrained models are banned | Freely available pretrained models and external data were allowed, so everybody started from a checkpoint |
| The metric ignores punctuation | It scores raw punctuated text, so a missing full stop is a wrong word |
| Shake-up will be large with 17 unseen domains | Low: only one team entered the top 10 from outside it |

## 3. The metric on a toy example

The score is **word error rate (WER)**: how many word edits it takes to turn your sentence into the reference sentence, divided by the number of reference words. Lower is better. An edit is a substitution (wrong word), a deletion (missed word) or an insertion (extra word):

$$\text{WER} = \frac{S + D + I}{N}$$

where $S$, $D$, $I$ count substitutions, deletions and insertions, and $N$ is the number of words in the reference. Two twists make this competition's version special. First, WER is computed per utterance, averaged within each domain weighted by word count, and then the domain averages are averaged **without** weights, so a small domain counts as much as a big one. Second, words are whatever sits between spaces, so a Bengali full stop (the dari, `।`) glued to the last word turns a correct word into a substitution if you leave it off.

![Worked WER example: three utterances in two domains, deletions and substitutions marked, with punctuation errors highlighted and the domain-averaged score](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-3.webp)

The toy above uses English stand-ins (a period plays the dari). In the audiobook domain, "we will go to the market tomorrow." becomes "we will go to market tomorrow": one deletion (*the*) and one substitution (*tomorrow.* became *tomorrow*), 2 errors in 7 words. "she sings well" is perfect. Weighted by words, the audiobook domain scores (2 + 0) / (7 + 3) = 0.20. In the TV drama domain, "where are you going?" becomes "where you going": one deletion and one punctuation substitution, 2 / 4 = 0.50. The final score is (0.20 + 0.50) / 2 = **0.35**. Pooled over all 14 words it would be 4 / 14 = 0.286; the per-domain average punishes a hard small domain harder. And notice: half of the errors are missing punctuation.

```python
# Illustrative toy: the competition metric (per-utterance WER,
# word-weighted mean per domain, unweighted mean over domains).
from collections import defaultdict

def word_errors(ref: str, hyp: str) -> int:
    """Levenshtein distance over whitespace-split words."""
    r, h = ref.split(), hyp.split()
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1,          # deletion
                         cur[j - 1] + 1,       # insertion
                         prev[j - 1] + (r[i - 1] != h[j - 1]))  # substitution
        prev = cur
    return prev[-1]

def competition_score(rows):
    errs, words = defaultdict(int), defaultdict(int)
    for domain, ref, hyp in rows:
        n = len(ref.split())
        # WER per utterance, weighted by its word count == errors / words
        errs[domain] += word_errors(ref, hyp)
        words[domain] += n
    per_domain = {d: errs[d] / words[d] for d in errs}
    return per_domain, sum(per_domain.values()) / len(per_domain)

rows = [
    ("audiobook", "we will go to the market tomorrow.", "we will go to market tomorrow"),
    ("audiobook", "she sings well", "she sings well"),
    ("tv_drama",  "where are you going?", "where you going"),
]
fixed = [(d, r, h + ("." if r.endswith(".") else "?" if r.endswith("?") else ""))
         for d, r, h in rows]
for name, data in [("raw output", rows), ("punctuation restored", fixed)]:
    per_domain, score = competition_score(data)
    print(f"{name:22s}", {d: round(v, 3) for d, v in per_domain.items()}, "score", round(score, 3))
```

```console
raw output             {'audiobook': 0.2, 'tv_drama': 0.5} score 0.35
punctuation restored   {'audiobook': 0.1, 'tv_drama': 0.25} score 0.175
```

Putting the two punctuation marks back halves the toy score, from 0.35 to 0.175. The real gains were smaller but still large: the top writeups report 0.012 to 0.035 WER from punctuation alone, more than most acoustic changes. The official reference code is `jiwer.wer` per domain group followed by `.mean()` ([evaluation page](https://www.kaggle.com/competitions/bengaliai-speech/overview/evaluation)).

## 4. Two camps: CTC with an n-gram, or Whisper

Every top solution started from a pretrained speech model and fine-tuned it. They split into two families, and it helps to see both before the scorecard.

![Two camps: a wav2vec2 CTC model emitting one character or blank per frame, collapsed and rescored by an n-gram language model, versus Whisper writing the sentence token by token](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-4.webp)

**wav2vec2 + CTC + KenLM** (ranks 2, 3, 4, 5, 7, 11, 14, 17). Think of a court reporter who writes one letter (or a "nothing" mark) for every 20 milliseconds of audio, then tidies up: repeated letters are merged, the "nothing" marks are deleted. That tidy-up rule is **CTC** (connectionist temporal classification), and the model underneath is **wav2vec2**, a network pretrained to understand raw audio by predicting masked pieces of it. Because each frame is guessed almost independently, the raw output misspells; so the decoder runs a beam search that also asks an **n-gram language model** (a table of how often each run of 5 or 6 words appears in a big text corpus; **KenLM** is the standard tool) which spelling is more plausible. Most of this camp started from `ai4bharat/indicwav2vec_v1_bengali` (called IndicWav2Vec below), a wav2vec2 already fine-tuned on Bengali. The [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment) primer covers the alignment math.

```python
# Illustrative toy: how a CTC model turns per-frame guesses into text.
BLANK = "_"

def ctc_collapse(frames: list[str]) -> str:
    out, last = [], None
    for ch in frames:
        if ch != last and ch != BLANK:   # merge repeats, then drop blanks
            out.append(ch)
        last = ch
    return "".join(out)

# one character (or blank) per ~20 ms frame
frames = list("__mm_aa_rr__k_ee_t__")
print(ctc_collapse(frames))
# a blank between two identical letters keeps both: "l_l" -> "ll"
print(ctc_collapse(list("_bal_l_oo_on_")))
# without the blank, the double letter is lost
print(ctc_collapse(list("_ballloon_")))
```

```console
market
balloon
balon
```

**Whisper seq2seq** (ranks 1 and 10). Whisper is OpenAI's encoder-decoder speech model: the encoder reads a 30-second log-mel spectrogram, and the decoder writes the sentence one token at a time, each token conditioned on the ones before, like a language model that can hear. There is no per-frame alignment and no separate n-gram model; the decoder is its own language model. The trade-off is that it is slower, it can hallucinate fluent text when the audio is unclear, and, per the winner, it "is very sensitive to the annotation noise". The [Whisper under the hood](/blog/machine-learning/speech-to-text/whisper-under-the-hood) post explains the architecture.

| | wav2vec2 + CTC + KenLM | Whisper seq2seq |
|---|---|---|
| Who | 2, 3, 4, 5, 7, 11, 14, 17 | 1, 10 |
| Output per step | one character per frame | one token per decoder step |
| Spelling fixed by | external n-gram language model in beam search | its own decoder |
| Main cost at inference | RAM for a multi-GB n-gram | time for autoregressive beam search |
| Punctuation | usually a separate model (ktr put it in the vocabulary) | separate model (1st) |
| Weakness exposed here | misspells out-of-vocabulary words | learns label noise, needs long-form handling |

## 5. The scorecard

| Rank | Team | Private WER | Public rank (WER) | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | chimege | 0.372 | 1 (0.312) | Whisper | 3-round WER < 15% filtering, YouTube pseudo-labels, 12k tokenizer, 4x punctuation | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution) |
| 2 | qdv206 | 0.412 | 2 (0.328) | CTC + 6-gram | augmentation by speech type, concat, drop worst 10% | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution) |
| 3 | Camphora | 0.418 | 4 (0.345) | CTC + 5-gram | valid-split model filters train split, gated Demucs | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution) |
| 4 | hanx | 0.422 | 6 (0.351) | CTC (xls-r-1b) + 6/7-gram | composite segment and concat augmentation, best 70% | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hanx-4th-place-solution) |
| 5 | benedikt.d | 0.429 | 3 (0.344) | CTC + 5-gram | MOS + WER cleaning; hidden-state concatenation ensemble | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/benedikt-d-5th-place-solution-ensembling-works) |
| 6 | Jonatas Grosman | 0.432 | 7 (0.353) | unknown | no writeup | no writeup |
| 7 | ktr | 0.436 | 5 (0.351) | CTC + 5-gram | punctuation in the CTC vocabulary, KenLM-score ensemble | [writeup (titled 8th)](https://www.kaggle.com/competitions/bengaliai-speech/writeups/ktr-8th-place-solution) |
| 8 | Darragh & Dieter | 0.439 | 8 (0.360) | unknown | no writeup | no writeup |
| 9 | depressed engineer | 0.440 | 9 (0.365) | unknown | no writeup | no writeup |
| 10 | DarioAr | 0.449 | 14 (0.380) | Whisper | metadata rule, paired clips, long-form decoding | [writeup (titled 11th)](https://www.kaggle.com/competitions/bengaliai-speech/writeups/darioar-11th-place-solution) |

Two things to read off the table. **Shake-up was low.** Only DarioAr entered the top 10 from outside (public 14 to private 10), and only DT_shakeup left it (public 10 to private 11). DT_shakeup's writeup gives a reason: local validation "grounded in annotated OOD examples, aligns well with the public LB." **Every score got worse by 0.05 to 0.07** from public to private (1st: 0.312 to 0.372, +0.060; 10th: 0.380 to 0.449, +0.069), consistent with the private test holding domains the public test did not. Two writeup titles do not match final ranks (ktr's says 8th, DarioAr's 11th); the host recap ([448502](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448502)) mentions disqualifications after the deadline, which would shift ranks by one, but no source ties the two together, so we leave the cause open.

Inference was a 9-hour code competition, and long test clips had to be cut into windows. The animation shows how the 2nd-place inference did it.

<figure class="blog-anim">
<svg viewBox="0 0 900 270" role="img" aria-label="A 14 second window slides along a 60 second clip in 5 second steps; its 6 second left edge and 3 second right edge are shaded lighter and discarded, and only the 5 second centre is kept, so transcribed words appear below one piece at a time" style="width:100%;height:auto;max-width:880px">
<style>
.a1-clip{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.a1-wave{stroke:var(--text-secondary,#6b7280);stroke-width:2;stroke-linecap:round}
.a1-lbl{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.a1-sub{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.a1-w{font:600 13px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.a1-chip{fill:var(--surface,#f3f4f6);stroke:var(--accent,#6366f1);stroke-width:1.5}
.a1-edge{fill:var(--accent,#6366f1);opacity:.16}
.a1-core{fill:var(--accent,#6366f1);opacity:.45}
.a1-frame{fill:none;stroke:var(--accent,#6366f1);stroke-width:2.5}
.a1-cover{fill:var(--background,#fff)}
@keyframes a1-slide{0%{transform:translateX(0)}92%{transform:translateX(715px)}100%{transform:translateX(715px)}}
.a1-mv{animation:a1-slide 14s steps(11,end) infinite}
@media (prefers-reduced-motion:reduce){.a1-mv{animation:none;transform:translateX(325px)}}
</style>
<text class="a1-lbl" x="40" y="40">60 s test clip</text>
<text class="a1-sub" x="40" y="58">window = 14 s, moves 5 s per step</text>
<rect class="a1-clip" x="40" y="70" width="780" height="50" rx="6"/>
<line class="a1-wave" x1="43" y1="90.0" x2="43" y2="100.0"/>
<line class="a1-wave" x1="49" y1="87.0" x2="49" y2="103.0"/>
<line class="a1-wave" x1="55" y1="92.0" x2="55" y2="98.0"/>
<line class="a1-wave" x1="61" y1="78.0" x2="61" y2="112.0"/>
<line class="a1-wave" x1="67" y1="84.0" x2="67" y2="106.0"/>
<line class="a1-wave" x1="73" y1="84.0" x2="73" y2="106.0"/>
<line class="a1-wave" x1="79" y1="90.0" x2="79" y2="100.0"/>
<line class="a1-wave" x1="85" y1="92.0" x2="85" y2="98.0"/>
<line class="a1-wave" x1="91" y1="92.0" x2="91" y2="98.0"/>
<line class="a1-wave" x1="97" y1="92.0" x2="97" y2="98.0"/>
<line class="a1-wave" x1="103" y1="84.0" x2="103" y2="106.0"/>
<line class="a1-wave" x1="109" y1="81.0" x2="109" y2="109.0"/>
<line class="a1-wave" x1="115" y1="87.0" x2="115" y2="103.0"/>
<line class="a1-wave" x1="121" y1="92.0" x2="121" y2="98.0"/>
<line class="a1-wave" x1="127" y1="90.0" x2="127" y2="100.0"/>
<line class="a1-wave" x1="133" y1="81.0" x2="133" y2="109.0"/>
<line class="a1-wave" x1="139" y1="81.0" x2="139" y2="109.0"/>
<line class="a1-wave" x1="145" y1="87.0" x2="145" y2="103.0"/>
<line class="a1-wave" x1="151" y1="87.0" x2="151" y2="103.0"/>
<line class="a1-wave" x1="157" y1="90.0" x2="157" y2="100.0"/>
<line class="a1-wave" x1="163" y1="92.0" x2="163" y2="98.0"/>
<line class="a1-wave" x1="169" y1="87.0" x2="169" y2="103.0"/>
<line class="a1-wave" x1="175" y1="90.0" x2="175" y2="100.0"/>
<line class="a1-wave" x1="181" y1="92.0" x2="181" y2="98.0"/>
<line class="a1-wave" x1="187" y1="78.0" x2="187" y2="112.0"/>
<line class="a1-wave" x1="193" y1="87.0" x2="193" y2="103.0"/>
<line class="a1-wave" x1="199" y1="87.0" x2="199" y2="103.0"/>
<line class="a1-wave" x1="205" y1="93.0" x2="205" y2="97.0"/>
<line class="a1-wave" x1="211" y1="93.0" x2="211" y2="97.0"/>
<line class="a1-wave" x1="217" y1="93.0" x2="217" y2="97.0"/>
<line class="a1-wave" x1="223" y1="93.0" x2="223" y2="97.0"/>
<line class="a1-wave" x1="229" y1="93.0" x2="229" y2="97.0"/>
<line class="a1-wave" x1="235" y1="93.0" x2="235" y2="97.0"/>
<line class="a1-wave" x1="241" y1="93.0" x2="241" y2="97.0"/>
<line class="a1-wave" x1="247" y1="90.0" x2="247" y2="100.0"/>
<line class="a1-wave" x1="253" y1="90.0" x2="253" y2="100.0"/>
<line class="a1-wave" x1="259" y1="87.0" x2="259" y2="103.0"/>
<line class="a1-wave" x1="265" y1="87.0" x2="265" y2="103.0"/>
<line class="a1-wave" x1="271" y1="78.0" x2="271" y2="112.0"/>
<line class="a1-wave" x1="277" y1="78.0" x2="277" y2="112.0"/>
<line class="a1-wave" x1="283" y1="87.0" x2="283" y2="103.0"/>
<line class="a1-wave" x1="289" y1="92.0" x2="289" y2="98.0"/>
<line class="a1-wave" x1="295" y1="81.0" x2="295" y2="109.0"/>
<line class="a1-wave" x1="301" y1="87.0" x2="301" y2="103.0"/>
<line class="a1-wave" x1="307" y1="78.0" x2="307" y2="112.0"/>
<line class="a1-wave" x1="313" y1="84.0" x2="313" y2="106.0"/>
<line class="a1-wave" x1="319" y1="81.0" x2="319" y2="109.0"/>
<line class="a1-wave" x1="325" y1="90.0" x2="325" y2="100.0"/>
<line class="a1-wave" x1="331" y1="90.0" x2="331" y2="100.0"/>
<line class="a1-wave" x1="337" y1="90.0" x2="337" y2="100.0"/>
<line class="a1-wave" x1="343" y1="84.0" x2="343" y2="106.0"/>
<line class="a1-wave" x1="349" y1="87.0" x2="349" y2="103.0"/>
<line class="a1-wave" x1="355" y1="92.0" x2="355" y2="98.0"/>
<line class="a1-wave" x1="361" y1="81.0" x2="361" y2="109.0"/>
<line class="a1-wave" x1="367" y1="87.0" x2="367" y2="103.0"/>
<line class="a1-wave" x1="373" y1="92.0" x2="373" y2="98.0"/>
<line class="a1-wave" x1="379" y1="87.0" x2="379" y2="103.0"/>
<line class="a1-wave" x1="385" y1="81.0" x2="385" y2="109.0"/>
<line class="a1-wave" x1="391" y1="78.0" x2="391" y2="112.0"/>
<line class="a1-wave" x1="397" y1="87.0" x2="397" y2="103.0"/>
<line class="a1-wave" x1="403" y1="93.0" x2="403" y2="97.0"/>
<line class="a1-wave" x1="409" y1="93.0" x2="409" y2="97.0"/>
<line class="a1-wave" x1="415" y1="93.0" x2="415" y2="97.0"/>
<line class="a1-wave" x1="421" y1="93.0" x2="421" y2="97.0"/>
<line class="a1-wave" x1="427" y1="93.0" x2="427" y2="97.0"/>
<line class="a1-wave" x1="433" y1="93.0" x2="433" y2="97.0"/>
<line class="a1-wave" x1="439" y1="93.0" x2="439" y2="97.0"/>
<line class="a1-wave" x1="445" y1="81.0" x2="445" y2="109.0"/>
<line class="a1-wave" x1="451" y1="90.0" x2="451" y2="100.0"/>
<line class="a1-wave" x1="457" y1="84.0" x2="457" y2="106.0"/>
<line class="a1-wave" x1="463" y1="84.0" x2="463" y2="106.0"/>
<line class="a1-wave" x1="469" y1="81.0" x2="469" y2="109.0"/>
<line class="a1-wave" x1="475" y1="87.0" x2="475" y2="103.0"/>
<line class="a1-wave" x1="481" y1="84.0" x2="481" y2="106.0"/>
<line class="a1-wave" x1="487" y1="84.0" x2="487" y2="106.0"/>
<line class="a1-wave" x1="493" y1="90.0" x2="493" y2="100.0"/>
<line class="a1-wave" x1="499" y1="90.0" x2="499" y2="100.0"/>
<line class="a1-wave" x1="505" y1="87.0" x2="505" y2="103.0"/>
<line class="a1-wave" x1="511" y1="87.0" x2="511" y2="103.0"/>
<line class="a1-wave" x1="517" y1="92.0" x2="517" y2="98.0"/>
<line class="a1-wave" x1="523" y1="92.0" x2="523" y2="98.0"/>
<line class="a1-wave" x1="529" y1="92.0" x2="529" y2="98.0"/>
<line class="a1-wave" x1="535" y1="84.0" x2="535" y2="106.0"/>
<line class="a1-wave" x1="541" y1="78.0" x2="541" y2="112.0"/>
<line class="a1-wave" x1="547" y1="87.0" x2="547" y2="103.0"/>
<line class="a1-wave" x1="553" y1="81.0" x2="553" y2="109.0"/>
<line class="a1-wave" x1="559" y1="81.0" x2="559" y2="109.0"/>
<line class="a1-wave" x1="565" y1="78.0" x2="565" y2="112.0"/>
<line class="a1-wave" x1="571" y1="84.0" x2="571" y2="106.0"/>
<line class="a1-wave" x1="577" y1="78.0" x2="577" y2="112.0"/>
<line class="a1-wave" x1="583" y1="87.0" x2="583" y2="103.0"/>
<line class="a1-wave" x1="589" y1="90.0" x2="589" y2="100.0"/>
<line class="a1-wave" x1="595" y1="78.0" x2="595" y2="112.0"/>
<line class="a1-wave" x1="601" y1="90.0" x2="601" y2="100.0"/>
<line class="a1-wave" x1="607" y1="93.0" x2="607" y2="97.0"/>
<line class="a1-wave" x1="613" y1="93.0" x2="613" y2="97.0"/>
<line class="a1-wave" x1="619" y1="93.0" x2="619" y2="97.0"/>
<line class="a1-wave" x1="625" y1="93.0" x2="625" y2="97.0"/>
<line class="a1-wave" x1="631" y1="93.0" x2="631" y2="97.0"/>
<line class="a1-wave" x1="637" y1="93.0" x2="637" y2="97.0"/>
<line class="a1-wave" x1="643" y1="92.0" x2="643" y2="98.0"/>
<line class="a1-wave" x1="649" y1="84.0" x2="649" y2="106.0"/>
<line class="a1-wave" x1="655" y1="90.0" x2="655" y2="100.0"/>
<line class="a1-wave" x1="661" y1="78.0" x2="661" y2="112.0"/>
<line class="a1-wave" x1="667" y1="78.0" x2="667" y2="112.0"/>
<line class="a1-wave" x1="673" y1="84.0" x2="673" y2="106.0"/>
<line class="a1-wave" x1="679" y1="87.0" x2="679" y2="103.0"/>
<line class="a1-wave" x1="685" y1="90.0" x2="685" y2="100.0"/>
<line class="a1-wave" x1="691" y1="87.0" x2="691" y2="103.0"/>
<line class="a1-wave" x1="697" y1="84.0" x2="697" y2="106.0"/>
<line class="a1-wave" x1="703" y1="78.0" x2="703" y2="112.0"/>
<line class="a1-wave" x1="709" y1="81.0" x2="709" y2="109.0"/>
<line class="a1-wave" x1="715" y1="87.0" x2="715" y2="103.0"/>
<line class="a1-wave" x1="721" y1="78.0" x2="721" y2="112.0"/>
<line class="a1-wave" x1="727" y1="81.0" x2="727" y2="109.0"/>
<line class="a1-wave" x1="733" y1="90.0" x2="733" y2="100.0"/>
<line class="a1-wave" x1="739" y1="87.0" x2="739" y2="103.0"/>
<line class="a1-wave" x1="745" y1="92.0" x2="745" y2="98.0"/>
<line class="a1-wave" x1="751" y1="92.0" x2="751" y2="98.0"/>
<line class="a1-wave" x1="757" y1="78.0" x2="757" y2="112.0"/>
<line class="a1-wave" x1="763" y1="90.0" x2="763" y2="100.0"/>
<line class="a1-wave" x1="769" y1="87.0" x2="769" y2="103.0"/>
<line class="a1-wave" x1="775" y1="81.0" x2="775" y2="109.0"/>
<line class="a1-wave" x1="781" y1="81.0" x2="781" y2="109.0"/>
<line class="a1-wave" x1="787" y1="90.0" x2="787" y2="100.0"/>
<line class="a1-wave" x1="793" y1="92.0" x2="793" y2="98.0"/>
<line class="a1-wave" x1="799" y1="87.0" x2="799" y2="103.0"/>
<line class="a1-wave" x1="805" y1="93.0" x2="805" y2="97.0"/>
<line class="a1-wave" x1="811" y1="93.0" x2="811" y2="97.0"/>
<line class="a1-wave" x1="817" y1="93.0" x2="817" y2="97.0"/>
<text class="a1-sub" x="40" y="136">0 s</text>
<text class="a1-sub" x="420" y="136">30 s</text>
<text class="a1-sub" x="790" y="136">60 s</text>
<g class="a1-mv">
<rect class="a1-edge" x="-38" y="64" width="78" height="62"/>
<rect class="a1-core" x="40" y="64" width="65" height="62"/>
<rect class="a1-edge" x="105" y="64" width="39" height="62"/>
<rect class="a1-frame" x="-38" y="64" width="182" height="62" rx="4"/>
</g>
<rect class="a1-chip" x="43" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="72.5" y="168">we</text>
<rect class="a1-chip" x="108" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="137.5" y="168">will</text>
<rect class="a1-chip" x="173" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="202.5" y="168">go</text>
<rect class="a1-chip" x="238" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="267.5" y="168">to</text>
<rect class="a1-chip" x="303" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="332.5" y="168">the</text>
<rect class="a1-chip" x="368" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="397.5" y="168">market</text>
<rect class="a1-chip" x="433" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="462.5" y="168">and</text>
<rect class="a1-chip" x="498" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="527.5" y="168">buy</text>
<rect class="a1-chip" x="563" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="592.5" y="168">rice</text>
<rect class="a1-chip" x="628" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="657.5" y="168">for</text>
<rect class="a1-chip" x="693" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="722.5" y="168">the</text>
<rect class="a1-chip" x="758" y="146" width="59" height="34" rx="6"/>
<text class="a1-w" x="787.5" y="168">night</text>
<g class="a1-mv">
<rect class="a1-cover" x="105" y="142" width="800" height="42"/>
</g>
<text class="a1-lbl" x="40" y="212">transcript, built from the kept centres only</text>
<rect class="a1-core" x="40" y="232" width="26" height="16"/>
<text class="a1-sub" x="72" y="245">kept centre, 5 s</text>
<rect class="a1-edge" x="200" y="232" width="26" height="16"/>
<text class="a1-sub" x="232" y="245">stride edges (6 s left, 3 s right): decoded twice, discarded</text>
</svg>
<figcaption>Long audio is cut into overlapping 14 s windows; the shaded edges (6 s left, 3 s right) are decoded twice and only the centre is kept, so no word is cut in half. Settings from the 2nd-place inference code; the winner used 20.1 s chunks.</figcaption>
</figure>

## 6. The winning solution: chimege (Whisper-medium, private 0.372)

### The idea in one sentence

Take the model that handles foreign-sounding audio best (Whisper), notice that its weakness is wrong transcripts, and spend the competition building a clean, large, long-clip training set for it.

### How it works

**Start clean, then let the model clean the rest.** Because "the competition dataset was not validated", the first model was trained only on OpenSLR 37 and 53 (public Bengali corpora), with normalized text, Bengali-digit sentences filtered out and punctuation removed, plus about 420,000 IndicCorp sentences turned into audio with Google text-to-speech. That model then transcribed MadASR, Shrutilipi, MaCro (the competition data) and Kathbath. Every clip where the model's transcript and the label disagreed by less than 15% WER went into the next training set. Repeat three times.

![Three rounds of the winner's filter: per-clip WER histograms with a fixed 15% cutoff, more clips passing each round as the model improves](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-6.webp)

The three panels show why the loop converges. The cutoff never moves. The model does: each round it gets better, so more correctly labelled clips fall under 15% and join the training set, which makes the next model better still. Wrongly labelled clips stay on the right of the line, because no amount of improvement makes a model agree with a transcript of a different sentence. After three rounds the model reached 8% WER on the MaCro valid split and about 0.380 on the public leaderboard.

**Make the clips long.** Most training clips were short; the team "merged some short audios to create around 70k longer audios". This taught Whisper to keep going through a long window instead of stopping after one sentence.

**Make Whisper fast on Bengali.** Whisper's original tokenizer was trained mostly on other languages, so Bengali text breaks into many tiny tokens and decoding is slow. The team trained a new 12,000-token Bengali tokenizer, which shortens every output sequence. With it they could run beam search with up to 8 beams on 20.1-second chunks "in less than 7 hours", inside the 9-hour limit. The final submission used 4 beams and `max_length` 260.

**Add audio from the wild.** They pseudo-labelled YouTube videos: run the current model on unlabelled Bengali audio, keep the transcripts as labels. YouTube contains the music, crowds and talk-show speech that MaCro lacks. They later published the cleaned and pseudo-labelled data ([topic 448110](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448110)).

**Put the punctuation back with text models.** Four token classifiers on `google/muril-base-cased` (a BERT pretrained on Indian languages), cut to 6, 8, 11 and 12 layers, each predicting whether a period, comma or question mark follows each word, trained on normalized IndicCorp v2 Bangla (batch 64, lr 2e-4, max sequence 512). Their predictions were combined.

Training ran on 8 RTX A6000 GPUs (48 GB each) with the Hugging Face trainer, batch 8, learning rate 1e-5, 50,000 steps. Augmentation: time and frequency masking on the spectrogram (SpecAugment), dithering, a 16 kHz to 8 kHz to 16 kHz resample round trip (which simulates a cheap phone line), and libsonic speed and pitch changes.

![The winner's public leaderboard staircase: filtering, long clips, YouTube pseudo-labels, four punctuation models, more YouTube; the punctuation step is the largest](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-7.webp)

The staircase is the whole story in five steps. Look at the tallest drop: the four punctuation models took the public score from about 0.360 to about 0.325, a 0.035 gain from a model that never hears audio.

### What the released artefacts add

The writeup is short. The team also published a [training-data dataset](https://www.kaggle.com/datasets/tugstugi/bengali-asr-data), a [long-audio dataset](https://www.kaggle.com/datasets/tugstugi/bengali-asr-long-data), the [weights](https://www.kaggle.com/datasets/tugstugi/bengali-ai-asr-submission) (with a trainer log) and the [inference notebook](https://www.kaggle.com/code/tugstugi/bengali-ai-asr-competition). No training code turned up. Adding up the duration column of the released CSVs gives sizes the writeup never states:

| Released file group | Clips | Hours |
|---|---|---|
| MaCro + MadASR, model agreement under 15% WER | 1,257,126 | 1,733.5 |
| Pseudo-labelled YouTube (the nine "wer10" files) | 286,125 | about 566 |
| Google TTS sentences | 427,821 | 441.8 |
| OpenSLR speech | 207,380 | 202.6 |
| Shrutilipi (the larger of two versions) | 133,568 | 200.0 |
| Kathbath train | 57,895 | 102.5 |
| OpenSLR TTS | 2,866 | 4.3 |
| Merged long clips (16.7 to 21.9 s, built from other material) | 69,074 | 362.4 |

![Bar chart of hours in the winner's released training files, led by filtered MaCro and MadASR, then YouTube pseudo-labels and Google TTS](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-16.webp)

The chart reframes the win. The competition's own read speech is about 1,178 hours (the dataset paper's figure); the filtered MaCro plus MadASR file alone is 1,733.5 hours, and the pseudo-labelled YouTube audio adds roughly another 566. The file names say "wer5", "wer10" and "wer15", but the writeup only explains the 15% filter, so treat the YouTube thresholds as undocumented. YouTube channel prefixes show where the audio came from: talk shows dominate (one prefix alone, ATN talk shows, is 286.8 hours), followed by regional speech, storytelling, film, poetry and children's channels. In a comment the team described the recipe plainly: pick Bengali channels such as news, cartoons and poetry, download everything, pseudo-label, split long audio with voice activity detection (webrtcvad) and keep segments of moderate length. The long-audio set was also mixed with background noise taken from MadASR, MaCro and Kathbath, at levels the team does not state.

**A contradiction worth knowing.** The writeup says 50,000 training steps. The `trainer_state.json` shipped with the weights shows a 25,000-step schedule with about 500 warmup steps, saved at step 20,000. A 50,000 total could include an earlier run used as the starting point, but nothing confirms that. The log also gives the only published training curve:

| Step | Eval WER (%) | Eval loss |
|---|---|---|
| 5,000 | 23.79 | 0.02067 |
| 10,000 | 20.88 | 0.01405 |
| 15,000 | 18.47 (best) | 0.00966 |
| 20,000 | 19.39 | 0.01206 |

The evaluation set behind it looks tiny (on the order of 128 clips, inferred from the logged runtime) and is not identified, so it cannot be compared with the 8% on MaCro valid. It does show that the curve was still noisy at the end: the last checkpoint is nearly a point worse than the best.

The tokenizer reply in the writeup thread is concrete. The stock Whisper tokenizer is character-level for low-resource languages, so the team trained a 12,000-token byte pair encoding (BPE) vocabulary for Bengali and overwrote tokens after position 10,000 in Whisper's table, keeping the model's embedding shape. The released vocabulary has about 11,700 Bengali-script entries starting near id 10,259, consistent with that description.

### The inference code, line by line

The notebook is short. Its transcription step is the standard Hugging Face pipeline (the notebook states no licence on its source; Kaggle's default for public notebooks is Apache 2.0, not verified here):

```python
pipe = pipeline(task="automatic-speech-recognition", model=MODEL, tokenizer=MODEL,
                chunk_length_s=CHUNK_LENGTH_S, device=0, batch_size=BATCH_SIZE)
pipe.model.config.forced_decoder_ids = pipe.tokenizer.get_decoder_prompt_ids(
    language="bn", task="transcribe")
texts = pipe(files, generate_kwargs={"max_length": 260, "num_beams": 4})
```

`chunk_length_s` is 20.1 and `BATCH_SIZE` is 4. No stride is passed, so the library default overlap applies; the writeup does not discuss it. The forced decoder ids pin the language to Bengali and the task to transcription, which removes Whisper's habit of guessing a language on noisy audio. There is no n-gram model and no denoiser.

Two things in the code are not in the writeup. First, a repetition filter for the classic Whisper loop, where the decoder repeats a word until it runs out of tokens:

```python
for word, count in uniq_word_counter.items():
    if count > max_count:          # max_count is 8
        words = [w for w in words if w != word]
```

It removes **every** occurrence of a word that appears more than 8 times, not just the excess. That is cheap insurance against a hallucinated loop, and a risk on a long clip where a common function word legitimately appears nine times.

Second, the punctuation ensemble averages the softmax outputs of the four MuRIL depths and then multiplies by hand-set class weights:

```python
PUNCT_WEIGHTS = [[1.0, 1.4, 1.0, 0.8]]      # none, danda, comma, question
logits = logits / len(models)               # logits are summed softmax outputs
logits *= torch.FloatTensor(PUNCT_WEIGHTS)
label_ids = torch.argmax(logits, dim=-1)
```

![Worked example of the punctuation class weights flipping a token from no mark to a danda, beside the repetition filter deleting all nine copies of a repeated word](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-17.webp)

The 1.4 on the danda (the Bengali full stop) pushes the model to end sentences more readily, and the 0.8 makes it shy about question marks. After decoding, a danda is appended if the output ends in no sentence mark at all. Both are pure metric engineering: each missed mark costs a whole word under WER.

The notebook's own Kaggle score is 0.313 public and 0.373 private, against 0.312 and 0.372 on the leaderboard, so the selected submission was presumably a slightly different run.

**Assessment.** The gain comes mostly from the data loop and the punctuation, in that order of durability. The writeup's ladder (about 0.380 after three filtering rounds, 0.370 with long clips, 0.360 with first YouTube labels, 0.325 with punctuation, 0.312 with more YouTube) is cumulative and public-only, with no ablation of any augmentation, the tokenizer or the ensemble depth, so no single component can be isolated. The filtering loop and the channel-scale pseudo-labelling transfer directly to any low-resource ASR project. The class weights and the more-than-8 rule are competition-specific and fragile. The expensive part is compute: eight RTX A6000 cards, with GPU hours unpublished. A [2025 paper on regional Bengali dialects](https://aclanthology.org/2025.ijcnlp-short.17/) later fine-tuned this model as a base, which is some evidence that the weights are useful outside the leaderboard. The bet differs from 2nd place in one sentence: chimege bought domain coverage with real audio from the wild, qdv206 tried to synthesise it with augmentation.

### Decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Competition labels not validated; Whisper is sensitive to label noise | Start from cleaner corpora | Initial model on OpenSLR + 420k TTS sentences, punctuation removed | not stated | Bootstrap on OpenSLR + TTS |
| 2 | External and competition transcripts are noisy | The model itself can filter them | Transcribe MadASR, Shrutilipi, MaCro, Kathbath; keep WER < 15%; retrain; 3 rounds | 8% WER on MaCro valid; public ~0.380 | Keep the iterative filter |
| 3 | Most training audio is short | Longer clips match long test audio | Merge short clips into ~70k long ones | public ~0.380 to ~0.370 | Keep |
| 4 | Original tokenizer slow on Bengali | A Bengali tokenizer shortens sequences and frees time | Train a 12k-vocabulary tokenizer | beam up to 8 at 20.1 s chunks in under 7 h | Keep (final beam 4) |
| 5 | Need more out-of-domain audio | YouTube adds the missing domains | Pseudo-label some YouTube videos | public ~0.360 | Keep, then scale |
| 6 | Metric scores punctuated text | Punctuation restoration lowers WER | Combine 4 MuRIL punctuation models | public ~0.360 to ~0.325 | Keep |
| 7 | More pseudo-data helped | Scale YouTube pseudo-labels | Add more YouTube | public 0.312, private 0.372 | Final |

Row 2 is the one to copy. A fixed threshold plus an improving model is a self-correcting filter: it needs no human, no extra metadata, and it gets more generous as it gets more trustworthy. Row 4 is the subtle one. A tokenizer change looks cosmetic, but on a 9-hour clock it bought beam width, and beam width buys accuracy. Row 6 is the cheapest win in the post and the one most teams discovered last. The notebook and weights are public ([inference notebook](https://www.kaggle.com/tugstugi/bengali-ai-asr-competition), [weights](https://www.kaggle.com/datasets/tugstugi/bengali-ai-asr-submission), [companion topic 447970](https://www.kaggle.com/competitions/bengaliai-speech/discussion/447970)); the winner did not report what failed.

## 7. Second and third place

### 2nd: qdv206 (IndicWav2Vec CTC + 6-gram, private 0.412)

A solo competitor, three components. **ASR:** IndicWav2Vec fine-tuned with CTC on competition data, Shrutilipi, MADASR and the few thousand ULCA samples still downloadable, feature encoder unfrozen ("Don't freeze feature encoder"), cosine schedule with warm restarts (5 epochs at peak 4e-5, 3 at 3e-5, 3 at 2e-5), SpecAugment with time-mask probability 0.1 and feature-mask probability 0.05. **Language model:** a 6-gram KenLM on IndicCorp V1 and V2, the Bharat Parallel Corpus, Samanantar, a Bengali poetry set, WMT News Crawl and a hate-speech corpus. **Punctuation:** `ai4bharat/IndicBERTv2-MLM-Sam-TLM` with an LSTM head predicting `।,?!`, 6 epochs, lr 3e-5, 15% token masking, 3 folds on 3 IndicCorp subsets, decoded with beam search.

![2nd place: heavy augmentation for read speech (time stretch, room reverb, noise and music at 5 to 30 dB) versus light for spontaneous speech, plus concatenating short clips](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-8.webp)

The figure shows the central insight. Read speech (the competition data, MADASR) is clean and slow, the opposite of the test, so it gets heavy augmentation: time stretch 0.8 to 2.0 (p 0.5), a simulated room (p 0.3), DNS Challenge noise or MUSAN music at 5 to 30 dB signal-to-noise ratio (lower dB means louder noise) or Gaussian noise (p 0.7), and gain of plus or minus 6 dB. Spontaneous speech (Shrutilipi, ULCA) already sounds like the test, so it gets lighter treatment. Short clips are concatenated so lengths match the test. Inference cuts audio into 14-second chunks with 6 and 3 seconds of overlap, as in the animation above.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Read speech vs spontaneous speech in training | Read speech needs heavier augmentation to look out-of-domain | Heavy audiomentations for read, light for spontaneous | not stated | Kept |
| 2 | Training clips shorter than test | Concatenation matches the length distribution | Randomly concatenate short samples | not stated | Kept |
| 3 | Noisy labels | Self-filtering after a first fit | Fit on all data, drop ~10% highest-WER samples | not stated | Kept |
| 4 | not stated | not stated | Unfrozen feature encoder, cosine restarts, SpecAugment | not stated | Kept |
| 5 | Metric counts punctuation | Separate punctuation model | IndicBERTv2 + LSTM, 3 folds, beam search | not stated | Kept |

The writeup gives no per-step numbers, so every Evidence cell is honestly empty. Where 2nd disagreed with 1st: it bet on CTC plus a big n-gram instead of Whisper, cleaned by fraction rather than threshold, and got its out-of-domain sound from augmentation instead of YouTube. The writeup links a [training repository](https://github.com/quangdao206/Kaggle_Bengali_Speech_Recognition_2nd_Place_Solution) that now returns "not found", so every training claim above rests on the writeup alone. The [inference notebook](https://www.kaggle.com/code/qdv206/2nd-place-bengali-speech-infer/) is still public and shows more than the writeup does. In the comment thread the author adds that training used V100 cards, that experiments ran on 30% of the data, and that the final full ASR run took about 5 days. On augmentation they say they cannot give exact numbers: the settings were reasoned from what the test sounds like (faster and slower speech, background noise), not searched.

The author kept `.` and `-` in the ASR vocabulary and explains why: without them a hyphenated word splits into two words and WER suffers. The notebook strips both before the punctuation model and puts them back only where that model predicts no mark:

```python
for word_idx, (word, punctuation) in enumerate(zip(full_text_tokens, new_labels)):
    if punctuation == "O":
        if word_idx in hyphen_cache:
            punctuation = "B-HYPHEN"
        elif word_idx in dot_cache:
            punctuation = "B-DOT"
    full_text = full_text + word + punctuation_dict[punctuation]
```

Read it as a priority rule. The punctuation model wins whenever it wants a mark; otherwise the acoustic model's hyphen or dot survives. The decoding side is a 6-gram `.binary` of 6.46 GB with a unigram list of about 4.5 million words, `alpha=0.5`, `beta=1.0` (language-model weight and word bonus) and beam width 1,024, over 14-second chunks with 6 and 3 seconds of stride. The notebook also trims leading and trailing zeros from each waveform and sets `ensemble = False`.

The punctuation stage is heavier than it sounds: three checkpoints of about 1.13 GB each, probabilities averaged, a two-layer LSTM residual head on IndicBERTv2, and a beam search of width 4 constrained to valid begin/inside tag sequences. The author credits the decoder and the head to solutions from a 2021 English essay-segmentation competition. The writeup calls these "3 folds on 3 IndicCorp subsets" while the file names suggest three seeds; the files cannot settle which.

**Assessment.** A solo second place from a conventional stack executed carefully. Nothing here has a published delta, so the split of the gain between augmentation, the 6-gram and punctuation is unknown. The transferable ideas are augmenting by speech type (strength chosen per source, not globally) and the hyphen/dot priority rule. The augmentation recipe is the most fragile part: it was chosen by reasoning about one test set and never ablated. Compared with 3rd place, the ASR keeps some punctuation itself instead of delegating all of it.

### 3rd: Camphora (IndicWav2Vec CTC + 5-gram, private 0.418)

Camphora used **only competition audio**, and made it trustworthy with a trick that resembles adversarial validation: train a model on the human-reviewed `valid` split, use it to transcribe the `train` split, and add back only samples whose WER is under 0.75; then retrain from scratch. About 70% of the competition data survived. The writeup's reason: "mindlessly fine-tuning a model with all the CD deteriorated its performance." The resulting baseline scored 0.405 public.

The language model was a 5-gram on competition text, IndicCorp v2, Common Voice, FLEURS, OpenSLR and OSCAR, because "many OOV words" (out-of-vocabulary: words the model never saw) appear in out-of-domain speech; it was about 0.01 better than the popular public LM from `arijitx/wav2vec2-xls-r-300m-bengali`. They sorted clips by length before batching, because "padding at the end of audios negatively affected CTC".

![3rd place Demucs gate: denoise the clip, decode both versions, and fall back to the raw audio when the denoised transcript has fewer tokens](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-9.webp)

They were the only top team to make denoising work, and the figure shows how. **Demucs**, a music source separation model, strips the music bed out of a clip. Sometimes it also strips speech. So they decode both the raw and the Demucs version at a cheap beam width of 10, and if the Demucs transcript has fewer words, speech was probably eaten and they use the raw one. The chosen audio is then decoded once more at beam width 768. Demucs gave +0.003; the fallback switch another +0.001. Punctuation came from XLM-RoBERTa large and base token classifiers trained on `train.csv` and IndicCorp v2 with the loss weight of the padding class set to 0.0, worth "more than 0.030".

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Fine-tuning on all competition data hurt | Train on the clean split first, then let it choose train samples | valid-split model, keep train WER < 0.75 | public 0.405 baseline | Kept (~70% of data) |
| 2 | Many OOV words out of domain | Large-text LM fixes OOV | 5-gram on large external text | ~0.01 better than the arijitx LM | Kept |
| 3 | End padding hurt CTC | Sort by length, pad dynamically | Sorted batches | faster and better (no number) | Kept |
| 4 | Noisy out-of-domain audio | Source separation denoises | Demucs on test audio | +0.003 | Kept |
| 5 | Demucs sometimes made audio worse | Fewer tokens signal damage | Decode both, fall back to raw | +0.001 | Kept |
| 6 | Metric counts punctuation | Token classifier between words | XLM-R, PAD loss weight 0 | > 0.030 | Kept |

Camphora is also the one top team that published something close to an ablation table. All rows are leaderboard improvements from the writeup, with no public/private split given:

| Change | Reported gain in WER |
|---|---|
| Own 5-gram instead of the public `arijitx` LM | about 0.01 |
| Demucs denoising | about 0.003 |
| Keep-or-skip gate on Demucs | about 0.001 |
| Punctuation model | more than 0.030 |

The punctuation model is worth ten times the denoiser. That ratio is the single most useful number in this team's writeup.

The code is public under the MIT licence: [CTC and LM](https://github.com/sagawatatsuya/BengaliAI_Speech_Recognition_3rd_solution), [punctuation](https://github.com/espritmirai/bengali-punctuation-model) and an [inference notebook](https://www.kaggle.com/code/takuji/3rd-place-solution?scriptVersionId=147177786). The gate is three lines:

```python
for id, before, after in zip(df_after["id"].values, df_before["sentence"].values,
                             df_after["sentence"].values):
    if len(after.split()) < len(before.split()):
        subprocess.run(f'cp /kaggle/input/bengaliai-speech/test_mp3s/{id}.mp3 '
                       f'./generated_audio/{id}.mp3', shell=True)
```

`before` is the raw-audio transcript and `after` the Demucs one. When Demucs yields fewer whitespace words, the raw MP3 overwrites the separated file, so the final pass reads it. Ties keep Demucs.

![Camphora's gate as the notebook runs it: raw audio decoded by one checkpoint, Demucs vocals by another, word counts compared, then a final wide-beam pass on the chosen audio](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-19.webp)

The figure shows a detail the writeup omits: in the current notebook the two gate passes load **different checkpoints** (`model_stage2.pth` for raw audio, `model_ver5_3_WER0.32805.pth` for Demucs and the final pass). The gate therefore compares two models as well as two audios, and raw-audio fallbacks are decoded by the second model. The attached checkpoint dataset was updated after the deadline, so the public notebook may differ from the scored version.

The training code has its own gaps. `stage2.py` slices both data frames to the first 1/20 of rows and sets 3 epochs, while the writeup and a comment say 10 epochs on 671,231 clips (28,855 reviewed plus 642,376 filtered). As published, the WER mask would not even match the sliced frame, so this looks like a debugging leftover and the script cannot reproduce the reported run. It does document the rest: learning rate 2e-4, batch 6, clips under 15 seconds, cosine schedule, frozen feature encoder (the opposite of 2nd place). The 5-gram is built with `lmplz -o 5 --prune 2` and shipped as a 13.8 GB unbinarised ARPA file with `</s>` patched in.

The punctuation side is where the effort went. The [repository](https://github.com/espritmirai/bengali-punctuation-model) reports 46 hours per epoch on one RTX 4090 over about 17 million sentences, with classes blank, danda, comma, question mark and hyphen. Padding gets zero loss weight:

```python
weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]).cuda()
criterion = nn.CrossEntropyLoss(weight=weights)
```

Without that zero, the easy padding positions dominate the average loss and the rare marks learn slowly. At inference the notebook blends 0.95 of XLM-R large with 0.05 of XLM-R base, a weighting the writeup does not mention and that probably adds almost nothing. A T5 sequence-to-sequence punctuator, per the team's replies, "did not work at all".

**Assessment.** The durable ideas are the valid-split teacher for filtering and a text model trained on far more text than the competition offers. The Demucs gate is clever and cheap to try, but its published gain of 0.004 in total is small, and the two-checkpoint quirk means the gate itself was never measured cleanly. Against 1st place: no external audio, a much looser threshold (0.75 against 0.15), and denoising where chimege augmented.

## 8. Ranks 4 to 17: the other seven full sections

### 4th: hanx (xls-r-1b CTC, private 0.422)

hanx used the biggest CTC backbone in the top 5, `facebook/wav2vec2-xls-r-1b` (a 1-billion-parameter multilingual wav2vec2), trained in three stages with different seeds: AdamW with weight decay 0.05, 1,000 warmup steps from 1e-6 to 1e-5, cosine to 5e-6, 120 "epochs" of 1,000 iterations. Cleaning: score all competition data with a model built from `arijitx/wav2vec2-xls-r-300m-bengali` and keep the best 70%. No external audio.

![4th place composite augmentation: one clip split into thirds with a different augmentation on each, two augmented clips concatenated, and both combined](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-10.webp)

The distinctive idea is in the figure: augment *pieces* of a clip, not whole clips. The base set is time stretch 0.9 to 1.1, gain plus or minus 6 dB, pitch shift up to 4 semitones, and MUSAN noise at 3 to 30 dB or Gaussian noise. The composite version splits an utterance into thirds and augments each differently, or concatenates two separately augmented utterances, or both. A real recording changes conditions mid-sentence (a door shuts, the speaker turns away), and this teaches the model that it can. Decoding used a 6-gram KenLM on deduplicated IndicCorp v1 and v2; an update says the final submission used a 7-gram, "even though their scores are the same", followed by normalization and dari post-processing. The writeup lists no per-step numbers. Its schedule is unusual: 1,000 warmup steps to 1e-5, cosine to 5e-6 over the first quarter, a plateau to halfway, then cosine to zero, over 120,000 iterations per stage.

The repository the writeup names, `HanxSmile/lavis-kaggle`, now returns a 404. A later repository by the same author, [lavis-whisper](https://github.com/HanxSmile/lavis-whisper) (Apache-2.0 and BSD-3), has been repurposed for Whisper and dropped the Bengali model and configs, but the composite augmentation classes survive. Abridged, the split variant is:

```python
array = np.trim_zeros(audio["array"], "fb")
array_lst = np.array_split(array, self.split_nums)
if self.transform is not None:
    for i, array_ in enumerate(array_lst):
        array_lst[i] = self.transform(array_, sample_rate=audio["sampling_rate"])
audio["array"] = np.concatenate(array_lst, axis=0)
```

It trims silence, cuts the waveform into equal pieces, sends each through the random augmentation chain independently, and glues them back. The transcript does not change, which is why the trick is free: the label stays valid while the acoustic condition changes mid-utterance. The concatenation variant does the reverse and also joins the two transcripts with a space. The surviving config uses a different noise range and probability from the writeup, so take the class logic and not the parameters.

The [inference notebook](https://www.kaggle.com/code/hanx2smile/4th-place-solution-inference-code) shows the decoder the writeup leaves unstated: an 11.38 GB 7-gram with unigrams, `alpha=0.375`, `beta=0.0625`, beam width 1,024, one clip per batch. It loads a checkpoint folder named `stage4`, although the writeup lists a fourth training stage under things that did not work; the folder is private, so this cannot be resolved. In the thread, hanx agreed with 3rd place that source separation suits this noise better than DeepFilterNet.

**Assessment.** The bet was capacity plus augmentation on a hard-filtered 70%, with no external audio. Composite augmentation is the idea to take home: it costs a few lines and imitates a condition that real recordings have. Its value here is unmeasured, and xls-r-2b giving no gain suggests capacity had already saturated. Compared with 5th place, hanx trained one large model several times where benedikt.d fused two.

### 5th: benedikt.d (CTC ensemble, private 0.429)

The title says "ensembling works", but the writeup's first lesson is about cleaning. Early on, validation and the leaderboard disagreed: the model overfit by 40,000 steps. Removing samples by the host's MOS score brought no-LM WER from the high 0.48s to 0.472; relabelling with their own model and YellowKing and dropping WER above 0.5 brought it to 0.452, and "this resolved the local overfitting issue". Models: IndicWav2Vec with a reinitialized CTC head, 210,000 steps at batch 16, lr 8e-5 (0.452 without LM), and `xls-r-1b`, 135,000 steps at lr 1e-5 (0.454). The 5-gram KenLM was pruned (`0 0 0 2 2`), its character set limited to training characters, numbers and foreign text mapped to special tokens.

![5th place: averaging two CTC models' logits smears misaligned spikes, while concatenating their hidden states and training a new encoder and CTC head on top works](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-11.webp)

The figure shows why the obvious ensemble fails. Two CTC models fire the spike for a letter on different frames, so averaging their per-frame probabilities produces two half-height spikes and a garbled collapse. Instead, benedikt.d froze both fine-tuned models, concatenated their last hidden states frame by frame, and trained a new Transformer encoder and CTC head on top for 7,000 steps at batch 8 (an idea credited to [arXiv 2206.05518](https://arxiv.org/abs/2206.05518)). The full pipeline went from 0.355 to 0.344. Punctuation from an XLM-RoBERTa large model (via the public xashru repo) gave about 0.02, and forcing a `।` or `?` after the last word another 0.002. A practical trap: `pyctcdecode` does not release RAM, so they saved logits first and called `decoder.cleanup()`.

The [repository](https://github.com/bd317/BengaliAI_Speech_Recognition_5th_solution) (Apache-2.0) and [notebook](https://www.kaggle.com/code/benbla/5th-place-solution/notebook) are unusually complete, with training logs. The cleaning is two-stage: a MOS filter leaving 318,790 clips, then pseudo-transcription of 963,636 clips with two models, keeping 417,964 (43%) where both disagreed with the label by under 0.5 WER. The notebooks also show how weak MOS is as a label signal: mean best-model WER only falls from 0.239 in the lowest quality bin to 0.196 in the highest. The ensemble log gives a real validation curve (on a 3,836-clip sample filtered by model agreement, so optimistic):

| Ensemble step | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 8,000 | 9,000 |
|---|---|---|---|---|---|---|---|---|---|
| Val WER | 0.1005 | 0.0965 | 0.0999 | 0.0960 | 0.0948 | 0.0928 | 0.0931 | 0.0951 | 0.0949 |

After about 2,000 steps the curve moves only within a few tenths of a point, so the choice between the 6,000 and 7,000 step checkpoints is immaterial. The whole run took about 1.14 hours. The fusion itself:

```python
self.model1 = self.freeze_model(model1)   # IndicWav2Vec, 1024-d
self.model2 = self.freeze_model(model2)   # xls-r-1b, 1280-d
self.encoder_layers = nn.TransformerEncoderLayer(d_model=1024+1280, nhead=6)
self.transformer_encoder = nn.TransformerEncoder(self.encoder_layers, num_layers=2)
self.lm_head = nn.Linear(1024+1280, len(processor.tokenizer))
# forward
with torch.no_grad():
    feature1 = self.model1(input_values=input_values, output_hidden_states=True).last_hidden_state
    feature2 = self.model2(input_values=input_values, output_hidden_states=True).last_hidden_state
concatenated_features = torch.cat((feature1, feature2), dim=-1)
encoded_features = self.transformer_encoder(concatenated_features)
logits = self.lm_head(encoded_features)
```

Both backbones share the same convolutional stride, so their frames line up and can be concatenated. The encoder layer, however, keeps PyTorch's default `batch_first=False` while the features are shaped batch, time, channels. This is our reading of the code, which we did not run: the "temporal" attention actually runs across the clips in a batch at the same frame index, and at inference with batch size 1 each frame attends only to itself. The training log even prints PyTorch's warning about `batch_first`.

![Grid of clips by time frames: intended attention runs along time, the coded layer attends across the batch during training, and at batch size one each frame sees only itself](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-20.webp)

If that reading is right, the public 0.355 to 0.344 gain came from a per-frame learned fusion of two feature vectors, not from any new temporal context. That is good news for reuse, since a small per-frame head would be cheaper. The notebook also never puts the new encoder into evaluation mode, so its dropout stays active at inference and outputs are slightly random.

The code disagrees with the writeup in places: learning rates of 1e-4 and 3e-5 against the stated 8e-5 and 1e-5, a 6,000-step ensemble checkpoint against 7,000, and LM pruning `0 0 0 1 1` against `0 0 0 2 2`. The decoder runs at library defaults (a tuned-parameter dictionary is defined but unused), a neural rescoring path is disabled for memory, and the forced final mark is applied to the end of every 256-token punctuation window, not only the end of the sentence. An augmentation not mentioned in the writeup also appears: speed 0.9 to 1.1, reverb and volume, with a noise step that does nothing because no noise files are passed.

**Assessment.** Cleaning is what rescued validation, and it is the lesson to keep. The fusion head is a real and reusable way to ensemble CTC models, but the published evidence is one public delta of 0.011 for the full pipeline. Against 7th place, which ensembles whole sentences, fusion needs training and both models in memory but can recombine within a sentence.

### 7th: ktr (CTC with punctuation inside, private 0.436, titled "8th")

ktr took IndicWav2Vec from the *pretrained* (not Bengali fine-tuned) fairseq checkpoint, converted it to Hugging Face, and gave it a custom character vocabulary that **includes the four most common punctuation symbols** of the competition text. The CTC model then emits punctuation itself, and the 5-gram LM (IndicCorp v1 and v2, BanglaLM and mC4: 45 GB of text, a 22 GB binary) was built on text with punctuation left in. That alone took the score from 0.44 to 0.428.

![7th place: punctuation symbols added to the CTC vocabulary, and three models' candidate sentences ranked by KenLM score with the best one kept](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-12.webp)

Cleaning removed clips with more than 20 characters per second of audio (physically too fast to be the right transcript) and clips where YellowKing's character error rate exceeded 0.6, then added samples back by WER over several rounds, with Kathbath, OpenSLR 37 and 53 and ULCA filtered the same way. The ensemble, in the right half of the figure, sidesteps CTC misalignment differently from 5th place: three models (varying data and decoding) each produce a full sentence, and the one with the highest `kenlm` score wins. That gave +0.006 to 0.008 on both leaderboards. Tuning alpha, beta and beam width on the example audios gave 0.01 early and about 0.003 late.

No code surfaced for this team. The thread adds that a single A6000 or RTX 4090 was enough, that the LM corpus keeps only symbols present in the tokenizer, and that ktr was surprised how well text-only punctuation models worked in other solutions.

| Step | Effect reported |
|---|---|
| Punctuation in the CTC vocabulary and LM | 0.44 to 0.428 |
| Three-model pick by KenLM score | 0.006 to 0.008 better, public and private |
| Decoder tuning, late stage | about 0.003 |

**Assessment.** The cheapest ensemble in the top 10 and the only gain here reported on both leaderboards. One caution of ours: a raw KenLM log probability falls with every extra word, so picking the highest score leans towards shorter candidates, and the writeup describes no length normalisation. Divide by word count before reusing it. Training punctuation into the acoustic model gained 0.012 here, well under the 0.02 to 0.035 the separate text models reported, although those numbers come from different baselines.

### 10th: DarioAr (single Whisper, private 0.449, titled "11th")

The second Whisper solution, and a useful control for the winner: one Whisper-medium, beam 4, no n-gram. Cleaning was a rule on host metadata: keep a clip if (`ykg_wer` < 0.6 or `ggl_wer` < 0.6), and the speaker's overall WER under 0.7 for either model, and `mos_pred` > 1.5. Augmentation was SpecAugment, SpecAugment++ and CutOut, and about 80% of the data was shown as **pairs of two clips joined**, with single clips kept "to prevent hallucinations".

![10th place long-form decoding: naive Whisper reads only the first 30 seconds and caps output at 448 tokens; the fix restarts each window from the last timestamp](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-13.webp)

The figure shows the bug that cost every naive Whisper submission. Whisper reads 30 seconds at a time and stops generating at 448 tokens, so on a long test clip everything after the first window (or after the token cap) is silently missing, and every missing word is a deletion. DarioAr's fix, described in a comment reply, decodes a window, reads the last timestamp Whisper emitted, starts the next window there, and repeats. Reported for this fix: **LB 0.43 to 0.38**, the biggest single-change gain any writeup reports.

The [notebook](https://www.kaggle.com/code/themadrambito/11th-place-whisper-inference) uses the `openai-whisper` package with the **original** vocabulary (51,865 tokens), no custom tokenizer, a hand-written beam decoder with a key-value cache, two T4 GPUs fed by two threads, and clips sorted longest first. There is no punctuation model: the marks come from Whisper itself. The heart of the long-form loop decides how far to move the window (condensed):

```python
if timestamp_tokens.sum() == 0:          # no timestamp at all
    if len(res) == 445:                  # token budget exhausted
        advance = n_frames // 2
        next_tokens = res[-context_length:]
    else:
        advance = n_frames
elif timestamp_tokens[-1]:               # output ends on a timestamp
    end_timestamp = (res[-1] - tokenizer.timestamp_begin) * 2
    advance = end_timestamp
else:                                    # sentence unfinished after a timestamp
    last = torch.where(timestamp_tokens)[0][-1]
    advance = (res[last] - tokenizer.timestamp_begin) * 2
    next_tokens = res[last + 2:]
```

Whisper timestamps step in 0.02 s and mel frames in 0.01 s, hence the factor of 2. The count 445 is the 448-token limit minus the initial prompt tokens. When a sentence is cut off, the unfinished words are fed back as the start of the next window's output, and earlier text goes in as previous-context tokens (at most 224).

![Three cases of long-form Whisper decoding on a 35 second clip: token budget exhausted so advance 15 seconds, ending on a timestamp so restart there, or a mid-window timestamp so carry the partial sentence](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-18.webp)

The figure follows the author's own worked example of a 35 second clip from the comment thread. Note one version trap: the submission that scored 0.449 is version 15 of the notebook, with beam size 4 as the writeup says, while the latest public version uses beam size 2.

**Assessment.** The long-form fix is a bug fix more than a technique, and its 0.05 is what every Whisper user was losing on long audio. It transfers completely; current libraries implement similar timestamp-driven sequential decoding, so check before writing your own. The metadata rule is cheap but depends on reference scores the host happened to release. Compared with chimege, the same model size without iterative filtering, extra audio or a punctuation ensemble lands 0.077 behind on the private board, which is the best available measure of what the winner's data work was worth, though the two differ in much more than data.

### 11th: DT_shakeup, 14th: neilus, 17th: nyleve

These three replace the missing ranks 6, 8 and 9, and each publishes a clean ladder of public scores, so we read them together.

![Three ladders of public WER: neilus from 0.471 to 0.380, DT_shakeup from 0.439 to 0.414, nyleve from 0.405 to 0.359](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-14.webp)

**DT_shakeup (11th, private 0.449, tied with 10th)** fine-tuned a wav2vec2 CTC on Common Voice filtered by a community member (0.439 to 0.428), then on OpenSLR 37 (0.414); OpenSLR 53 and FLEURS were judged too noisy. The KenLM used OSCAR text, trimmed to a 12 GB 4-gram to fit the 13 GB RAM limit; loading the ARPA text format instead of the binary was worth 0.007, decoding parameters were searched with Optuna, and punctuation came from xlm-roberta-large for `! , ? । -`. Their validation set was built from the annotated out-of-domain example clips, which they credit for the low shake-up.

**neilus (14th, private 0.458)** fine-tuned IndicWav2Vec from a public notebook and validated on the leaderboard only, because the "domain shift" was "too significant" for local CV. The ladder is exceptionally clean: baseline 0.471 / 0.564 (public / private); an *Easy* subset (YellowKing WER under 0.1) 0.425 / 0.508; beam width 1,500 0.423 / 0.506; xashru punctuation 0.400 / 0.488; a unigram list for the LM 0.395 / 0.48; a *Hard* subset (WER 0.3 to 1.5 but CER under 0.15 and `mos_pred` over 3) 0.380 / 0.458. White noise added 0.001; other noises and a denoiser hurt. [Code](https://github.com/Neilsaw/kaggle_Bengali.AI_ASR_16th_solution).

**nyleve (17th, private 0.470, team "yukiya", forum topic)** asked whether **curriculum learning** helps: train IndicWav2Vec in six stages, ordered from easiest to hardest by WER and `mos_pred`, on about half the competition data plus Common Voice 13 (497,574 samples). The model scored 0.405; a large 5-gram (ai4bharat text, hate speech, Quran text, poetry, Shrutilipi, Samanantar, IndicTTS, BanglaLM) took it to 0.385; neilus's punctuation model, added after the deadline, to 0.359 public. DeepFilterNet denoising cost 0.002 to 0.003.

neilus also published [code](https://github.com/Neilsaw/kaggle_Bengali.AI_ASR_16th_solution) (MIT). The only augmentation that survived is a few lines of white noise on the normalised waveform:

```python
if random.random() > 0.5:
    noise_size = random.uniform(0.025, 0.1)
    wn = np.random.randn(len(np_audio))
    np_audio = np_audio + noise_size * wn
```

Half of all clips get Gaussian noise at a random amplitude between 0.025 and 0.1. The hard-stage script resumes from a white-noise model, keeps one clip per sentence and freezes the feature encoder. It also disagrees with the writeup: the repository calls itself 16th place (probably from before the leaderboard cleanup) and gives the hard subset's WER floor as 0.5 where the writeup says 0.3. The thread adds that fine-tuning the punctuation model on MaCro sentences made things worse, 0.400 to 0.405.

**Assessment, ranks 11 to 17.** These are the best-controlled experiments in the field: one change per submission, public and private both moving the same way for neilus. The Easy-then-Hard order is the transferable part, since the hard subset (moderate word error but low character error and good audio) is a neat way to find correct labels that a strict WER cut throws away. nyleve's curriculum has no control run without ordering, so it shows that a curriculum works, not that it helps. DT_shakeup's out-of-domain validation set is the cheapest insurance in the whole competition.

### Per-writeup technique table (the ten full sections)

| Rank | Front end / input | Backbone | Decoder / LM | Labels / cleaning | Augmentation | Punctuation | Inference / ensemble |
|---|---|---|---|---|---|---|---|
| 1 | Whisper log-mel, 20.1 s chunks | whisper-medium, 12k tokenizer | beam 4, no n-gram | WER < 15% x3 rounds, YouTube PL | masking, dither, 8k resample, speed/pitch | 4x MuRIL | single ASR |
| 2 | 14 s chunks, stride (6, 3) | IndicWav2Vec | 6-gram, 6 corpora | drop worst ~10% | heavy/light by speech type, concat | IndicBERTv2 + LSTM, 3 folds | single ASR |
| 3 | gated Demucs, length-sorted | IndicWav2Vec | 5-gram, 7 corpora | valid-split model, WER < 0.75 | not stated | XLM-R large + base | 2-pass Demucs check |
| 4 | not stated | xls-r-1b, 3 seed stages | 6/7-gram IndicCorp | best 70% | composite thirds + concat | not stated | not stated |
| 5 | logits stored, then decoded | IndicWav2Vec + xls-r-1b | pruned 5-gram | MOS, then WER < 0.5 | not stated | XLM-R large, forced end mark | hidden-state concat + new CTC |
| 7 | DeepFilterNet tried, dropped | IndicWav2Vec (pretrained) | 5-gram, 45 GB text | chars/s, CER < 0.6, rounds | not stated | inside the CTC vocab | best KenLM score of 3 |
| 10 | Whisper, long-form fix | whisper-medium | beam 4, no n-gram | metadata rule | SpecAugment(++), CutOut, pairs | from Whisper itself | single model |
| 11 | denoisers tried, dropped | wav2vec2 | ARPA 4-gram, OSCAR | filtered Common Voice | background music | xlm-roberta-large | Optuna decode params |
| 14 | denoiser hurt | IndicWav2Vec | arijitx LM + unigrams, beam 1500 | Easy then Hard subsets | white noise only | xashru XLM-R large | single model |
| 17 | DeepFilterNet hurt | IndicWav2Vec | big 5-gram, 8 corpora | 6-stage WER/MOS curriculum | default SpecAugment | neilus's model, post-deadline | single model |

## 9. Every other writeup, by approach

Twenty more teams published. Grouped by what they bet on, each with its own numbers.

### Data-first CTC pipelines

**Bengal Tigers (20th)** trained a wav2vec2 for 5 epochs on OpenSLR 37, OpenSLR 53, FLEURS and Common Voice, used it to score the competition train split, dropped samples above 0.5 WER (keeping 50 to 60%), then trained 20 epochs on everything. They replaced the final linear layer with "MSD" (multi-sample dropout), used a warmup ratio of 0.25 to avoid NaN losses, and cached features so there was no on-the-fly augmentation. Score: 0.407 without LM, 0.396 public with a Common Voice n-gram. Extra fine-tuning steps overfit. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bengal-tigers-20th-rank-solution))

**Bayartsogt Yadamsuren (24th, "in two weeks")** fine-tuned `facebook/wav2vec2-xls-r-300m` on filtered competition data plus MadASR 2023 and OpenSLR 53, with AudioSet "Bollywood Music", "Applause" and "Theme Music" mixed in via `AddBackgroundNoise`, a 16 GB 5-gram on IndicCorp V2 and a Bengali hate-speech set, and xashru punctuation. Training on the valid split alone scored 0.475; the filtered, expanded set 0.421. Their own public and private scores correlated at 0.9908. The one regret: never tuning `chunk_length_s`. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bayartsogt-yadamsuren-24th-in-two-weeks-and-no-spa), [code](https://github.com/bayartsogt-ya/bengali-speech-2023))

**AudioAlchemists (31st)** found that IndicWav2Vec on *all* competition data scored worse than the best public notebook (0.445). Keeping only clips with `mos_pred` of at least 2, adding OpenSLR 53, OpenSLR 37 and a TTS dataset, and augmenting with reverb, speed, volume (0.125x to 2.0x) and background noise taken from the example audios reached 0.430. Their 5-gram used competition sentences, banglanmt and IndicCorp V2. DeepFilterNet and SpeechBrain's sepformer "distorted the speech a little bit"; xashru ran out of memory and a T5 punctuator gave nothing. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/audioalchemists-31st-place-silver-medal-solution-m))

**BengalX (40th, "without external dataset")** filtered with the host metadata (YellowKing and Google predictions agreeing, then `mos_pred` over 2), keeping about 100,000 samples, dropped clips under 1 second, augmented with noise, background mixing, speed changes, SpecAugment and sample-rate changes, decoded with arijitx's pretrained KenLM, and added an xlm-roberta-base punctuator (O, COMMA, PERIOD, QUESTION) plus a Bengali spell checker. No scores reported. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bengalx-40th-place-solution-without-external-datas))

**Team "-" (66th)** trained IndicWav2Vec for 3 epochs on SLR 53, SLR 37, Common Voice 13, a random 30% of the train split and 85% of the valid split, with arijitx's LM. Volume and noise augmentation did not help, other checkpoints did not help, and local CV did not track the leaderboard. No punctuation "for lack of time". ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/66th-place-solution-for-the-bengali-ai-speech-reco))

**Assessment.** All five repeat the same finding from different starting points: unfiltered competition data hurts, filtered data plus clean external corpora helps. The only paired numbers (24th: 0.475 to 0.421; 31st: 0.445 to 0.430) change data volume and quality at once, so they bound the effect of data work without isolating filtering.

### Checkpoint screening and public-notebook fine-tunes

**This team started loafing (22nd)** wrote the most useful small-team ladder. Starting from a public checkpoint (`nischaydnk/bengali-wav2vec2-finetuned`), fine-tuning 10 epochs on 20,000 Common Voice 13 samples (lr 4e-5, warmup 600, cosine, fp16) moved 0.445 to 0.434. Then the surprise: the public YellowKing ARPA file was missing its `</s>` end-of-sentence entries, and fixing it alone took 0.445 to 0.422. A 6-gram added 0.001; Optuna on the example audio picked alpha 0.4657, beta 0.8636, beam 768. A 3-mark punctuator went 0.422 to 0.400 (0.397 with the fine-tuned model), a 7-mark one retrained on OSCAR-derived text 0.393 to 0.387, and a 0.7 / 0.2 / 0.1 logit-weighted ensemble of three same-data models added 0.001. Augmentation hurt (0.397 to 0.415), and so did denoisers (about 0.01 and 0.005 worse) and a 15 GB-corpus LM. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/this-team-started-loafing-22nd-place-solution))

**HuBERT (23rd, first medal)** screened about ten public Bengali checkpoints (LegolasTheElf 1b, arijitx, tanmoyio, IndicWav2Vec, MMS-1b, xls-r-1b and 2b from scratch, an English XLSR-53 and others) before settling on `shahruk10/wav2vec2-xls-r-300m-bengali-commonvoice`. Step 1: train on YellowKing-scored data with WER under 80, MADASR and FLEURS, streamed (about 0.424). Step 2: train on the competition's `examples/` folder, which reached 0.404 with a 5-gram on competition text and IndicCorp. Failures: a public punctuation-and-truecase model expected to give 0.02 that did not transfer, Qwen-7B-Chat typo correction, grapheme parsing, logit stacking. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hubert-23nd-solution-my-first-competition-medal))

**yulik-norman-owen (44th)** fine-tuned the `takanashihumbert/bengali-ex002` checkpoint on competition data one-tenth at a time on Colab Pro+, alternating a frozen feature extractor (lr 2e-5 warmup) with a frozen feature encoder (lr 6e-6), batch 1, with high/low-pass, noise and pitch augmentation. After three-fifths of the data: 0.42 public, 0.503 private. No punctuation for lack of compute. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/yulik-norman-owen-44th-place-solution))

**Shobdo (67th)** kept a public `nischaydnk` model and only built its own n-gram with KenLM, after `bnunicodenormalizer` and a csebuetnlp normalizer (standalone visarga mapped to a colon): 0.445 to 0.436 public, 0.534 to 0.515 private. XLS-R and MMS trained on 30,000 Common Voice samples did not beat it. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/shobdo-67th-place-solution-bronze-lb-0-515))

**pritamsinha23 (78th, forum topic)** fine-tuned the `takanashihumbert/bengali-ex006` checkpoint on a small slice without a GPU and decoded with a 5-gram; nothing else is stated. ([topic](https://www.kaggle.com/competitions/bengaliai-speech/discussion/450682))

**Yash Goel (81st)** ran the takanashihumbert training notebook on a normalized Common Voice 13 set (lr 1e-4, 15 epochs) and tuned decoding with Optuna to alpha 0.38027, beta 0.05400, beam 1,024: 0.432 / 0.518 and 0.435 / 0.518. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/yash-goel-81st-place-solution-for-bengali-ai-speec))

**samson (90th, three days)** froze the feature extractor and encoder of a Bengali wav2vec2, trained 3 epochs on 10% of train in 16 hours (lr 1e-5, batch 2 with 8 accumulation, fp16), and raised beam width to 2,048 for +0.003 on both boards at about 8 of the 9 inference hours. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/samson-90th-place-solution-for-the-bengali-ai-spee))

**KhanhVD (92nd)** trained `wav2vec2-xls-r-300m-bengali` for one epoch on a small subset (clips under 1 s dropped, punctuation removed), with background noise and gain augmentation and the public 5-gram. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/khanhvd-92th-place-solution))

**Abheeshth Mishra (119th)** combined a public notebook with decoding parameters from another public "LB 0.443" notebook; training from scratch to 40,000 steps reached only about 0.440, and an own 5-gram did not help. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/abheeshth-mishra-119-rank-solution))

**Assessment.** Most of the value in this group is in decoding and file hygiene: a missing `</s>` entry was worth 0.023, more than any fine-tune these teams ran. Public checkpoints plus a repaired LM plus a punctuator reached the low 0.39s on the public board with almost no training. The tuned alpha and beta values do not transfer; the habit of checking that your ARPA file is complete does.

### Different starting points and pipeline details

**arunodhayan (41st, forum topic)** started from an *English* checkpoint, `wav2vec2-large-960h-lv60-self`, trained first on Common Voice, FLEURS and other Bengali data, then on 10% and 20% of the competition data (warm restarts every 4,000 steps, lr 5e-5 then 3e-5), with speed, volume (0.125 to 2.0), reverb and noise augmentation, a 6-gram, and 15 post-processing rules that rejoin split conjunct letters. ([topic](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448020))

**Overfitting Butter Chicken (57th)** trained IndicWav2Vec for 2 epochs on random 80% of train and 96% of valid, fed in partitions enlarged when the leaderboard stalled, kept clips of 18 to 20 s or shorter to avoid validation OOM, and found a **3-gram** beat 4- and 5-grams on competition text plus FLEURS. MMS-1b, XLSR-53, Whisper-small and a Conformer RNN-T all lost, and longer training stopped tracking the leaderboard. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/overfitting-butter-chicken-57th-place-solution-for), [code](https://github.com/malaysia-ai/bengali.ai-stt-competition))

**vaishsnavii (75th, forum topic)** walks through a Wav2Vec2ForCTC plus pyctcdecode pipeline: librosa loading, fp16 autocast, `decode_beams` with beam 512, per-word normalization, and a dari appended when no sentence-final mark exists. ([topic](https://www.kaggle.com/competitions/bengaliai-speech/discussion/451204))

**Tushar Talukder (250th)** trained IndicWav2Vec on 30,000 train and 2,000 valid samples on Kaggle's free GPU by chaining checkpoints across three 12-hour sessions, with a 5-gram and a rule-based punctuator: append `।`, or `?` when the sentence starts with a question word. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/tushar-talukder-a-low-ranked-solution))

**Assessment.** Treat these as existence proofs, not comparisons: each changes several things, on small data, often one run. arunodhayan's English starting checkpoint shows that pretraining language matters less than expected once enough Bengali data flows through, at the cost of extra training stages.

### Whisper-small and negative results

**Saeideh Mousavi (699th)** trained Whisper-small for up to 200,000 steps (lr 1e-5, batch 12, one 12 GB RTX 3080 Ti) with pitch shift, time stretch, MUSAN noise and music. The augmentation "did not help a lot", and the main regret was not cleaning the data, the exact lever that put Whisper-medium in first place. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/saeideh-mousavi-699th-rank-for-bengali-ai-speech-r))

**Jainam213 (273rd, "My Fails")** documented three dead ends: treating spectrograms as images for image models ("nothing worked"), noise reduction at inference (worse), and a linear probe on a frozen model instead of fine-tuning. ([writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/jainam213-my-fails-solution))

**Assessment.** The three negative results agree with the top of the table from the other side. Small models on uncleaned data and no fine-tuning are dead ends here; a single failed attempt with image models says little about spectrogram-based methods in general.

## 10. The technique matrix

![Technique matrix: ten teams by nine techniques; label cleaning 10 of 10, CTC with KenLM 8 of 10, separate punctuation model 7 of 10, denoiser in the final pipeline 1 of 10](/imgs/blogs/kaggle-bengali-speech-recognition-solutions-15.webp)

Counted from the cells across the ten full sections: **label cleaning 10 of 10**; CTC with an n-gram LM 8 of 10; a separate punctuation model 7 of 10 (nyleve's was added after the deadline; ktr put punctuation in the vocabulary instead); external audio 5 of 10; longer clips by merging or concatenation 4 of 10; Whisper 2 of 10; an ASR ensemble 2 of 10; a denoiser in the final pipeline 1 of 10; pseudo-labels on unlabelled audio 1 of 10, and that one is the winner. Read the bottom rows as the interesting ones: the two rarest techniques that worked, YouTube pseudo-labelling and Whisper long-form handling, both belong to the two Whisper teams.

The matrix counts usage, not value. The next table puts the published deltas side by side. Each was measured on a different baseline, mostly on the public board only, so compare orders of magnitude, not third decimals.

| Change | Team | Reported WER change |
|---|---|---|
| Long-form Whisper decoding | 10th | 0.43 to 0.38 |
| Punctuation models | 1st | about 0.360 to 0.325 |
| Punctuation model | 3rd | more than 0.030 better |
| Repairing a public ARPA file | 22nd | 0.445 to 0.422 |
| xashru punctuation | 14th | 0.423 to 0.400 |
| Punctuation inside CTC | 7th | 0.44 to 0.428 |
| Hidden-state fusion (full pipeline) | 5th | 0.355 to 0.344 |
| Long merged clips | 1st | about 0.380 to 0.370 |
| Own large 5-gram | 3rd | about 0.01 better |
| KenLM-score ensemble | 7th | 0.006 to 0.008 better |
| Demucs plus gate | 3rd | about 0.004 better |
| White noise | 14th | 0.001 better |

The pattern is blunt. Text-side and decoding fixes are worth 0.01 to 0.05; acoustic cleverness is worth thousandths. **Assessment:** spend the first days on the metric and the decoder, then spend the rest on data, which has the largest total effect but is the hardest to measure in one step.

## 11. What did not work

| Idea | Who reported it failing | What they saw |
|---|---|---|
| Denoising at inference (DeepFilterNet, FAIR Denoiser, CleanUNet, sepformer) | 4th, 7th, 11th, 14th, 17th, 22nd, 31st, 273rd | inconsistent or worse LB; 17th lost 0.002 to 0.003, 22nd about 0.01 and 0.005; only 3rd's gated Demucs helped |
| Averaging CTC logits across models | 5th (also 23rd's logit stacking) | CTC spikes misalign between models |
| Bigger backbone (xls-r-2b) or Whisper-small | 4th, 57th | no gain over xls-r-1b / IndicWav2Vec |
| xls-r-300m | 7th | good on Common Voice, poor on test |
| External audio | 4th (OpenSLR, Shrutilipi), 11th (OpenSLR 53, FLEURS), 57th (FLEURS) | did not help or was judged too noisy |
| Training on all competition data unfiltered | 3rd, 5th, 31st, 699th | worse scores, CV/LB divergence |
| More LM text past a point | 4th (BanglaLM), 5th, 22nd (15 GB corpus) | same or worse WER |
| Heavy augmentation | 11th (background music "overdone"), 22nd (0.397 to 0.415), 66th | worse |
| Spelling or LLM correction | 4th (spelling model), 23rd (Qwen-7B-Chat) | no gain |
| Adding a related language (Assamese) | 7th | no gain |
| Restoring hyphens | 11th ("hard"), 14th (NER attempt) | no gain |

Two patterns stand out. **Denoisers mostly hurt.** Our reading, not any team's: an off-the-shelf enhancer removes some speech along with the noise (31st said it "distorted the speech a little bit"), which is why 3rd's version only works with a fallback. And **augmentation results disagree**: 2nd and 4th made heavy augmentation central, while 22nd and 66th found it hurt. The difference is plausibly what it was applied to (2nd tuned strength by speech type), though no writeup tested that directly; that reading is ours.

**Assessment of the failures.** The denoiser and logit-averaging rows are the most reliable, because several teams or a clear mechanism support them. "Bigger backbone" and "external audio" are conditional: chimege won with much external audio, so the failures are about which audio and how it was filtered. The LLM-correction result comes from one team with a small chat model and should not be read as a verdict on text correction today.

## 12. Lessons that transfer

1. **Treat the transcripts as the model's most important hyperparameter.** All ten full sections cleaned labels, and cleaning steps carry some of the largest reported gains (5th: overfitting "resolved"; 31st: 0.445 to 0.430; 24th: 0.475 to 0.421).
2. **Let an improving model filter its own data with a fixed threshold.** The winner's three rounds at WER < 15% got more generous as the model got better, and needed no metadata.
3. **Read the metric's tokenizer, not just its name.** Because WER here is computed on raw punctuated text, a text-only punctuation model gave 0.02 to 0.035 (1st, 3rd, 5th), and 22nd gained 0.023 by fixing a missing `</s>` in an LM file.
4. **Match the shape of the test audio, not just its sound.** Long-clip merging (1st), concatenation (2nd, 4th), paired clips and long-form decoding (10th, 0.43 to 0.38) all attack length.
5. **Ensemble CTC models in a space where they agree.** Hidden states (5th) or whole sentences scored by an LM (7th), never per-frame logits.
6. **A validation set made of the target domains keeps the leaderboard honest.** DT_shakeup built CV from the annotated out-of-domain examples and saw negligible shake-up; 23rd even trained on them.

### If you enter a competition like this

- [ ] Score every training clip with a reference model on day one; plot the WER histogram and pick a cut.
- [ ] Read the metric's reference code: what counts as a word, what is normalized, how groups are averaged.
- [ ] Build validation from the closest thing to the test domains you are allowed to use.
- [ ] Check clip lengths in train vs test, and test your inference on the longest clip.
- [ ] Budget RAM for the language model before you budget time.
- [ ] Add punctuation (or whatever the metric scores that the acoustic model ignores) early, not last.
- [ ] Before trusting a denoiser, decode with and without it on the example clips.

For the training side of all this, see [training ASR models](/blog/machine-learning/speech-to-text/training-asr-models); for the same noisy-label fight in sound tagging, [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions). The rest of this wave moves to birds and whales: Cornell Birdcall Identification, Rainforest Connection Species Audio Detection, BirdCLEF 2021, G2Net Gravitational Wave Detection and BirdCLEF 2022.

## References

Ranks and scores come from the competition leaderboard; every technique number comes from the team's writeup, comment thread or published files.

**Competition**

- [Competition page](https://www.kaggle.com/competitions/bengaliai-speech)
- [Evaluation page](https://www.kaggle.com/competitions/bengaliai-speech/overview/evaluation)
- [Host recap](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448502)
- [Data quality scores](https://www.kaggle.com/competitions/bengaliai-speech/discussion/433469)
- [Winners' solutions index](https://www.kaggle.com/competitions/bengaliai-speech/discussion/450884)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
|---|---|---|---|---|
| 1 | chimege | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution) | [inference](https://www.kaggle.com/tugstugi/bengali-ai-asr-competition), [weights](https://www.kaggle.com/datasets/tugstugi/bengali-ai-asr-submission), [data](https://www.kaggle.com/datasets/tugstugi/bengali-asr-data), [long audio](https://www.kaggle.com/datasets/tugstugi/bengali-asr-long-data) | [model topic](https://www.kaggle.com/competitions/bengaliai-speech/discussion/447970), [data topic](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448110) |
| 2 | qdv206 | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution) | [inference](https://www.kaggle.com/code/qdv206/2nd-place-bengali-speech-infer/), [training (now 404)](https://github.com/quangdao206/Kaggle_Bengali_Speech_Recognition_2nd_Place_Solution) | none found |
| 3 | Camphora | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution) | [CTC and LM](https://github.com/sagawatatsuya/BengaliAI_Speech_Recognition_3rd_solution), [punctuation](https://github.com/espritmirai/bengali-punctuation-model), [inference](https://www.kaggle.com/code/takuji/3rd-place-solution?scriptVersionId=147177786) | none found |
| 4 | hanx | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hanx-4th-place-solution) | [later repo](https://github.com/HanxSmile/lavis-whisper), [inference](https://www.kaggle.com/code/hanx2smile/4th-place-solution-inference-code) | none found |
| 5 | benedikt.d | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/benedikt-d-5th-place-solution-ensembling-works) | [code](https://github.com/bd317/BengaliAI_Speech_Recognition_5th_solution), [notebook](https://www.kaggle.com/code/benbla/5th-place-solution/notebook) | none found |
| 7 | ktr | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/ktr-8th-place-solution) | none found | none found |
| 10 | DarioAr | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/darioar-11th-place-solution) | [inference](https://www.kaggle.com/code/themadrambito/11th-place-whisper-inference), [weights](https://www.kaggle.com/datasets/themadrambito/bengali-weights) | none found |
| 11 | DT_shakeup | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/dt-shakeup-11th-place-solution) | none found | none found |
| 14 | neilus | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/neilus-14th-place-solution-for-the-bengali-ai-spee) | [code](https://github.com/Neilsaw/kaggle_Bengali.AI_ASR_16th_solution) | none found |
| 17 | nyleve | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448579) | none found | none found |
| 20 | Bengal Tigers | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bengal-tigers-20th-rank-solution) | none found | none found |
| 22 | This team started loafing | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/this-team-started-loafing-22nd-place-solution) | none found | none found |
| 23 | HuBERT | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hubert-23nd-solution-my-first-competition-medal) | none found | none found |
| 24 | Bayartsogt Yadamsuren | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bayartsogt-yadamsuren-24th-in-two-weeks-and-no-spa) | [code](https://github.com/bayartsogt-ya/bengali-speech-2023) | none found |
| 31 | AudioAlchemists | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/audioalchemists-31st-place-silver-medal-solution-m) | none found | none found |
| 40 | BengalX | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bengalx-40th-place-solution-without-external-datas) | none found | none found |
| 41 | arunodhayan | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448020) | none found | none found |
| 44 | yulik-norman-owen | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/yulik-norman-owen-44th-place-solution) | none found | none found |
| 57 | Overfitting Butter Chicken | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/overfitting-butter-chicken-57th-place-solution-for) | [code](https://github.com/malaysia-ai/bengali.ai-stt-competition) | none found |
| 66 | team "-" | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/66th-place-solution-for-the-bengali-ai-speech-reco) | none found | none found |
| 67 | Shobdo | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/shobdo-67th-place-solution-bronze-lb-0-515) | none found | none found |
| 75 | vaishsnavii | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/discussion/451204) | none found | none found |
| 78 | pritamsinha23 | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/discussion/450682) | none found | none found |
| 81 | Yash Goel | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/yash-goel-81st-place-solution-for-bengali-ai-speec) | none found | none found |
| 90 | samson | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/samson-90th-place-solution-for-the-bengali-ai-spee) | none found | none found |
| 92 | KhanhVD | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/khanhvd-92th-place-solution) | none found | none found |
| 119 | Abheeshth Mishra | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/abheeshth-mishra-119-rank-solution) | none found | none found |
| 250 | Tushar Talukder | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/tushar-talukder-a-low-ranked-solution) | none found | none found |
| 273 | Jainam213 | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/jainam213-my-fails-solution) | none found | none found |
| 699 | Saeideh Mousavi | [writeup](https://www.kaggle.com/competitions/bengaliai-speech/writeups/saeideh-mousavi-699th-rank-for-bengali-ai-speech-r) | none found | none found |

**Code and earlier work**

- [KenLM](https://github.com/kpu/kenlm)
- [pyctcdecode](https://github.com/kensho-technologies/pyctcdecode)
- [jiwer](https://github.com/jitsi/jiwer)
- [Demucs](https://github.com/facebookresearch/demucs)
- [Punctuation restoration (xashru)](https://github.com/xashru/punctuation-restoration)
- [Re-hosted winner model](https://huggingface.co/bengaliAI/tugstugi_bengaliai-asr_whisper-medium)

**Papers**

- [OOD-Speech dataset (Rakib et al., 2023)](https://arxiv.org/abs/2305.09688)
- [Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356)
- [wav2vec 2.0 (Baevski et al., 2020)](https://arxiv.org/abs/2006.11477)
- [SpecAugment (Park et al., 2019)](https://arxiv.org/abs/1904.08779)
- [Hidden-state ensemble cited by 5th place](https://arxiv.org/abs/2206.05518)
- [Regional Bengali ASR (2025)](https://aclanthology.org/2025.ijcnlp-short.17/)

**Related posts on this blog**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Training ASR models](/blog/machine-learning/speech-to-text/training-asr-models)
- [Whisper architecture](/blog/machine-learning/speech-to-text/whisper-under-the-hood)
