---
title: "How Kaggle audio competitions work: from whale calls to soundscapes"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A beginner-first orientation to 20 Kaggle audio and speech competitions from 2013 to 2026: how sound becomes a spectrogram, why clean training clips and messy test soundscapes differ, clip versus window labels, CPU-only notebook budgets, the metric zoo worked on toy numbers, and the four recurring figures the rest of the series uses."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "speech", "bioacoustics", "spectrogram", "birdclef", "evaluation-metrics", "sound-event-detection"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 20
---

> **TL;DR.** Between 2013 and 2026 Kaggle ran 20 audio and speech competitions that matter: four 2013 whale and bird contests, two text normalization contests, TensorFlow Speech Commands, two Freesound tagging contests, Cornell Birdcall, Rainforest Connection, G2Net, six BirdCLEF editions, Bengali.AI Speech and Brain-to-text '25. Together: 18,520 teams, USD 424,300 in prizes, 332 published writeups, and one story: **the field learned to treat sound as a picture, then learned that the picture lies.** Training clips are loud, clean and labelled; test audio is faint, crowded and unlabelled; and since 2023 every BirdCLEF inference pass must fit a CPU-only notebook of 90 to 120 minutes. This post builds the vocabulary, the budgets, the metric zoo on toy numbers, and the four figures every later post reuses.

If you have never opened a spectrogram, read this first. Every later post assumes five ideas built here: how a sound becomes a picture, why the training and test pictures differ, what a label covers, how much compute the test pass gets, and what the metric rewards. The figure below is the mental model: a waveform hides the sound you care about, and a spectrogram shows it.

![A synthetic whale-like up-call drawn three ways on one time axis: the waveform hides the call in noise, the linear spectrogram and the log-mel spectrogram show it as a rising stripe](/imgs/blogs/kaggle-audio-competitions-how-they-work-1.webp)

## 1. Sound for someone who has never opened a spectrogram

Start with an analogy. A waveform is a seismograph needle: one line that wiggles with air pressure, thousands of times a second. Every instrument in an orchestra pushes that one needle at once, so the needle records everything and separates nothing. A **spectrogram** is the orchestra's score instead: time runs left to right, pitch runs bottom to top, and darkness says how loud each pitch is at each moment. A whale's up-call, a tone that slides from low to high, is invisible in the wiggles of panel A above and obvious as a rising stripe in panels B and C.

The mechanism: cut the waveform into overlapping slices of a few tens of milliseconds, measure the energy at each frequency in each slice with a Fourier transform, and stack the answers as columns. That is the short-time Fourier transform; our primers on [waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) derive it properly.

Two adjustments give the input nearly every Kaggle winner since 2018 used. Take the **logarithm** of loudness, because ears hear ratios, and squeeze the frequency axis onto the **mel scale**, which spaces rows the way pitch perception does.

![Two rulers from 0 to 16,000 Hz: equally spaced in hertz on one side, in mel on the other; half of the mel range sits below about 2.7 kHz](/imgs/blogs/kaggle-audio-competitions-how-they-work-2.webp)

The conversion is $m = 2595 \log_{10}(1 + f/700)$: 1,000 Hz maps to 1,000 mel and 16,000 Hz to 3,575 mel, so half of the mel range sits below about 2.7 kHz (2,719 Hz, computed). When a writeup says "log-mel, 128 bins, 32 kHz", it means this picture: 128 rows, most of them spent on low and middle pitches, from audio sampled 32,000 times per second.

Once sound is a picture, the computer-vision toolbox applies: ImageNet-pretrained CNNs, mixup and test-time augmentation all transfer. The exceptions are instructive. G2Net 2021's winner read the raw signal with a 1D CNN ("CQT - could not make it past 0.87"), and the speech contests moved to pretrained speech models that learn their own front end.

## 2. The sound card: why the training picture lies

The trap that decides most bioacoustics contests: training audio is **focal** (a recordist aimed a microphone at one bird and uploaded the clip to xeno-canto with that bird as the label), while test audio is a **soundscape** (a recorder strapped to a tree, hearing everything, the target far away and half-masked by rain, insects and other species).

![The sound card template: a loud, clean focal training clip with one labelled bird beside a faint, crowded 60-second test soundscape cut into twelve 5-second windows, with the target call circled](/imgs/blogs/kaggle-audio-competitions-how-they-work-3.webp)

This is the series' first recurring figure, the **sound card**: a redrawn training sample on the left, a test sample on the right, plain-word axes ("time →", "pitch ↑", "loudness = darkness"), the target circled in red, synthetic signals labelled synthetic. It makes the train/test gap visible before any model is mentioned. A model that learned "species A is a loud stripe in the middle of the frame" will miss the faint, half-covered stripe on the right.

The numbers: BirdCLEF 2021 trained on more than 60,000 focal recordings and tested on about 80 ten-minute soundscapes. BirdCLEF 2022 scored 21 Hawaiian species, some with "a mere two training recordings". BirdCLEF+ 2026 had 234 classes, 28 of them with no focal training clip at all.

The shortcut a network learns on focal clips (loud, centred, isolated) is exactly what test audio removes, so winners attacked the gap directly: background noise and no-bird recordings so "loud equals present" stops working, mixing clips so a model hears one call under another, and from 2024 pseudo-labelling the unlabelled soundscapes so the model trains on test-like audio.

Speech has the same gap. Bengali.AI (2023) trained on about 1,200 hours of crowdsourced speech and tested on about 20 hours over 18 domains, 17 of them out-of-distribution. TensorFlow Speech Commands warned that "the majority of commands in the test data were from subjects not seen in train."

## 3. What a label covers: clip, window, or a box

A label can cover very different amounts of audio, and the network's head has to match. Picture one minute of forest labelled three ways.

![One 60-second soundscape labelled three ways: a single clip tag for the whole file, twelve 5-second window labels including nocall, and two small RFCx-style true-positive and false-positive boxes with the rest unknown](/imgs/blogs/kaggle-audio-competitions-how-they-work-4.webp)

**A clip (weak) label** says "species A and B are somewhere in this file", not when, like Freesound tags and focal training clips. **A window label (strong label)** says what is present in each 5-second slice. Cornell Birdcall (2020) and BirdCLEF 2021 scored windows and added a `nocall` label for empty ones: in BirdCLEF 2021, predicting `nocall` on every window already scored 0.4799 on the private board, and 686 teams beat that floor. **A partial label** marks only a few time-frequency boxes. Rainforest Connection (RFCx, 2021) gave `train_tp.csv` ("true positive" boxes) and `train_fp.csv` ("false positive" boxes) and left most of each 60-second file unlabelled, so its winner computed the loss "**only** for the parts with provided labels."

Weak training labels meeting strong test questions is why **sound event detection (SED)** heads became standard after 2020: the network scores every short time step, then pools those frame scores into one clip score with learned attention weights, so it trains on clip labels and still answers window questions. The 2020 Cornell winner's model kept both outputs, `clipwise_output` and `framewise_output`, and accepted a bird in a window only when both exceeded 0.3.

At test time every BirdCLEF entry does the same thing: walk a 5-second window across the soundscape and fill one prediction row per window.

<figure class="blog-anim">
<svg viewBox="0 0 760 250" role="img" aria-label="A 5-second window steps across a synthetic 60-second soundscape cell by cell; under each cell a prediction chip appears as the window passes, some reading A or B, the rest empty" style="width:100%;height:auto;max-width:820px">
<style>
.k1-cell{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1}
.k1-call{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:2.2;stroke-linecap:round}
.k1-faint{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:1.6;stroke-linecap:round;opacity:.7}
.k1-wind{fill:var(--text-secondary,#6b7280);opacity:.18}
.k1-lbl{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.k1-ttl{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.k1-chip{fill:var(--background,#fff);stroke:var(--border,#d1d5db);stroke-width:1.2;stroke-dasharray:3 3}
.k1-hit{fill:var(--accent,#6366f1);fill-opacity:.22;stroke:var(--accent,#6366f1);stroke-width:1.6}
.k1-ct{font:700 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.k1-win{fill:var(--accent,#6366f1);fill-opacity:.12;stroke:var(--accent,#6366f1);stroke-width:3}
.k1-cur{fill:var(--background,#fff)}
@keyframes k1-step{0.00%{transform:translateX(0px)}7.14%{transform:translateX(58px)}14.29%{transform:translateX(116px)}21.43%{transform:translateX(174px)}28.57%{transform:translateX(232px)}35.71%{transform:translateX(290px)}42.86%{transform:translateX(348px)}50.00%{transform:translateX(406px)}57.14%{transform:translateX(464px)}64.29%{transform:translateX(522px)}71.43%{transform:translateX(580px)}78.57%{transform:translateX(638px)}100%{transform:translateX(638px)}}
.k1-mv{animation:k1-step 14s steps(1,end) infinite}
@media (prefers-reduced-motion:reduce){.k1-mv{animation:none;transform:translateX(638px)}.k1-cur{animation:none;transform:translateX(696px)}}
</style>
<text class="k1-ttl" x="32" y="24">A 5 s window walks a 60 s soundscape (synthetic, illustrative)</text>
<text class="k1-lbl" x="6" y="94" transform="rotate(-90 14 90)">pitch</text>
<rect class="k1-cell" x="32" y="48" width="58" height="84"/>
<rect class="k1-cell" x="90" y="48" width="58" height="84"/>
<rect class="k1-cell" x="148" y="48" width="58" height="84"/>
<rect class="k1-cell" x="206" y="48" width="58" height="84"/>
<rect class="k1-cell" x="264" y="48" width="58" height="84"/>
<rect class="k1-cell" x="322" y="48" width="58" height="84"/>
<rect class="k1-cell" x="380" y="48" width="58" height="84"/>
<rect class="k1-cell" x="438" y="48" width="58" height="84"/>
<rect class="k1-cell" x="496" y="48" width="58" height="84"/>
<rect class="k1-cell" x="554" y="48" width="58" height="84"/>
<rect class="k1-cell" x="612" y="48" width="58" height="84"/>
<rect class="k1-cell" x="670" y="48" width="58" height="84"/>
<rect class="k1-wind" x="32" y="116" width="696" height="16"/>
<path class="k1-call" d="M102 70 Q112 74 120 86"/>
<path class="k1-faint" d="M102 64 Q112 68 120 78"/>
<path class="k1-call" d="M160 70 Q170 74 178 86"/>
<path class="k1-faint" d="M160 64 Q170 68 178 78"/>
<path class="k1-call" d="M273 66 L279 56"/>
<path class="k1-call" d="M284 66 L290 56"/>
<path class="k1-call" d="M295 66 L301 56"/>
<path class="k1-call" d="M306 66 L312 56"/>
<path class="k1-call" d="M331 66 L337 56"/>
<path class="k1-call" d="M342 66 L348 56"/>
<path class="k1-call" d="M353 66 L359 56"/>
<path class="k1-call" d="M364 66 L370 56"/>
<path class="k1-call" d="M450 70 Q460 74 468 86"/>
<path class="k1-faint" d="M450 64 Q460 68 468 78"/>
<path class="k1-call" d="M563 66 L569 56"/>
<path class="k1-call" d="M574 66 L580 56"/>
<path class="k1-call" d="M585 66 L591 56"/>
<path class="k1-call" d="M596 66 L602 56"/>
<text class="k1-lbl" x="32" y="150">0 s</text>
<text class="k1-lbl" x="368" y="150">30 s</text>
<text class="k1-lbl" x="698" y="150">60 s</text>
<text class="k1-lbl" x="578" y="40">dark strokes = calls</text>
<text class="k1-lbl" x="32" y="228">prediction per 5 s window: A, B, or empty (no call)</text>
<rect class="k1-chip" x="40" y="166" width="42" height="34" rx="7"/>
<rect class="k1-hit" x="98" y="166" width="42" height="34" rx="7"/>
<text class="k1-ct" x="119.0" y="188">A</text>
<rect class="k1-hit" x="156" y="166" width="42" height="34" rx="7"/>
<text class="k1-ct" x="177.0" y="188">A</text>
<rect class="k1-chip" x="214" y="166" width="42" height="34" rx="7"/>
<rect class="k1-hit" x="272" y="166" width="42" height="34" rx="7"/>
<text class="k1-ct" x="293.0" y="188">B</text>
<rect class="k1-hit" x="330" y="166" width="42" height="34" rx="7"/>
<text class="k1-ct" x="351.0" y="188">B</text>
<rect class="k1-chip" x="388" y="166" width="42" height="34" rx="7"/>
<rect class="k1-hit" x="446" y="166" width="42" height="34" rx="7"/>
<text class="k1-ct" x="467.0" y="188">A</text>
<rect class="k1-chip" x="504" y="166" width="42" height="34" rx="7"/>
<rect class="k1-hit" x="562" y="166" width="42" height="34" rx="7"/>
<text class="k1-ct" x="583.0" y="188">B</text>
<rect class="k1-chip" x="620" y="166" width="42" height="34" rx="7"/>
<rect class="k1-chip" x="678" y="166" width="42" height="34" rx="7"/>
<rect class="k1-cur k1-mv" x="90" y="160" width="736" height="46"/>
<rect class="k1-win k1-mv" x="32" y="44" width="58" height="92" rx="4"/>
</svg>
<figcaption>A 5 second window steps across a synthetic 60 second soundscape, one 5 second cell per step (about 1 s of animation each); as it passes each cell, that window's prediction chip appears (A, B, or empty), until all 12 are filled.</figcaption>
</figure>

Window length is a decision, not a constant. The 2025 winner trained on 20-second inputs and the 2021 runner-up on 30-second crops cut into six 5-second parts; the 2026 winner kept 5 seconds because "stripping context beyond the labeled 5-second chunk tells the model where to focus."

## 4. Code competitions and the CPU budget

Early contests were **file uploads**: download the test audio, predict anywhere, upload a CSV. From Freesound 2019 most became **code competitions**: Kaggle runs your notebook offline on hidden audio under a runtime limit (the general contract is in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)). Audio's twist is that the budget shrank while the test set grew.

| Competition | Submission | Runtime limit (Code Requirements page) |
| --- | --- | --- |
| 2013 whale and bird contests, Text Normalization, TF Speech, Freesound 2018 | CSV upload | none (TF Speech's special prize: a model under 5,000,000 bytes, under 200 ms on a Raspberry Pi 3) |
| Freesound 2019 | kernel | CPU 4 h, GPU 1 h, no external data or pretrained models |
| Cornell Birdcall 2020 | notebook | CPU 9 h, GPU 2 h |
| RFCx 2021, G2Net 2021 | CSV upload | none |
| BirdCLEF 2021 | notebook | CPU 9 h, GPU 3 h |
| BirdCLEF 2022 | notebook | CPU 9 h, GPU 9 h |
| BirdCLEF 2023, 2024 | notebook | CPU 120 min, GPU disabled |
| Bengali.AI Speech 2023 | notebook | CPU 9 h, GPU 9 h |
| BirdCLEF+ 2025, 2026 | notebook | CPU 90 min, GPU disabled |
| Brain-to-text '25 | CSV upload | none |

The raw limit hides the real squeeze. Divide the CPU limit by the amount of test audio and you get the seconds of CPU a model may spend per minute of sound.

![Bar chart of CPU-seconds per minute of test audio: 21.6 for Cornell 2020, 40.5 for BirdCLEF 2021, 6.05 for 2022, 3.77 for 2023, 1.68 for 2024, 7.66 for 2025 and 9.0 for 2026; GPU allowed through 2022, CPU only after](/imgs/blogs/kaggle-audio-competitions-how-they-work-5.webp)

The tightest year: BirdCLEF 2024 allowed 120 CPU minutes for 1,073 four-minute soundscapes, 120 × 60 / 4,292 ≈ 1.68 CPU-seconds per minute of audio, or about 0.14 per 5-second window including decoding. That number explains the 2023 to 2026 recipes: EfficientNet-B0 and RegNetY-008 backbones, ONNX and OpenVINO exports, INT8 quantisation. The 2025 ninth place lost a top-5 finish to an ONNX multi-thread timeout.

Speech sat at the other extreme. Bengali.AI's binding constraint was RAM for n-gram language models, not its 9 hours, and Brain-to-text '25 was an offline upload, so its documented third place merged 29 encoders with a fine-tuned GPT-4.

## 5. The metric zoo, worked on toy numbers

Twenty competitions used eleven metric variants, each rewarding different behaviour, so every competition post works its metric by hand first.

| Metric | Used by | What it rewards |
| --- | --- | --- |
| ROC-AUC (binary) | Whale 2013, ICML Redux, G2Net | ranking positives above negatives; no threshold |
| AUC over (clip, species) pairs | MLSP 2013, NIPS4B 2013 | the same, pooled over every species |
| Token accuracy (exact string) | Text Normalization EN and RU | every token right; "one forty five" for "145" is wrong |
| Multiclass accuracy | TF Speech | the right one of 12 labels, including `unknown` and `silence` |
| MAP@3 | Freesound 2018 | the true label within your top 3, earlier is better |
| lwlrap | Freesound 2019, RFCx | ranking true labels first within each clip, each label weighted equally |
| Row-wise micro F1 with `nocall` | Cornell 2020, BirdCLEF 2021 | hard yes/no sets per window; empty windows matter |
| Macro-F1-like weighted accuracy | BirdCLEF 2022 | 21 scored species weighted equally |
| Padded cmAP | BirdCLEF 2023 | per-species ranking, damped for rare species |
| Macro ROC-AUC, empty classes skipped | BirdCLEF 2024, 2025, 2026 | per-species ranking across windows |
| Word error rate (WER) | Bengali.AI (domain-averaged), Brain-to-text '25 (aggregate) | fewest word edits |

Start with the last three BirdCLEF editions. ROC-AUC for one species asks: pick one window containing it and one without, how often does the model score the first higher? Average per species, skipping species with no positive.

![A six-window, three-species grid of model scores with true positives shaded: species A scores AUC 1.0, species B 0.8, species C is skipped, macro AUC 0.9](/imgs/blogs/kaggle-audio-competitions-how-they-work-6.webp)

Species A's positives outscore all four negatives (AUC 1.0); B's positive (0.40) beats four of five negatives but loses to window 6 (0.50), so 0.8; C is dropped; macro AUC 0.9. Two consequences shape real solutions: predicting an absent species costs nothing, and only the ranking *within* a column matters, which is why later winners blended models in rank space per class.

BirdCLEF 2023 instead appended **5 rows positive for every class** before computing per-species average precision (AP), the mean of the precision at each true positive in the ranked list.

![Species B ranked raw and padded: raw AP is 0.5 because its one positive sits at rank 2; with five padded positives on top, the real positive at rank 7 has precision 6/7 and AP becomes 0.976](/imgs/blogs/kaggle-audio-competitions-how-they-work-7.webp)

Raw, B's positive sits at rank 2: AP 0.5. Padded, it lands at rank 7 with precision 6/7 = 0.857, and AP = (5 + 0.857) / 6 = 0.976. The host warned that "even a baseline submission will get a relatively strong score"; padding damps rare species and compresses good teams together (2023's top three: 0.76392, 0.76369, 0.76309).

Speech contests count word edits: word error rate aligns prediction and reference and divides substitutions (S), deletions (D) and insertions (I) by the reference length.

![Word-by-word alignment of "turn the kitchen light off" against "turn kitchen lights off please": one deletion, one substitution, one insertion, WER 3/5 = 0.6](/imgs/blogs/kaggle-audio-competitions-how-they-work-8.webp)

Three edits over 5 words give 0.6 (illustrative), and insertions let WER exceed 1.0. Averaging matters too: Bengali.AI took an unweighted mean over domains, so a small hard domain counted as much as a large easy one, and because punctuation was scored, punctuation models were worth 0.01 to 0.035 WER. Brain-to-text '25 summed edits over all 1,450 sentences. For how ASR produces words, see [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment) and [how Whisper works](/blog/machine-learning/speech-to-text/whisper-under-the-hood).

The whole toy as code (illustrative, ours, not any team's):

```python
# Illustrative toy: the metric families of Kaggle audio, on numbers small enough to check by hand.
import numpy as np

def auc(y, s):
    """ROC-AUC = share of (positive, negative) pairs ranked the right way; ties count half."""
    pos, neg = s[y == 1], s[y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def average_precision(y, s):
    order = np.argsort(-s, kind="stable")
    hits, total = 0, 0.0
    for rank, i in enumerate(order, start=1):
        if y[i] == 1:
            hits += 1
            total += hits / rank          # precision at each true positive
    return total / y.sum()

# Six 5-second windows, three species columns (truth and model scores).
truth = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,0,0]])
score = np.array([[.10,.20,.05],[.80,.10,.10],[.30,.40,.20],[.60,.30,.10],[.70,.20,.30],[.20,.50,.10]])

kept = [c for c in range(3) if truth[:, c].sum() > 0]      # BirdCLEF 2024-26: skip classes with no positive
per_class = [auc(truth[:, c], score[:, c]) for c in kept]
print("macro AUC over kept classes", kept, [round(a, 3) for a in per_class], "->", round(np.mean(per_class), 3))

# Padded cmAP (BirdCLEF 2023): add 5 rows that are positive for every class and scored 1.0.
yB, sB = truth[:, 1], score[:, 1]
print("species B AP, raw   ", round(average_precision(yB, sB), 3))
yP, sP = np.concatenate([yB, np.ones(5)]), np.concatenate([sB, np.ones(5)])
print("species B AP, padded", round(average_precision(yP, sP), 3))

def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (r[i-1] != h[j-1]))
    return d[-1, -1] / len(r)

print("WER", round(wer("turn the kitchen light off", "turn kitchen lights off please"), 3))
```

```console
macro AUC over kept classes [0, 1] [1.0, 0.8] -> 0.9
species B AP, raw    0.5
species B AP, padded 0.976
WER 0.6
```

**lwlrap** asks, for each true label of a clip, what fraction of labels ranked at or above it are also true, averaged so each label counts once. **Micro F1 with `nocall`** needs hard decisions, so thresholds become part of the model: the BirdCLEF 2021 winner's "nocall injection" lifted cross-validation from 0.833286 to 0.837063.

## 6. Two leaderboards and the shake-up

The leaderboard you watch is not the one that pays. Kaggle scores a public slice of the test set (from 16% in BirdCLEF 2022 to 46% in Bengali.AI) and ranks the final standings on the private rest.

![Dot plot of the public rank of each competition's private top 3 on a log scale: most sit in the public top 5, the BirdCLEF 2021 winner came from public 17, and the BirdCLEF+ 2026 third place from public 541](/imgs/blogs/kaggle-audio-competitions-how-they-work-9.webp)

Most private top-3 finishers were near the public top; the exceptions are the stories. The BirdCLEF 2021 winner sat 17th in public. In Freesound 2018 the private top three were public 2nd, 9th and 15th, and public 1st finished 4th. In BirdCLEF+ 2026 the third-place team rose from public 541st, while public 2nd fell to private 9th. Freesound 2019 is missing from the plot because the API reports every public score as 0, and a stage-2 re-run bug swapped its first and second places after the deadline.

Many winners had no validation set they trusted. RFCx's winner: "we had to fully rely on public LB as feedback." BirdCLEF 2024's ninth place: "No CV, only public leaderboard." Building a validation set that predicts the private board under domain shift gets its own technique post.

## 7. The full inventory

The 20 competitions, with teams and prizes from Kaggle's API and writeup counts from the series' banks.

| # | Competition (deadline) | Teams | Prize (USD) | Task | Metric | Writeups |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Marinexplore and Cornell Whale Detection (2013-04) | 245 | 10,000 | whale up-call in a 2 s clip | AUC | 7 |
| 2 | ICML 2013 Whale Challenge, Right Whale Redux (2013-06) | 129 | 500 | same, relaunched after a leak | AUC | 6 |
| 3 | MLSP 2013 Bird Classification (2013-08) | 79 | 1,800 | 19 species, 10 s clips | AUC | 7 |
| 4 | NIPS4B 2013 Multi-label Bird Species (2013-11) | 32 | knowledge | 87 classes incl. insects | AUC | 9 |
| 5 | Text Normalization, English (2017-11) | 260 | 25,000 | token to spoken form | token accuracy | 5 |
| 6 | Text Normalization, Russian (2017-11) | 162 | 25,000 | same, in Russian | token accuracy | 6 |
| 7 | TensorFlow Speech Recognition (2018-01) | 1,313 | 25,000 | 1 s commands, 12 labels | accuracy | 14 |
| 8 | Freesound Audio Tagging (2018-08) | 556 | knowledge | 41 everyday sound classes | MAP@3 | 8 |
| 9 | Freesound Audio Tagging 2019 (2019-06) | 880 | 5,000 | 80 labels, noisy subset | lwlrap | 20 |
| 10 | Cornell Birdcall Identification (2020-09) | 1,390 | 25,000 | 264 species in 5 s windows | micro F1 + nocall | 21 |
| 11 | Rainforest Connection Species Detection (2021-02) | 1,143 | 15,000 | 24 species, partial labels | lwlrap | 23 |
| 12 | BirdCLEF 2021 (2021-06) | 816 | 5,000 | 397 species in 5 s windows | micro F1 + nocall | 24 |
| 13 | G2Net Gravitational Wave Detection (2021-09) | 1,219 | 15,000 | signal or noise, 3 detectors | AUC | 24 |
| 14 | BirdCLEF 2022 (2022-05) | 801 | 10,000 | 21 scored Hawaiian species | macro-F1-like | 21 |
| 15 | BirdCLEF 2023 (2023-05) | 1,189 | 50,000 | 264 species, Kenya | padded cmAP | 19 |
| 16 | Bengali.AI Speech Recognition (2023-10) | 744 | 53,000 | Bengali ASR, 18 test domains | WER | 30 |
| 17 | BirdCLEF 2024 (2024-06) | 974 | 50,000 | 182 species, Western Ghats | macro AUC | 17 |
| 18 | BirdCLEF+ 2025 (2025-06) | 2,031 | 50,000 | 206 species, four animal classes | macro AUC | 23 |
| 19 | Brain-to-text '25 (2026-01) | 463 | 9,000 | sentences from neural signals | WER | 4 |
| 20 | BirdCLEF+ 2026 (2026-06) | 4,094 | 50,000 | 234 classes, Brazilian Pantanal | macro AUC | 44 |

Three entries need a note. Text Normalization contains no audio: it tests the front end of a text-to-speech system, turning a written token such as "145" into "one hundred forty five". It is here because there has **never been a Kaggle text-to-speech competition**, and this is the closest Kaggle came. G2Net is gravitational-wave strain from three interferometers, not sound, but it was solved with the same toolbox. Brain-to-text '25's first and second places described their methods only in private summaries to the organisers, so the series covers its four public writeups and says so. Left out on purpose: the whale *photo* contests, Deepfake Detection (video-led) and about 330 community class competitions.

## 8. The four recurring visuals

Every competition post reuses four figures so readers compare like with like. The sound card is in section 2; here are the other three, filled with real examples.

### The recipe strip

Six slots, always in this order: **Front end | Backbone | Head/pooling | Labels | Augment | Inference**, each holding the winner's choice in a few words.

![Three recipe strips stacked: the 2013 whale winner, the 2020 Cornell winner and the 2026 BirdCLEF+ winner, each in the same six slots, with changed slots coloured](/imgs/blogs/kaggle-audio-competitions-how-they-work-10.webp)

SluiceBox (whale, 2013) fed template-matching features from a contrast-enhanced spectrogram to gradient boosting. Ryan Wong (Cornell, 2020) used log-mel, DenseNet121, attention pooling, mixup and a 13-model vote. Nikita Babych (BirdCLEF+, 2026) distilled every CNN towards Google's Perch v2 embeddings, injected expert-labelled soundscape chunks and capped pseudo labels into focal clips, and rank-blended 9 models plus Perch inside 90 CPU minutes.

### The era timeline

One dot per competition at its deadline, coloured by the winning family; each competition post rings its own dot.

![Era timeline 2013 to 2026: 20 dots in six family lanes, from hand features and trees in 2013 through CNNs on spectrograms, SED heads, teacher to pseudo-label to student, and pretrained speech models; Brain-to-text '25 is hollow because its winners are undocumented](/imgs/blogs/kaggle-audio-competitions-how-they-work-11.webp)

The lanes are the thesis in one picture. Hand features and tree ensembles won all four 2013 contests. CNNs on spectrograms took over from 2018; SED heads with frame-level outputs answered weak labels from 2020; and from 2024 the winning family is **teacher, pseudo-label, student**: a strong model labels unlabelled soundscapes and small students trained on those labels fit the CPU budget. Speech moved to pretrained models (Whisper-medium won Bengali.AI). The axis compresses 2014 to 2016, when none of these contests ran.

### The decision log

One row per reasoning step of a top team: **Observation, Hypothesis, Experiment, Evidence (CV or leaderboard delta), Decision**, each with a short quote. A step the team did not write down is "not stated", never filled in from general knowledge.

![Decision log template filled with the 2020 Cornell winner: five rows tagged observation, hypothesis, decision, observation and evidence, with short quotes and greyed "not stated" cells wherever the writeup gives no number](/imgs/blogs/kaggle-audio-competitions-how-they-work-12.webp)

Read it top to bottom and you watch a person think: a baseline that "had over 80 million parameters" for about 100 files per class, a hypothesis that a smaller backbone "wouldn't overfit as much", DenseNet121 as the decision, and "My CV didn't match the public LB at all" as the reason the leaderboard became the judge. The grey cells are the log telling you exactly how much the team showed. First place gets at least 4 rows, second and third at least 3.

## 9. How the series reads every writeup

The banks behind this series hold 332 published writeups across the 20 competitions, from 4 for Brain-to-text '25 to 44 for BirdCLEF+ 2026.

![Bars of published writeups per competition in date order, coloured by the winner's family: 7 for the 2013 whale contest up to 44 for BirdCLEF+ 2026, 332 in total](/imgs/blogs/kaggle-audio-competitions-how-they-work-13.webp)

Counting rules differ slightly by bank (BirdCLEF 2021 adds 9 CLEF working notes to its 24, and several 2013 writeups are comments in a shared thread). Per era: 29 for 2013, 11 for Text Normalization, 42 for Speech Commands and the Freesounds, 113 for 2020 to 2022, 137 for 2023 to 2026.

Each competition post gives the **top 10** full subsections (what, why on this data, how implemented, what it bought), adds decision logs for ranks 1 to 3, and gives **every other writeup** a compact technique paragraph with its own numbers, then closes with a **technique matrix** (teams × techniques) and a "what did not work" section.

The series has 24 posts. Published alongside this one: [*the 2013 whale and bird challenges*](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions), [*Text Normalization*](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions), [*TensorFlow Speech Commands*](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions), [*Freesound Audio Tagging 2018*](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions) and [*Freesound Audio Tagging 2019*](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions). Then: [*Cornell Birdcall*](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions), [*RFCx*](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions), [*BirdCLEF 2021*](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions), [*BirdCLEF 2022*](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions), [*G2Net*](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions) and [*Bengali.AI Speech Recognition*](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions). Then: [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions), [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions), [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions), the synthesis [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes) and [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions). Then the technique posts on [*front ends*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt), [*weak labels and SED heads*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads), [*pseudo-labelling and distillation*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation), [*augmentation*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook) and [*validation and CPU inference*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference), and the closing [*playbook*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-speech-competitions-playbook).

## 10. Three stories the banks tell before any model

**The whale file-order leak (2013).** Christopher Hefele noticed the whale clips "are not randomly ordered & numbered" and that "the same sort of ordering exists in the test set, too." The host confirmed both prize winners used it, while noting it "might not be something reliable" for real detection. The ICML follow-up was relaunched after he found another leak in its first week.

**The re-run that swapped first and second (Freesound 2019).** Kernels re-ran on the private test after the deadline, and a dataset-versioning bug changed some scores. Kaggle's fix moved Ruslan Baikulov up from second to first; the final gap was 0.75980 to 0.75913 lwlrap.

**The agents arrive (BirdCLEF+ 2026).** The winner used Claude Code for software while keeping modelling decisions himself; 2nd and 6th used it too, and 8th used Codex. A fully autonomous Claude Code entry was removed from the competition.

## When to reach for this series, and when not

Reach for it when a new audio task has a train/test gap, weak labels or a fixed inference budget: start with the competition whose sound card looks most like your data, then the technique post for the lever you need.

Do not reach for it for audio *generation*: Kaggle has never run a text-to-speech or music contest, so start from our [ASR training](/blog/machine-learning/speech-to-text/training-asr-models) and audio generation posts instead. And treat every leaderboard gap below about 0.001 with suspicion: the 2013 whale top two finished 0.00006 AUC apart and the TF Speech top two 0.00012 apart, which is a coin flip, not a lesson.

## References

### Competitions

- [Marinexplore and Cornell University Whale Detection Challenge](https://www.kaggle.com/competitions/whale-detection-challenge)
- [ICML 2013 Whale Challenge, Right Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux)
- [MLSP 2013 Bird Classification Challenge](https://www.kaggle.com/competitions/mlsp-2013-birds)
- [Multi-label Bird Species Classification, NIPS 2013](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013)
- [Text Normalization Challenge, English](https://www.kaggle.com/competitions/text-normalization-challenge-english-language)
- [Text Normalization Challenge, Russian](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language)
- [TensorFlow Speech Recognition Challenge](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge)
- [Freesound General-Purpose Audio Tagging Challenge](https://www.kaggle.com/competitions/freesound-audio-tagging)
- [Freesound Audio Tagging 2019](https://www.kaggle.com/competitions/freesound-audio-tagging-2019)
- [Cornell Birdcall Identification](https://www.kaggle.com/competitions/birdsong-recognition)
- [Rainforest Connection Species Audio Detection](https://www.kaggle.com/competitions/rfcx-species-audio-detection)
- [BirdCLEF 2021](https://www.kaggle.com/competitions/birdclef-2021)
- [G2Net Gravitational Wave Detection](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection)
- [BirdCLEF 2022](https://www.kaggle.com/competitions/birdclef-2022)
- [BirdCLEF 2023](https://www.kaggle.com/competitions/birdclef-2023)
- [Bengali.AI Speech Recognition](https://www.kaggle.com/competitions/bengaliai-speech)
- [BirdCLEF 2024](https://www.kaggle.com/competitions/birdclef-2024)
- [BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025)
- [Brain-to-text '25](https://www.kaggle.com/competitions/brain-to-text-25)
- [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)

### Writeups by rank (winners and the threads quoted above)

- [Whale Detection: SluiceBox 1st place (approaches thread)](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156)
- [Whale Detection: Hefele's file-ordering post](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4078)
- [Whale Detection: host summary](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4472)
- [ICML Right Whale Redux: SluiceBox 1st place thread](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871)
- [MLSP 2013 Birds: beluga 1st place](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457)
- [NIPS4B 2013: Mario Lasseck 1st place discussion](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383)
- [Text Normalization English: sergey.kozub 1st place comments](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963)
- [Text Normalization Russian: Lesha u. Zubr 1st place](https://github.com/amokeev/ru_norm_kaggle)
- [TF Speech: Heng-Ryan-See 1st place](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728)
- [Freesound 2018: Cochlear.ai 1st place report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Jeong_102.pdf)
- [Freesound 2019: Ruslan Baikulov 1st place](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924)
- [Freesound 2019: stage-2 re-run bug announcement](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/98017)
- [Cornell Birdcall: Ryan Wong 1st place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution)
- [RFCx: Watercooled 1st place](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution)
- [BirdCLEF 2021: 1st place quick solution](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution)
- [BirdCLEF 2021: 1st place detailed solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927)
- [G2Net: KDL 1st place, deep learning part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part)
- [G2Net: KDL 1st place, DSP part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275507)
- [BirdCLEF 2022: KDL 1st place](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)
- [BirdCLEF 2023: Volodymyr 1st place](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y)
- [Bengali.AI Speech: chimege 1st place](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution)
- [BirdCLEF 2024: Team Kefir 1st place](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution)
- [BirdCLEF+ 2025: Nikita Babych 1st place](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [BirdCLEF+ 2026: Nikita Babych 1st place](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)

### Code

- [SluiceBox whale detection code (moby)](https://github.com/nmkridler/moby)
- [Cochlear.ai Freesound 2018 code](https://github.com/finejuly/dcase2018_task2_cochlearai)
- [argus-freesound, Freesound 2019 1st place code](https://github.com/lRomul/argus-freesound)
- [BirdCLEF 2021 1st place code](https://github.com/namakemono/kaggle-birdclef-2021)
- [Brain-to-text '25 baseline](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)

### Papers and other sources

- [Sproat and Jaitly, RNN approaches to text normalization (arXiv 1611.00068)](https://arxiv.org/abs/1611.00068)
- [Rakib et al., OOD-Speech Bengali dataset (arXiv 2305.09688)](https://arxiv.org/abs/2305.09688)
- [BIT, Brain-to-text '25 third place method (arXiv 2511.21740)](https://arxiv.org/abs/2511.21740)
- [NIPS4B 2013 proceedings](https://sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf)
- [CEUR-WS Vol-2936, LifeCLEF 2021 working notes](https://ceur-ws.org/Vol-2936/)
- [CEUR-WS Vol-3180, LifeCLEF 2022 working notes](https://ceur-ws.org/Vol-3180/)

**Related posts in this series**

- [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
- [Text Normalization](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions)
- [TensorFlow Speech Commands](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions)
- [Freesound Audio Tagging 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [RFCx](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [G2Net](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions)
- [Bengali.AI Speech Recognition](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions)
- [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions)
- [How Kaggle LLM competitions actually work: notebooks, hidden tests and the five levers that win](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [From waveform to picture: audio front ends on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt)
- [Weak labels and SED heads](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads)
- [Pseudo-labelling and distillation for audio](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation)
- [The audio augmentation playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook)
- [Validation and CPU inference for audio competitions](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference)
- [The Kaggle audio and speech playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-speech-competitions-playbook)
