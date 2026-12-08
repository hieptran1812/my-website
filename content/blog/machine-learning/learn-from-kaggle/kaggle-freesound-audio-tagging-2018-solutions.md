---
title: "Kaggle Freesound Audio Tagging 2018: how log-mel CNNs, mixup and noisy-label tricks won 41 everyday sounds"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A complete walk through all 21 published writeups from Kaggle's Freesound General-Purpose Audio Tagging challenge (DCASE 2018 Task 2): how the clips sound, why MAP@3 and a 300-file public leaderboard shaped the game, how Cochlear.ai, Matthias Dorfer and Surrey CVSSP reasoned their way to the top, and the recipe of log-mel CNNs, mixup and noisy-label handling that became the audio default."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "audio-tagging", "log-mel-spectrogram", "mixup", "noisy-labels", "pseudo-labeling", "ensembling", "dcase"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** Freesound General-Purpose Audio Tagging (March 29 to July 31, 2018, 556 teams, knowledge prize, run as DCASE 2018 Task 2) asked for the top 3 guesses of one label per clip across 41 everyday sounds, from a knock on a door to a glockenspiel. About 5.8k of the 9.5k training labels were never checked by a human, and the public leaderboard used only about 300 clips. **Cochlear.ai won (private MAP@3 0.9538)** with a single-block DenseNet on log-mel and on raw waveform, aggressive mixup, a batch rule that silently drops the noisiest unverified clips, and a 30-model geometric mean. Every one of the ten top writeups we analyse fed the network a mel-scaled spectrogram, used mixup or clip mixing, and shipped an ensemble. **The lesson:** in 2018 the architecture stopped mattering much; the edge moved to *what you let the network learn from* (which labels, which crops, which mixtures) and *which validation you trust*.

![Recipe strip: the six slots of the winning Cochlear.ai system](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-1.webp)

The strip is the series frame: six slots every audio competition fills, here with the 1st-place choices. Slots one, five and six turn out nearly identical across the top ten; the real fight was in slot four, the labels. The orientation post [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) and the sibling [*Freesound Audio Tagging 2019*](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) (the same task a year later, with noisier labels) are in this series; for public and private leaderboards in general, see the [LLM competitions orientation](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

We found **21 published writeups** (8 Kaggle posts or DCASE reports linked from the competition, DCASE 2018 Task 2 technical reports from 12 more teams, and one detailed Kaggle forum post; Gyat's two documents count once), and all 21 are covered below.

## 1. The task by ear

Imagine a shoebox of 9,500 sound clips scraped from [Freesound](https://freesound.org), a website where anyone uploads recordings. Someone has written a tag on each: "Knock", "Violin", "Fireworks", "Microwave oven", "Scissors". You have to build a machine that hears a new clip and writes the right tag. That is the whole competition.

Each clip is 16-bit, 44.1 kHz mono audio, 300 milliseconds to 30 seconds long, in one of 41 categories from Google's AudioSet ontology (instruments, household noises, human sounds, gunshots and fireworks), with 94 to 300 training clips per category.

A network cannot listen, so the first step is to turn sound into a picture, a **spectrogram**: chop the audio into short overlapping windows, measure the energy of each window at each pitch, and stack the windows left to right. Time runs along x, pitch up y, loudness becomes darkness. A **log-mel spectrogram** squeezes the pitch axis the way human hearing does (fine at low pitches, coarse at high ones) and takes the log of energy so a whisper and a shout fit on one scale. The primer [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) walks through it, and [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) covers the Fourier transform underneath.

![Sound card: a training Knock clip with a long silent tail next to a test clip of a sustained violin tone](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-2.webp)

On the left of the sound card, a knock is three short vertical stripes (energy at every pitch at once) and a long quiet tail; Matthias Dorfer reports one Knock clip that shrank from 435 to 186 frames once its silence was trimmed. On the right, a violin is a stack of horizontal lines: a pitch plus its harmonics, sustained. Unlike the bird competitions later in this series, train and test come from the same source, so the train/test gap is small. The gap that matters lives in the labels.

![The FSDKaggle2018 dataset drawn to scale: verified versus non-verified training labels, scored versus padding test clips, and the public slice](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-3.webp)

Of about 9.5k training clips, about 3.7k had a human-checked ("manually verified") label; the other 5.8k carried unchecked tags, with noise estimated at up to 30 to 35% in the worst categories. Of about 9.4k test clips only about 1.6k were scored, the rest padding against hand labelling, and the public leaderboard used about 300 of them, 19%.

Rules: two submissions a day, two final picks, no extra Freesound data, other external data only if posted to the forum within a week of the deadline. A technical report was required for the DCASE ranking, which is why this competition has an unusually rich written record.

## 2. What made it hard

Three things, in decreasing order of how much they decided the final board.

**Noisy labels on 61% of the training set.** Train on the 5.8k unverified clips as if every tag were right and the network learns wrong pairings; throw them away and you lose most of your data. Most of the interesting engineering in the writeups is about the point in between.

**A public leaderboard on 300 clips.** One clip moved from a miss to a right first guess changes MAP@3 by about 0.0033. The private top 10 span 0.9429 to 0.9538, about 3.3 clips' worth on the public slice, so public rank was nearly noise.

**Variable length.** Clips run from 0.3 to 30 seconds, so every team had to decide how to crop, pad, chunk or repeat, in training and at test. SainathAdapa's ablation below puts a number on it.

## 3. The metric on a toy example

The score is **MAP@3**, mean average precision at 3. You submit up to three labels per clip, in order. Because each clip has exactly one true label, the per-clip score is simple: 1 if your first guess is right, 1/2 if your second is, 1/3 if your third is, and 0 if the truth is not in your three. The leaderboard averages that over all scored clips.

$$
\text{MAP@3} = \frac{1}{U}\sum_{u=1}^{U} \frac{1}{\mathrm{rank}_u}, \qquad \frac{1}{\mathrm{rank}_u} = 0 \text{ if the true label is not in the top 3}
$$

Here $U$ is the number of scored clips and $\mathrm{rank}_u$ is the position (1, 2 or 3) of the true label among your guesses for clip $u$.

![MAP@3 worked by hand on four clips: scores 1, 1/2, 1/3 and 0 average to 0.458](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-4.webp)

In the toy (made-up guesses) the four clips score 1, 1/2, 1/3 and 0: MAP@3 is 0.458 while top-1 accuracy is 0.25. The metric pays partial credit, so a model unsure between Cello and Violin should say both, and MAP@3 always sits above accuracy: Dorfer's private 0.9518 is 92.61% top-1.

```python
# Illustrative toy: MAP@3 when every clip has exactly one true label.
def ap_at_3(truth, guesses):
    for k, g in enumerate(guesses[:3], start=1):
        if g == truth:
            return 1.0 / k          # right at guess k scores 1/k
    return 0.0                      # not in the top 3 scores 0

clips = [
    ("Knock",     ["Knock", "Scissors", "Chime"]),
    ("Telephone", ["Chime", "Telephone", "Squeak"]),
    ("Squeak",    ["Scissors", "Gunshot", "Squeak"]),
    ("Fireworks", ["Gunshot", "Knock", "Chime"]),
]
scores = [ap_at_3(t, g) for t, g in clips]
top1 = sum(g[0] == t for t, g in clips) / len(clips)
print("per clip:", [round(s, 3) for s in scores])
print(f"MAP@3 = {sum(scores) / len(scores):.3f}   top-1 accuracy = {top1:.3f}")
```

```console
per clip: [1.0, 0.5, 0.333, 0.0]
MAP@3 = 0.458   top-1 accuracy = 0.250
```

Since only the *ranking* of the three guesses matters, several teams combined models by geometric mean or rank averaging rather than plain probability averaging.

## 4. The scorecard

| Rank | Team | Private | Public rank | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Cochlear.ai | 0.95381 | 2 | SE-DenseNet on log-mel and wave, mixup, loss masking | [report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Jeong_102.pdf) |
| 2 | Matthias Dorfer CPJKU | 0.95175 | 9 | Iterative self-verification of labels | [paper](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Dorfer_999.pdf) |
| 3 | Surrey CVSSP | 0.95124 | 15 | Silence-split chunks, pseudo-labels, 8-model stacker | [report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Iqbal_89.pdf) |
| 4 | NUDT | 0.94983 | 1 | 3-channel log-mel CNN zoo, GBDT stack | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/62634) |
| 5 | Emilia_NTU | 0.94957 | 11 | Noise normalisation, pseudo-label rounds | [report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Nguyen_106.pdf) |
| 6 | [ods.ai] Alejandro | 0.94931 | 17 | no writeup | no writeup |
| 7 | Deep Lake | 0.94778 | 7 | Raw 1D + mel 2D fused | [report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Wilhelm_109.pdf) |
| 8 | SainathAdapa | 0.94328 | 8 | Variable-length crops, 300-view TTA | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/64262) |
| 9 | hearingwolistening | 0.94303 | 16 | no writeup | no writeup |
| 10 | Daniel Havir | 0.94290 | 24 | no writeup | no writeup |

Three of the top ten (ranks 6, 9 and 10) never published a method, on Kaggle or in DCASE. To keep ten full analyses, we follow the brief of this series and take the next-ranked writeups: Kuaiyu (11th), daisukelab (14th) and Kevin Wilkinghoff (15th).

![Public rank against final private rank for the private top 10: NUDT fell from 1st to 4th, Surrey climbed from 15th to 3rd](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-5.webp)

The slope chart is the 300-clip problem made visible. The private top three were public 2nd, 9th and 15th; NUDT led the public board at 0.97785 and finished 4th. Only Deep Lake and SainathAdapa held their place. Dorfer picked his final submission by local cross-validation, because each of his four folds held about 900 verified clips, three times the public slice. He finished 2nd.

## 5. First place: Cochlear.ai

Il-Young Jeong and Hyungui Lim of Cochlear.ai built everything around one observation and its side effects.

### The observation: real sound is already a mixture

The analogy is a busy kitchen. When you hear it, you do not hear "the kitchen sound"; you hear a kettle, a knife on a board and a radio, added together. Recorded audio is a linear sum of sources. Cochlear's report puts it as: "an audio signal captured in real-world can be considered as a linear mixture of various 'source' signals." So if you add two training clips together, you have not made an unnatural sample; you have made a plausible recording of two things happening at once.

That is what **mixup** does. Take two training clips $x_j$ and $x_k$ with labels $y_j$ and $y_k$, pick a weight $\lambda$ between 0 and 1, and train on

$$
\hat{x} = \lambda x_j + (1-\lambda) x_k, \qquad \hat{y} = \lambda y_j + (1-\lambda) y_k .
$$

On images mixup makes double exposures that never occur in nature; on audio it makes something that does. Cochlear drew $\lambda$ from a Beta(0.4, 0.4) distribution, which puts most draws near 0 or 1, and then constrained it to stay above 0.5 "so the data of target class ... is always predominant". They also rescaled each clip to its own peak and multiplied by a random volume factor before mixing, so the network saw the same sound at different loudnesses.

<figure class="blog-anim">
<svg viewBox="0 0 760 360" role="img" aria-label="Mixup of two synthetic spectrograms: a Knock clip with vertical strikes and a Violin clip with horizontal harmonics are blended with weight lambda sweeping from 0.5 to 0.9 and back, and the target label weights change in step" style="width:100%;height:auto;max-width:860px">
<style>
.m1-box{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.m1-k{stroke:var(--text-primary,#1f2937);stroke-linecap:round}
.m1-v{stroke:var(--text-primary,#1f2937);stroke-linecap:round}
.m1-t{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.m1-s{font:13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.m1-acc{fill:var(--accent,#6366f1)}
.m1-rest{fill:var(--border,#d1d5db)}
@keyframes m1-kop{0%{opacity:.5}100%{opacity:.9}}
@keyframes m1-vop{0%{opacity:.5}100%{opacity:.1}}
@keyframes m1-bar{0%{transform:scaleX(.5)}100%{transform:scaleX(.9)}}
@keyframes m1-mv{0%{transform:translateX(0)}100%{transform:translateX(160px)}}
.m1-kmix{animation:m1-kop 5s ease-in-out infinite alternate}
.m1-vmix{animation:m1-vop 5s ease-in-out infinite alternate}
.m1-fill{transform-box:fill-box;transform-origin:left center;animation:m1-bar 5s ease-in-out infinite alternate}
.m1-ptr{animation:m1-mv 5s ease-in-out infinite alternate}
@media (prefers-reduced-motion:reduce){.m1-kmix{animation:none;opacity:.7}.m1-vmix{animation:none;opacity:.3}.m1-fill{animation:none;transform:scaleX(.7)}.m1-ptr{animation:none;transform:translateX(80px)}}
</style>
<text class="m1-t" x="20" y="28">mixup: x = lambda x_knock + (1 - lambda) x_violin</text>
<text class="m1-s" x="20" y="48">lambda kept above 0.5 so the target stays dominant (synthetic, redrawn spectrograms)</text>
<text class="m1-t" x="20" y="78">Knock</text>
<rect class="m1-box" x="20" y="86" width="180" height="120" rx="6"/>
<g class="m1-k" stroke-width="7">
<line x1="50" y1="94" x2="50" y2="198"/>
<line x1="105" y1="94" x2="105" y2="198"/>
<line x1="160" y1="94" x2="160" y2="198"/>
</g>
<text class="m1-t" x="214" y="150">+</text>
<text class="m1-t" x="240" y="78">Violin</text>
<rect class="m1-box" x="240" y="86" width="180" height="120" rx="6"/>
<g class="m1-v" stroke-width="6">
<line x1="250" y1="190" x2="410" y2="190"/>
<line x1="250" y1="165" x2="410" y2="165" opacity=".8"/>
<line x1="250" y1="140" x2="410" y2="140" opacity=".6"/>
<line x1="250" y1="115" x2="410" y2="115" opacity=".4"/>
</g>
<text class="m1-t" x="434" y="150">=</text>
<text class="m1-t" x="460" y="78">mixed input</text>
<rect class="m1-box" x="460" y="86" width="280" height="120" rx="6"/>
<g class="m1-v m1-vmix" stroke-width="6">
<line x1="470" y1="190" x2="730" y2="190"/>
<line x1="470" y1="165" x2="730" y2="165" opacity=".8"/>
<line x1="470" y1="140" x2="730" y2="140" opacity=".6"/>
<line x1="470" y1="115" x2="730" y2="115" opacity=".4"/>
</g>
<g class="m1-k m1-kmix" stroke-width="7">
<line x1="510" y1="94" x2="510" y2="198"/>
<line x1="600" y1="94" x2="600" y2="198"/>
<line x1="690" y1="94" x2="690" y2="198"/>
</g>
<text class="m1-s" x="20" y="232">time -&gt;   pitch ^   loudness = darkness</text>
<text class="m1-t" x="20" y="268">target weights</text>
<rect class="m1-rest" x="180" y="252" width="400" height="28" rx="4"/>
<rect class="m1-acc m1-fill" x="180" y="252" width="400" height="28" rx="4"/>
<text class="m1-s" x="590" y="264">accent = Knock (lambda)</text>
<text class="m1-s" x="590" y="280">grey = Violin (1 - lambda)</text>
<line x1="380" y1="290" x2="380" y2="300" stroke="var(--text-secondary,#6b7280)"/>
<line x1="460" y1="290" x2="460" y2="300" stroke="var(--text-secondary,#6b7280)"/>
<line x1="540" y1="290" x2="540" y2="300" stroke="var(--text-secondary,#6b7280)"/>
<text class="m1-s" x="366" y="318">0.5</text>
<text class="m1-s" x="446" y="318">0.7</text>
<text class="m1-s" x="526" y="318">0.9</text>
<g class="m1-ptr">
<rect class="m1-acc" x="376" y="322" width="8" height="14" rx="2"/>
</g>
<text class="m1-s" x="20" y="334">lambda sweeps 0.5 -&gt; 0.9 -&gt; 0.5</text>
</svg>
<figcaption>Mixup blends a Knock clip and a Violin clip: as lambda sweeps from 0.5 to 0.9 and back, the Knock strikes darken, the Violin harmonics fade, and the target weights move in step (lambda for Knock, 1 - lambda for Violin). Reduced motion freezes on lambda = 0.7.</figcaption>
</figure>

```python
# Illustrative toy: mixup with lambda forced above 0.5 (Cochlear.ai's variant).
# max(lam, 1 - lam) is one way to enforce the constraint; the report does not say how.
import random
random.seed(0)

def beta_above_half(a=0.4):
    lam = random.betavariate(a, a)
    return max(lam, 1.0 - lam)               # target class always dominant

knock  = [0.9, 0.1, 0.8, 0.0]                # four "pixels" of a spectrogram
violin = [0.2, 0.7, 0.2, 0.7]
for _ in range(3):
    lam = beta_above_half()
    mixed = [round(lam * k + (1 - lam) * v, 2) for k, v in zip(knock, violin)]
    print(f"lambda={lam:.2f}  x={mixed}  y={{Knock: {lam:.2f}, Violin: {1 - lam:.2f}}}")
```

```console
lambda=0.62  x=[0.63, 0.33, 0.57, 0.27]  y={Knock: 0.62, Violin: 0.38}
lambda=0.78  x=[0.74, 0.23, 0.67, 0.16]  y={Knock: 0.78, Violin: 0.22}
lambda=0.96  x=[0.87, 0.13, 0.77, 0.03]  y={Knock: 0.96, Violin: 0.04}
```

### The side effect: a network that struggles to fit

Strong mixup had a cost: it "meaningfully prevents overfitting and increases validation/test accuracy", but it "makes the minimization of training loss difficult." So they designed the network for *training efficiency* rather than capacity.

The backbone is a DenseNet with a single block. In a DenseNet each layer receives the outputs of *all* earlier layers, so gradients have a short path from output to input; one block means "the very first logmel or waveform can be reached even to the very last layer." Each module is BN, ReLU, 1x1 and 3x3 convolutions, a squeeze-and-excitation step (a tiny side network that learns how much to trust each channel), concatenation and 2x2 max pooling. The log-mel model has 8 modules and about 11M parameters; the waveform model uses 1x3 convolutions, 15 modules and about 16M. Both were trained from scratch.

The head is eight parallel classifiers, each a global average pool plus softmax, averaged: "larger n helps to accelerates the training procedure, while there was no improvement in terms of maximum validation accuracy." More dense blocks "makes the training slower", so they stopped at one.

The front end is plain: log-mel computed on the GPU inside the model (with the Keras library kapre), each mel band normalised, clips resampled to 16, 32 or 44.1 kHz and cut to 64,000 samples (4 s at 16 kHz) from a random offset, or zero-padded. A low rate "may lose useful information in high frequency, but it will be easier to analyze longer temporal range", so they trained all three. Silence removal and pre-emphasis were dropped: "we could not find meaningful improvements."

### The label trick: batch-wise loss masking

Every mini-batch holds 41 clips, exactly one per class, so rare classes are never starved. Within each batch, Cochlear computes each clip's loss and then refuses to learn from the worst unverified ones. The rule: a clip contributes to the gradient if it is verified, *or* if its loss is below $\mu = 0.8 \times \max_n C_n$, the largest loss in that batch scaled by 0.8.

![Batch-wise loss masking on an illustrative batch of eight clips: two unverified clips above the 2.88 threshold are dropped, a verified clip above it is kept](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-6.webp)

The intuition: a clip the network finds *extremely* surprising relative to the rest of the batch is more likely mislabelled than hard, while a verified clip always gets the benefit of the doubt. The threshold moves with the batch, so it only ever drops the outliers. The reported effect: "this masking technique improves the cross-validation accuracy about 1 percent point."

```python
# Illustrative toy: Cochlear.ai-style batch-wise loss masking (8 clips, not 41).
losses   = [0.3, 2.9, 0.5, 0.4, 3.1, 1.2, 3.6, 0.2]
verified = [1,   1,   1,   0,   0,   0,   0,   0]
alpha = 0.8                                   # the team's empirical choice

mu = alpha * max(losses)                      # threshold set by this batch
mask = [1 if v == 1 or c < mu else 0 for c, v in zip(losses, verified)]
kept = sum(m * c for m, c in zip(mask, losses))

print(f"threshold mu = {mu:.2f}")
print("mask:", mask)
print(f"loss that reaches the gradient: {kept:.1f} of {sum(losses):.1f}")
```

```console
threshold mu = 2.88
mask: [1, 1, 1, 1, 0, 1, 0, 1]
loss that reaches the gradient: 5.5 of 12.2
```

Training used Adam with a stepped learning rate (1e-3, 1e-4, 1e-5) for 300k iterations at 150 to 200 seconds per 1k on a Tesla P100: roughly 12.5 to 16.7 GPU-hours per model, and the final system had 30 models.

### The ensemble

![Thirty models in a grid: three sample rates by two input types by five folds, and the private score of each submitted subset](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-7.webp)

The final answer is a weighted geometric mean, $y = \exp\big(\tfrac{1}{N}\sum_n w_n \log y_n\big)$, over 3 sample rates x 2 models x 5 folds = 30 models, weighting log-mel 0.6 and waveform 0.4 "because logmel-based model shows relatively better accuracy in the cross-validation experiments." Look at the right-hand column: publicly the 30-model and 20-model submissions both scored 0.975 and the 5-model one 0.972; privately 0.9538, 0.9506 and 0.9405. The extra models bought a full point the 300-clip public board could not see.

### Cochlear.ai decision log

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| Preprocessing candidates | not stated | Silence removal, pre-emphasis | "could not find meaningful improvements" | Resampling only |
| Real audio is a sum of sources | Mixup matches the physics | Mixup Beta(0.4, 0.4), lambda above 0.5, volume scaling | "prevents overfitting", no number | Keep strong mixup |
| Strong mixup slows fitting | Optimise for training efficiency | Vary heads and dense blocks | More heads train faster; more blocks slower | 1 block, 8 heads |
| Unverified labels are noisy | Top-loss unverified clips are mostly wrong | Mask above 0.8 x batch max | About +1 point CV accuracy | Keep, alpha = 0.8 |
| Log-mel beats waveform in CV | not stated | 3 rates x 2 inputs x 5 folds | Private 0.9538 (30) vs 0.9506 (20) vs 0.9405 (5) | Weights 0.6 / 0.4, 30 models |

Read top to bottom, the log is one chain: sound is a mixture, so lean on mixup, then fix what mixup breaks (slow fitting) with architecture and what the data breaks (noisy targets) with masking.

## 6. Second place: Matthias Dorfer, and the art of letting a model vouch for a label

Matthias Dorfer (with Gerhard Widmer, JKU Linz) took one idea further than anyone: **iterative self-verification**. Think of homework where some answers were copied wrong from the board. You cannot ask the student who wrote a page, but you can ask an independent reader who has never seen it; if the reader is very sure and agrees, the page goes to the trusted pile.

The danger that shapes the design: a network "would learn the entire training set by heart, even in the presence of noisy labels, and its prediction become worthless for the verification strategy." So four folds are built from separate stratified splits of verified and unverified data, every unverified clip is checked by a model that never trained on it, and only verified clips are used for model selection.

![Self-verification of one unverified clip: 25 random excerpts, an averaged posterior, three acceptance rules, and the accuracy curve over iterations](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-8.webp)

On the left (class names and losing probabilities illustrative), the held-out model averages its predictions over K = 25 random 384-frame excerpts. The label is accepted only if it is the top class, its averaged probability exceeds 0.95, and its class has fewer than 40 self-verified clips (to avoid "shifting the original label distribution"). The model is fine-tuned on verified plus self-verified clips for 30 epochs, and the loop repeats ten times. On the right, local accuracy: 93.87% at first, 95.56% after one round, 96.01% at the best round, the seventh.

```python
# Illustrative toy: Dorfer's three rules for accepting an unverified label.
def accept(given, mean_posterior, verified_so_far, cap=40, thresh=0.95):
    best = max(mean_posterior, key=mean_posterior.get)
    return (best == given                        # 1. the model agrees
            and mean_posterior[given] > thresh   # 2. and is very sure
            and verified_so_far[given] < cap)    # 3. class not over-filled

counts = {"Chime": 12, "Gong": 40}
print(accept("Chime", {"Chime": 0.97, "Gong": 0.02, "Telephone": 0.01}, counts))
print(accept("Chime", {"Chime": 0.81, "Gong": 0.15, "Telephone": 0.04}, counts))
print(accept("Gong",  {"Gong": 0.99, "Chime": 0.01}, counts))
```

```console
True
False
False
```

The third call fails only because Gong hit its cap: an easy class must not flood the trusted pile.

The rest is a careful baseline: silence clipped with SoX, 32 kHz, 1024-sample STFT, two spectrogram versions (192-sample hop with perceptual weighting and 128 mel bands; 128-sample hop with a 128-band log filterbank), every clip repeated or clipped to 3,000 frames. The network is a VGG-style fully convolutional net of 14.9M parameters ending in 41 maps, one per class, then **global average pooling** and softmax: each class draws a heat map over the spectrogram and its score is the average heat. This "consistently outperforms networks using fully connected layers", and with no fixed-size layer the net trains on 384-frame excerpts but predicts on all 3,000 frames.

Training: Adam at 0.001, batch 100, 500 epochs, mixup alpha 0.3 for the initial model only, none during fine-tuning. The submission averaged three networks (two on version 1, one on version 2): private 0.9518, public 0.9563. F-scores were above 0.8 for every class except Squeak, Fireworks and Glockenspiel.

### Dorfer decision log

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| 5,800 unverified labels, up to 35% noise | A model that never trained on a clip can vouch for it | Held-out folds; K = 25, threshold 0.95, cap 40 | 93.87% to 95.56% (round 1) to 96.01% (round 7) | Fine-tune 7 x 30 epochs |
| Public board is about 300 files | 900-file local folds judge better | Select on 4-fold CV only | Public 9th, private 2nd | Ignore the public board |
| FC heads underperform | not stated | GAP over class maps vs FC | "consistently outperforms", no number | Fully convolutional, full-clip test |
| Two spectrogram variants | not stated | Average 3 nets | Private 0.9518, public 0.9563 | Submit the 3-net average |

Where Dorfer and Cochlear disagree: Cochlear *removes* suspicious clips per batch and learns from the rest of the unverified set; Dorfer *promotes* only clips a held-out model vouches for. Both gained one to two points of local accuracy; neither tested the other's rule.

## 7. Third place: Surrey CVSSP, silence splitting and a stacker

Turab Iqbal, Qiuqiang Kong, Mark Plumbley and Wenwu Wang (University of Surrey) built the most systematic ensemble of the top three. First, silence: "Long sequences of silence were deemed to be unhelpful, and were therefore detected and removed." Any stretch below a loudness threshold for at least 500 ms is cut, and the loud sections become separate inputs, each keeping 500 ms of silence at its edges.

![Silence splitting on a synthetic waveform: two loud sections separated by silence, the -48 and -56 dBFS thresholds, non-overlapping 2-second chunks, and the CV scores of single models, their mean and the stacker](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-9.webp)

Look at the threshold lines. The default -48 dBFS (decibels below the loudest possible sample) "was found to overcrop the sounds" for fast-decaying transients like a knock, so those used -56 dBFS. The audio becomes 64-band log-mel at 32 kHz in two configurations (window 1024 and hop 512, or 512 and 256), cut into non-overlapping 128 x 64 chunks (2 s or 1 s), which "gave better results" than overlapping ones.

Four architectures per configuration make eight models: VGG13, a CRNN (convolutions, then a bidirectional 512-unit GRU that reads the chunk as a time sequence), and gated versions of both (each convolution multiplied by a learned 0-to-1 gate). Mixup drew $\lambda$ uniformly, from Beta(1, 1).

For labels, their reasoning is the clearest statement of when pseudo-labelling works: "For pseudo-labeling to be effective, the error rate of the classifier should be lower than the noise rate of the original labels, which was stated to be 35 % at most." Unverified clips get a loss weight of 0.7 with their original labels, or 0.9 once relabelled by a previously trained classifier, and a clip is promoted to verified when that classifier agrees with its label at confidence 0.7 or more. Promotion "has no effect on its own, it needs to be used in tandem with the second technique."

At test time chunk predictions merge per clip by geometric mean ("less sensitive to outliers"), the best four epochs per model are averaged, and an L2 logistic regression with class weights stacks the 8 x 41 out-of-fold probabilities. On verified training clips (right of the figure): single models 0.950 to 0.958, plain mean 0.968, stacking 0.972. On the private set, 8 stacked models scored 0.951 against 0.948 for 4: "the difference is minor."

### Surrey CVSSP decision log

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| Long silences in clips | Silence is unhelpful | RMS threshold -48 dBFS | Default over-cropped transients | -56 dBFS for transients |
| Up to 35% label noise | Relabel only if error rate is below 35% | Loss weights 0.7 / 0.9, promotion at 0.7 | Promotion alone "has no effect" | Use both together |
| Chunks may overlap | not stated | Overlapping vs not | Non-overlapping "gave better results" | Non-overlapping chunks |
| Single models near 0.95 CV | not stated | Mean vs LR stacking | CV 0.968 vs 0.972; private 0.948 (4) vs 0.951 (8) | Stack all 8 |

Surrey bet on *diversity of views* rather than one strong network, and the stacker is where that bet paid.

## 8. Ranks 4 to 15: seven more full solutions

### 4th, NUDT: three-channel spectrograms and a meta-learner

NUDT (Kele Xu, Boqing Zhu, Dezhi Wang and colleagues) led the public board and finished 4th at 0.94983. Their input idea, shared by Kuaiyu and IBM, makes a spectrogram look like a colour photo.

![NUDT's three-channel input (log-mel, delta, delta-delta) feeding five CNN members, whose out-of-fold probabilities and MFCC statistics feed a gradient-boosted tree meta-learner](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-10.webp)

Where a photo has red, green and blue, NUDT stacks a 64-band log-mel patch with its **delta** (how fast each band changes) and **delta-delta** (how fast that change changes): a 3 x 64 x 150 input from a random 1.5 s snippet, new every epoch. ImageNet architectures and weights then drop straight in. They tried Xception, ResNet-50, ResNeXt, SE-ResNeXt, DPN and a "Wave-ResNeXt" whose first 1D layers on the raw 66,150-sample wave "simulate a band-pass filter." Their sources disagree on pretraining (a forum comment: "sometimes, the model trained from the scratch provides better performance"; the arXiv paper: pretrained was better). Log-mel beat MFCC on every architecture.

Five members (ResNeXt, ResNet and DPN on log-mel or raw wave, some with mixup) produce out-of-fold probabilities, and gradient-boosted trees of depth 3 combine them with MFCC statistics. Best single ResNeXt: 0.967 public, 0.942 private; the stack: 0.977 public, 0.951 private. The mixup setting is unclear (Beta(3, 3) in the report, a ratio of 0.2 in the paper); the paper also weights unverified samples by $r = 0.6$ in the meta-learner.

### 5th, Emilia_NTU: background-noise normalisation and four rounds of pseudo-labels (Judges' Award)

Thi Ngoc Tho Nguyen, Ngoc Khanh Nguyen, Douglas L. Jones and Woon Seng Gan (NTU Singapore) won the Judges' Award for "an interesting and well-explained approach for dealing with the problem of potentially noisy labels."

Their front end has an idea the others lack: **background-noise normalisation**. Every microphone leaves a floor of hum and hiss at each pitch; NTU estimates it per clip and band as a low percentile (say the 10th) of the band's magnitudes and divides by it, so a quiet room and a noisy street look alike where nothing happens. They also trim silence, repeat short clips, and use 96-band log-mel at 44.1 kHz in 1.5, 2 or 3 s patches, into an 11-layer VGG-like CNN of about 0.55M parameters. Augmentation: pitch shifts of up to 2 semitones, time stretch 0.9 to 1.1, mixup, random erasing, cutout.

![Emilia_NTU's verification rounds: the verified pool grows from 3,710 to 8,039 clips while the public score climbs as models are added](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-11.webp)

The label loop is a cousin of Dorfer's: a 3-CNN ensemble predicts each unverified clip, and a clip whose prediction matches its label above probability 0.5 joins the verified pool. The pool grows: 3,710 verified at the start, 6,390 after round 1, 7,077 after round 2, 7,470 after round 3, and 8,039 at the end, when the number of incorrect classifications plateaued (827 at round 4). The remaining 1,424 clips were trained with **label smoothing**: instead of a hard 1 on the given label, the target is ${1 - \tfrac{k-1}{k}\varepsilon}$ with $\varepsilon$ drawn between 0.1 and 0.3, so a wrong label costs less. (The report's final counts sum to 9,463, ten fewer than the 9,473 at the start; we reproduce them as printed.)

Their public ladder is an honest ablation: one model 0.912; plus a noise-normalised model 0.928; plus silence removal and augmentation 0.950 ("This big jump on PLB shows the importance of data augmentation and silent removal"); six models 0.956; a relabelled, label-smoothed model (0.941 alone, "higher than any other single model") 0.961; eight models 0.963. Sobering: the round-3 pseudo-label ensemble, trained on fewer clips, scored below the all-data one, because "the network can tolerate noisy labels and do better with more data." Private was 0.94957.

### 7th, Deep Lake: listen to the wave and look at the picture

Marcel Lederle and Benjamin Wilhelm trained one CNN on raw 44.1 kHz samples and one on a 128-band mel spectrogram with hop 256, then removed both heads, concatenated the features, and trained a small dense network (512, 256, 256, 128 units, then 41) on top with both feature extractors frozen.

![Deep Lake's public scores for raw-audio, mel and combined models at 1, 2 and 3 second inputs: the combined 2-second model is best at 0.966](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-12.webp)

At every length the combined model beats both parents; at 2 s it scored 0.966 public against 0.921 (raw) and 0.950 (mel). Their augmentation is mixup's sibling: sum clips *of the same class* with random weights, or *of different classes* and predict the mixing weights. At test they slide a window in 5,120-sample steps and take a geometric mean. Their fast single model (3.1M parameters) tagged all 9,397 test clips, almost 15 hours of audio, in about 11 minutes on a notebook GTX 1050, for 0.956 public. Private was 0.94778.

### 8th, SainathAdapa: MobileNetV2 plus tabular statistics and 300 test-time views

Sainath Adapa's writeup and repo log every experiment.

![SainathAdapa's variable-length crops: six lengths between the 25th and 75th percentile, five random positions each, ten folds, 300 predictions combined by geometric mean](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-13.webp)

Input is a 64-band log-mel at 22,050 Hz after librosa silence trimming, plus 350 PCA components of MFCC, chroma and spectral statistics ("~97% of the total variance"). Two 1x1 convolutions make three channels for MobileNetV2; global average pooling "allows the model to accept inputs of various lengths"; the PCA vector joins before dense layers of 1536 and 384 units (5.38M parameters). Training is two-stage per fold, mel first, because joint training "didn't result in as good a model."

The crop strategy is the lesson. Each batch picks a random length between the 25th and 75th percentile of training clip lengths. At test time, six lengths at equal spacing in that range, five random positions each, across ten folds: "10 (folds) x 6 (lengths) x 5 (tries) gives 300 sets of predictions," combined by geometric mean. His own table shows what the random-length training was worth: fixed first 512 frames, 0.9376 private; random length per batch, 0.9442. The PCA features *raised* the public score (0.9662) and *lowered* the private one (0.9392), and class weights recovered it to 0.9437. Final private was 0.943289; which row or blend produced it is not stated.

### 11th, Kuaiyu: a deep 1D net, an Inception net on three-channel log-mel, and an accident

Qingkai Wei, Yanfang Liu and Xiaohui Ruan (Beijing Kuaiyu Electronics) ranked 5th of 556 on the public board and 11th on the private one (0.94226).

![Left: Kuaiyu's validation accuracy for four input pictures of the same sound. Right: Wilkinghoff's five feature-specific CNNs, sized by parameter count, fused by a 416-parameter logistic regression](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-14.webp)

The left panel compares input pictures: log-mel 0.8662 validation accuracy, multi-resolution log-mel 0.8647, linear spectrogram 0.7878, MFCC 0.7834. The mel scale wins; MFCC compresses away detail. Their 2D net is a 32-layer Inception-style model (7.66M parameters) on 128-band log-mel resized to 299 x 299 x 3; the 1D net an 18-layer residual model (2.1M) on raw 2 to 5 s crops; mixup and random erasing on 2D. Three channels came by accident: "the score increase a lot than that of 1 channel input." Rank averaging moved public "from 0.961 to 0.968." Silence trimming did "not show improvement", and hand re-verifying labels *crashed* public "from above 0.95 to below 0.7."

### 14th, daisukelab: the forum post everyone read

Daisuke Niizumi's mid-competition post "Beyond 0.9, sharing my everything so far" is thanked in two DCASE reports. His advice: do not downsample to 16 kHz ("24kHz or some more"); use 128 mel bands "rather than traditional 40"; split the whole clip into fixed-length units rather than using only its start (using only part of a long clip "causes lower performance"); 2 s and 5 s models give "different perspective"; mixup and cutout are "Strong augmentation you cannot miss"; oversample rare classes; and trust your own validation over the 19% public slice. His final system was "Simple CNN approach only with SEResNet-50 based model", four models in the best ensemble, no pseudo-labelling, after over 150 experiments, with the remark that the "model doesn't matter as long as it has enough but not too much capacity." Private was 0.94162.

### 15th, Kevin Wilkinghoff: five views of a sound and a tiny judge

Kevin Wilkinghoff (Fraunhofer FKIE) built one CNN per input, from scratch, at 24 kHz: PLP, MFCC, 96-band mel, 128-band mel and raw waveform. The right panel sizes them by parameters (39.2M down to 0.62M); the 2.8M mel-128 net "led the highest mAP@3". Noisy labels get **label smoothing by trust**: 0.3 for unverified clips, 0.05 for verified ones, plus balanced class weights, mixup with alpha 1, cutout and vertical shifts. Training ran 800 epochs at batch 64 with Adam. The fusion is a logistic regression over standardised log-softmax outputs, one weight per model plus bias, 416 parameters in total, trained on out-of-fold scores; the report calls disabling the batch-norm scale and shift in it "important." Private was 0.94136, with Squeak the hardest class at 73.9%.

## 9. Every other writeup, grouped by approach

Eleven more teams published methods. Ranks come from the Kaggle leaderboard where the report names its team; otherwise we give the DCASE private score and mark the Kaggle rank unverified. The table after the prose carries the parameters.

**Pretrained audio models.** *Ducky (16th, 0.94046; Siyuan Shan and Yi Ren)* fine-tuned a DenseNet on 80-band log-mel or MFCC, a SoundNet and a 1D ResNet, all pretrained on the VEGAS sound dataset, kept the native sample rate ("downsampling leads to interior performance"), augmented with SoX time stretch, pitch shift, reverb and compression, and at test time re-drew any 2 s crop whose top probability fell below 0.7. CV MAP@3 rose from 0.874 (SoundNet) to 0.938 (DenseNet on log-mel). *Facebook (Maksim Khadkevich, 0.9188)* froze a VGG-like net pretrained on all of AudioSet and retrained only the classifier; averaging over 1 s chunks edged max pooling (0.9188 vs 0.9178). *Aalto (Zhicun Xu, Peter Smit, Mikko Kurimo, 0.9081)* fine-tuned VGGish embeddings and added attention over six segments; their ladder runs from 0.606 for off-the-shelf VGGish to 0.936 with fine-tuning, attention, pitch shift and mixup at 0.2.

**CNN zoos with a learned stacker.** *ETF Belgrade (Bogdan Pantic, 0.9419; numerically equal to rank 12 kardec, unconfirmed)* stacked eleven CNN configurations on mel and CQT inputs (CQT is a spectrogram with log-spaced pitch bins), including ImageNet MobileNet and Inception V3, through PCA and logistic regression: 0.955 best single, 0.971 stacked on validation. "CQT outperforms mel-spectrogram for most models", mixup was "most important", and inputs under 4 s "gave worse scores." *Gyat (21st, 0.93276; Ria Chakraborty of IBM)* stacked three CNNs (under 1.5M, 1.7M and 26M parameters) with waveform statistics in XGBoost: 0.9612 on verified CV. The Kaggle post's single model scored 0.915 private; with mixup it rose on public (0.925) and fell on private (0.907). *ITMO (Iurii Agafonov, Evgeniy Shuranov, 0.9275)* fused six CNN and CRNN models of 0.911 to 0.931 each into 0.95 locally.

**Spectrogram plus statistics.** *GIST and Hanwha (Nam Kyun Kim et al., 0.9174)* joined a 2D ResNet on MFCC with deltas and a 1D ResNet on per-coefficient statistics: 0.872 and 0.935 public alone, 0.958 together. *NPU (Xueyu Han et al., 0.8723)* averaged a raw-audio CNN (0.811) and an MFCC CNN (0.872) into 0.918, topping every class up to 300 clips.

**Recurrent and second-order models.** *BUPT (Hanyu Zhang, Shengchen Li, 0.7877)*: a gated CRNN, where log-mel (0.8613) beat MFCC (0.8342) and both together were worse (0.791). *Roma Tre (Federico Colangelo et al., 0.6978)*: dilated CNN plus LSTM with label smoothing 0.1 on unverified clips only, one model without cross-validation. *Peking University (Zhesong Yu, 0.8807)*: a bilinear ResNet-34 on MFCC plus a WaveNet on raw audio (about 30 hours on 4 GPUs), with unverified clips accepted when their label was in the model's top 3.

From the forum, Artyom Palvelev (rank 81) reported a "double GRU on MFCC. 200k parameters. Private LB score 0.869", a useful floor for a tiny recurrent model.

| Writeup | Front end | Backbone | Labels | Augment | Inference | Reported effect |
|---|---|---|---|---|---|---|
| Ducky (16) | 80 mel / MFCC, native rate, 2 s | VEGAS-pretrained DenseNet, SoundNet, 1D ResNet | none stated | SoX stretch, pitch, reverb, DRC | re-crop if top prob below 0.7; weighted geo mean | CV 0.874 to 0.938 single |
| Pantic (0.9419) | 96 mel, CQT 96/110, 4 to 8 s | custom CNNs + ImageNet MobileNet, Inception V3 | verified-only validation | mixup 0.2 to 0.3, erase, zoom | PCA 120 + LR stack | 0.955 single, 0.971 stack (val) |
| Gyat (21) | 150 mel + deltas; 64 mel; stats | VGG-ish under 1.5M, half-AlexNet, SE-ResNet-50 | class weights | mixup alpha 1, shift | XGBoost stack | 0.9612 stack (verified CV) |
| ITMO (0.9275) | 16 kHz, 64 mel, 5 s | 6 CNN / SE-ResNet-18 / CRNN | none stated | stretch, pitch | weighted or geo mean | 0.911 to 0.931 single, 0.95 fused |
| Facebook (0.9188) | 16 kHz, 40 mel, 1 s | AudioSet VGG, frozen | none stated | random crop | chunk mean | no numbers |
| GIST (0.9174) | 120 MFCC + 480 stats | 2D + 1D ResNet | not stated | not stated | 10-fold linear mix | 0.958 public |
| Aalto (0.9081) | VGGish 96 x 64, 0.96 s | fine-tuned VGGish + attention | not stated | pitch +-12, mixup 0.2 | geo mean of 4 | 0.606 to 0.936 ladder |
| PKU (0.8807) | MFCC; mu-law wave | bilinear ResNet-34, WaveNet | top-3 self-verify | not stated | 40-way average | 91.9% mAP |
| NPU (0.8723) | 40 MFCC, raw, 2 s | 1D + 2D CNN | top up to 300 per class | crop/pad | average | 0.918 public |
| BUPT (0.7877) | log-mel or MFCC | gated CRNN | not stated | not stated | not stated | 0.8613 dev |
| Roma Tre (0.6978) | 128 log-mel | dilated CNN + LSTM | smoothing 0.1 unverified | not stated | sum over slices | 82.75% val |

## 10. The technique matrix

![Technique matrix: ten teams with writeups by rank against ten techniques, with filled, empty and unknown cells and an N-of-10 count per row](/imgs/blogs/kaggle-freesound-audio-tagging-2018-solutions-15.webp)

Mel input, mixup or clip mixing, and a 3+ model ensemble are 10 of 10. Down-weighting noisy labels is 5 of 10 (one unclear); relabelling unverified clips only 3 of 10, but those are 2nd, 3rd and 5th place. A raw-waveform branch is 5 of 10, a learned stacker 3 of 10, confirmed ImageNet pretraining 1 of 10. The uniform rows are the 2018 default; the split rows decided the places.

## 11. What did not work

| Idea | Who reported it | What happened |
|---|---|---|
| Silence removal, pre-emphasis | Cochlear.ai (1st), Kuaiyu (11th) | No gain for them; NTU credits silence removal for its biggest jump |
| Default silence threshold on transient sounds | Surrey (3rd) | -48 dBFS over-cropped knocks and gunshots; needed -56 dBFS |
| Fully connected classification heads | Dorfer (2nd) | Consistently below global average pooling over class maps |
| Pseudo-label promotion alone | Surrey (3rd) | "no effect on its own" without loss weighting |
| Training only on the verified-plus-pseudo subset | Emilia_NTU (5th) | Round-3 pseudo-label ensemble scored below the all-data ensemble |
| Hand re-verifying unverified labels | Kuaiyu (11th) | Public score fell from above 0.95 to below 0.7 |
| Downsampling to 16 kHz | daisukelab (14th), Ducky (16th) | Lower scores (Cochlear instead kept 16 kHz as one of three rates) |
| Overlapping chunks | Surrey (3rd) | Worse than non-overlapping |
| Mixup on a single small model | Gyat (21st) | Public up (0.925), private down (0.907 vs 0.915) |
| PCA tabular features | SainathAdapa (8th) | Public up, private down (0.9442 to 0.9392) until class weights were added |
| Combining log-mel and MFCC in one input | BUPT | 0.791 vs 0.8613 for log-mel alone |
| 1D CNN on raw audio as a main model | Gyat (21st) | "took too long to converge" |

Two of these "failures" are *public up, private down*: with a 300-clip public board, a change your own CV cannot see is a coin flip read as a signal.

## 12. Lessons that transfer

1. **Sound mixes, so mix your training data.** Cochlear's "linear mixture" reasoning made mixup a physically meaningful augmentation; all ten analysed solutions mixed clips.
2. **Decide what each noisy label is allowed to teach.** Mask the worst per batch (Cochlear), promote only what a held-out model vouches for (Dorfer), weight by trust (Surrey, Wilkinghoff), or smooth what remains (NTU). Surrey's condition is the rule of thumb: relabel only when your model's error rate is below the label noise rate.
3. **Never let a model verify data it trained on.** Dorfer's fold design is the difference between self-verification and self-confirmation.
4. **Treat clip length as a design axis.** Random-length training and multi-length test views were worth about 0.007 private for SainathAdapa; fully convolutional nets with global pooling let Dorfer predict on whole clips.
5. **Trust the validation set that is larger than the public board.** Dorfer's 900-file folds beat a 300-file leaderboard; NUDT's public 1st became private 4th.
6. **Diversity beats size.** Three sample rates, two time resolutions, five feature types: in several reports the best single network was a small one.

### If you enter a competition like this

- Compute log-mel at the native or a high sample rate; try 128 bands before 40.
- Make clip length random in training and average several lengths and positions at test.
- Turn on mixup from day one, with the target kept dominant.
- Relabel only with models that never saw the clip, and only if they beat the noise rate.
- Build at least two input views (two sample rates, or mel plus waveform) and combine with a geometric mean or a small stacker.
- Pick final submissions on cross-validation when the public board covers fewer clips than one of your folds.

## References

### Competition

- [Freesound General-Purpose Audio Tagging Challenge (Kaggle)](https://www.kaggle.com/competitions/freesound-audio-tagging)
- [Official winners announcement and Judges' Award (Kaggle discussion 67089)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/67089)
- [DCASE 2018 Task 2 results](https://dcase.community/challenge2018/task-general-purpose-audio-tagging-results)
- [Fonseca et al., General-purpose Tagging of Freesound Audio with AudioSet Labels: Task Description, Dataset, and Baseline (arXiv 1807.09902)](https://arxiv.org/abs/1807.09902)
- [Freesound](https://freesound.org)
- [Surrey baseline report (Kong et al.)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Baseline_87.pdf)

### Writeups by rank

- 1st, Cochlear.ai: [DCASE 2018 technical report (Jeong, Lim)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Jeong_102.pdf)
- 2nd, Matthias Dorfer CPJKU: [DCASE 2018 paper (Dorfer, Widmer)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Dorfer_999.pdf), [project write-up](https://cpjku.github.io/dcase_task2)
- 3rd, Surrey CVSSP: [DCASE 2018 technical report (Iqbal, Kong, Plumbley, Wang)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Iqbal_89.pdf)
- 4th, NUDT: [Kaggle writeup (discussion 62634)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/62634), [mid-competition thread (discussion 61966)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/61966), [DCASE 2018 technical report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Kele_72.pdf), [Xu et al., arXiv 1810.12832](https://arxiv.org/abs/1810.12832)
- 5th, Emilia_NTU: [DCASE 2018 technical report (Nguyen et al.)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Nguyen_106.pdf)
- 7th, Deep Lake: [DCASE 2018 technical report (Wilhelm, Lederle)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Wilhelm_109.pdf)
- 8th, SainathAdapa: [Kaggle writeup (discussion 64262)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/64262)
- 11th, Kuaiyu: [DCASE 2018 technical report (Wei, Liu, Ruan)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_WEI_53.pdf)
- 14th, daisukelab: [Kaggle forum post (discussion 57051)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/57051)
- 15th, Kevin Wilkinghoff: [DCASE 2018 technical report](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Wilkinghoff_80.pdf)
- 16th, Ducky: [DCASE 2018 technical report (Shan, Ren)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Ren_64.pdf)
- 21st, Gyat: [Kaggle writeup (discussion 62422)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/62422), [DCASE 2018 technical report (Chakraborty)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Chakraborty_33.pdf)
- Kaggle rank unverified: [Pantic](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Pantic_86.pdf), [Agafonov, Shuranov](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Agafonov_74.pdf), [Khadkevich](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Khadkevich_88.pdf), [Kim et al.](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Kim_21.pdf), [Xu, Smit, Kurimo](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Xu_28.pdf), [Yu](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Yu_43.pdf), [Han et al.](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Han_35.pdf), [Zhang, Li](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Hanyu_48.pdf), [Colangelo et al.](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Colangelo_61.pdf)

### Code

- [Cochlear.ai code (finejuly/dcase2018_task2_cochlearai)](https://github.com/finejuly/dcase2018_task2_cochlearai)
- [Dorfer code (CPJKU/dcase_task2)](https://github.com/CPJKU/dcase_task2)
- [Surrey CVSSP code (turab95/dcase2018_task2)](https://github.com/turab95/dcase2018_task2)
- [NUDT code (Cocoxili/DCASE2018Task2)](https://github.com/Cocoxili/DCASE2018Task2)
- [SainathAdapa code (sainathadapa/kaggle-freesound-audio-tagging)](https://github.com/sainathadapa/kaggle-freesound-audio-tagging)
- [daisukelab kernel](https://www.kaggle.com/daisukelab/freesound-dataset-kaggle-2018-solution)
- [kapre, Keras audio preprocessing layers](https://github.com/keunwoochoi/kapre)

### Papers and other sources

- [Zhang et al., mixup: Beyond Empirical Risk Minimization (arXiv 1710.09412)](https://arxiv.org/abs/1710.09412)
- [Huang et al., Densely Connected Convolutional Networks (arXiv 1608.06993)](https://arxiv.org/abs/1608.06993)
- [Hu et al., Squeeze-and-Excitation Networks (arXiv 1709.01507)](https://arxiv.org/abs/1709.01507)
- [Representing sound: waveforms, spectrograms and perception](https://halleywiki.com/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [The mathematics of audio signals](https://halleywiki.com/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
- [Kaggle LLM competitions: how they work](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)

**Related posts in this series**

- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
