---
title: "Kaggle BirdCLEF+ 2025: teaching a model to listen to its own homework"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 23 published solution sources from BirdCLEF+ 2025: 206 species of birds, frogs, insects and one monkey in a Colombian reserve, a 90-minute CPU budget, and how the winner beat the field by mixing every training clip half-and-half with an unlabelled soundscape, four rounds in a row, while the rest of the top 10 found their own ways to trust pseudo-labels."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "sound-event-detection", "pseudo-labeling", "self-training", "knowledge-distillation", "spectrogram", "cpu-inference"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 28
---

> **TL;DR.** BirdCLEF+ 2025 (March 10 to June 5, 2025, 2,031 teams, USD 50,000) asked which of **206 species** (birds, frogs, insects and one howler monkey) calls in each 5-second window of about 700 one-minute recordings from a Colombian reserve, on a **CPU, in 90 minutes**. Training audio was clean close-up recordings; test audio was faint, crowded jungle. The bridge was a pile of **unlabelled soundscapes** from the same reserve, and all of the top 10 pseudo-labelled them. **Nikita Babych won solo (private 0.93067)** with *Multi-Iterative Noisy Student*: mix every training clip 0.5/0.5 with a pseudo-labelled 20-second soundscape window, retrain, sharpen the labels with a power above 1, repeat four times. **The lesson:** when you can record the test world but not label it, your model's own guesses about it are the best training data you have, if they enter noisy and leave sharp.

![Rank 1 recipe strip: the six slots filled with Nikita Babych's choices](/imgs/blogs/kaggle-birdclef-2025-solutions-2.webp)

New to spectrograms? Start with [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) and [representing sound as waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception). Earlier bioacoustics posts: [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions), [Rainforest Connection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions), [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions), [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions). This wave also covers BirdCLEF 2023, BirdCLEF 2024 and BirdCLEF+ 2026, and "BirdCLEF: five years of winning recipes" lines the strips up.

**Sources: 23 writeups found, all covered**: 18 attached to the final leaderboard, the 8th place forum post, and four CLEF 2025 working notes (one by the 2nd place team). Ranks and scores come from Kaggle's final leaderboard, techniques from each team's own writeup; where a writeup does not say why, I write "not stated".

## 1. The task by ear

Picture a park ranger who wants to know what lives in a patch of forest. They strap a small recorder (an AudioMoth) to a tree and let it record one minute out of every five. Per the [data page](https://www.kaggle.com/competitions/birdclef-2025/data), the test set is about 700 such minutes from El Silencio reserve in Colombia's Middle Magdalena Valley, at 32 kHz. For every 5-second slice you output a probability for each of 206 species.

A **spectrogram** is how we "see" sound: time runs left to right, pitch bottom to top, loudness is darkness. A whistle is a thin curve, a cricket a long flat band, a frog chorus a row of short dashes. Nearly every team used a **mel spectrogram** (pitch axis squashed to match human hearing) and treated the job as image classification.

The two halves of the data come from different worlds. The 38,000-plus **training recordings** ([CLEF overview paper](https://ceur-ws.org/Vol-4038/paper_232.pdf)) are focal recordings from Xeno-canto, iNaturalist and the Colombian Sound Archive: someone aimed a microphone at one animal. The **test soundscapes** come from a fixed microphone that hears everything at once, at any distance.

![Sound card: a loud clean training clip of one frog beside a faint crowded 60-second test soundscape, the same call circled (synthetic)](/imgs/blogs/kaggle-birdclef-2025-solutions-1.webp)

The card is synthetic, drawn to show the shape of the problem. On the left the frog fills the frame; on the right it is a faint smudge under an insect drone. The model trains on the left and is graded on the right.

A third kind of data decided the competition: `train_soundscapes`, **unlabelled** minutes from the same reserve at sites that do not overlap with the test sites. The overview paper counts 11,340 unlabelled soundscapes released. Nobody says what is in them, but they sound like the test set.

## 2. What made it hard

**Domain shift.** Different microphones, distances and acoustic worlds between train and test: the gap [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) exposed in 2020. In 2025 the cure came in the box, and the contest became how to use the unlabelled soundscapes.

**New taxa.** The "+" marks frogs, insects and a mammal joining the birds. Their calls are long, repetitive and often narrow in pitch, and some insect labels are whole families (Cicadidae, Gryllidae, Tettigoniidae). The overview paper's mean ROC-AUC of the top 25 systems per group: **Insecta 0.667, Amphibia 0.840, Aves 0.936, Mammalia 0.983**. Insects were the hardest by far.

**Ninety CPU minutes.** The [code requirements page](https://www.kaggle.com/competitions/birdclef-2025/overview/code-requirements) allows a CPU notebook of at most 90 minutes, no GPU, no internet: a quarter less than 2023 and 2024's two hours. The overview paper says the limit was chosen for real-world cost and "reducing the impact of ensembling". Most top teams exported to ONNX or OpenVINO, runtimes that make PyTorch models faster on a CPU.

One thing was *easy*: the leaderboard was honest. The split was about 34% public and 66% private, drawn at random; the public #1 finished private #1 and seven of the public top 10 stayed in the private top 10. Several top teams, the winner included, validated on the public board alone, and it worked.

## 3. The metric on a toy example

The [evaluation page](https://www.kaggle.com/competitions/birdclef-2025/overview/evaluation) uses "a version of macro-averaged ROC-AUC that skips classes which have no true positive labels". **ROC-AUC for one species** asks: pick one window where the species calls and one where it does not; how often does the real one score higher? Count all such pairs, 1 for correct order, 0.5 for a tie:

$$
\text{AUC}_c = \frac{1}{|P_c|\,|N_c|} \sum_{i \in P_c} \sum_{j \in N_c} \Big( \mathbb{1}[s_i > s_j] + \tfrac{1}{2}\mathbb{1}[s_i = s_j] \Big)
$$

$P_c$ and $N_c$ are the windows with and without species $c$, $s$ the scores. **Macro** averages species with equal weight, so a rare frog counts as much as a common bird; species with no positives are skipped.

![Worked metric: frog A gets 19 of 20 pairs right, bird B 26 of 27, absent insect C is skipped, macro AUC 0.9565](/imgs/blogs/kaggle-birdclef-2025-solutions-3.webp)

The toy as illustrative code (not any team's), run with `python3 -I`:

```python
# Illustrative toy: the BirdCLEF+ 2025 metric on 12 windows and 3 species.
def auc(y, p):
    pos = [s for s, t in zip(p, y) if t]
    neg = [s for s, t in zip(p, y) if not t]
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return wins / (len(pos) * len(neg))

truth = {
    "frog_A":  [0,0,1,0,0,1,0,0,0,0,0,0],
    "bird_B":  [0,1,0,0,1,0,0,1,0,0,0,0],
    "insect_C":[0]*12,                      # never present in this test file
}
pred = {
    "frog_A":  [.10,.20,.70,.40,.05,.30,.15,.08,.12,.25,.02,.06],
    "bird_B":  [.30,.35,.10,.05,.60,.20,.15,.50,.10,.08,.45,.12],
    "insect_C":[.90,.80,.70,.90,.80,.70,.90,.80,.70,.90,.80,.70],  # wild guesses
}
scores = {k: auc(truth[k], pred[k]) for k in truth if sum(truth[k]) > 0}
print({k: round(v, 4) for k, v in scores.items()})
print("macro AUC:", round(sum(scores.values()) / len(scores), 4))
```

```console
{'frog_A': 0.95, 'bird_B': 0.963}
macro AUC: 0.9565
```

Frog A: 2 positives x 10 negatives = 20 pairs; its 0.30 window loses only to the 0.40 negative, so 19/20 = 0.95. Bird B: 27 pairs, one lost (0.35 under 0.45), 26/27 = 0.963. Insect C never calls, so its wild guesses cost nothing. Three consequences: only the **ordering within a species** matters (no thresholds); windows from **different files compete**, so a confident false alarm in a silent file can outrank a faint real call elsewhere (the 2nd and 7th places exploit this); and predicting absent species is free.

## 4. The scorecard

| Rank | Team | Private | Public rank (score) | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Nikita Babych | 0.93067 | 1 (0.93376) | SED; every clip mixed 0.5/0.5 with a pseudo-labelled soundscape, 4 rounds, power-sharpened labels | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) |
| 2 | volodymyr vialactea | 0.92893 | 6 (0.92553) | Pretraining on about 7,500 XC species; strictly filtered pseudo-labels; file-max postprocessing | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab), [paper](https://ceur-ws.org/Vol-4038/paper_256.pdf) |
| 3 | Leon&Simon | 0.92801 | 5 (0.92660) | CNN + SED; 102 BirdCLEF 2023 classes as a validation split | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) |
| 4 | Dylan Liu | 0.92449 | 11 (0.92239) | Soft pairwise AUC loss | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution) |
| 5 | Noir | 0.92427 | 2 (0.92970) | Born-again self-distillation, then soundscapes 1:1 | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y) |
| 6 | Takoi | 0.92353 | 3 (0.92901) | Pseudo-labels from the max segment logit | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) |
| 7 | yokuyama & RihanPiggy | 0.92278 | 7 (0.92463) | Species-subset experts; per-soundscape max | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) |
| 8 | Starry | 0.92242 | 8 (0.92433) | Online pseudo-labels, FilterAugment, KD | [forum post](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324), no attached writeup |
| 9 | finally not overfitting | 0.92163 | 18 (0.91392) | Top 10% classes as soft labels | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) |
| 10 | lhwcv | 0.92137 | 16 (0.91597) | CE with a negative-logit penalty; two-threshold labels | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) |

The top 10 span 0.93067 to 0.92137, a gap of 0.0093; the winner lost only 0.00309 from public to private. Dylan Liu (11 to 4), finally not overfitting (18 to 9) and lhwcv (16 to 10) climbed in; Hicham Bellafkir (4 to 17) and Konstantin Dmitriev (10 to 35) fell out, neither with a writeup.

Two family words in plain terms. A **CNN** classifier looks at the whole 5-second picture and outputs one score per species. A **SED** model (sound event detection) outputs a score for every short time step, then pools that curve into a clip score, usually with attention; it learns *when* the animal calls. A **pseudo-label** is a label your own model invents for unlabelled data.

## 5. The winning solution: Nikita Babych

### The intuition

A student learned a language from textbooks and must now follow talk in a noisy market. Play them market recordings, let them transcribe what they think they heard, and have them study the textbook dialogues with the market playing underneath. They will make mistakes, but they will get used to the market, and if they keep only the transcriptions they were sure of, the mistakes shrink each round.

That is *Noisy Student* self-training ([Xie et al.](https://arxiv.org/abs/1911.04252)), and the [1st place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) is named after it. A teacher labels unlabelled data; a student trained with noise learns from those labels; the student becomes the next teacher. What won was *how* the soundscapes entered training.

### The mechanism

**Stage 1, supervised.** SED models (head adapted from the 2021 4th place, GeM pooling over frequency) on **20-second** chunks, a 224-bin mel (n_fft 4096, hop 1252, 0 to 16 kHz) repeated into a 3 x 224 x 512 image. Plain cross-entropy over 206 species, 15 epochs, AdamW 5e-4 to 1e-6 with cosine restarts every 5 epochs, batch 64, mixup at p=0.5; small EfficientNet-B0 and RegNetY-008 backbones.

Why 20 seconds when the metric scores 5? Frogs and insects repeat themselves: "the long duration and repetitiveness of their calls are distinctive features for species from these groups". Public scores: 5 s 0.842, 10 s 0.864, 15 s 0.870, 20 s 0.872, 30 s 0.872 but slower.

![Why 20 seconds: a synthetic frog pulse train shows two pulses in 5 s and its rhythm in 20 s; public 0.842 to 0.872](/imgs/blogs/kaggle-birdclef-2025-solutions-4.webp)

**Self-training.** The stage 1 ensemble labels every soundscape. Then **every** training clip is mixed on the raw waveform, **half and half**, with a random 20-second pseudo-labelled soundscape window, and the target carries both label sets. Three details:

- *Constant 0.5.* Standard mixup draws lopsided weights from a Beta distribution; low weights failed, and "after switching to a constant blending weight of 0.5 (Beta's parameters = inf), the magic started to happen".
- *Mix every clip.* Mixed share 0, 0.25, 0.5, 0.75, 1.0 gave public 0.872, 0.883, 0.887, 0.890, **0.898**.
- *Confident soundscapes more often.* A weighted sampler picks soundscapes in proportion to the sum of their per-species maximum pseudo-probabilities; it "stabilized training and boosted the LB score" (no number).

![The noisy-student mix: a training clip plus a pseudo-labelled soundscape at 0.5 each; mixing share 0 to 1 lifts public 0.872 to 0.898](/imgs/blogs/kaggle-birdclef-2025-solutions-5.webp)

Model noise mattered too: stochastic depth (randomly skipping residual blocks, [Huang et al.](https://arxiv.org/abs/1603.09382)) at 0.15 gave up to +0.005 in self-training and nothing in supervised training. Self-trained models ran 25 to 35 epochs, and backbones grew per round (B3 and RegNetY-016, then B4 and eca_nfnet_l0).

**Sharpening between rounds.** Relabelling with self-trained models made later rounds "fail to converge": the labels had become too noisy. The fix raises every pseudo-probability to a power above 1. That barely moves a confident 0.9 but crushes a doubtful 0.3, so "only initially confident labels survive". Powers 1, 1/0.65, 1/0.55, 1/0.6 over four rounds gave public 0.909, 0.918, 0.927, 0.930; a fifth round gained nothing.

![Power sharpening: 0.9 stays near 0.83 to 0.85 while 0.3 drops to 0.11 to 0.16; four rounds lift public 0.909 to 0.930](/imgs/blogs/kaggle-birdclef-2025-solutions-6.webp)

One training example as an illustrative toy (the team's [inference notebook](https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference) is public). Combining the label vectors by element-wise maximum is my choice; the writeup does not spell it out.

```python
# Illustrative toy: one noisy-student training example, 1st place style.
import numpy as np
rng = np.random.default_rng(0)
sr, sec = 32000, 20
train_clip = rng.normal(0, 0.3, sr * sec)          # stand-in for a labelled 20 s clip
soundscape = rng.normal(0, 0.1, sr * sec)          # stand-in for a 20 s soundscape window
y_train = np.array([1.0, 0.0, 0.0, 0.0])           # 4 species; clip is species 0
p_pseudo = np.array([0.0, 0.9, 0.6, 0.1])          # teacher's probabilities for the window

power = 1 / 0.65                                   # iteration-2 sharpening
y_pseudo = p_pseudo ** power                       # weak guesses shrink, strong ones survive
audio = 0.5 * train_clip + 0.5 * soundscape        # constant 0.5 / 0.5 blend
target = np.maximum(y_train, y_pseudo)             # one way to combine labels (ours)
print("pseudo after power:", y_pseudo.round(3))
print("target:", target.round(3), "audio samples:", audio.shape[0])
```

```console
pseudo after power: [0.    0.85  0.456 0.029]
target: [1.    0.85  0.456 0.029] audio samples: 640000
```

**A frog-and-insect specialist.** A separate EfficientNet-B0 trained on **700 species** of Amphibia and Insecta (17,844 samples including 17,197 extra Xeno-canto clips), batch 128, 40 epochs; only the target columns enter the ensemble. A model that must tell 700 frogs and crickets apart learns better features for them: +0.002 to 0.003. A minimum of 5 samples per species "dropped scores a lot"; extra target-species Xeno-canto data "usually worsened results".

**Inference.** Each 20-second chunk overlaps its neighbours, and the framewise predictions of every chunk covering a moment are averaged, "a 1D analogue of 2D sliding-window segmentation of large images" (+0.002 to 0.003, "Consistently"). Then smoothing [0.1, 0.2, 0.4, 0.2, 0.1], a delta-shift TTA from the 2023 2nd place, OpenVINO without quantisation, and each spectrogram computed once for all models.

<figure class="blog-anim">
<svg viewBox="0 0 960 420" role="img" aria-label="A 60-second soundscape with a 20-second chunk sliding across it in 5-second steps; each chunk paints its framewise prediction curve, the curves stack where chunks overlap, and the averaged curve underneath becomes smoother than any single chunk" style="width:100%;height:auto;max-width:900px">
<style>
.b25-frame{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.b25-div{stroke:var(--border,#d1d5db);stroke-width:1;stroke-dasharray:4 4}
.b25-call{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:3;stroke-linecap:round}
.b25-txt{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.b25-hd{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.b25-chunk{fill:var(--accent,#6366f1);opacity:0.14;stroke:var(--accent,#6366f1);stroke-width:2}
.b25-cl{font:700 13px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle}
.b25-curve{fill:none;stroke:var(--accent,#6366f1);stroke-width:2;opacity:0.35}
.b25-avg{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:3}
@keyframes b25-slide{0%{transform:translateX(0)}100%{transform:translateX(560px)}}
.b25-mv{animation:b25-slide 16s steps(8,end) infinite}
@keyframes b25-show{0%{opacity:0}100%{opacity:1}}
.b25-s1{opacity:0;animation:b25-show 16s steps(1,end) infinite}
@media (prefers-reduced-motion:reduce){.b25-mv{animation:none;transform:translateX(280px)}}
</style>
<text class="b25-hd" x="60" y="26">60-second soundscape, a 20 s chunk slides in 5 s steps (synthetic; curves illustrative)</text>
<rect class="b25-frame" x="60" y="40" width="840" height="90"/>
<line class="b25-div" x1="130" y1="40" x2="130" y2="130"/>
<line class="b25-div" x1="200" y1="40" x2="200" y2="130"/>
<line class="b25-div" x1="270" y1="40" x2="270" y2="130"/>
<line class="b25-div" x1="340" y1="40" x2="340" y2="130"/>
<line class="b25-div" x1="410" y1="40" x2="410" y2="130"/>
<line class="b25-div" x1="480" y1="40" x2="480" y2="130"/>
<line class="b25-div" x1="550" y1="40" x2="550" y2="130"/>
<line class="b25-div" x1="620" y1="40" x2="620" y2="130"/>
<line class="b25-div" x1="690" y1="40" x2="690" y2="130"/>
<line class="b25-div" x1="760" y1="40" x2="760" y2="130"/>
<line class="b25-div" x1="830" y1="40" x2="830" y2="130"/>
<path class="b25-call" d="M360 100 q10 -30 22 0 q8 -18 14 2"/>
<path class="b25-call" d="M430 98 q10 -34 22 0 q8 -20 14 2"/>
<path class="b25-call" d="M650 104 q10 -22 22 0"/>
<text class="b25-txt" x="95" y="148">0-5 s</text>
<text class="b25-txt" x="445" y="148">30-35 s</text>
<text class="b25-txt" x="865" y="148">55-60 s</text>
<g class="b25-mv">
<rect class="b25-chunk" x="-50" y="36" width="280" height="98" rx="4"/>
<text class="b25-cl" x="90" y="172">20 s chunk: its centre 5 s is scored</text>
</g>
<text class="b25-hd" x="60" y="210">Framewise curves from overlapping chunks (each chunk paints one faint curve)</text>
<rect class="b25-frame" x="60" y="220" width="840" height="90"/>
<path class="b25-curve" d="M60 300 L330 298 Q370 240 400 262 Q440 236 470 268 L620 296 Q660 270 690 292 L900 300"/>
<path class="b25-curve" d="M60 302 L320 296 Q365 250 400 270 Q445 228 475 260 L630 298 Q665 276 700 296 L900 302"/>
<path class="b25-curve" d="M60 299 L335 300 Q375 236 405 258 Q440 244 468 272 L615 294 Q655 266 685 290 L900 299"/>
<text class="b25-hd" x="60" y="345">Average of all curves that cover each moment</text>
<rect class="b25-frame" x="60" y="352" width="840" height="50"/>
<path class="b25-avg" d="M60 398 L330 396 Q372 360 402 372 Q442 356 471 376 L622 394 Q660 380 692 392 L900 398"/>
<text class="b25-txt" x="480" y="416">1st place: overlap averaging +0.002 to 0.003 public, then smoothing [0.1, 0.2, 0.4, 0.2, 0.1]</text>
</svg>
<figcaption>Overlap averaging, the winner's "1D sliding-window segmentation": every 20-second chunk predicts a curve over time, several chunks cover each moment, and averaging them gives a steadier curve than any one chunk. Watch the chunk slide; the dark line at the bottom is what gets scored (synthetic signal, illustrative curves).</figcaption>
</figure>

**The ensemble.** Seven models: B4 and B3 from round 3, two RegNetY-016 from round 4, eca_nfnet_l0 from round 3, RegNetY-008 from stage 1, and the B0 specialist. Public 0.93376, private 0.93067. "Ensembling of multi-stage models, diverse backbone architectures, and the dedicated model to certain species groups were crucial." About 95% of his 320-plus logged ideas failed.

### Decision log, 1st place

| # | Observation | Hypothesis | Experiment | Evidence (public) | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Frog and insect calls are long, repetitive | Longer input helps | Chunk sweep, 5-fold B0 | 5 s 0.842 to 20 s 0.872; 30 s no better | 20 s chunks |
| 2 | No CV/LB correlation; seeds vary | Host: public and private alike | Public LB only, 2 to 5 fold ensembles per idea | Public 0.93376, private 0.93067 | Public LB as validator |
| 3 | Pseudo-labelled clips added to batches failed | Soundscapes must enter as noise | Raw-audio mix; low Beta vs constant 0.5 | Not given numerically | Constant 0.5 |
| 4 | Mixed share matters | More mixing, more signal | Share 0 to 1 in 0.25 steps | 0.872 to 0.898 | Mix every sample |
| 5 | Noisy Student uses stochastic depth | Model noise helps | drop_path 0.15 | Up to +0.005; none supervised | Self-training only |
| 6 | Relabelled rounds failed to converge | Labels too noisy | Power above 1, tuned per round | 0.909, 0.918, 0.927, 0.930 | Stop at 4 rounds |
| 7 | Frogs, insects underrepresented | Many more such species teach better features | B0 on 700 species | +0.002 to 0.003 | Add to ensemble |
| 8 | Central 5 s wastes SED output | Overlap acts as TTA | Average overlapping frames | +0.002 to 0.003 | Keep |

Row 2 breaks a Kaggle taboo, with reasons: no local split correlated, the host said the splits matched, and he only trusted multi-fold ensembles, which average away seed noise. The 0.003 drop says the bet paid. Row 3 is the heart: pseudo-labelled soundscapes as extra rows did *not* work; they had to arrive layered under every labelled clip.

## 6. Second place: volodymyr vialactea

Volodymyr Sydorskyi and Fernando Gonçalves wrote a [Kaggle writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) and a [CLEF working note](https://ceur-ws.org/Vol-4038/paper_256.pdf) that won one of two USD 2,500 best working note awards ([host topic 567628](https://www.kaggle.com/competitions/birdclef-2025/discussion/567628)); code is on [GitHub](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place). Their base is a 5-second 2D CNN: 128 mels, tf_efficientnetv2_s and eca_nfnet_l0, an MLP or SED-style head with GeM over frequency, BCE plus focal loss (focal down-weights examples already right), 50 epochs at batch 64.

**In-domain pretraining.** Instead of ImageNet weights (photos), they started from backbones trained on **819,032 Xeno-canto and past-BirdCLEF recordings over 7,489 species**, this year's species removed. A musician who has heard ten thousand songs learns a new one faster. On EfficientNetV2-S it moved public 0.837 to 0.881 and private 0.859 to 0.889: "a killer feature". A fresh 2025 snapshot was "comparably or slightly worse"; past-competition data alone "made things worse".

**Strict pseudo-labels.** An 8-model teacher labels every soundscape window. A window is kept only if its top probability is at least 0.5; inside it, values below 0.1 become zero ("a key step for removing noisy, unconfident labels"). When a sampled clip's class appears in a kept window, the clip is swapped for it with probability 0.4. Round 1 used 4,430 files; round 2 relabelled the rejected ones (1,483 files); round 3 added nothing. Out-of-fold labels merged with full-ensemble labels gave their best single model.

![2nd place staircase: baseline 0.837 / 0.859, pretraining 0.881 / 0.889, pseudo-labels 0.910 / 0.909, postprocessing 0.918 / 0.924, ensemble 0.921 / 0.929](/imgs/blogs/kaggle-birdclef-2025-solutions-7.webp)

**File-level postprocessing.** "TopN" multiplies every window's score for a species by that species' top score in the same file. If the frog is clearly in the minute, its faint windows keep most of their score; if not, all its windows sink. Writeup: +0.01 for weaker models, about +0.005 for stronger; paper: +1 to 1.5%.

![File-max toy: a 0.35 false alarm outranks a real 0.30 (AUC 11/12); after scaling, 0.27 beats 0.1225 (12/12)](/imgs/blogs/kaggle-birdclef-2025-solutions-8.webp)

In the toy, file A holds the frog at 0.90 and 0.30; file B has none but a 0.35 false alarm, which outranks the real 0.30 (11 of 12 pairs). Scaled by file maxima 0.90 and 0.35, the real call becomes 0.27 and the false alarm 0.1225: 12 of 12.

The final: 15 models (3 experiments x 5 folds) picked by Optuna on out-of-fold AUC, FP16 OpenVINO, no TTA. Overlap TTA alone lifted public 0.917 to 0.922 and private 0.91 to 0.918 but clashed with the postprocessing on public. Five folds took 15 to 18 hours on a P100 or 5.2 to 5.7 on an RTX 4090. The writeup and paper disagree on label smoothing (0.005 vs 0.05) and NFNet learning rate (1e-4 vs 1e-3); I report both.

### Decision log, 2nd place

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | 2024 XC-pretrained backbones fine-tuned well | In-domain pretraining helps | XC minus 2025 species; past-data-only variant | 0.83 to 0.84 baseline to 0.86 to 0.87 public; past-only worse | 2024 XC pretrains |
| 2 | Clips start and stop with the call | Vocal-only training cuts false positives | Skip non-vocal 5 s windows | "actually reduced LB" | Whole audio, cut "alien speech" only |
| 3 | Unlabelled soundscapes | Soft labels distil and adapt | Max over 0.5, zero under 0.1, swap p=0.4 | Public 0.86 to 0.895 | Adopt |
| 4 | Round 1 alone worked as designed | Label unused soundscapes | Round 2 on rejected files; OOF labels | Public 0.90 to 0.91; best single 0.917 | Merged pseudo mix |
| 5 | Strong per-file signal | File max fixes cross-file ranking | Multiply windows by file max | +0.01 weak, +0.005 strong | Keep |
| 6 | Overlap TTA from 2024 | Overlap helps | TTA on best experiment | 0.917 to 0.922; clashes with PP | No TTA |

They differ from the winner at every slot: 5-second inputs, not 20; a 40% swap, not a 0.5 mix into every sample; thresholds, not a power. Both agree on the asset and on keeping the teacher's doubts out of the targets.

## 7. Third place: Leon&Simon

The [3rd place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) attacked validation. They trained on all of 2025 **plus 102 classes from BirdCLEF 2023**, 80% of that audio in training and 20% held out: a labelled check that a model converges. The correlation "was still not perfectly stable, it was much more consistent".

The Colombian Sound Archive files contain researchers speaking, and a model may learn that "talking" means some frog. They removed speech with a [public voice-separation notebook](https://www.kaggle.com/code/kdmitrie/bc25-separation-voice-from-data) plus manual filtering, then added voice back as *background noise* so the model learns to ignore it.

![Voice cleaning: speech cut from an archive clip and reused as background noise; inset, 102 BirdCLEF 2023 classes split 80/20 for validation](/imgs/blogs/kaggle-birdclef-2025-solutions-9.webp)

Models were CNN and SED versions of five light backbones (tf_efficientnet_b0_ns, tf_efficientnetv2_b3, tf_efficientnetv2_s.in21k_ft_in1k, mnasnet_100, spnasnet_100) on 128 or 96 mels, with focal BCE, cutmix, mixup and **sumix** (sum two waveforms with random gains, combine labels). Random crops "outperformed fixed-first-5s and RMS-based approaches" (RMS picks the loudest stretch). They pseudo-labelled soundscapes, averaged checkpoints into a "model soup", applied a [rank-aware power adjustment](https://www.kaggle.com/code/myso1987/post-processing-with-power-adjustment-for-low-rank) to low-confidence predictions, and exported to ONNX. Twenty models reached private 0.927; the best board came from "6 models each" without the two NAS backbones (selected: 0.92801).

### Decision log, 3rd place

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | CV and LB unstable | Extra classes give a held-out set | 80/20 split of 102 BC2023 classes | "much more consistent"; no numbers | Convergence check |
| 2 | Sampling choice | Random crops generalise | Random vs first 5 s vs RMS | "Random sampling outperformed" | Random |
| 3 | 90-minute budget | More backbones help | 20 models vs 6 per family | 20 models 0.927 private; smaller set best LB | Smaller set |
| 4 | Low-confidence predictions | Rank-aware power helps | Public notebook | No number | Keep |

## 8. Ranks 4 to 10

All seven pseudo-labelled soundscapes and used SED heads; they differ in where they put the extra idea.

### Dylan Liu (4th): a loss that speaks the metric

AUC only cares about ranking; cross-entropy cares about each probability. Dylan Liu's [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution) uses a **soft pairwise AUC loss**: for every pair with one label above 0.5 and one below, charge $\log(1 + e^{-m(s_{pos} - s_{neg})})$ with margin $m = 1$, weighted by how far each label sits from 0.5, so soft pseudo-labels work.

![Soft AUC loss curve: a correctly ordered pair (gap 0.2) costs 0.598, a wrongly ordered one (gap -0.2) costs 0.798](/imgs/blogs/kaggle-birdclef-2025-solutions-10.webp)

With labels from 10 SED "labeler" models, it took one tf_efficientnetv2_b0 from 0.850 to 0.901. Cross-entropy models had "significantly better" CV but "significantly worse" LB, and he credits the loss for "my improvement from 11th to 4th on private lb". Final: 16 EfficientNet-family models, hop 64 and 256 mels, 10-second clips, 17 to 25 epochs at 5e-4, mixup with max labels. Failed: "any kind of pretraining", distillation, non-EfficientNet backbones, non-batch-norm normalisations. [Code](https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution).

### Noir (5th): distilling into yourself

"Self-Distillation is All You Need" ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y)) follows *Born-Again Networks* ([Furlanello et al.](https://arxiv.org/abs/1805.04770)): train, use the predictions as soft targets for a freshly initialised copy, repeat. Soft targets carry more than hard labels and fill in missed secondary species. Noir did 4 to 5 rounds on training audio, then 2 more with soundscapes at 1:1 per batch.

![Self-distillation, 5th place: EfficientNetV2-S public 0.839 to 0.884 on train audio, then 0.921 with soundscapes](/imgs/blogs/kaggle-birdclef-2025-solutions-11.webp)

Clean audio alone bought 0.045; soundscapes another 0.037 in two rounds. Cleaning was manual: Silero VAD to find speech, a Streamlit tool to cut it, hand-picked segments for classes under about 30 recordings. Front end 192 mels, hop 768, random 10 s; focal loss, 10 epochs; FilterAugment (a random equaliser), masking, sumix. Two groups of 13 OpenVINO models; 2.5-second overlap lifted group A from 0.919 / 0.917 to 0.928 / 0.924, plus [0.1, 0.8, 0.1] smoothing. CNNs, 1D models and "too many augmentations" failed. [Code](https://github.com/myso1987/BirdCLEF-2025-5th-place-solution).

### Takoi (6th): where the label comes from

A SED model emits a **clipwise** score (attention-pooled) and **segment** scores (per time step). Takoi's [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) found clipwise pseudo-labels "too small": a brief call is averaged with empty frames. The max segment logit keeps its full strength.

![Clipwise versus max-segment: a 1-second call peaks high frame by frame but the pooled clip score sits low (illustrative)](/imgs/blogs/kaggle-birdclef-2025-solutions-12.webp)

Round 1 used one B3's clipwise output; later rounds an ensemble's max segment logits. The loss applied BCE to both outputs, which the author calls "technically inappropriate" for the already-sigmoided clipwise output but better on public. AttBlockV2 head, drop_path 0.2, dropout 0.5; two final models (B3 ns_jft and v2_b3 in21k) at 0.928 / 0.923. A B3 without soundscapes scored 0.900 / 0.908.

### yokuyama & RihanPiggy (7th): specialists

The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) built **experts on species subsets**: a v2s SED on all species and on the 70 most common birds, hgnetv2_b5 SEDs on 146 birds and on 136 rare species, hgnetv2_b3 CNNs. A model that only separates 70 common birds can spend its capacity on fine differences; experts for frogs, mammals and insects did not help. Half of every batch was pseudo-labelled soundscape clips for 4 rounds (all-species SED 0.866 / 0.873 to 0.898 / 0.900 after two); BirdNET picked extra clips at confidence above 0.1; three checkpoints were merged linearly; SEDs were quantised with NNCF. Logits were min-max scaled before blending, and a **per-soundscape max** step, cousin of the 2nd place's file max, added about 0.01. Final 0.924 / 0.922; human-in-the-loop label cleaning was worth about +0.02 private. Failed: 60-second SED, auxiliary losses, BirdNET distillation, CQT and PCEN front ends.

### Starry (8th): a ladder of small wins

No attached writeup, but a [forum post](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324) with the cleanest ablation ladder, one SED, public: 0.842 baseline; TTA 0.848; voice removal and circular padding 0.858; MLD distillation 0.870; pseudo-labels with KD 0.884; low-rank power postprocessing 0.888; **hard mixup** (`clamp(a + b, 0, 1)`) 0.889; **online pseudo-labels** (relabelled during training) 0.893; FilterAugment 0.897 then 0.903; weighted BCE 0.905; dropout, drop path and two-direction KD 0.910. Twelve steps, +0.068, none over 0.014. Final: 3 models (v2_b3 SED pretrained on 2021 to 2024 data, nfnet SED, seresnext CNN), offline labels at threshold 0.4. Low-rank power hurt the strong ensemble (0.916 with, 0.924 without).

### finally not overfitting (9th): keep only the top

The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) reused the 2023 2nd place SED code (v2_b3, nfnet, seresnext on 10 s, 256 mels) plus a public 5 s B0 CNN, with RMS sampling, focal BCE and EMA. One pseudo-label round kept **only the top 10% of classes** per 10-second chunk as soft labels (+0.02). Smoothing added 0.005 to 0.01; lowering fmax by 2,000 Hz at inference, 0.002. They removed only half the human voice: "removing all the human voice will hurt". A 4-model set timed out on submission with ONNX multi-threading; single-threaded after the deadline it scored 0.924 private against the selected 0.921.

### lhwcv (10th): penalise false alarms

The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) ranked SED + CE first, but plain CE on ConvNeXt gave many false positives, so lhwcv added 0.1 x a penalty on negative logits above minus 5: absent species are pushed below a floor. Pseudo-labels used **two thresholds**: confident positives and negatives kept, the ambiguous middle excluded (values not stated). Ten ConvNeXt Tiny and EfficientNetV2-S models on four mel sizes, 10 or 15 s training, smoothing and a class-mean blend: 0.915 / 0.921.

![One teacher vector, four filters: 1st power, 2nd max-then-floor, 9th top 10%, 10th two thresholds (illustrative)](/imgs/blogs/kaggle-birdclef-2025-solutions-13.webp)

Same principle, four enforcements: a smooth power, a hard floor, a top-k cut, a band of exclusion.

## 9. Every other writeup

Nine Kaggle writeups ranked 11 to 147 and three working notes outside the gold zone (the 2nd place note is in section 6).

**Baiph (11th)** [grew the label space](https://www.kaggle.com/competitions/birdclef-2025/writeups/baiph-11th-solution) from 206 to 316 classes with 110 past species of under 10 samples (failed in CV, helped LB). BCE to CE moved several models from about 0.83 to 0.88. Pseudo-labels were screened by entropy (how spread out a probability vector is): keep the lowest-entropy 20% of chunks, zero values under each class's 92nd percentile. Five v2_b3 and one v2_s SED on 256 mels, 10 s, smoothing plus a 0.8/0.2 class-mean blend: 0.920 / 0.919. CNNs, RMS sampling and removing all voice failed.

**223223223 (12th)** [used frequency-axis attention SEDs](https://www.kaggle.com/competitions/birdclef-2025/writeups/223223223-12th-place-solution) on 512-bin mels with voice-avoiding 5 s crops, BCE, and a minority-class head on a frozen backbone for classes with 100 or fewer samples. No local validation: a soup of epochs 30 to 50 with EMA 0.999. Pseudo-labels came as doubled top-10 probabilities mixed at p=0.4, or raw probabilities for distillation with 48 of 64 batch items from soundscapes. Twelve OpenVINO SEDs with moving and file-level averages: 0.889 / 0.902 to 0.904 / 0.918. Past-data pretraining, an Aves-only model and 10 s segments failed.

**H&K&Z (13th)** [reused the 2023 2nd place SED code](https://www.kaggle.com/competitions/birdclef-2025/writeups/h-k-z-13rd-solution-for-birdclef-2025) with a clean ladder: base 0.84 to 0.85, voice removal +0.003, **Sumix instead of mixup +0.01**, teammate cleaning +0.003 (0.865), 5 s soundscape pseudo-labels +0.03 to 0.04. Single seresnext26t and v2_b3 reached 0.899 and 0.901; rare-species subset models and postprocessing (+0.004) completed it. Other backbones: "none of them was better".

**Kelvin & Yevhenii (14th)** [used one backbone](https://www.kaggle.com/competitions/birdclef-2025/writeups/kelvin-yevhenii-14th-place-solution), tf_efficientnetv2_m.in21k SED on random 10 s at 128 mels, with sumix and mixup at p=1, masks, flips and random erasing. Distillation targets were 0.3 x the whole-recording average plus 0.7 x the chunk label, so a call elsewhere in the file nudges each chunk. Three averaged OpenVINO checkpoints with [0.1, 0.8, 0.1] smoothing; best unselected single SED 0.922 private.

**Salman Ahmed (26th)** [pushed mel resolution furthest](https://www.kaggle.com/competitions/birdclef-2025/writeups/salman-ahmed-public-20th-private-26th-solution-lb-) (384 mels at n_fft 3072, or 448 at 4096). A 15 s RMS-sampled chunk is split into three 5 s pieces and trained through the max of their logits, teaching the model to find the call. RMS was "much better" than random for him, the opposite of 3rd place. Focal BCE, heavy spectrogram augmentation, soup of epochs 12 to 15; stage 1 ensemble 0.886, stage 2 on pseudo-labels only 0.909 / 0.908. A "no call" class hurt. 3rd place credits his public notebooks.

**We are birds (28th)** [split archive audio on silences](https://www.kaggle.com/competitions/birdclef-2025/writeups/we-are-birds-28th-place-solution-sed-with-segment-) (below 0.001 for over 0.3 s), keeping the least-voiced segments. Their pseudo-label mixing probability **grew from 0.2 to 0.5** during training, target = max of train and pseudo label; fixed 35% or 45% was unstable. Five SED backbones, RMS-based sampling, weighted ensemble: 0.893 / 0.909.

**Toads & Locust (29th)** [trained on 10 to 30 s](https://www.kaggle.com/competitions/birdclef-2025/writeups/toads-locust-29th-place-solution-for-the-birdclef-) and inferred on 5, with single-channel EfficientNet-B3 and NFNet-l0 and a ResNeSt-50, multi-class focal loss (gamma 1.5, alpha 0.25), shifts, SpecAugment, 50% mixup, AdamW 2e-4 with warm-up, top-5 checkpoints by LRAP. ONNX blend 0.902 / 0.906; the blend names a ConvNeXt the backbone list lacks, an inconsistency I leave unresolved.

**Hatol (38th)** [built EfficientNet-B0 CNNs](https://www.kaggle.com/competitions/birdclef-2025/writeups/hatol-place-38-0-902-auc-score) on each clip's middle 5 s at hop 64 and 148 mels, GeM on two stages, Silero VAD cleaning, secondary labels at 0.75, and wide spectral augmentation. Three CNNs reached 0.868; a "Quantile-Mix" blend with public SED notebooks, 0.893; final 0.894 / 0.902 (self-reported 41st, cleaned board 38th).

**C R Suthikshn Kumar (147th)** [blended two public notebooks](https://www.kaggle.com/competitions/birdclef-2025/writeups/c-r-suthikshn-kumar-birdclef-2025-bronze-medal-sol) (eca_nfnet_l0, seresnext26t) at weights 0.85 and 0.3, with 0.2 / 0.6 / 0.2 temporal smoothing, a power adjustment that pushes down every class outside each window's top k, and outputs rounded to 4 decimals. Front end, training and pseudo-labels are those of the public notebooks and are not restated. It is the minimal recipe that reached a bronze medal (self-reported 146th, cleaned board 147th), and a useful reminder of how strong the public notebooks were.

**DS@GT** ([Miyaguchi, Gustineli and Cheung](https://ceur-ws.org/Vol-4038/paper_249.pdf), the other best working note) tested frozen model-zoo embeddings with a small head: BirdNET 0.719 / 0.718, Perch as TFLite (17.0 s to 1.4 s per file) 0.729 / 0.711, BirdSetEfficientNetB1 best at 0.810 / 0.778. Their STSG turns sound into "words": mel frames compressed by PCA, mapped to 16k k-means tokens, embedded with Word2Vec, averaged per 5 s into a linear head. About 6 CPU minutes, 0.559 / 0.520. [Code](https://github.com/dsgt-arc/birdclef-2025).

**Team echo** ([Gokulnath et al.](https://ceur-ws.org/Vol-4038/paper_254.pdf)) trained **206 XGBoost detectors**, one per species, on a 3,200-bin binary map of active 5 Hz bands, per-band log-mel statistics and location, with targeted augmentation for species at F1 zero: 0.568 / 0.561, below their own from-scratch EfficientNet (0.613 / 0.609). Their note quotes a winning score the leaderboard contradicts; I do not use it.

**Tan and Wang** ([paper_259](https://ceur-ws.org/Vol-4038/paper_259.pdf), self-reported 1455th) fused two branches late: a ResNet50 (ImageNet-1k weights) and a ConvNeXtV2-pico, over 13 MFCCs with their first and second derivatives and a 128-band mel, both resized to 224 x 224 from non-overlapping 10 s slices (78,579 segments). Each 5 s test clip is concatenated with itself to fill 10 s. BCE loss, AdamW at 0.001 with cosine decay, 30 epochs with early stopping, 3-fold CV. The surprising ablation: a pretrained ResNet with a ConvNeXt trained from scratch was best (0.751 / 0.771), better than both pretrained (0.738 / 0.763) or both from scratch (0.732 / 0.731).

The notes form a floor: hand features and trees near 0.56, frozen bird models 0.72 to 0.81, pseudo-labelled SED ensembles above 0.92. That gap is the value of training on the reserve's own sound.

## 10. The technique matrix

![Technique matrix, top 10 by rank: SED and soundscape pseudo-labels 10 of 10, cross-entropy 2 of 10](/imgs/blogs/kaggle-birdclef-2025-solutions-14.webp)

Two rows are full, SED heads and soundscape pseudo-labels: the 2025 consensus. Chunks longer than 5 s and speech removal (7 of 10 each) were near standard. External data split the field: decisive for 2nd, harmful for 4th.

## 11. What did not work

- **Pseudo-labels as plain extra samples** (1st): they helped only when mixed under training clips.
- **More rounds**: a fifth (1st), a third (2nd), a second at all (12th).
- **Clipwise outputs as pseudo-labels** (6th): too small for brief calls.
- **Pretraining**: "any kind" (4th); past competitions only (2nd, 12th); helped 2nd and 8th on Xeno-canto, so the source matters.
- **Extra target-species Xeno-canto** (1st); extra iNat/XC data (2nd).
- **Skipping non-vocal audio** (2nd) and **removing all voice** (9th, 11th).
- **Clip sampling**: random beat RMS for 3rd and 11th; RMS won for 26th and 28th; no rule.
- **CNN-only or 1D models** (5th, 9th, 11th); non-EfficientNet backbones (4th, 13th); ConvNeXt with plain CE (10th).
- **Distilling external models** such as BirdNET (7th); KD at all (4th).
- **Low-rank power on strong ensembles** (5th dropped it, 8th, 9th).
- **CQT and PCEN front ends**, 60 s SED, non-bird experts (7th).
- **TTA plus postprocessing together** (2nd, 12th).
- **Untimed submissions**: an ONNX threading timeout (9th).

## 12. Lessons that transfer

1. **If you can record the test world, label it with your own model.** All of the top 10 did; the winner went from 0.872 to 0.930 public mostly through four rounds.
2. **Bring unlabelled data in as noise, not rows.** Concatenation failed; the 0.5/0.5 mix under every clip worked.
3. **Kill the teacher's doubts before the student sees them**: power (1st), floors (2nd), top-k (9th), two thresholds (10th), entropy (11th).
4. **Match input length to the animal.** Twenty-second inputs beat 5-second ones by 0.030 for the winner; seven of ten trained longer than 5 s.
5. **Score files, not just windows.** AUC compares across files; file maxima (2nd, 7th) fix what window models cannot.
6. **Budget runtime like a metric.** The 9th place lost its best ensemble to a timeout; the 3rd place's smaller set beat its 20 models.

### If you enter a competition like this

- Find unlabelled test-domain audio first and plan around pseudo-labelling it.
- Baseline a SED on clips longer than the scoring window, then run one pseudo-label round before tuning.
- Pick a noise-control rule and log each round; stop when a round stops paying.
- If no split correlates, validate on multi-fold ensembles, not single seeds.
- Strip speech from archive audio, then add some back as background.
- Try file-level postprocessing alone and with TTA.
- Export to ONNX or OpenVINO early and time a full-size submission before the last week.

## References

### Competition

- [BirdCLEF+ 2025 competition overview](https://www.kaggle.com/competitions/birdclef-2025)
- [BirdCLEF+ 2025 data page](https://www.kaggle.com/competitions/birdclef-2025/data)
- [BirdCLEF+ 2025 evaluation page](https://www.kaggle.com/competitions/birdclef-2025/overview/evaluation)
- [BirdCLEF+ 2025 code requirements](https://www.kaggle.com/competitions/birdclef-2025/overview/code-requirements)
- [Host topic: Working Notes, Winners announcement (567628)](https://www.kaggle.com/competitions/birdclef-2025/discussion/567628)
- [Host topic: Recap of Competition (583445)](https://www.kaggle.com/competitions/birdclef-2025/discussion/583445)
- [Cañas, Kahl, Denton et al., Overview of BirdCLEF+ 2025, CEUR-WS Vol-4038 paper_232](https://ceur-ws.org/Vol-4038/paper_232.pdf)

### Writeups by rank

- [1st, Nikita Babych: Multi-Iterative Noisy Student Is All You Need](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [2nd, volodymyr vialactea: Journey Down the Rabbit Hole of Pseudo Labels](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab)
- [2nd, working note: Tackling Domain Shift in Bird Audio Classification, CEUR-WS paper_256](https://ceur-ws.org/Vol-4038/paper_256.pdf)
- [3rd, Leon&Simon](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution)
- [4th, Dylan Liu](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution)
- [5th, Noir: Self-Distillation is All You Need](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y)
- [6th, Takoi](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution)
- [7th, yokuyama & RihanPiggy](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution)
- [8th, Starry (discussion 583324)](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324)
- [9th, finally not overfitting](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution)
- [10th, lhwcv](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution)
- [11th, Baiph](https://www.kaggle.com/competitions/birdclef-2025/writeups/baiph-11th-solution)
- [12th, 223223223](https://www.kaggle.com/competitions/birdclef-2025/writeups/223223223-12th-place-solution)
- [13th, H&K&Z](https://www.kaggle.com/competitions/birdclef-2025/writeups/h-k-z-13rd-solution-for-birdclef-2025)
- [14th, Kelvin & Yevhenii](https://www.kaggle.com/competitions/birdclef-2025/writeups/kelvin-yevhenii-14th-place-solution)
- [26th, Salman Ahmed](https://www.kaggle.com/competitions/birdclef-2025/writeups/salman-ahmed-public-20th-private-26th-solution-lb-)
- [28th, We are birds](https://www.kaggle.com/competitions/birdclef-2025/writeups/we-are-birds-28th-place-solution-sed-with-segment-)
- [29th, Toads & Locust](https://www.kaggle.com/competitions/birdclef-2025/writeups/toads-locust-29th-place-solution-for-the-birdclef-)
- [38th, Hatol](https://www.kaggle.com/competitions/birdclef-2025/writeups/hatol-place-38-0-902-auc-score)
- [147th, C R Suthikshn Kumar](https://www.kaggle.com/competitions/birdclef-2025/writeups/c-r-suthikshn-kumar-birdclef-2025-bronze-medal-sol)
- [Working note, DS@GT: Distilling Spectrograms into Tokens, paper_249](https://ceur-ws.org/Vol-4038/paper_249.pdf)
- [Working note, team echo: One Detector per Bird, paper_254](https://ceur-ws.org/Vol-4038/paper_254.pdf)
- [Working note, Tan and Wang: Dual-branch Network, paper_259](https://ceur-ws.org/Vol-4038/paper_259.pdf)

### Code

- [1st place inference notebook](https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference)
- [2nd place repository](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place)
- [4th place repository](https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution)
- [5th place repository](https://github.com/myso1987/BirdCLEF-2025-5th-place-solution)
- [Voice separation notebook](https://www.kaggle.com/code/kdmitrie/bc25-separation-voice-from-data)
- [Power adjustment for low rank notebook](https://www.kaggle.com/code/myso1987/post-processing-with-power-adjustment-for-low-rank)
- [DS@GT code](https://github.com/dsgt-arc/birdclef-2025)

### Papers and other sources

- [Xie et al., Self-training with Noisy Student](https://arxiv.org/abs/1911.04252)
- [Huang et al., Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382)
- [Furlanello et al., Born-Again Neural Networks](https://arxiv.org/abs/1805.04770)
