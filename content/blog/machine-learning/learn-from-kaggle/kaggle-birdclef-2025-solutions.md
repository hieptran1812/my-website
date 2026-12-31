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
readTime: 49
---

> **TL;DR.** [BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025) (March 10 to June 5, 2025, 2,031 teams, USD 50,000) asked which of **206 species** (birds, frogs, insects and one howler monkey) calls in each 5-second window of about 700 one-minute recordings from a Colombian reserve, on a **CPU, in 90 minutes**. Training audio was clean close-up recordings; test audio was faint, crowded jungle. The bridge was a pile of **unlabelled soundscapes** from the same reserve, and all of the top 10 pseudo-labelled them. **Nikita Babych won solo (private 0.93067)** with *Multi-Iterative Noisy Student*: mix every training clip 0.5/0.5 with a pseudo-labelled 20-second soundscape window, retrain, sharpen the labels with a power above 1, repeat four times. **The lesson:** when you can record the test world but not label it, your model's own guesses about it are the best training data you have, if they enter noisy and leave sharp.

![Rank 1 recipe strip: the six slots filled with Nikita Babych's choices](/imgs/blogs/kaggle-birdclef-2025-solutions-2.webp)

New to spectrograms? Start with [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) and [representing sound as waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception). Earlier bioacoustics posts: [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions), [Rainforest Connection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions), [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions), [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions). This wave also covers BirdCLEF 2023, BirdCLEF 2024 and BirdCLEF+ 2026, and "BirdCLEF: five years of winning recipes" lines the strips up.

**Sources: 23 writeups found, all covered**: 18 attached to the final leaderboard, the 8th place forum post, and four CLEF 2025 working notes (one by the 2nd place team). For the top 10 I also read the comment threads and whatever code, slides and follow-ups the teams published. Ranks and scores come from Kaggle's final leaderboard, techniques from each team's own writeup; where a writeup does not say why, I write "not stated".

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

One thing was *easy*: the leaderboard was honest. The split was about 34% public and 66% private, drawn at random (see the host's [recap](https://www.kaggle.com/competitions/birdclef-2025/discussion/583445)); the public #1 finished private #1 and seven of the public top 10 stayed in the private top 10. Several top teams, the winner included, validated on the public board alone, and it worked.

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

One training example as an illustrative toy (the team's [inference notebook](https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference) is public). Combining the label vectors by element-wise maximum follows the author's reply in the comments.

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
target = np.maximum(y_train, y_pseudo)             # element-wise max, as the author confirms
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

### The three ablation tables behind the recipe

The writeup publishes three sweeps. All are public-leaderboard numbers, and I reproduce them as printed ([1st place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)).

| Chunk length, supervised only (5 B0 SEDs) | Public | Step |
| --- | --- | --- |
| 5 s | 0.842 | |
| 10 s | 0.864 | +0.022 |
| 15 s | 0.870 | +0.006 |
| 20 s | 0.872 | +0.002 |
| 30 s | 0.872 | 0.000 |

| Share of training clips mixed with a soundscape | Public | Step |
| --- | --- | --- |
| 0 | 0.872 | |
| 0.25 | 0.883 | +0.011 |
| 0.5 | 0.887 | +0.004 |
| 0.75 | 0.890 | +0.003 |
| 1.0 | 0.898 | +0.008 |

| Self-training round | Exponent on pseudo-labels | Public | Step |
| --- | --- | --- | --- |
| supervised teacher ensemble | none | 0.887 | |
| 1 | 1 | 0.909 | +0.022 |
| 2 | 1/0.65 | 0.918 | +0.009 |
| 3 | 1/0.55 | 0.927 | +0.009 |
| 4 | 1/0.6 | 0.930 | +0.003 |
| 5 | not reported | no further gain | |

Read together they rank the levers. From a 5-second supervised ensemble at 0.842 to a fourth-round ensemble at 0.930, going from 5 to 20 seconds is worth 0.030, turning the mix on for every clip 0.026, and rounds 2 to 4 another 0.021 (0.909 to 0.930). The rows come from slightly different model sets (the 0.887 teacher is the best supervised ensemble, the 0.872 baselines are B0 folds), so these are not strictly additive. Two readings matter. First, most of the length gain is in the first doubling: 10 seconds already collects 0.022 of the 0.030. Second, the mix table is not monotone in its increments. The last quarter (0.75 to 1.0) is worth more than the two before it, which suggests that leaving any clip clean lets the model keep a "studio audio" mode. That is my reading; the writeup does not analyse it.

### What the comment thread adds

The thread under the writeup settles points the text leaves open ([discussion 583577](https://www.kaggle.com/competitions/birdclef-2025/discussion/583577)):

- **Targets are the element-wise maximum** in every mixup, both train with train and train with pseudo-label.
- **The stage 1 loss** is half the clip-level term and half the frame-max term, so the attention head and the per-frame head are both supervised.
- **No gradient clipping.**
- **Removing human voice was always worse for him**, the opposite of what several teams below report.
- Moving the mel band from 40 to 15,000 Hz to 0 to 16,000 Hz had very minor impact; the number of mel bins, FFT size and hop mattered much more.

Compute, training time and inference runtime are not reported anywhere. No training code is public: what exists is the [inference notebook](https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference), the [ensemble weights](https://www.kaggle.com/datasets/nikitababich/birdclef2025-1st-place-ensemble) and the [extra Xeno-canto set](https://www.kaggle.com/datasets/nikitababich/birdclef2025-1st-place-extra-data).

### The inference code, line by line

This is from the public notebook (Apache-2.0, the Kaggle default for public notebooks), trimmed to the core of the overlap mode ([source](https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference)):

```python
for segment_ind in range(num_segments):
    framewise_ss_preds[segment_ind*step: (segment_ind*step) + frames_per_segment, segment_ind] += framewise_prob[segment_ind].T
    framewise_ss_preds_mask[segment_ind*step: (segment_ind*step) + frames_per_segment] += 1

framewise_ss_preds = framewise_ss_preds.sum(1)
framewise_ss_preds = framewise_ss_preds / framewise_ss_preds_mask
framewise_ss_preds = framewise_ss_preds[pad_frames:-pad_frames - extra_pad]
segmentwise_preds = framewise_ss_preds.reshape(num_segments, step, num_labels).max(1)

segmentwise_preds *= 0.5
for segment_ind in range(num_segments):
    # first and last windows fall back to the unshifted slice
    ...
    segmentwise_preds[segment_ind] += framewise_ss_preds[segment_ind*step - tta_delta: (segment_ind+1)*step - tta_delta].max(0) * 0.25
    segmentwise_preds[segment_ind] += framewise_ss_preds[segment_ind*step + tta_delta: (segment_ind+1)*step + tta_delta].max(0) * 0.25
```

- The first loop writes each 20-second chunk's per-frame probabilities into its own column of a long timeline, shifted by `step` (the number of frames in 5 seconds). The mask counts how many chunks cover each frame.
- `sum(1)` divided by the mask is the average over covering chunks, the thing the animation above draws.
- The padding is cut off and the timeline is folded into 5-second windows; `.max(1)` takes the loudest frame of each window.
- The last block is the delta-shift test-time augmentation: half the weight on the true window, a quarter each on windows nudged by `tta_delta` frames (2 in the notebook), so a call sitting on a boundary is not lost.

The notebook's ensemble weights are 0.133 or 0.166 per model, the two 0.166 going to the B3 and the eca_nfnet_l0, and the final power is 1.

### What happened a year later

Babych also won BirdCLEF+ 2026, and [that writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati) is the best available test of which 2025 choices were general. On the 2026 public board (a different test set, so compare only within the year), an eca_nfnet_l0 pair went 0.935 supervised, 0.946, 0.950, then 0.949 at the third round. He kept multi-round noisy student, the power transform and the confidence-weighted sampler. He changed the rest: the pseudo-label share is now capped below the focal label's weight, never both injectors on one sample, **5-second inputs** (longer did not help that year), and cosine distillation from the Perch v2 model, without which two rounds of self-training reached only 0.931.

![First place across two years: 2025 rounds rise 0.909 to 0.930; 2026 rises 0.935 to 0.950 and then slips to 0.949](/imgs/blogs/kaggle-birdclef-2025-solutions-16.webp)

**Assessment.** The transferable part is the loop: label, mix the labels back in under real training audio, suppress doubtful values, repeat until the board stops moving. It carries the largest share of the gain over a good supervised baseline (0.887 to 0.930) and it costs four full retrainings of a growing ensemble. The 20-second input is the fragile part: a property of 2025's frogs and insects, dropped by its own author in 2026. The exponents are tuned per round on the public board, which was safe here because public and private were drawn alike, and would be reckless on a shifted split. The specialist model and the overlap averaging are small (+0.002 to 0.003 each) next to a 0.0017 margin over second place (0.93067 minus 0.92893), so they plausibly decided the rank while explaining little of the score. Compared with the 2nd place, who got most of their lift from a huge pretraining corpus, Babych got his from the target-domain audio itself. For real monitoring work his route is cheaper to start and dearer to iterate.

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

Volodymyr Sydorskyi and Fernando Gonçalves left the most complete record of the year: a [Kaggle writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) with its [comment thread](https://www.kaggle.com/competitions/birdclef-2025/discussion/583699), a [CLEF working note](https://ceur-ws.org/Vol-4038/paper_256.pdf) that won one of two USD 2,500 best working note awards ([host topic](https://www.kaggle.com/competitions/birdclef-2025/discussion/567628)), a [code repository](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place), the [ensemble notebook](https://www.kaggle.com/code/vladimirsydor/bird-clef-2025-ensemble-v2-final-final), and public datasets of their [pretrained backbones](https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-all-pretrained-models) and [pseudo-labels](https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-pseudo).

The base model is a 5-second 2D CNN: 128 mels (n_fft 2048, hop 512), tf_efficientnetv2_s and eca_nfnet_l0, BCE plus focal loss (focal down-weights examples already right), mixup at p=0.5, SpecAugment, random frequency filtering, 50 epochs at batch 64 with a single cosine schedule. The paper describes a SED-style head with GeM over frequency for all models; Fernando's public training notebook uses average pooling and one linear layer.

### The stepwise ablation

This is Table 5 of the working note, condensed to the steps (AUC; the last column is mine).

| Step (EfficientNetV2-S unless noted) | Public | Private | Private step |
| --- | --- | --- | --- |
| Baseline | 0.837 | 0.859 | |
| + enhancements (data, augmentation) | 0.835 | 0.871 | +0.012 |
| + Xeno-canto pretraining | 0.881 | 0.889 | +0.018 |
| + pseudo-labels, iteration 1 | 0.908 | 0.906 | +0.017 |
| + iteration 2 | 0.910 | 0.909 | +0.003 |
| + iteration 3 | 0.902 | 0.907 | -0.002 |
| out-of-fold + full labels merged | 0.917 | 0.910 | +0.003 |
| iteration 2 + TopN postprocessing | 0.918 | 0.924 | +0.015 over iteration 2 |

NFNet-L0 runs the same course: 0.847 / 0.868 baseline, 0.866 / 0.872 pretrained, 0.913 / 0.913 after iteration 3, 0.917 / 0.924 with postprocessing.

![2nd place staircase: baseline 0.837 / 0.859, enhancements 0.835 / 0.871, pretraining 0.881 / 0.889, pseudo-labels 0.917 / 0.910, TopN 0.918 / 0.924, selected ensemble 0.925 / 0.928](/imgs/blogs/kaggle-birdclef-2025-solutions-15.webp)

### Pretraining on the right kind of audio

**What.** Instead of ImageNet weights (photos), they trained backbones on **819,032 Xeno-canto and past-BirdCLEF recordings over 7,489 species**, with this year's species removed, and kept only the backbone. A musician who has heard ten thousand songs learns a new one faster.

**Why it worked.** The early layers learn what calls look like on a spectrogram (sweeps, harmonics, trills) from hundreds of times more examples than the 28,564 competition files. They also report what did not help: pretraining on past competitions alone made things worse, a fresh 2025 Xeno-canto snapshot was "comparably or slightly worse" than their 2024 one, and metric-learning pretraining gave nothing.

**Assessment.** On EfficientNetV2-S it is +0.046 public and +0.018 private, the largest public step in the table. On NFNet the same step moved private from 0.875 to 0.872, slightly down, so "a killer feature" is backbone-specific. It is also the most transferable thing in this post: the weights are public, and a [third-party 2026 write-up](https://clef-staging.pages.dev/paper349.pdf) initialised from them and found them better and cheaper than pretraining of its own.

### Strict pseudo-labels

**What.** An 8-model teacher labels every unlabelled window. A window is kept only if its top probability is above 0.5; inside it, values below 0.1 become zero. When a training clip is drawn, with probability 0.4 it is swapped for a kept window whose top class is the clip's class. Kept data: round 1 used 4,430 files (19,405 chunks), round 2 relabelled rejected files (1,483 files, 3,750 chunks), round 3 added 1,437 files (4,108 chunks).

The repository carries **no licence**, so here is the sampling logic as pseudocode, paraphrased from [the dataset class](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place/blob/main/code_base/datasets/wave_dataset.py):

```python
# pseudocode, paraphrased from the 2nd place dataset class
probs = probs[probs.max(axis=1) > 0.5]      # keep confident windows only
probs[probs < 0.1] = 0                      # erase the long tail inside them

def draw(idx):
    species = clips[idx].primary_label
    if coin(0.4) and species in pseudo_top_classes:
        return random_window_with_top_class(species)
    return clips[idx]

# later, with p = 0.5, a second draw() is mixed in:
wave = (wave_a + wave_b) / 2
target = clip(target_a + target_b, 0, 1)
```

The swap is conditional twice (a coin, then a matching class must exist), so the real share of soundscape rows is below 0.4. Both partners of a mixup go through `draw`, so soundscape audio also ends up layered with clean clips, which is a softer version of the winner's always-on mix.

**Why it worked.** Swapping by class keeps the label distribution of training unchanged while moving part of it into the test domain. The comment thread adds a practical warning: a competitor who saw no prediction above 0.5 later traced it to his own sample and class weighting pushing outputs towards zero, so the threshold assumes a well-calibrated teacher.

**Assessment.** +0.027 public and +0.017 private in round one, almost nothing after. It is cheaper than the winner's four rounds and reaches a lower plateau. Hard thresholds are simple to debug but throw away every faint call below 0.5, which is exactly the material a soundscape model needs.

### File-level postprocessing

**What.** "TopN" with N = 1 multiplies every window's score for a species by that species' top score in the same one-minute file. In pseudocode (paraphrasing the public ensemble notebook):

```python
p = preds.reshape(n_files, 12, n_species)
p *= p.max(axis=1, keepdims=True)   # TopN with N = 1
```

**Why it worked.** AUC ranks windows of one species across all files. If the frog is clearly somewhere in the minute, its faint windows keep most of their score; if it is nowhere, all of them sink.

![File-max toy: a 0.35 false alarm outranks a real 0.30 (AUC 11/12); after scaling, 0.27 beats 0.1225 (12/12)](/imgs/blogs/kaggle-birdclef-2025-solutions-8.webp)

In the toy, file A holds the frog at 0.90 and 0.30; file B has none but a 0.35 false alarm, which outranks the real 0.30 (11 of 12 pairs). Scaled by file maxima 0.90 and 0.35, the real call becomes 0.27 and the false alarm 0.1225: 12 of 12.

**Assessment.** The table rows give +0.008 public and +0.015 private on EfficientNetV2-S, +0.004 and +0.011 on NFNet. That is the best return per line of code in the competition. It relies on two facts of this task: files are long enough to hold context, and a species that calls once tends to call again. L2 sequence models, mean and convolution smoothing did no better, and applying it per model before ensembling was often worse.

### Extra data, augmentation and the ensemble

| Training data (Table 7) | Public | Private |
| --- | --- | --- |
| Competition data only | 0.839 | 0.868 |
| + 2 selected extra sets | 0.835 | 0.871 |
| + all extra sets | 0.832 | 0.864 |

| Augmentation removed (Table 8) | Public | Private |
| --- | --- | --- |
| none (enhanced baseline) | 0.835 | 0.871 |
| SpecAugment | 0.845 | 0.861 |
| RandomFiltering | 0.854 | 0.861 |
| MixUp | 0.835 | 0.835 |

| Ensemble (Table 6) | Out-of-fold CV | Public | Private |
| --- | --- | --- | --- |
| Best public (selected) | 0.992 | 0.925 | 0.928 |
| Optuna-optimised | 0.993 | 0.921 | 0.929 |

These tables teach more than the headline. More fine-tuning data did nothing or hurt, even though the same sources were gold for pretraining. Removing SpecAugment or filtering *raised* public and *lowered* private, a clean example of public-board noise around 0.01; MixUp is the only augmentation whose removal is unambiguous (-0.036 private). Their cross-validation correlated with public at Pearson 0.86 overall and -0.13 among models above 0.9, so at the top of the range it carried no signal at all.

The scored submission is the "best public" ensemble: its 0.925 matches the leaderboard's 0.92553 public and its private 0.92893 sits at the paper's 0.928. It blends Volodymyr's two experiments (OpenVINO) at weight 2/3 with Fernando's five folds (ONNX) at 1/3, then applies TopN. Five folds took 15 to 18 hours on a P100 or 5.2 to 5.7 on an RTX 4090; no submission runtime is published. Overlap TTA alone lifted public 0.917 to 0.922 and private 0.91 to 0.918 but clashed with the postprocessing on public, so it was dropped. Where the writeup and paper disagree (label smoothing 0.005 or 0.05, NFNet learning rate 1e-4 or 1e-3), the repository configs side with the paper: 0.05 and 1e-3.

### Decision log, 2nd place

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | 2024 XC-pretrained backbones fine-tuned well | In-domain pretraining helps | XC minus 2025 species; past-data-only variant | EffNet 0.835 to 0.881 public; past-only worse | 2024 XC pretrains |
| 2 | Clips start and stop with the call | Vocal-only training cuts false positives | Skip non-vocal 5 s windows | reduced or inconsistent | Whole audio, cut "alien speech" only |
| 3 | Unlabelled soundscapes | Confident labels adapt the model | Max over 0.5, zero under 0.1, swap p=0.4 | Public 0.881 to 0.908 | Adopt |
| 4 | Round 1 worked | Label the unused soundscapes | Round 2 on rejected files; OOF labels | best single 0.917 public | Merged pseudo mix |
| 5 | Strong per-file signal | File max fixes cross-file ranking | Multiply windows by file max | +0.011 to +0.015 private | Keep |
| 6 | Overlap TTA from 2024 | Overlap helps | TTA on best experiment | 0.917 to 0.922; clashes with postprocessing | No TTA |

**Assessment.** This is the solution I would copy for a new reserve with little time: public pretrained weights, one round of thresholded pseudo-labels and a two-line postprocessing step get most of the way. They finished 0.0017 behind the winner while keeping 5-second inputs, so long context was not necessary to compete. What they could not match was the rounds: their labels stopped paying after two, his after four, and the visible difference is a soft power against a hard floor.

## 7. Third place: Leon&Simon

Zhongkai Shangguan and teammate wrote a short [3rd place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) that attacks validation first, and answered questions under it ([discussion 583477](https://www.kaggle.com/competitions/birdclef-2025/discussion/583477)).

**Validation set.** They added **102 classes from BirdCLEF 2023** (those with more than 40 or 50 samples), trained on 80% of that audio plus all of 2025, and held out the other 20% to pick epochs. The classes are not scored in 2025; they are there as a thermometer for convergence. The correlation "was still not perfectly stable, it was much more consistent". **Assessment:** a sensible proxy when the real target has no labelled test-domain audio, but it measures focal-recording skill, not soundscape skill, and they publish no correlation figure.

**Voice as noise.** Colombian Sound Archive files contain researchers speaking, and a model may learn that talking means some frog. They cut speech with a [public voice-separation notebook](https://www.kaggle.com/code/kdmitrie/bc25-separation-voice-from-data) plus manual filtering, then added the voice back as background noise on other clips, so it predicts nothing. **Assessment:** this removes a shortcut without discarding the invariance, and is better design than plain deletion; no ablation isolates it.

![Voice cleaning: speech cut from an archive clip and reused as background noise; inset, 102 BirdCLEF 2023 classes split 80/20 for validation](/imgs/blogs/kaggle-birdclef-2025-solutions-9.webp)

**Many small models.** CNN and SED versions of five light backbones (tf_efficientnet_b0_ns, tf_efficientnetv2_b3, tf_efficientnetv2_s, mnasnet_100, spnasnet_100) on 128 or 96 mels, focal BCE, cutmix, mixup and **sumix** (add two waveforms with random gains, combine labels). Random crops beat first-5-seconds and loudest-stretch (RMS) sampling; in the comments they explain that once pseudo-labels exist, a quiet crop can be relabelled and need not be avoided. Soundscapes were pseudo-labelled and checkpoints averaged into a "model soup". Twenty models reached private 0.927; the best board came from six per family without the two architecture-search backbones (selected: 0.92801).

**The combination rule.** Their public [timing notebook](https://www.kaggle.com/code/leonshangguan/chektime-final-of-speedup-exp-of-bird2025-onnx-sub) (Apache-2.0 default) shows how the models are merged; this excerpt is abridged:

```python
per_key_gmeans = {}
for k, stacked in global_outputs.items():
    if "SED" in k:
        for i in range(stacked.shape[0]):
            stacked[i, :, :] = apply_power_to_low_ranked_cols(stacked[i, :, :], top_k=30, exponent=2)
    weights = np.array([1,1,1], dtype=np.float32)
    weights = weights / weights.sum()
    log_stack = np.log(stacked)
    weighted_log_mean = np.tensordot(weights, log_stack, axes=(0, 0))
    per_key_gmeans[k] = np.exp(weighted_log_mean)

stacked_gmeans = np.stack(list(per_key_gmeans.values()))
overall_log_mean = np.mean(np.log(stacked_gmeans + 1e-9), axis=0)
overall_gmean = np.exp(overall_log_mean)
```

- Models are grouped (SED or CNN, 96 or 128 mels). The dictionary holds one stack of predictions per group.
- For SED groups, every species outside the 30 with the highest file maximum is **squared**, per model. That is the [rank-aware power adjustment](https://www.kaggle.com/code/myso1987/post-processing-with-power-adjustment-for-low-rank) published by the 5th place author: species that never peak in this file are pushed down across the whole file.
- Within a group, then across groups, they take a **geometric mean** (average of logs), so one model's strong doubt drags the score down harder than in an arithmetic mean.

The notebooks are not stated to be the selected submissions. One shifted-window variant also feeds the 96-mel models the 128-mel right-hand window, which looks like a bug. SED output in them is the average of the clip score and the frame maximum, and the heads have more than 206 outputs, consistent with the extra 2023 classes.

### Decision log, 3rd place

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | CV and LB unstable | Extra classes give a held-out set | 80/20 split of 102 BC2023 classes | "much more consistent"; no numbers | Convergence check |
| 2 | Sampling choice | Random crops generalise | Random vs first 5 s vs RMS | random better | Random |
| 3 | 90-minute budget | More backbones help | 20 models vs 6 per family | 20 models 0.927 private | Smaller set |
| 4 | Low-confidence predictions | Rank-aware power helps | Public notebook | No number | Keep |

**Assessment.** Third place is an engineering result: diversity, a speed-up of about 2 to 3 times from ONNX that pays for it, and a sound merge rule. Little of it is a new idea, and with no ablation beyond the 20-model figure the source of the gain cannot be attributed. The geometric mean and file-level power are worth borrowing; the second is the same file-context trick as the 2nd place's TopN, in a milder form.

## 8. Ranks 4 to 10

All seven pseudo-labelled soundscapes; they differ in where they put the extra idea.

### Dylan Liu (4th): a loss that speaks the metric

AUC only cares about ranking; cross-entropy cares about each probability. The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution) replaces it with a **soft pairwise AUC loss**, and the [repository](https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution) (Apache-2.0) shows it exactly:

```python
pos_preds = preds[labels>0.5]
neg_preds = preds[labels<0.5]
pos_labels = labels[labels>0.5]
neg_labels = labels[labels<0.5]

pos_weights = torch.ones_like(pos_preds) * self.pos_weight * (pos_labels-0.5)
neg_weights = torch.ones_like(neg_preds) * self.neg_weight * (0.5-neg_labels)

diff = pos_preds.unsqueeze(1) - neg_preds.unsqueeze(0)  # [N_pos, N_neg]
loss_matrix = torch.log(1 + torch.exp(-diff * self.margin))
weighted_loss = loss_matrix * pos_weights.unsqueeze(1) * neg_weights.unsqueeze(0)
return weighted_loss.mean()
```

- The first four lines split every (clip, species) cell in the batch into positives and negatives at 0.5, so soft pseudo-labels work.
- The weights are the label's distance from 0.5: a 0.95 counts almost fully, a 0.55 barely at all, and exactly 0.5 is dropped.
- `diff` compares every positive with every negative, pooled across species and clips, not per species as the metric does.
- `log(1 + exp(-diff))` is a smooth "were they in the right order?". Tom Denton suggested `softplus` in the comments for numerical stability ([discussion 584034](https://www.kaggle.com/competitions/birdclef-2025/discussion/584034)).

![Soft AUC loss curve: a correctly ordered pair (gap 0.2) costs 0.598, a wrongly ordered one (gap -0.2) costs 0.798](/imgs/blogs/kaggle-birdclef-2025-solutions-10.webp)

The loss together with semi-supervised learning took a single tf_efficientnetv2_b0 from public 0.850 to 0.901; the writeup does not separate the two, and says the move from 11th public to 4th private is "probably" due to the loss. Cross-entropy models had "significantly better" CV but "significantly worse" board scores.

**The rest of the recipe.** Ten labeler models (60 epochs) label 10-second soundscape pieces by the maximum over frames; in training, scores are min-max scaled per species, the weakest 20% of rows dropped, and the rest **concatenated** with the clips. Three mel settings (hop 64 with 256 or 192 mels, hop 128 with 224), 10-second input, 17 to 25 epochs at 5e-4, 16 EfficientNet-family models in OpenVINO with frame-max per 5 seconds and [0.15, 0.7, 0.15] smoothing. Trained on an RTX 4090; times not published. Failed: "any kind of pretraining", distillation, non-EfficientNet backbones, other input normalisations.

**Assessment.** The most intellectually direct move in the top 10: optimise something shaped like the score. The pooled form also penalises one species' absent cells scoring above another's present cells, which the macro metric never checks, so it is a surrogate, not the metric. Because AUC ignores calibration, its outputs cannot be thresholded in a real monitoring product without a recalibration step. It is also the one solution where concatenating pseudo-labelled rows clearly worked, against the winner's experience.

### Noir (5th): distilling into yourself

"Self-Distillation is All You Need" ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y), [code](https://github.com/myso1987/BirdCLEF-2025-5th-place-solution), Apache-2.0) follows *Born-Again Networks* ([Furlanello et al.](https://arxiv.org/abs/1805.04770)): train, use predictions as targets for a freshly initialised copy, repeat. Stage 1 is supervised 5-fold; stage 2 distils 4 to 5 times on training audio; stage 3 adds soundscapes 1:1 per batch for 2 more rounds.

| Public LB, 5-model ensembles | v2_s | v2_b3 | b0_ns |
| --- | --- | --- | --- |
| Stage 1 supervised | 0.839 | 0.842 | 0.836 |
| Distilled twice | 0.863 | not submitted | 0.871 |
| Distilled 4 times | 0.880 | 0.872 | 0.879 |
| Distilled 5 times | 0.884 | | 0.883 |
| + soundscapes, round 1 | 0.915 | not submitted | 0.905 |
| + soundscapes, round 2 | 0.921 | 0.918 | 0.912 |

![Self-distillation, 5th place: EfficientNetV2-S public 0.839 to 0.884 on train audio, then 0.921 with soundscapes](/imgs/blogs/kaggle-birdclef-2025-solutions-11.webp)

So clean audio alone bought 0.045 on v2_s and soundscapes another 0.037. The code shows the targets are not the raw teacher output:

```python
pseudo_labels = pseudo_labels * (pseudo_labels > pseudo_th) + pseudo_labels**pseudo_power
pseudo_labels = torch.clamp(pseudo_labels, min=-0.0, max=1.0)
labels = pseudo_alpha*pseudo_labels + (1-pseudo_alpha)*labels
```

With threshold 0.3 and power 2, a teacher value above the threshold becomes $p + p^2$ (0.6 turns into 0.96) and one below it becomes $p^2$ (0.2 turns into 0.04). Then 70% of that is blended with 30% of the original label. Confident guesses are boosted and doubts crushed in one line. Soundscape rows get the teacher alone. The thresholds and weights change by round and by config file, and the teacher runs online on the augmented audio.

Cleaning was manual: Silero voice detection, a Streamlit tool to cut speech, hand-picked call segments for classes under about 30 recordings, about 2,000 files in all, effect not measured. Front end 192 mels, hop 768, random 10 seconds, focal loss, 10 epochs. Training ran on one RTX 3090: 5 to 10 minutes per epoch in stage 1 and 12 to 18 in stage 3 ([comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583312)). Two groups of 13 OpenVINO models, the second shifted 2.5 seconds, lifted group A from 0.919 / 0.917 to 0.928 / 0.924 ([inference notebook](https://www.kaggle.com/code/zuoliao11/birdclef2025-inference-openvino)). The power adjustment for low-ranked species improved their board score, and they left it out for fear of overfitting. CNNs, 1D models and too many augmentations failed.

**Assessment.** The clearest demonstration that pseudo-labelling helps even without any new audio: distillation repairs missing secondary labels. Round 4 to 5 adds 0.004, so most of the value is in the first few rounds. Cost is high (roughly ten sequential trainings), payoff transfers to any weakly labelled dataset.

### Takoi (6th): where the label comes from

A SED model emits a **clipwise** score (attention-pooled over time) and **segment** scores (per time step). The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) applies `BCEWithLogitsLoss` to both, and the clipwise output has already been through a sigmoid. The author calls this "technically inappropriate", and kept it because the public score liked it. In an [August 2026 talk](https://speakerdeck.com/takoi/kantou-kaggler-kai-happyou-shiryou) he measured it:

| Single B3, training audio only | Public | Private | CV |
| --- | --- | --- | --- |
| Double-sigmoid loss | 0.900 | 0.908 | 0.963 |
| Normal loss | 0.887 | 0.896 | 0.969 |

![Double sigmoid: the effective probability is squeezed between 0.5 and 0.731, so a negative's loss never drops below 0.693; public 0.900 against 0.887](/imgs/blogs/kaggle-birdclef-2025-solutions-21.webp)

Pass any logit through two sigmoids and the result lies between $\sigma(0) = 0.5$ and $\sigma(1) = 0.731$. For an absent species the loss therefore can never fall below $\ln 2 = 0.693$, and the negative keeps being charged. Takoi reads this as forcing logits for absent species very low, although the gradient itself fades at very negative values. His guess is that this limits overfitting; "no particular reason", he writes, he tried it and kept it.

The side effect shaped the pseudo-labels. Outputs on soundscapes became very small, so from round 2 clipwise labels collapsed towards zero and the board stopped improving. Switching to the **maximum segment logit** kept it improving to round 3. Round 1 used one B3's clipwise output; later rounds an ensemble's frame maxima. The rest: AttBlockV2 head, drop path 0.2, dropout 0.5, and two final models (B3 and v2_b3) at 0.928 public / 0.923 private. No code is published.

**Assessment.** +0.013 public and +0.012 private from an accident is large, and it came with a lower CV, the same CV/board split that Dylan Liu saw. Both losses push absent species harder than plain BCE does; lhwcv's penalty (10th) does it on purpose. I would take the deliberate version: the double sigmoid is fragile, depends on the output head and, by the author's own caveat, may not reproduce elsewhere. The frame-max pseudo-label is sound independently, since a one-second call should not be averaged against nine seconds of silence.

### yokuyama & RihanPiggy (7th): specialists

The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) builds **experts on species subsets**: a v2s SED on all species and on the 70 most common birds, hgnetv2 SEDs on 146 birds and on 136 rare species (the model list says b5, the results table b3), and hgnetv2_b3 CNNs. Half of every batch was pseudo-labelled soundscape clips, for four rounds. Its ablation tables are unusually complete:

| Public / private | All species, SED v2s | 70 birds, SED v2s | 70 birds, CNN |
| --- | --- | --- | --- |
| Baseline | 0.866 / 0.873 | 0.692 / 0.695 | 0.666 / 0.667 |
| Pseudo round 1 | 0.894 / 0.893 | 0.696 / 0.707 | 0.687 / 0.687 |
| Round 2 | 0.898 / 0.900 | 0.698 / 0.708 | 0.689 / 0.685 |
| Round 3 | merge: 0.886 / 0.903 | merge: 0.699 / 0.710 | 0.694 / 0.692 |
| Round 4 | merge: 0.894 / 0.908 | merge: 0.700 / 0.705 | 0.688 / 0.689 |

The subset scores look low because the other species get no prediction. Experts on 146 birds scored 0.787 / 0.797, on 136 rare species 0.684 / 0.662. BirdNET picked extra clips at confidence above 0.1, three checkpoints were merged linearly (good for v2s, destructive for hgnetv2), and SEDs were quantised with NNCF.

The postprocessing borrows from a 2024 3rd place idea. Per file, take each species' maximum, shift that vector so its mean equals the file's overall mean, and add part of it to every window.

![7th place per-soundscape max on illustrative numbers: the file maximum vector is re-centred and added to a quiet window, lifting the frog and sinking the absent insect](/imgs/blogs/kaggle-birdclef-2025-solutions-17.webp)

They report about +0.01. Scores were min-max scaled before blending and per species afterwards, then raised to 0.5. Final 0.924 public / 0.922 private. Under experiments they mark as not fully verified, thorough human-in-the-loop label cleaning gave a limited public gain but about +0.02 private. Failed: 60-second SED, taxonomic auxiliary losses, frog, mammal and insect experts, BirdNET distillation, CQT and PCEN front ends.

**Assessment.** The specialists are about diversity: a 70-class model cannot help on the other 136 columns, only refine its own. No table isolates what each expert adds to the ensemble, so the case for them is the final score, not an ablation. The postprocessing is the fourth independent version of "let the file inform the window" (2nd, 3rd, 7th and the public power notebook), which makes it the safest technique in this post to reuse.

### Starry (8th): a ladder of small wins

A solo entry with no attached writeup, but a [forum post](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324) with the cleanest ladder of the year and, not mentioned in it, a [training repository](https://github.com/StarrySky-SHT/BirdClef2025-8thSol). One efficientnetv2_b3 SED, about 21 minutes of runtime, public board, each row added to the ones above:

| Step | Public | Delta |
| --- | --- | --- |
| Baseline (2023 code, pretrained on 2021-24) | 0.842 | |
| Inference TTA | 0.848 | +0.006 |
| Remove human voice, circular padding | 0.858 | +0.010 |
| MLD distillation on soundscapes | 0.870 | +0.012 |
| Pseudo-labels without KD | 0.872 | +0.002 |
| Pseudo-labels with KD | 0.884 | +0.012 |
| Low-rank power | 0.888 | +0.004 |
| Hard mixup | 0.889 | +0.001 |
| Online pseudo-labels, framewise supervision | 0.893 | +0.004 |
| Linear FilterAugment | 0.897 | +0.004 |
| Step and linear FilterAugment | 0.903 | +0.006 |
| Weighted BCE | 0.905 | +0.002 |
| Dropout, drop path, two-way KD | 0.910 | +0.005 |

![8th place ablation ladder from 0.842 to 0.910 in twelve steps, none larger than 0.012](/imgs/blogs/kaggle-birdclef-2025-solutions-18.webp)

The repository has **no licence**, so the training step is paraphrased:

```python
# pseudocode, paraphrased from the 8th place training script
target  = clip(y_a + y_b, 0, 1)            # hard mixup: union of both labels
teacher = frozen_ensemble(mel)             # 0.7 efv2b3 + 0.3 eca_nfnet_l0
loss = ( weighted_bce(student, target)                    # positives 0.95, negatives 0.05
       + bce(student, teacher > 0.4)                      # hard online pseudo-labels
       + two_way_distillation(student, teacher) ) / 3     # clip and frame level
```

"Online" means the teacher labels whatever crop, mix and augmentation the student is seeing at that moment, so label and input never drift apart. The repository configs (Adam at 5e-5 with a tenfold head rate, 40 epochs, batch 64) differ from the post in places, and which script produced the final model is not stated. One RTX 3090, about 4 hours per training. The same pipeline on other backbones gave 0.857 to 0.861 against b3's 0.902 ([backbone thread](https://www.kaggle.com/competitions/birdclef-2025/discussion/580765), [progress thread](https://www.kaggle.com/competitions/birdclef-2025/discussion/570493)).

Final: two SEDs and a seresnext26t CNN. Low-rank power helped the single model and hurt the ensemble (0.916 with, 0.924 without). His team took 4th in 2026 starting from this code ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution)).

**Assessment.** No step exceeds 0.012, and the two largest (0.012 each) are both teacher steps. Each delta is one public-board measurement with no seed repeats, and several are at or below the 0.005 noise others describe, so the order of the small ones is not evidence. The online teacher is worth copying when GPU time is cheaper than pipeline bookkeeping.

### finally not overfitting (9th): keep only the top

The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) reused the 2023 2nd place SED code (v2_b3, nfnet, seresnext on 10 seconds, 256 mels) plus a public 5-second B0 CNN, with RMS sampling, focal BCE and EMA. Their one pseudo-label round kept **only the top 10% of species** per 10-second chunk as soft values and zeroed the rest, worth +0.02 or more.

![9th place mask: of one window's teacher scores only the top 10 percent keep their soft value, the rest become zero](/imgs/blogs/kaggle-birdclef-2025-solutions-19.webp)

With 206 species that is about 21 survivors per chunk. A relative cut cannot be empty, unlike a fixed threshold, which is its strength for quiet windows and its weakness for silent ones, where 21 faint guesses survive anyway.

| Model | Public | Private |
| --- | --- | --- |
| efficientnetv2_b3, seed 42 | 0.903 | 0.913 |
| efficientnetv2_b3, seed 3407 | 0.904 | 0.915 |
| efficientnetv2_b3, seed 2025 | 0.896 | 0.915 |
| seresnext26t | 0.899 | 0.908 |
| Selected blend (two b3 seeds, seresnext) | 0.913 | 0.921 |
| All four, run after the deadline | not reported | 0.924 |

The [inference notebook](https://www.kaggle.com/code/i2nfinit3y/bird2025-9th-place-solution) (Apache-2.0 default) predicts a 5-second row from a 10-second chunk:

```python
start = (
    feat_time / 2 - feat_time * (self.cfg['infer_duration'] / self.cfg['duration_train']) / 2
)
end = start + feat_time * (self.cfg['infer_duration'] / self.cfg['duration_train'])
pred = self.attention_infer(start,end,x,time_att)
start_minus = max(0, start-self.tta_delta)
end_minus=end-self.tta_delta
pred_minus = self.attention_infer(start_minus,end_minus,x,time_att)
start_plus = start+self.tta_delta
end_plus=min(feat_time, end+self.tta_delta)
pred_plus = self.attention_infer(start_plus,end_plus,x,time_att)
pred = 0.5*pred + 0.25*pred_minus + 0.25*pred_plus
```

`start` and `end` cut the middle half of the feature map (5 of 10 seconds), so the model sees context on both sides but reports only the centre; the two shifted slices move by `tta_delta = 2` feature frames, not 2 seconds.

The team also published training notebooks and pseudo-label files in a [dataset](https://www.kaggle.com/datasets/i2nfinit3y/bird2025-trainmeta) (licence unknown, so no excerpt): 30 epochs, 32 clips plus 32 pseudo-labelled chunks per step, AdamW at 1e-3, mixup, sumix, FilterAugment, EMA from epoch 10. About 2 hours per model on an RTX 3090 ([comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583365)). Smoothing added 0.005 to 0.01 and lowering the top mel frequency by 2,000 Hz at inference 0.002. They removed only half the human voice segments in each file, since removing all of it hurt. RMS sampling needs a caveat: the writeup says it beat random, while a [mid-competition comment](https://www.kaggle.com/competitions/birdclef-2025/discussion/579407) says random was better for their SED and RMS for their CNN.

**Assessment.** A compact, well-run recipe on inherited code: the pseudo-label mask is the only large original lever. The four-model blend that timed out under multi-threaded ONNX would have scored 0.924 and placed 4th to 7th on these numbers, a reminder that runtime is part of the score.

### lhwcv (10th): penalise false alarms

The [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) ranked SED with cross-entropy first, ahead of focal BCE, while flagging that this early ordering may not be general. Cross-entropy trains the species to compete for one probability mass, and on ConvNeXt it gave noisy predictions, so lhwcv added **0.1 times the mean of `relu(logit - (-5))`** over absent species: any negative logit above -5 is charged in proportion to the excess. Before averaging, the largest 5% of those penalties are discarded.

![10th place penalty: absent species above a logit of -5 are charged linearly, and the largest 5 percent of penalties are dropped](/imgs/blogs/kaggle-birdclef-2025-solutions-20.webp)

The trimming matters. A "negative" with a very high logit is often a real bird nobody labelled, and dropping the worst offenders avoids hammering it (my reading; the writeup gives the step, not the reason). Some models also penalised low-confidence positives.

Pseudo-labels used **two thresholds**: confident positives and confident negatives are kept and the ambiguous middle excluded, with values not stated; a second stage retrained on them and re-predicted. Two cleaned versions of the audio (speech removed, and model-flagged empty 5-second segments removed), mels of 384x160, 384x256, 320x192 and 320x160, 10 or 15 second training.

| Model | Public | Private |
| --- | --- | --- |
| ConvNeXt Tiny (320x192) | 0.901 | 0.914 |
| 3 x ConvNeXt Tiny | 0.908 | 0.921 |
| EfficientNetV2-S (384x160) | 0.904 | 0.906 |
| EfficientNetV2-S (384x256) | 0.896 | 0.914 |
| 10-model ensemble | 0.915 | 0.921 |

Postprocessing is a narrow smoothing [0.02, 0.08, 0.8, 0.08, 0.02] plus a blend towards each species' file mean, with a weight of 0.1 plus 0.2 times a reference frequency. About 2 hours per model on an RTX 5090 ([comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583310)).

![One teacher vector, four filters: 1st power, 2nd max-then-floor, 9th top 10%, 10th two thresholds (illustrative)](/imgs/blogs/kaggle-birdclef-2025-solutions-13.webp)

**Assessment.** Three ConvNeXt models already reach 0.921 private, the same as ten models, so the other seven bought nothing measurable there. No ablation isolates the penalty, which makes it a plausible idea and not a proven one. Set beside the figure above, it completes the picture: the same principle, do not learn from doubt, enforced by a power, a floor, a top-k cut or a band of exclusion.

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

**Assessment of the field.** Read as a group, these entries confirm the top 10 more than they extend it. The ideas worth taking are the entropy screen (11th), which rejects a whole flat prediction vector where a floor only trims it; the growing mixing probability (28th), a schedule that lets the model settle on clean audio before it meets noisy labels; and the max-of-three-logits training (26th), a cheap way to let a model find the call inside a long chunk. None comes with an ablation large enough to rank it. The bronze blend of two public notebooks (147th) sets the baseline every custom idea above had to beat.

## 10. The technique matrix

![Technique matrix, top 10 by rank: SED and soundscape pseudo-labels 10 of 10, cross-entropy 2 of 10](/imgs/blogs/kaggle-birdclef-2025-solutions-14.webp)

Two rows are full, SED heads and soundscape pseudo-labels: the 2025 consensus. Each shared row is worth judging on its own.

| Technique | Why it fits this task | Assessment |
| --- | --- | --- |
| SED head | Calls are brief inside a long crop, and labels are per clip | Cheap, standard; also gives frame scores for overlap averaging and pseudo-labels |
| Soundscape pseudo-labels | The only labelled-by-proxy audio from the test domain | The main lever for most teams that measured it (+0.02 to +0.05), though small for some specialists |
| Inputs longer than 5 s (7 of 10) | Frogs and insects repeat; rhythm needs time | Real in 2025, year-specific: the winner dropped it in 2026 |
| Speech removal (7 of 10) | Researcher narration is a shortcut to a species | Sensible hygiene, mixed evidence: the winner found it always worse, the 9th removed only half |
| Extra external data | Rare species have few clips | Decisive as pretraining (2nd), flat or negative as fine-tuning data (1st, 2nd) |
| File-level postprocessing | AUC compares windows across files | The cheapest gain available (about +0.01) |

## 11. What did not work

| Attempt | Who | Likely reason, and my verdict |
| --- | --- | --- |
| Pseudo-labels as extra rows | 1st | Did not add noise to the clean clips. Not universal: 4th concatenated them and gained |
| More rounds | 1st stopped at 5, 2nd at 3, 12th at 2 | Label noise compounds; the usable number depends on how hard doubts are suppressed |
| Clipwise pseudo-labels after round 1 | 6th | A side effect of the double sigmoid, not of SED pooling in general |
| Pretraining | 4th (any kind); 2nd and 12th (past competitions only) | The source matters: large Xeno-canto corpora helped 2nd and 8th |
| Extra target-species audio | 1st, 2nd | More focal audio widens the domain gap; useful for pretraining, not fine-tuning |
| Skipping non-vocal audio; removing all voice | 2nd; 1st, 9th, 11th | Silence and speech are negatives the model needs to see |
| RMS sampling | lost for 3rd and 11th, won for 26th and 28th | No rule; it interacts with whether quiet crops get relabelled |
| CNN-only or 1D models | 5th, 9th, 11th | Weak alone; still useful as ensemble members for 3rd, 8th and 9th |
| Distilling external models (BirdNET) | 7th | A weaker teacher than their own ensemble |
| Low-rank power on strong ensembles | 8th, 9th | Helps single models, can flatten a good blend. 5th saw a gain and dropped it only for overfitting risk |
| TTA together with postprocessing | 2nd, 12th | Both smooth across time, so the second has less to fix |
| Untimed submissions | 9th | Multi-threaded ONNX timed out and cost 0.003 private |

## 12. Lessons that transfer

1. **If you can record the test world, label it with your own model.** All of the top 10 did; the winner went from 0.887 to 0.930 public through four rounds.
2. **Feed unlabelled data in with noise.** The winner's 0.5/0.5 mix under every clip worked where plain rows failed for him. Others made plain rows work with strict filtering (4th).
3. **Kill the teacher's doubts before the student sees them**: power (1st), floors (2nd), boosted squares (5th), top-k (9th), two thresholds (10th), entropy (11th).
4. **Match input length to the animal.** Twenty-second inputs beat 5-second ones by 0.030 for the winner; seven of ten trained longer than 5 s.
5. **Score files, not just windows.** AUC compares across files; file context (2nd, 3rd, 7th) fixes what window models cannot.
6. **Check the loss against the metric.** Three top-10 teams leaned on pushing negatives down harder than plain BCE (4th's pair loss, 6th's accident, 10th's penalty).
7. **Budget runtime like a metric.** The 9th place lost its best ensemble to a timeout; the 3rd place's smaller set beat its 20 models.

### If you enter a competition like this

- Find unlabelled test-domain audio first and plan around pseudo-labelling it.
- Start from public in-domain pretrained backbones before training your own.
- Baseline a SED on clips longer than the scoring window, then run one pseudo-label round before tuning.
- Pick a noise-control rule and log each round; stop when a round stops paying.
- If no split correlates, validate on multi-fold ensembles, not single seeds.
- Try file-level postprocessing alone and with TTA.
- Export to ONNX or OpenVINO early and time a full-size submission before the last week.

## References

Ranks and scores come from Kaggle's final leaderboard; techniques come from each team's writeup, comment threads, code and papers as linked.

**Competition**

- [BirdCLEF+ 2025 overview](https://www.kaggle.com/competitions/birdclef-2025)
- [Data page](https://www.kaggle.com/competitions/birdclef-2025/data)
- [Evaluation page](https://www.kaggle.com/competitions/birdclef-2025/overview/evaluation)
- [Code requirements](https://www.kaggle.com/competitions/birdclef-2025/overview/code-requirements)
- [Host topic: working notes and winners](https://www.kaggle.com/competitions/birdclef-2025/discussion/567628)
- [Host topic: recap](https://www.kaggle.com/competitions/birdclef-2025/discussion/583445)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Nikita Babych | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583577) | [inference](https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference) · [weights](https://www.kaggle.com/datasets/nikitababich/birdclef2025-1st-place-ensemble) · [data](https://www.kaggle.com/datasets/nikitababich/birdclef2025-1st-place-extra-data) | [2026 follow-up](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati) |
| 2nd | volodymyr vialactea | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583699) | [repo](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place) · [dataset class](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place/blob/main/code_base/datasets/wave_dataset.py) · [ensemble](https://www.kaggle.com/code/vladimirsydor/bird-clef-2025-ensemble-v2-final-final) · [backbones](https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-all-pretrained-models) · [pseudo-labels](https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-pseudo) | [working note](https://ceur-ws.org/Vol-4038/paper_256.pdf) |
| 3rd | Leon&Simon | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583477) | [notebook](https://www.kaggle.com/code/leonshangguan/chektime-final-of-speedup-exp-of-bird2025-onnx-sub) | |
| 4th | Dylan Liu | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/584034) | [repo](https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution) | |
| 5th | Noir | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583312) | [repo](https://github.com/myso1987/BirdCLEF-2025-5th-place-solution) · [inference](https://www.kaggle.com/code/zuoliao11/birdclef2025-inference-openvino) | |
| 6th | Takoi | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) | | [slides](https://speakerdeck.com/takoi/kantou-kaggler-kai-happyou-shiryou) |
| 7th | yokuyama & RihanPiggy | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) | | |
| 8th | Starry | [forum post](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324) | [repo](https://github.com/StarrySky-SHT/BirdClef2025-8thSol) | [backbone thread](https://www.kaggle.com/competitions/birdclef-2025/discussion/580765) · [progress thread](https://www.kaggle.com/competitions/birdclef-2025/discussion/570493) · [2026 follow-up](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution) |
| 9th | finally not overfitting | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583365) | [inference](https://www.kaggle.com/code/i2nfinit3y/bird2025-9th-place-solution) · [training](https://www.kaggle.com/datasets/i2nfinit3y/bird2025-trainmeta) | [sampling thread](https://www.kaggle.com/competitions/birdclef-2025/discussion/579407) |
| 10th | lhwcv | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) · [comments](https://www.kaggle.com/competitions/birdclef-2025/discussion/583310) | | |
| 11th | Baiph | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/baiph-11th-solution) | | |
| 12th | 223223223 | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/223223223-12th-place-solution) | | |
| 13th | H&K&Z | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/h-k-z-13rd-solution-for-birdclef-2025) | | |
| 14th | Kelvin & Yevhenii | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/kelvin-yevhenii-14th-place-solution) | | |
| 26th | Salman Ahmed | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/salman-ahmed-public-20th-private-26th-solution-lb-) | | |
| 28th | We are birds | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/we-are-birds-28th-place-solution-sed-with-segment-) | | |
| 29th | Toads & Locust | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/toads-locust-29th-place-solution-for-the-birdclef-) | | |
| 38th | Hatol | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/hatol-place-38-0-902-auc-score) | | |
| 147th | C R Suthikshn Kumar | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/c-r-suthikshn-kumar-birdclef-2025-bronze-medal-sol) | | |

**Code and earlier work**

- [Voice separation notebook](https://www.kaggle.com/code/kdmitrie/bc25-separation-voice-from-data)
- [Power adjustment for low rank](https://www.kaggle.com/code/myso1987/post-processing-with-power-adjustment-for-low-rank)
- [DS@GT code](https://github.com/dsgt-arc/birdclef-2025)

**Papers**

- [Overview of BirdCLEF+ 2025 (Cañas et al., 2025)](https://ceur-ws.org/Vol-4038/paper_232.pdf)
- [Distilling Spectrograms into Tokens (DS@GT, 2025)](https://ceur-ws.org/Vol-4038/paper_249.pdf)
- [One Detector per Bird (team echo, 2025)](https://ceur-ws.org/Vol-4038/paper_254.pdf)
- [Dual-branch Network (Tan and Wang, 2025)](https://ceur-ws.org/Vol-4038/paper_259.pdf)
- [BirdCLEF+ 2026 note reusing 2025 weights (Lu and Tsai)](https://clef-staging.pages.dev/paper349.pdf)
- [Self-training with Noisy Student (Xie et al., 2019)](https://arxiv.org/abs/1911.04252)
- [Deep Networks with Stochastic Depth (Huang et al., 2016)](https://arxiv.org/abs/1603.09382)
- [Born-Again Neural Networks (Furlanello et al., 2018)](https://arxiv.org/abs/1805.04770)

**Related posts on this blog**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Sound as waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Rainforest Connection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
