---
title: "Kaggle's 2013 whale and bird challenges: template matching, tree ensembles and the leaks that came first"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "All 29 published writeups from the four 2013 Kaggle audio contests (Whale Detection, Right Whale Redux, MLSP Birds, NIPS4B) taken apart: how spectrogram template matching and gradient boosting beat the first convnets, how file order, file size and recording location leaked the answer, and what each winner noticed, tested and decided."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "whale-detection", "bird-classification", "template-matching", "gradient-boosting", "random-forest", "data-leakage", "spectrogram"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 68
---

> **TL;DR.** In 2013 Kaggle ran four audio contests in ten months: the Marinexplore and Cornell **Whale Detection Challenge** (245 teams), its sequel **ICML 2013 Right Whale Redux** (129 teams), the **MLSP 2013 Bird Classification Challenge** (79 teams) and the **NIPS4B 2013 bird song challenge** (32 teams). All four were won the same way: draw the sound as a spectrogram, cut real calls out of it as templates, score every clip by how well each template matches, and hand thousands of such numbers to a tree ensemble. Nick Kridler's SluiceBox won both whale contests with about 25 binary call masks and gradient boosting; Gabor Fodor (beluga) took that idea to birds and won MLSP with about 6,000 image-processed patterns; Mario Lasseck borrowed Fodor's method and won NIPS4B. Convolutional networks showed up in 7 of the 29 writeups and finished as high as 3rd, but never 1st. The other half of the story is context that was not audio at all: file order lifted the two best whale models by 0.003 to 0.008 AUC, file size and timestamp milliseconds alone scored 0.9973 before the Redux restart, and a bird's recording location scored about 0.84 with no audio. **The lesson:** before you build the model, find out what the label correlates with that is not the sound, and decide on purpose whether you are allowed to use it.

This post is the series' yardstick: every later Kaggle audio contest, up to BirdCLEF 2026, replaces pieces of this recipe with learned ones. I found **29 published writeups** across the four contests (7, 6, 7 and 9) and all 29 are covered here, each with the techniques its authors actually described. The series opener, [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work), explains the format; this post assumes only that you can read a picture. The sound card in the first section is the mental model: a short picture of a sound, a label that says "a call is in here somewhere", and a model that has to point at it.

## 1. The four contests, and why they belong in one post

| Contest | Dates (2013) | Teams | Prize | Data | Metric |
|---|---|---|---|---|---|
| [Whale Detection](https://www.kaggle.com/competitions/whale-detection-challenge) | Feb 8 to Apr 8 | 245 | 10,000 USD (8,000 + 2,000) | 30,000 train, 54,503 test, 2 s clips at 2 kHz | AUC |
| [Right Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux) | May 10 to Jun 17 | 129 | 500 USD | four days of train, three days of test recordings | AUC |
| [MLSP Birds](https://www.kaggle.com/competitions/mlsp-2013-birds) | Jun 17 to Aug 19 | 79 | 1,800 USD | 645 ten-second clips at 16 kHz, 19 species | AUC over (clip, species) pairs |
| [NIPS4B](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013) | Oct 16 to Nov 24 | 32 | knowledge | 687 train, 1,000 test clips at 44.1 kHz, 87 classes | AUC over (clip, class) pairs |

They belong together because the same people moved between them and wrote down who they borrowed from: Fodor wrote that "the original idea to use spectrogram template matching comes from Nick Kridler", Lasseck applied "a variation of Fodor's method", Daniel Nouri reused Jure Zbontar's augmentation, and Christopher Hefele started Redux from SluiceBox's released code.

## 2. The task by ear

![Whale sound card: a rising up-call in a training clip next to a test clip with only tonal noise and a click](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-1.webp)

A **spectrogram** is a picture of a sound: time runs left to right, pitch runs bottom to top, and darkness says how loud that pitch is at that moment. If you have never made one, the primer [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) builds it from scratch, and [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) covers the Fourier transform underneath it.

The North Atlantic right whale's **up-call** is a short "whoop" that rises in pitch over about a second. Recorded at 2,000 samples per second, nothing above 1,000 Hz can appear at all, so the whole clip is a small, low, noisy picture. In the sound card above, look for the curved stroke climbing on the left; the right-hand clip has just as much energy but no climb. That is the whole whale task: 2 seconds in, one number out. The clips were pre-selected by an automated detector, so many noise clips look call-like (Nouri later found a model trained on them "all really lousy" on continuous recordings).

![Bird sound card: ten seconds of overlapping calls with only a list of species as the label](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-2.webp)

The bird contests are harder in a different way. An MLSP clip is ten seconds from a forest recorder at the H. J. Andrews site, often with rain or a stream rumbling underneath, and several species may call at once. The label is only a list: "species 3, 11 and 14 are somewhere in here." It never says when. That kind of label is called a **weak label**, and handling it is the problem that defines every later bird contest. NIPS4B had the same shape with 87 classes, including seven insects and a batracian (a frog or toad), and clips from a quarter of a second to almost six seconds.

## 3. What made it hard

Three things decided these contests, and only one of them is about sound.

- **Tiny data.** NIPS4B averaged about 11 positive training clips per class (Nam's count). Deep networks had little to learn from, which is the plainest reason trees won.
- **Weak labels.** For birds, the model must find the call inside the clip on its own. Every top bird writeup is, at heart, a different answer to "how do I turn a ten-second clip into a fixed list of numbers when I do not know where the call is?"
- **Context that is not audio.** Whale files were numbered in recording order and calls came in stretches. Redux file sizes and timestamps encoded the label. Bird species depend heavily on where the recorder stood. Each contest drew its own line on what was allowed.

## 4. The metric on a toy example: AUC

All four contests scored with **AUC**, the area under the ROC curve. The friendliest definition: pick one clip that contains a call and one that does not; AUC is the probability that your model gives the call clip the higher score. It only cares about the order of your scores, never their values.

![AUC worked example: seven clips ranked by score and a 3 by 4 grid of call versus no-call pairs, 10 of 12 correct](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-3.webp)

In the toy above, three call clips and four no-call clips make ${3 \times 4 = 12}$ pairs. The only mistakes are the two pairs where no-call clip B (0.80) outranks calls C and D, so AUC is 10/12, or 0.833. Written as a formula, with $P$ the call clips, $N$ the no-call clips and $s$ the model score:

$$\text{AUC} = \frac{1}{|P|\,|N|}\sum_{p \in P}\sum_{n \in N} \mathbb{1}[s_p > s_n] \quad (\text{ties count } \tfrac{1}{2})$$

The illustrative toy below computes it, then shows two things: squashing the scores changes nothing, and lifting every clip from a "busy" stretch of recording raises AUC without knowing anything about any single clip.

```python
# Illustrative toy, not any team's code: AUC as "pairs ranked correctly".
from itertools import product

clips = {  # clip: (score, label)  1 = up-call, 0 = noise
    "A": (0.90, 1), "B": (0.80, 0), "C": (0.70, 1), "D": (0.40, 1),
    "E": (0.30, 0), "F": (0.20, 0), "G": (0.10, 0),
}
pos = [s for s, y in clips.values() if y == 1]
neg = [s for s, y in clips.values() if y == 0]

def auc(pos, neg):
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in product(pos, neg))
    return wins, len(pos) * len(neg)

w, total = auc(pos, neg)
print(f"pairs ranked correctly: {w:.0f} of {total} -> AUC = {w/total:.4f}")

# AUC ignores calibration: squash every score and nothing changes.
w2, _ = auc([p**3 for p in pos], [n**3 for n in neg])
print(f"after cubing every score:  AUC = {w2/total:.4f}")

# A context feature that lifts every clip from a 'busy hour' helps the ranking:
busy = {"A", "C", "D", "E"}          # clips recorded in a stretch full of calls
lift = lambda k, s: s + (0.15 if k in busy else 0.0)
pos3 = [lift(k, s) for k, (s, y) in clips.items() if y == 1]
neg3 = [lift(k, s) for k, (s, y) in clips.items() if y == 0]
w3, _ = auc(pos3, neg3)
print(f"with a +0.15 busy-hour lift: AUC = {w3/total:.4f}")
```

```console
pairs ranked correctly: 10 of 12 -> AUC = 0.8333
after cubing every score:  AUC = 0.8333
with a +0.15 busy-hour lift: AUC = 0.9167
```

For birds the pairs are (clip, species) cells: 19 species per MLSP clip, 87 classes per NIPS4B file. MLSP competitors spoke of pooled "micro-AUC"; the host text does not settle pooled versus per-species, so treat that as unverified. Under pooling, anything that pushes a whole clip down ("this clip is pure noise") fixes many pairs at once.

## 5. The recipe strip: four winners side by side

![Recipe strip: front end, backbone, head, labels, augmentation and inference for the four 2013 winners](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-4.webp)

The recipe strip has the same six slots in every post of this series: **front end** (how sound becomes numbers), **backbone** (the model), **head/pooling** (how a clip becomes one score), **labels**, **augmentation** and **inference**. Read the 2013 strip column by column. The backbone column holds no network: every winner used gradient boosting, random forests or extremely randomized trees. The augmentation column is empty in all four rows. The head is "best match anywhere in the clip", a hand-written max-pooling that later sound-event-detection models learn.

## 6. Whale Detection Challenge (Feb to Apr 2013)

| Rank | Team | Private AUC | Public rank | Family | Key idea | Writeup |
|---|---|---|---|---|---|---|
| 1 | SluiceBox | 0.98384 | 1 | templates+GBM | ~25 binary call masks, two contrast-enhanced images, file order | [#21933](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#21933), [#22410](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22410) |
| 2 | alfnie | 0.98378 | 2 | sweep+trees | trace the 0 to 400 Hz up-sweep, describe it, add order | [#22461](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22461) |
| 3 | RBM | 0.98226 | 4 | convnet (host) | not stated | no writeup |
| 4 | Free Willzyx | 0.98210 | 3 | convnet (host) | not stated | no writeup |
| 5 | Jure Zbontar | 0.98079 | 5 | convnet | random crop + no-call mixing, 16 seeds | [#22491](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22491) |
| 6 | Daniel Nouri | 0.98070 | 6 | convnet | five hidden layers, random patches, no order | [#22482](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22482) |
| 7 | Tree growers | 0.97982 | 8 | features+stacking | ~13,000 PLP/MFCC stats, stacked GBMs + order | [#22415](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22415) |
| 8 | sedielem | 0.97974 | 7 | k-means+RF | spherical k-means on whitened patches, plus file order | [#22382](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22382) |
| 9 | Paul Horsfall | 0.97712 | 10 | RBM+net | RBM patch features, conv + pool | [#22408](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22408) |
| 10 | megasoft | 0.97683 | 9 | unknown | not stated | no writeup |

No team linked a formal writeup on Kaggle; the seven accounts are comments (two of those teams, Nouri and Dieleman, also wrote pages elsewhere) in the forum thread [Features & classification approaches](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156). The top ten are separated by 0.007 AUC and were the same ten teams on both boards, with only three neighbouring pairs swapping places, so this was a stable board.

### 1st place, SluiceBox: a handful of whale calls as stencils

**The intuition.** If there are only a few distinct shapes of up-call, you do not need a model to learn what a call looks like: you can cut real calls out of the training data and slide them over each new clip like a stencil, asking "does this shape appear here, and how strongly?" Kridler's own words: "there aren't many unique right whale calls, so I've been able to get away with a handful of templates."

![Two ways to find an up-call: SluiceBox's contrast enhancement and template correlation, and alfnie's sweep tracking](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-5.webp)

**The mechanism**, from the post and the released code in [nmkridler/moby](https://github.com/nmkridler/moby), follows the four frames of the figure:

1. **Spectrogram.** `mlab.specgram` with a 256-sample window and 64-sample hop at 2,000 Hz: a 128 ms window, a 32 ms hop, 7.8 Hz per pitch row and 59 time columns per clip (my arithmetic from the code's parameters). Linear, no log, no mel.
2. **Contrast enhancement**, which Kridler called "the biggest gain". Clip values to the mean plus or minus 1.5 standard deviations, then subtract a local average with the centre removed. He made two versions, one "demeaned in the frequency dimension and one demeaned in the temporal dimension", and matched on both. A plain box filter did worse.
3. **Binary templates.** About 25 chips cut from training spectrograms (20 from call clips, 5 from noise clips in the code), every pixel above the chip mean plus 0.5 standard deviations set to 1, the rest 0. He added chips "as I saw which types of calls I was getting/missing."
4. **Matching.** OpenCV `matchTemplate` with normalized correlation; per template the peak value and its x and y position, on both images: 25 x 3 x 2 = 150 features. On top: centroid, width, skew and total variation of each time slice over 60 pitch rows (240 more), a few false-alarm features, and 50 from a centroid bug the code calls a "fortunate typo that has power in discrimination".

**The stencil step, run.** The released code carries no licence file, so I describe it in my own words: each chip is turned into ones and zeros at its mean plus half a standard deviation, then OpenCV slides it over the enhanced spectrogram and keeps only the best correlation and where it happened. The toy below does exactly that with one stencil and three fake clips.

![A call chip is thresholded into a binary stencil and slid over a new clip, keeping the correlation peak and its position](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-16.webp)

```python
# Illustrative toy, not SluiceBox's code: one binary stencil slid over a noisy clip.
import numpy as np

rng = np.random.default_rng(0)

def upsweep(h=12, w=30, t0=0):
    img = np.zeros((h, w))
    for k in range(8):                      # a rising line, 8 frames long
        img[9 - k, t0 + k] = 1.0
    return img

chip = upsweep()[:, :8] + 0.25 * rng.random((12, 8))     # cut from a "training" clip
stencil = (chip > chip.mean() + 0.5 * chip.std()).astype(float)

def ncc_peak(clip, tmpl):
    w = tmpl.shape[1]
    scores = []
    for x in range(clip.shape[1] - w + 1):
        a = clip[:, x:x + w] - clip[:, x:x + w].mean()
        b = tmpl - tmpl.mean()
        scores.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    x = int(np.argmax(scores))
    return scores[x], x

noise = rng.random((12, 30))
call = 0.9 * upsweep(t0=17) + rng.random((12, 30))
loud = rng.random((12, 30)); loud[:, 10:13] += 3.0           # a broadband click

print("stencil pixels on:", int(stencil.sum()))
for name, clip in [("noise only", noise), ("call at frame 17", call), ("loud click", loud)]:
    peak, x = ncc_peak(clip, stencil)
    print(f"{name:17s} peak={peak:.2f} at frame {x:2d}")
```

```console
stencil pixels on: 8
noise only        peak=0.14 at frame 16
call at frame 17  peak=0.62 at frame 17
loud click        peak=0.18 at frame 19
```

Two things to notice. Correlation is normalised, so the click, which is far louder than the call, scores no better than noise: the stencil asks about shape, not level. And the peak position comes free, which lets the trees learn that a match at the wrong pitch is a false alarm.

**Why binary.** A chip cut from a real clip carries that clip's noise floor and gain. Thresholding it throws both away and leaves a hypothesis about geometry: energy here, none there. The price is that faint harmonics vanish from the template, which is why the 5 noise chips and the per-slice statistics are there to describe what a stencil cannot.

All of that went into scikit-learn's `GradientBoostingClassifier` with 12,000 trees at learning rate 0.002, depth 8, subsample 0.5 (from `submission.py`). Audio alone reached "~0.981".

**The budget of columns.** Reading `submission.py`, the first model sees 448 columns: 150 from templates, 240 from the time slices, 50 from the lucky centroid bug, 7 high-frequency ones and 1 for order. The second sees 213, because it drops almost all of the time-slice block and keeps only its last 5 columns. Features are standardised and each split samples 30 of them. So the blend is not only two ordering windows, it is also a wide model averaged with a narrow one. The repository's `driver.py` is a smaller 2-fold, 500-tree, learning rate 0.05 development script (it does not run as published), which fits Kridler's habit of iterating cheaply and submitting expensively.

**The ordering feature.** Then came file order. Hefele had shown in a [forum post](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4078) that "the audio files are not randomly ordered", with long stretches of many or few up-calls in both train and test. Kridler's feature was "a simple sliding mean with the center removed": for each clip, the average label of its neighbours in file order, not counting itself. The [released function](https://github.com/nmkridler/moby/blob/master/ordering.py) is slightly lopsided: with a half-width of n it takes n files before and n - 1 after, divides by 2n - 1, and pads both ends of the list with zeros, so the first and last files get a value pulled toward zero. The animation and toy below use the cleaner symmetric, truncated version.

<figure class="blog-anim">
<svg viewBox="0 0 900 320" role="img" aria-label="A strip of 18 files in folder order; a window of two files on each side slides left to right, the centre file is excluded, and a readout shows the neighbours' call rate for each file" style="width:100%;height:auto;max-width:900px">
<style>
.a6-c0{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.a6-c1{fill:var(--accent,#6366f1);stroke:var(--accent,#6366f1);stroke-width:1.5}
.a6-t{font:600 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.a6-t1{fill:#fff}
.a6-s{font:13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.a6-h{font:600 15px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.a6-win{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:3}
.a6-ko{fill:var(--background,#fff);stroke:var(--text-primary,#1f2937);stroke-width:2;stroke-dasharray:5 4}
.a6-r{font:600 20px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle;opacity:0}
@keyframes a6-slide{0.000%{transform:translateX(-384px)}5.556%{transform:translateX(-336px)}11.111%{transform:translateX(-288px)}16.667%{transform:translateX(-240px)}22.222%{transform:translateX(-192px)}27.778%{transform:translateX(-144px)}33.333%{transform:translateX(-96px)}38.889%{transform:translateX(-48px)}44.444%{transform:translateX(0px)}50.000%{transform:translateX(48px)}55.556%{transform:translateX(96px)}61.111%{transform:translateX(144px)}66.667%{transform:translateX(192px)}72.222%{transform:translateX(240px)}77.778%{transform:translateX(288px)}83.333%{transform:translateX(336px)}88.889%{transform:translateX(384px)}94.444%{transform:translateX(432px)}100%{transform:translateX(432px)}}
@keyframes a6-show{0%,5.5%{opacity:1}5.56%,100%{opacity:0}}
.a6-mv{animation:a6-slide 18s steps(1,end) infinite}
.a6-r{animation:a6-show 18s linear infinite}
@media (prefers-reduced-motion:reduce){.a6-mv{animation:none}.a6-r{animation:none;opacity:0}.a6-r8{opacity:1}}
</style>
<text class="a6-h" x="18" y="34">18 files in folder order (1 = up-call, filled) →</text>
<text class="a6-h" x="18" y="62">window: 2 files on each side, truncated at the ends; dashed cell = the clip itself, excluded</text>
<rect class="a6-c0" x="18" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="40" y="158">0</text>
<text class="a6-s" x="40" y="196">0</text>
<rect class="a6-c0" x="66" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="88" y="158">0</text>
<text class="a6-s" x="88" y="196">1</text>
<rect class="a6-c0" x="114" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="136" y="158">0</text>
<text class="a6-s" x="136" y="196">2</text>
<rect class="a6-c1" x="162" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="184" y="158">1</text>
<text class="a6-s" x="184" y="196">3</text>
<rect class="a6-c0" x="210" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="232" y="158">0</text>
<text class="a6-s" x="232" y="196">4</text>
<rect class="a6-c0" x="258" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="280" y="158">0</text>
<text class="a6-s" x="280" y="196">5</text>
<rect class="a6-c1" x="306" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="328" y="158">1</text>
<text class="a6-s" x="328" y="196">6</text>
<rect class="a6-c1" x="354" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="376" y="158">1</text>
<text class="a6-s" x="376" y="196">7</text>
<rect class="a6-c0" x="402" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="424" y="158">0</text>
<text class="a6-s" x="424" y="196">8</text>
<rect class="a6-c1" x="450" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="472" y="158">1</text>
<text class="a6-s" x="472" y="196">9</text>
<rect class="a6-c1" x="498" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="520" y="158">1</text>
<text class="a6-s" x="520" y="196">10</text>
<rect class="a6-c1" x="546" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="568" y="158">1</text>
<text class="a6-s" x="568" y="196">11</text>
<rect class="a6-c0" x="594" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="616" y="158">0</text>
<text class="a6-s" x="616" y="196">12</text>
<rect class="a6-c0" x="642" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="664" y="158">0</text>
<text class="a6-s" x="664" y="196">13</text>
<rect class="a6-c0" x="690" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="712" y="158">0</text>
<text class="a6-s" x="712" y="196">14</text>
<rect class="a6-c0" x="738" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="760" y="158">0</text>
<text class="a6-s" x="760" y="196">15</text>
<rect class="a6-c1" x="786" y="130" width="44" height="44" rx="6"/>
<text class="a6-t a6-t1" x="808" y="158">1</text>
<text class="a6-s" x="808" y="196">16</text>
<rect class="a6-c0" x="834" y="130" width="44" height="44" rx="6"/>
<text class="a6-t" x="856" y="158">0</text>
<text class="a6-s" x="856" y="196">17</text>
<g class="a6-mv">
<rect class="a6-win" x="302" y="118" width="244" height="68" rx="8"/>
<rect class="a6-ko" x="399" y="125" width="50" height="54" rx="6"/>
<text class="a6-s" x="424" y="106">excluded</text>
</g>
<text class="a6-r a6-r0" x="450" y="262" style="animation-delay:-18s">clip 0: neighbours' call rate = 0/2 = 0.00</text>
<text class="a6-r a6-r1" x="450" y="262" style="animation-delay:-17s">clip 1: neighbours' call rate = 1/3 = 0.33</text>
<text class="a6-r a6-r2" x="450" y="262" style="animation-delay:-16s">clip 2: neighbours' call rate = 1/4 = 0.25</text>
<text class="a6-r a6-r3" x="450" y="262" style="animation-delay:-15s">clip 3: neighbours' call rate = 0/4 = 0.00</text>
<text class="a6-r a6-r4" x="450" y="262" style="animation-delay:-14s">clip 4: neighbours' call rate = 2/4 = 0.50</text>
<text class="a6-r a6-r5" x="450" y="262" style="animation-delay:-13s">clip 5: neighbours' call rate = 3/4 = 0.75</text>
<text class="a6-r a6-r6" x="450" y="262" style="animation-delay:-12s">clip 6: neighbours' call rate = 1/4 = 0.25</text>
<text class="a6-r a6-r7" x="450" y="262" style="animation-delay:-11s">clip 7: neighbours' call rate = 2/4 = 0.50</text>
<text class="a6-r a6-r8" x="450" y="262" style="animation-delay:-10s">clip 8: neighbours' call rate = 4/4 = 1.00</text>
<text class="a6-r a6-r9" x="450" y="262" style="animation-delay:-9s">clip 9: neighbours' call rate = 3/4 = 0.75</text>
<text class="a6-r a6-r10" x="450" y="262" style="animation-delay:-8s">clip 10: neighbours' call rate = 2/4 = 0.50</text>
<text class="a6-r a6-r11" x="450" y="262" style="animation-delay:-7s">clip 11: neighbours' call rate = 2/4 = 0.50</text>
<text class="a6-r a6-r12" x="450" y="262" style="animation-delay:-6s">clip 12: neighbours' call rate = 2/4 = 0.50</text>
<text class="a6-r a6-r13" x="450" y="262" style="animation-delay:-5s">clip 13: neighbours' call rate = 1/4 = 0.25</text>
<text class="a6-r a6-r14" x="450" y="262" style="animation-delay:-4s">clip 14: neighbours' call rate = 1/4 = 0.25</text>
<text class="a6-r a6-r15" x="450" y="262" style="animation-delay:-3s">clip 15: neighbours' call rate = 1/4 = 0.25</text>
<text class="a6-r a6-r16" x="450" y="262" style="animation-delay:-2s">clip 16: neighbours' call rate = 0/3 = 0.00</text>
<text class="a6-r a6-r17" x="450" y="262" style="animation-delay:-1s">clip 17: neighbours' call rate = 1/2 = 0.50</text>
<text class="a6-s" x="450" y="300">toy sequence: the real half-widths were 32 and 64 files</text>
</svg>
<figcaption>SluiceBox's ordering feature: the mean label of nearby files, with the file itself removed (toy sequence; the real half-widths were 32 and 64 files).</figcaption>
</figure>

For test clips, the code interpolates the training-label moving average onto the test positions over a shared time axis. Two half-widths (32 and 64 files in the code) gave "similar results, but they were a little uncorrelated", so he averaged two boosted models. The illustrative toy below computes the feature on the same made-up sequence as the animation.

```python
# Illustrative toy, not SluiceBox's code: centre-removed neighbour mean.
import numpy as np

labels = np.array([0,0,0,1,0,0, 1,1,0,1,1,1, 0,0,0,0,1,0])  # file order
def order_feature(y, n):
    out = np.empty(len(y))
    for i in range(len(y)):
        lo, hi = max(0, i - n), min(len(y), i + n + 1)
        window = np.r_[y[lo:i], y[i + 1:hi]]      # drop the clip itself
        out[i] = window.mean()
    return out

f = order_feature(labels, n=2)
for i in (0, 4, 8, 10, 14):
    print(f"clip {i:2d} label={labels[i]}  neighbours' call rate = {f[i]:.2f}")
```

```console
clip  0 label=0  neighbours' call rate = 0.00
clip  4 label=0  neighbours' call rate = 0.50
clip  8 label=0  neighbours' call rate = 1.00
clip 10 label=1  neighbours' call rate = 0.50
clip 14 label=0  neighbours' call rate = 0.25
```

Notice clip 8: a noise clip in a busy stretch gets a high value. The feature is not evidence about the clip; it is a prior about the hour it was recorded in, which is exactly what the AUC toy rewarded.

![File order: the share of up-calls among neighbouring files rises and falls in stretches, and adding it lifted both top models](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-6.webp)

| Step | What SluiceBox wrote |
|---|---|
| Observation | Standard features failed: "I didn't have much luck with the typical audio features (mfcc's, rolloff, etc.)" |
| Hypothesis | Few call shapes, so "a handful of templates" can cover them |
| Experiment | Study the misses: "looking at missed detections (low probability ~0.2 or less) and then trying to create metrics to address them" |
| Experiment | Contrast enhancement on two demeaned images beat a box filter |
| Evidence (CV) | "10-fold cross validation ... matches up pretty well to my leaderboard score"; 2 folds while developing |
| Evidence (LB) | ~25 templates + slice stats in gradient boosting: "~0.981" |
| Decision | Add file order: "a huge boost pushing it to 0.9838" |
| Decision | Average the 32 and 64 windows: "boosted the score a little more" |

Two moves are worth copying: the error-driven loop (read the calls scored below 0.2, write a feature for what they share) and cheap validation (2 folds while developing, after checking once that 10 folds tracked the leaderboard). Compute was not stated, and no ablation table exists beyond the forum numbers above. The host's [competition summary](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4472) says Cornell received documents and source from the top two and planned to try them on a 44-month continuous dataset; I found no published result of that.

**Assessment.** The gain splits cleanly. About 0.981 comes from audio: contrast enhancement, stencils and slice statistics. About 0.003 comes from the recording schedule. Against alfnie the winning margin is 0.00006, which is noise, so "SluiceBox won because of X" cannot be settled from this board; the Redux rerun in section 7 is much better evidence that the audio half was real. The stencil idea is fragile in one specific way: it assumes a small repertoire of call shapes on a similar band, which holds for the right whale up-call and fails for songbirds with many syllable types unless you scale the template count into the thousands, as beluga and Lasseck later did. What transfers without change is the loop of reading your worst misses. What should not transfer is the order feature, which would be empty on a live hydrophone deciding one clip at a time.

### 2nd place, alfnie: follow the sweep

Alfonso Nieto-Castanon finished 0.00006 AUC behind with a different picture of the call. Instead of matching stencils, he used "a formant tracking algorithm to detect a possible frequency up-sweep in the 0-400Hz range" (the host's summary says a Viterbi algorithm found "the exact trajectories"), then described the tracked sweep: "frequency trajectory and velocity, average and variability in the frequency spectrum during the estimated sweep portion ... normalized spectrum to capture possible harmonic structure." The side panel of the figure above shows the idea: find the best path through the bright pixels, then measure it. A gradient-boosted random forest classified those descriptors, followed by a fitted linear post-processing of "prediction average and prediction 'confidence' that maximized the resulting AUC."

| Step | What alfnie wrote |
|---|---|
| Observation | not stated |
| Hypothesis | An up-call is a trackable frequency up-sweep below 400 Hz |
| Experiment | Sweep descriptors into a gradient-boosted RF, then a linear AUC-maximizing post-process |
| Evidence | "Performance using only this information was around 0.976" |
| Decision | "The rest, up to 0.984, was gained by adding temporal-order information" |

Read the two evidence rows together. Ordering was worth about 0.003 to SluiceBox and about 0.008 to alfnie, so the audio-only gap between them (0.981 against 0.976) was larger than the final gap. Without file order, this contest would have had a clearer winner.

**Why it worked.** A right whale up-call is close to a single rising ridge, so a tracker that returns one path per clip compresses 59 time columns into a handful of physical quantities: where the sweep starts, how fast it climbs, how regular it is. That is far fewer inputs than 448 columns of stencil scores, and each one means something. The weakness is the same compression. A tracker always returns some best path, even through pure noise, so the classifier has to judge from the descriptors whether the path is a call, and a call buried under a second sound can be traced wrongly with no way back.

**Assessment.** As an audio model this was the weaker of the top two, 0.976 against 0.981, and it closed the gap with a larger order gain (about 0.008). I would still copy the idea for real monitoring work when you need an interpretable detector: a trajectory can be drawn on the spectrogram and argued about with a biologist, which a column of correlation peaks cannot. The linear post-processing on "confidence" is the part I would not rely on, since its form and its cross-validation were not described. No code or later paper from alfnie turned up.

### 3rd place, RBM (Charlie Tang, Navdeep Jaitly)

| Step | What RBM wrote |
|---|---|
| Observation | not stated (no writeup found) |
| Hypothesis | not stated |
| Decision | not stated |

The only description is the host's [competition summary](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4472): ranks 3 and 4 used "a deep learning approach (in particular, a convolutional network)". It also warned that "the temporal ordering of labeling ... might not be something reliable that we could use in our updated automated detection system." The host was telling everyone that the top two were partly scoring the recording schedule.

### 5th place, Jure Zbontar: a small net and two augmentations

Zbontar wrote the most reusable post of the year. His network was small: two convolutional layers with 15 and 30 maps of 7 x 7 kernels, each max-pooled 2 x 2, a 200-unit fully connected layer, ReLU everywhere ("made the learning go much faster" than tanh), dropout 0.2 on the input and 0.5 on the dense layer, one logistic output. SGD with batch 100, learning rate 0.1 decayed by 0.99 per epoch, 130 epochs, 4 to 6 hours per network on a CPU. No file order: "I shuffled the examples before training."

![Zbontar's augmentations: a random 1.7 second crop, adding a quiet no-call clip, and max over three windows at test time](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-7.webp)

The two augmentations in the figure are what made it work, and he said so: "Using 1. and 2. gave a large improvement in generalization." First, train on a random 1.7 s window of each 2 s clip, so the call lands in different places. Second, `x_new = x_orig + 0.28 * x_nocall`: add the spectrogram of a random no-call clip, because "adding it to any training example should not change its class label." That is mixing background noise into a labelled example, an early form of the background mixing that later BirdCLEF solutions rely on. At test time he scored the first, middle and last 1.7 s and took the maximum. One net scored 0.9795 public; 16 nets with different seeds, 0.98067. Scaling the spectrogram, momentum, weight decay and rmsprop "did not help much".

**Why it worked.** Both augmentations attack the same property of the data: a 2 s clip holds one short event at an arbitrary offset, against a background that varies with the deployment. Random cropping teaches that position is irrelevant; adding noise clips teaches that background is irrelevant. With a few thousand positive clips, those two invariances are worth more than extra layers.

**Assessment.** The 16-seed average added about 0.0012 on the public board (0.9795 to 0.98067), so the single net already carried the result. He gave no with and without number for the augmentations, only the sentence quoted above. This is the most transferable recipe in the whale contest: nothing in it depends on file order or on up-calls, and it is what a modern pretrained-CNN baseline still does. It lost to stencils by 0.003 partly because it refused the schedule signal.

### 6th place, Daniel Nouri: deeper net, raw patches

Nouri used a five-hidden-layer convnet in the style of Krizhevsky's CIFAR-10 nets on a 205 x 160 spectrogram, with random patches cut by a sliding window "to fight overfitting." His architecture search spread from 0.968 to 0.978; the best single net reached 0.978 and averaging three reached 0.981 (all his own figures from the forum). No file order. His [later blog post](https://danielnouri.org/notes/2014/01/10/using-deep-learning-to-listen-for-whales/) reports about 97% AUC two days into the contest and a GPU implementation running "700x faster than real-time" on one GTX 580, a year of audio in about twelve hours.

**Why it worked.** The patch trick is the same invariance Zbontar bought, and the input layer needs no hand-designed feature: a rising line is exactly the kind of local pattern a first convolutional layer learns.

**Assessment.** The spread is the warning. A range of 0.968 to 0.978 across architectures is larger than the gap between 1st and 5th place, so most of a single-net ranking here was architecture luck until averaged. The most valuable part of his work came after the contest and is described under Redux below, where the same author found out what the clips had hidden.

### 7th place, Tree growers: stack everything

Gilles Louppe and Peter Prettenhofer went wide: PLP spectra, PLP cepstra and MFCCs "at several sampling rates", each summarised by max, min, mean and variance, "roughly 13000 features", cut to "the 2000 best predictors" by random forest importance. Their best single gradient-boosting model scored "around 0.973"; an ensemble of boosters, then a stacked booster on top of all their classifiers, then file order "mostly like Nick did" gave the final 0.97982.

Their [repository](https://github.com/glouppe/whale-challenge) has no licence file, so this is a paraphrase of what the committed stacker does (that it produced the final file is my inference):

```python
# Pseudocode paraphrase of the Tree growers stacker, not their code
for width in [0.1, 0.05, 0.01, 0.005, 0.0025]:     # fraction of the file sequence
    add(label_rate(files_before(clip, width)))
    add(label_rate(files_after(clip, width)))
    add(sum_of_the_two)
inputs = base_model_scores + template_gbm_score + order_columns
final  = sum(boosted_stacker(seed).decision(inputs) for seed in range(20))
```

![Tree growers order features: the call rate before and after a clip at five window widths from 3,000 files down to 75](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-18.webp)

The stacker takes AdaBoost, a 1,000-tree random forest, extra trees, kNN, a linear SVC, a template-matching booster and averaged booster families, and it keeps two deep belief networks plus an average of 20 more, even though DBNs alone had "a hard time getting over 0.96". The stacker itself is a 1,000-tree gradient booster of depth 5 at learning rate 0.0135, summed over 20 seeds. The repository also holds a small template matcher that uses four crops of the average positive spectrogram.

**Why it worked.** Splitting order into before and after at five widths lets the model see a regime change: many calls behind and none ahead means a different thing from calls on both sides. That is a richer description of the schedule than one centred mean.

**Assessment.** A very large amount of machinery for 0.982 minus a few thousandths. The climb from 0.973 to 0.97982 mixes stacking and ordering, and they did not separate the two. I would not reproduce this; I would reproduce the order columns on any data where time order is legitimately available at prediction time.

### 8th place, Sander Dieleman (sedielem): learned patches, few days

Dieleman learned features instead of designing them: spherical k-means on whitened patches "extracted convolutionally from contrast-normalised spectrograms", max-pooled, then random forests ("seemed to work best" over SVMs and boosting). His [own page](https://sander.ai/software/) adds what the forum comment leaves out. He started late and "only had a few days"; one model trained and predicted "in about half an hour"; he random-searched on several machines; the submission was an average of about 30 models; and he also exploited the chronological ordering, which gave "another small score boost" (size not stated). So his score is not an audio-only number.

The [code](https://github.com/benanne/kaggle-whales) (no licence file, so paraphrased) runs: downsample by 2, linear-frequency spectrogram, log compression, local contrast normalisation, PCA-whitened patches, 200 k-means atoms from 100,000 patches with 20 iterations. Then each atom's response is max-pooled over frequency, and over time it is pooled five ways, the whole clip and each quarter.

![Learned patch dictionaries: k-means atoms slid over a spectrogram and max pooled over the whole clip and four time quarters](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-17.webp)

```python
# Pseudocode paraphrase of the pooling and order bias, not his code
a = responses.max(axis=frequency)                 # atoms x time
features = [a.max(time)] + [q.max(time) for q in split(a, 4)]
prior = resample(moving_average(train_labels, 110), n_test)
score = score + 0.3 * (prior - 0.5)              # whether these constants shipped: unverified
```

**Why it worked.** The atoms are tiny stencils that were never chosen by hand, and max pooling asks the same "does this appear anywhere" question SluiceBox asked. The quarter pooling keeps a coarse sense of when.

**Assessment.** The best cost to score ratio in the whale top ten on the evidence published: days, not weeks, and no domain knowledge. The ceiling was 0.980; learned 2013 features had not caught up with good hand-made ones.

### 9th place, Paul Horsfall: an RBM front end

Horsfall learned patch features with a restricted Boltzmann machine on whitened spectrograms, then applied them convolutionally with pooling, put "a couple of small fully connected layers on top", and averaged his best two nets. That is the whole published account: one forum comment, no numbers beyond the board's 0.97712 private, and I found no repository, blog or paper. It is the same family as Dieleman's with a probabilistic dictionary learner in place of k-means (the side lane of figure 17).

**Assessment.** With no ablation I cannot say what the RBM added over k-means or over random patches. Its 0.0026 deficit to Dieleman is within what ordering alone could explain, and whether Horsfall used order is not stated.

The other three slots in the whale top ten, RBM, Free Willzyx and megasoft, have no writeup, code or paper that I could find, and I do not guess their methods.

## 7. ICML 2013 Right Whale Redux (May to Jun 2013)

Redux was a five-week research contest attached to the ICML 2013 bioacoustics workshop, on new recordings from Cornell's MARU units: four days of training data, three days of test. Its rules banned the semi-supervised trick outright ("Solutions should not analyze test data prior to making predictions").

| Rank | Team | Private AUC | Public rank | Family | Key idea | Writeup |
|---|---|---|---|---|---|---|
| 1 | SluiceBox | 0.99379 | 1 | templates+GBM | same pipeline, old templates reused, two template sets blended | [#25901](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25901) |
| 2 | Swedish Chef | 0.99302 | 4 | templates+context | released SluiceBox code + time gap + two-round order feature | [writeup](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/writeups/swedish-chef-the-leakage-and-how-it-was-fixed), [#25925](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25925) |
| 3 | Daniel Nouri | 0.99189 | 3 | convnet | one dropout net, random crops, mixing | [#25944](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25944) |
| 4 to 10 | Anything, suli, Wayne Zhang, Brian Cheung, Team Name, alfnie, takivatan | 0.99187 to 0.98961 | 5 to 13 | unknown | not stated | no writeups |

### The leak that restarted the contest

![Redux leak: file sizes fall on a comb for whale files, and leak-only features scored 0.9973 before the fix and 0.59 after](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-8.webp)

In week one Hefele typed `ls -lS` and noticed that whale files came in "a very specific set of file sizes", a comb-like histogram where "some files are multiples of 148 bytes plus a constant." The timestamp in each filename leaked too: noise clips' millisecond field was almost always a multiple of 10, and "a simple test for zero as a binary feature yielded a 0.945 AUC by itself." A logistic regression on five features built from file size, milliseconds and clip order scored **0.9973** on the leaderboard "without reading the audio files." He reported it instead of using it; Cornell capped files at 2 seconds (8,088 bytes) and cut the millisecond field to one digit, after which the same leak model scored 0.59, and the contest restarted. His [writeup of it](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4865) drew 102 votes, more than any winning writeup.

My reading: the process that creates positives (a detector cutting around a call) differs from the one creating negatives, and the difference shows in the container (size, duration, timestamps, order) before the content.

### 1st place, SluiceBox again

Kridler reran the [moby2](https://github.com/nmkridler/moby2) version of his pipeline. Clips could now be shorter than 2 s, which broke his templates ("too big"), so he zero-padded to 59 time bins and computed statistics "only in the valid region" ("a hack, but didn't affect performance"). He zeroed the lowest pitch rows (below about 55 Hz by my arithmetic from the code) and put a floor at zero on the enhanced images ("helped a little"). He dropped the lucky-typo and high-frequency features. There was no ordering feature this time.

| Step | What SluiceBox wrote |
|---|---|
| Observation | "There weren't any restrictions on external data, so I even used the same chips from the previous data set as the templates" |
| Hypothesis | "trying to manually define a basis for the whale calls and then letting a classifier clean up the mess" |
| Experiment | Zero-pad short clips, notch out the low frequencies, floor the enhanced images |
| Experiment | Templates picked by hand: "I used the misclassified samples as a guide" |
| Evidence | 25 old templates alone: "0.99335 on the 70% holdout" |
| Decision | Equal blend of two boosted models, 25 templates and 47 templates; "the submission from just templatesBase.csv would have won as well" |

The evidence row is the striking one: 25 stencils cut from February's data (20 calls and 5 noise, as listed in the [template file](https://github.com/nmkridler/moby2/blob/master/templateBase.csv)) won June's contest on a different sensor (0.99335 beats the 2nd-place 0.99302). As Kridler put it, "our algorithms ... held up to new data collected with a different sensor."

**What changed in the code.** The repository's clip lists show 47,841 training clips with 5,276 positives (11.0%, my count) and 25,467 test clips. The boosters are depth 6, at least 25 samples per split and leaf, 15 features per split, 12,000 trees at learning rate 0.002. The second template list has 47 chips, 34 calls and 13 noise. The notch is implemented by setting the lowest seven pitch rows to the clip mean before demeaning, which becomes zero afterwards. As published, `driver.py` references an undefined variable and does not run unchanged, so treat the repository as a record of the method, not a reproducible build.

```python
# Pseudocode paraphrase of the moby2 enhancement, not SluiceBox's code
P = clip_to(P, mean(P) - 1.5 * std(P), mean(P) + 1.5 * std(P))
P[low_rows] = mean(P)                                  # notch
for t in time_columns:
    P[:, t] -= ring_average(P[:, t], outer, inner)     # neighbours, centre excluded
P = maximum(P, 0)                                      # keep only what stands out
```

**Assessment.** This is the strongest generalisation evidence in the post: stencils from one deployment, applied to another with more clips and variable clip length, still ranked first without any order feature. The margin over 2nd place was 0.00077, and 0.00033 for the 25-stencil model alone. The floor at zero and the notch are small and specific to this hydrophone; the reusable part is the template bank as a fixed, portable front end.

### 2nd place, Swedish Chef: context features, done legally

![Swedish Chef's context: the time gap between clips, and a second round that averages round-one predictions](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-9.webp)

Hefele started from SluiceBox's released code and added two things the audio did not contain. First, the **time gap** to the previous clip from the filename timestamps: "if there was only 0 or 1 seconds between audio clip timestamps, the probability of an upcall was cut significantly", fading out by about 4 seconds ("maybe whales just don't sing that fast!"). Second, a **two-round ordering feature**. Because the test set came from a different period, there were no nearby training labels to average, so he averaged his own first-round predictions instead and fed that back as a feature for a second round.

| Step | What Swedish Chef wrote |
|---|---|
| Observation | Short contest with public winning code: "rather than fine-tuning it, I wanted to add something new" |
| Hypothesis | Short time gaps mean fewer up-calls |
| Experiment | Average first-round predictions, not labels, as the order feature |
| Evidence | "increased by a tiny bit (~0.0005), certainly less than the 0.0030+ others gained in the last contest" |
| Evidence (failed) | Training on both contests' clips: "Performance dropped by about 0.0040 AUC" |
| Decision | Report the leak in week one and compete on the revised data |

The failed experiment is the useful one: more data from a slightly different distribution cost 0.004, more than his new features gained. The second-round feature uses test-set predictions; his post does not discuss whether that conflicts with the no-test-analysis rule, and I will not guess.

**Why it worked, as far as it did.** Both additions describe the recording process rather than the sound. A short gap means the detector that cut these clips fired twice in quick succession, which it apparently did more often on noise. The two-round average is self-training in miniature: confident first-round scores in a stretch of files raise or lower their neighbours.

**Assessment.** A gain of about 0.0005 on top of public winning code is within the noise of a leaderboard this tight, and it moved him from a public 4th to a private 2nd. His lasting contribution was the leak report, which protected the value of the whole contest. I found no repository from him; the model itself is SluiceBox's.

### 3rd place, Daniel Nouri: one net instead of three

| Step | What Nouri wrote |
|---|---|
| Hypothesis | "pretty much the same technique as for the last competition: a convolutional neural net" |
| Experiment | Dropout in one network "instead of averaging three nets", so "considerably faster to train and test" |
| Experiment | Two conv layers with max pooling, two dense layers, softmax; dropout only on the dense layers ("normal weight decay works better for conv layers") |
| Evidence | Random 100 x 100 crops of a 120 x 100 spectrogram plus "mixing of test cases as described by Jure Zbontar": "pretty important to avoid overfitting" (no numbers) |
| Decision | "The only features I used were the values of the raw spectrograms" |

Zbontar's original trick mixed in no-call *training* clips; Nouri's phrase says "test cases", and with test analysis banned I treat which one he did as unverified.

**Why it worked.** Redux had far more training clips than the first contest, which favours a model that learns its own features, and the no-test-analysis rule cost a convnet nothing, since it never needed the schedule. One net with dropout on the dense layers replaced an average of three.

**Assessment.** At 0.99189 he finished 0.0019 behind the stencil pipeline, with a model he described as much the same as before. That he matched his public rank (3rd) suggests a stable estimate. No code for either contest is public as far as I found.

**What the clips had hidden.** The [blog post](https://danielnouri.org/notes/2014/01/10/using-deep-learning-to-listen-for-whales/) reports that the Kaggle-trained model was "really lousy" on long continuous recordings from Oregon State. Every contest clip had been pre-selected by an automated detector, so the net had never heard most of the ocean. He restarted from a few hundred examples, hand-labelled the worst mistakes in a loop up to about 2,000 examples, and then found calls at a noisy Iceland site where none had been identified before (he notes the winter detections were still unverified).

![From pre-picked contest clips to continuous ocean audio: a loop of hand-labelling the worst mistakes grew a new training set to about 2,000 examples](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-19.webp)

This is the single most important external finding for this post: a 0.99 AUC on detector-selected clips says little about a detector running on raw audio. It applies to every whale number above, stencils included.

### Below the top 10: three more writeups

**Rank 13, Nico de Vos** posted full pylearn2 configs: a 40-filter mel spectrogram (120 ms windows, 60 ms overlap) into a four-layer convnet (20, 40, 60, 80 channels, ReLU, dropout keeping 80% of inputs), SGD with momentum rising from 0.5 to 0.9, 50 epochs: 0.98283 private. A second, 1D convolution over common spectral features, stacked with the 2D net in a large GBM, reached 0.98394. "My attempts at squeezing info from ordering/temporal information were unsuccessful."

**Rank 16, Ryan Kiros** used spherical k-means on whitened spectrogram patches, convolutional feature extraction with a two-level spatial pyramid, and logistic regression: "around an hour on a GPU", feature-learning hyperparameters untuned.

**Rank 17, RightLeft** trained a deep belief net (stacked RBMs, 500 logistic units per layer) on a 37 x 40 spectrogram on a laptop CPU: greedy pre-training, then dropout "for a long time", which unlike plain backprop did not overfit. Random-forest combinations, finer features and bigger models "neither improved the performance".

## 8. MLSP 2013 Bird Classification Challenge (Jun to Aug 2013)

| Rank | Team | Private AUC | Public rank | Family | Key idea | Writeup |
|---|---|---|---|---|---|---|
| 1 | beluga | 0.95611 | 3 | templates+RF | ~6,000 image-processed patterns, per-species selection | [#29159](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29159) |
| 2 | Herbal Candy | 0.95049 | 2 | codebooks+trees | segment bag-of-words, location prior, noise class | [#29017](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29017) |
| 3 | Anil Thomas | 0.94487 | 4 | features+RF | 98 features incl. strip means and location priors | [#29101](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29101) |
| 4 | Maxim Milakov | 0.94134 | 1 | convnet | fully convolutional, max over 32 windows, 50 nets | [#29092](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29092) |
| 5 | wweight | 0.94061 | 5 | unknown | not stated | no writeup |
| 6 | Windmills | 0.93764 | 7 | templates+two-stage RF | P(any bird) before P(species) | organisers' paper |
| 7 | Tap & Heikki Huttunen | 0.93759 | 6 | dictionary+trees | SPAMS patch dictionary, atom histograms | [#29009](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29009) |
| 8 | default | 0.93527 | 8 | descriptors+RF | 168 SSD features, two routed models | [#29038](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29038) |
| 9 | doubleshot | 0.93013 | 9 | analysis | the provided segmenter misses calls | [writeup](https://www.kaggle.com/competitions/mlsp-2013-birds/writeups/doubleshot-segmentation-system-performance) |
| 10 | JM_JD | 0.92544 | 10 | codebook+MIML | own segmentation, set distances | organisers' paper |

The hosts supplied unusually rich extras: spectrograms, noise-filtered spectrograms, a segmentation of each clip into call blobs, and features for every blob. Recording location was allowed; the date in the filename was not. The organisers' paper, [Briggs and co-authors (2013)](https://andrewsforest.oregonstate.edu/sites/default/files/lter/pubs/pdf/pub4849.pdf), gives the setup: 645 ten-second 16 kHz clips of 19 species from 13 sites, half for training, the test half split one third public and two thirds private, and a micro-averaged AUC. Its baseline (one random forest per species on a histogram of segments) scored 0.85576, 46th in a table of 81 rows. With only 645 clips and a third of the test set public, the public board moved: Milakov led it at 0.96008 and finished 4th, and beluga rose from 3rd to 1st.

### 1st place, beluga: Kridler's stencils, grown to 6,000

![beluga's pattern harvest: five image-processing steps cut call shapes out of single-species recordings, then each is matched only inside its own frequency band](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-10.webp)

Gabor Fodor had finished 19th in the whale contest with template matching. For birds he kept the idea and automated the template cutting. On his own linear and log spectrograms he ran the five steps in the figure, "Gaussian filter for smoothing; Local gradient; Binarize (>90%); Binary Opening & Binary Closing; Fill the holes and remove small objects", kept only recordings with a single species so every pattern had a known owner, and got "about 6000 patterns" from 81 recordings. Each pattern was matched against every recording, but "only in the frequency range of the pattern": a chirp at 4 kHz is never allowed to match rumble at 300 Hz. With the provided segment histograms and location added, a scikit-learn `RandomForestRegressor` per species learned from fewer than 100 selected features. Code: [gaborfodor/MLSP_2013](https://github.com/gaborfodor/MLSP_2013) (an Intel Core i5 2500 with 16 GB; matching took 10 to 12 hours).

| Step | What beluga wrote |
|---|---|
| Observation | Prior art: "similar approach as I did in the Whale Detection Challenge" |
| Observation | Bird clips are longer and uncentred: "This time I wanted to use more image processing at the pattern extraction" |
| Experiment | Five-step pattern extraction; "These 81 recordings gave me about 6000 patterns" |
| Experiment | Band-limited matching ("the most time consuming step it needed almost a day") |
| Experiment | "aggressive feature selection for each species (number of selected features was less than 100)" with 10 to 20 fold CV |
| Decision | "a simple average of 23 good forests", though "the gain (ensemble - best) is not really significant (~0.001)" |

He was candid: "luck was also important to win this competition." A 0.006 margin over 2nd place on a private split of a few hundred clips is not a large gap, and he moved up two places at the switch.

**The matching, in the released code.** The [repository](https://github.com/gaborfodor/MLSP_2013) is MIT licensed, so here is the core loop body from [`2a_data_preparation.py`](https://github.com/gaborfodor/MLSP_2013/blob/master/2a_data_preparation.py):

```python
if(y_min > 5):
    y_min_5 = y_min-5
else:
    y_min_5 = 0

if(y_max < 194):
    y_max_5 = y_max+5
else:
    y_max_5 = 199

spectrogram_part = mypic_rev_gauss[y_min_5:y_max_5+1,:]
result = match_template(spectrogram_part, segment)
Segment_Row.append(np.max(result))
```

Line by line: the pattern remembers its lowest and highest pitch rows; the search band is that range widened by 5 rows each way and clamped to the 200-row image; normalised correlation is computed only there; one number, the best match, becomes one feature. Time is free and pitch is nearly fixed, which is the right invariance for a bird that repeats a syllable at the same frequency at any moment.

**Settings from the code.** 512-point Hann window with a 128-sample hop (8 ms) and only the lowest 200 bins (0 to 6.25 kHz). Patterns come from one-label training clips only: Gaussian blur (sigma 3), disk gradient, 90th percentile threshold, opening, closing, hole filling, minimum object 99 pixels, run once on the linear and once on the log spectrogram. Features are both sets of matches, 100 histogram-of-segment bins and the site number.

**Selection in the loop.** The second excerpt, from [`3_train.py`](https://github.com/gaborfodor/MLSP_2013/blob/master/3_train.py), is why 6,000 features on a few hundred clips did not overfit badly:

```python
selector = SelectKBest(f_regression,NUM_FEATURES + 50 -int(spec_num_features[bird]*10))
selector.fit(X_90, y_90)
df_90_features = selector.transform(X_90)
df_10_features = selector.transform(X_10)
T_features = selector.transform(T)
rfr = RandomForestRegressor(n_estimators = N_ESTIMATORS, max_features = MAX_FEATURES, min_samples_split = MIN_SAMPLES_SPLIT,random_state = rs*100, verbose = 0)
rfr.fit(df_90_features,y_90)
```

The selector is fitted on the training part of each fold only, so the held-out tenth does not choose its own features. The number kept is 90 minus ten times the negative log of the species frequency, so rare species get fewer columns. Each species then gets a 500-tree forest that tries 4 features per split, over 15 random folds in this script, with test predictions averaged.

**Budget.** The readme reports an Intel Core i5 2500 with 16 GB of RAM, 10 to 12 hours of matching, and says these settings give about 0.954 private, slightly under the 0.95612 submitted.

**Assessment.** The gain over the baseline, about 0.10 of AUC, is mostly the template bank: the other inputs (segment histogram, site) were available to everyone, and the 23-forest average added about 0.001 by his own estimate. No ablation separates the linear from the log patterns, or selection from matching. It beat 2nd place by 0.0056 on a few hundred clips, so read the order of the top two as close to a toss. The recipe transfers to any narrowband, repetitive sound with a single-label subset to harvest from. It fails where every training clip is a mixture, because no pattern has a known owner, and its cost grows with patterns times recordings.

**What the arithmetic says about cost.** About 6,000 patterns against 645 recordings is roughly 3.9 million match operations. At the readme's 10 to 12 hours that is about 90 to 110 matches per second on a 2011-era quad core, each confined to a narrow pitch band. Matching the full 200 rows instead would multiply the work several times over and, worse, would add false matches from other pitches, so the band limit pays twice. The harvest uses labels only to decide which clips may donate a pattern (exactly one species), which is why the features can be computed once for training and test clips and then reused by all 19 forests.

**What is missing.** The repository includes plots of the most important features per species, but neither it nor the forum reports a comparison of template features against segment histograms alone on the same folds. The claim that matching carried the win rests on the gap to the baseline, on the organisers' list of useful ingredients and on the later success of the same method, not on a controlled removal. His 1st-place conference paper is paywalled and I did not read it, so it may contain more than I report here.

### 2nd place, Herbal Candy: location first, then noise

Herbal Candy's early submissions used no model at all: species frequencies per recording location, then a postprocessing that zeroed every species in clips their noise feature flagged (scores in the log below). The final model segmented each clip, extracted "MFCC-like features" per segment (masking out the segment first "gave us a performance boost"), and encoded the clip as a bag of words over two k-means codebooks, counting occurrences and distances. The final vector was 171 numbers: 100 and 50 codebook bins, 19 location priors, 2 noise features. Extremely Randomized Trees, cross-validated for micro-AUC, with a separate noise class.

| Step | What Herbal Candy wrote |
|---|---|
| Observation | Location alone gave "around 0.86+" public, "no machine learning" |
| Hypothesis | Pure-noise clips can be detected and zeroed |
| Evidence | Noise zeroing: 0.88974 public, 0.90834 private, still no ML |
| Experiment | SVMs "at least 5 to 10% lower accuracy compared to ET" |
| Decision | 171-dim codebook + location + noise vector into Extra Trees; location added "at least 1 to 2 percent" |

![Herbal Candy's ladder: location priors about 0.86, noise zeroing 0.908 private with no model, final model 0.950](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-23.webp)

The organisers' paper fills in the segmentation: pre-emphasis, bandpass and median filtering, a 16-band spectrogram, an energy threshold, then the mask scaled back to full resolution. Each segment was described by frequency limits, duration, area, shape measures, cepstral features and spectral statistics, and noise was detected from the entropy of, and correlation with, an average noise frame. A [university news item](https://csl.illinois.edu/news-and-media/researchers-take-second-place-signal-processing-competition) credits two Advanced Digital Sciences Center engineers (Hong Wei Ng and Thi Ngoc Tho Nguyen), who named faint-segment detection and turning the multi-instance problem into a single-instance multi-label one as the key factors. Their second-place paper is paywalled and I did not read it; no code is public and forest settings are not published.

**Assessment.** The striking number is 0.90834 private with no classifier, above the organisers' 0.85576 baseline. It says two facts carried much of this metric: which species live at a site, and which clips contain nothing. A micro-average pools all clip and species pairs, so zeroing a noise clip removes 19 potential false positives at once. That trick is metric-specific, but the order of work (priors, then abstention, then a model) is good practice anywhere.

### 3rd place, Anil Thomas: when the provided segmenter fails, measure strips

![The provided segmenter found nothing in 39 labelled clips, and location alone scored about 0.84](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-11.webp)

Anil Thomas first tried a convnet on segments stacked side by side (two conv layers of 70 and 30 maps, 15 x 15 filters, a 1,000-unit tanh layer, 19 sigmoid outputs). His final model was a random forest on 98 features: two k-means codebooks of 50 and 10 clusters over the provided segment features (60), a count the forum calls the segment count (1), the mean of above-threshold pixels in 16 horizontal strips of the spectrogram (16), location (1), six hand-drawn location clusters (1), and species-at-location priors (19). Code: [anlthms/mlsp-2013](https://github.com/anlthms/mlsp-2013).

| Step | What Anil Thomas wrote |
|---|---|
| Observation | File names and labels alone: "0.84ish" |
| Experiment | Convnet on stacked segments: "plateaued out at around 0.87" |
| Observation | "many clips where the segmentation algorithm utterly failed to detect bird calls" |
| Decision | Drop the convnet; provided features plus strip means, location and priors in a random forest |
| Evidence | Under a minute against over an hour; final CV not stated |

The strip means are the clever piece: a crude, segmentation-free summary of where in pitch the energy sits, so a clip with no segments still gets a signal. The left half of the figure shows why it mattered. David Thaler (**doubleshot, rank 9**) cross-tabulated the provided segmentation against the labels and found 39 labelled clips with no segments at all; among one-label clips 31 of 82 (38%) had none, among two-label clips 7 of 50 (14%), "about 0.38^2", suggesting the segmenter drops "up to 38% of the calls." His hypothesis, untested: when the features are a zero vector the model can only fall back on the prior and the location, "that may be why we all got that the location was so important."

**In the released code.** The [repository](https://github.com/anlthms/mlsp-2013) is MIT licensed. The strip feature, from [`birds.py`](https://github.com/anlthms/mlsp-2013/blob/master/birds.py):

```python
def getstats(imgdat, recid):
    nstrips = 16 
    thresh = 35 
    stats = np.zeros(nstrips)
    striplen = len(imgdat) / nstrips 
    for i in range(nstrips): 
        start = i * striplen
        end = start + striplen 
        imgstrip = imgdat[start:end].copy()
        imgstrip = imgstrip[imgstrip > thresh]
        if len(imgstrip) != 0:
            stats[i] = np.mean(imgstrip)

    return stats 
```

Each of 16 horizontal slices of the noise-filtered spectrogram keeps only pixels above 35 and reports their mean, or zero. Two details differ from the forum description. The count feature is computed as the number of non-zero bins in the two codebook histograms, not the number of segments. And the column order in code puts the 16 strips first, so the published importance ranking, which opens with indices 10, 76, 9, 8, 6, 15, 7, is dominated by strips, with the count at 76 second (my reading of the code, not rerun). The forest is 500 trees with the entropy criterion; the codebooks use k-means++ with 50 restarts.

**Assessment.** A feature that takes under a minute carried a 3rd place because it does not depend on the segmenter. His convnet plateaued at 0.87 on the segmenter's output, which tests the input more than the network. Strip means are crude (rain and a bird in the same band look alike), and no ablation gives their AUC contribution.

### Rank 4, Maxim Milakov: a convnet that handles weak labels the modern way

![Weak labels two ways: Milakov's max over 32 windows versus les bricoleurs' mean over half-second windows](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-12.webp)

Milakov's network, built in his own nnForge library, is the most modern design in this post. Unfiltered 10 s spectrograms, subsampled to 623 x 128, went through a local contrast layer, four blocks of 5 x 5 convolution, ReLU and 2 x 2 max pooling (16, 32, 64, 128 maps), and a final 4 x 4 convolution to 19 maps. Each output position sees about 2 s of audio, so the net produces 32 overlapping window scores per species, and a final max layer says "the probability of the bird singing in 10 seconds interval is the max probability of its singing in 32 overlapping intervals." That is the top lane of the figure, and it is the sound-event-detection head that Cornell Birdcall winners rebuilt seven years later. Training: SDLM for 200 epochs, 10% dropout on the last two conv inputs, random time shifts up to 8 positions, 50 seeds, 5 shifted test passes each. Unfiltered spectrograms beat filtered by "0.03 ... for Public set and 0.01 for Private". He forgot location existed, and since his 10% holdout "doesn't predict public score", he tuned on the public board and lost 0.019 at the switch.

His library, [nnForge](https://github.com/milakov/nnForge), is public under Apache 2.0, but I found no MLSP competition code in it; the organisers' paper confirms he did not use location.

**Why it worked.** The max layer matches the label: a clip is positive if the species sings at any moment, so only the best window should receive the gradient. Training end to end also avoids the provided segmenter altogether.

**Assessment.** 0.94134 private from pixels alone, with no location, is arguably the best audio model in the MLSP field, and adding a site prior would likely have helped (untested). Its weakness was selection, not modelling.

### Ranks 6 and 10: Windmills and JM_JD, known from the organisers' paper

Neither team posted a writeup I could find, but the organisers' paper describes both. **Windmills** (Callender, Hurlburt, Larrey; 0.93764) used template matching plus the baseline histogram of segments, one forest per species, and a two-stage classifier: first the probability that any bird is present, then the probability of each species given some bird. **JM_JD** (Marzat, Defretin; 0.92544) built their own segmentation (the baseline threshold tuned by cross-validation, Canny edges, outlines under 20 pixels dropped), described each clip by its average Hausdorff distance to clusters of segments, added location and an approximate distance to the stream, and classified with ML-RBF, a multi-label radial basis network.

![Three MLSP designs: a two-stage any-bird gate, set distances to segment clusters, and two routed models](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-24.webp)

The two-stage rule multiplies two probabilities: with an illustrative P(any bird) of 0.1, a species the second stage likes at 0.4 is pushed down to 0.04, while in a clearly occupied clip (0.9) it stays at 0.36. That is Herbal Candy's noise zeroing made soft.

**Assessment.** The gate is the better design of the two ideas: it is cheap, soft and helps a pooled metric for the same reason as noise zeroing. Set distances keep more information than a histogram of nearest atoms, but with no ablation in the paper I cannot say it paid. Code for neither team is public as far as I found.

### Rank 7: Tap and Heikki Huttunen, a huge dictionary

Their strongest model learned a dictionary of "130000 patches of size 50 x 20" with SPAMS ("about 10 times faster" than k-means), encoded each clip as a histogram of which atoms matched, and classified with Extra Trees ("maybe half a percent better than Random Forest"). The organisers' paper shows the submission was wider than the forum suggests: an average over Extra Trees, L1-regularised logistic regression and k-NN, also using MFCCs, local binary patterns and the frequency of maximum amplitude. The author list there is Huttunen, Ruusuvuori, Manninen, Diment and Virtanen. Figure 17 pictures the dictionary step.

Class-wise dictionaries looked better in their CV and worse on the leaderboard; they suspected their CV construction, which is plausible when atoms are learned from the clips later used for validation.

**Assessment.** 0.93759 from six averaged models is respectable, but 130,000 atoms against 322 training clips is a very large representation for very little data, and the trees can only use what co-occurs with a label. The team reported no ablation separating dictionary features from the others. For small bioacoustic data I would take the model average and leave the giant dictionary.

A histogram of atom matches is also a different summary from a best-match score. It counts how often each shape occurs across the clip, so a species that repeats a syllable ten times looks different from one heard once, while a single faint call barely moves any bin. Template maximum, the choice of the winner, is the opposite: one good occurrence is enough. For a presence or absence label the maximum matches the question better, which is my explanation, untested by either team, for why the smaller hand-harvested bank beat the far larger learned one.

### Rank 8: default, 168 descriptors and two routes

Grigorios Tsoumakas used binary relevance (one forest per species) in Weka and Mulan on 168 statistical spectrum descriptors from `rp_extract` (7 statistics over 24 Bark bands), plus location, segment histograms and six rectangle-shape statistics, with two models routed by whether a test clip had any segments (the bottom panel of figure 24). The descriptors "boosted performance significantly"; merging locations 17 and 18 helped, one-hot location did not.

The lesson he drew is sharp: his best 10-fold CV model (140 chi-squared-selected features) would have scored 0.94042, two places higher, but the public board disagreed and "I should have trusted the 10-fold CV results."

**Why it worked.** Bark-band statistics summarise the whole clip without needing segments, the same insurance Anil Thomas bought with strips. Routing admits that a zero segment vector and a real one are different inputs.

**Assessment.** A cheap, off-the-shelf solution 0.08 above baseline. The routing gain was not reported on its own. A [group page](http://mlkd.csd.auth.gr/awards.html) records the 8th place; I found no separate paper or code.

Seen as a recipe, this is the cheapest serious entry in the MLSP top ten: standard descriptors, an off-the-shelf multi-label library and no custom signal processing. It is a useful control for the rest of the field. Whatever a team built on top has to beat 0.93527 to justify its complexity, and only seven did.

### Rank 9: doubleshot, the diagnosis

David Thaler's contribution is the audit of the segmenter shown in figure 11 rather than a model description: 39 labelled clips had no segments. His scored method is not described in the organisers' paper, and I found no code.

**Assessment.** The most useful kind of writeup a 9th place can produce. It explains why location looked so strong to everyone, and it is an argument for checking every upstream component a host hands you. The 38% miss estimate is a rough independence calculation on 31 of 82 one-label clips, not a measurement of recall. Rank 5, wweight (0.94061), left no description anywhere I looked.

### What the organisers concluded

| Rank | Team | Private micro-AUC |
|---|---|---|
| 1 | beluga | 0.95612 |
| 2 | Herbal Candy | 0.95050 |
| 3 | Anil Thomas | 0.94488 |
| 4 | Milakov | 0.94135 |
| 5 | wweight | 0.94061 |
| 6 | Windmills | 0.93764 |
| 7 | Huttunen team | 0.93759 |
| 8 | default | 0.93527 |
| 9 | doubleshot | 0.93014 |
| 10 | JM_JD | 0.92544 |
| 46 | organisers' baseline | 0.85576 |

Their paper names the most useful ingredients as the baseline segment histogram, template matching, segmentation-free signal descriptors and location, and notes that CNNs gave "excellent results without extensive feature engineering". This is a list of what strong entries shared, not a controlled ablation.

## 9. NIPS4B 2013 bird song challenge (Oct to Nov 2013)

| Rank | Team | Private AUC | Public rank | Family | Key idea | Writeup |
|---|---|---|---|---|---|---|
| 1 | Mario (Lasseck) | 0.91751 | 3 | templates+trees | median clipping, 9,198 segment templates | proceedings ch. 7.2 |
| 2 | les bricoleurs | 0.91577 | 1 | windows+RF | labels copied to half-second windows, mean pooling | [Reflections](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections) |
| 3 | Rafael (Potamitis) | 0.91251 | 2 | features+RF | band stats, ROI codebooks, gated correlation | [topic 6383](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383) |
| 4 | DB2 | 0.89624 | 6 | blend | GBM, RF, glmnet linear blend | proceedings ch. 7.6 |
| 5 | Maxim Milakov | 0.89568 | 10 | convnet | 50 CNNs, time and pitch shifts | topic 6383 |
| 6 | ELM@KE | 0.89525 | 4 | autoencoder+SVM/trees | DAE on MFCC patches, ranking merge | proceedings ch. 7.4 |
| 7 | KazAnova | 0.89411 | 7 | MFCC stats+trees | labels reshaped to multiclass, stacking | comment, topic 6383 |
| 8 | ABIA | 0.89374 | 5 | autoencoder+NN | DAE features, one hidden layer | proceedings ch. 7.4 |
| 9 | beluga | 0.89319 | 11 | templates | his MLSP matching, reused | comment, topic 6383 |
| 10 | Luca Massaron | 0.89040 | 8 | linear+GBM | Vowpal Wabbit on MFCC windows | proceedings ch. 7.5 |

Several teams wrote working notes for chapter 7 of the [NIPS4B 2013 proceedings](https://cian.lis-lab.fr/pub/NIPS4B2013_book.pdf): 32 teams entered, the chapter holds six notes, one of them by the organisers, and among the top ten they cover ranks 1, 4, 6, 8 and 10. The organisers' [leakage ruling](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6364) banned clip duration and filename as features, allowed background noise, and threatened to disqualify any top-5 code whose AUC differed from its leaderboard score. Milakov measured duration at "about 0.01 on public" and marked submissions without it.

### 1st place, Mario Lasseck: segment with medians, match every segment

**Front end.** Resample to 22,050 Hz, STFT with a 512-sample Hann window at 75% overlap, normalise to a maximum of 1, keep 228 pitch rows (about 170 to 10,000 Hz).

**Segmentation by median clipping**, the step he said "has a big influence on classification results": a pixel becomes 1 "if it is above 3 times the median of its corresponding row (frequency band) AND 3 times the median of its corresponding column (time frame)". A row median removes constant noise at that pitch (wind, a stream); a column median removes broadband bursts at that moment (rain drops, clicks). Only pixels loud for their pitch *and* for their moment survive. Closing, dilation and a median filter then join pixels into blobs.

![Median clipping worked on a 6 by 8 grid: the bird note survives, the wind-rumble row does not](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-13.webp)

```python
# Illustrative toy, not Lasseck's code: median clipping on a 6 x 8 patch.
import numpy as np

S = np.array([
    [1, 1, 1, 2, 1, 1, 1, 1],   # high band: faint hiss
    [1, 1, 9, 1, 1, 1, 2, 1],   # top of a short bird note
    [1, 2, 1, 9, 8, 1, 1, 1],   # the note sweeps down
    [2, 1, 1, 1, 2, 1, 1, 2],
    [6, 7, 6, 6, 7, 6, 6, 7],   # low band: loud wind rumble everywhere
    [2, 2, 1, 2, 1, 2, 2, 1],
], dtype=float)

row_med = np.median(S, axis=1, keepdims=True)
col_med = np.median(S, axis=0, keepdims=True)
mask = (S > 3 * row_med) & (S > 3 * col_med)

print("row medians:", row_med.ravel())
print("col medians:", col_med.ravel())
print(mask.astype(int))
```

```console
row medians: [1. 1. 1. 1. 6. 2.]
col medians: [1.5 1.5 1.  2.  1.5 1.  1.5 1. ]
[[0 0 0 0 0 0 0 0]
 [0 0 1 0 0 0 0 0]
 [0 0 0 1 1 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]]
```

The rumble row is loud (7) but only as loud as its own median (6), so it vanishes; the three note pixels survive.

**Features and model.** This produced 9,198 training segments and 16,726 test segments. Each training segment became a template, matched Fodor-style (Gaussian blur of 1.5 on both images, search only within the segment's own pitch range plus 4 pixels, OpenCV for speed), giving 9,198 "segment probability" features per file. On top: 81 file and segment statistics (min, max, mean, std of the spectrogram and of 16 pitch bands; segment count, sizes and positions). The decisive trick: for each of the 87 classes, keep only the template features whose segments came from training files of that class. One `ExtraTreesRegressor` per class (trees = twice the feature count, at most 500; 4 features per split; min 3 samples to split), 12-fold CV, and the 12 fold models' test predictions averaged after dropping the highest and lowest.

| Step | What Lasseck wrote |
|---|---|
| Observation | "The method of segmentation has a big influence on classification results" |
| Experiment | Median clipping, "surprisingly simple", gave the best leaderboard score of those tested |
| Hypothesis | Reuse "a variation of Fodor's method" from MLSP |
| Experiment | Per-class restriction to that class's own segments "produces much better classification results" |
| Evidence | Segment probabilities alone: 91.6% private AUC; file and segment statistics alone: around 84% |
| Decision | Extra Trees per class, 12-fold models averaged after removing the extremes |

The evidence row says nearly all of the score came from template matching (91.6 of the final 91.75).

| Feature set | Private AUC (his figures) |
|---|---|
| File and segment statistics only (81 features) | around 84% |
| Segment probabilities only | 91.6% |
| Both (submitted) | 91.7% |

![Lasseck ablation: statistics alone about 84 percent, template probabilities alone 91.6, both 91.7, with each class using its own slice of 9,198 templates](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-20.webp)

**What a note's table adds.** His per-class table shows how uneven the restriction is: the number of selected template features runs from 22 (class 86, which had 8 training files) to 609 (class 44), with 206 to 500 trees. The per-class AUCs printed there come from a 3-fold check on a third of the training data and are not comparable with the leaderboard. He credits Fodor's published code as the starting point.

**Why the per-class restriction matters.** With 9,198 columns and only 687 recordings, a forest free to choose among all templates will find spurious ones that correlate with a species by co-occurrence, for instance a second bird that shares a habitat. Limiting each class to segments cut from its own training files imposes the prior that a species should be detected by its own shapes. It is feature selection by provenance, fitted on labels only, and needs no extra folds.

**What changed afterwards.** His [LifeCLEF 2014 working note](https://ceur-ws.org/Vol-1180/CLEF2014wn-Life-Lasseck2014.pdf) reuses the segmentation on 501 species and 492,753 segments. It makes matching cheaper (8-bit images, 50% overlap) and replaces provenance alone with recursive feature elimination down to 150 to 400 features per class, with forests of 300 to 500 trees. That is a different dataset, so it shows what did not scale, not a better score here. His NIPS4B source was listed on a sound-archive site that did not load for me, so I have not read his code.

**Assessment.** The mechanism carries 91.6 of 91.7, so the 81 statistics are close to decoration. The win over les bricoleurs was 0.0017, after the public board had him 3rd; the two designs are near equals on this data. The method is strong when recordings are clean enough for median clipping to cut single syllables, and costly: every new species adds templates and every test file must be matched against all of them. It transfers to small-data monitoring of a fixed species list. It does not transfer to thousands of species or live use.

### 2nd place, les bricoleurs: copy the label to every window

![The les bricoleurs ladder: private AUC climbing from 0.64 to 0.915 in measured steps, with one flat step](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-14.webp)

Their "Reflections" post, every score on the private board, is the clearest experiment log of the year. The recipe their post spells out (which it labels the shorter model, about 0.895): custom MFCCs (cut below 500 Hz, a 1,500 Hz corner frequency, 14 of 21 coefficients), half-second windows overlapping by 80%, each window summarised by three PCA components per MFCC row (14 x 3), **every window given the whole clip's labels**, a random forest with 87 outputs, and the **mean** of window probabilities as the clip score (the bottom lane of figure 12). Code: [mattwescott/bird-recognition](https://github.com/mattwescott/bird-recognition).

| Step | What les bricoleurs wrote |
|---|---|
| Observation | Empirical priors: "an AUC of 0.64" |
| Experiment | Copy of Dufour's paper: 0.87; 87 yes/no RF outputs: 0.893 |
| Evidence | Custom MFCC: public +0.005, CV +0.005, "did not change the private score" |
| Evidence (failed) | "Quandorff" multi-instance features did "not outperform the simpler solution of distributing the labels to each window" |
| Experiment | Window-mean MFCCs 0.905; shorter windows and mean instead of max 0.91; 25 to 250 trees 0.915 |
| Decision | Short overlapping windows, copied labels, 87-output RF, mean pooling |

Copying a clip label to every window is deliberately wrong (most windows contain no call), and they knew it. My reading of why it still won: a forest averaged over thousands of windows tolerates that noise better than a clever multi-instance method tolerates too little data. They also skipped a neighbour-smoothing trick worth "0.002" because it looked like leakage.

**The released code differs.** The [repository](https://github.com/mattwescott/bird-recognition) (no licence file, so paraphrased) builds its submission like this:

```python
# Pseudocode paraphrase of create_submission.py, not their code
mfcc = custom_mfcc(frame=256/44100 s, step=1/3 frame, keep=14 of 21, low_cut=500 Hz)
windows = slide(mfcc, length=149 frames, overlap=0.9)    # about 0.29 s each, by my arithmetic
x = pca(3 components per coefficient, fitted on train and test windows)
y = repeat(clip_labels, len(windows))                    # every window gets every label
preds = [forest(100 trees, min_leaf=2, seed=s).mean_over_windows() for s in range(40, 56)]
score = mean(p / p.mean() for p in preds)                # 16 seeds, rescaled then averaged
```

So the code that produces the submission file uses 100 trees and a 16-seed blend where the narrative mentions 250 trees, and its window is nearer 0.29 s than half a second. They say in the forum that the code reproduces their score within 0.0005. The readme gives the budget: about 4 hours on an Amazon M3.2XLarge (8 vCPU, 26 GB). Other details from the post: 10-fold CV of 0.943 with a spread of 0.010, and clip length alone scoring 0.6 AUC against 0.65 for priors.

**Assessment.** The best-documented entry of the year and the highest public score (0.92251). The big steps were structural: 87 separate outputs, window-level training and mean pooling. Custom MFCCs did not move the private score, and the PCA fit on test audio is transductive, which this contest allowed and a deployed system could not copy.

### 3rd place, Rafael (Ilyas Potamitis): three cheap views and a gate

Potamitis treated the spectrogram as a picture: enhance regions of interest with morphology, then stack three feature sources into binary-relevance random forests (selector forest of 80 trees, then one-vs-rest forests of 250 trees, entropy, min split 4, min leaf 3). Source 1: 16 horizontal bands with mean, std, median, kurtosis and 90th percentile (80 features). Source 2: region measurements coded by k-means codebooks of 75, 25 and 15 centres. Source 3: beluga-style cross-correlation, but only computed "if a ROI of training set fits a ROI of test set in terms of frequency range and duration", so most of the 687 x 33,000 matrix was set to zero without computing it.

| Step | What Potamitis wrote |
|---|---|
| Experiment | Source 1 alone: "about 86.5 on both leaderboards" |
| Experiment | Add source 2: "about 88%"; HOGs "did not work" |
| Hypothesis | Full cross-correlation is "a bit more accurate" but "takes too much time", so gate it by pitch and duration |
| Evidence | Averaging 10 seeds: "from 90.6 to 91.6 in the public ldb" |
| Decision | Set the 15 lowest probabilities per recording to a very small constant |

Potamitis later published the method in [PLOS ONE (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4020809), with the ablation the forum lacks. S1 is the band statistics, S2 the region histograms and S3 the cross-correlation:

| Features | Public AUC | Private AUC |
|---|---|---|
| S1 global statistics | 0.87836 | 0.86368 |
| S2 region histogram | 0.87648 | 0.87424 |
| S1 + S2 | 0.87422 | 0.86843 |
| S3 cross-correlation | 0.90776 | 0.91310 |
| All three | 0.91202 | 0.91689 |

![Potamitis ablation: cross-correlation alone 0.913 private, far above the statistics and region histograms](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-21.webp)

Read it closely. Template correlation alone is within 0.0038 of the full model, and adding the global statistics to the region histogram made things worse (0.86843 against 0.87424). The paper's 0.91689 is a later run; its footnote gives 0.91252 for the contest entry. It also disagrees with his forum comment on details (codebooks of 25, 15 and 70 clusters rather than 75, 25 and 15; a stacked matrix of 687 x 16,988 reduced to 5,669 columns by an 80-tree selector, rather than 687 x 33,000), and I flag that rather than pick one. It kept 44.1 kHz audio. On an i7 at 3.4 GHz the first two feature sets took 13 minutes, the correlation almost a day.

**Assessment.** A third independent confirmation, after Lasseck and beluga, that matching shapes was what carried these bird contests. The gate is good engineering: it skips work that physics says cannot match.

### Rank 4: DB2, a three-model blend

Chen, Zhao and Li computed 17 x 6 statistics over 300-frame windows (80% overlap) of the provided MFCCs, after Dufour's silence removal, fitted three models in R and blended them linearly with weights chosen by 10-fold CV on average precision. Their note's scores (public / private, in percent): gradient boosting 88.762 / 88.732, random forest with 500 trees 88.850 / 88.239, elastic-net logistic regression 86.079 / 86.332, blend 89.740 / 89.624. Species 38, 57 and 80 were easy (above 98%), species 20, 66, 78 and 85 hard. Classifier chains, which feed one species' prediction into the next, were tried and failed.

**Why it worked.** The linear model is clearly the weakest, yet its errors have a different shape from those of trees, so a fitted blend gains 0.009 over the best single member.

![Two blends: DB2's three models reach 0.896, Massaron's two models at 0.871 reach 0.890 together](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-26.webp)

**Assessment.** Sound, ordinary tabular practice that placed above several learned-feature systems. It shows the level reachable from the host's features without touching audio. No code is public.

The blend weights were fitted on out-of-fold predictions against average precision, while the leaderboard scored AUC. The two measures rank errors differently, so the weights were not tuned exactly for the target, and I did not record the fitted values. I would still keep the linear member on the evidence of this table, but verify it on the contest metric. The hard and easy species lists are the other useful output: they point to where more data or a better front end would matter, and no other team in the top ten published that per-class view except Lasseck.

### Rank 5: Maxim Milakov, the convnet again

Milakov brought his MLSP setup: 280-bin spectrograms subsampled to 786 x 140, short clips tiled to fill, 150 epochs of SDLM, 10% dropout on the last three trainable layers, 50 nets and 3 shifted test passes each. He later wrote that a submission-selection bug meant he should have swapped places with DB2.

He attached [the C++ source](https://storage.googleapis.com/kaggle-forum-message-attachments/9918/nips13_birds.zip) (Apache 2.0) to the thread. It shows preprocessing the post does not: in each image, every value below the median is set to black before the network sees it.

```cpp
std::vector<float> all_elems(im.rows * im.cols);
std::copy(im.begin(), im.end(), all_elems.begin());
std::sort(all_elems.begin(), all_elems.end());

float min_val = all_elems[static_cast<unsigned int>(static_cast<float>(all_elems.size()) * black_noise_ratio)];
float max_val = *std::max_element(im.begin(), im.end());
float addition = -min_val;
```

With `black_noise_ratio` at 0.5 this is a per-image noise floor, a gentle cousin of median clipping. The code also cycles short clips out to 220,672 samples, takes a dB spectrogram, downsamples by two, subtracts local contrast over 13 x 13 and uses maps of 16, 32, 64, 128, 128 and 87. A sound-mixing augmentation exists but is switched off. I cannot verify that the archive equals the scored run.

**Assessment.** Finishing 0.0006 behind DB2 with a net trained on 687 clips is a good result for 2013. Clip duration was worth about 0.01 to him and he excluded it after the ruling, which is the right call and costs rank.

### Ranks 6 and 8: ELM@KE and ABIA, features without labels

Mencia, Nam and Lee shared a [working note](https://ke-tud.github.io/publications/papers/lozanam2013nips4b.pdf). Both entries sampled 100,000 patches of 17 x 80 MFCC values from train and from test, trained a denoising autoencoder (noise sigma 0.2, ReLU encoder, sigmoid decoder), convolved its detectors over each clip and summed over time. ELM@KE merged rankings from pairwise SVMs and 50,000 random decision trees; ABIA trained one 1,000-unit ReLU layer with AdaGrad and dropout for 300,000 updates.

| Model | CV | Public | Private | Training time (s) |
|---|---|---|---|---|
| SVM, small features (g = 0.5) | 0.93883 | 0.89202 | 0.88967 | 60 |
| SVM, small features (g = 1) | 0.93915 | 0.89130 | 0.88996 | 61 |
| Random decision trees | 0.93718 | 0.89129 | 0.88195 | 13,444 |
| Neural net (ABIA) | 0.92595 | 0.89650 | 0.89374 | 5,585 (GPU) |
| SVM + trees (ELM@KE) | not given | 0.90104 | 0.89525 | not given |
| All three, after the contest | not given | 0.90331 | 0.89824 | not given |

![ELM@KE and ABIA ablation: single models near 0.89, the merged rankings higher, all three 0.898](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-22.webp)

SVMs on raw MFCCs reached only 0.8994 in CV, against about 0.939 on the learned features, so the autoencoder is what paid. The SVM trained in a minute and beat 13,444 seconds of random trees. Merging all three would have ranked 4th on both boards. Time-delay networks had managed only 0.86, and max pooling "get stuck", so they used stochastic pooling. Their CV sat far above the test scores; they counted clips with no labels as AUC 1, which explains about 0.01 of it, and put the rest down to overfitting or a difference in how AUC was computed.

**Assessment.** A real ablation with an honest post-contest correction. The learned features are the transferable part. Sampling patches from test audio is transductive, allowed here and not in deployment. No code for the autoencoder is public.

### Rank 7: KazAnova, reshape the labels

KazAnova's full account is a single forum comment. It uses only the provided MFCCs, 64 features per file (mean, absolute mean, standard deviation and absolute standard deviation per coefficient). 87 binary random forests gave 0.860. Reshaping to a multiclass problem, with a file duplicated once per species it contains, and using extremely randomized trees gave about 0.888. A third stage asked "is bird x in song y" with per-bird model weights; the claimed uplift is written as 0.06, which I read as 0.006 (my inference). He also tried neural nets, SVMs, logistic regression, k-NN and naive Bayes.

![A clip with several species becomes several rows with one label each, so one multiclass forest can share splits across species](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-25.webp)

**Why it worked.** 87 separate forests each see a handful of positives and learn almost nothing for rare birds. One multiclass forest shares its splits across species, so a rare class borrows structure from common ones.

**Assessment.** A large jump (about 0.028) for a change of target encoding, with no new features. The split of those scores is not stated. Note that les bricoleurs saw the opposite ordering problem solved differently, one 87-output forest; both are ways of sharing trees.

Two cautions when copying it. Duplicating a multi-label file creates rows with identical inputs and different targets, so the training accuracy of the multiclass forest can never reach 100%, and its probabilities across species are pushed to sum to one even for a clip holding four birds. That hurts calibration between clips more than ranking within one species, and a per-species AUC is forgiving of it only partly. Binary relevance avoids the problem at the price of starving rare classes, which is the trade KazAnova's two numbers measure.

### Rank 9: beluga, the MLSP method reused

Fodor's whole account: "I used the exact same template matching method as in the MLSP 2013 challange." Its code is the MLSP repository described in section 8; no NIPS4B-specific version or settings are published.

**Assessment.** The same idea that won MLSP placed 9th here, while Lasseck, starting from Fodor's code, won. The differences Lasseck documents are median clipping as the segmenter and restriction of templates by class. Without an ablation from beluga on this data I cannot say which made the difference, and 0.02 of AUC separates a lot of places.

### Rank 10: Luca Massaron, two weak models

Massaron used only the provided MFCCs: 20-frame sliding windows (340 inputs), 87 Vowpal Wabbit logistic and 87 hinge models with class weights, averaged, smoothed over 200 rows and reduced by max per file (0.87791 public, 0.87120 private). A separate gradient-boosting model (30 trees, depth 10, trained on every positive row and a 5% sample per file) scored 0.87779 / 0.87143. The harmonic mean of the two scored 0.89575 / 0.89041.

**Why it worked.** He puts it down to mixing a low-variance linear learner with a low-bias tree learner. The harmonic mean is strict: a species scores high only if both agree.

**Assessment.** The cleanest ensemble gain in the post, 0.019 from two equal members, more than DB2 got from three. It needed almost no compute. No code is public.

The smoothing step deserves a note. Each 20-frame window gets its own noisy linear score, so averaging over 200 neighbouring rows before taking the file maximum asks for sustained evidence and suppresses single-window spikes. It is the same pooling question that section 12 raises, answered by a third rule between a pure maximum and a pure mean. Massaron gives the combined figures and each member's, but no run without smoothing, so its share of the score is unknown. The class weights matter for a similar reason: with 87 species, almost every window is a negative for almost every model.

### Rank 11, for comparison: Stowell and Plumbley

Dan Stowell and Mark Plumbley's [working note](http://c4dm.eecs.qmul.ac.uk/papers/2013/StowellPlumbley_nips4b.pdf) compared MFCC summaries with a peak-chirplet representation; MFCCs won "by only a small margin", so the best entry was "noise-reduced MFCCs and random forest classifier" (0.88502 private), with noise removed by subtracting each band's 75th-percentile profile. Their follow-up [PeerJ study](https://arxiv.org/pdf/1405.6524) is the closest thing to a controlled ablation on this data (2-fold CV on the 687 training files, peak 89.8%). Effects on the odds-ratio scale of AUC against MFCC mean and standard deviation: max summaries -0.59, learned one-frame features +0.26, learned eight-frame +0.21, two-layer learned features -0.36, one-second decision pooling -0.23, binary relevance -0.28, noise reduction -0.64. Their noise reduction there is a median subtraction, described as the one from the contest entry although the note says 75th percentile. The lesson for this post: learned features helped, and a cleaning step that looks obviously right can cost a lot.

## 10. The technique matrix: 29 writeups in one grid

![Technique matrix: 29 writeups by eight technique families, with tree ensembles in 19 and convnets in 7](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-15.webp)

Counting from the cells: tree ensembles appear in **19 of 29** writeups, model or seed averaging in 17, hand features in 13, unsupervised learned features (k-means, RBM, dictionaries, autoencoders) in 10, non-audio context (file order, timestamps, location) in 8, convnets in 7, template matching in 6 and augmentation in 5. The grid was built from forum posts and proceedings notes; the organisers' descriptions of Windmills and JM_JD and the short comments from KazAnova and beluga are not counted in it. All four winners sit in the template-matching row, while only one of the five augmentation users (Nouri in Redux, 3rd) reached the podium. Augmentation and convnets travelled together: every writeup that augmented trained a network.

## 11. What did not work

| Idea | Who reported it | Evidence |
|---|---|---|
| Standard audio features (MFCC, rolloff) for whales | SluiceBox | "didn't have much luck" |
| Deep belief nets | Tree growers | "hard time getting over 0.96" |
| Momentum, weight decay, rmsprop, spectrogram scaling | Zbontar | "did not help much" |
| Training on both whale contests' data | Swedish Chef | about -0.0040 AUC |
| Ordering features in Redux | Nico de Vos | "unsuccessful" |
| SVMs on bird features | Herbal Candy | "5 to 10% lower" than Extra Trees |
| Convnet on stacked segments | Anil Thomas | plateaued at about 0.87 |
| Class-wise dictionaries | Tap & Huttunen | better CV, worse leaderboard |
| Trusting the public board over 10-fold CV | default, Milakov | default lost two places; Milakov fell 1st to 4th |
| Multi-instance "Quandorff" features, classifier chains | les bricoleurs, DB2 | no gain over copied labels; chains failed |
| HOG features | Potamitis | "did not work" |
| Max pooling in time-delay nets | ABIA | stuck in local minima |
| Noise reduction before MFCCs | Stowell & Plumbley, PeerJ | -0.64 on the AUC odds-ratio scale |
| Classifier chains | DB2 | tried, failed |
| Contest model on continuous audio | Nouri | "really lousy" |

## 12. Lessons that transfer

1. **Read your misses before you tune.** SluiceBox's whole pipeline came from "looking at missed detections ... and then trying to create metrics to address them."
2. **Audit the container before the content.** File order, size, timestamps and location were worth 0.003 to 0.008 AUC in Whale Detection, 0.9973 before the Redux fix and about 0.84 alone in MLSP. Decide on purpose whether each is legal and survives deployment.
3. **On small data, a strong prior beats a strong learner.** A template is a prior about shape, a location table a prior about species; both beat the 2013 convnets on a few hundred clips.
4. **Weak labels need an explicit pooling decision.** Max over windows, mean over windows with copied labels, and best match anywhere are three answers to one question.
5. **Trust a CV you have validated, not a small public board.** default, Milakov and Tap & Huttunen all lost places by following a public split of a few hundred clips.

**If you enter a competition like this:**

- Plot labels against file order, size, duration, timestamp and location on day one.
- Draw ten positive and ten negative spectrograms and say in words what separates them.
- Check once that your CV tracks the leaderboard, then stop looking at the leaderboard.
- Remove stationary noise per pitch and per moment (medians) before anything else, and average seeds.

## References

Ranks and private scores are from the four Kaggle leaderboards; method details come from the sources below. Chapter numbers refer to the NIPS4B proceedings.

**Competition**

- [Whale Detection Challenge](https://www.kaggle.com/competitions/whale-detection-challenge)
- [ICML 2013 Right Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux)
- [MLSP 2013 Bird Classification](https://www.kaggle.com/competitions/mlsp-2013-birds)
- [NIPS4B 2013 Bird Species](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013)
- [Whale host summary](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4472)
- [Hefele on file ordering](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4078)
- [Features and approaches, whale](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156)
- [Redux approaches thread](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871)
- [MLSP approaches thread](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457)
- [NIPS4B leakage ruling](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6364)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
|---|---|---|---|---|
| Whale 1 | SluiceBox | [#21933](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#21933), [#22410](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22410) | [moby](https://github.com/nmkridler/moby), [order](https://github.com/nmkridler/moby/blob/master/ordering.py) | none found |
| Whale 2 | alfnie | [#22461](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22461) | none found | none found |
| Whale 5 | Zbontar | [#22491](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22491) | none found | none found |
| Whale 6 | Nouri | [#22482](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22482), [#22492](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22492) | none found | [blog](https://danielnouri.org/notes/2014/01/10/using-deep-learning-to-listen-for-whales/) |
| Whale 7 | Tree growers | [#22415](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22415) | [repo](https://github.com/glouppe/whale-challenge) | none found |
| Whale 8 | sedielem | [#22382](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22382), [#22433](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22433) | [repo](https://github.com/benanne/kaggle-whales) | [site](https://sander.ai/software/) |
| Whale 9 | Horsfall | [#22408](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22408) | none found | none found |
| Redux 1 | SluiceBox | [#25901](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25901), [#26038](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#26038) | [moby2](https://github.com/nmkridler/moby2), [templates](https://github.com/nmkridler/moby2/blob/master/templateBase.csv) | none found |
| Redux 2 | Swedish Chef | [writeup](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/writeups/swedish-chef-the-leakage-and-how-it-was-fixed), [leak topic](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4865), [#25925](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25925) | none found | none found |
| Redux 3 | Nouri | [#25944](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25944), [#26014](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#26014) | none found | none found |
| Redux 13 | Nico de Vos | [#25871](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25871), [#26005](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#26005) | none found | none found |
| Redux 16 | Kiros | [#25865](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25865) | none found | none found |
| Redux 17 | RightLeft | [writeup](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/writeups/rightleft-really-curious-what-worked-for-people) | none found | none found |
| MLSP 1 | beluga | [#29159](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29159), [#29265](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29265) | [repo](https://github.com/gaborfodor/MLSP_2013), [matching](https://github.com/gaborfodor/MLSP_2013/blob/master/2a_data_preparation.py), [training](https://github.com/gaborfodor/MLSP_2013/blob/master/3_train.py) | none found |
| MLSP 2 | Herbal Candy | [#29017](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29017), [#29059](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29059) | none found | [news](https://csl.illinois.edu/news-and-media/researchers-take-second-place-signal-processing-competition) |
| MLSP 3 | Anil Thomas | [#29101](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29101), [#29217](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29217) | [repo](https://github.com/anlthms/mlsp-2013), [birds.py](https://github.com/anlthms/mlsp-2013/blob/master/birds.py) | none found |
| MLSP 4 | Milakov | [#29092](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29092), [#29011](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29011) | [nnForge](https://github.com/milakov/nnForge) | none found |
| MLSP 7 | Huttunen team | [#29009](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29009), [#29057](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29057) | none found | none found |
| MLSP 8 | default | [#29038](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29038) | none found | [group page](http://mlkd.csd.auth.gr/awards.html) |
| MLSP 9 | doubleshot | [writeup](https://www.kaggle.com/competitions/mlsp-2013-birds/writeups/doubleshot-segmentation-system-performance) | none found | none found |
| NIPS 1 | Lasseck | proceedings ch. 7.2 | none found | [LifeCLEF 2014](https://ceur-ws.org/Vol-1180/CLEF2014wn-Life-Lasseck2014.pdf) |
| NIPS 2 | les bricoleurs | [Reflections](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections) | [repo](https://github.com/mattwescott/bird-recognition) | none found |
| NIPS 3, 5, 7, 9 | Potamitis, Milakov, KazAnova, beluga | [topic 6383](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383) | [Milakov C++](https://storage.googleapis.com/kaggle-forum-message-attachments/9918/nips13_birds.zip) | [PLOS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC4020809) |
| NIPS 4, 10 | DB2, Massaron | proceedings ch. 7.6, 7.5 | none found | none found |
| NIPS 6, 8 | ELM@KE, ABIA | proceedings ch. 7.4 | none found | [note](https://ke-tud.github.io/publications/papers/lozanam2013nips4b.pdf) |
| NIPS 11 | Stowell and Plumbley | proceedings ch. 7.3 | none found | [note](http://c4dm.eecs.qmul.ac.uk/papers/2013/StowellPlumbley_nips4b.pdf), [PeerJ preprint](https://arxiv.org/pdf/1405.6524) |

**Papers**

- [MLSP 2013 organisers' paper (Briggs et al., 2013)](https://andrewsforest.oregonstate.edu/sites/default/files/lter/pubs/pdf/pub4849.pdf)
- [NIPS4B proceedings (2013)](https://cian.lis-lab.fr/pub/NIPS4B2013_book.pdf)

**Related posts on this blog**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Representing sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
