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
readTime: 38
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
| 8 | sedielem | 0.97974 | 7 | k-means+RF | spherical k-means on whitened patches | [#22382](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22382) |
| 9 | Paul Horsfall | 0.97712 | 10 | RBM+net | RBM patch features, conv + pool | [#22408](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22408) |
| 10 | megasoft | 0.97683 | 9 | unknown | not stated | no writeup |

No team linked a formal writeup; all seven are comments in the forum thread [Features & classification approaches](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156). The top ten are separated by 0.007 AUC and were the same ten teams on both boards, with only three neighbouring pairs swapping places, so this was a stable board.

### 1st place, SluiceBox: a handful of whale calls as stencils

**The intuition.** If there are only a few distinct shapes of up-call, you do not need a model to learn what a call looks like: you can cut real calls out of the training data and slide them over each new clip like a stencil, asking "does this shape appear here, and how strongly?" Kridler's own words: "there aren't many unique right whale calls, so I've been able to get away with a handful of templates."

![Two ways to find an up-call: SluiceBox's contrast enhancement and template correlation, and alfnie's sweep tracking](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-5.webp)

**The mechanism**, from the post and the released code in [nmkridler/moby](https://github.com/nmkridler/moby), follows the four frames of the figure:

1. **Spectrogram.** `mlab.specgram` with a 256-sample window and 64-sample hop at 2,000 Hz: a 128 ms window, a 32 ms hop, 7.8 Hz per pitch row and 59 time columns per clip (my arithmetic from the code's parameters). Linear, no log, no mel.
2. **Contrast enhancement**, which Kridler called "the biggest gain". Clip values to the mean plus or minus 1.5 standard deviations, then subtract a local average with the centre removed. He made two versions, one "demeaned in the frequency dimension and one demeaned in the temporal dimension", and matched on both. A plain box filter did worse.
3. **Binary templates.** About 25 chips cut from training spectrograms (20 from call clips, 5 from noise clips in the code), every pixel above the chip mean plus 0.5 standard deviations set to 1, the rest 0. He added chips "as I saw which types of calls I was getting/missing."
4. **Matching.** OpenCV `matchTemplate` with normalized correlation; per template the peak value and its x and y position, on both images: 25 x 3 x 2 = 150 features. On top: centroid, width, skew and total variation of each time slice over 60 pitch rows (240 more), a few false-alarm features, and 50 from a centroid bug the code calls a "fortunate typo that has power in discrimination".

All of that went into scikit-learn's `GradientBoostingClassifier` with 12,000 trees at learning rate 0.002, depth 8, subsample 0.5 (from `submission.py`). Audio alone reached "~0.981".

**The ordering feature.** Then came file order. Hefele had shown in a [forum post](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4078) that "the audio files are not randomly ordered", with long stretches of many or few up-calls in both train and test. Kridler's feature was "a simple sliding mean with the center removed": for each clip, the average label of its neighbours in file order, not counting itself.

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
<text class="a6-s" x="450" y="300">toy sequence: the real windows were 32 and 64 files on each side</text>
</svg>
<figcaption>SluiceBox's ordering feature: the mean label of nearby files, with the file itself removed (toy sequence; the real windows were 32 and 64 files on each side).</figcaption>
</figure>

For test clips, the code interpolates the training-label moving average onto the test positions over a shared time axis. Two window sizes (32 and 64 files each side in the code) gave "similar results, but they were a little uncorrelated", so he averaged two boosted models. The illustrative toy below computes the feature on the same made-up sequence as the animation.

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

Two moves are worth copying: the error-driven loop (read the calls scored below 0.2, write a feature for what they share) and cheap validation (2 folds while developing, after checking once that 10 folds tracked the leaderboard). Compute was not stated.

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

### 3rd place, RBM (Charlie Tang, Navdeep Jaitly)

| Step | What RBM wrote |
|---|---|
| Observation | not stated (no writeup found) |
| Hypothesis | not stated |
| Decision | not stated |

The only description is the host's [competition summary](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4472): ranks 3 and 4 used "a deep learning approach (in particular, a convolutional network)". It also warned that "the temporal ordering of labeling ... might not be something reliable that we could use in our updated automated detection system." The host was telling everyone that the top two were partly scoring the recording schedule.

### Ranks 5 to 9: the first convnets, and three kinds of learned features

**Rank 5, Jure Zbontar** wrote the most reusable post of the year. His network was small: two convolutional layers with 15 and 30 maps of 7 x 7 kernels, each max-pooled 2 x 2, a 200-unit fully connected layer, ReLU everywhere ("made the learning go much faster" than tanh), dropout 0.2 on the input and 0.5 on the dense layer, one logistic output. SGD with batch 100, learning rate 0.1 decayed by 0.99 per epoch, 130 epochs, 4 to 6 hours per network on a CPU. No file order: "I shuffled the examples before training."

![Zbontar's augmentations: a random 1.7 second crop, adding a quiet no-call clip, and max over three windows at test time](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-7.webp)

The two augmentations in the figure are what made it work, and he said so: "Using 1. and 2. gave a large improvement in generalization." First, train on a random 1.7 s window of each 2 s clip, so the call lands in different places. Second, `x_new = x_orig + 0.28 * x_nocall`: add the spectrogram of a random no-call clip, because "adding it to any training example should not change its class label." That is mixing background noise into a labelled example, an early form of the background mixing that later BirdCLEF solutions rely on. At test time he scored the first, middle and last 1.7 s and took the maximum. One net scored 0.9795 public; 16 nets with different seeds, 0.98067. Scaling the spectrogram, momentum, weight decay and rmsprop "did not help much".

**Rank 6, Daniel Nouri** used a five-hidden-layer convnet in the style of Krizhevsky's CIFAR-10 nets on a 205 x 160 spectrogram, with random patches cut by a sliding window "to fight overfitting." His architecture search spread from 0.968 to 0.978; the best single net reached 0.978 and averaging three reached 0.981. No file order. His [later blog post](http://danielnouri.org/notes/2014/01/10/using-deep-learning-to-listen-for-whales/) adds a GPU implementation running "700x faster than real-time" on one GTX 580.

**Rank 7, Tree growers** (Gilles Louppe and Peter Prettenhofer) went wide: PLP spectra, PLP cepstra and MFCCs "at several sampling rates", each summarised by max, min, mean and variance, "roughly 13000 features", cut to "the 2000 best predictors" by random forest importance. Their best single gradient-boosting model scored "around 0.973"; an ensemble of boosters, then a stacked booster on top of all their classifiers, then file order "mostly like Nick did" inside the stacker gave the final 0.97982. Deep belief networks had "a hard time getting over 0.96". Code: [glouppe/whale-challenge](https://github.com/glouppe/whale-challenge).

**Rank 8, Sander Dieleman (sedielem)** learned features instead of designing them: spherical k-means on whitened patches "extracted convolutionally from contrast-normalised spectrograms", max-pooled, then random forests ("seemed to work best" over SVMs and boosting). Because it was "fairly fast", he random-searched spectrogram size, patch size and normalisation, and averaged the best few. Code: [benanne/kaggle-whales](https://github.com/benanne/kaggle-whales).

**Rank 9, Paul Horsfall** learned patch features with an RBM on whitened spectrograms, then convolution and pooling with "a couple of small fully connected layers on top", and averaged his best two nets. No numbers were given.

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

The evidence row is the striking one: 25 call stencils cut from February's data won June's contest on a different sensor (0.99335 beats the 2nd-place 0.99302). As Kridler put it, "our algorithms ... held up to new data collected with a different sensor."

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

### 3rd place, Daniel Nouri: one net instead of three

| Step | What Nouri wrote |
|---|---|
| Hypothesis | "pretty much the same technique as for the last competition: a convolutional neural net" |
| Experiment | Dropout in one network "instead of averaging three nets", so "considerably faster to train and test" |
| Experiment | Two conv layers with max pooling, two dense layers, softmax; dropout only on the dense layers ("normal weight decay works better for conv layers") |
| Evidence | Random 100 x 100 crops of a 120 x 100 spectrogram plus "mixing of test cases as described by Jure Zbontar": "pretty important to avoid overfitting" (no numbers) |
| Decision | "The only features I used were the values of the raw spectrograms" |

Zbontar's original trick mixed in no-call *training* clips; Nouri's phrase says "test cases", and with test analysis banned I treat which one he did as unverified.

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
| 6 | Windmills | 0.93764 | 7 | unknown | not stated | no writeup |
| 7 | Tap & Heikki Huttunen | 0.93759 | 6 | dictionary+trees | SPAMS patch dictionary, atom histograms | [#29009](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29009) |
| 8 | default | 0.93527 | 8 | descriptors+RF | 168 SSD features, two routed models | [#29038](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29038) |
| 9 | doubleshot | 0.93013 | 9 | analysis | the provided segmenter misses calls | [writeup](https://www.kaggle.com/competitions/mlsp-2013-birds/writeups/doubleshot-segmentation-system-performance) |
| 10 | JM_JD | 0.92544 | 10 | unknown | not stated | no writeup |

The hosts supplied unusually rich extras: spectrograms, noise-filtered spectrograms, a segmentation of each clip into call blobs, and features for every blob. Recording location was allowed; the date in the filename was not. With only 645 clips and a third of the test set public, the public board moved: Milakov led it at 0.96008 and finished 4th, and beluga rose from 3rd to 1st.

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

### 2nd place, Herbal Candy: location first, then noise

Herbal Candy's first two submissions used no model at all: species frequencies per recording location, then zeroing every species in clips their noise feature flagged (scores in the log below). The final model segmented each clip, extracted "MFCC-like features" per segment (masking out the segment first "gave us a performance boost"), and encoded the clip as a bag of words over two k-means codebooks, counting occurrences and distances. The final vector was 171 numbers: 100 and 50 codebook bins, 19 location priors, 2 noise features. Extremely Randomized Trees, cross-validated for micro-AUC, with a separate noise class.

| Step | What Herbal Candy wrote |
|---|---|
| Observation | Location alone gave "around 0.86+" public, "no machine learning" |
| Hypothesis | Pure-noise clips can be detected and zeroed |
| Evidence | Noise zeroing: 0.88974 public, 0.90834 private, still no ML |
| Experiment | SVMs "at least 5 to 10% lower accuracy compared to ET" |
| Decision | 171-dim codebook + location + noise vector into Extra Trees; location added "at least 1 to 2 percent" |

### 3rd place, Anil Thomas: when the provided segmenter fails, measure strips

![The provided segmenter found nothing in 39 labelled clips, and location alone scored about 0.84](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-11.webp)

Anil Thomas first tried a convnet on segments stacked side by side (two conv layers of 70 and 30 maps, 15 x 15 filters, a 1,000-unit tanh layer, 19 sigmoid outputs). His final model was a random forest on 98 features: two k-means codebooks of 50 and 10 clusters over the provided segment features (60), the segment count (1), the mean of above-threshold pixels in 16 horizontal strips of the spectrogram (16), location (1), six hand-drawn location clusters (1), and species-at-location priors (19). Code: [anlthms/mlsp-2013](https://github.com/anlthms/mlsp-2013).

| Step | What Anil Thomas wrote |
|---|---|
| Observation | File names and labels alone: "0.84ish" |
| Experiment | Convnet on stacked segments: "plateaued out at around 0.87" |
| Observation | "many clips where the segmentation algorithm utterly failed to detect bird calls" |
| Decision | Drop the convnet; provided features plus strip means, location and priors in a random forest |
| Evidence | Under a minute against over an hour; final CV not stated |

The strip means are the clever piece: a crude, segmentation-free summary of where in pitch the energy sits, so a clip with no segments still gets a signal. The left half of the figure shows why it mattered. David Thaler (**doubleshot, rank 9**) cross-tabulated the provided segmentation against the labels and found 39 labelled clips with no segments at all; among one-label clips 31 of 82 (38%) had none, among two-label clips 7 of 50 (14%), "about 0.38^2", suggesting the segmenter drops "up to 38% of the calls." His hypothesis, untested: when the features are a zero vector the model can only fall back on the prior and the location, "that may be why we all got that the location was so important."

### Rank 4, Maxim Milakov: a convnet that handles weak labels the modern way

![Weak labels two ways: Milakov's max over 32 windows versus les bricoleurs' mean over half-second windows](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-12.webp)

Milakov's network, built in his own nnForge library, is the most modern design in this post. Unfiltered 10 s spectrograms, subsampled to 623 x 128, went through a local contrast layer, four blocks of 5 x 5 convolution, ReLU and 2 x 2 max pooling (16, 32, 64, 128 maps), and a final 4 x 4 convolution to 19 maps. Each output position sees about 2 s of audio, so the net produces 32 overlapping window scores per species, and a final max layer says "the probability of the bird singing in 10 seconds interval is the max probability of its singing in 32 overlapping intervals." That is the top lane of the figure, and it is the sound-event-detection head that Cornell Birdcall winners rebuilt seven years later. Training: SDLM for 200 epochs, 10% dropout on the last two conv inputs, random time shifts up to 8 positions, 50 seeds, 5 shifted test passes each. Unfiltered spectrograms beat filtered by "0.03 ... for Public set and 0.01 for Private". He forgot location existed, and since his 10% holdout "doesn't predict public score", he tuned on the public board and lost 0.019 at the switch.

### Ranks 7 and 8: dictionaries and descriptors

**Rank 7, Tap & Heikki Huttunen** combined six models; the strongest learned a dictionary of "130000 patches of size 50 x 20" with SPAMS ("about 10 times faster" than k-means), encoded each clip as a histogram of which atoms matched, and classified with Extra Trees ("maybe half a percent better than Random Forest"). Class-wise dictionaries looked better in their CV and worse on the leaderboard; they suspected their CV construction.

**Rank 8, default** used binary relevance (one forest per species) in Weka/Mulan on 168 statistical spectrum descriptors from `rp_extract`, plus location, segment histograms and six rectangle-shape statistics, with two models routed by whether a test clip had any segments. The descriptors "boosted performance significantly"; merging locations 17 and 18 helped, one-hot location did not. The lesson he drew is sharp: his best 10-fold CV model (140 chi-squared-selected features) would have scored 0.94042, two places higher, but the public board disagreed and "I should have trusted the 10-fold CV results."

## 9. NIPS4B 2013 bird song challenge (Oct to Nov 2013)

| Rank | Team | Private AUC | Public rank | Family | Key idea | Writeup |
|---|---|---|---|---|---|---|
| 1 | Mario (Lasseck) | 0.91751 | 3 | templates+trees | median clipping, 9,198 segment templates | proceedings ch. 7.2 |
| 2 | les bricoleurs | 0.91577 | 1 | windows+RF | labels copied to half-second windows, mean pooling | [Reflections](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections) |
| 3 | Rafael (Potamitis) | 0.91251 | 2 | features+RF | band stats, ROI codebooks, gated correlation | [topic 6383](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383) |
| 4 | DB2 | 0.89624 | 6 | blend | GBM, RF, glmnet linear blend | proceedings ch. 7.6 |
| 5 | Maxim Milakov | 0.89568 | 10 | convnet | 50 CNNs, time and pitch shifts | topic 6383 |
| 6 | ELM@KE | 0.89525 | 4 | autoencoder+SVM/trees | DAE on MFCC patches, ranking merge | proceedings ch. 7.4 |
| 7 | KazAnova | 0.89411 | 7 | unknown | not stated | no writeup |
| 8 | ABIA | 0.89374 | 5 | autoencoder+NN | DAE features, one hidden layer | proceedings ch. 7.4 |
| 9 | beluga | 0.89319 | 11 | unknown | not stated | no writeup |
| 10 | Luca Massaron | 0.89040 | 8 | linear+GBM | Vowpal Wabbit on MFCC windows | proceedings ch. 7.5 |

Most teams wrote working notes for the [NIPS4B 2013 proceedings](https://sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf) (chapter 7). The organisers' [leakage ruling](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6364) banned clip duration and filename as features, allowed background noise, and threatened to disqualify any top-5 code whose AUC differed from its leaderboard score. Milakov measured duration at "about 0.01 on public" and marked submissions without it.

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
| Experiment | Median clipping, "surprisingly simple", beat the other approaches tested |
| Hypothesis | Reuse "a variation of Fodor's method" from MLSP |
| Experiment | Per-class restriction to that class's own segments "produces much better classification results" |
| Evidence | Segment probabilities alone: 91.6% private AUC; file and segment statistics alone: around 84% |
| Decision | Extra Trees per class, 12-fold models averaged after removing the extremes |

The evidence row says nearly all of the score came from template matching (91.6 of the final 91.75).

### 2nd place, les bricoleurs: copy the label to every window

![The les bricoleurs ladder: private AUC climbing from 0.64 to 0.915 in measured steps, with one flat step](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-14.webp)

Their "Reflections" post, every score on the private board, is the clearest experiment log of the year. The final recipe: custom MFCCs (cut below 500 Hz, a 1,500 Hz corner frequency, 14 of 21 coefficients), half-second windows overlapping by 80%, each window summarised by three PCA components per MFCC row (14 x 3), **every window given the whole clip's labels**, a 250-tree forest with 87 outputs, and the **mean** of window probabilities as the clip score (the bottom lane of figure 12). Code: [mattwescott/bird-recognition](https://github.com/mattwescott/bird-recognition).

| Step | What les bricoleurs wrote |
|---|---|
| Observation | Empirical priors: "an AUC of 0.64" |
| Experiment | Copy of Dufour's paper: 0.87; 87 yes/no RF outputs: 0.893 |
| Evidence | Custom MFCC: public +0.005, CV +0.005, "did not change the private score" |
| Evidence (failed) | "Quandorff" multi-instance features did "not outperform the simpler solution of distributing the labels to each window" |
| Experiment | Window-mean MFCCs 0.905; shorter windows and mean instead of max 0.91; 25 to 250 trees 0.915 |
| Decision | Half-second windows, copied labels, 87-output RF, mean pooling |

Copying a clip label to every window is deliberately wrong (most windows contain no call), and they knew it. My reading of why it still won: a forest averaged over thousands of windows tolerates that noise better than a clever multi-instance method tolerates too little data. They also skipped a neighbour-smoothing trick worth "0.002" because it looked like leakage.

### 3rd place, Rafael (Ilyas Potamitis): three cheap views and a gate

Potamitis treated the spectrogram as a picture: enhance regions of interest with morphology, then stack three feature sources into binary-relevance random forests (selector forest of 80 trees, then one-vs-rest forests of 250 trees, entropy, min split 4, min leaf 3). Source 1: 16 horizontal bands with mean, std, median, kurtosis and 90th percentile (80 features). Source 2: region measurements coded by k-means codebooks of 75, 25 and 15 centres. Source 3: beluga-style cross-correlation, but only computed "if a ROI of training set fits a ROI of test set in terms of frequency range and duration", so most of the 687 x 33,000 matrix was set to zero without computing it.

| Step | What Potamitis wrote |
|---|---|
| Experiment | Source 1 alone: "about 86.5 on both leaderboards" |
| Experiment | Add source 2: "about 88%"; HOGs "did not work" |
| Hypothesis | Full cross-correlation is "a bit more accurate" but "takes too much time", so gate it by pitch and duration |
| Evidence | Averaging 10 seeds: "from 90.6 to 91.6 in the public ldb" |
| Decision | Set the 15 lowest probabilities per recording to a very small constant |

### Ranks 4 to 11: blends, a convnet and learned features

**Rank 4, DB2** (Chen, Zhao, Li) computed 17 x 6 statistics over overlapping windows of the provided MFCCs, after Dufour's silence removal, and blended three models linearly with weights from 10-fold CV. Private AUC: GBM 0.88732, random forest 0.88239, glmnet 0.86332, blend 0.89624.

**Rank 5, Maxim Milakov** brought his MLSP setup: 280-bin spectrograms subsampled to 786 x 140, short clips tiled to fill, time shifts up to 8 and pitch shifts up to 3 positions, 150 epochs, 10% dropout on the last three trainable layers, 50 nets x 3 shifted passes. He later wrote that a submission-selection bug meant he should have swapped places with DB2.

**Rank 6, ELM@KE, and rank 8, ABIA** shared a working note (Mencia, Nam, Lee). Both learned features without labels: 17 x 80 MFCC patches sampled from train *and* test, a denoising autoencoder (noise sigma 0.2), its detectors convolved over each clip and summed over time. ELM@KE merged rankings from pairwise SVMs and 50,000 random decision trees (0.89525 private); ABIA trained one 1,000-unit ReLU hidden layer with AdaGrad for 300,000 updates (0.89374). Time-delay networks had managed only 0.86, and max pooling "get stuck", so they used stochastic pooling. Merging all three would have ranked 4th on both boards; their CV (0.926 to 0.940) sat far above the test scores, a gap they said overfitting could not explain.

**Rank 10, Luca Massaron** used only the provided MFCCs: 20-frame sliding windows (340 inputs), 87 Vowpal Wabbit logistic and 87 hinge models (0.87120 private), a separate gradient-boosting model (0.87143), and the harmonic mean of the two, 0.89041. Two models at 0.871 made 0.890 together: they erred on different clips.

**Rank 11, Dan Stowell and Mark Plumbley** compared MFCC summaries with a peak-chirplet representation; MFCCs won "by only a small margin", so the best entry was "noise-reduced MFCCs and random forest classifier" (0.88502 private), with noise removed by subtracting each band's 75th-percentile profile.

## 10. The technique matrix: 29 writeups in one grid

![Technique matrix: 29 writeups by eight technique families, with tree ensembles in 19 and convnets in 7](/imgs/blogs/kaggle-2013-whale-and-bird-challenges-solutions-15.webp)

Counting from the cells: tree ensembles appear in **19 of 29** writeups, model or seed averaging in 17, hand features in 13, unsupervised learned features (k-means, RBM, dictionaries, autoencoders) in 10, non-audio context (file order, timestamps, location) in 8, convnets in 7, template matching in 6 and augmentation in 5. All four winners sit in the template-matching row, while only one of the five augmentation users (Nouri in Redux, 3rd) reached the podium. Augmentation and convnets travelled together: every writeup that augmented trained a network.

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

**Competitions**

- [Marinexplore and Cornell Whale Detection Challenge](https://www.kaggle.com/competitions/whale-detection-challenge)
- [ICML 2013 Whale Challenge, Right Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux)
- [MLSP 2013 Bird Classification Challenge](https://www.kaggle.com/competitions/mlsp-2013-birds)
- [Multi-label Bird Species Classification, NIPS 2013](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013)
- [Whale Detection host summary (topic 4472)](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4472) and [Hefele on file ordering (topic 4078)](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4078)
- [NIPS4B leakage ruling (topic 6364)](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6364)

**Writeups by rank: Whale Detection** (thread [4156](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156))

- 1 SluiceBox: [#21933](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#21933), [#22410](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22410)
- 2 alfnie: [#22461](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22461)
- 5 Jure Zbontar: [#22491](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22491)
- 6 Daniel Nouri: [#22482](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22482), [#22492](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22492), [blog](http://danielnouri.org/notes/2014/01/10/using-deep-learning-to-listen-for-whales/)
- 7 Tree growers: [#22415](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22415)
- 8 sedielem: [#22382](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22382), [#22433](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22433)
- 9 Paul Horsfall: [#22408](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22408)

**Writeups by rank: Right Whale Redux** (thread [4871](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871))

- 1 SluiceBox: [#25901](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25901), [#26038](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#26038)
- 2 Swedish Chef: [The leakage and how it was fixed](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/writeups/swedish-chef-the-leakage-and-how-it-was-fixed) ([topic 4865](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4865)), [#25925](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25925)
- 3 Daniel Nouri: [#25944](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25944), [#26014](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#26014)
- 13 Nico de Vos: [#25871](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25871), [#26005](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#26005)
- 16 Ryan Kiros: [#25865](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25865)
- 17 RightLeft: [Really curious what worked for people](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/writeups/rightleft-really-curious-what-worked-for-people)

**Writeups by rank: MLSP 2013 Birds** (thread [5457](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457))

- 1 beluga: [#29159](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29159), [#29265](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29265)
- 2 Herbal Candy: [#29017](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29017), [#29059](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29059)
- 3 Anil Thomas: [#29101](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29101), [#29217](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29217)
- 4 Maxim Milakov: [#29092](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29092), [#29011](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29011)
- 7 Tap & Heikki Huttunen: [#29009](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29009), [#29057](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29057)
- 8 default: [#29038](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29038)
- 9 doubleshot: [Segmentation system performance](https://www.kaggle.com/competitions/mlsp-2013-birds/writeups/doubleshot-segmentation-system-performance)

**Writeups by rank: NIPS4B 2013** (thread [6383](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383); working notes in the [NIPS4B 2013 proceedings](https://sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf), ch. 7)

- 1 Mario Lasseck: proceedings ch. 7.2, "Bird Song Classification in Field Recordings: Winning Solution for NIPS4B 2013 Competition"
- 2 les bricoleurs: [Reflections](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections)
- 3 Rafael (Ilyas Potamitis), 5 Maxim Milakov: comments in [topic 6383](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383)
- 4 DB2: proceedings ch. 7.6 (Chen, Zhao, Li)
- 6 ELM@KE and 8 ABIA: proceedings ch. 7.4 (Mencia, Nam, Lee)
- 10 Luca Massaron: proceedings ch. 7.5
- 11 Dan Stowell and Mark Plumbley: proceedings ch. 7.3, "Feature design for multilabel bird song classification in noise"

**Code**

- [nmkridler/moby](https://github.com/nmkridler/moby) and [nmkridler/moby2](https://github.com/nmkridler/moby2) (SluiceBox)
- [glouppe/whale-challenge](https://github.com/glouppe/whale-challenge) (Tree growers)
- [benanne/kaggle-whales](https://github.com/benanne/kaggle-whales) (sedielem)
- [gaborfodor/MLSP_2013](https://github.com/gaborfodor/MLSP_2013) (beluga)
- [anlthms/mlsp-2013](https://github.com/anlthms/mlsp-2013) (Anil Thomas)
- [mattwescott/bird-recognition](https://github.com/mattwescott/bird-recognition) (les bricoleurs)

**Papers and other sources**

- Lasseck, [LifeCLEF 2014 working note](https://ceur-ws.org/Vol-1180/CLEF2014wn-Life-Lasseck2014.pdf), which adapts the NIPS4B method
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)

**Related posts in this series**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
