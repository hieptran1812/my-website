---
title: "Kaggle Rainforest Connection Species Audio Detection: what the winners did with the labels nobody gave them"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 26 published writeups from Rainforest Connection Species Audio Detection (RFCx, 2021): one-minute rainforest recordings, 24 frog and bird species, a handful of true-positive and false-positive boxes per file and silence about everything else. How the top teams masked, relabelled by hand, pseudo-labelled and rescaled their way past a test set that was labelled differently from train."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "partial-labels", "pseudo-labeling", "sound-event-detection", "spectrogram", "label-shift"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 38
---

> **TL;DR.** Rainforest Connection Species Audio Detection (November 17, 2020 to February 17, 2021, 1,143 teams, USD 15,000) handed out one-minute rainforest recordings and asked, for each test minute, how likely each of 24 frog and bird species was to be calling in it. Training labels were **partial**: a few boxes per recording saying "species X is here" (true positives) or "species X is *not* here" (false positives), and nothing at all about the rest of the minute. The test set was labelled differently, and its species mix differed from train. **Watercooled won (private LWLRAP 0.98189)** with CNNs whose loss simply ignored every unlabelled second, a second family trained noisy-student style on whole minutes with pseudo labels, and a per-species rescaling fitted to a test label distribution probed on the public leaderboard. **The lesson:** the fight was not about architecture. It was about what the question marks in the label file mean, and the top ten answered with four strategies: ignore them, fill them by ear, fill them with a model, or correct the score for them afterwards.

The recipe strip is the series' running summary, filled with the winner's choices. Five slots hold what had become 2021 defaults; the **Labels** slot decided this competition, and it gets most of this post.

![Rank 1 recipe strip: six slots from front end to inference, with Watercooled's choices for RFCx and the Labels slot highlighted](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-2.webp)

**26 writeups found, all covered**: the ten top-ranked teams all published, so ranks 1 to 10 get full sections; thirteen more ranked writeups, a second post from the 6th-place team and two forum posts without technical content get the rest. If Kaggle's mechanics are new to you, start with the series opener, [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work).

## 1. The task by ear

Picture one minute of rainforest at night: frogs chirping in overlapping rhythms, a bird whistling once, insects humming underneath. Rainforest Connection, which records forests to monitor the wildlife in them, wants a machine to answer a simple question about each such minute: *which of these 24 species can be heard here?* Their 24 targets are named only `s0` to `s23`; judging by the external data teams used (a frog dataset, bird recordings), they are frogs and birds.

A model cannot listen, so every team turned each minute into a picture. A **spectrogram** is a picture of sound: time runs left to right, pitch bottom to top, and darkness means loudness at that pitch at that moment. A chirp is a short dark dot, a whistle a thin sloping line, an insect chorus a long band. A **mel spectrogram** squeezes the pitch axis the way human hearing does, spending more rows on low pitches and fewer on high ones. [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) builds these pictures from scratch, and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) derives the Fourier transform underneath.

![Sound card: a synthetic training minute with one green true-positive box, one red false-positive box and many unlabelled calls marked with question marks, next to a test minute that must become 24 species scores](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-1.webp)

The sound card above is the key picture. On the left is a **training** minute with two kinds of boxes. A **true-positive (TP)** box says: "in this time range and this pitch range, species s12 is calling". A **false-positive (FP)** box says: "something here was flagged as species s7, and it is not s7". Each box has a species, a song type, start and end times and a frequency range (`t_min, f_min, t_max, f_max` in `train_tp.csv` and `train_fp.csv`). Everything outside the boxes carries no label at all, and that is most of the minute: the 3rd-place team counted "many unlabeled samples both in and out of the range of t_min and t_max".

On the right is a **test** minute. No boxes. You submit 24 numbers for it, one probability per species ("The predictions are to be done at the audio file level, i.e., no start/end timestamps are required"). One minute in, 24 scores out.

## 2. What made it hard

Three things stacked up, and every winning recipe is a response to them.

**The labels are partial, in a specific way.** Think of a teacher who grades two answers on each exam and leaves the other eighteen blank. A blank does not mean wrong; it means *not graded*. In RFCx a species missing from a recording's boxes might be absent, or might be calling loudly thirty seconds after the only box. The simplest training recipe, "every species without a TP box is a 0", teaches the model that half the calls it hears are not there. With only about 1,300 recording ids in `train_tp.csv` (3rd place's count), false zeros are expensive.

![One recording's label grid: five species by twelve 5-second segments, two TP cells, two FP cells and question marks everywhere else, with four strategies for the question marks and the ranks that used each](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-3.webp)

The grid above is the same minute as a table, and the four mini-grids are the answers the top ten gave. **Masking** (ranks 1, 2, 5, 6, 9) tells the loss to skip the question marks entirely. The **agnostic** variant (rank 10) writes 0.5 into them and excludes them. **Hand relabelling** (ranks 3, 7, 8, and part of rank 1) puts on headphones and fills them in. And **naive zeros**, the default of almost every tutorial, appears nowhere in the top ten.

**The test set was labelled differently.** The winners put it bluntly: "the training data was substantially differently labeled compared to the test data and the training labels were sparse". How the test labels were made is not described in the writeups; what matters is that they differ. The species mix shifted too: Watercooled found that "the test distribution of the target labels is substantially different to the provided train labels". A species that is rare in the training boxes can be common in the test minutes, and the metric (next section) punishes exactly that kind of miscalibration.

**There was no validation set that worked.** Because train and test were labelled differently, no split of the training data looked like the test data. Watercooled tried proxies (count the top 3 predictions as true when computing the metric; compute AUC only on the labelled segments) and found "no good correlation that we could find to the public LB". Selim Seferbekov (2nd): "Local validation did not have high correlation with the public leaderboard." The public leaderboard became the only honest signal, and five submissions a day a scarce research budget.

One more rule mattered. A forum thread confirmed that "using hand-labeled species was allowed", and the 6th-place team noted that "Kaggle effectively allowed hand labeling". A team could legally spend a week with headphones, and several did.

## 3. The metric on a toy example

The score is **LWLRAP**, *label-weighted label-ranking average precision*. The plain-English version: for each recording, sort the 24 species by your score. For every species that is truly present, ask "of the species I ranked at or above this one, what fraction are actually present?" Average those fractions over every true label in the test set, each label weighted equally ("each test observation is weighted by the number of ground truth labels found in the observation").

Two properties shaped the competition. First, the metric is **rank-based within a row**: only the order of species inside one recording matters, never the absolute value of a probability. Second, a species you consistently under-score relative to its neighbours loses rank in every recording where it is present.

![Worked LWLRAP example: three recordings, five species ranked by score, precision at each true label giving 0.792, then rescaling species s6 by three in odds lifting recording C and the score to 0.917](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-4.webp)

The toy above has three recordings and five species. Recording A holds only s3, ranked first: precision 1. Recording B holds s12 and s18. The model ranks s18 first (precision 1), then a wrong s7, then s12 third: at rank 3, two of three species are true, precision 2/3. Recording C holds s6, ranked second behind s3: precision 1/2. The four true labels average to (1 + 1 + 0.667 + 0.5) / 4 = 0.792.

Now the twist on the right. Suppose s6 is rare in the training boxes but common in the test set, so the model systematically under-scores it. Multiply s6's **odds** (p / (1 - p)) by 3 in every recording. In C, s6 goes from 0.35 to 0.618 and passes s3 at 0.60: precision 1. In A and B, s6 rises (to 0.25 and 0.136) without passing any true label. The score jumps to (1 + 1 + 0.667 + 1) / 4 = 0.917 with no retraining. Here is the same computation as an illustrative toy, not any team's code:

```python
import numpy as np
species = ["s3", "s6", "s7", "s12", "s18"]
y = np.array([[1, 0, 0, 0, 0],    # recording A: s3
              [0, 0, 0, 1, 1],    # recording B: s12 and s18
              [0, 1, 0, 0, 0]])   # recording C: s6
p = np.array([[0.80, 0.10, 0.20, 0.05, 0.15],
              [0.30, 0.05, 0.50, 0.40, 0.70],
              [0.60, 0.35, 0.10, 0.20, 0.05]])

def lwlrap(y, p):
    hits = []
    for yt, pr in zip(y, p):
        order = np.argsort(-pr)                 # labels, best score first
        true_sorted = yt[order]
        for k in np.flatnonzero(true_sorted):   # rank positions of true labels
            hits.append(true_sorted[:k + 1].sum() / (k + 1))
    return np.mean(hits), hits

def scale_odds(p, col, factor):
    q = p.copy()
    odds = q[:, col] / (1 - q[:, col])
    q[:, col] = factor * odds / (1 + factor * odds)
    return q

score, hits = lwlrap(y, p)
print("before:", np.round(hits, 3), "lwlrap =", round(score, 4))
q = scale_odds(p, species.index("s6"), 3.0)
print("s6 after x3 odds:", np.round(q[:, 1], 3))
score, hits = lwlrap(y, q)
print("after: ", np.round(hits, 3), "lwlrap =", round(score, 4))
```

```console
before: [1.    1.    0.667 0.5  ] lwlrap = 0.7917
s6 after x3 odds: [0.25  0.136 0.618]
after:  [1.    1.    0.667 1.   ] lwlrap = 0.9167
```

When train and test priors differ, a well-trained model can still rank the wrong species second in thousands of rows; fixing that afterwards is legal and cheap.

## 4. The scorecard

![Top 10 private LWLRAP as a dot plot, with public ranks noted where they differ, a 0.00358 gap between first and second and a 0.02362 spread across the top ten](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-5.webp)

The private leaderboard barely moved from the public one. Ranks 1 to 4, 6 and 10 kept their public rank exactly; 5th was 7th on public and 7th was 5th; 8th and 9th swapped. No team in the top ten moved more than two places. Watercooled led by 0.00358, and the top ten spanned 0.02362.

| Rank | Team | Private | Public rank | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | Watercooled | 0.98189 | 1 | masked CNNs + noisy-student 60 s models | loss only inside boxes, pseudo labels sampled per epoch, LB-probed per-species scaling | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution) |
| 2 | Selim Seferbekov | 0.97831 | 2 | crop classifiers + pseudo-label rounds | 4 to 10 soft pseudo-label rounds with TP/FP resampled at p = 0.5, FreqConv channel | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution) |
| 3 | SidChin | 0.97665 | 3 | hand labels + plain classifiers | relabelled all of train_tp by ear, negative-only Lsoft, heavy augmentation | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution) |
| 4 | Hot Pursuit | 0.97166 | 4 | SED + classifiers + segmentation | SED framewise pseudo labels, s3/s18 multipliers, segmentation "polish" | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb) |
| 5 | birdcall revenge | 0.96879 | 7 | 3-stage SED | loss only on labelled frames (+1 / -1), team-ensemble relabels | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat) |
| 6 | Tropic Thunder | 0.96839 | 6 | per-class crop classifiers | fixed band and duration per class, NaN-masked focal loss, Mixover, no hand labels | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l) |
| 7 | Beluga & Peter | 0.96762 | 5 | hand labels + PANN/SED ensemble | custom annotation app, 3-resolution mel channels, 80+ models | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter) |
| 8 | SHINO | 0.96617 | 9 | hand labels + PANNs SED | 2,428 hand-labelled 5 s clips, focal-family losses, 15 models | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/shino-8th-place-solution) |
| 9 | Chris Deotte | 0.96306 | 8 | masked crop classifier + post-processing | per-species odds scaling to the test prior, +0.037 | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb) |
| 10 | RNA | 0.95827 | 10 | ResNeSt crop models + SED | "agnostic loss", iterative thresholded pseudo labels | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup) |

Every row's key idea is a label strategy; none is a backbone.

## 5. The winning solution: Watercooled

Watercooled (Kaggle users philippsinger, christofhenkel and ilu000) made 173 submissions and report "close to 2,000 experiments". Their writeup reads like a lab notebook of a team that accepted early that it could not validate locally, and built everything else around that fact.

### The intuition: say nothing where you know nothing

Picture correcting that half-graded exam. A sensible teacher marks the graded answers and ignores the blanks. Watercooled built their main models that way: wherever a box exists, the model is told the truth; wherever there is no box, the loss is zero. "For all other segments (which is actually the majority) the loss is ignored."

To do that, the model needs an output that still has a time axis, so that "inside the box" means something.

### The mechanism, slot by slot

**Hard-label models.** An EfficientNet reads a log-spectrogram crop of variable length (computed on the GPU with [torchlibrosa](https://github.com/qiuqiangkong/torchlibrosa/blob/master/torchlibrosa/stft.py)). A normal image classifier pools over both height and width at the end and returns one score per class. Watercooled "restricted the pooling layer to only mean pool over the frequency axis", which leaves a grid: 24 species rows by time columns. Each TP box sets its species row to 1 over the box's time span; each FP box sets its species row to 0 over its span; every other cell is masked.

![Rank 1 anatomy: a spectrogram crop with TP and FP boxes, a CNN that averages only over pitch to produce a species by time grid, and a masked BCE that is computed only on the time steps the boxes cover](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-6.webp)

Why average over pitch and not over time? Because the boxes are localised in time. If the model collapsed time, a TP box covering two seconds of a minute would have to supervise a single clip score. Keeping time lets every box supervise exactly the frames it covers. Sound event detection (SED) heads get the same framewise output another way.

The loss is **masked binary cross-entropy**: compute BCE everywhere, multiply by a 0/1 mask, divide by the number of unmasked cells. A toy version, not the team's code, shows why it matters on a minute where the model correctly hears an unlabelled call:

```python
import numpy as np

def masked_bce(prob, target, mask):
    """Binary cross-entropy averaged only over cells where mask == 1."""
    eps = 1e-7
    p = np.clip(prob, eps, 1 - eps)
    bce = -(target * np.log(p) + (1 - target) * np.log(1 - p))
    return (bce * mask).sum() / mask.sum()

# One species row, twelve 5-second steps of a 60 s recording (illustrative).
# The model hears a real but unlabelled call at steps 7 and 8.
prob   = np.array([.1, .9, .8, .1, .1, .2, .1, .9, .9, .1, .3, .1])
target = np.array([ 0,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0])
mask   = np.array([ 0,  1,  1,  0,  0,  1,  1,  0,  0,  0,  0,  0])  # TP at 1-2, FP at 5-6

print("naive (unknown = 0):", round(masked_bce(prob, target, np.ones(12)), 3))
print("masked (unknown ignored):", round(masked_bce(prob, target, mask), 3))
```

```console
naive (unknown = 0): 0.512
masked (unknown ignored): 0.164
```

Under the naive loss, the two cells where the model is *right* (it hears the unlabelled call at steps 7 and 8) dominate the penalty, and gradient descent will train that hearing away. Under the masked loss, those cells cost nothing.

**Stage two of the hard-label models.** Once a first round of models exists, the masked cells need not stay empty. Watercooled filled them with stage-1 predictions "downweighted with factor 0.5", and, a detail worth copying, "we scaled the pseudo predictions in the same way we scale test predictions", so the pseudo labels already carried the test-prior correction described below.

**Weak-label models.** The second family reads the **full 60 seconds** at once: efnetb0, efnetb3, seresnext26 and mobilenetv2_120d, trained on the full data with several seeds (no folds, since folds told them nothing). Their targets mix three sources: the original labels and the team's hand labels at weight 1 (FPs only when they "span over a 60second period"), plus pseudo labels at weight 0.3 to 0.5. The pseudo labels come from a pool of stage-1 hard-label models, and the dataloader would "randomly sample one each time". That is the *noisy student* idea: the student never sees the same teacher's opinion twice, so it cannot memorise any one teacher's mistakes. The weak-label part alone was "a bag of around 120 models", some with horizontal-flip test-time augmentation.

**Augmentation and hand labels.** Mixup "with lambda=3", SpecAugment, gaussian noise and coarse dropout, all on the GPU. Some models used hand labels: "adding TP labels for species 18 gave a substantial boost to LB score" (no number).

### The post-processing that closed the gap

The final piece is the toy from section 3 at full scale. By probing the public leaderboard, the team "extracted a test label distribution which was aligning well with a previous research paper from the hosts" ([the hosts' 2020 paper in Ecological Informatics](https://www.sciencedirect.com/science/article/pii/S1574954120300637)). They then rescaled each species, either linearly (`species_probas *= factor`) or by a power (`species_probas **= factor`), so that the distribution of each recording's top-3 predictions matched that estimate, with an average of three labels per row. A last refinement estimated how many species each row really held (1 to 8, per the paper) and adjusted the top of each row accordingly.

![Before and after bars for test-prior correction: Chris Deotte's single model 0.921 to 0.958 and ensemble 0.926 to 0.963, Hot Pursuit's s3 and s18 multipliers 0.915 to 0.938, Random_prediction's s3 times 1.5 from 0.933 to 0.941](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-7.webp)

Watercooled published no before/after number for this step; the chart collects three teams that did. Chris Deotte (9th) took his ensemble from 0.926 to 0.963 private, +0.037, with per-species odds scaling alone. Hot Pursuit (4th) got 0.915 to 0.938 private from two class multipliers. Random_prediction (25th) got +0.008 from multiplying one species by 1.5.

**What did not work**, in their words: proxy validations ("no good correlation"), an object-detection formulation on the boxes (">0.7 LWLRAP on full 60 second recordings" in a simple CV, and dropped), and raw-waveform models (a 1D ResNet, wav2vec): "none did sufficiently well".

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Train and test were labelled differently, and train labels were sparse | "the training data was substantially differently labeled compared to the test data and the training labels were sparse"; no number |
| Experiment | Build proxy CVs: count the top 3 predictions as TPs for LWLRAP; masked AUC on labelled segments | "no good correlation that we could find to the public LB" |
| Decision | Use the public leaderboard as the only validation signal | "we had to fully rely on public LB as feedback" |
| Hypothesis | Unlabelled time regions carry no information, so remove them from the loss | not stated as an experiment; it became the core loss |
| Evidence | Hand-labelled TPs for species 18 | "a substantial boost to LB score"; no number |
| Experiment | Stage 2: fill masked cells with stage-1 predictions at weight 0.5, scaled like test predictions | not stated |
| Decision | Train 60 s weak-label models noisy-student style, sampling one teacher per sample from a pool | not stated; bag of about 120 models kept |
| Observation | The test label distribution differs strongly from train | "substantially different to the provided train labels" |
| Decision | Per-species linear or power scaling to an LB-probed distribution that matched the hosts' paper, then a per-row label-count refinement | final private 0.98189 |
| Evidence | Object detection and raw-wave models tried and dropped | ">0.7" LWLRAP in a simple CV; "close to 2,000 experiments" |

Read top to bottom, the log is one idea applied four times: *do not let the model learn from information you do not have.* Unknown cells are masked; teacher opinions are resampled so no single one is trusted; the training prior is replaced by the test prior at the end. The one place they added information (hand labels for species 18) they reported as the single clearest gain.

## 6. Second place: Selim Seferbekov

Selim Seferbekov worked alone (189 submissions) and took the opposite bet on the question marks: instead of ignoring them forever, fill them with a model's opinion, again and again, until the opinions stop improving the leaderboard.

### The idea: let the model grade the blanks, but keep the graded answers in sight

Stage 1 is the same masked BCE as the winner's, trained on crops centred on TP and FP boxes. Those models scored about 0.86 on the leaderboard. Then the loop: predict every training minute with a 0.5-second sliding window, using out-of-fold predictions from a 4-fold ensemble of EfficientNet and ReXNet models; turn those predictions into **soft pseudo labels**; retrain from scratch on them; repeat. "My initial models that gave 0.86 on TP/FP alone easily reached 0.96x with pseudo labeling." It took "around 4-10 rounds to converge", stopping when the public score stopped improving.

<figure class="blog-anim">
<svg viewBox="0 0 900 440" role="img" aria-label="Pseudo-label rounds on three species rows of twelve 5-second cells: only the TP and FP cells are labelled at round 0, round 1 fills the rest with soft model predictions, later rounds sharpen them" style="width:100%;height:auto;max-width:880px">
<title>Rank 2 pseudo-label rounds (illustrative cell values)</title>
<style>
.rf1-cell{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.rf1-tp{fill:#22c55e;stroke:var(--text-primary,#1f2937);stroke-width:2}
.rf1-fp{fill:#ef4444;stroke:var(--text-primary,#1f2937);stroke-width:2}
.rf1-sh{fill:var(--accent,#6366f1)}
.rf1-q{font:600 15px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.rf1-v{font:500 12px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.rf1-fx{font:700 15px ui-sans-serif,system-ui;fill:#fff;text-anchor:middle}
.rf1-lbl{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.rf1-sub{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.rf1-cap{font:600 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.rf1-rd{font:700 18px ui-sans-serif,system-ui;fill:var(--accent,#6366f1)}
@keyframes rf1-k0{0%,22%{opacity:1}25%,97%{opacity:0}100%{opacity:1}}
@keyframes rf1-k1{0%,22%{opacity:0}25%,47%{opacity:1}50%,100%{opacity:0}}
@keyframes rf1-k2{0%,47%{opacity:0}50%,72%{opacity:1}75%,100%{opacity:0}}
@keyframes rf1-k3{0%,72%{opacity:0}75%,97%{opacity:1}100%{opacity:0}}
.rf1-a0{animation:rf1-k0 18s ease-in-out infinite}
.rf1-a1{animation:rf1-k1 18s ease-in-out infinite}
.rf1-a2{animation:rf1-k2 18s ease-in-out infinite}
.rf1-a3{animation:rf1-k3 18s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.rf1-a0,.rf1-a1,.rf1-a2,.rf1-a3{animation:none}.rf1-a0,.rf1-a1,.rf1-a2{opacity:0}.rf1-a3{opacity:1}}
</style>
<text class="rf1-lbl" x="20" y="30">One recording, three species, twelve 5 s cells (60 s); cell values illustrative</text>
<text class="rf1-sub" x="130" y="82" text-anchor="middle">0 s</text>
<text class="rf1-sub" x="298" y="82" text-anchor="middle">15 s</text>
<text class="rf1-sub" x="466" y="82" text-anchor="middle">30 s</text>
<text class="rf1-sub" x="634" y="82" text-anchor="middle">45 s</text>
<text class="rf1-sub" x="802" y="82" text-anchor="middle">60 s</text>
<text class="rf1-lbl" x="80" y="119">s3</text>
<rect class="rf1-cell" x="132" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="188" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-tp" x="244" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="300" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="356" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="412" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="468" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-fp" x="524" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="580" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="636" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="692" y="94" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="748" y="94" width="52" height="40" rx="5"/>
<text class="rf1-lbl" x="80" y="163">s12</text>
<rect class="rf1-cell" x="132" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="188" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="244" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="300" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="356" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-tp" x="412" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="468" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="524" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="580" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="636" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-fp" x="692" y="138" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="748" y="138" width="52" height="40" rx="5"/>
<text class="rf1-lbl" x="80" y="207">s18</text>
<rect class="rf1-fp" x="132" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="188" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="244" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="300" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="356" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="412" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="468" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="524" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="580" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-tp" x="636" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="692" y="182" width="52" height="40" rx="5"/>
<rect class="rf1-cell" x="748" y="182" width="52" height="40" rx="5"/>
<g class="rf1-a0">
<text class="rf1-q" x="158" y="119">?</text>
<text class="rf1-q" x="214" y="119">?</text>
<text class="rf1-q" x="326" y="119">?</text>
<text class="rf1-q" x="382" y="119">?</text>
<text class="rf1-q" x="438" y="119">?</text>
<text class="rf1-q" x="494" y="119">?</text>
<text class="rf1-q" x="606" y="119">?</text>
<text class="rf1-q" x="662" y="119">?</text>
<text class="rf1-q" x="718" y="119">?</text>
<text class="rf1-q" x="774" y="119">?</text>
<text class="rf1-q" x="158" y="163">?</text>
<text class="rf1-q" x="214" y="163">?</text>
<text class="rf1-q" x="270" y="163">?</text>
<text class="rf1-q" x="326" y="163">?</text>
<text class="rf1-q" x="382" y="163">?</text>
<text class="rf1-q" x="494" y="163">?</text>
<text class="rf1-q" x="550" y="163">?</text>
<text class="rf1-q" x="606" y="163">?</text>
<text class="rf1-q" x="662" y="163">?</text>
<text class="rf1-q" x="774" y="163">?</text>
<text class="rf1-q" x="214" y="207">?</text>
<text class="rf1-q" x="270" y="207">?</text>
<text class="rf1-q" x="326" y="207">?</text>
<text class="rf1-q" x="382" y="207">?</text>
<text class="rf1-q" x="438" y="207">?</text>
<text class="rf1-q" x="494" y="207">?</text>
<text class="rf1-q" x="550" y="207">?</text>
<text class="rf1-q" x="606" y="207">?</text>
<text class="rf1-q" x="718" y="207">?</text>
<text class="rf1-q" x="774" y="207">?</text>
</g>
<g class="rf1-a1">
<rect class="rf1-sh" x="132" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="158" y="119">0.15</text>
<rect class="rf1-sh" x="188" y="94" width="52" height="40" rx="5" fill-opacity="0.40"/>
<text class="rf1-v" x="214" y="119">0.40</text>
<rect class="rf1-sh" x="300" y="94" width="52" height="40" rx="5" fill-opacity="0.65"/>
<text class="rf1-v" x="326" y="119">0.65</text>
<rect class="rf1-sh" x="356" y="94" width="52" height="40" rx="5" fill-opacity="0.25"/>
<text class="rf1-v" x="382" y="119">0.25</text>
<rect class="rf1-sh" x="412" y="94" width="52" height="40" rx="5" fill-opacity="0.20"/>
<text class="rf1-v" x="438" y="119">0.20</text>
<rect class="rf1-sh" x="468" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="494" y="119">0.15</text>
<rect class="rf1-sh" x="580" y="94" width="52" height="40" rx="5" fill-opacity="0.70"/>
<text class="rf1-v" x="606" y="119">0.70</text>
<rect class="rf1-sh" x="636" y="94" width="52" height="40" rx="5" fill-opacity="0.30"/>
<text class="rf1-v" x="662" y="119">0.30</text>
<rect class="rf1-sh" x="692" y="94" width="52" height="40" rx="5" fill-opacity="0.25"/>
<text class="rf1-v" x="718" y="119">0.25</text>
<rect class="rf1-sh" x="748" y="94" width="52" height="40" rx="5" fill-opacity="0.20"/>
<text class="rf1-v" x="774" y="119">0.20</text>
<rect class="rf1-sh" x="132" y="138" width="52" height="40" rx="5" fill-opacity="0.20"/>
<text class="rf1-v" x="158" y="163">0.20</text>
<rect class="rf1-sh" x="188" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="214" y="163">0.15</text>
<rect class="rf1-sh" x="244" y="138" width="52" height="40" rx="5" fill-opacity="0.40"/>
<text class="rf1-v" x="270" y="163">0.40</text>
<rect class="rf1-sh" x="300" y="138" width="52" height="40" rx="5" fill-opacity="0.35"/>
<text class="rf1-v" x="326" y="163">0.35</text>
<rect class="rf1-sh" x="356" y="138" width="52" height="40" rx="5" fill-opacity="0.30"/>
<text class="rf1-v" x="382" y="163">0.30</text>
<rect class="rf1-sh" x="468" y="138" width="52" height="40" rx="5" fill-opacity="0.55"/>
<text class="rf1-v" x="494" y="163">0.55</text>
<rect class="rf1-sh" x="524" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="550" y="163">0.15</text>
<rect class="rf1-sh" x="580" y="138" width="52" height="40" rx="5" fill-opacity="0.40"/>
<text class="rf1-v" x="606" y="163">0.40</text>
<rect class="rf1-sh" x="636" y="138" width="52" height="40" rx="5" fill-opacity="0.35"/>
<text class="rf1-v" x="662" y="163">0.35</text>
<rect class="rf1-sh" x="748" y="138" width="52" height="40" rx="5" fill-opacity="0.25"/>
<text class="rf1-v" x="774" y="163">0.25</text>
<rect class="rf1-sh" x="188" y="182" width="52" height="40" rx="5" fill-opacity="0.20"/>
<text class="rf1-v" x="214" y="207">0.20</text>
<rect class="rf1-sh" x="244" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="270" y="207">0.15</text>
<rect class="rf1-sh" x="300" y="182" width="52" height="40" rx="5" fill-opacity="0.40"/>
<text class="rf1-v" x="326" y="207">0.40</text>
<rect class="rf1-sh" x="356" y="182" width="52" height="40" rx="5" fill-opacity="0.70"/>
<text class="rf1-v" x="382" y="207">0.70</text>
<rect class="rf1-sh" x="412" y="182" width="52" height="40" rx="5" fill-opacity="0.30"/>
<text class="rf1-v" x="438" y="207">0.30</text>
<rect class="rf1-sh" x="468" y="182" width="52" height="40" rx="5" fill-opacity="0.25"/>
<text class="rf1-v" x="494" y="207">0.25</text>
<rect class="rf1-sh" x="524" y="182" width="52" height="40" rx="5" fill-opacity="0.20"/>
<text class="rf1-v" x="550" y="207">0.20</text>
<rect class="rf1-sh" x="580" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="606" y="207">0.15</text>
<rect class="rf1-sh" x="692" y="182" width="52" height="40" rx="5" fill-opacity="0.35"/>
<text class="rf1-v" x="718" y="207">0.35</text>
<rect class="rf1-sh" x="748" y="182" width="52" height="40" rx="5" fill-opacity="0.65"/>
<text class="rf1-v" x="774" y="207">0.65</text>
</g>
<g class="rf1-a2">
<rect class="rf1-sh" x="132" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="158" y="119">0.15</text>
<rect class="rf1-sh" x="188" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="214" y="119">0.15</text>
<rect class="rf1-sh" x="300" y="94" width="52" height="40" rx="5" fill-opacity="0.80"/>
<text class="rf1-v" x="326" y="119">0.80</text>
<rect class="rf1-sh" x="356" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="382" y="119">0.15</text>
<rect class="rf1-sh" x="412" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="438" y="119">0.15</text>
<rect class="rf1-sh" x="468" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="494" y="119">0.15</text>
<rect class="rf1-sh" x="580" y="94" width="52" height="40" rx="5" fill-opacity="0.80"/>
<text class="rf1-v" x="606" y="119">0.80</text>
<rect class="rf1-sh" x="636" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="662" y="119">0.15</text>
<rect class="rf1-sh" x="692" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="718" y="119">0.15</text>
<rect class="rf1-sh" x="748" y="94" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="774" y="119">0.15</text>
<rect class="rf1-sh" x="132" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="158" y="163">0.15</text>
<rect class="rf1-sh" x="188" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="214" y="163">0.15</text>
<rect class="rf1-sh" x="244" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="270" y="163">0.15</text>
<rect class="rf1-sh" x="300" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="326" y="163">0.15</text>
<rect class="rf1-sh" x="356" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="382" y="163">0.15</text>
<rect class="rf1-sh" x="468" y="138" width="52" height="40" rx="5" fill-opacity="0.80"/>
<text class="rf1-v" x="494" y="163">0.80</text>
<rect class="rf1-sh" x="524" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="550" y="163">0.15</text>
<rect class="rf1-sh" x="580" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="606" y="163">0.15</text>
<rect class="rf1-sh" x="636" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="662" y="163">0.15</text>
<rect class="rf1-sh" x="748" y="138" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="774" y="163">0.15</text>
<rect class="rf1-sh" x="188" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="214" y="207">0.15</text>
<rect class="rf1-sh" x="244" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="270" y="207">0.15</text>
<rect class="rf1-sh" x="300" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="326" y="207">0.15</text>
<rect class="rf1-sh" x="356" y="182" width="52" height="40" rx="5" fill-opacity="0.80"/>
<text class="rf1-v" x="382" y="207">0.80</text>
<rect class="rf1-sh" x="412" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="438" y="207">0.15</text>
<rect class="rf1-sh" x="468" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="494" y="207">0.15</text>
<rect class="rf1-sh" x="524" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="550" y="207">0.15</text>
<rect class="rf1-sh" x="580" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="606" y="207">0.15</text>
<rect class="rf1-sh" x="692" y="182" width="52" height="40" rx="5" fill-opacity="0.15"/>
<text class="rf1-v" x="718" y="207">0.15</text>
<rect class="rf1-sh" x="748" y="182" width="52" height="40" rx="5" fill-opacity="0.80"/>
<text class="rf1-v" x="774" y="207">0.80</text>
</g>
<g class="rf1-a3">
<rect class="rf1-sh" x="132" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="158" y="119">0.05</text>
<rect class="rf1-sh" x="188" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="214" y="119">0.05</text>
<rect class="rf1-sh" x="300" y="94" width="52" height="40" rx="5" fill-opacity="0.95"/>
<text class="rf1-v" x="326" y="119">0.95</text>
<rect class="rf1-sh" x="356" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="382" y="119">0.05</text>
<rect class="rf1-sh" x="412" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="438" y="119">0.05</text>
<rect class="rf1-sh" x="468" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="494" y="119">0.05</text>
<rect class="rf1-sh" x="580" y="94" width="52" height="40" rx="5" fill-opacity="0.95"/>
<text class="rf1-v" x="606" y="119">0.95</text>
<rect class="rf1-sh" x="636" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="662" y="119">0.05</text>
<rect class="rf1-sh" x="692" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="718" y="119">0.05</text>
<rect class="rf1-sh" x="748" y="94" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="774" y="119">0.05</text>
<rect class="rf1-sh" x="132" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="158" y="163">0.05</text>
<rect class="rf1-sh" x="188" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="214" y="163">0.05</text>
<rect class="rf1-sh" x="244" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="270" y="163">0.05</text>
<rect class="rf1-sh" x="300" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="326" y="163">0.05</text>
<rect class="rf1-sh" x="356" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="382" y="163">0.05</text>
<rect class="rf1-sh" x="468" y="138" width="52" height="40" rx="5" fill-opacity="0.95"/>
<text class="rf1-v" x="494" y="163">0.95</text>
<rect class="rf1-sh" x="524" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="550" y="163">0.05</text>
<rect class="rf1-sh" x="580" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="606" y="163">0.05</text>
<rect class="rf1-sh" x="636" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="662" y="163">0.05</text>
<rect class="rf1-sh" x="748" y="138" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="774" y="163">0.05</text>
<rect class="rf1-sh" x="188" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="214" y="207">0.05</text>
<rect class="rf1-sh" x="244" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="270" y="207">0.05</text>
<rect class="rf1-sh" x="300" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="326" y="207">0.05</text>
<rect class="rf1-sh" x="356" y="182" width="52" height="40" rx="5" fill-opacity="0.95"/>
<text class="rf1-v" x="382" y="207">0.95</text>
<rect class="rf1-sh" x="412" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="438" y="207">0.05</text>
<rect class="rf1-sh" x="468" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="494" y="207">0.05</text>
<rect class="rf1-sh" x="524" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="550" y="207">0.05</text>
<rect class="rf1-sh" x="580" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="606" y="207">0.05</text>
<rect class="rf1-sh" x="692" y="182" width="52" height="40" rx="5" fill-opacity="0.05"/>
<text class="rf1-v" x="718" y="207">0.05</text>
<rect class="rf1-sh" x="748" y="182" width="52" height="40" rx="5" fill-opacity="0.95"/>
<text class="rf1-v" x="774" y="207">0.95</text>
</g>
<text class="rf1-fx" x="270" y="119">1</text>
<text class="rf1-fx" x="550" y="119">0</text>
<text class="rf1-fx" x="438" y="163">1</text>
<text class="rf1-fx" x="718" y="163">0</text>
<text class="rf1-fx" x="662" y="207">1</text>
<text class="rf1-fx" x="158" y="207">0</text>
<text class="rf1-sub" x="818" y="118">green 1 = TP cell</text>
<text class="rf1-sub" x="818" y="140">red 0 = FP cell</text>
<text class="rf1-sub" x="818" y="162">both stay fixed</text>
<text class="rf1-sub" x="818" y="184">every round</text>
<rect x="20" y="244" width="860" height="90" rx="10" fill="var(--surface,#f3f4f6)" stroke="var(--border,#d1d5db)" stroke-width="1.5"/>
<g class="rf1-a0">
<text class="rf1-rd" x="40" y="274">round 0</text>
<text class="rf1-cap" x="40" y="308">TP/FP boxes only (masked BCE): 0.86 LB</text>
</g>
<g class="rf1-a1">
<text class="rf1-rd" x="40" y="274">round 1</text>
<text class="rf1-cap" x="40" y="308">soft pseudo labels from a 0.5 s sliding window, OOF ensemble</text>
</g>
<g class="rf1-a2">
<text class="rf1-rd" x="40" y="274">rounds 2 to 3</text>
<text class="rf1-cap" x="40" y="308">each batch: TP/FP crop with p = 0.5, else a random crop</text>
</g>
<g class="rf1-a3">
<text class="rf1-rd" x="40" y="274">rounds 4 to 10</text>
<text class="rf1-cap" x="40" y="308">until public LB stops improving: 0.96x</text>
</g>
<text class="rf1-sub" x="20" y="374">Shade = model probability the species is in that cell (darker = more likely).</text>
<text class="rf1-sub" x="20" y="398">Without TP/FP resampling, labels drift soft and the score drops after 2 or 3 rounds.</text>
</svg>
<figcaption>Pseudo-label rounds (2nd place): the labelled TP and FP cells never change, while the unknown cells start as question marks, fill with soft predictions in round 1 and sharpen over later rounds. Cell values are illustrative.</figcaption>
</figure>

The danger of a loop like this is **confirmation bias**: the model trains on its own guesses, the guesses become the truth, and errors compound. Seferbekov's fix is one line in the dataloader. In the pseudo-label stages each sample is a crop around a real TP or FP box "with p=0.5", otherwise a random crop with pseudo labels. Half of every batch keeps the model anchored to human-checked labels, which "partially solves confirmation bias problem". He measured the alternative: "Without TP/FP sampling labels can become very soft and the score decreases after 2 or 3 rounds."

### FreqConv: giving a CNN back its sense of height

After 0.969 public, swapping encoders and blending gave him nothing, so he looked at an assumption built into every CNN. A convolution slides the same small filter over every position of the image; that is why a cat detector finds cats anywhere in a photo. On a spectrogram, though, *where* a pattern sits vertically is part of what it is. Two frogs can make the same short chirp shape at different pitches and be different species. In his words: "we don't need translation invariance and classes really depend on both frequency and patterns".

![Rank 2 FreqConv: the same chirp shape at a low and a high pitch reads identically to a plain CNN; an extra input channel holding the mel-bin index scaled from 0 at the bottom to 1 at the top lets the network tell them apart](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-8.webp)

The fix is an extra input channel holding each row's mel-bin index scaled from 0 at the bottom to 1 at the top. Now the same chirp at two heights produces different numbers in the first layer. The same idea appears in the literature as [CoordConv](https://arxiv.org/abs/1807.03247), and the 2019 Freesound 3rd-place solution used the same trick (covered in [the Freesound 2019 post](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)). It "significantly improved validation metrics" (crop log loss around 0.04) but "only slightly improved results on the LB". Tropic Thunder (6th) and CPMP (11th) used the same kind of signal.

**The rest of the recipe.** Log mel at the original sample rate, 256 mel bins, hop 512, FFT 4096, plus the FreqConv channel. ReXNet-200 and EfficientNet-B3 on 4-second crops, ReXNet-150 and EfficientNet-B1 on 8-second crops ([ReXNet paper](https://arxiv.org/abs/2007.00992)), 4 folds each, "simple classification models (24 binary classes)". Stage 1 augmentation: time warping, random frequency masking *below and above* the box, gaussian noise, volume gain, and spectrogram mixup with "constant alpha (0.5) and hard labels with clipping (0,1)", masks added. Training: "60 epochs (around 200 batches in each epoch) with CosineLR and AdamW", with no best-checkpoint selection. Inference: 0.5-second sliding window, max over the minute, average across 4 models x 4 folds. **No post-processing.**

### Where he disagreed with the winner, and what he missed

Watercooled and Seferbekov agree on the first move (mask the unknowns) and disagree on the second. Watercooled kept many teachers and sampled one at a time; Seferbekov kept one evolving ensemble and anchored it with real boxes.

The gap between them (0.00358) has a candid explanation in his own post. After the deadline he found that his best-CV models (val AUC 0.999, log loss 0.03) scored only 0.95 on the leaderboard, yet "can be easily improved with postprocessing to 97x-98x range". "I did not know about the paper and lacked this useful information about the dataset."

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Experiment | Bootstrap with masked BCE on TP/FP crops, then pseudo-label | 0.86 on TP/FP alone, to "0.96x" with pseudo labels |
| Decision | Repeat pseudo-label and retrain rounds until public LB stops improving | 4 to 10 rounds |
| Evidence | Without resampling real TP/FP crops, labels drift soft | "the score decreases after 2 or 3 rounds" |
| Observation | Encoder swaps and blends after 0.969 gave nothing; classes depend on pitch and pattern | 0.969 public before the change |
| Experiment | FreqConv input channel with mel-bin index scaled 0 to 1 | crop log loss about 0.04; "only slightly improved results on the LB" |
| Decision | No checkpoint selection, fixed 60 epochs, since local validation did not track the LB | "Local validation did not have high correlation with the public leaderboard." |
| Evidence | Post-competition: best-CV models are poor on LB until post-processed | val AUC 0.999, LB 0.95, post-processed "97x-98x" |
| Decision | Lesson recorded: the hosts' paper and class-prior post-processing were missed | final private 0.97831 |

## 7. Third place: SidChin

SidChin (dicksonchin93 and meaninglesslives, 308 submissions) answered the question marks the most direct way possible: they listened.

### The idea: if the labels are missing, write them

Their first observation is the same as everyone's: no working validation, and "many unlabeled samples both in and out of the range of t_min and t_max labels given in train_tp.csv". Their experiment was cheap and decisive: hand-label 100 recordings and see. "After labeling 100 recording ids I could already get a > 0.9 public lb score." So they relabelled all of `train_tp` (about 1,300 recordings), part of `train_fp` ("helped the score but only minimally so I stopped at one point"), removed some suspicious TPs, and reached **0.970 public with a single model**.

![Rank 3 before and after: the same training minute with one TP box as given, then six boxes after hand relabelling with one row flagged noisy, and the score ladder from 100 relabelled recordings to the full set](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-9.webp)

They also searched for the hosts' paper, found "one dataset with species in this competition with a proper license" (a [Dryad frog dataset](https://datadryad.org/stash/dataset/doi:10.5061/dryad.c0g2t)), and hand-labelled that too.

### Trust the positives, doubt the negatives

Hand labels are not perfect either; some recordings are labelled completely, others only partly. SidChin flagged each recording as noisy or non-noisy by how complete its labels were. Non-noisy rows get ordinary BCE. Noisy rows get **Lsoft**, a softened loss from the Freesound 2019 winner ([argus-freesound](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py)) that blends the given label with the model's own prediction, so a confident model is not punished hard for disagreeing with a doubtful label. Their twist: "Lsoft loss was modified to be applied only to nonpositive samples, as I was confident in my manual labels". A 1 they drew themselves is trusted; a 0 in a half-labelled row is doubted. Under mixup, the noisy flag of the mix is the max of the two.

### The augmentation shelf

This is the most heavily augmented solution in the competition, and nearly every item is a statement about what a rainforest recording can look like:

- **Event-aware 5-second crops**, sampled so the box lands inside the crop (5 s beat longer windows "on both public lb and local validation").
- **Pink, white and bandpass noise, reverberation, time stretch.**
- **Random resampling methods and random STFT windows** (hann at test), teaching the model that recording equipment varies.
- **Masking unlabelled chunks** of audio with a 10% chance.
- **FMix or audio mixup** with the max of the labels, and **SpecMix** (one stripe per axis) that *drops a label* when its whole f_min to f_max band is masked out: if you erase the frog's band, you can no longer claim the frog is audible.
- **Background sounds from [FSD50K](https://zenodo.org/record/4060432)**: water, engines, traffic, speech, barking.

The front end: mel spectrogram at 32 kHz, hop 716, window 1,366, 224 or 128 mels, "3 layers of standardized Mel Spectrograms", an image of (mel bins, 750). The models were deliberately plain: "No SED just plain classifier models with GEM pooling for CNN based models", a mean blend of eight: EfficientNet-B7, EfficientNet-B8, HRNet-W64, DeiT-base, ViT-large, ECA-ResNet50 and two ResNeSt50s. Training without pretrained weights failed. Folds were made with [iterative stratification](https://github.com/trent-b/iterative-stratification) over recording ids; ReduceLROnPlateau with factor 0.6, warmup, and early stopping over 20 epochs. Inference: overlapping 5-second windows, max. Pseudo labels with a 0.8 threshold helped some models, but "I didn't get much boost from pseudo labels". Post-processing: species 3 set to 1 above 0.95, which "boosted the score slightly".

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | No working validation; many unlabelled calls inside and outside TP ranges | not stated |
| Experiment | Hand-label 100 recordings | "> 0.9 public lb score" |
| Decision | Relabel all of train_tp, part of train_fp, flag rows noisy or non-noisy | single model 0.970 public with extra labels |
| Decision | Add a licensed external frog set found through the hosts' paper, hand-labelled | not stated |
| Experiment | 5-second audio for train and predict, iterative-stratified folds by recording | better "on both public lb and local validation"; no numbers |
| Decision | BCE on confident rows, Lsoft on negatives only for noisy rows | not stated |
| Evidence | Pseudo labels gave little | "I didn't get much boost from pseudo labels" |
| Decision | Species 3 set to 1 above 0.95 | "boosted the score slightly"; final private 0.97665 |

### Where they disagreed with the top two

Watercooled and Seferbekov let models fill the blanks; SidChin let a person fill them and found pseudo labels nearly useless afterwards. Once the question marks are answered by ear, a teacher model has little left to add; the cost moves from GPU hours to human hours.

## 8. Ranks 4 to 10

### 4th: Hot Pursuit

Hot Pursuit (ybabakhin, kupchanski, pavel92) built a three-stage pipeline and reported the gain of each stage, which makes it the best-measured solution in the competition.

![Hot Pursuit public LB by stage: 0.909 without balancing, 0.940 with s3 and s18 multipliers, 0.957 best SED single model, 0.965 ensemble, 0.969 with segmentation polish, with private scores beside them](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-10.webp)

**Stage 1** trained SED models (EfficientNet-B1 and B3) on TP labels only, split into 26 classes, one per species and song type (two species have two song types). A **SED** (sound event detection) model outputs a score for every short frame as well as for the whole clip, so it can say *when* a species calls. The biggest single step came from outside the network: "class balancing multipliers for 3rd and 18th class" lifted public from 0.909 to 0.940 (private 0.915 to 0.938). **Stage 2** used the SED framewise outputs as pseudo labels for TP recordings (out of fold), FP recordings and the test set, soft at 0.9, adding "random 2000 samples from FP pseudolabels for each fold". On those labels they trained SED models (EfficientNet-B0/B1, MobileNetV2, DenseNet121, with a modified LSEP ranking loss) and plain classifiers (EfficientNet-B1, ResNet34, SE-ResNeXt50) pre-trained on test pseudo labels. A CutMix pasted TP regions into random times of other recordings. The best SED single model reached 0.957 public (0.963 private), the stage-2 ensemble 0.965 (0.969). SED test-time augmentation averaged over crop lengths of 2, 5, 10, 20, 30 and 60 seconds.

**Stage 3** is the unusual part: single-class semantic segmentation models for classes 3, 11 and 18, used to "polish" scores: `class_score * (1 + 0.1 * num_instances)` if the segmenter found instances, else `class_score * 0.9`. That took public to 0.969 (private 0.971). ImageNet weights beat audio-pretrained PANN weights; "fat" encoders, focal loss with a soft penalty, multiclass segmentation and raw-audio 1D convolutions did not help.

### 5th: birdcall revenge

birdcall revenge (aerdem4, takamichitoda, kuto0633) trained a ResNet18 SED model in three stages on Theo Viel's preprocessed 32 kHz, 128-mel arrays (each minute a 128 x 3,751 image, cut into 512-pixel windows).

![birdcall revenge: frames inside TP boxes marked +1, frames inside FP boxes marked -1, the rest carrying no loss, and a stage table where CV stays near 0.79 while public LB climbs from 0.842 to 0.949](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-11.webp)

Stage 1 trained on TP plus 30 sampled FP recordings with clip-level labels. Stage 2 changed the loss to **labelled frames only**: frames inside TP boxes are positives (+1), frames inside FP boxes negatives (-1), and everything else contributes nothing, a framewise version of the winner's mask. Stage 3 retrained on a **team-ensemble relabelling**: frames where the team's average exceeded 0.5 became soft positives (loss weighted 0.5); low-score frames were *not* used as soft negatives ("Don't use soft negative"). Stages 2 and 3 were 5 epochs each, with "last layer mixup".

The table in the figure is the most instructive in the competition. CV went 0.7889, 0.7766, 0.7887: flat. Public went 0.842, 0.874, 0.949; private 0.865, 0.878, 0.951. The validation set, built from TP training data, was blind to exactly what each stage improved. TTA, 26 classes and label smoothing did not help them.

### 6th: Tropic Thunder

Tropic Thunder (antorsae, jpison, amezet, pavelgonchar) titled their writeup "no hand labels", and built the "Tropic Model" in about seven days.

![Tropic Thunder: a linear spectrogram with class 0's fixed window from 5906.25 Hz to 8250 Hz and 1.29 s cut out and resized, a second class with its own window, and a Mixover panel that keeps unknown classes masked](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-12.webp)

Their key move: for each of 26 classes, a **fixed time and frequency window** derived from that class's boxes (class 0, for example, spans 5,906.25 Hz to 8,250 Hz and 1.29 seconds), cut from a **linear** (not mel) spectrogram and resized to a fixed image. Each class becomes its own small image problem in which the network only sees the slice of sound where that species lives. A CoordConv-style frequency channel and Dropout2d on the input went in with it. Unknown classes were NaN and masked; Xeno-canto recordings served as weak negatives at 0.1. The loss was "masked Focal loss", which they call an accident ("BCE should work better"). **Mixover** mixed two crops with lambda drawn from a Beta(4, 4) and clipped to 0.2 to 0.8, uniting labels in a NaN-aware way, with class-balanced resampling. One 5-fold Tropic Model scored 0.961 private (0.956 public). The final rank ensemble was 97% Tropic Model and 3% SED models; the SED baseline alone scored 0.91760 public (0.92270 private). A second post by amezet adds that backbone diversity helped ("the more diversity we have, the better score we got") and that the team trained on twelve RTX 3090 and two RTX 2080 Ti cards.

### 7th and 8th: the hand-labellers with SED heads

![SHINO's 2,428 hand-labelled clips with the reported class counts s3 1,257, s12 520, s18 512, s6 97; Beluga and Peter's 3-channel trick stacking one 3-second chunk at 128, 192 and 256 mel bins](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-13.webp)

**Beluga & Peter** (gaborfodor, pestipeti) built an annotation app and labelled at scale. Their front end resampled to 32 kHz and cut 3-second chunks with a 1-second step; the **3-channel trick** rendered each chunk with `n_mel=(128, 192, 256)` and `n_fft=(1024, 1594, 2048)`, resized to one height and stacked like RGB, so the network sees fine pitch detail and fine time detail at once. Models: Beluga's PANN cnn14 from the Cornell Birdcall competition, plus EfficientNet-B0/B1/B2, DenseNet121, ResNet50, ResNeSt50 and MobileNetV3, all with an SED attention head. Augmentations: `np.roll`, audio mixup (weight 0.3 to 0.7, union labels) and SpecAugment; four folds of "10 epochs (15 with a higher probability of mixup)". Their score log is a hand-label story: the first batch of hand labels gave "0.93x" with a PANN ensemble; pseudo labels took a 0.950 ensemble to "0.96x". The final ensemble was "80+ models (all of them trained with 4-folds)".

**SHINO** (solo) hand-labelled 2,428 five-second chunks around TPs, multi-label, which took "about a week". The class counts expose a trap: s3 alone has 1,257 chunks, about half the set, while s6 has 97. Over- and undersampling to fix that made "the LB became worse". The best model was a PANNs DenseNet161 SED at 48 kHz, 256 mels (window 2,048, hop 512), trained with BCE focal loss and noise and masking augmentations over 5 stratified folds. One model scored 0.95548 public, 0.96300 private; the final was 15 models with focal, F-beta and resample losses. Pseudo labels did not work for him.

### 9th: Chris Deotte

Chris Deotte's writeup is titled "post-process LB 0.926 to LB 0.963", and that is the contribution. His model is a clean masked baseline: librosa mel at 32 kHz with 384 mels, random 384 x 384 crops (6.14 seconds, 20 Hz to 16 kHz) each containing at least 75% of a TP or FP box, an EfficientNet-B2 with global average pooling and 24 sigmoids, and a label vector of 24 targets plus 24 masks under masked BCE (times 24). Augmentation: CoarseDropout and brightness-contrast. Single model private 0.921, ensemble 0.926.

Then the post-processing: for each species, `new odds = factor * old odds`. He offers three ways to get the factors: the ratio of mean test-prediction odds to training odds (his choice), probing the leaderboard with a submission that sets one column to ones, or Table 2 of the hosts' paper. Single model 0.921 to 0.958; ensemble 0.926 to 0.963. A public [notebook](https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970) followed, and at least two teams below him (11th and 38th) report trying it.

### 10th: RNA

RNA (bigironsphere, solo, 35 submissions) named his loss **agnostic**: TP = 1, FP = 0, and every unlabelled entry set to 0.5 and neutralised in BCE. He reports "substantially better LB scores" than TP-only training (no numbers). Inputs were 5-second windows around boxes, jiggled by up to a second, as three mel channels (power 1, power 2, delta), into ResNeSt-50, ResNeSt-101 and EfficientNet-B1, plus a ResNeSt SED variant. He avoided SpecAugment, and one augmentation swapped the two halves of the clip. Pseudo labels were iterative and conservative: only frames with very high or very low ensemble probability became new TP or FP labels, "until each recording had at least 2 frames labelled". Inference: windows every 2.5 seconds, max per class.

### The best contrasting idea

If one idea from ranks 4 to 10 deserves to travel, it is **birdcall revenge's table**. Three stages, flat CV, a 0.107 jump in public score. It shows in one row why the top teams stopped trusting local validation.

## 9. Every other writeup

Sixteen more posts, grouped by approach, each with its own numbers.


**Classify the box, not the minute.** CPMP (11th) titled his post "the 0.931 magic explained": treat every TP and FP box as an image to classify. Crops are bounded by the box's own time and frequency limits, padded to 4 seconds, with a linear gradient along the frequency axis as positional encoding (his version of FreqConv), 26 species-by-song-type classes and masked BCE. Inference slides crops over each test minute and takes the max per class. The first submission scored 0.931, EfficientNet-B3 0.945; last-day models with external data reached 0.950 private but not on public. Noisy student and mean teacher "improved weaker models, not the best ones". **Is species id your target?** (14th, ks2019 and prateekagnihotri) pushed the idea to its limit: one *binary* EfficientNet-B0. Each crop spans one species' frequency range and twice its maximum duration, so the crop itself encodes which species is being asked about, and the network only answers yes or no. Inference averaged the top 3 probabilities per species. First single model 0.921 public (0.927 private); with pseudo labels and blending, 0.948 private. **YoonSoo** (32nd) made 24 frequency crops per clip from each species' band, fed them uncropped at inference, and pooled with global average pooling over positive values only. Unknown labels went through LSoft for three pseudo-label rounds, then two stages of LSEP (the Freesound 2019 rank loss). Validation on known labels "correlated with LB quite well"; 5-fold ensembling, oddly, made things worse. Single fold, 3 seeds: 0.927 public. **Victor Zaguskin** (38th) trained EfficientNet-B2 then B4 in TensorFlow on Kaggle TPUs in under three hours, masked BCE or focal on FP data and label smoothing 0.2 on TP, with mixup and cutmix. His ensemble was .912 private; multiplying s3 by 2.5 and s7 by 2 gave .93; adding Chris Deotte's post-processing gave 0.95467 private, after the deadline.

**Image classifiers next to SED.** かえる&Hiraiwa&修論 (16th; the title says 17th) ran two families side by side. The image family cropped log mel patches from boxes on the fly, resized from 244 to 456 pixels, into EfficientNet-B0 to B5 noisy-student weights with Gaussian noise, gain, pitch shift and horizontal flips, BCE focal loss and AdamW; stacking 8 of them gave 0.942 public. The SED family (PANNs head on EfficientNet or ResNeSt, eleven models by three members, mixup, TP-only or TP plus pseudo labels) "couldn't break 0.90", rank-averaged at 0.901 public. Miguel Pinto (27th) kept it simple with his [dl_pipeline](https://github.com/mnpinto/dl_pipeline) library: 32 kHz waveforms, 128 mels at hop 640 computed on GPU with [nnAudio](https://github.com/KinWaiCheuk/nnAudio), 128 x 1,024 crops around TPs, DenseNet121 with a fastai concat-pool head (dropout 0.8), single-label cross-entropy, pitch shift and mixup, on a GTX 1080 at about a minute per epoch. Inference tiles of width 64, 128 and 256 averaged: 0.925 to 0.928 public; final 0.932 public, 0.940 private.

**Teachers, students and co-teaching.** Ryan Epp (13th) wrote the clearest semi-supervised ladder: a **mean teacher** (a slowly averaged copy of the model supplies consistency targets on unlabelled crops) at 0.865, **co-teaching** (two networks each pick the low-loss samples the other trains on, but only pseudo labels may be ignored, never the TP/FP labels) at 0.906, heavy mixup (60% of batches, Beta(5, 5), OR-ed labels, on log mel only) at 0.940, and an ensemble of about 90 models by geometric mean at 0.943 public. Audio-domain mixup and plain noisy student "doesn't work very well". Vasiliy Kotov (21st) used co-teaching on the FP side: per batch, the 50% lowest-loss samples count double, 45% are ignored, and the 5% highest-loss get a flipped target. On TP data, LSoft with beta 0.7 on unconfident targets beat BCE (EfficientNet-B7 0.912 to 0.915 vs 0.895 to 0.900). His augmentations filtered and mixed frequency bands. Final 0.941 public, 0.944 private. 光速の寄せ (43rd) ran a resolution sweep that every spectrogram user should look at: with ResNeSt50, 751 time frames by 512 mels scored 0.823 and 1,501 by 64 only 0.692, so pitch resolution mattered far more than time resolution. He settled on 850 mels at 48 kHz, TP-only weak-label SED, a teacher-student second stage that gradually raised the share of model predictions for missing labels, and a framewise moving average (`cv2.blur` with a 31-frame kernel) that took EfficientNet-B3 from 0.785 to 0.840; ensemble 0.924 public.

**SED with large crops.** Exodia (33rd) trained an SED EfficientNet-B3 on random crops of one-ninth of a minute (60/9 seconds; 60/2 to 60/20 tried), with plain SGD at a learning rate of 0.15 ("lower LR hurt") and denoising at p = 0.1 as the only augmentation that worked; inference took the max over 17 half-overlapping windows. Best single model 0.919 public, 0.927 private. Pseudo labels in four variants and a class-3-specific model did not help.

**A different classifier, built fast.** The 18th-place post (team name blank, hengck23 per the leaderboard; the title says 19th) built a sliding-window classifier in 13 days: log mel with "modified PCEN denoising" (128 mels, 10-second clips of 128 x 938), a ResNet34 with the first max pooling removed and heavy dropout, TP and FP annotations under BCE, and separate validation losses for TPs and FPs. More FP augmentation (shift, flip, mixup, cut-and-paste) lowered the FP loss and lifted the leaderboard. Five-fold ResNet34: 0.937 public, 0.939 private; final ensemble 0.945 / 0.943. It ran on one workstation with two Quadro RTX 8000 cards.

**Representation learning.** Some Team Name (23rd, five members) gave every addition a number: supervised contrastive pretraining 0.81x to 0.85x, non-overlapping time cutmix to 0.88x, MixStyle (mixing feature statistics across samples, a domain-generalisation trick) to 0.89x, multi-scale inference with a per-class window size (class 3 calls last about 0.7 s, class 23 about 8 s) to 0.91x, positive and negative learning (a species with an FP and no TP in a recording is forced to 0) to 0.92x. Final 0.942 public, 0.943 private.

**Post-processing alone.** Random_prediction (25th) posted one trick: multiply s3 predictions by 1.5 (as probabilities, not logits). Their rationale: s3 is the most common species, so without loss masking it collects 0 targets next to other species' boxes and ends up under-scored. Private 0.933 to 0.941; the same trick on other classes did nothing.

**Posts without a method.** The 6th-place team's second post (amezet) adds the submission timeline, the SED baseline numbers and the hardware list quoted above. kingeee22's "My First Competition Medal" is a thank-you note: the team finished three places above its public rank and could not run a final submission because "the GPU quota was not enough". kmldas's "Top Solutions and Approaches" is a link index (it points to SidChin's teammate's [minimal notebook](https://www.kaggle.com/meaninglesslives/rfcx-minimal)).

![Technique matrix: the top ten teams against eight techniques, filled where used, x where tried and dropped, question mark where not stated, with N of 10 counts per row](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-14.webp)

**Pseudo labels: 8 of 10.** Framewise time output: 7 of 10. Mixup or cutmix: 7 of 10. Masking the unknowns: 6 of 10. Hand labels: 4 of 10. Per-species scaling or thresholds: 4 of 10, and three of those four (ranks 1, 3, 4) are the top four minus Seferbekov, who said afterwards that it was exactly what he missed. Pitch-position inputs and external audio: 2 of 10 each. Pseudo labels were too common to separate the leaders; test-prior correction was rare and concentrated at the top.

## 10. What did not work

Collected across all writeups, with who reported each:

- **Local validation as a model selector.** Watercooled (proxy CVs "no good correlation"), Seferbekov ("did not have high correlation"), birdcall revenge (CV flat while LB rose 0.107), かえる&Hiraiwa ("quite randomly w.r.t CV").
- **Object detection and raw-waveform models.** Watercooled (detection dropped at ">0.7" CV; Res1DNet, wav2vec), Hot Pursuit (1D convolutions).
- **Audio-pretrained PANN weights over ImageNet.** Hot Pursuit ("imagenet performs best"); SidChin found training without pretrained weights failed outright.
- **Pseudo-label rounds without real-label anchoring.** Seferbekov ("decreases after 2 or 3 rounds").
- **Pseudo labels at all, for some.** SHINO, Exodia, Some Team Name; SidChin and CPMP saw little gain on their best models.
- **Rebalancing by sampling.** SHINO (over and undersampling made the LB worse), while multiplying outputs worked.
- **Bigger encoders.** Hot Pursuit ("fat" encoders), RNA (ResNeSt101, EfficientNet-B3).
- **26 classes instead of 24.** birdcall revenge (no gain), though three other teams used 26.
- **A long SidChin list:** timeshift, distractor noises, PCEN, deltas, CQT, window-type TTA, manifold mixup, LSEP and asymmetric loss, a SIREN layer.
- **Noise injection and SpecAugment, in some pipelines.** 光速の寄せ (noise), Exodia (most augmentations), Vasiliy Kotov (SpecAugment, CBAM, hypercolumn heads); RNA avoided SpecAugment.
- **Self-supervised pretraining.** Some Team Name (autoencoders, GANs, SimCLR, COLA).

## 11. Lessons that transfer

1. **Decide what a missing label means before you pick a loss.** In RFCx it meant "unchecked", and no top-ten team trained on it as 0.
2. **Keep the time axis when the labels are local in time.** Pooling only over pitch (1st) or training on labelled frames (5th) lets a two-second box supervise two seconds, not a minute.
3. **Anchor self-training with real labels.** Half the batch from human-checked boxes (2nd), a pool of teachers sampled per epoch (1st), or conservative thresholds (10th): every working pseudo-label loop had a brake.
4. **When train and test priors differ, fix the ranking afterwards.** Per-species odds or power scaling was worth +0.037 for 9th and was the one thing 2nd place said he lacked. Read the hosts' papers.
5. **An hour of listening can beat a week of tuning.** 100 hand-labelled recordings put 3rd place above 0.9 public; four of the top eight hand-labelled.
6. **Give a spectrogram CNN its pitch back.** A 0-to-1 frequency channel or per-class frequency crops (2nd, 6th, 11th, 14th) encode the fact that height means species.

**If you enter a competition like this:**

- Listen to ten training recordings with their boxes drawn; count the unlabelled calls.
- Write the loss with an explicit mask from day one; make "unknown" a third label state.
- Check whether any proxy validation tracks the public score; if none does, budget your daily submissions as experiments.
- Search for the hosts' published papers and the label distribution they report.
- Fit per-class scaling factors (odds or power) and test them on the leaderboard early, not on the last day.
- If hand labelling is allowed, label 100 recordings and measure before committing a week.

## References

### Competition

- [Rainforest Connection Species Audio Detection, competition overview](https://www.kaggle.com/competitions/rfcx-species-audio-detection)
- [Evaluation page (LWLRAP definition)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/overview/evaluation)
- [Data page (train_tp.csv, train_fp.csv)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/data)
- [Forum thread: hand-labelled species allowed (197735)](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/197735)
- [Hosts' paper, Ecological Informatics 2020 (Table 2 used for the test prior)](https://www.sciencedirect.com/science/article/pii/S1574954120300637)
- [Hosts' related paper in Applied Acoustics (cited by 11th place)](https://www.sciencedirect.com/science/article/abs/pii/S0003682X20304795)

### Writeups by rank

- 1st, Watercooled: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution)
- 2nd, Selim Seferbekov: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution)
- 3rd, SidChin: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution)
- 4th, Hot Pursuit: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb)
- 5th, birdcall revenge: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat)
- 6th, Tropic Thunder: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l), [second post by amezet](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220981)
- 7th, Beluga & Peter: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter), [annotation app thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220305)
- 8th, SHINO: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/shino-8th-place-solution)
- 9th, Chris Deotte: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb)
- 10th, RNA: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup)
- 11th, CPMP: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/cpmp-11th-place-the-0-931-magic-explained-image-cl)
- 13th, Ryan Epp: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/ryan-epp-13th-place-solution-mean-co-teachers-and-)
- 14th, Is species id your target?: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/is-species-id-your-target-14th-place-solution-bina)
- 16th, かえる&Hiraiwa&修論: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hiraiwa-17th-place-solution)
- 18th, hengck23: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/completed-rank-19th-solution-in-13-days-lb-0-937-0)
- 21st, Vasiliy Kotov: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/vasiliy-kotov-21st-place-solution-fp-co-teaching-w)
- 23rd, Some Team Name: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/some-team-name-23rd-place-solution-supervised-cont)
- 25th, Random_prediction: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/random-prediction-s3-class-postprocessing-0-008-on)
- 27th, Miguel Pinto: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/miguel-pinto-27th-place-simple-solution-0-932-publ)
- 32nd, YoonSoo: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/yoonsoo-32nd-place-solution-what-worked-for-me)
- 33rd, Exodia: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/exodia-33rd-place-solution-sed-model)
- 38th, Victor Zaguskin: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/victor-zaguskin-38-place-writeup-image-classificat)
- 43rd, 光速の寄せ: [Kaggle writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/43rd-place-solution)
- Unranked, kingeee22: ["My First Competition Medal (Top 7%)"](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220458)
- Unranked, kmldas: ["Top Solutions and Approaches: Rainforest Audio Detection"](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220339)

### Code

- [torchlibrosa STFT (1st place front end)](https://github.com/qiuqiangkong/torchlibrosa/blob/master/torchlibrosa/stft.py)
- [meaninglesslives, RFCx minimal notebook (3rd place teammate)](https://www.kaggle.com/meaninglesslives/rfcx-minimal)
- [Extra labels for RFCx (3rd place)](https://www.kaggle.com/dicksonchin93/extra-labels-for-rcfx-competition-data) and [Eleutherodactylus frogs re-upload](https://www.kaggle.com/dicksonchin93/eleutherodactylus-frogs)
- [trtd56/RFCX (5th place)](https://github.com/trtd56/RFCX)
- [amezet/kaggle_rfcx (6th place)](https://github.com/amezet/kaggle_rfcx)
- [shinoda18 rainforest data (8th place)](https://www.kaggle.com/shinoda18/rainforest-data)
- [cdeotte, Rainforest post-process notebook (9th place)](https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970)
- [reppic, Mean teachers find more birds (13th place)](https://www.kaggle.com/reppic/mean-teachers-find-more-birds)
- [MPGek/mpgek-rfcx-species-audio-detection-public (21st place)](https://github.com/MPGek/mpgek-rfcx-species-audio-detection-public)
- [dathudeptrai/rfcx-kaggle (23rd place)](https://github.com/dathudeptrai/rfcx-kaggle)
- [mnpinto/dl_pipeline (27th place)](https://github.com/mnpinto/dl_pipeline) and [nnAudio](https://github.com/KinWaiCheuk/nnAudio)
- [vzaguskin, TPU EfficientNet-B2 with FP (38th place)](https://www.kaggle.com/vzaguskin/training-rfcx-tensorflow-tpu-effnet-b2-with-fp)
- [lRomul/argus-freesound losses.py (Lsoft)](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py)
- [trent-b/iterative-stratification](https://github.com/trent-b/iterative-stratification)
- [PANNs, audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [RFCx SED model starter notebook](https://www.kaggle.com/gopidurgaprasad/rfcx-sed-model-stater)
- [Theo Viel's npz dataset thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/198048)

### Papers and other sources

- [CoordConv (Liu et al., 2018)](https://arxiv.org/abs/1807.03247)
- [ReXNet (Han et al., 2020)](https://arxiv.org/abs/2007.00992)
- [mixup (Zhang et al., 2017)](https://arxiv.org/abs/1710.09412)
- [SpecAugment (Park et al., 2019)](https://arxiv.org/abs/1904.08779)
- [FMix (Harris et al., 2020)](https://arxiv.org/abs/2002.12047)
- [SpecMix, DCASE 2019 technical report (Bouteillon)](http://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Bouteillon_27_t2.pdf)
- [FSD50K on Zenodo](https://zenodo.org/record/4060432)
- [Dryad frog dataset used by 3rd place](https://datadryad.org/stash/dataset/doi:10.5061/dryad.c0g2t)
- [Noisy Student (Xie et al., 2019)](https://arxiv.org/abs/1911.04252)
- [Co-teaching (Han et al., 2018)](https://arxiv.org/abs/1804.06872)
- [Supervised Contrastive Learning (Khosla et al., 2020)](https://arxiv.org/abs/2004.11362)
- [MixStyle (Zhou et al., ICLR 2021)](https://openreview.net/pdf?id=6xHJ37MVxxp)
- [ResNeSt (Zhang et al., 2020)](https://arxiv.org/abs/2004.08955)
- [LSEP discussion, Freesound 2019 3rd place](https://www.kaggle.com/c/freesound-audio-tagging-2019/discussion/97926)
- Related posts in this series: [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work), [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions), [Freesound Audio Tagging 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions), [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions). Coming in this wave: the Cornell Birdcall Identification and BirdCLEF 2021 posts.
