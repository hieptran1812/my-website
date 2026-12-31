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
readTime: 61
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

**There was no validation set that worked.** Because train and test were labelled differently, no split of the training data looked like the test data. Watercooled tried proxies (count the top 3 predictions as true when computing the metric; compute AUC only on the labelled segments) and found "no good correlation that we could find to the public LB". Selim Seferbekov (2nd): "Local validation did not have high correlation with the public leaderboard." The public leaderboard became the only honest signal, and five submissions a day a scarce research budget. One exception appeared later and matters: after hand labelling 100 recordings, the 3rd-place team reported local scores that "somewhat correlates with the public lb". Validation failed on the labels as shipped, not necessarily on repaired ones.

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
| 5 | birdcall revenge | 0.96879 | 7 | 3-stage SED | loss only on labelled 8 s windows (+1 / -1), team-ensemble relabels | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat) |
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

![Rank 1 teacher pool: one training minute, three stage-1 teachers that disagree slightly about one species over time, and a student that draws a different teacher row each epoch, with real labels at weight 1.0 and pseudo labels at 0.3 to 0.5](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-15.webp)

The comment thread under [the winning writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220563) adds what the writeup left out. Dieter (christofhenkel) says backbones behaved very differently: "B0 worked best within the efficientnet family as larger versions overfit quickly", and the SE-ResNeXt and MobileNet went in "rather for diversity than for their performance". Psi (philippsinger) gives the only compute figure the team published: "The weak label models fitted really quickly, the data is quite small. I fitted ~40 in 24 hours on 3 GPUs." That is 72 GPU-hours for 40 models, about 1.8 GPU-hours each by my arithmetic. The code is plain PyTorch with a custom loop, mixed precision and multi-GPU data parallelism, with experiments tracked in neptune.ai. No single-best-model score was ever published, although a reader asked for one.

Two details of the label mix are easy to miss. The pseudo labels for the weak models were not raw teacher outputs: the team scaled them to its "expected true distribution" first, the same correction used at test time. And only hand labels that were TPs, or FPs spanning a full 60 seconds, were used for those models, because a partial FP cannot tell a clip-level model that a species is absent from the minute. In the writeup the team also reports that species 2 could be heard in the background of several recordings in places labelled FP; in the comments the 3rd-place team confirms it and says treating those as positives improved both CV and leaderboard. An FP box means "this flagged event is not species X", and that is weaker than "species X is inaudible here".

**Assessment.** The pool of teachers is a cheap form of label smoothing with structure: where the teachers agree the student gets a consistent target, and where they disagree the target changes between epochs, so no single error can be memorised. It costs a bag of stage-1 models that the team needed for the ensemble anyway. The evidence is weak, though. No run compares one fixed teacher against the pool, and the weak family was never scored alone. Seferbekov reached 0.97831 with one evolving ensemble, so the pool is not necessary; what both teams share is a brake on self-reinforcing errors. For real work, sampling among teachers is worth copying when you already have several models, and not worth training 40 for.

**Augmentation and hand labels.** Mixup "with lambda=3", SpecAugment, gaussian noise and coarse dropout, all on the GPU. Some models used hand labels: "adding TP labels for species 18 gave a substantial boost to LB score" (no number).

### The post-processing that closed the gap

The final piece is the toy from section 3 at full scale. By probing the public leaderboard, the team "extracted a test label distribution which was aligning well with a previous research paper from the hosts" ([the hosts' 2020 paper in Ecological Informatics](https://www.sciencedirect.com/science/article/pii/S1574954120300637)). They then rescaled each species, either linearly (`species_probas *= factor`) or by a power (`species_probas **= factor`), so that the distribution of each recording's top-3 predictions matched that estimate, with an average of three labels per row. A last refinement concerned how many species a recording holds. Using the sum of the model's probabilities in each row, they estimated how many test recordings have a top set of 1, 2, 3 or more species, and fitted the per-species factors so that the predictions matched that count distribution as well, "by minimizing the total sum of the errors". The count estimate is a second target for choosing the factors; nothing in the writeup says they edited individual rows by hand.

![Before and after bars for test-prior correction: Chris Deotte's single model 0.921 to 0.958 and ensemble 0.926 to 0.963, Hot Pursuit's s3 and s18 multipliers 0.915 to 0.938, Random_prediction's s3 times 1.5 from 0.933 to 0.941](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-7.webp)

Watercooled published no before/after number for this step; the chart collects three teams that did. Chris Deotte (9th) took his ensemble from 0.926 to 0.963 private, +0.037, with per-species odds scaling alone. Hot Pursuit (4th) got 0.915 to 0.938 private from two class multipliers. Random_prediction (25th) got +0.008 from multiplying one species by 1.5.

The team was explicit about how much this mattered. Pascal Pfeiffer (ilu000) wrote that without post-processing "the score would be significantly lower" and that "all high scores include some sort of technique that draws the predictions closer to the expected test label distribution". Psi added why they could not quote a clean before/after number: the pseudo labels already carried the correction, so "the final dist is already biased towards that". He also wrote that the paper puts species 3 in about 90% of the data, so under-predicting it hurts badly, and that hand labelling everything moves a model towards the test distribution by itself. Two outside measurements bound the value of the paper's table: another competitor, Giba, reported that applying it to his best model "boosted to 0.961 Private", and Chris Deotte computed that his final submission would have scored 0.970 private with the paper's prior instead of 0.963 with his own estimate ([thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220389)).

**Assessment.** This is the part of the win that was competition-specific, and the part with the most leverage. It exploits two facts at once: the metric only ranks species within a row, and the test set was labelled more densely than train. Probing the public leaderboard for the distribution is legal but works only because public and private were drawn alike, which the near-identical rankings in section 4 confirm. In a deployed monitoring system there is no leaderboard to probe; the transferable version is to label a small random sample of production audio and fit the per-class factors to it.

**Three months later, the same team in BirdCLEF 2021** (second place, [their code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place), MIT licence, and a [paper](https://arxiv.org/abs/2107.07728)) shows which habits survived. GPU-side mel spectrograms and mixup carried over. The masked loss did not: BirdCLEF's labels were weak rather than partial, and they trained on 30-second crops with plain BCE, rating weights and label smoothing. They switched from torchlibrosa to torchaudio for numerical stability under mixed precision, percentile thresholds replaced per-species scaling, and pseudo tagging "could not improve our blends". That is the clearest evidence that the RFCx recipe was a response to RFCx's labels, not a house style. No RFCx code was ever released by the team, and I found no public reimplementation.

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
| Decision | Per-species linear or power scaling to an LB-probed distribution that matched the hosts' paper, with a per-row species-count distribution as a second fitting target | final private 0.98189 |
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

He also checked that the network actually uses the channel. A competitor asked in the [comment thread](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220760), and Seferbekov evaluated one checkpoint twice, with the channel intact and with it zeroed (log loss, lower is better):

| frequency channel | FP crops | TP crops |
|---|---|---|
| intact | 0.1588 | 0.0517 |
| zeroed | 0.1965 | 0.3456 |

![Rank 2 check of the frequency channel on one checkpoint: zeroing it raises log loss on FP crops from 0.1588 to 0.1965 and on TP crops from 0.0517 to 0.3456](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-18.webp)

Removing the channel makes the TP loss about 6.7 times worse and the FP loss about 1.24 times worse. That proves the trained network depends on it; it does not prove the channel adds that much, because a network trained without it would learn to read pitch some other way. The fair ablation is the retrain, and its result was "only slightly improved results on the LB".

The same thread supplies the loss, a few lines that are the whole masked-BCE idea ([comment in thread 220760](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220760); forum post, no licence stated):

```python
class BCEMasked(nn.Module):
    def forward(self, inputs, targets, mask=None):
        bce_loss = binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        if mask is not None:
            bce_loss = bce_loss[mask > 0]
        return bce_loss.mean()
```

`reduction='none'` keeps one loss value per species so the boolean index can discard the unchecked ones before averaging. His example: an FP for `s0` has `mask = [1, 0, ..., 0]` and all-zero targets, so only the first element counts. For pseudo-label training his 4-second models predicted 113 frames per clip at the 0.5-second step. When a TP or FP crop was drawn, the loader cropped randomly around the box centre, picked the nearest pseudo-label frame (at most 0.25 s away) and overwrote the boxed species with the human label; otherwise it took one of the 113 frames at random.

Other numbers from the thread: a single 4-fold model scored 0.97 public and a single checkpoint about 0.968; ReXNet-200 took about one minute per epoch, so 60 epochs is about an hour per fold by my arithmetic. SED heads lost for him, because "pseudo-labeling did not work that well for SED models", and mining only confident pseudo labels with loss masking "was much worse than soft labels", which he attributes to the metric. Summing two soft labels under mixup, per the writeup, hurts FP log loss a little and raises TP recall a lot.

**The rest of the recipe.** Log mel at the original sample rate, 256 mel bins, hop 512, FFT 4096, plus the FreqConv channel. ReXNet-200 and EfficientNet-B3 on 4-second crops, ReXNet-150 and EfficientNet-B1 on 8-second crops ([ReXNet paper](https://arxiv.org/abs/2007.00992)), 4 folds each, "simple classification models (24 binary classes)". Stage 1 augmentation: time warping, random frequency masking *below and above* the box, gaussian noise, volume gain, and spectrogram mixup with "constant alpha (0.5) and hard labels with clipping (0,1)", masks added. Training: "60 epochs (around 200 batches in each epoch) with CosineLR and AdamW", with no best-checkpoint selection. Inference: 0.5-second sliding window, max over the minute, average across 4 models x 4 folds. **No post-processing.**

### Where he disagreed with the winner, and what he missed

Watercooled and Seferbekov agree on the first move (mask the unknowns) and disagree on the second. Watercooled kept many teachers and sampled one at a time; Seferbekov kept one evolving ensemble and anchored it with real boxes.

The gap between them (0.00358) has a candid explanation in his own post. After the deadline he found that his best-CV models (val AUC 0.999, log loss 0.03) scored only 0.95 on the leaderboard, yet "can be easily improved with postprocessing to 97x-98x range". "I did not know about the paper and lacked this useful information about the dataset."

His comments put a number on it. Applying Deotte's post-processing to three of his own submissions took them "950 -> 978 / 960 -> 980 / 976 -> 982" ([thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220389); split not stated), and asked what his final score would have been, he answered "982-983 depending on submission". The top of that range is above the winner's 0.98189. It is a post-deadline estimate, so it is not a ranking, but it says the two models were roughly equal and the correction decided first place.

**Assessment.** Soft pseudo labels plus real-label resampling is the most portable recipe in the top ten: it needs no hand labelling, no leaderboard probing and no knowledge of the test prior, and it took a solo competitor from 0.86 to 0.96. Its weak point is that the stopping rule was the public score. Without a leaderboard you would need a small exhaustively labelled holdout to know when a round stops helping. His GitHub profile has no repository for this competition, so the code above is all there is.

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

Their first observation is the same as everyone's: no working validation on the labels as shipped, and "many unlabeled samples both in and out of the range of t_min and t_max labels given in train_tp.csv". Their experiment was cheap and decisive: hand-label 100 recordings and see. "After labeling 100 recording ids I could already get a > 0.9 public lb score." So they relabelled all of `train_tp` (around 1.3k recording ids by the writeup's count; the released files cover 1,121 recordings), part of `train_fp` ("helped the score but only minimally so I stopped at one point"), removed some suspicious TPs, and reached **0.970 public with a single model**.

![Rank 3 before and after: the same training minute with one TP box as given, then six boxes after hand relabelling with one row flagged noisy, and the score ladder from 100 relabelled recordings to the full set](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-9.webp)

They also searched for the hosts' paper, found "one dataset with species in this competition with a proper license" (a [Dryad frog dataset](https://datadryad.org/stash/dataset/doi:10.5061/dryad.c0g2t)), and hand-labelled that too.

### Trust the positives, doubt the negatives

Hand labels are not perfect either; some recordings are labelled completely, others only partly. SidChin flagged each recording as noisy or non-noisy by how complete its labels were. Non-noisy rows get ordinary BCE. Noisy rows get **Lsoft**, a softened loss from the Freesound 2019 winner ([argus-freesound](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py)) that blends the given label with the model's own prediction, so a confident model is not punished hard for disagreeing with a doubtful label. Their twist: "Lsoft loss was modified to be applied only to nonpositive samples, as I was confident in my manual labels". A 1 they drew themselves is trusted; a 0 in a half-labelled row is doubted. Under mixup, the noisy flag of the mix is the max of the two.

The team released its labels as [a Kaggle dataset](https://www.kaggle.com/datasets/dicksonchin93/extra-labels-for-rcfx-competition-data) (CC BY 4.0), so the work can be measured. The counts below are my analysis of the CSV files, not figures the team published:

| file | label rows | recordings | distinct species per recording | recordings with s3 |
|---|---|---|---|---|
| extra_labels_v1 | 2,999 | 350 | 2.79 | 233 |
| extra_labels_v7 | 8,647 | 1,121 | 3.55 | 896 |
| extra_labels_v9 (final) | 8,716 | 1,121 | 3.62 | 898 |

The relabelled train set holds about 3.6 species per recording and has s3 in 80% of them (898 of 1,121), far closer to the dense test labelling than a handful of boxes. That is a plausible reason a hand-labelled solution needed almost no prior correction. It also shows that these are not tight boxes: in v7 the median span is 4.0 s, 39% of rows last 10 s or more, and many cover the whole minute. The labels were improved over several passes; the dataset notes describe fixing species-15 errors that were really species 12, and removing false TPs with the help of `train_fp`. About 400 recordings carry the noisy flag. The hosts changed their ruling during the competition: a November statement said hand labelling was not permitted, and on 7 January [the thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/197735) reversed it.

The negative-only Lsoft is short enough to read ([writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution); no licence stated):

```python
with torch.no_grad():
    negative_indexes = (y_true == 0).nonzero().squeeze(1)
    y_true_update = y_true
    y_true_update[negative_indexes[:,0], negative_indexes[:,1]] = (
        y_true_update[negative_indexes[:,0], negative_indexes[:,1]] * beta +
        (1 - beta) * y_pred[negative_indexes[:,0], negative_indexes[:,1]])
loss = F.binary_cross_entropy(y_pred, y_true_update)
```

It finds every cell whose target is 0, moves that target a fraction `1 - beta` of the way towards the model's own prediction, and computes ordinary BCE. Ones are untouched. The value of `beta` is not published.

Teammate meaninglesslives published a [single-architecture notebook](https://www.kaggle.com/code/meaninglesslives/rfcx-minimal) with a public score of 0.966: a ResNeSt-50 initialised from a Cornell Birdcall checkpoint, 5-second crops, 128 mels, BCE with positive weight 4 on species 3, sampling inversely to species frequency and six epochs. One line carries a good idea: species labelled elsewhere in the same recording, but outside the crop, get a soft target of 0.2 instead of 0. Another is odd: with probability 0.25 the code replaces the whole waveform with a click track of the detected beats, which discards the audio; I would not copy it.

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
| Observation | No working validation on the shipped labels; many unlabelled calls inside and outside TP ranges | not stated |
| Experiment | Hand-label 100 recordings | "> 0.9 public lb score" and a local CV that "somewhat correlates with the public lb" |
| Decision | Relabel all of train_tp, part of train_fp, flag rows noisy or non-noisy | single model 0.970 public with extra labels |
| Decision | Add a licensed external frog set found through the hosts' paper, hand-labelled | not stated |
| Experiment | 5-second audio for train and predict, iterative-stratified folds by recording | better "on both public lb and local validation"; no numbers |
| Decision | BCE on confident rows, Lsoft on negatives only for noisy rows | not stated |
| Evidence | Pseudo labels gave little | "I didn't get much boost from pseudo labels" |
| Decision | Species 3 set to 1 above 0.95 | "boosted the score slightly"; final private 0.97665 |

**Assessment.** Hand labelling is the only strategy here that leaves a better dataset behind, and it bought two things no loss function could: denser targets and a validation signal. The price is domain listening time for 1,121 recordings, which scales linearly and does not transfer to a corpus a thousand times larger. In a real monitoring project I would still start this way, on a few hundred randomly chosen minutes, and use them as the test-like holdout that this competition never had.

### Where they disagreed with the top two

Watercooled and Seferbekov let models fill the blanks; SidChin let a person fill them, with a model at their elbow. As training targets, pseudo labels gave them little. As a labelling aid they were central: "I could label 300 recording ids in a day :), referring to pseudo labels helped a lot too". The comments describe the setup, which needed no custom tool: a notebook drawing the 60-second spectrogram with the original TP and FP boxes, an audio player, and the unaggregated 5-second pseudo-label predictions of an ensemble. The hours moved from GPU to human, and the model decided where the human looked.

## 8. Ranks 4 to 10

### 4th: Hot Pursuit

Hot Pursuit (ybabakhin, kupchanski, pavel92) built a three-stage pipeline and reported the gain of each stage, which makes it the best-measured solution in the competition.

![Hot Pursuit public LB by stage: 0.909 without balancing, 0.940 with s3 and s18 multipliers, 0.957 best SED single model, 0.965 ensemble, 0.969 with segmentation polish, with private scores beside them](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-10.webp)

**Stage 1** trained SED models (EfficientNet-B1 and B3) on TP labels only, split into 26 classes, one per species and song type (two species have two song types). A **SED** (sound event detection) model outputs a score for every short frame as well as for the whole clip, so it can say *when* a species calls. The biggest single step came from outside the network: "class balancing multipliers for 3rd and 18th class" lifted public from 0.909 to 0.940 (private 0.915 to 0.938). **Stage 2** used the SED framewise outputs as pseudo labels for TP recordings (out of fold), FP recordings and the test set, soft at 0.9, adding "random 2000 samples from FP pseudolabels for each fold". On those labels they trained SED models (EfficientNet-B0/B1, MobileNetV2, DenseNet121, with a modified LSEP ranking loss) and plain classifiers (EfficientNet-B1, ResNet34, SE-ResNeXt50) pre-trained on test pseudo labels. A CutMix pasted TP regions into random times of other recordings, used in stage 1 and for the plain classifiers. The best SED single model reached 0.957 public (0.963 private), the stage-2 ensemble 0.965 (0.969). SED test-time augmentation averaged over crop lengths of 2, 5, 10, 20, 30 and 60 seconds.

**Stage 3** is the unusual part: single-class semantic segmentation models for classes 3, 11 and 18, used to "polish" scores: `class_score * (1 + 0.1 * num_instances)` if the segmenter found instances, else `class_score * 0.9`. That took public to 0.969 (private 0.971). ImageNet weights beat audio-pretrained PANN weights; "fat" encoders, focal loss with a soft penalty, multiclass segmentation and raw-audio 1D convolutions did not help.

A third member of the team, Kupchanski, released [the team code](https://github.com/kupchanski/kaggle-RFCX-competition) in April 2021. It carries no licence, so what follows is described, not quoted, and it is a working dump whose notebooks do not all correspond to the final submission. Three things in it go beyond the writeup:

- The SED loss applies the stable LSEP ranking loss twice, once to the attention-pooled clip logit and once to the maximum over frames, with equal weights. Ranking losses suit a metric that only reads order.
- The stage-2 notebook mixes TP pseudo labels with 2,000 FP and 200 test pseudo samples per fold, and a custom "BatchMixer" overlays two spectrograms only for species pairs whose frequency bands do not overlap, using a hand-built table, so a mix never hides one labelled call under another.
- The repository ships a file of 193 extra species-3 boxes on 84 recordings. Its origin is not stated; the integer-second onsets and fixed band suggest hand annotation, but that is my inference. The writeup does not mention it.

The blending notebook also shows hand-tuned column multipliers (1.5 on s1, 2.5 on s18) and a rule setting s3 to 1 above 0.56. Which cell produced the final file is not recorded, so these are not the writeup's "class balancing multipliers", whose values were never published. In the comments the team adds that segmentation was tried for every class and most trained with poor overlap or lowered the score.

**Assessment.** The stage numbers make the order of value plain: the two-class rescaling gave +0.031 public (0.909 to 0.940), better models and pseudo labels +0.025 more (to 0.965), and segmentation +0.004 (to 0.969). The segmentation polish is clever and expensive, and its hand-set factors 1.1 and 0.9 are fitted to one leaderboard. Compared with Watercooled, who fitted factors for all species to an estimated distribution, fixing two classes by hand captured a large share of the same effect.

### 5th: birdcall revenge

birdcall revenge (aerdem4, takamichitoda, kuto0633) trained a ResNet18 SED model in three stages on Theo Viel's preprocessed 32 kHz, 128-mel arrays (each minute a 128 x 3,751 image, cut into 512-pixel windows).

Stage 1 trained on TP plus 30 sampled FP recordings with clip-level labels. Stage 2 changed the loss so that **only windows that carry a label count**. The frame annotations are collapsed to one label per species per 512-frame window (about 8 s): a window holding a TP box is a positive, one holding an FP box a negative, and a window with neither contributes nothing. The loss is applied to the window's attention-pooled clip output, not frame by frame, and Toda calls it weak-label training in the comments. It is the winner's mask at window resolution. Stage 3 retrained on a **team-ensemble relabelling**, again per window: where at least the team's threshold of 0.5 was exceeded the cell became a soft positive (loss weighted 0.5), and low scores were *not* used as soft negatives ("Don't use soft negative"). Stages 2 and 3 were 5 epochs each, with "last layer mixup".

![Rank 5 mechanism: a minute cut into 8-second windows, each window holding one label per species (positive, negative or no loss) applied to the window's clip output, with the stage table of flat CV and rising leaderboard scores](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-17.webp)

The table in the figure is the most instructive in the competition. CV went 0.7889, 0.7766, 0.7887: flat. Public went 0.842, 0.874, 0.949; private 0.865, 0.878, 0.951. That CV was measured against the original TP labels only. Measured against the stage-3 relabels it was 0.9621, which the writeup calls near the leaderboard: the validation labels, not the idea of validation, were at fault. Those 0.949 and 0.951 are Toda's single model; the team's 0.96879 is an ensemble. Teammate aerdem4 explains in the comments that he trained a Vision Transformer and a WaveNet over ResNet features separately for each class on that class's frequency band, aligned the mean and spread of his logits to Toda's and set blend weights from per-class AUC. Label smoothing did not help Toda, though it did help teammate kuto; TTA and 26 classes did not.

Toda's part of the work is public in [trtd56/RFCX](https://github.com/trtd56/RFCX), with internal team notes in Japanese. It has no licence, so here is the core of the loss as pseudocode, paraphrased from the training notebook:

```python
# per batch: tensors of shape (windows, species)
pos = any_frame_is_tp | (pseudo_label > 0)     # collapsed over the window
neg = any_frame_is_fp
focal = (1 - sigmoid(clip_logit)) ** 2         # positives only
pos_loss = sum(bce(clip_logit, 1) * pos * focal)
neg_loss = sum(bce(clip_logit, 0) * neg)
loss = 2 * pos_loss / count(pos) + neg_loss    # unlabelled cells appear nowhere
```

`any_frame_is_tp` is the collapse step; `focal` down-weights positives the model already gets; dividing by the number of positives keeps the positive term stable when a batch has few. The focal term and the factor 2 are in the repository but not in the writeup's description. The network is small: a timm ResNet18 with its last two layers cut, mean over frequency, and two 1-D convolution heads for class scores and attention, trained on Google Colab.

The team notes are a rare record of traps. Each change below was applied to the stage-3 model, and several raise CV while lowering the leaderboard:

| change | CV | public LB |
|---|---|---|
| base, positive-only pseudo labels | 0.9260 | 0.903 |
| plus pseudo negatives below 0.01 | 0.9446 | 0.878 |
| mixup | 0.9346 | 0.912 |
| mixup with tuned alpha | 0.9412 | 0.868 |
| focal loss with tuned alpha | 0.925 | 0.869 |
| pseudo labels only from TP recordings | 0.8999 | 0.840 |

Source: the `docs` folder of the repository. Pseudo negatives add 0.019 to CV and cost 0.025 on the leaderboard, because the CV labels were themselves pseudo labels: the model got better at agreeing with its teacher. Pseudo positives needed at least 3 of 5 fold models above 0.5; three label cycles helped and a fourth did not; a 256-frame window was worse than 512 (0.921 against 0.936). Among single models a ResNet18 was best at 0.942, ahead of ResNeSt-50 (0.935), DenseNet121 (0.926) and EfficientNet-B0 (0.922), and a plain mean of the four starred models (0.941) did not beat it.

**Assessment.** The gain comes from the labels, not the network: the same small backbone moves 0.107 public across stages. The design is fragile in one way the table shows clearly, since any selection against pseudo-labelled validation rewards self-agreement. The window-level mask is simpler than the winner's frame mask and reached a strong single model, which suggests time resolution finer than the window mattered less than not inventing negatives.

### 6th: Tropic Thunder

Tropic Thunder (antorsae, jpison, amezet, pavelgonchar) titled their writeup "no hand labels", and built the "Tropic Model" in about seven days.

![Tropic Thunder: a linear spectrogram with class 0's fixed window from 5906.25 Hz to 8250 Hz and 1.29 s cut out and resized, a second class with its own window, and a Mixover panel that keeps unknown classes masked](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-12.webp)

Their key move: for each of 26 classes, a **fixed time and frequency window** derived from that class's boxes (class 0, for example, spans 5,906.25 Hz to 8,250 Hz and 1.29 seconds), cut from a **linear** (not mel) spectrogram and resized to a fixed image. Each class becomes its own small image problem in which the network only sees the slice of sound where that species lives. A CoordConv-style frequency channel and Dropout2d on the input went in with it. Unknown classes were NaN and masked; Xeno-canto recordings served as weak negatives at 0.1. The loss was "masked Focal loss", which they call an accident ("BCE should work better"). **Mixover** mixed two crops with lambda drawn from a Beta(4, 4) and clipped to 0.2 to 0.8, uniting labels in a NaN-aware way, with class-balanced resampling. One 5-fold Tropic Model scored 0.961 private (0.956 public). The final rank ensemble was 97% Tropic Model and 3% SED models; their 30-model SED ensemble (EfficientNet-B0 to B4, five folds) scored 0.91760 public (0.92270 private). A second post by amezet adds that backbone diversity helped ("the more diversity we have, the better score we got") and that the team trained on twelve RTX 3090 and two RTX 2080 Ti cards.

The team's [repository](https://github.com/amezet/kaggle_rfcx) holds no code, only three images: a submission history and the two final blend schemes, block by block. Selected submission 2, the one that scored, is a weighted rank average of image-model blocks plus the SED ensemble:

![Rank 6 ensemble blocks by private score: blocks trained with pseudo labels sit mostly near 0.96, the 30-model SED block at 0.923, and the full rank blend at 0.96839](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-19.webp)

Selected submission 1 used 15% SED instead of 3.1% and scored 0.96763 private. So the "97% Tropic Model" is dozens of models across EfficientNet, DenseNet, DPN, ReXNet, RegNet, ResNeSt, MobileNet and more, not one model with a garnish. The blocks also show what pseudo labels and mixup did, loosely: blocks with both sit between 0.953 and 0.963, mixup-only EfficientNet-B3 is at 0.938, and one block with neither is at 0.957, so the blocks differ in too much else to call it an ablation.

antorsae did post one controlled comparison in the comments, a 5-fold EfficientNet-B3 with and without the Xeno-Canto external data, "all other params being equal": 0.903 and 0.903 without, 0.937 and 0.928 with. The two columns in [his screenshot](https://i.imgur.com/PCyPUfA.png) are unlabelled; they read as private and public. Weak negatives from another recording source are worth +0.034 and +0.025 there, one of the largest measured data effects in the competition.

The coordinate channel is a few lines in the writeup (no licence stated):

```python
def forward(self,x):
    bs,_,freq_bins,time_bins = x.size()
    coord = torch.linspace(-1,1,freq_bins,dtype=x.dtype,device=x.device).view(1,1,-1,1).expand(bs,1,-1,time_bins)
    if a.coord: x = torch.cat((x,coord),dim=1)
    x = self.do(x)   # nn.Dropout2d
    return self.trunk(x)
```

It builds a ramp from -1 at one end of the frequency axis to 1 at the other, repeats it across time, concatenates it as a channel and applies `Dropout2d`, which drops whole channels, before the backbone. MixOver merges labels with three rules, 1 + unknown = 1, 0 + unknown = unknown and 0 + 0 = 0: a mix containing a known call is positive, but one known absence cannot vouch for the unknown half. In the comments the team confirms FP cells are masked the same way as TP cells. No ablation of the channel or the per-class crop was published, and a question about image size went unanswered.

**Assessment.** Per-class crops turn a 24-label problem with holes into 26 easy binary problems, which is why a team that never put on headphones finished 6th. The cost is 26 passes per window at inference and a band table that only makes sense when each species has a stable call shape and pitch. CPMP (11th) and ks2019 (14th) reached the same idea independently, and both finished well without hand labels, so it is more than a lucky accident. The part to take to real work is the measured external-negative gain.

### 7th: Beluga & Peter

![SHINO's 2,428 hand-labelled clips with the reported class counts s3 1,257, s12 520, s18 512, s6 97; Beluga and Peter's 3-channel trick stacking one 3-second chunk at 128, 192 and 256 mel bins](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-13.webp)

Beluga (gaborfodor) built an annotation app and the pair labelled at scale. The front end resampled to 32 kHz and cut 3-second chunks with a 1-second step. Peter (pestipeti) used the **3-channel trick**, rendering each chunk with `n_mel=(128, 192, 256)` and `n_fft=(1024, 1594, 2048)`, resized to one height and stacked like RGB, so the network sees fine pitch detail and fine time detail at once. Beluga used a PANN CNN14 from his Cornell Birdcall solution; Peter trained a similar architecture with other backbones (EfficientNet-B0/B1/B2, DenseNet121, ResNet50, ResNeSt50, MobileNetV3) and put a SED attention head on those. Augmentations were `np.roll`, audio mixup (weight 0.3 to 0.7, union labels) and SpecAugment, over four folds of "10 epochs (15 with a higher probability of mixup)". The first batch of hand labels gave "0.93x" with a PANN ensemble, pseudo labels took a 0.950 ensemble to "0.96x", and the final blend was "80+ models (all of them trained with 4-folds)".

The labelling tool is public: [wave-soundscape-annotation](https://github.com/gaborfodor/wave-soundscape-annotation) (MIT), with an [explanatory thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220305). The thread reports "23K positive labels for 11K chunks" from 2,913 training recordings (the released CSV counts 21,258 positive cells), yes/no decisions of 1 to 3 seconds each once the species was learned, and "just training a few CNN14s on this dataset would reach 0.95 with a few hours training time". The function that picks the next chunk to hear is the interesting part:

```python
def get_next_candidate(candidates, annotations, spec_id, method, tp_selector):
    tp = 1 if tp_selector == 'TP' else 0
    c = candidates[candidates[spec_id] == tp].copy()
    c = c.merge(annotations[annotations.spec_id == spec_id], how='left', on=['rec_id', 'start'])
    c = c[c.label.isna()]
    if method == 'random':
        c['order'] = np.random.rand(len(c))
    else:
        c['order'] = c[f's{spec_id}']
    ascending = False if method == 'top' else True
    c = c.sort_values(by='order', ascending=ascending)
    return c[['rec_id', 'start', f's{spec_id}']].head(1).values[0]
```

(From `rainforest/utils.py`.) It keeps the chunks of one species on one side of the current prediction, drops those already answered, and serves them most likely first, least likely first or at random. Likely positives are fast to confirm; unlikely positives and likely negatives are where the model is wrong. After each round they retrained and re-checked the disagreements, which is active learning with a person as the oracle. Multiclass BCE beat 24 binary classifiers but needed much more annotation, species 9 and 17 and the pair 3 and 12 stayed hard, and applying the paper's knowledge in the last week fixed a few thousand labels without much score change. External Xeno-Canto data did not help them, the opposite of Tropic Thunder's result.

Peter posted the pseudo-label recipe and its ablation in the writeup comments. The best ensemble without pseudo labels predicted 3-second windows, a species counted as positive above 0.7, and an EfficientNet-B0 was retrained (4-fold average):

| training data | public | private |
|---|---|---|
| manual labels | 0.933 | 0.939 |
| manual plus train pseudo labels | 0.949 | 0.961 |
| manual plus test pseudo labels | 0.950 | 0.956 |

![Rank 7 pseudo-label ablation with EfficientNet-B0: manual labels only 0.933 public and 0.939 private, with train pseudo labels 0.949 and 0.961, with test pseudo labels 0.950 and 0.956](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-20.webp)

Pseudo labels add 0.016 to 0.022 on top of thousands of human labels. The train variant was better on private but four times slower, so they chose test only. In the comments beluga also describes a small post-processing step the writeup omits: per recording, 0.7 times the maximum plus 0.3 times the mean of the predictions with values below 0.5 zeroed, worth about 0.003 around 0.94 and negligible after pseudo labels. Peter reports that applying Deotte's correction late took a selected submission from 0.967 to 0.979. Their own diagnosis: "Our models were able to learn **our** labels with 0.99+ score but that did not translate to the LB (at least without proper postprocessing)." I found no training code for the SED ensemble.

**Assessment.** The app is the reusable artefact of this competition: candidate ranking makes a human label worth several random ones. The result also shows the ceiling of hand labels, since two people's notion of "audible" is not the organisers' notion, and only rescaling closes that gap.

### 8th: SHINO

SHINO (solo) hand-labelled 2,428 five-second chunks around TPs, multi-label, which took "about a week", on the stated reasoning that test labels were carefully made by humans, so hard calls should be labelled too. The writeup gives s3 1,257 chunks, s12 520, s18 512 and s6 97. His [released dataset](https://www.kaggle.com/datasets/shinoda18/rainforest-data) (licence listed as unknown) gives slightly different counts, by my count of its CSV: s3 1,266, s18 510, s12 380, s6 97, from 1,112 source recordings, 2.36 species per clip, with about 74% of clips holding more than one.

![Share of SHINO's hand-labelled clips containing each of eight species against the hosts' paper test prior: s3 0.521 against 0.923, s18 0.210 against 0.474, rare species s6 and s19 far above their prior](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-16.webp)

Set against the hosts' paper prior, the clips under-represent the common species (s3 in 52% of clips against 0.923) and over-represent rare ones (s6 4.0% against 0.3%). The two are not the same unit, a 5-second clip against a test recording, so treat it as direction only. Over- and undersampling to balance classes made "the LB became worse", and he later noted that he had not thought of moving towards the test distribution instead.

The best model was a PANNs DenseNet161 SED at 48 kHz, 256 mels (window 2,048, hop 512), BCE focal loss (alpha 0.25, exponent 2), 5 stratified folds, 35 epochs with warmup and cosine decay. One model scored 0.95548 public and 0.96300 private; the final was 15 models with focal, F-beta and resample losses. On pseudo labels the record needs care: the writeup sentence saying they did not work is struck through. In the comments he writes that he only tried pseudo-labelling on top of hand labels to upsample rare classes, that it failed because it moved away from the test distribution, and "I can't say that the pseudo labels did not work". No training code is public.

**Assessment.** One person, one week of listening and a standard SED model produced a single model at 0.963 private, above his public score and above several ensembles lower down. The failed rebalancing is the lesson: under a shifted test prior, making training classes uniform moves you the wrong way.

### 9th: Chris Deotte

Chris Deotte's writeup is titled "post-process LB 0.926 to LB 0.963", and that is the contribution. His model is a clean masked baseline: librosa mel at 32 kHz with 384 mels, random 384 x 384 crops (6.14 seconds, 20 Hz to 16 kHz) each containing at least 75% of a TP or FP box, an EfficientNet-B2 with global average pooling and 24 sigmoids, and a label vector of 24 targets plus 24 masks under masked BCE (times 24). Augmentation: CoarseDropout and brightness-contrast. Single model private 0.921, ensemble 0.926.

Then the post-processing: for each species, `new odds = factor * old odds`. He offers three ways to get the factors: the ratio of mean test-prediction odds to training odds (his choice), probing the leaderboard with a submission that sets one column to ones, or Table 2 of the hosts' paper. Single model 0.921 to 0.958; ensemble 0.926 to 0.963. A public [notebook](https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970) followed, and at least two teams below him (11th and 38th) report trying it.

The notebook (titled "Private LB 0.974", licence not shown in the download) applies the correction to someone else's model, meaninglesslives' minimal notebook, and takes it from 0.964 to 0.974 private. The core:

```python
for k in range(24):
    df.iloc[:,1+k] -= df.iloc[:,1+k].min()
    df.iloc[:,1+k] /= df.iloc[:,1+k].max()
def scale(probs, factor):
    probs = probs.copy()
    idx = np.where(probs!=1)[0]
    odds = factor * probs[idx] / (1-probs[idx])
    probs[idx] =  odds/(1+odds)
    return probs
```

The first loop, which the writeup's prose leaves out, stretches every column to span 0 to 1 before scaling. `scale` converts probability to odds, multiplies, converts back, and skips exact ones to avoid dividing by zero. In logit space this is adding `log(factor)` to a column, which he confirms in a reply. The default mode sets the factor to the paper's prior odds divided by 2, because he trained on 50/50 TP and FP crops but reckoned that after taking the maximum over a minute the effective training odds were nearer 2:1. When estimating factors from his own predictions he applied them, recomputed and repeated until they stopped moving. The paper's per-species values sum to 3.11 species per recording, by my addition.

The [comment thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220389) became a public ablation across teams, all self-reported and several computed after the deadline:

![Private scores before and after Deotte's post-processing as reported by other competitors, gains between 0.006 and 0.041, with the winner's 0.98189 as a reference line](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-22.webp)

The gains run from +0.006 (his odds on Selim's strongest submission, 0.976 to 0.982) to about +0.041 for mid-table models (tugstugi 0.909 to 0.950). The stronger the model already tracked the test distribution, the less there was to add. One competitor got 0.949 from 0.918 by scaling only s3 and s18, the same two species Hot Pursuit rescaled.

**Assessment.** For its cost, a few lines and no retraining, this is the best-value technique of the competition. It is also the most exposed to misuse: with the factors taken from the hosts' paper it is principled prior correction, while tuned column by column against the public leaderboard it becomes fitting the test sample. It does nothing for ranking species with equal priors, and a per-row metric is what makes it matter at all.

### 10th: RNA

RNA (bigironsphere, solo, 35 submissions) named his loss **agnostic**: TP = 1, FP = 0, and every unlabelled entry set to 0.5 and neutralised in BCE. He reports "substantially better LB scores" than TP-only training (no numbers). Inputs were 5-second windows around boxes, jiggled by up to a second, as three mel channels (power 1, power 2, delta), into ResNeSt-50, ResNeSt-101 and EfficientNet-B1, plus a ResNeSt SED variant. He avoided SpecAugment, and one augmentation swapped the two halves of the clip. Pseudo labels were iterative and conservative: only frames with very high or very low ensemble probability became new TP or FP labels, "until each recording had at least 2 frames labelled". Inference: windows every 2.5 seconds, max per class.

The loss, from the [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup):

```python
preds = model(inputs)
preds[targets==0.5] = 0
loss = BCEWithLogitsLoss(preds, targets)
loss.backward()
```

![Rank 10 agnostic loss: unlabelled cells have target 0.5 and their logit overwritten to 0, so they give a constant loss of 0.693 and no gradient, while TP and FP cells learn normally](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-21.webp)

The 0.5 is only a marker. Overwriting the logit with 0 makes the predicted probability 0.5, so each unknown cell adds the constant ln 2 = 0.693 and passes no gradient: mathematically a mask. The one difference from Watercooled's version is that the constant stays in the average, so the reported loss value is inflated and the effective weight of labelled cells depends on how many unknowns share the batch. Deleting the cells and averaging over the rest avoids that.

He published one [SED notebook](https://www.kaggle.com/bigironsphere/single-channel-resnest-for-panns-sed-architecture), a single-channel ResNeSt-50 at 36 kHz with FFT 4096, hop 512, 60 to 14,000 Hz, 224 mel bins and an attention head; it is not proven to be the submitted configuration, and the three-channel CNN pipeline was not released. The best submission blended ResNeSt-50, ResNeSt-101, EfficientNet-B1 and the SED model, the last not fully converged. In the writeup and comments he says iterative pseudo-labelling was "very important" although labels were poor for some classes (species 20 worst), zeroing species 19 usually gained 0.001, and classes 6, 19 and 20 were never reliably detected. He considered probing the class distribution and did not; on seeing Deotte's thread he wrote "Just like that, I have second place", without a number. No score table or compute figures exist.

**Assessment.** A clean solo entry whose value is in two disciplined choices, no invented negatives and pseudo labels only where the ensemble was very sure. It trails 9th by 0.00479, less than the correction was worth to most teams that tried it, so the missing post-processing rather than the loss probably separates him from the ranks above.

### The best contrasting idea

If one idea from ranks 4 to 10 deserves to travel, it is **birdcall revenge's table**. Three stages, flat CV, a 0.107 jump in public score. It shows in one row why the top teams stopped trusting local validation.

## 9. Every other writeup

Sixteen more posts, grouped by approach, each with its own numbers.


**Classify the box, not the minute.** CPMP (11th) titled his post "the 0.931 magic explained": treat every TP and FP box as an image to classify. Crops are bounded by the box's own time and frequency limits, padded to 4 seconds, with a linear gradient along the frequency axis as positional encoding (his version of FreqConv), 26 species-by-song-type classes and masked BCE. Inference slides crops over each test minute and takes the max per class. The first submission scored 0.931, EfficientNet-B3 0.945; last-day models with external data reached 0.950 private but not on public. Noisy student and mean teacher "improved weaker models, not the best ones". **Is species id your target?** (14th, ks2019 and prateekagnihotri) pushed the idea to its limit: one *binary* EfficientNet-B0. Each crop spans one species' frequency range and twice its maximum duration, so the crop itself encodes which species is being asked about, and the network only answers yes or no. Inference averaged the top 3 probabilities per species. First single model 0.921 public (0.927 private); with pseudo labels and blending, 0.948 private. **YoonSoo** (32nd) made 24 frequency crops per clip from each species' band, fed them uncropped at inference, and pooled with global average pooling over positive values only. Unknown labels went through LSoft for three pseudo-label rounds, then two stages of LSEP (the Freesound 2019 rank loss). Validation on known labels "correlated with LB quite well"; 5-fold ensembling, oddly, made things worse. Single fold, 3 seeds: 0.927 public. **Victor Zaguskin** (38th) trained EfficientNet-B2 then B4 in TensorFlow on Kaggle TPUs in under three hours, masked BCE or focal on FP data and label smoothing 0.2 on TP, with mixup and cutmix. His ensemble was .912 private; multiplying s3 by 2.5 and s7 by 2 gave .93; adding Chris Deotte's post-processing gave 0.95467 private, after the deadline.

**Image classifiers next to SED.** かえる&Hiraiwa&修論 (16th; the title says 17th) ran two families side by side. The image family cropped log mel patches from boxes on the fly, resized from 244 to 456 pixels, into EfficientNet-B0 to B5 noisy-student weights with Gaussian noise, gain, pitch shift and horizontal flips, BCE focal loss and AdamW; stacking 8 of them gave 0.942 public. The SED family (PANNs head on EfficientNet or ResNeSt, eleven models by three members, mixup, TP-only or TP plus pseudo labels) "couldn't break 0.90", rank-averaged at 0.901 public. Miguel Pinto (27th) kept it simple with his [dl_pipeline](https://github.com/mnpinto/dl_pipeline) library: 32 kHz waveforms, 128 mels at hop 640 computed on GPU with [nnAudio](https://github.com/KinWaiCheuk/nnAudio), 128 x 1,024 crops around TPs, DenseNet121 with a fastai concat-pool head (dropout 0.8), single-label cross-entropy, pitch shift and mixup, on a GTX 1080 at about a minute per epoch. Inference tiles of width 64, 128 and 256 averaged: 0.925 to 0.928 public; final 0.932 public, 0.940 private. The library's README (Apache-2.0) reports about 150 minutes for five folds, and in a comment he says Deotte's correction would have lifted the final to 0.950.

**Teachers, students and co-teaching.** Ryan Epp (13th) wrote the clearest semi-supervised ladder (his [notebook](https://www.kaggle.com/reppic/mean-teachers-find-more-birds) measures the mean teacher at 0.847 to 0.865 locally and 0.844 to 0.857 on Kaggle for five folds): a **mean teacher** (a slowly averaged copy of the model supplies consistency targets on unlabelled crops) at 0.865, **co-teaching** (two networks each pick the low-loss samples the other trains on, but only pseudo labels may be ignored, never the TP/FP labels) at 0.906, heavy mixup (60% of batches, Beta(5, 5), OR-ed labels, on log mel only) at 0.940, and an ensemble of about 90 models by geometric mean at 0.943 public. Audio-domain mixup and plain noisy student "doesn't work very well". Vasiliy Kotov (21st) used co-teaching on the FP side: per batch each network passes its 50% lowest-loss samples to the other, with every human-labelled sample forced in and counted double, 45% are ignored, and for the 5% with the highest loss the target is replaced by the partner network's prediction. His [repository](https://github.com/MPGek/mpgek-rfcx-species-audio-detection-public) (MIT) shows the doubling: `loss_1_upd[:confident_len] = loss_1_upd[:confident_len] * 2`, and the same for the second network. On TP data, LSoft with beta 0.7 on unconfident targets beat BCE (EfficientNet-B7 0.912 to 0.915 vs 0.895 to 0.900). His augmentations filtered and mixed frequency bands. Final 0.941 public, 0.944 private. 光速の寄せ (43rd) ran a resolution sweep that every spectrogram user should look at: with ResNeSt50, 751 time frames by 512 mels scored 0.823 and 1,501 by 64 only 0.692, so pitch resolution mattered far more than time resolution. He settled on 850 mels at 48 kHz, TP-only weak-label SED, a teacher-student second stage that gradually raised the share of model predictions for missing labels, and a framewise moving average (`cv2.blur` with a 31-frame kernel) that took EfficientNet-B3 from 0.785 to 0.840; ensemble 0.924 public.

**SED with large crops.** Exodia (33rd) trained an SED EfficientNet-B3 on random crops of one-ninth of a minute (60/9 seconds; 60/2 to 60/20 tried), with plain SGD at a learning rate of 0.15 ("lower LR hurt") and denoising at p = 0.1 as the only augmentation that worked; inference took the max over 17 half-overlapping windows. Best single model 0.919 public, 0.927 private. Pseudo labels in four variants and a class-3-specific model did not help.

**A different classifier, built fast.** The 18th-place post (team name blank, hengck23 per the leaderboard; the title says 19th) built a sliding-window classifier in 13 days: log mel with "modified PCEN denoising" (128 mels, 10-second clips of 128 x 938), a ResNet34 with the first max pooling removed and heavy dropout, TP and FP annotations under BCE, and separate validation losses for TPs and FPs. More FP augmentation (shift, flip, mixup, cut-and-paste) lowered the FP loss and lifted the leaderboard. Five-fold ResNet34: 0.937 public, 0.939 private; final ensemble 0.945 / 0.943. It ran on one workstation with two Quadro RTX 8000 cards.

**Representation learning.** Some Team Name (23rd, five members) gave every addition a number: supervised contrastive pretraining 0.81x to 0.85x, non-overlapping time cutmix to 0.88x, MixStyle (mixing feature statistics across samples, a domain-generalisation trick) to 0.89x, multi-scale inference with a per-class window size (class 3 calls last about 0.7 s, class 23 about 8 s) to 0.91x, positive and negative learning (a species with an FP and no TP in a recording is forced to 0) to 0.92x. Final 0.942 public, 0.943 private. Their TensorFlow [code](https://github.com/dathudeptrai/rfcx-kaggle) is Apache-2.0, with MixStyle at p = 0.5 and alpha 0.3, and in a comment they say they never got masked loss, post-processing or pseudo labels to work, three of the four routes past 0.95.

**Post-processing alone.** Random_prediction (25th) posted one trick: multiply s3 predictions by 1.5 (as probabilities, not logits). Their rationale: s3 is the most common species, so without loss masking it collects 0 targets next to other species' boxes and ends up under-scored. Private 0.933 to 0.941; the same trick on other classes did nothing.

**Posts without a method.** The 6th-place team's second post (amezet) adds the submission timeline, the SED baseline numbers and the hardware list quoted above. kingeee22's "My First Competition Medal" is a thank-you note: the team finished three places above its public rank and could not run a final submission because "the GPU quota was not enough". kmldas's "Top Solutions and Approaches" is a link index (it points to SidChin's teammate's [minimal notebook](https://www.kaggle.com/code/meaninglesslives/rfcx-minimal)).

![Technique matrix: the top ten teams against eight techniques, filled where used, x where tried and dropped, question mark where not stated, with N of 10 counts per row](/imgs/blogs/kaggle-rainforest-connection-species-detection-solutions-14.webp)

**Pseudo labels: 8 of 10.** Framewise time output: 7 of 10. Mixup or cutmix: 7 of 10. Masking the unknowns: 6 of 10. Hand labels: 4 of 10. Per-species scaling or thresholds: 4 of 10, and three of those four (ranks 1, 3, 4) are the top four minus Seferbekov, who said afterwards that it was exactly what he missed. Pitch-position inputs and external audio: 2 of 10 each. Hot Pursuit's repository also ships 193 extra species-3 boxes of unstated origin, which the hand-label row does not count. Pseudo labels were too common to separate the leaders; test-prior correction was rare and concentrated at the top.

## 10. What did not work

Collected across all writeups, with who reported each:

- **Local validation as a model selector.** Watercooled (proxy CVs "no good correlation"), Seferbekov ("did not have high correlation"), birdcall revenge (CV flat while LB rose 0.107), かえる&Hiraiwa ("quite randomly w.r.t CV").
- **Object detection and raw-waveform models.** Watercooled (detection dropped at ">0.7" CV; Res1DNet, wav2vec), Hot Pursuit (1D convolutions).
- **Audio-pretrained PANN weights over ImageNet.** Hot Pursuit ("imagenet performs best"); SidChin found training without pretrained weights failed outright.
- **Pseudo-label rounds without real-label anchoring.** Seferbekov ("decreases after 2 or 3 rounds").
- **Pseudo labels as targets, for some.** Exodia and Some Team Name; SidChin and CPMP saw little gain on their best models. SHINO's one attempt, upsampling rare classes, failed, and he declined to generalise from it.
- **Pseudo negatives.** birdcall revenge: higher CV, lower leaderboard.
- **Rebalancing by sampling.** SHINO (over and undersampling made the LB worse), while multiplying outputs worked.
- **Bigger encoders.** Hot Pursuit ("fat" encoders), RNA (ResNeSt101, EfficientNet-B3).
- **26 classes instead of 24.** birdcall revenge (no gain), though three other teams used 26.
- **A long SidChin list:** timeshift, distractor noises, PCEN, deltas, CQT, window-type TTA, manifold mixup, LSEP and asymmetric loss, a SIREN layer.
- **Noise injection and SpecAugment, in some pipelines.** 光速の寄せ (noise), Exodia (most augmentations), Vasiliy Kotov (SpecAugment, CBAM, hypercolumn heads); RNA avoided SpecAugment.
- **Self-supervised pretraining.** Some Team Name (autoencoders, GANs, SimCLR, COLA).

## 11. Lessons that transfer

1. **Decide what a missing label means before you pick a loss.** In RFCx it meant "unchecked", and no top-ten team trained on it as 0.
2. **Keep the time axis when the labels are local in time.** Pooling only over pitch (1st) or training only on labelled windows (5th) lets a two-second box supervise two seconds, not a minute.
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

Ranks and scores come from the Kaggle leaderboard and the teams' own writeups; figures marked as my count or arithmetic are derived from released files.

**Competition**

- [Competition overview](https://www.kaggle.com/competitions/rfcx-species-audio-detection)
- [Evaluation page](https://www.kaggle.com/competitions/rfcx-species-audio-detection/overview/evaluation)
- [Data page](https://www.kaggle.com/competitions/rfcx-species-audio-detection/data)
- [Hand-labelling ruling](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/197735)
- [Theo Viel npz dataset thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/198048)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
|---|---|---|---|---|
| 1st | Watercooled | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution) · [comments](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220563) | [BirdCLEF 2021 code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place) | [BirdCLEF 2021 paper](https://arxiv.org/abs/2107.07728) |
| 2nd | Selim Seferbekov | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution) · [comments](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220760) | none found | none found |
| 3rd | SidChin | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution) | [notebook](https://www.kaggle.com/code/meaninglesslives/rfcx-minimal) · [labels](https://www.kaggle.com/datasets/dicksonchin93/extra-labels-for-rcfx-competition-data) · [frogs](https://www.kaggle.com/dicksonchin93/eleutherodactylus-frogs) | [Dryad source](https://datadryad.org/stash/dataset/doi:10.5061/dryad.c0g2t) |
| 4th | Hot Pursuit | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb) | [code](https://github.com/kupchanski/kaggle-RFCX-competition) | none found |
| 5th | birdcall revenge | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat) | [code and notes](https://github.com/trtd56/RFCX) | none found |
| 6th | Tropic Thunder | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l) · [second post](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220981) | [blend schemes](https://github.com/amezet/kaggle_rfcx) | [ablation image](https://i.imgur.com/PCyPUfA.png) |
| 7th | Beluga & Peter | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter) · [app thread](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220305) | [annotation app](https://github.com/gaborfodor/wave-soundscape-annotation) | none found |
| 8th | SHINO | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/shino-8th-place-solution) | [labels](https://www.kaggle.com/datasets/shinoda18/rainforest-data) | none found |
| 9th | Chris Deotte | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb) · [comments](https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220389) | [notebook](https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970) | none found |
| 10th | RNA | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup) | [SED notebook](https://www.kaggle.com/bigironsphere/single-channel-resnest-for-panns-sed-architecture) | none found |
| 11th | CPMP | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/cpmp-11th-place-the-0-931-magic-explained-image-cl) | none linked | none linked |
| 13th | Ryan Epp | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/ryan-epp-13th-place-solution-mean-co-teachers-and-) | [notebook](https://www.kaggle.com/reppic/mean-teachers-find-more-birds) | none linked |
| 14th | Is species id your target? | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/is-species-id-your-target-14th-place-solution-bina) | none linked | none linked |
| 16th | かえる&Hiraiwa&修論 | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hiraiwa-17th-place-solution) | none linked | none linked |
| 18th | hengck23 | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/completed-rank-19th-solution-in-13-days-lb-0-937-0) | none linked | none linked |
| 21st | Vasiliy Kotov | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/vasiliy-kotov-21st-place-solution-fp-co-teaching-w) | [code](https://github.com/MPGek/mpgek-rfcx-species-audio-detection-public) | none linked |
| 23rd | Some Team Name | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/some-team-name-23rd-place-solution-supervised-cont) | [code](https://github.com/dathudeptrai/rfcx-kaggle) | none linked |
| 25th | Random_prediction | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/random-prediction-s3-class-postprocessing-0-008-on) | none linked | none linked |
| 27th | Miguel Pinto | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/miguel-pinto-27th-place-simple-solution-0-932-publ) | [dl_pipeline](https://github.com/mnpinto/dl_pipeline) | none linked |
| 32nd | YoonSoo | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/yoonsoo-32nd-place-solution-what-worked-for-me) | none linked | none linked |
| 33rd | Exodia | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/exodia-33rd-place-solution-sed-model) | none linked | none linked |
| 38th | Victor Zaguskin | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/victor-zaguskin-38-place-writeup-image-classificat) | [notebook](https://www.kaggle.com/vzaguskin/training-rfcx-tensorflow-tpu-effnet-b2-with-fp) | none linked |
| 43rd | 光速の寄せ | [writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/43rd-place-solution) | none linked | none linked |
| unranked | kingeee22 | [post](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220458) | none linked | none linked |
| unranked | kmldas | [link index](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220339) | none linked | none linked |

**Code and earlier work**

- [torchlibrosa STFT](https://github.com/qiuqiangkong/torchlibrosa/blob/master/torchlibrosa/stft.py)
- [argus-freesound losses](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py)
- [nnAudio](https://github.com/KinWaiCheuk/nnAudio)
- [iterative-stratification](https://github.com/trent-b/iterative-stratification)
- [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [RFCx SED starter notebook](https://www.kaggle.com/gopidurgaprasad/rfcx-sed-model-stater)

**Papers**

- [Hosts' paper, Ecological Informatics 2020](https://www.sciencedirect.com/science/article/pii/S1574954120300637)
- [Hosts' Applied Acoustics paper](https://www.sciencedirect.com/science/article/abs/pii/S0003682X20304795)
- [CoordConv (Liu et al., 2018)](https://arxiv.org/abs/1807.03247)
- [ReXNet (Han et al., 2020)](https://arxiv.org/abs/2007.00992)
- [mixup (Zhang et al., 2017)](https://arxiv.org/abs/1710.09412)
- [SpecAugment (Park et al., 2019)](https://arxiv.org/abs/1904.08779)
- [FMix (Harris et al., 2020)](https://arxiv.org/abs/2002.12047)
- [SpecMix (Bouteillon, 2019)](http://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Bouteillon_27_t2.pdf)
- [FSD50K on Zenodo](https://zenodo.org/record/4060432)
- [Noisy Student (Xie et al., 2019)](https://arxiv.org/abs/1911.04252)
- [Co-teaching (Han et al., 2018)](https://arxiv.org/abs/1804.06872)
- [Supervised Contrastive Learning (Khosla et al., 2020)](https://arxiv.org/abs/2004.11362)
- [MixStyle (Zhou et al., 2021)](https://openreview.net/pdf?id=6xHJ37MVxxp)
- [ResNeSt (Zhang et al., 2020)](https://arxiv.org/abs/2004.08955)
- [LSEP at Freesound 2019, 3rd place](https://www.kaggle.com/c/freesound-audio-tagging-2019/discussion/97926)

**Related posts on this blog**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Representing sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [Freesound Audio Tagging 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
- [The 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
