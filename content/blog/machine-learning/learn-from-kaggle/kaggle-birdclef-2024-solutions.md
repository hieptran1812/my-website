---
title: "Kaggle BirdCLEF 2024: when the unlabeled soundscapes became the training set"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 17 published Kaggle writeups from BirdCLEF 2024: 182 Western Ghats bird species, 8,444 unlabeled recordings from the test sites, a two-hour CPU budget, and how the top teams turned those recordings into training data with pseudo-labels, slow teachers distilled into fast students, and a few small tricks that each moved the score by a hundredth."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "pseudo-labeling", "knowledge-distillation", "domain-shift", "spectrogram", "openvino"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 50
---

> **TL;DR.** BirdCLEF 2024 (April 3 to June 10, 2024, 974 teams, USD 50,000) asked teams to name the birds in 4-minute recordings from the Western Ghats of India: for each 5-second window, a probability for each of **182 species**. Training audio was clean, close-up Xeno-canto recordings; test audio was faint, crowded, far-field forest. The new ingredient was **8,444 unlabeled recordings from the test sites themselves**, and inference had to finish on **CPU in 120 minutes**. Seven of the top ten teams turned those recordings into training data by **pseudo-labelling**: a model (often a slower, larger one) guesses the labels, and a fast model trains on the guesses. **Team Kefir won (private 0.690391)** with small CNNs trained as single-label classifiers, scored with sigmoid and a 10-second window, and averaged across six models; **adsr was 0.000037 behind**, **NVBird 0.000421**. The only top-five teams without pseudo-labels, 4th and 5th, added a model that reads the raw waveform instead. **The lesson:** unlabeled audio from the test domain is the most valuable data in the competition, and the work is deciding how far to trust the labels you give it.

![Team Kefir's recipe in six slots: 10-second mel front end, EfficientNet-B0 and RegNetY-008 backbones, softmax cross-entropy, filtered and pseudo-labelled data, XY masking and cutmix, and inference with sigmoid, chunk averaging and a mean of six models scoring 0.690391 private](/imgs/blogs/kaggle-birdclef-2024-solutions-16.webp)

The strip above is the six-slot summary every post in this series uses, so you can watch the slots change from year to year: a 10-second picture of the sound, a small image network, a plain classifier head, labels cleaned and extended by other models, a few cut-and-paste augmentations, and an inference stage built to fit two CPU hours. I found **17 Kaggle writeups** (ranks 1 to 11, 15, 18, self-reported 25 and 27, then 31 and 247) plus three CLEF working notes by teams that also wrote on Kaggle. **All 17 are covered below.**

## 1. The task by ear

![Sound card: a clean, loud training recording of one bird next to a faint, crowded 4-minute test soundscape cut into 48 five-second windows (synthetic spectrograms)](/imgs/blogs/kaggle-birdclef-2024-solutions-1.webp)

A **training sample** is a Xeno-canto upload: someone with a directional microphone stood near one bird and pressed record. The bird is loud, close and mostly alone. There are "over 25,000 recordings spanning 182 species", resampled to 32 kHz. A **test sample** is an AudioMoth, a small autonomous recorder left in the Anamalai and Palani hills between March 2020 and January 2021, capturing whatever reached it: distant birds, insects, wind, rain, often nothing. Each test file is 4 minutes long; there are about 1,100.

The figure is a **sound card**: two redrawn spectrograms side by side. A spectrogram is a picture of sound: time runs left to right, pitch bottom to top, darkness is loudness, so a whistle is a dark line and a trill a row of dots. If that is new, start with [representing sound as waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals). Nearly every team used a **mel spectrogram**, whose pitch axis is squeezed to match how ears space pitches, and fed it to an image network.

As machine learning: cut each test file into 48 windows of 5 seconds and output 182 probabilities per window. Most windows hold none of the scored species, some one, a few several. The genuinely new part of 2024 was the folder `unlabeled_soundscapes`: **8,444 recordings from the test locations**, on different dates, with no labels. An unlabeled test-site recording is still a free sample of the test world, its noise, distance and species mix, and every team had to decide how to learn from it. The general setup is covered in [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work).

## 2. What made it hard

**The domain shift.** "Domain" means the kind of recording. A model trained on close-up audio learns a bird at two metres in silence; in the forest the song arrives quiet, smeared and layered with insects. This gap has been the central problem since [Cornell Birdcall Identification](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) in 2020, and every winning trick of 2024 attacks it.

**The CPU clock.** Inference ran on CPU only, within 120 minutes, offline; GPU runs were capped at 1 minute. About 1,100 files of 4 minutes is roughly 4,400 minutes of audio (Lasseck's note: "3 days, 1 hour and 20 minutes", more than twice 2023's). That is about 1,100 × 48 = 52,800 windows in 7,200 seconds, so every model, plus loading and spectrograms, shares about **0.14 seconds per window**. The CLEF overview notes the cap ended up "reducing the impact of ensembling". Big models could not be submitted, so teams used them offline, to label data.

**No local yardstick.** With no labelled soundscapes, held-out training audio said little about the test. Lasseck: "Almost all attempts that improved local CV didn't improve or even decreased public LB score". 9th place: "No CV, only public leaderboard. It just works." 3rd, 4th, 6th and 8th say the same. Most decisions were made on the public board (35% of the test) in the hope that the other 65% agreed.

## 3. The metric on a toy example

The score is a "version of macro-averaged ROC-AUC that skips classes which have no true positive labels". **ROC-AUC for one species** asks: pick a window where it calls and one where it does not; how often does the calling window score higher? Perfect ranking is 1.0, coin-flipping 0.5, and thresholds never enter. **Macro** averages species equally, so a rare bird counts as much as a common one. **Skipping** species with no calls is needed because the question is then undefined: the test labels cover 108 of 182 species, so about 74 columns are ignored.

![Worked metric on six windows and three species: species C never calls and is skipped; with sigmoid scores the macro AUC is 0.9375, with softmax scores from the same logits it falls to 0.8125 because the loud species B steals probability from A in window 5](/imgs/blogs/kaggle-birdclef-2024-solutions-3.webp)

In the toy, A calls in windows 2 and 5, B in 4 and 5, C never (skipped). A has 2 calling and 4 empty windows, so 8 pairs. With sigmoid scores, window 5 (0.73) loses to empty window 3 (0.77): 7 of 8 pairs, AUC 0.875; B is perfect; macro 0.9375.

The right panel explains one of the winner's biggest gains. The same logits go through **softmax** instead of **sigmoid**. Sigmoid scores each species alone; softmax splits each window's probability so it sums to 1. In window 5, loud B takes most of it and A falls to 0.12 although A is calling, while in empty window 1 the mass has to go somewhere and A gets 0.67. A ranks 5 of 8 pairs and macro AUC falls to 0.8125. A metric that ranks windows **per species** punishes a score that depends on the other species.

```python
# Illustrative toy, not a team's code: skip-empty macro ROC-AUC.
import math

def auc(scores, truth):
    pos = [s for s, t in zip(scores, truth) if t]
    neg = [s for s, t in zip(scores, truth) if not t]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def macro_auc(probs, truth):
    per_class = []
    for k in range(len(truth[0])):
        col_t = [row[k] for row in truth]
        if sum(col_t) == 0:          # species never present in the test set: skipped
            continue
        per_class.append(auc([row[k] for row in probs], col_t))
    return sum(per_class) / len(per_class)

# six 5-second windows, three species (A, B, C); C never calls
logits = [[-2.0, -3.0, -4.0], [1.5, -3.0, -4.0], [1.2, -2.5, -4.0],
          [-1.0, 2.5, -4.0], [1.0, 3.0, -4.0], [-1.5, -3.0, -4.0]]
truth = [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]]

sigmoid = [[1 / (1 + math.exp(-z)) for z in row] for row in logits]
softmax = [[math.exp(z) / sum(math.exp(u) for u in row) for z in row] for row in logits]
print("sigmoid macro AUC:", macro_auc(sigmoid, truth))
print("softmax macro AUC:", macro_auc(softmax, truth))
```

```console
sigmoid macro AUC: 0.9375
softmax macro AUC: 0.8125
```

Being threshold-free, the metric made the per-species threshold tuning that decided [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions) irrelevant. The overview warns AUC "can be noisy for extremely rare classes"; 7th place: "AUC treat every species equally and is very sensitive". Random scores 0.5 and the winners reached 0.69, a measure of how hard far-field identification still is.

## 4. The scorecard

![Top 10 private AUC as dots with each team's public rank; the first three within 0.0005, the 4th and 5th place teams marked as using no pseudo-labels, and a separate strip showing 214 teams tied at 0.649998](/imgs/blogs/kaggle-birdclef-2024-solutions-4.webp)

| Rank | Team | Private | Public rank | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Team Kefir | 0.690391 | 4 | CE training, sigmoid scoring, 10 s context | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution) |
| 2 | adsr | 0.690354 | 6 | Soundscape clips mixed in, three PL rounds | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution) |
| 3 | NVBird | 0.689970 | 3 | Three teacher-student pipelines, 14 ONNX students | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution) |
| 4 | Team Cerberus | 0.687770 | 1 | Mel + raw-signal CNNs, TTA, no PL | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-cerberus-4th-place-solution-team-cerberus) |
| 5 | coolz | 0.687173 | 2 | Raw waveform reshaped as an image | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/coolz-5th-solution) |
| 6 | penguin46 | 0.687160 | 8 | RMS crops, per-chunk PL loss | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/penguin46-6th-place-solution) |
| 7 | Team Unicorn | 0.683826 | 5 | BirdNET-mined clips, KD | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2) |
| 8 | kapenon | 0.679283 | 28 | Curriculum, one PL round | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution) |
| 9 | Aphysict | 0.678912 | 12 | Domain-aware contrastive loss | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/aphysict-9th-place-recap) |
| 10 | Tamo | 0.676226 | 23 | Lowest-entropy pseudo-labels | [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/tamo-10th-solution) |

Every top-10 team wrote a solution. The **top three are 0.000421 apart**, 1st and 2nd 0.000037; Team Kefir: "it's just luck, as the difference between us and 2 or 3 places is negligible". The whole top ten spans 0.014165. The public leader finished 4th; kapenon climbed from public 28th to 8th and Tamo from 23rd to 10th. Lower down, **214 teams share the identical private score 0.649998** (ranks 32 to 245): a strong public notebook was copied so widely that, per the overview, "many ranks [were] assigned based on execution date".

## 5. The winning solution: Team Kefir

Team Kefir was two people, chemrovkirill and arsenypoyda, with "no computation resources": every model trained in free Kaggle notebooks, about 2 hours each on a P100. So they leaned on small backbones, careful data selection and cheap inference tricks, and reported every trick's score, including failures.

### The intuition: treat a recording as one bird, then score each bird on its own

Training recordings are focal, one bird each, so Kefir trained like an image classifier with one answer per picture, using **cross-entropy** (CE), which pushes probability onto a single class: "BCE shows significantly worse results than CE". BCE treats each species as an independent yes/no, the textbook multi-label choice, and it lost, as did focal loss. But a test window can hold several birds or none, and the metric ranks each species alone, so at inference they "do not use softmax and pass logits through sigmoid". On the baseline that moved private AUC from 0.544028 to 0.588338. The toy in section 3 shows why (our reading): softmax makes a species' score depend on its neighbours in the window.

### The mechanism: four small changes, each measured

![Team Kefir's reported ablations as before and after pairs on private AUC: sigmoid scoring +0.0443, pseudo-labelled soundscapes +0.0244, classifier-filtered training chunks +0.0124, 10-second input +0.0152, min instead of mean +0.0028](/imgs/blogs/kaggle-birdclef-2024-solutions-5.webp)

The chart shows each change as a before-and-after pair as reported; the baselines differ, so steps do not chain exactly.

**Pseudo-labelled soundscapes (+0.0244).** A **pseudo-label** is a label a model writes for unannotated data. An ensemble of Google's bird vocalization classifier (a large pretrained bird model, also called Perch) and their own train-only models labelled the 8,444 soundscapes: private 0.615368 to 0.639777. Cutting soundscapes "into X-second segments that are considered as separate files" balanced them against short focal files; 60 seconds gave 0.649936.

**Filtering the training data (+0.0124).** Some focal chunks hold no bird: "maybe there is no bird sound or it has a bad quality". They dropped chunks where the Google classifier's top guess disagreed with the label (keeping files in which every chunk disagreed), swapped to a secondary label when that matched, and mixed the classifier's predictions in at coefficient 0.05: 0.642781 to 0.655190.

![Team Kefir's 10-second input: a bird phrase that straddles the boundary between two 5-second chunks is cut in half by a 5-second model, while a 10-second centred window sees the whole phrase and still writes its score only for the middle chunk (synthetic spectrogram)](/imgs/blogs/kaggle-birdclef-2024-solutions-6.webp)

**Ten seconds of context (+0.0152).** Birds do not sing to the 5-second grid; a phrase crossing a boundary becomes two weak halves. Kefir trained on 10-second inputs and at inference gave each chunk 2.5 seconds of context per side, scoring only the centre: "a 10-second chunk provides processing of full chirps". Private 0.655190 to 0.670410. The mel image is 128 × 640 (FFT 1024, hop 500, 40 to 15,000 Hz).

**`min()` instead of mean (+0.0028).** "`min()` just lowers uncertain predictions". Our reading: sigmoid-scored CE models are occasionally confidently wrong, and the minimum lets any unconvinced model veto. Five B0 models: mean 0.686169, min 0.688977.

```python
# Illustrative toy, not Team Kefir's code: mean vs min over three models.
windows = {
    "real call, all agree":     [0.81, 0.77, 0.85],
    "empty, one model fooled":  [0.12, 0.88, 0.09],
    "empty, all quiet":         [0.05, 0.08, 0.06],
}
for name, p in windows.items():
    print(f"{name:26s} mean={sum(p)/len(p):.2f}  min={min(p):.2f}")
```

```console
real call, all agree       mean=0.81  min=0.77
empty, one model fooled    mean=0.36  min=0.09
empty, all quiet           mean=0.06  min=0.05
```

The fooled window falls from 0.36 to 0.09, far below the real call, which barely moves: the right shape for a ranking metric.

**Fitting in two hours.** ImageNet `efficientnet_b0` and `regnety_008` as "pure backbones" beat slower SED heads; mels were computed in parallel and kept in RAM; models ran in OpenVINO (Intel's CPU runtime), about 18 minutes each. The winning submission, a **plain mean** of three B0 and three RegNetY, scored 0.690391; it was not a `min()` ensemble. `min()` appears in their other selected run (six B0, 0.689146) and in an unselected mean of per-family minima (0.691749). Their check on the public board: "correlation of public and private score is 0.96." One more habit worth copying: when random fold 0 beat the others, they computed loudness statistics `T = std + var + rms + pwr` per fold and concluded "noisy and too loud audio harms the models", training some models on fold 0 and others on an "80low" subset (per species, the files below the 0.8 quantile of `T`).

### Inference, step by step, from the published code

The writeup calls chunk averaging and `min()` the two most important inference tricks, and it gives no separate ablation row for the first. The team also published its full training and inference code ([arpoyda/BirdCLEF_2024](https://github.com/arpoyda/BirdCLEF_2024), Apache-2.0), so both can be read directly. The 10-second window is built from the mel chunks ([src/inference.py](https://github.com/arpoyda/BirdCLEF_2024/blob/4261b3c/src/inference.py)):

```python
chunks_1 = np.concatenate([chunks[:1], chunks[:-1]], axis=0)
chunks_2 = np.concatenate([chunks[1:], chunks[-1:]], axis=0)
chunks = np.concatenate([chunks_1, chunks, chunks_2], axis=-1)
chunks = chunks[...,160:-160]
```

`chunks_1` is every chunk's left neighbour and `chunks_2` its right neighbour, with the first and last repeating themselves. The three spectrograms are glued along time, then 160 frames are cut from each end. One 5-second chunk is 320 frames at hop 500 and 32 kHz, so 160 frames is 2.5 seconds: what remains is the 640-frame, 10-second image centred on the target. No audio is re-read and no spectrogram is recomputed, which is why context costs almost nothing on the CPU clock. A few lines later:

```python
preds = F.sigmoid(torch.Tensor(np.array(preds))).numpy()
s0 = preds.shape[0]
preds = preds.reshape(s0, -1, 48, 182)
smooth_preds = preds.copy()
for i in range(48):
    smooth_preds[:, :, i] = preds[:, :, max(0,i-2):i+3].mean(axis=-2)
preds = smooth_preds.reshape(s0, -1, 182)
preds = preds.mean(axis=0, keepdims=True)
```

Line by line: sigmoid turns every logit into an independent score; the array becomes (model, file, 48 windows, 182 species); each window is replaced by the average of itself and up to two neighbours on each side; and the last line averages over the six models. In the published [inference notebook](https://www.kaggle.com/code/chemrovkirill/birdclef-2024-1st-place-inference) the two `min()` lines are present but commented out. So the winner does smooth across neighbouring windows, with a flat 5-window mean.

![Team Kefir's inference path on one species over 8 synthetic chunks: three models' sigmoid scores, their 5-chunk moving averages, and the mean and min combinations, where min shrinks a spike that only one model saw](/imgs/blogs/kaggle-birdclef-2024-solutions-17.webp)

This toy reproduces that order on one species and shows what `min()` would change:

```python
# Illustrative toy of Team Kefir's inference order, not their code.
def smooth5(p):
    """mean of chunks n-2..n+2, shorter at the file edges (as their slice does)"""
    out = []
    for i in range(len(p)):
        w = p[max(0, i - 2): i + 3]
        out.append(sum(w) / len(w))
    return out

# sigmoid scores for one species in one file, 8 chunks, 3 models
models = [
    [0.05, 0.10, 0.70, 0.40, 0.80, 0.10, 0.05, 0.05],
    [0.04, 0.08, 0.60, 0.55, 0.75, 0.12, 0.06, 0.04],
    [0.06, 0.09, 0.65, 0.10, 0.70, 0.08, 0.90, 0.05],   # odd spike in chunk 7
]
s = [smooth5(m) for m in models]
for name, f in (("mean", lambda c: sum(c) / len(c)), ("min", min)):
    print(f"{name:4s}", " ".join(f"{f(c):.2f}" for c in zip(*s)))
```

```console
mean 0.26 0.28 0.38 0.39 0.44 0.32 0.31 0.16
min  0.24 0.23 0.32 0.32 0.41 0.28 0.24 0.07
```

Smoothing lifts the quiet chunks next to a call and blurs the odd spike of the third model into its neighbours; `min()` then removes more of it than the mean does.

### The label factory

The repository also shows how the targets were made ([preproc_labels_train.py](https://github.com/arpoyda/BirdCLEF_2024/blob/4261b3c/src/preproc_labels_train.py)):

```python
        data.loc[idx, prime_lab] = 0.5
        data.loc[idx, sec_labs] = 0.5 / len(sec_labs)
true_labels = data[LABELS].values
alpha = 0.95
labels = alpha*true_labels + (1-alpha)*pseudo_labels
```

A file with secondary species splits its mass, half to the primary and half shared among the others; then 5% of the Google classifier's softmax is blended in. With one secondary, the target is 0.475 and 0.475 plus 5% of whatever Google heard. The soundscape labels are softer still ([preproc_labels_unlabeled.py](https://github.com/arpoyda/BirdCLEF_2024/blob/4261b3c/src/preproc_labels_unlabeled.py)): the average of the Google classifier's softmax and the softmax of the mean logits of three EfficientNet-B0 models (folds 0, 1 and 3, trained on focal audio only), with Google's scores for two species (`bkrfla1`, `indrol2`) forced to about zero. No threshold is applied. The targets sum to 1, which is what cross-entropy expects, and a window with no bird still has to spread that mass somewhere. An unanswered comment on the writeup asked exactly how CE copes with empty windows; our reading is that the soft, diffuse target is itself the signal for "nothing clear here".

### Configs and budget

| Model file in `configs/` | Learning rate | Epochs | Soundscape segment | Training subset |
| --- | --- | --- | --- | --- |
| effnet_seg20_80low | 3e-3 | 7 | 20 s | 80low |
| effnet_seg60_80low | 1e-3 | 12 | 60 s | 80low |
| effnet_seg60_fold0 | 3e-3 | 9 | 60 s | fold0 |
| regnety_seg30_80low | 3e-3 | 7 | 30 s | 80low |
| regnety_seg30_fold0 | 3e-3 | 7 | 30 s | fold0 |
| regnety_seg60_fold0 | 1e-3 | 12 | 60 s | fold0 |

All use batch 96, AdamW, cosine decay, XY masking and horizontal cutmix (each at probability 0.9 in the code), on single-channel 128 x 640 mels (FFT 1024, hop 500). Each model trained in at most 2 hours on a free P100; inference was about 18 minutes per model with OpenVINO, about 2 hours for six including mels. The variety inside the ensemble is cheap: segment length and data subset, not architecture search.

### The whole ladder, as published

| Step (cumulative, relative to baseline) | Private | Public |
| --- | --- | --- |
| Baseline: B0, CE, softmax, first 5 s, fold0 | 0.544028 | 0.599798 |
| Sigmoid at inference | 0.588338 | 0.628777 |
| Random 5 s chunk | 0.601803 | 0.638572 |
| XY masking | 0.601909 | 0.639358 |
| Horizontal cutmix | 0.615368 | 0.670460 |
| Pseudo-labelled soundscapes | 0.639777 | 0.687000 |
| 60 s segmentation | 0.649936 | 0.691752 |
| Secondary labels | 0.642781 | 0.695215 |
| Filtering chunks with Google classifier | 0.655190 | 0.703051 |
| 10 s input | 0.670410 | 0.716058 |
| Mean of 5 B0 | 0.686169 | 0.724319 |
| Min of 5 B0 | 0.688977 | 0.734945 |
| Min of 6 B0 (selected) | 0.689146 | 0.738566 |
| mean[min(3 B0), min(3 RegNetY)] | 0.691749 | 0.733836 |
| mean of 3 B0 and 3 RegNetY (selected, winner) | 0.690391 | 0.729178 |

**Assessment.** Measured from the baseline, sigmoid scoring carries the largest single step (+0.0443), and it is a fix to a mismatch the team itself created by training with softmax, so it transfers to anyone who trains CE and ranks per class, and to nobody who trains BCE. The next layer is data: pseudo-labels (+0.0244) and chunk filtering (+0.0124). Then context (+0.0152) and ensembling (+0.0158 from 0.670410 to 0.686169). The XY masking row (+0.0001) is noise, and the secondary-label row is negative on private (−0.0072) while positive on public (+0.0035), a warning that rows this small cannot be trusted one by one. The fragile part is the last step: the two selected runs differ by 0.0012 and the margin over second place is 0.000037, so the victory itself is a coin flip on top of a very solid recipe. Against the alternatives: 2nd place got more from pseudo-labels by iterating them, 3rd got more from three diverse pipelines, and Kefir got the most out of loss and inference handling, on the smallest budget of the three.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence (private) | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Fold 0 scored much better | Noisy, loud audio harms | Loudness statistic T per fold | not stated numerically | Fold-0 models plus 80low models |
| 2 | Softmax at inference | Sigmoid suits per-species ranking | Swap at inference | 0.544028 to 0.588338 | CE training, sigmoid scoring |
| 3 | BCE worse than CE | Data effectively single-label | BCE, weighted BCE, focal | "Noticeable decrease" | CE only |
| 4 | Focal vs soundscape gap | In-domain pseudo-labels help | Add labelled soundscapes | 0.615368 to 0.639777 | Keep, 60 s pieces |
| 5 | Chunks without birds | Classifier agreement filters them | Drop disagreeing chunks | 0.642781 to 0.655190 | Keep |
| 6 | 5 s cuts chirps | 10 s holds full phrases | 10 s centred input | 0.655190 to 0.670410 | Keep |
| 7 | Sigmoid on CE is noisy | `min()` suppresses doubt | Mean vs min, 5 models | 0.686169 to 0.688977 | `min()` |
| 8 | Extra Xeno-canto exists | Could help | Several filters | "Noticeable decrease" | No extra data |

Row 8 surprised other teams: "The best solution is not to use additional data… The private score also proves it." A "nocall" class showed no public gain and was dropped; after the deadline it turned out to lift private from 0.655 to 0.671. Notebook: [birdclef-2024-1st-place-inference](https://www.kaggle.com/code/chemrovkirill/birdclef-2024-1st-place-inference).

## 6. Second place: adsr, mixing the forest into the training clips

Mario Lasseck competed solo and opens with a confession: last year's models did not transfer. Stuck below 0.64, he restarted from salmanahmedtamu's public notebook (eca_nfnet_l0, 256 × 256 mel, BCE plus focal loss).

### The idea: let the test world leak into every training example

<figure class="blog-anim">
<svg viewBox="0 0 800 400" role="img" aria-label="2nd place soundscape mixing: a 5 second soundscape clip slides onto a training clip, is scaled by 10 to the power u with u between minus 1.0 and 0.2, and blends in; the label bars combine by elementwise max, so the train target X 1.0, Y 0, Z 0 and the pseudo label X 0.1, Y 0.6, Z 0.2 give the mixed target X 1.0, Y 0.6, Z 0.2" style="width:100%;height:auto;max-width:860px">
<style>
.bc24-t{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.bc24-s{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.bc24-v{font:600 13px ui-monospace,monospace;fill:var(--text-primary,#1f2937);text-anchor:middle}
.bc24-box{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.bc24-call{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:4;stroke-linecap:round}
.bc24-faint{fill:none;stroke:var(--accent,#6366f1);stroke-width:3;stroke-linecap:round}
.bc24-hiss{fill:var(--accent,#6366f1);opacity:.22}
.bc24-frame{fill:none;stroke:var(--accent,#6366f1);stroke-width:2.5}
.bc24-bar{fill:var(--text-secondary,#6b7280)}
.bc24-abar{fill:var(--accent,#6366f1)}
.bc24-base{stroke:var(--border,#d1d5db);stroke-width:1.5}
@keyframes bc24-slide{0%,12%{transform:translateX(0)}40%,95%{transform:translateX(-460px)}100%{transform:translateX(0)}}
@keyframes bc24-fade{0%{opacity:0}6%,40%{opacity:1}52%,88%{opacity:.55}95%,100%{opacity:0}}
@keyframes bc24-amp{0%,38%{opacity:0}44%,58%{opacity:1}64%,100%{opacity:0}}
@keyframes bc24-mix{0%,56%{opacity:0}66%,90%{opacity:1}96%,100%{opacity:0}}
.bc24-mv{animation:bc24-slide 12s ease-in-out infinite}
.bc24-ss{animation:bc24-fade 12s ease-in-out infinite}
.bc24-ampt{animation:bc24-amp 12s ease-in-out infinite}
.bc24-mx{animation:bc24-mix 12s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.bc24-mv{animation:none;transform:translateX(-460px)}.bc24-ss{animation:none;opacity:.55}.bc24-ampt{animation:none;opacity:1}.bc24-mx{animation:none;opacity:1}}
</style>
<text class="bc24-t" x="40" y="28">2nd place (adsr): mix an unlabeled soundscape clip into a training clip</text>
<text class="bc24-s" x="760" y="28" text-anchor="end">synthetic, illustrative labels</text>
<text class="bc24-s" x="40" y="54">training clip: one bird, species X</text>
<rect class="bc24-box" x="40" y="62" width="240" height="130" rx="6"/>
<path class="bc24-call" d="M60 150 Q75 100 90 95"/>
<path class="bc24-call" d="M120 150 Q135 100 150 95"/>
<path class="bc24-call" d="M180 150 Q195 100 210 95"/>
<path class="bc24-call" d="M240 150 Q252 105 262 100"/>
<text class="bc24-s" x="40" y="208">time →   pitch ↑</text>
<text class="bc24-s" x="500" y="54">5 s clip from an unlabeled soundscape</text>
<g class="bc24-mv">
<g class="bc24-ss">
<rect class="bc24-box" x="500" y="62" width="240" height="130" rx="6" style="fill-opacity:.5"/>
<rect class="bc24-hiss" x="500" y="70" width="240" height="22"/>
<path class="bc24-faint" d="M530 120 L560 120"/>
<path class="bc24-faint" d="M610 170 Q625 150 640 168"/>
<path class="bc24-faint" d="M680 125 L705 125"/>
<rect class="bc24-frame" x="500" y="62" width="240" height="130" rx="6"/>
</g>
</g>
<text class="bc24-t bc24-ampt" x="300" y="130">× 10<tspan baseline-shift="super" font-size="11">u</tspan>, u from −1.0 to 0.2</text>
<text class="bc24-s bc24-ampt" x="300" y="152">(both clips get a random gain, then add)</text>
<line class="bc24-base" x1="40" y1="330" x2="220" y2="330"/>
<line class="bc24-base" x1="300" y1="330" x2="480" y2="330"/>
<line class="bc24-base" x1="560" y1="330" x2="740" y2="330"/>
<text class="bc24-s" x="40" y="236">train target</text>
<rect class="bc24-bar" x="55" y="250" width="36" height="80"/>
<rect class="bc24-bar" x="113" y="329" width="36" height="1"/>
<rect class="bc24-bar" x="171" y="329" width="36" height="1"/>
<text class="bc24-v" x="73" y="246">1.0</text><text class="bc24-v" x="131" y="322">0</text><text class="bc24-v" x="189" y="322">0</text>
<text class="bc24-t" x="250" y="300" text-anchor="middle">max</text>
<text class="bc24-s" x="300" y="236">pseudo label of the soundscape clip</text>
<rect class="bc24-abar" x="315" y="322" width="36" height="8"/>
<rect class="bc24-abar" x="373" y="282" width="36" height="48"/>
<rect class="bc24-abar" x="431" y="314" width="36" height="16"/>
<text class="bc24-v" x="333" y="316">0.1</text><text class="bc24-v" x="391" y="276">0.6</text><text class="bc24-v" x="449" y="308">0.2</text>
<text class="bc24-t" x="520" y="300" text-anchor="middle">=</text>
<g class="bc24-mx">
<text class="bc24-s" x="560" y="236">mixed target (elementwise max)</text>
<rect class="bc24-bar" x="575" y="250" width="36" height="80"/>
<rect class="bc24-abar" x="633" y="282" width="36" height="48"/>
<rect class="bc24-abar" x="691" y="314" width="36" height="16"/>
<text class="bc24-v" x="593" y="246">1.0</text><text class="bc24-v" x="651" y="276">0.6</text><text class="bc24-v" x="709" y="308">0.2</text>
</g>
<text class="bc24-v" x="73" y="348">X</text><text class="bc24-v" x="131" y="348">Y</text><text class="bc24-v" x="189" y="348">Z</text>
<text class="bc24-v" x="333" y="348">X</text><text class="bc24-v" x="391" y="348">Y</text><text class="bc24-v" x="449" y="348">Z</text>
<text class="bc24-v" x="593" y="348">X</text><text class="bc24-v" x="651" y="348">Y</text><text class="bc24-v" x="709" y="348">Z</text>
<text class="bc24-s" x="400" y="384" text-anchor="middle">applied to 25 to 45% of training samples; the model must still find bird X under real field noise</text>
</svg>
<figcaption>2nd place's soundscape mixing: a real-site soundscape clip is scaled by a random loudness factor and added to a clean training clip, and the targets merge by elementwise max (synthetic picture, illustrative label values).</figcaption>
</figure>

In 25 to 45% of training samples he took a random 5-second soundscape clip, scaled it by `10**uniform(ampExpMin, ampExpMax)` (exponents between −1.0 and 0.2, so about 0.1 to 1.6 times), and **added it to the training clip**, with both waveforms multiplied by a random factor. The target became the elementwise maximum of the training label and the clip's pseudo-label. The animation shows one sample: bird X now sits in real Western Ghats background, labelled "X for sure, plus whatever the ensemble heard in that clip". One move does three jobs: realistic **noise augmentation**, **extra data** with soft labels, and **distillation** from an ensemble better than any single model. The working note counts "401947 soft pseudo labels" from the 8,444 soundscapes.

### The mechanism

The backbone is `tf_efficientnet_b0_ns` with GeM pooling and five dropout layers before the classifier. Six final models varied mel settings (64 or 128 bands, hop 512 or 1024, images 64 × 64 to 256 × 256), mixing chance and loudness range. Training ran 50 epochs, one-cycle cosine, peak learning rate 1e-3, with flips, coarse dropout, mixup and time/frequency stretching. Instead of one best epoch he used **checkpoint soups**, averaging every checkpoint from epochs 13 to 50 that improved any of four validation metrics: "more stable and sometimes even better LB scores."

![adsr's three pseudo-label rounds: public AUC 0.70065, 0.71090, 0.72528, 0.71716 and private 0.61738, 0.67084, 0.69035, 0.69527; stage 2 was selected on public, stage 3 was best on private](/imgs/blogs/kaggle-birdclef-2024-solutions-7.webp)

Then he **repeated the cycle** three times: the best ensemble relabels the soundscapes, new models train on the mixes. Private climbed every round (+0.05346, +0.01951, +0.00492), the diminishing shape you expect from self-training. Public peaked at round 2, so round 3, which would have scored 0.69527 and won, was not submitted: "public LB score unfortunately didn't show the expected improvement." Inference averaged six models' sigmoid outputs, added neighbours at half weight, and used "a 2h timer to prevent submission timeouts". The working note adds that models 1 and 2 alone reach 69.694% private, above the winning score.

### The six models, and what they cost

Lasseck's [working note](https://ceur-ws.org/Vol-3740/paper-199.pdf) (CC BY 4.0) publishes the whole ensemble. All six share seed-42 BC24 folds and settings except where shown; model 5 uses a tenfold split, seed 70 and extra data.

| Model | Mel bins, hop | Image | Mix chance | Loudness exponent | Minutes | Public | Private |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 128, 512 | 256 x 256 | 35% | −0.5 to 0.1 | ~50 | 73.270 | 68.521 |
| 2 | 128, 512 | 256 x 256 | 40% | −1.0 to 0.2 | ~50 | 71.975 | 68.533 |
| 3 | 128, 1024 | 128 x 128 | 45% | −0.5 to 0.1 | ~17 | 71.104 | 68.116 |
| 4 | 64, 1024 | 64 x 128 | 30% | −0.5 to 0.1 | ~12 | 69.936 | 67.445 |
| 5 | 64, 1024 | 64 x 128 | 30% | −0.5 to 0.1 | ~12 | 69.124 | 64.543 |
| 6 | 64, 1024 | 64 x 64 | 25% | −0.5 to 0.1 | ~11 | 69.309 | 65.862 |

![adsr's six single models plotted as private AUC against inference minutes, with marker size showing the mel image size: the two 256 by 256 models cost about 50 minutes each and lead, the small ones cost 11 to 12 minutes](/imgs/blogs/kaggle-birdclef-2024-solutions-20.webp)

The six add up to about 152 minutes, more than the 120 allowed, which is why the notebook runs a timer that stops at 118 minutes and masks whatever was not predicted; the published 6-model notebook warns that the score may vary. Models 1 and 2 alone (about 1 hour 10 minutes) reach 69.694% private and are stable. The note's best single model, a SED with frequency-band attention on pseudo-labels, scored 69.701%.

The stage ablation in the note (public and private AUC, percent):

| Stage | Pseudo-labels from | Single model (ID 4) | Ensemble |
| --- | --- | --- | --- |
| 0 | none | 65.735 / 59.270 | 70.065 / 61.738 |
| 1 | stage 0 ensemble | 69.165 / 66.119 | 71.090 / 67.084 |
| 2 | stage 1 ensemble | 69.936 / 67.445 | 72.528 / 69.035 |
| 3 | stage 2 ensemble, rescaled to 0 to 1 | 71.154 / 67.683 | 71.716 / 69.527 |

The single model gains 6.8 private points at stage 1 and only 0.2 at stage 3, while the ensemble gains more than it. The inference post-processing, from the [published notebook](https://www.kaggle.com/code/mariotsaberlin/bc24-2nd-place-refactored) (a [2-model version](https://www.kaggle.com/code/mariotsaberlin/bc24-2nd-place-refactored-2models) also exists):

```python
preds[start_ix:end_ix] = preds_file + neighbouringAggregationFactor * next_preds + neighbouringAggregationFactor * prev_preds  # Aggregating with neighbouring predictions
```

`next_preds` and `prev_preds` are the file's scores shifted by one window with a row of zeros at the end or start, and the factor is 0.5. The sum is not renormalised, which is harmless for a ranking metric inside one window position, though it gives the first and last windows one neighbour fewer than the rest.

**Assessment.** The gain is real and large: 0.073 private from stage 0 to stage 2 ensemble rows, far bigger than any modelling choice in Table 4. It is also the most transferable idea here (mix real deployment background, with soft labels, into clean training data). The fragile part is the stopping rule: with no local validation, the public board said stop at stage 2 and the private board preferred stage 3.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Old methods did not transfer | not stated | Restart from public notebook | 0.65 to 0.66 public | New baseline |
| 2 | Inference over an hour | Smaller model allows bigger ensembles | EfficientNet-B0, smaller images | 11 to 12 min for the smallest models | Switch to B0 |
| 3 | Early stopping unstable | Averaging stabilises | Soup of epochs 13 to 50 | not stated numerically | Use soups |
| 4 | Train and test sound different | Mixed pseudo-labelled clips help | Stages 0 to 3 | private 0.61738 to 0.69527 | Three rounds |
| 5 | Stage 3 best only on private | not stated | Compare submissions | 0.69527 vs 0.69035 | Submitted stage 2 |

**Where 2nd disagreed with 1st.** Kefir won with CE; Lasseck used BCE plus focal with secondaries at 1.0. Kefir added soundscapes once as files; Lasseck blended them into every sample and iterated. Both used EfficientNet-B0, and they finished 0.000037 apart.

## 7. Third place: NVBird, two levels of models

NVBird (cpmpml, christofhenkel, theoviel) wrote what reads like an engineering plan for the CPU clock.

### The idea: train big where time is free, submit small where it is not

The CPU limit binds the submission, not anything before it. **Level 0** had "no CPU constraint": EfficientViT b0, b1 and m3, many small CNNs, an SED `tf_efficientnetv2_s`, and AVES base and large (self-supervised raw-waveform models). Those ensembles labelled 5-second soundscape clips. The repositories show that this list is the union of three separate pipelines, and they do not all use big teachers. **Level 1** trained fast students, EfficientViT-B0 and MnasNet-100 on 224 × 224 log-mel, on train audio plus those clips: "When ensembling several models larger than the ones used at second level we perform what is known as model distillation."

![NVBird's three pipelines as three lanes: CPMP's EfficientViT-B0 teachers label soundscapes for EfficientViT-B0 students of the same size, Dieter uses B1, SED and AVES teachers, Theo uses several small CNNs, and fourteen student models are averaged into the 0.689970 submission](/imgs/blogs/kaggle-birdclef-2024-solutions-18.webp)

**Distillation** teaches a small model to copy a big one's soft probabilities, which carry more than a hard label ("30% like species Y"). In CPMP's pipeline each batch held 128 train clips and 192 soundscape clips (48 × 4), so students saw more test-site audio than focal audio; Dieter's used 128 and 96, Theo's 128 and 128 across four GPUs. Five folds of EfficientViT-B0 ran in 40 minutes in ONNX; the final blend used 14 sets of weights from three pipelines sharing one mel computation.

### The mechanism, and the small things that mattered

**Data:** 2024 plus forum-shared Xeno-canto and earlier years' recordings of the same species, capped at the 500 most recent per species because "adding all extra data leads to severe class imbalance that was detrimental"; rare classes upsampled to 10 per fold; crops within the first or last 6 seconds; additive mixup. **Masked secondaries:** background birds listed on a Xeno-canto file have no timing, so their loss was multiplied by zero: "improves LB by about 0.01." **Post-processing:** neighbour smoothing with kernel [0.1, 0.2, 0.4, 0.2, 0.1] gave "+0.01 on our best selected sub"; a file-level boost `P + (P_max + P.mean() - P_max.mean()) * 0.8` "seemed to work great and didn't in the end" (−0.002 on the selected submission after the deadline). **Runtime:** OpenVINO was twice as fast as PyTorch, but "we noticed a drop of about 0.01 when using Openvino compared to ONNX", so ONNX.

Code: [jfpuget/birdclef-2024](https://github.com/jfpuget/birdclef-2024), [ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter](https://github.com/ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter), [TheoViel/kaggle_birdclef2024](https://github.com/TheoViel/kaggle_birdclef2024). EfficientViT: [Cai et al.](https://arxiv.org/pdf/2205.14756), [Liu et al.](https://arxiv.org/pdf/2305.07027); AVES: [earthspecies/aves](https://github.com/earthspecies/aves).

### Three pipelines, read from the code

The repositories ([CPMP](https://github.com/jfpuget/birdclef-2024), Apache-2.0; [Dieter](https://github.com/ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter), no licence file; [Theo Viel](https://github.com/TheoViel/kaggle_birdclef2024), MIT) correct a natural reading of the writeup. CPMP's teachers are five EfficientViT-B0 models and so are his students: **self-distillation, same size**. A comment from CPMP confirms it: the best second-level model selected used pseudo-labels from EfficientViT-B0 only. The bigger teachers belong to the other two pipelines.

| | CPMP | Dieter | Theo |
| --- | --- | --- | --- |
| Teachers | 5x EfficientViT-B0, 30 epochs | EfficientViT-B1 at 288 px (20 ep), SED EfficientNetV2-s (50 ep), AVES birdaves-biox-base (100 ep), 5 seeds each | EfficientViT-B0, MnasNet-100 and others, 20 epochs, 4 folds |
| Students | 5x EfficientViT-B0, 88 epochs | EfficientViT-B0, 20 epochs | EfficientViT-B0 and MnasNet-100, 60 epochs |
| Secondary labels | masked | 0.5 for AVES, 1 for SED, masked elsewhere | masked |
| Pseudo-labels | per teacher fold, file-max boosted | plain mean of 3 teachers | mean, file-max boosted |

The shared student front end is a 224 x 224 log-mel (FFT 1536, hop 717, 90 to 14,000 Hz in CPMP's code). CPMP trained on one V100 of a DGX1; Theo's notebook output shows an RTX 6000 Ada. No team published training hours. CPMP's pipeline alone scored 0.689566 private, which by itself would have taken third place; Theo's repository reports about 0.72 public and 0.69 private for his alone.

Masked secondaries, the writeup's +0.01, are two lines in [Theo's loss](https://github.com/TheoViel/kaggle_birdclef2024/blob/5ae1f1824deccb80cca37884ea9c1265ffe9a06e/src/training/losses.py#L101-L106):

```python
        if self.mask_secondary:
            assert len(loss.size()) == 2, "Do not average per class before masking"
            loss *= (1 - secondary_mask)
```

The loss is kept per clip and per species, and the entries for background species are multiplied by zero, so the model is pushed neither towards nor away from them. Pseudo-labelled clips carry an all-zero mask, so all 182 species count there.

The pseudo-labels were post-processed before the students saw them. In [Theo's dataset code](https://github.com/TheoViel/kaggle_birdclef2024/blob/5ae1f1824deccb80cca37884ea9c1265ffe9a06e/src/data/dataset.py#L294-L308):

```python
            dfg_max = df[["group"] + CLASSES].groupby('group').max().reset_index()
            dfg_mean = df[["group"] + CLASSES].groupby('group').mean().reset_index()

            delta = dfg_mean[CLASSES].mean(1) - dfg_max[CLASSES].mean(1)
            for c in CLASSES:
                dfg_max[c] += delta
```

Working in logits, it takes each species' maximum over the 48 windows of a recording, shifts all maxima so their average equals the recording's average logit, and then averages each window half and half with that value. A species heard clearly once becomes a little more likely everywhere in that recording.

The scored submission is version 1 of the [inference notebook](https://www.kaggle.com/code/cpmpml/birdclef-2024-inf-ens-08?scriptVersionId=182640226) (the latest version differs). Its licence is not shown, so here it is as pseudocode: average the 14 models' logits; add 0.8 times the shifted per-species file maximum; apply sigmoid; smooth each species with the 5-tap kernel, padding the edges with the edge value. Only backbones were exported to ONNX (after rounding weights to 16-bit precision), with one mel computation shared by all 14.

![NVBird's file-level boost on a synthetic six-window file: the confident species keeps its order across windows while the species never heard in the file is pushed down to zero](/imgs/blogs/kaggle-birdclef-2024-solutions-19.webp)

```python
# Illustrative toy of the file-level boost in NVBird's scored notebook (v1).
import math
sig = lambda z: 1 / (1 + math.exp(-z))
# logits after averaging the 14 models: rows = 6 windows, columns = species A, B
logits = [[-4.0, -5.0], [-1.0, -5.0], [2.0, -5.0], [-2.5, -4.5], [-4.0, -5.0], [-4.0, -5.5]]
cols = list(zip(*logits))
mean_all = sum(map(sum, logits)) / 12
file_max = [max(c) for c in cols]
shift = mean_all - sum(file_max) / len(file_max)
boost = [m + shift for m in file_max]
print("file max:", file_max, " shift: %.3f" % shift, " boost:", [round(b, 3) for b in boost])
for k, name in enumerate("AB"):
    before = [sig(v) for v in cols[k]]
    after = [sig(v + 0.8 * boost[k]) for v in cols[k]]
    print(name, "before", " ".join(f"{p:.3f}" for p in before))
    print(name, "after ", " ".join(f"{p:.3f}" for p in after))
```

```console
file max: [2.0, -4.5]  shift: -2.375  boost: [-0.375, -6.875]
A before 0.018 0.269 0.881 0.076 0.018 0.018
A after  0.013 0.214 0.846 0.057 0.013 0.013
B before 0.007 0.007 0.007 0.011 0.007 0.004
B after  0.000 0.000 0.000 0.000 0.000 0.000
```

The boost adds one number per species per file, so the order of windows inside a file never changes; only the comparison **between files** moves. That is why it can help or hurt: it bets that a species heard loudly once in a file is present in its other windows. The team measured +0.02 public at first, then −0.002 on their selected submission and +0.004 on their best unselected one, so the selected run carried a trick that cost it slightly.

**Assessment.** Distillation here is mostly iteration plus averaging, not transfer of capacity: CPMP's same-size pipeline was the strongest one they had on its own. That makes the recipe cheap to copy. Masking secondaries (+0.01 public) transfers to any weak-label audio problem; the file boost does not. Compared with 2nd place, NVBird kept soundscape clips as separate training items instead of mixing them into focal clips; compared with 1st, it spent far more training compute for a slightly lower score. Comments add two practical facts: local CV stopped correlating with the leaderboard above 0.65, and the team deliberately did not tune seeds.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | CPU limit binds submission only | Distil big into fast | Level 0 labels, level 1 learns | 0.689970 private | Two levels |
| 2 | All extra data unbalances | Cap per class | 500 per species | not stated numerically | Cap |
| 3 | Secondaries untimed | Mask their loss | Loss × 0 | about +0.01 LB | Keep |
| 4 | Neighbours share birds | Smooth ±2 windows | 5-tap kernel | +0.01 selected | Keep |
| 5 | AVES helped public | not stated | AVES in level 0 | "detrimental on private" | Kept in 2 pipelines |
| 6 | No reliable validation | not stated | CV and past-year study | "quite inconclusive" | Picked by public |

Row 6 is sobering: "We had individual models submitted with private scores above 0.70, but we did not include them." 1st (0.691749), 2nd (0.69527) and 7th (0.690440) also left better runs unselected. NVBird differed from the first two in BCE with masked secondaries, ONNX, capped extra data and three separately built teacher sets; all three share the decisive move of turning soundscapes into labelled data with something better than the submitted model.

## 8. Ranks 4 to 10

### 4th: Team Cerberus, no pseudo-labels and a stack of small wins

Team Cerberus (tamotamo, yokuyama, ajobseeker) led the public board, finished 4th, and listed "Pseudo labeling using unlabeled data" among failures. **Model A** followed the 2023 2nd-place pipeline (`seresnext26ts`, `rexnet_150`, the latter pretrained on 2021 to 2023, 128 mels, hop 627, 15 to 20 second crops, BCE). **Model B** was `inception-next-nano` with an attention head and Sumup (adding two waveforms and taking the union of their labels). **Model C** read the raw signal: 5 seconds at 16 kHz, 80,000 samples reshaped to 625 × 128, into an EfficientNet-B0 SED head with focal loss. Augmentation added background noise, pink noise, mixup, cutmix and 50 hand-cut soundscape backgrounds. Lacking CV, they built a **synthetic validation set** of Xeno-canto clips over soundscape noise.

![Post-processing on one species over 48 windows: raw scores and the same after the [0.1, 0.2, 0.4, 0.2, 0.1] kernel, a quiet species halved by the cut-off rule, and Team Cerberus's staircase from 0.667 to 0.6877 private as each step was added (synthetic series, real staircase)](/imgs/blogs/kaggle-birdclef-2024-solutions-9.webp)

Their gains came at inference (right of the figure): a weighted mean (0.15 B + 0.25 A rexnet + 0.3 A seresnext + 0.3 C) scored 0.667 private; **2.5-second shifted TTA** (predict on shifted windows and average) 0.676; a geometric-mean term 0.677; **smoothing** 0.685; and a **cut-off**, halving a species in a file whose 48 windows all sit at or below 0.10, 0.6877. The left panel shows the shapes on a synthetic species: smoothing spreads a confident peak and shrinks a lone spike; the cut-off pushes absent species down, which helps ranking across files. OpenVINO INT8 made models 30 to 40% faster.

The kernel drawn in the left panel above is penguin46's; Cerberus states no smoothing weights.

The team released both halves of the code ([mel models](https://github.com/yoku001/BirdCLEF2024-4th-place-solution-melspec), a fork of the [2023 2nd-place solution](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution), and [raw-signal models](https://github.com/tamotamo17/BirdCLEF2024-4th-place-solution-raw-signal), both Apache-2.0), plus inference notebooks ([one](https://www.kaggle.com/code/yokuyama/bc24-4th-place), [two](https://www.kaggle.com/code/ajobseeker/b24-final?scriptVersionId=182393504)). Their per-model table is the cleanest ablation of test-time augmentation in the competition (public / private):

| Model | Plain | With 2.5 s shifted TTA |
| --- | --- | --- |
| B, inception-next-nano | 0.668 / 0.623 | not reported |
| A, rexnet_150 | 0.676 / 0.641 | 0.690 / 0.649 |
| A, seresnext26ts | 0.682 / 0.645 | 0.693 / 0.651 |
| C, raw signal | 0.673 / 0.620 | 0.691 / 0.636 |
| Weighted mean | 0.717 / 0.667 | 0.731 / 0.676 |

TTA is worth 0.006 to 0.016 private per model. The ensemble row is far above every member (0.667 against a best single of 0.645), which is where the raw model earns its place: it is the weakest member and still carries weight 0.3. A further step, taking the maximum with neighbouring windows, reached 0.749 / 0.689 and was not submitted because it lowered scores on one in four of their test datasets.

The raw model's input is made by [folding the waveform](https://github.com/tamotamo17/BirdCLEF2024-4th-place-solution-raw-signal/blob/d931f7a280a6e7bc4703ccdf837aa81d4620fabf/modules/models.py#L56-L61):

```python
    def __reshape(self, x):
        bs, d = x.shape
        reshaped_tensor = x.view(bs, d//self.reshape_factor, self.reshape_factor)
        x = torch.unsqueeze(reshaped_tensor, dim=1)
        x = torch.cat([x, x, x], dim=1)
        return x
```

The 1D signal is cut into rows of `reshape_factor` samples, stacked into a picture and copied into three channels. The published training notebook sets the factor to 200 (a 400 x 200 picture, with an average-pool and linear head), while the writeup describes 625 x 128 with an SED head; which one was submitted is not knowable from outside. The 16 kHz signal is made by keeping every second sample with no low-pass filter, starting at a random offset in training, which doubles as augmentation and also folds high frequencies back into the band. INT8 quantization (30 to 40% faster) was used in only one of the two final submissions.

**Assessment.** No single trick is large; the score is the sum of an ensemble of unlike models, TTA and two post-processing rules. It transfers well where CPU time allows a second pass; NVBird tried the same shifted TTA and dropped it because it doubled inference for a small gain. Cerberus led the public board and fell to 4th, so the selection by public score and synthetic validation was slightly optimistic. Team notes: ensemble weights were chosen roughly, and local hardware was an RTX 4090 plus Colab T4.

### 5th: coolz, a waveform folded into an image

![coolz's raw-waveform model: 5 seconds at 32 kHz is 160,000 samples, reshaped into a 2 × 1000 × 80 block for HGNet-B0; Team Cerberus's Model C does the same with 80,000 samples into 625 × 128; the raw model, mel model and fused model score 0.666671, 0.672360 and 0.660503 private, the ensemble 0.687173](/imgs/blogs/kaggle-birdclef-2024-solutions-10.webp)

coolz worked alone on 2024 data with no pseudo-labels. Five seconds at 32 kHz is 160,000 numbers; coolz **reshaped the raw waveform into a 2 × 1000 × 80 block** and fed it to HGNet-B0, an image network, so the filters must learn frequency structure themselves. A second model was EfficientNet-B0 on a fine 512-band mel spectrogram (FFT 4096); a third fused both. Training used BCE, XY cutout and mixup at probability 1. Alone, the raw model trails the mel model on private (0.666671 vs 0.672360); the ensemble 0.5 raw + 0.4 mel + 0.1 fused reached 0.687173, about 0.0148 above the best single. Its value is **different mistakes**. The overview: 4th and 5th "produced a raw-waveform model" and were "the highest-ranking competitors who did not use pseudo-labeling".

The writeup does not link training code, but a GitHub repository whose solution notes match it exists ([610265158/bird24](https://github.com/610265158/bird24), no licence file, so paraphrased here). The raw model's fold is, in pseudocode:

```python
# pseudocode of the input fold, after 610265158/bird24
x = waveform                      # 160000 samples (5 s at 32 kHz)
x = split_even_and_odd(x)         # 2 channels x 80000: two 16 kHz waves
x = cut_into_rows_of_80(x)        # 2 channels x 1000 x 80
```

A comment from coolz explains the choice: interleaved samples become two 16 kHz waves, and two channels keep the input small. The mel model and raw model trained for 50 epochs with AdamW (lr 1e-3, weight decay 1e-2), cosine decay, 800 warm-up iterations, batch 32, random 5 s crops and mixup at probability 1; secondary labels were set to 1. The solver spent about two months at 2 to 3 hours a day, and the ensemble needs about 2 hours of inference.

| Model (folds used) | Public | Private |
| --- | --- | --- |
| raw HGNetV2-B0 (3 of 5) | 0.720354 | 0.666671 |
| mel EfficientNet-B0 (1 of 5) | 0.708198 | 0.672360 |
| fused raw + mel (1 of 5) | 0.698408 | 0.660503 |
| 0.5 raw + 0.4 mel + 0.1 fused | 0.743960 | 0.687173 |

**Assessment.** The fused model is worse than either parent, and the blend is 0.0148 above the best single: the gain is decorrelation, not strength. The author also notes that single models were sensitive to the random seed and that the weights were picked because raw and mel scored alike. It is a cheap idea to transfer (no extra labels, no extra data), but it is the choice to make when you skip pseudo-labelling rather than instead of it. coolz also writes in the comments that not adding post-processing or earlier-year data was a regret.

### 6th: penguin46, choosing the loud part

![RMS crop sampling on a synthetic 30-second recording: the first 5 seconds catch the intro, a random crop misses the call, and the loudest 5 seconds by RMS land on it; the writeup ranks RMS sampling above first-5-seconds above random, worth +0.010](/imgs/blogs/kaggle-birdclef-2024-solutions-11.webp)

penguin46 built on the 2023 2nd-place pipeline with resnet18d, resnet34d and efficientnetv2_s. **RMS crop sampling**: RMS is average loudness, and crops chosen by it tend to contain the call: "RMS sampling > using first 5sec > random sampling", about +0.010. It answers Kefir's worry about birdless chunks without a second model. **Per-chunk pseudo-label loss**: file-labelled training data is pooled by max over chunks, while pseudo-labelled soundscapes, labelled per chunk, get a per-chunk loss. Soft labels worked, hard thresholds did not; pseudo-labelling gave +0.02 to 0.03 public and +0.015 to 0.04 private. **Post-processing**: the same 5-tap kernel, then 0.8 × value + 0.2 × the species' file mean, +0.014 to 0.016. Extra training data cost about 0.02 public.

| Change (writeup) | Reported effect |
| --- | --- |
| RMS crop sampling instead of random or first 5 s | +0.010 |
| Pseudo-labelled soundscapes, per-chunk loss | +0.02 to 0.03 public, +0.015 to 0.04 private, before ensembling |
| Smoothing plus 0.2 file mean | +0.014 to 0.016 |
| Extra training data | about −0.02 public |

The writeup states neither the number of pseudo-label rounds nor the compute. It does show why loss shape matters: a file label says a bird is somewhere in the file, so taking the maximum over chunks before the loss lets silent chunks stay silent, whereas a soundscape pseudo-label is already per chunk and can be scored chunk by chunk. In the comments, Team Unicorn's author reports using BirdNET logit distillation instead of hard labels, and that averaging logits beat taking the maximum in mixup.

**Assessment.** The two cheapest items, the crop rule and the post-processing, are worth about +0.025 together and need no new model, which makes this the best return on effort in the top ten and the easiest to reuse on other weak-label audio. RMS is also the crudest: rain and insects are loud too, and Kefir's classifier-based filter answers the same problem with a model that can tell them apart. No code of the author's own was found; the base is the public 2023 pipeline.

### 7th: Team Unicorn, mining the soundscapes with BirdNET

![Team Unicorn: BirdNET at threshold 0.3 mines 34,829 15-second clips from 5,162 soundscapes, a second pass with their own models mines 67,260 clips from 6,654; their SED model climbs from 0.637508 to 0.675409 private as each set and knowledge distillation is added](/imgs/blogs/kaggle-birdclef-2024-solutions-12.webp)

honglihang (Lihang Hong, whose CLEF note gives the ablation) used **BirdNET**, the Cornell Lab's pretrained bird detector covering 181 of the 182 species (the Google classifier filled the gap), to find calls in the soundscapes. Detections above 0.3 became 15-second clips: 34,829 from 5,162 soundscapes; a second pass with their own models found 67,260 from 6,654. The SED `tf_efficientnetv2_s` climbed from 0.637508 (weak labels) to 0.653730 with the first set, 0.667098 with knowledge distillation (`0.1 × hard BCE + 0.9 × soft KL × T²`, T = 20, which softens the teacher so the student learns rankings among unlikely species), and 0.675409 with the second set. A separate SED model (SeResnext26t, per the writeup) on **66 rare species** beat the all-species model on 43 of them. INT8 cut the SED encoder from 100 to 80 minutes; quantizing the CNN cost 0.01. Failures: adding validation data (−0.01), species weights, Indian geographic weighting, sampler reweighting, and BirdNET embeddings as features.

Hong's [working note](https://ceur-ws.org/Vol-3740/paper-198.pdf) (CC BY 4.0) gives the ablation table; no 2024 code was found.

| Model | Distillation | Data | Public | Private |
| --- | --- | --- | --- | --- |
| SED V2-s | no | weak labels | 0.651293 | 0.637508 |
| SED V2-s | no | plus soundscapes (BirdNET-mined) | 0.680923 | 0.653730 |
| SED V2-s | yes | plus soundscapes (BirdNET-mined) | 0.696951 | 0.667098 |
| SED V2-s | yes | plus soundscapes (own-model mined) | 0.701729 | 0.675409 |
| SED SeResnext26t | yes | own-model mined | 0.694686 | 0.681450 |
| CNN ResNet34d | yes | own-model mined | 0.694892 | 0.671009 |

Each step adds 0.008 to 0.016 private: the first mined set +0.0162, distillation +0.0134, the second mined set +0.0083. A second table tests oversampling soundscape and Western Ghats audio tenfold; public falls from 0.696951 to 0.679231. (Its private column pairs rows inconsistently with the table above, so it is not quoted.) Comments add detail: the mel input is stacked with its delta and delta-delta into three channels, each species is drawn with probability 1/182, and each 15-second soundscape clip is folded to 10 seconds by zero-padding its last 5 seconds and summing them onto the first 10. The unquantized V2-s took about 95 minutes, which is what forced INT8, calibrated on the unlabeled soundscapes.

**Assessment.** This is the clearest controlled evidence in the competition that mining plus distillation works on a single model, with each component measured. The cost is heavy: a three-model ensemble needs INT8 to fit, and quantizing the wrong model costs 0.01. The writeup's three-subset ensemble scored 0.690440 private, above the winner, and was not selected.

### 8th: kapenon, a curriculum from other birds to these birds

![Left: kapenon's curriculum (pretrain on 2021 to 2023 species not in 2024, train on 2024, pseudo-label soundscapes, retrain on everything) and Tamo's three stages; right: Tamo's entropy filter on synthetic segments, a peaked prediction with entropy 0.64 kept and a flat one with entropy 2.06 dropped, the lowest 10% of 48 segments kept](/imgs/blogs/kaggle-birdclef-2024-solutions-14.webp)

**kapenon (8th)**, up from public 28th, used a **curriculum**: stages from general to specific. Step 0 pretrained on 2021 to 2023 species **not** in the 2024 list; step 1 trained 15 epochs on 2024 and its best model labelled the soundscapes; step 2 trained on the full 2024 data plus ff1010bird no-call clips and the pseudo-labelled soundscapes, with Sumix. Models were eca_nfnet_l0 (SED and CNN) and an EfficientNet-B0 SED, focal BCE, noise and masking augmentation, Google-classifier foreground filtering, three models in OpenVINO in about 90 minutes. Pseudo-labels looked "inaccurate" when visualized; multi-round PL and KD were untested.

In the figure above, "retrain on everything" means the 2024 audio, the no-call clips and the soundscapes, not the earlier-year files. The logic of step 0 is that birds outside the 2024 list teach the network what bird sound looks like without fixing any of the 182 decisions early. The foreground filter in step 1 keeps a random 5-second chunk among those where the Google classifier's maximum probability over all its species exceeds 0.5, and falls back to any chunk otherwise, so it asks "is this a bird" rather than "is this the labelled bird". That is a looser test than Kefir's and keeps more data. The front end is a 128-bin mel (FFT 1095, hop 500, 40 to 15,000 Hz), the loss is focal BCE with secondary labels at 1, and the three models (eca_nfnet_l0 as SED and as a 2D CNN, and an EfficientNet-B0 SED) are combined by averaging logits, which the author found slightly better than averaging ranks. The [inference notebook](https://www.kaggle.com/code/kapenon/bc2024-8th-place-solution-kapenon) is linked from the writeup.

No ablation or compute figures are given, and the author lists SED variants, other mixups, longer crops, heavier augmentation, multi-round pseudo-labelling, shifted TTA and distillation as insufficiently tested rather than as failures.

**Assessment.** kapenon rose from public 28th to private 8th, which fits a model that was not tuned to the public third, but with no ablation we cannot say which stage did the work. Pretraining on non-target species is the transferable part, and it sidesteps the failure others saw (1st and 9th got nothing from earlier years), possibly because it keeps the target species out of the first stage; that is our hypothesis, not a measured result.

### 9th: Aphysict, a loss that knows which world a clip came from

![Aphysict's CAD bottleneck: features from a 1024-wide bottleneck feed both the BCE head and a supervised contrastive loss whose labels are the domain (train audio 0, soundscape 1); public and private AUC against the loss weight and temperature both peak in the middle, at weight 1e-4 and temperature 0.10](/imgs/blogs/kaggle-birdclef-2024-solutions-13.webp)

Aphysict added a 1024-wide bottleneck ("actually 512 is better") to last year's model and a second loss from [Optimal Representations for Covariate Shift](https://arxiv.org/pdf/2201.00057), the CAD bottleneck. In practice it "use[s] data domains as labels (in our case, train data: 0, unlabeled_soundscapes: 1)" for a supervised contrastive (SupCon) loss on the bottleneck features; total loss = BCE + weight × SupCon. He is candid ("Honestly, I don't understand the math behind that"), so we do not guess the mechanism further. The charts plot his tables: weight 1e-4 best (0.68 public / 0.66 private), 1e-2 collapses to 0.56 / 0.57; temperature 0.10 best. Only cutmix and mixup; neighbour averaging added 0.01 to 0.02; an unselected nfnet pair scored 0.68 private. Pretraining on 2022/23, KD, entropy minimization and DANN failed. His closing: "On domain adaptation/generalization leaderboard Domainbed, simple baseline is hard to beat."

His two sweeps, as published (public / private):

| SupCon weight | Score | Temperature | Score |
| --- | --- | --- | --- |
| 1e-2 | 0.56 / 0.57 | 0.07 | 0.62 / 0.62 |
| 1e-3 | 0.66 / 0.63 | 0.09 | 0.65 / 0.65 |
| 1e-4 | 0.68 / 0.66 | 0.10 | 0.68 / 0.66 |
| 1e-5 | 0.65 / 0.64 | 0.11 | 0.65 / 0.66 |

The eca_nfnet_l0 baseline scored 0.65 public, so the best setting adds about 0.03. The [CLEF overview](https://ceur-ws.org/Vol-3740/paper-184.pdf) describes the intent as making training and unlabeled embeddings indistinguishable. The other ensemble members were tf_efficientnetv2_b0 (0.65 / 0.62) and rexnet_100 (0.63 / 0.64). No code for 2024 was found.

**Assessment.** A peak this narrow (one step either side loses up to 0.03, and a weight of 1e-2 loses about 0.1) found on the public board alone is fragile, and no seeds are reported; Team Epoch's seed study below shows 0.011 standard deviation from seed alone. Treat the gain as suggestive. It is still the only top-ten method that attacks the domain gap inside the loss without any labels on the soundscapes, which is worth trying when pseudo-labels are too poor to use.

### 10th: Tamo, keeping only the confident labels

**Tamo (10th)** trained in three stages (2021 to 2024, then 2024, then plus soundscapes) with efficientnetv2 b0 and b3, and chose **which pseudo-labels to trust**: each file's 48 segments were ranked by **entropy**, a measure of how spread out a prediction is, and only the lowest 10% were kept. In the figure, a peaked prediction has entropy 0.64, a flat one 2.06. Kept segments were mixed with labelled clips by signal-to-noise ratio at probability 0.5. The method was worth about +0.04 on the leaderboard.

The writeup adds a second filter to the entropy one: for each class, pseudo-label values below that class's top 90% threshold were set to zero, so a kept segment still carries only its stronger entries. It does not say whether the lowest-entropy tenth was taken within each file or across the whole set; the figure above draws the per-file version. Mixing is by signal-to-noise ratio: a kept segment is added to a labelled clip at a random positive ratio of around 50 (in decibels, as written), using an [open-source SNR mixing script](https://github.com/Sato-Kunihiko/audio-SNR), at probability 0.5, and the two label vectors are combined while staying soft. The models are tf_efficientnetv2_b0 and b3 on single-channel spectrograms, and the method builds on a [2023 discussion](https://www.kaggle.com/competitions/birdclef-2023/discussion/412922).

The only number is about +0.04 on the leaderboard for the pseudo-label scheme as a whole. There is no ablation table, no per-model score, no code and no compute figure, and the comments hold only congratulations.

**Assessment.** Entropy filtering trades coverage for precision, which suits a metric that punishes confident wrong rankings, but it has a known bias: segments a teacher finds easy are mostly the common, loud species, so rare species get few pseudo-labels, and macro AUC counts them equally. Kefir and Unicorn kept soft targets on everything or on thresholded detections instead. The idea transfers cheaply; the +0.04 may not, since it is measured against Tamo's own weaker baseline. Tamo climbed from public 23rd to private 10th.

## 9. Every other writeup

Seven Kaggle writeups sit below the top ten, grouped by approach.

**Earlier pipelines, reused.** **BestOverfitting (11th)** ran the 2023 4th-place model with EfficientNet B0/B1/B2 (128 mels, hop 512, secondaries at 1.0), pretrained on the first 15 seconds of 2021 to 2023 audio (2024 classes removed), then trained on 2024 plus ff1010bird no-call clips with flips, cutout and MixupV2 (ratio 0.3 to 0.7). Six models in ONNX: 0.7 public / 0.67 private, a single B2 0.68 / 0.67. Pseudo-labels, HuBERT and BirdNET distillation, heavy augmentation and extra mp3 data all failed.

**Smarter pseudo-labels and distillation.** **InnerVoice (15th)** pretrained on BirdSet XCM plus 2021 to 2023, trained eca_nfnet_l0 and EfficientNet-B0 with no-call and ESC-50 noise, and picked pseudo-labels by **uncertainty**: compare one clean prediction with eight dropout-noisy ones and keep the roughly 21,000 frames whose cosine distance falls below mean minus one standard deviation. Two PyTorch models scored 0.702 / 0.666; the author regrets not using OpenVINO. **Moyashii (18th)** compared distillation losses with NFNet teachers and EfficientNet students: logit KD (0.674996 / 0.639671 public / private) and DKD (0.657009 / 0.629826) did not clearly beat the plain student (0.681507 / 0.638541; logit KD was ahead by 0.001 on private only, and the team listed both as not working), while **multi-label KD**, a KL loss on both p and 1 − p per class, reached 0.695467 / 0.655356 in one setting and 0.693386 / 0.667936 in another; four students ran in OpenVINO.

**Public-notebook ensembles.** **aadityaporwal (25th, self-reported)** ensembled four public notebooks starting 10 days before the deadline; his CLEF note describes EfficientNet-B0 plus a pretrained B1 (0.653 private). **Sietse Schröder (31st)** averaged two public notebooks and blended 75% file average with 25% per window. A **27th-place post (self-reported, team not identified)** explains EfficientNet on 32 kHz mels with little method detail.

**The best working note, from rank 247.** **Team Epoch** (0.649145) won a best-working-note award for a domain-shift study: convnext_tiny and eca_nfnet_l0 on 256 × 256 mels, BCE, AdamW at 1e-4 for 50 epochs, ONNX/OpenVINO. Multiplying each window by the species' file mean gave about +0.02 on both boards and 1D MixUp about +0.03; CutMix "cuts out calls", and DANN, MDD and a call/no-call stage failed. Local AUROC near 0.995 stopped predicting public above about 0.98. (The overview says they used pseudo-labels; the note does not describe any, so that stays unverified.)

Their [working note](https://ceur-ws.org/Vol-3740/paper-211.pdf) and [code](https://github.com/TeamEpochGithub/iv-q4-birdclef-2024) (MIT) give the only cumulative augmentation ablation over five folds. Each row adds one augmentation to the rows above; values are fold means we computed from the note's Table 2.

| Step | Public | Private |
| --- | --- | --- |
| no augmentation | 0.6190 | 0.6017 |
| + PhaseShift | 0.6184 | 0.5990 |
| + AmplitudeShift | 0.6215 | 0.5984 |
| + CutMix1D | 0.6353 | 0.6021 |
| + MixUp1D | 0.6656 | 0.6308 |
| + CutMix2D | 0.6584 | 0.6289 |

![Team Epoch's cumulative augmentation ablation over five folds: the first three additions are flat within fold noise, adding 1D MixUp lifts both boards by about 0.03, and adding 2D CutMix does not help](/imgs/blogs/kaggle-birdclef-2024-solutions-21.webp)

Only the MixUp1D step (+0.029 private) clears the noise. A separate table reruns five seeds and finds standard deviations of 0.012 public and 0.011 private, with public and private correlating at just 0.25 across seeds (0.85 across the ablation). Two further fixes for the domain gap helped in their figures without a table: scaling test audio by 1/100 and subtracting a per-frequency noise floor. The mean-multiplier post-processing is a [few lines](https://github.com/TeamEpochGithub/iv-q4-birdclef-2024/blob/93cb636548d4f381d0733778b6fcb69a163eaf6c/src/modules/training/postprocessing/multiply_mean.py#L38-L48):

```python
        x_avg = np.zeros((x.shape[0] // 48, x.shape[1]))
        for i in range(0, x.shape[0], 48):
            sliced = x[i : i + 48]
            x_avg[i // 48] = (sliced**self.power).mean(axis=0) ** (1 / self.power)
        for i in tqdm(range(x.shape[0]), desc="Multiply meaning predictions"):
            x[i] = x[i] * x_avg[i // 48]
```

It computes each species' mean over a file's 48 windows and multiplies every window by it, pushing down species that never appear in that file. It is the same file-level bet as NVBird's boost and Cerberus's cut-off.

**Assessment.** This is the best evidence in the competition for how large the noise floor is: any single-run gain under about 0.02 here could be a seed. That should lower confidence in several small deltas quoted above, including ours.

Other CLEF notes without a Kaggle writeup: DS@GT, the other best-note winner (0.586 private), Konstantin Dmitriev (0.6374 private) and TUC Media Computing; their ranks are not stated anywhere.

![Technique matrix: the ten top teams against twelve techniques, with pseudo-labels on soundscapes 7 of 10, mixing augmentations 10 of 10, neighbour smoothing 6 of 10 and raw-waveform models 2 of 10](/imgs/blogs/kaggle-birdclef-2024-solutions-22.webp)

The matrix makes the pattern visible. **Pseudo-labels on the soundscapes: 7 of 10**, and the three without them substituted something (raw-waveform diversity at 4th and 5th, a domain-aware loss at 9th). Mixing augmentation appears in all 10 (penguin46's is confirmed in the comments), a CPU export runtime in 6 of 10, neighbour smoothing in 6 of 10 (the winner included), and 6 of 10 say local validation could not be trusted.

## 10. What did not work

- **Extra Xeno-canto, added freely:** hurt at 1st, 6th (about −0.02 public) and 11th; 3rd made it work only by capping at 500 per species.
- **Pseudo-labels, for some:** failed at 4th and 11th, looked "inaccurate" at 8th; hard thresholded labels failed at 6th.
- **Pretraining on earlier years:** failed at 1st, 9th and Team Epoch, worked at 4th, 8th and 10th.
- **BirdNET or Google-classifier embeddings as features:** failed at 4th and 7th, though the same models worked as filters and labellers (1st, 7th, 8th).
- **Adversarial domain adaptation:** DANN at 9th and Team Epoch, MDD at Team Epoch; entropy minimization "definitely useless" at 9th.
- **Alternative front ends:** PCEN, CWT, CQT, VQT and LEAF at 4th; STFT and mel normalization at 1st.
- **Other losses:** BCE and focal lost to CE at 1st; logit KD and DKD lost to MLD at 18th.
- **Heavier augmentation:** at 1st, 9th (masking overfit), 11th and Team Epoch (CutMix).
- **Reweighting:** species, geographic and sampler weights at 7th.
- **Public-only gains:** NVBird's file-max boost and AVES ("detrimental on private").
- **Quantizing everything:** INT8 on the CNN cost 0.01 at 7th; OpenVINO cost about 0.01 against ONNX at 3rd.

## 11. Lessons that transfer

1. **Unlabeled test-site audio is the most valuable data you have.** Seven of the top ten used it; Lasseck's rounds took private from 0.61738 to 0.69527.
2. **Use slow models offline, fast models online.** Google's classifier (1st), BirdNET (7th) and AVES ensembles (3rd) never ran in a submission, yet their knowledge did, through labels.
3. **Match the scoring function to the metric.** CE training with sigmoid scoring was worth +0.0443 at 1st; a per-species ranking metric wants species scored independently.
4. **Give back the context the grid takes away.** 10-second inputs (+0.0152 at 1st), shifted TTA (+0.009 at 4th) and smoothing (+0.01 at 3rd) all recover phrases the grid cut in half.
5. **Diversity can substitute for domain data.** 4th and 5th skipped pseudo-labels and added raw-waveform models.
6. **Without a validation set, fix your selection rule in advance.** Five of the top seven left a better private run unselected.

### If you enter a competition like this

- Divide the time limit by the number of windows and know every model's per-window cost first.
- Pseudo-label the in-domain audio with the best offline model, keep labels soft, measure each round.
- Clean training chunks with a pretrained domain model.
- Give predictions neighbour context, as longer inputs or post-processing.
- Add one model that hears differently (raw waveform, other mel settings).
- Compare ONNX and OpenVINO on score, not only speed.
- Build a test proxy (synthetic mixtures, a public/private correlation check).

Next in this track: [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions) shows where several of these pipelines came from, [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions) and [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions) carry the recipe into more taxa and a shorter clock, and [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes) lines up every year's strip. Before this one, see how [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) learned to detect silence and how [Rainforest Connection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) handled labels nobody gave.

## References

Ranks and scores come from the Kaggle leaderboard and the writeups below.

**Competition**

- [Overview](https://www.kaggle.com/competitions/birdclef-2024)
- [Working notes: announcing the winners](https://www.kaggle.com/competitions/birdclef-2024/discussion/506779)
- [Public notebook behind the 214-team tie](https://www.kaggle.com/code/zulqarnainalipk/birdclef-2024-species-identification-from-audio)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Team Kefir | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution) | [repo](https://github.com/arpoyda/BirdCLEF_2024) · [notebook](https://www.kaggle.com/code/chemrovkirill/birdclef-2024-1st-place-inference) |  |
| 2nd | adsr | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution) | [notebook](https://www.kaggle.com/code/mariotsaberlin/bc24-2nd-place-refactored) · [2 models](https://www.kaggle.com/code/mariotsaberlin/bc24-2nd-place-refactored-2models) | [note](https://ceur-ws.org/Vol-3740/paper-199.pdf) |
| 3rd | NVBird | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution) | [CPMP](https://github.com/jfpuget/birdclef-2024) · [Dieter](https://github.com/ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter) · [Theo](https://github.com/TheoViel/kaggle_birdclef2024) · [notebook](https://www.kaggle.com/code/cpmpml/birdclef-2024-inf-ens-08?scriptVersionId=182640226) |  |
| 4th | Team Cerberus | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-cerberus-4th-place-solution-team-cerberus) | [mel](https://github.com/yoku001/BirdCLEF2024-4th-place-solution-melspec) · [raw](https://github.com/tamotamo17/BirdCLEF2024-4th-place-solution-raw-signal) · [notebook 1](https://www.kaggle.com/code/yokuyama/bc24-4th-place) · [notebook 2](https://www.kaggle.com/code/ajobseeker/b24-final?scriptVersionId=182393504) |  |
| 5th | coolz | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/coolz-5th-solution) | [repo](https://github.com/610265158/bird24) |  |
| 6th | penguin46 | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/penguin46-6th-place-solution) |  |  |
| 7th | Team Unicorn | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2) |  | [note](https://ceur-ws.org/Vol-3740/paper-198.pdf) |
| 8th | kapenon | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution) | [notebook](https://www.kaggle.com/code/kapenon/bc2024-8th-place-solution-kapenon) |  |
| 9th | Aphysict | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/aphysict-9th-place-recap) |  |  |
| 10th | Tamo | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/tamo-10th-solution) |  |  |
| 11th | BestOverfitting | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/bestoverfitting-11st-solution) |  |  |
| 15th | InnerVoice | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/innervoice-public-20th-private-15th-solution) |  |  |
| 18th | Moyashii | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/moyashii-18th-place) |  |  |
| 25th (self-reported) | aadityaporwal | [discussion](https://www.kaggle.com/competitions/birdclef-2024/discussion/511564) |  | [note](https://ceur-ws.org/Vol-3740/paper-204.pdf) |
| 27th (self-reported) | not identified | [discussion](https://www.kaggle.com/competitions/birdclef-2024/discussion/511793) |  |  |
| 31st | Sietse Schröder | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/sietse-schr-der-31st-place-solution) |  |  |
| 247th | Team Epoch | [discussion](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-epoch-team-epoch-best-working-notes) | [repo](https://github.com/TeamEpochGithub/iv-q4-birdclef-2024) | [note](https://ceur-ws.org/Vol-3740/paper-211.pdf) |

**Code and earlier work**

- [BirdCLEF_2024 inference.py](https://github.com/arpoyda/BirdCLEF_2024/blob/4261b3c/src/inference.py)
- [BirdCLEF_2024 preproc_labels_train.py](https://github.com/arpoyda/BirdCLEF_2024/blob/4261b3c/src/preproc_labels_train.py)
- [BirdCLEF_2024 preproc_labels_unlabeled.py](https://github.com/arpoyda/BirdCLEF_2024/blob/4261b3c/src/preproc_labels_unlabeled.py)
- [AVES](https://github.com/earthspecies/aves)
- [Theo Viel losses.py](https://github.com/TheoViel/kaggle_birdclef2024/blob/5ae1f1824deccb80cca37884ea9c1265ffe9a06e/src/training/losses.py#L101-L106)
- [Theo Viel dataset.py](https://github.com/TheoViel/kaggle_birdclef2024/blob/5ae1f1824deccb80cca37884ea9c1265ffe9a06e/src/data/dataset.py#L294-L308)
- [BirdCLEF 2023 2nd-place solution](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution)
- [Cerberus raw-signal models.py](https://github.com/tamotamo17/BirdCLEF2024-4th-place-solution-raw-signal/blob/d931f7a280a6e7bc4703ccdf837aa81d4620fabf/modules/models.py#L56-L61)
- [open-source SNR mixing script](https://github.com/Sato-Kunihiko/audio-SNR)
- [2023 discussion](https://www.kaggle.com/competitions/birdclef-2023/discussion/412922)
- [iv-q4-birdclef-2024 multiply_mean.py](https://github.com/TeamEpochGithub/iv-q4-birdclef-2024/blob/93cb636548d4f381d0733778b6fcb69a163eaf6c/src/modules/training/postprocessing/multiply_mean.py#L38-L48)

**Papers**

- [Overview of BirdCLEF 2024 (Kahl et al.)](https://ceur-ws.org/Vol-3740/paper-184.pdf)
- [DS@GT working note](https://ceur-ws.org/Vol-3740/paper-202.pdf)
- [Training CNNs for complex soundscapes (Dmitriev)](https://ceur-ws.org/Vol-3740/paper-193.pdf)
- [TUC Media Computing working note](https://ceur-ws.org/Vol-3740/paper-206.pdf)
- [EfficientViT, multi-scale linear attention (Cai et al.)](https://arxiv.org/pdf/2205.14756)
- [EfficientViT, memory-efficient vision transformer (Liu et al.)](https://arxiv.org/pdf/2305.07027)
- [Optimal Representations for Covariate Shift (Ruan et al.)](https://arxiv.org/pdf/2201.00057)

**Related posts on this blog**

- [BirdCLEF](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Kaggle BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [Kaggle BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [Kaggle Cornell Birdcall Identification](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Kaggle Rainforest Connection Species Audio Detection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [Representing Sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [The Mathematics of Audio Signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
