---
title: "Kaggle Freesound Audio Tagging 2019: how the winners decided which noisy labels to trust"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 20 published writeups from Freesound Audio Tagging 2019 (DCASE 2019 Task 2): 80 everyday sounds, a small hand-labelled set and an 80-hour set with guessed labels, and the many ways the top teams filtered, relabelled, down-weighted or quarantined those noisy labels to win a rank-based metric under a one-hour kernel budget."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "audio-tagging", "noisy-labels", "spectrogram", "mixup", "pseudo-labeling", "dcase"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** Freesound Audio Tagging 2019 (April 4 to June 11, 2019, 880 teams, USD 5,000) asked for 80 probabilities per clip: is there a dog barking, a guitar, rain, a zipper? Training came in two piles: a **curated** pile of 4,970 clips (10.5 hours) labelled carefully by people, and a **noisy** pile of 19,815 clips (about 80 hours) cut from Flickr videos, with labels guessed from tags. The test set was labelled like the curated pile. Pretrained models were banned and inference ran in a one-hour GPU kernel. **Ruslan Baikulov won (private lwlrap 0.75980)** with a small attention CNN trained from scratch, curated clips partly relabelled by hand, a trusted slice of the noisy set and a softened loss on the rest. The top three finished within 0.00088, and a Kaggle re-run bug swapped first and second after the deadline. **The lesson:** everyone agreed that mixing clips helps; they disagreed on the noisy labels, and the winners measured, on curated folds, how much of that noise they could afford to believe.

The recipe strip below is the series' running summary, filled with the winner's choices. Five slots hold what had become 2019 defaults; the **Labels** slot decided this competition, and it gets most of this post.

![Rank 1 recipe strip: six slots from front end to inference, with the winner's choices for Freesound Audio Tagging 2019](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-2.webp)

**20 writeups found, all covered**: ten get full sections (ranks 1 to 9, plus rank 11 because rank 10 published nothing), the other ten a technique paragraph each. Kernels-only mechanics are explained in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work); the audio version is the series opener, [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work).

## 1. The task by ear

Picture a sound librarian handed 4,000 short recordings and 80 words (*bark, acoustic guitar, applause, chewing, drip, keys jangling, male speech, rain, zipper*, and so on) who must write a confidence next to every word for every recording. Several words can be true at once: a street clip can hold traffic, speech and a bicycle bell. That is **multi-label audio tagging**.

A model cannot listen, so competitors turned each clip into a picture. A **spectrogram** is a picture of sound: time runs left to right, pitch bottom to top, and darkness means loudness at that pitch at that moment. A **log-mel spectrogram** squeezes the pitch axis the way human hearing does and measures loudness in decibels. A bark is a short dark vertical smudge (brief, many pitches at once); a guitar note is a stack of thin horizontal lines, its harmonics; speech is a wavy band of those stacks. [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) builds spectrograms from scratch, and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) derives the Fourier transform underneath.

![Sound card: a clean curated bark clip, a long noisy Flickr clip tagged bark where the bark is faint, and a curated-style test clip with guitar and speech](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-1.webp)

The sound card above is the key picture. Left, a **curated** training clip: a few seconds, clean, the labelled sound obvious (4,970 such clips, about 75 per class, 10.5 hours). Middle, a **noisy** training clip: fifteen seconds of a Flickr video soundtrack tagged *bark* because the uploader typed "dog", with speech and wind across most of it and a bark you may or may not hear (19,815 clips, 300 per class, about 80 hours, 1.2 labels per clip on average). Right, a **test** clip, labelled by people like the curated set. The organisers' data page warned that this source difference meant a domain mismatch between noisy training data and test data was expected.

So a competitor had eight times more noisy audio than clean audio, and every hour of it came from the wrong place.

## 2. What made it hard

Three constraints stacked up, and each one shaped the winning recipes.

**The noisy pile lies in two ways.** Its labels are sometimes wrong (a "bark" clip with no audible bark), and even right labels sit in different sound: long, compressed video soundtracks full of talking. The rank-19 writeup found *slam* clips that were basketball, *tap* clips that were tap dancing and a lot of speech inside non-speech classes. Train on the noisy pile as if it were curated and the model learns the wrong sounds; ignore it and you discard most of your data.

**Nothing pretrained was allowed.** "External data and pre-trained models are **not** allowed." Every network was trained from scratch, which is why the top of the leaderboard is full of small CNNs designed for spectrograms. 9th place measured a DenseNet121 at 0.836 local CV against 0.872 for their small CNN.

**Kernels only, with a hard clock.** Final predictions came from offline Kaggle notebooks (at most 1 hour on GPU or 4 on CPU), re-run on a hidden stage-2 test set roughly three times the public one. Eric Bouteillon (8th) predicted the public test in under 1,000 seconds so the private set would take about 3,000, inside the 3,600-second limit with a 20% margin.

| Assumption a newcomer brings | Reality in this competition |
|---|---|
| More training data always helps | Raw noisy data helped some pipelines and hurt others; what helped was the right subset, used the right way |
| Start from an ImageNet model | Banned; small CNNs designed for spectrograms won |
| Validate on a random split of all training data | Validate on curated clips only, because the test set is curated-like |
| Tune for the public leaderboard | The public board used about a quarter of the test clips; the stage-2 re-run decided the prizes |

## 3. The metric on a toy example

The score is **lwlrap**, short for *label-weighted label-ranking average precision*. The plain-English version: for every clip, sort the 80 labels by your score. For every label that is truly present, ask "what fraction of the labels I ranked at or above this one are actually present?" Average those fractions over every true label in the test set, giving each one equal weight.

![Worked lwlrap example: three clips, four labels each, ranked by score, with the precision at each true label and the final average](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-3.webp)

The toy above has three clips and four classes. Clip A is a guitar, ranked first: precision 1. Clip B holds rain and speech; rain is ranked first (precision 1), speech third behind a wrong *bark*, so at rank 3 two of the three labels are true (precision 2/3). Clip C is a bark ranked second behind *guitar*: precision 1/2. The four true labels average to (1 + 1 + 0.67 + 0.50) / 4 = 0.79. Averaging per clip instead would give 0.78, because clip B has two true labels and lwlrap counts each one. Here is the same computation as an illustrative toy, not any team's code:

```python
import numpy as np

def lwlrap(truth, scores):
    """Label-weighted label-ranking average precision (illustrative toy)."""
    hits, total = 0.0, 0
    for y, s in zip(truth, scores):
        order = np.argsort(-s)                 # labels, best score first
        rank_of = np.empty_like(order)
        rank_of[order] = np.arange(1, len(s) + 1)
        for k in np.flatnonzero(y):            # every true label of this clip
            r = rank_of[k]
            # how many true labels sit at rank r or better?
            above = sum(1 for j in np.flatnonzero(y) if rank_of[j] <= r)
            hits += above / r
            total += 1
    return hits / total

labels = ["bark", "guitar", "rain", "speech"]
truth = np.array([[0, 1, 0, 0],    # clip A: guitar
                  [0, 0, 1, 1],    # clip B: rain + speech
                  [1, 0, 0, 0]])   # clip C: bark
scores = np.array([[.1, .7, .3, .2],
                   [.4, .1, .6, .3],
                   [.3, .5, .2, .1]])
print(f"lwlrap = {lwlrap(truth, scores):.4f}")
```

```console
lwlrap = 0.7917
```

Two consequences mattered to the winners. First, only the **order** of labels within a clip counts; a model that outputs 0.3 for the right label and 0.2 for every wrong one scores perfectly. Dmytro Danevskyi (3rd) built his loss around exactly that observation. Second, because a single clip contributes once per true label, rare multi-label clips weigh a little more than single-label ones.

## 4. The scorecard

![Top 10 private lwlrap as a dot plot, with the 0.00067 gap between first and second and the post-deadline swap marked](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-4.webp)

The top ten sit inside 0.0158 lwlrap, the top three inside 0.00088. After the deadline Kaggle announced "a bug related to dataset versioning" (topic 98017) and re-ran affected kernels; the community solution index records that the eventual 1st place had been 2nd before the fix, and vice versa. The API shows a public score of 0.00000 for every team, so stage-1 public numbers survive only where a writeup quoted them.

| Rank | Team | Private lwlrap | Family | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Ruslan Baikulov | 0.75980 | attention CNN, stacked | hand relabelling, trusted noisy subset, Lsoft on noisy, SigmoidConcat mixing | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924) |
| 2 | the art of ensemble | 0.75913 | 9-layer CNN, stacked | max over time, average over pitch; global clip statistics; noisy pretraining | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815) |
| 3 | Dmytro Danevskyi | 0.75892 | shallow 2D + 1D CNNs | rank loss (LSEP), frequency channel, OR-mixup, iterative noisy pseudo-labels | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97926) |
| 4 | [kaggler-ja/AIMS] OUmed | 0.75787 | ResNet34 + EnvNet-v2 | separate heads for curated and noisy, sharpened soft pseudo-labels | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440) |
| 5 | Janek Ebbers | 0.75521 | CRNN | superposition mixup, frequency warping, masking, SWA | [repo + paper](https://github.com/fgnt/upb_audio_tagging_2019) |
| 6 | Miguel Pinto | 0.75421 | fastai xresnets | flips as new labels (320 in total), loss only on unsolved samples | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96680) |
| 7 | [kaggler-ja] Shirogane | 0.75302 | InceptionV3 + custom CNN | sox-augmented copies, Strength Adaptive Crop, noisy warm-up | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97812) |
| 8 | Eric Bouteillon | 0.75190 | simple CNN + VGG16 | four-stage warm-up pipeline, SpecMix | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382) |
| 9 | 4 people | 0.74835 | small fast CNNs | 64 mels at 4 s, curated + 5k best noisy | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409) |
| 10 | [ods.ai] Beyer Dynamic 770 Pro | 0.74399 | not published | no writeup | no writeup |
| 11 | Kuaiyu | 0.74140 | InceptionV3 + cnn-8 | weighted loss on noisy labels, geometric blend | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344) |

Ranks 1, 8 and 9 started from mhiro2's public simple-CNN kernel, and ranks 1, 6, 8 and 9 from daisukelab's public preprocessing notebook. The leaderboard was decided by what teams did on top of a shared baseline, which makes it an unusually clean experiment in label handling.

## 5. The winning solution: Ruslan Baikulov

### The intuition: trust is a dial, not a switch

A careful editor handed a stack of tip-offs neither believes nor discards them all: they trust the ones that match what they know, check the suspicious ones by hand, and mark the rest "unconfirmed". Baikulov's pipeline does the same with three label sources: curated clips (believed, the worst re-checked by ear), noisy clips earlier models scored well on (believed), and the remaining noisy clips (barely used, and only with a softened loss).

### The mechanism, slot by slot

**Front end.** Log-mel spectrograms (44.1 kHz, 128 mel bands, hop 690, FFT 2,560) following daisukelab's preprocessing, plus two channels holding the first and second time derivatives (librosa deltas divided by 100), so the network sees loudness, its rate of change and its acceleration. Crops are 256 frames, about 4 seconds; short clips are padded by repetition or with the minimum value.

**Backbone and head.** mhiro2's public CNN, which "after numerous experiments ... was modified with attention, skip connections, and auxiliary classifiers" (AuxSkipAttention in the README). Its exact depth lives only in an architecture image. No pretrained weights.

**Labels: the slot that won.** Four moves, each stated in the writeup:

1. "Hand relabeling of the curated dataset samples with a low score": curated clips that earlier models scored badly were listened to and corrected by hand (the author confirmed this touched training data only).
2. "Training with BCE on noisy samples with a high lwlrap score by previous models": noisy clips whose given labels previous models already agreed with are treated as trustworthy.
3. "BCE on curated, Lsoft [3] with beta 0.7 on noisy data": the rest of the noisy set gets a softened loss.
4. "Use different probabilities for sampling curated and noisy data." The released training script makes the dial concrete.

![Rank 1: the batch mix from the released training script, and Lsoft bending two noisy labels toward the model's prediction](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-5.webp)

The left panel shows the batch mix in the released `train_folds.py`: 57% curated, 42% "corrected" noisy (clips listed in a corrections file, carrying the corrected labels), and 1% raw noisy. The 80 raw hours that tempted everyone made up one sample in a hundred. The right panel shows **Lsoft**, a bootstrapping loss from Fonseca et al.: before binary cross-entropy, the target moves part of the way toward the model's own prediction,

$$
t_{\text{soft}} = \beta\, y + (1 - \beta)\, \hat{p}, \qquad \beta = 0.7,
$$

where $y$ is the given label (0 or 1), $\hat{p}$ the model's current sigmoid output (no gradient flows through it), and $\beta$ how much the given label is believed. A *bark* tag the model cannot hear (prediction 0.20) becomes a target of 0.76; an untagged class it hears loudly (0.90) becomes 0.27. An illustrative toy mirroring the repo's `l_soft`:

```python
import numpy as np

def bce(p, t, eps=1e-7):
    """Binary cross-entropy for one clip, averaged over its labels."""
    p = np.clip(p, eps, 1 - eps)
    return float(np.mean(-(t * np.log(p) + (1 - t) * np.log(1 - p))))

def lsoft_target(label, pred, beta=0.7):
    """Bootstrapped target: trust the given label beta, the model 1 - beta.
    In training the prediction is detached (no gradient flows through it)."""
    return beta * label + (1 - beta) * pred

# One noisy clip, two of its 80 labels (illustrative values):
# "bark" is in the metadata tags, but the model hears no bark;
# "speech" is not tagged, but the model hears plenty of it.
label = np.array([1.0, 0.0])      # [bark, speech] as given
pred  = np.array([0.20, 0.90])    # model's sigmoid outputs

target = lsoft_target(label, pred)
print("Lsoft target :", np.round(target, 2))
print(f"BCE vs given labels  : {bce(pred, label):.3f}")
print(f"BCE vs Lsoft targets : {bce(pred, target):.3f}")
```

```console
Lsoft target : [0.76 0.27]
BCE vs given labels  : 1.956
BCE vs Lsoft targets : 1.493
```

The loss on this disputed clip drops by about a quarter: a wrong label still pulls, just less hard.

**Augmentation.** SpecAugment (two masks, up to 15% of frequency and 20% of time, half the time), random resized crop at probability 0.33 ("helps a lot, but I can't explain why"), and two **mixers** applied to 80% of samples.

![Two ways to mix clips: the add mixer overlays two spectrograms with a weight, the SigmoidConcat mixer splices them in time with a soft seam and keeps both labels at 1](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-6.webp)

The **add mixer** is ordinary mixup: overlay clip Y on X with weight alpha drawn uniformly from 0 to 0.5, and mix labels by the same weight. The **SigmoidConcat mixer** is Baikulov's own: the crop starts as one clip and ends as another with an S-shaped crossfade, and the label is the **union** of both, clipped at 1. Each sound is at full strength somewhere in the crop, so each label is fully true, which matches test clips where sounds take turns.

**Inference.** "The geometric mean of 7 first-level models and 3 second-level models", the second level being MLP stackers, the seven CNNs "chosen by enumeration of combinations of training experiments to finding the highest CV score". Training: mixed precision, batch 128, a 12 GB fp16 GPU such as a 2080 Ti, Adam at 0.0009, reduce-on-plateau.

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Started from mhiro2's public CNN; "after numerous experiments" added attention, skip connections and auxiliary classifiers | not stated (lab journal not public in the post) |
| Hypothesis | Curated clips that earlier models score badly on are probably mislabelled | not stated |
| Experiment | Listen to the low-scoring curated clips and relabel them by hand; reuse noisy clips that earlier models scored highly, with plain BCE | not stated |
| Experiment | BCE on curated, Lsoft with beta 0.7 on the remaining noisy clips; sample sources with different probabilities (57 / 42 / 1 in the released script) | not stated |
| Experiment | SpecAugment, mixup ("was found to be beneficial"), random resized crop ("helps a lot") | qualitative only |
| Decision | 7 first-level CNNs chosen by brute-force search over combinations for best CV, 3 MLP stackers, geometric mean | final private 0.75980 |

The honest gap: neither post nor README gives CV or leaderboard deltas (they live in an unread lab-journal spreadsheet). We know what won, not how much each piece contributed.

## 6. Second place: the art of ensemble

### The idea: time and pitch are not the same kind of axis

Shift a photo of a cat and it is still a cat. Shift a spectrogram right and the same sound happens later (harmless); shift it up and it becomes a different sound. The team (SeuTao, qrfaction, Gary, viper mdl): "the two axes of the log mel feature have different physical meanings, so the max pooling and average pooling in the model are replaced by one axis using max pooling and the other axis using average pooling."

![Pool each axis by its meaning: max over time keeps a short door slam at full strength, average over mel bands smooths across pitch](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-7.webp)

A door slam lasts a fraction of a second. Average over the time axis of a 5-second crop and the slam is diluted into silence; take the **maximum** over time and the loudest moment survives. Over pitch, averaging summarises spectral shape. The global head is "pixelshuffle + max pooling in time axes + ave pooling in mel axes"; which axis got max was settled by experiment.

### The mechanism

- **Front end inside the network.** A kapre `Melspectrogram` layer (FFT 1,024, 64 mels, decibels, frozen filterbank) let the team "search the hyperparameter of log mel end2end". Silence trimmed, random 5-second window.
- **Backbone.** "Our main model is a 9-layer CNN", some variants with squeeze-and-excitation blocks.
- **Global features.** The clip split into 128 steps with 12 statistics each (mean, std, range, nine percentiles), plus clip length: "local cv +0.005".
- **Labels.** Label smoothing, and "train a model only on train_noisy as pretrained model" before curated training.
- **Augmentation.** Mixup: "local cv +0.002, lb +0.008". Gary: "SpecAugment didn't work for us."
- **Stacker.** It "uses localconnect1D to learn the ensemble weights of each class, then use fully connect to learn about label correlation": each class learns its own blend of base models, then an identity-initialised dense layer lets co-occurring classes (applause, cheering) nudge each other. Single model CV 0.89763, ensemble 0.9108. One Tesla P100.

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Time and mel axes have different physical meanings | "Our local cv gain a lot from it, but the exact number is forgotten" |
| Experiment | Global clip statistics (128 x 12) as an extra input | local CV +0.005 |
| Experiment | Mixup; SpecAugment | mixup CV +0.002, LB +0.008; SpecAugment "didn't work for us" |
| Decision | Pretrain on noisy only, then curated; per-class neural stacker | ensemble CV 0.9108 vs single 0.89763; private 0.75913 |

Where 2nd disagreed with 1st: SpecAugment helped Baikulov, not them; they used noisy clips for pretraining rather than as filtered training data; their stacker learned per-class weights.

## 7. Third place: Dmytro Danevskyi

### The idea: optimise what the metric measures

Danevskyi started from the observation in our toy: "the metric (lwlrap) is not a pure classification metric. Contrary to accuracy or f-score, it is based on ranks." Binary cross-entropy asks each output to hit 0 or 1 on its own; the metric only asks true labels to outrank false ones. So he switched to **LSEP** (*log-sum-exp pairwise*, Li et al. 2017), "a soft version of pairwise rank loss":

$$
L_{\text{LSEP}} = \log\Big(1 + \sum_{v \notin Y} \sum_{u \in Y} e^{\,f_v - f_u}\Big),
$$

where $Y$ is the clip's set of true labels and $f_u$, $f_v$ the scores of a present and an absent label. Every pair where an absent label scores near or above a present one adds loss; correctly ordered pairs add almost nothing. "When I switched to LSEP from BCE, I immediately got approximately 0.015 of improvement, and, as a nice bonus, my models started to converge much faster."

![Rank 3: a frequency-position channel stacked under the spectrogram, and OR-mixup that keeps both labels at 1](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-8.webp)

### Two more tricks that respect what a spectrogram is

**A frequency channel.** A convolution filter does not know where on the image it is, which throws away pitch. "Spectrograms are not images, Y-axis corresponds to signal frequency ... I used a linear frequency map going from -1 to 1 and concatenated it to input spectrogram as a second channel." Reported: "no less than 0.005 in terms of local CV score."

**OR-mixup and audio effects.** "I used OR rule for mixing labels ... because a mix of two sounds still allows you to hear both"; standard weighted targets made "results got worse". Reverb, pitch, tempo and overdrive were tuned "by carefully listening". Together: "about 0.05 or so". Augmentation switched off for the last 10% of epochs.

### The noisy set, grown in rounds

<figure class="blog-anim">
<svg viewBox="0 0 800 430" role="img" aria-label="Rank 3 iterative pseudo-labelling: noisy clips whose given labels agree best with the model join the curated set in batches of best 1k up to best 5k, then the remaining noisy clips get their labels replaced by model predictions" style="width:100%;height:auto;max-width:820px">
<style>
.f1-box{fill:var(--surface,#f3f4f6);stroke:var(--text-primary,#1f2937);stroke-width:2}
.f1-cloud{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5;stroke-dasharray:6 5}
.f1-t{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.f1-s{font:400 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.f1-st{font:600 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle;opacity:0}
.f1-d{fill:var(--text-secondary,#6b7280)}
@keyframes f1-m0{0%,8.6%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}14.3%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m0{animation:f1-m0 14s ease-in-out infinite}
@keyframes f1-m1{0%,20%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}25.7%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m1{animation:f1-m1 14s ease-in-out infinite}
@keyframes f1-m2{0%,31.4%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}37.1%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m2{animation:f1-m2 14s ease-in-out infinite}
@keyframes f1-m3{0%,42.9%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}48.6%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m3{animation:f1-m3 14s ease-in-out infinite}
@keyframes f1-m4{0%,54.3%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}60%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m4{animation:f1-m4 14s ease-in-out infinite}
@keyframes f1-rest{0%,64.3%{fill:var(--text-secondary,#6b7280)}70%,94%{fill:#1c7ed6}100%{fill:var(--text-secondary,#6b7280)}}
.f1-rest{animation:f1-rest 14s ease-in-out infinite}
@keyframes f1-s0{0%,7.1%{opacity:1}8.6%,100%{opacity:0}}
.f1-s0{animation:f1-s0 14s ease-in-out infinite}
@keyframes f1-s1{0%,8.6%{opacity:0}10%,18.6%{opacity:1}20%,100%{opacity:0}}
.f1-s1{animation:f1-s1 14s ease-in-out infinite}
@keyframes f1-s2{0%,20%{opacity:0}21.4%,30%{opacity:1}31.4%,100%{opacity:0}}
.f1-s2{animation:f1-s2 14s ease-in-out infinite}
@keyframes f1-s3{0%,31.4%{opacity:0}32.9%,41.4%{opacity:1}42.9%,100%{opacity:0}}
.f1-s3{animation:f1-s3 14s ease-in-out infinite}
@keyframes f1-s4{0%,42.9%{opacity:0}44.3%,52.9%{opacity:1}54.3%,100%{opacity:0}}
.f1-s4{animation:f1-s4 14s ease-in-out infinite}
@keyframes f1-s5{0%,54.3%{opacity:0}55.7%,64.3%{opacity:1}65.7%,100%{opacity:0}}
.f1-s5{animation:f1-s5 14s ease-in-out infinite}
@keyframes f1-s6{0%,64.3%{opacity:0}65.7%,92.9%{opacity:1}94.3%,100%{opacity:0}}
.f1-s6{animation:f1-s6 14s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.f1-rest,.f1-m0,.f1-m1,.f1-m2,.f1-m3,.f1-m4,.f1-s0,.f1-s1,.f1-s2,.f1-s3,.f1-s4,.f1-s5,.f1-s6{animation-delay:-12s;animation-play-state:paused}}
</style>
<text class="f1-t" x="30" y="40">curated set (trusted labels)</text>
<rect class="f1-box" x="30" y="60" width="270" height="300" rx="12"/>
<text class="f1-s" x="50" y="100">4,970 hand-labelled clips</text>
<text class="f1-s" x="63" y="345">1k</text>
<text class="f1-s" x="108" y="345">2k</text>
<text class="f1-s" x="153" y="345">3k</text>
<text class="f1-s" x="198" y="345">4k</text>
<text class="f1-s" x="243" y="345">5k</text>
<text class="f1-t" x="430" y="40">noisy clips (given labels)</text>
<rect class="f1-cloud" x="420" y="90" width="360" height="285" rx="40"/>
<circle class="f1-d f1-m1" cx="452" cy="128" r="11" style="--dx:-332px;--dy:62px"/>
<circle class="f1-d f1-m2" cx="505" cy="112" r="11" style="--dx:-340px;--dy:128px"/>
<circle class="f1-d f1-m3" cx="560" cy="134" r="11" style="--dx:-350px;--dy:156px"/>
<circle class="f1-d f1-rest" cx="618" cy="116" r="11"/>
<circle class="f1-d f1-rest" cx="676" cy="138" r="11"/>
<circle class="f1-d f1-rest" cx="732" cy="120" r="11"/>
<circle class="f1-d f1-m0" cx="470" cy="180" r="11" style="--dx:-395px;--dy:60px"/>
<circle class="f1-d f1-m2" cx="528" cy="168" r="11" style="--dx:-363px;--dy:22px"/>
<circle class="f1-d f1-m4" cx="590" cy="186" r="11" style="--dx:-335px;--dy:4px"/>
<circle class="f1-d f1-rest" cx="650" cy="172" r="11"/>
<circle class="f1-d f1-rest" cx="708" cy="190" r="11"/>
<circle class="f1-d f1-rest" cx="752" cy="166" r="11"/>
<circle class="f1-d f1-m0" cx="448" cy="236" r="11" style="--dx:-373px;--dy:-46px"/>
<circle class="f1-d f1-m1" cx="506" cy="224" r="11" style="--dx:-386px;--dy:16px"/>
<circle class="f1-d f1-m3" cx="566" cy="244" r="11" style="--dx:-356px;--dy:-54px"/>
<circle class="f1-d f1-m4" cx="628" cy="228" r="11" style="--dx:-373px;--dy:62px"/>
<circle class="f1-d f1-rest" cx="690" cy="246" r="11"/>
<circle class="f1-d f1-rest" cx="744" cy="222" r="11"/>
<circle class="f1-d f1-m0" cx="478" cy="292" r="11" style="--dx:-403px;--dy:-2px"/>
<circle class="f1-d f1-m1" cx="540" cy="280" r="11" style="--dx:-420px;--dy:10px"/>
<circle class="f1-d f1-m3" cx="600" cy="300" r="11" style="--dx:-390px;--dy:-60px"/>
<circle class="f1-d f1-rest" cx="662" cy="286" r="11"/>
<circle class="f1-d f1-rest" cx="722" cy="304" r="11"/>
<circle class="f1-d f1-rest" cx="512" cy="336" r="11"/>
<circle class="f1-d f1-m2" cx="640" cy="338" r="11" style="--dx:-475px;--dy:-48px"/>
<circle class="f1-d f1-m4" cx="700" cy="350" r="11" style="--dx:-445px;--dy:-110px"/>
<text class="f1-st f1-s0" x="400" y="405">model trained on curated scores every noisy clip</text>
<text class="f1-st f1-s1" x="400" y="405">best 1k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s2" x="400" y="405">best 2k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s3" x="400" y="405">best 3k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s4" x="400" y="405">best 4k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s5" x="400" y="405">best 5k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s6" x="400" y="405">the rest: labels replaced by model prediction (blue)</text>
<text class="f1-s" x="780" y="425" text-anchor="end">dots illustrative, not to scale</text>
</svg>
<figcaption>3rd place grew the trusted set 1k clips at a time, then stopped believing the rest of the noisy labels at all and replaced them with the model's own predictions.</figcaption>
</figure>

The clearest pseudo-labelling story in the competition: train on curated clips, predict the noisy set, add the 1,000 noisy clips whose predicted and given labels agree best (with their original labels), retrain, take the best 2,000, and so on "until I reached 5k best noisy samples". Then "discard the labels of the remaining noisy samples and simply used model prediction as actual labels." Contrastive predictive coding pretraining "never managed to get good results".

**Architecture and speed.** 2D CNNs on mel spectrograms (FFT 2,048, hop 1,024, 128 mels per the README flag) and 1D CNNs on raw STFT frames of 256 samples ("only 5 ms per frame or so"), both "10-12 convolutional layers (or 5-6 resnet blocks) with a small number of filters". Global max pooling after every block, concatenated into a 2-layer classifier, so early and late features both vote. GPU feature extraction plus length bucketing let any 5-fold model "predict the first stage test set in only 1 minute". No TTA; final = average of 11 models. Public LB trajectory: 1D CNN 0.65, 2D about 0.70, better 2D 0.72, retrained 1D 0.705, blend 0.73.

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | lwlrap is rank-based, not a classification metric | (motivates the next row) |
| Experiment | LSEP pairwise rank loss instead of BCE | about +0.015, faster convergence |
| Hypothesis | Convolutions need to know which frequency they are looking at | (motivates the next row) |
| Experiment | Linear -1 to 1 frequency map as a second input channel | local CV at least +0.005 |
| Experiment | OR-mixup plus listened-to audio effects; weighted mixup tried | together about +0.05; weighted mixup worse |
| Decision | Grow trusted noisy set 1k to 5k, relabel the rest by model; average 11 1D/2D, RNN/no-RNN models | private 0.75892 |

Where 3rd disagreed with 1st: Baikulov softened noisy labels with Lsoft; Danevskyi replaced them with model predictions once the trusted set stopped growing, and used OR labels in every mix.

## 8. Ranks 4 to 9, and 11

### 4th: [kaggler-ja/AIMS] OUmed (OsciiArt, Jsato)

**What.** Two very different encoders, a ResNet34 on log-mel and an EnvNet-v2 on the raw waveform, each with **two output heads**: one trained on curated clips, one on noisy clips.

![Rank 4: one shared encoder, a curated head and a noisy head, with the noisy head dropped at test time](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-9.webp)

**Why it worked here.** "The curated data and noisy data are labeled in a different manner, therefore treating them as the same one makes the model performance worse." Two heads let noisy labels shape the shared features without dictating the curated answer, and only the curated head is read at test time. A third answer to "which noisy labels do I trust?": all of them, in quarantine.

**How.** Log-mel with 128 bands and hop 347 (about 127 frames per second), converted to decibels after augmentation. Each head is FC(1024), FC(1024), FC(80) with dropout, loss weight 1:1. Best crops: 4 s for log-mel, 4.54 s (200,000 samples) for waveform. Augmentation: slicing, mixup, frequency masking, gain. Cyclic cosine annealing with snapshot ensembles. Then **soft pseudo-labels** on the noisy set, "sharpened by sharpening function proposed by MixMatch" at temperature 2. Full-length inference beat sliding windows because "important components for classification is concentrated on the beginning part"; zero-padding TTA helped. All training ran on Kaggle kernels.

**What it bought.** Multitask heads: "CV lwlrap improved from 0.829 to 0.849 and score on the public LB increased + 0.021." Soft pseudo-labels: CV 0.849 to 0.870 but public only +0.001, which the team flagged as a possible "indirect label leak" in CV. Six-model ensemble: CV 0.896, "public 0.752 (3rd)", private 0.75787.

### 5th: Janek Ebbers

**What.** A **CRNN** (a CNN followed by a recurrent layer): five 2D convolution blocks, three 1D convolutions, two 256-unit GRUs, the last GRU output fed to the classifier, on whole variable-length clips.

![Rank 5 ablations: augmentation climbs from 0.611 to 0.721, while label-handling variants stay within 0.687 to 0.724](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-10.webp)

**Why it worked here.** Ebbers's DCASE workshop paper is the best-controlled ablation of the competition, and its verdict is blunt: "particular consideration of the label noise did not prove effective in our case." Augmentation, matched to audio, did the work.

**How.** 40 ms frames, 20 ms hop, 128 log-mel bands (50 Hz to 16 kHz). **Mixup by superposition**: with probability 2/3, add a second waveform at a random gain and take the union of labels. **Frequency warping** instead of time warping: stretch or squeeze the pitch axis above a random cutoff. Frequency masks up to 16 bands, time masks up to 70 frames. The curated set repeated 3, 5 or 7 times per epoch to set the noisy share. Adam 3e-4, 200k iterations, stochastic weight averaging over the last 50k. The submission relabelled noisy excerpts with a 15-model ensemble and per-class thresholds.

**What it bought** (single model, private test, after the deadline): no augmentation 0.611, + mixup 0.665, + frequency warping 0.701, + masking 0.721, so +0.110 from augmentation. Label handling: curated only 0.687, provided labels 0.721, relabelled 0.722, multitask 0.724, a spread of 0.003. Best submitted ensemble 0.755. A later 27-model ensemble reached 0.765, "outperforming the winner", but post-competition and never on the official leaderboard.

### 6th: Miguel Pinto

**What.** fastai xresnets (18 and 34 with simple self-attention, plain 34, 50) on mel-spectrogram images, plus the competition's most unusual label trick.

![Rank 6: a bark spectrogram and its three flipped copies, each with its own label, 80 classes times 4 versions equals 320 outputs](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-11.webp)

**Why it worked here.** A flipped photo of a dog is a dog; a bark played backwards is a sound no dog makes. Pinto kept flips but stopped lying about them: "Horizontal and Vertical Flip as new labels (total 320 labels)". 320 is 80 times 4, so (our reading) each class gets an output per flip state and only the 80 originals are read at test time.

**How.** Random 128 x 128 crops rescaled to 256 x 256 (which beat 128 x 256), mixup with a uniform weight ("combining clips seems more natural than combining regular pictures"). A curriculum: "Compute loss only for samples with F2 score (with a threshold of 0.2) less than 1", so solved clips stop contributing. About 3,500 "good noisy samples" used like curated data (rule not stated). Inference: max per class over 128-pixel slices.

**What it bought.** A 2-model average (private 0.74620) and a 6-model average of focal and BCE variants (private 0.75421), both public 0.742. Post-competition reruns put focal loss slightly ahead of BCE. On flip labels: "I'm not sure how much it did improve."

### 7th: [kaggler-ja] Shirogane (Hidehisa Arai, uratatsu, kaerururu)

**What.** InceptionV3 (3-channel and 1-channel) and a custom CNN, trained on eight versions of every curated clip, with crops placed where the sound is.

![Rank 7: a 15-second spectrogram with its loudness curve, a random crop landing on silence and a strength-adaptive crop landing on the loud part](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-12.webp)

**Why it worked here.** A random crop of a 15-second clip can land on silence and still carry the label. **Strength Adaptive Crop** prefers loud places: "crop the place where the total of db is high preferentially." The team also found "the score drops about 0.03~0.04 when learning only the last few seconds."

**How.** Seven offline sox copies per curated clip (fade, pitch, reverb, treble and bass, equalize), "4970 * 8 samples", each kept in its original's fold. Mixup, coarse dropout and flips in the batch. Pretrain on noisy ("warm-up"), fine-tune on curated.

**What it bought.** Strength Adaptive Crop: "CV 0.01 up; LB 0.004~0.005 up". Noisy warm-up: "LB : about 0.01 up". Private singles: Inception 3ch 0.73865, Inception 1ch 0.73917, custom CNN 0.73103; their mean 0.75302.

### 8th: Eric Bouteillon

**What.** A four-stage **warm-up pipeline** and **SpecMix**, on two architectures (mhiro2's 8-layer CNN and VGG16 with batch norm), 10 folds each.

![Rank 8 warm-up pipeline: curated CV jumps at stage 2 and peaks at stage 3, noisy CV falls then partly recovers](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-13.webp)

**Why it worked here.** Each stage uses the previous model to decide which noisy clips to believe. Stage 1: noisy only. Stage 2: curated, initialised from stage 1. Stage 3: adds noisy clips whose geometric mean of stage-1 and stage-2 lwlrap is at least 0.5 (at most 5 per fold and label). Stage 4: only noisy clips stage 3 gets perfectly. Stage 1 is good on noisy clips (0.65057) and poor on curated (0.41096); stage 2 flips that (0.86222 curated); stage 3 peaks on curated (0.87930).

**How.** 128 mel bands, 128 x 128 x 3 inputs. **SpecMix** replaces a random frequency band and time span with the same regions from another clip, mixing targets by pixel share; mixup runs first, so "up to four samples are involved". Overlapping-window inference within the budget from section 2.

**What it bought.** Public LB 0.723, 0.724, 0.724 for stages 2 to 4, and 0.733 for their ensemble; with VGG16 added, public 0.738 (12th on the public board), private 0.75190. Mixup before SpecMix and zoom-and-crop each added +0.001.

### 9th: 4 people (Iafoss, Khoi Nguyen, Theo Viel, Hans Yang)

**What.** "Use of small and fast models with optimized architecture" and "Use of 64 mels instead of 128 (sometimes less gives more) with 4s duration." mhiro2's simple CNN (0.855 CV) was extended with dense connections inside each block and concatenated pooling (M1, 0.868), and a 5-block version with pyramidal pooling (M3, 0.872).

![How much noisy data to trust: 4 people's CV peaks with curated plus the 5k best noisy clips; Kuaiyu's down-weighted loss beats bootstrapping, masking and MixMatch](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-14.webp)

**Why it worked here.** Without pretraining, a big ImageNet architecture is just many parameters to fit from 10 hours of clean audio: their DenseNet121 reached public 0.717 as a four-model ensemble. The left panel above is the competition's most useful noisy-data experiment: curated only 0.858, full noisy pretraining 0.866, curated + 15k best noisy 0.865, curated + **5k** best noisy 0.872, with "most confident labels ... identified based on a model trained on curated data". Less, better-chosen noisy data won.

**How.** Inputs 64 x 256 x 1. Mixup everywhere (alpha 1.0 pretraining, 0.4 fine-tuning, because "sounds are transparent"), SpecAugment with two masks per axis, one-cycle pretraining then curated fine-tuning, 8-way TTA, 15-model ensemble.

**What it bought.** MixUp "0.01-0.015 CV boost", SpecAugment "about 0.005"; 32 mels dropped CV to 0.856. Ensemble public 0.739; their released single 5-fold model scored private 0.72171.

### 11th (taking rank 10's place): Kuaiyu

Rank 10, [ods.ai] Beyer Dynamic 770 Pro (KazAnova, Alexander Ponomarchuk, ZFTurbo, YuryBolkonsky), published no writeup we could find, so the next writeup by rank takes this slot. Kuaiyu's post title says "13th place [public LB]"; the final private rank is 11.

**What.** Two models blended by geometric mean: InceptionV3 trained on curated clips only, and a small "cnn-8" (four blocks of two 3x3 convolutions, 64 to 512 channels) trained on curated plus noisy clips with a **weighted loss**.

**Why it worked here.** The right panel of the figure above is their DCASE table for the same cnn-8: BCE 0.669 public, bootstrapping 0.658, batch-wise loss masking 0.666, MixMatch 0.602, and a weighted cross-entropy that down-weights noisy labels (0.7) **0.678**. The simplest noise-aware loss won.

**How.** Silence removal, 128 mel bands with the hop scaled so every clip makes 128 frames, 128 x 128 x 3 input (PCEN tried, no gain). Mixup with Beta(1, 1); random resized crop, which "cannot be explained". 5-fold averaging and TTA.

**What it bought.** InceptionV3 curated: 5-fold 0.713; cnn-8: 0.678; geometric blend 0.734 within the kernel limit, about 0.002 above arithmetic. Mixup "about 0.01"; SpecAugment "no increase".

## 9. Every other writeup

Ten more teams published methods, grouped here by approach.


**Second-stage models over window predictions.** VFA (13th) slid a DenseNet121 along each clip in 224-frame windows (about 5 seconds, step 21) and fed the sequence of per-window class probabilities to an RNN and to RAkEL-d with ExtraTrees, averaging the two ("it was the best to just feeding the temporal probability"). Noisy targets became "pseudo labels with original noisy labels by 0.75:0.25", searched over 1.0 to 0.7; training used cyclic LR, SWA and snapshots; ICT "did not work". Robert Bracco (210th by the API, 627th by his title) built the same shape: a from-scratch ResNet18 on 1-second overlapping windows, then a second model reading the 80 x N image of stacked window predictions, which won on holdout accuracy (71% vs 67%) but lost on the leaderboard (0.531 vs 0.54). His label cleaning kept windows whose prediction matched the label, at first without grouping by source clip, an admitted leak behind a local 0.90.

**Teacher and student on one backbone.** 3x6min (20th) put two heads on the CVSSP baseline CNN: a **teacher** head trained only on curated clips, and a **student** head trained on curated clips plus noisy clips relabelled by the teacher at threshold 0.5. Both use focal loss plus a multilabel ArcFace margin (s = 30, m = 0.5) to make that threshold "less sensitive". Time reversal becomes 80 extra classes, and prediction averages the original class on the clip with the reversed class on the reversed clip, Pinto's instinct again. Public 0.712 single, 0.730 ensembled. The rank-19 author (Kaggle user ryanzhang) scored windows by a "signal-noise ratio" (top-k activations over all activations), built two pseudo-label sets from the best windows and trained them in lockstep with the curated set, for 0.723 public. They also built a hand-picked tuning set "that sounds most similar to the public test set", got a 0.76 model, and did not submit it: "It is kind of cheating."

**Choosing which noisy clips to keep.** Dombra Power (21st) replaced the log with a 0.125 power, chose the hop per clip from its length (16 to 1,024), and added "well predicted by current model noisy files" in batches of 1,500 to 10,000, favouring rarely predicted classes, with class-weighted BCE and mixup at Beta(0.2, 0.2); selection and mixup "boost all of our models" (no numbers). Audio4Fun (78th by the API, 96th by title) clustered noisy clips on seven Essentia features and validated them with a curated-only VGG16, "around 0.02 score boost", with careful public-LB ablations: 2-second clips +0.01 over 1 s, 180 mels +0.02 over 128, dropout 0.2 to 0.5 +0.031, 10 folds +0.004 over 5. They admit a feature-window bug may have made the clustering "more like random pick of noisy data". daisukelab (38th), whose public preprocessing notebook fed half the leaderboard, released code with **soft relabelling by label co-occurrence** (it "behaves like when mixup is applied"), a curated-to-noisy "MixMatch like Mixup", full noisy pretraining (smaller subsets were worse "with at least 3 attempts"), TTA 10 and per-class model weights.

**Curated only, many models.** Ilya (18th) ignored the noisy set: four augmented spectrograms per clip (shift, noise), a 10-layer skip-connection CNN, and "a blend of 24 models (trained on different random subsets) with TTA30", finishing 0.0225 behind the winner without touching 80 hours of data. Maxwell is observing... (28th) trained MobileNetV2, ResNet50 and DenseNet121 on curated clips, each with and without 200 cluster-distance features built from 25 statistics per mel band; the features "pushed my score about 0.5 ~ 1% in each model" (MobileNetV2 OOF 0.82940 to 0.84519), and an OOF-fit geometric blend scored private 0.72820. They checked that BCE tracked lwlrap before validating on it.

**First-competition notes.** 03:00 AM (107th by the API, 155th by title) used vanilla PyTorch with k-fold averaging and reports that "Octave convolution doesn't seem to work well on spectrograms", that a simple mean of folds left performance on the table, and that input transformations mattered more than architecture search.

![Technique matrix: ten teams with writeups by rank against nine techniques, with N of 10 counts per row](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-15.webp)

**Mixup of some kind: 10 of 10.** Masking: 6 of 10. On the noisy set the teams split: pretrain on it (4 of 10), keep only trusted clips (5 of 10, plus Pinto's subset with an unstated rule), relabel it with a model (3 of 10), or give it its own loss or head (3 of 10). No noisy-set technique is shared by more than half. The consensus was augmentation; the competition was decided on labels.

## 10. What did not work

| Idea | Who reported it failing | What they said |
|---|---|---|
| SpecAugment | 2nd (Gary), 11th (Kuaiyu) | "didn't work for us"; "no increase" |
| Weighted-target mixup | 3rd | "my results got worse" (OR labels used instead) |
| Contrastive predictive coding | 3rd | "never managed to get good results from it" |
| Resizing, warping, time masking, white noise | 4th | "don't work"; resizing "sometimes makes a female voice like a male voice" |
| Online pseudo-labels, Mean Teacher, MixMatch | 4th, 11th, 13th (ICT) | "all of them are not successful"; MixMatch 0.602 vs 0.669 BCE |
| Explicit label-noise handling in ensembles | 5th | "particular consideration of the label noise did not prove effective in our case" |
| Random resized crop in the last stage | 7th | "lwlrap goes up without random resized crop" |
| Big ImageNet-style nets from scratch | 9th, 11th | DenseNet121 0.836 CV; AlexNet and VGG "all with low local lwlrap" |
| Time stretching, horizontal flip as augmentation | 9th | "lower model performance"; "decreased CV" |
| Second-stage model over window predictions | 210th | 0.531 LB vs 0.54 for a plain mean |

Two patterns stand out. Augmentations that change what a sound *is* (pitch-warping resize, time stretch, flips kept under the same label) mostly hurt, with one unexplained exception: 1st and 11th both found random resized crop helped. Augmentations that change only what *else* is in the clip (mixup, masking, reverb) helped. And semi-supervised methods imported from images (MixMatch, Mean Teacher, ICT) failed for everyone who tried them, while slow, offline label selection worked.

## 11. Lessons that transfer

1. **Validate on the domain you are tested on.** The top writeups that describe validation all scored on curated clips; that is how 9th could see 5k noisy clips beat 15k.
2. **Trust in noisy labels is a dial; measure where to set it.** 1st sampled raw noisy clips 1% of the time, 3rd grew a trusted set 1k at a time, 8th gated by per-clip lwlrap, 4th quarantined noisy labels in their own head.
3. **Make loss and augmentation agree with the metric and the physics.** LSEP for a rank metric (+0.015), a frequency channel because height means pitch (+0.005), union labels because mixed sounds are both audible.
4. **Small models win when pretraining is banned.** 9th and 11th watched DenseNet-class models lose to small CNNs; 3rd took bronze with 10 to 12 layers.
5. **Budget the private re-run, not the public one.** A 3x larger hidden test set under a one-hour GPU cap shaped 8th's runtime plan and 3rd's length bucketing.

**If you enter a competition like this:**

- Listen to 50 clips from each training source before training anything.
- Build a curated-only CV first and log every noisy-data experiment against it.
- Start with mixup (try union labels) and light masking; add audio effects by ear.
- Try a frequency channel and max-over-time pooling before a bigger backbone.
- Grow a trusted noisy subset by agreement with a curated-trained model; compare 1k, 5k and all.
- Time inference on the public test and multiply by the private-to-public size ratio.

## References

### Competition

- [Freesound Audio Tagging 2019, competition overview](https://www.kaggle.com/competitions/freesound-audio-tagging-2019)
- [Kaggle staff: stage-2 re-run and dataset-versioning bug (topic 98017)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/98017)
- [Index of solutions (topic 97834)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97834)
- [DCASE 2019 Task 2 results page](https://dcase.community/challenge2019/task-audio-tagging-results)
- [Fonseca et al., "Audio tagging with noisy labels and minimal supervision" (DCASE 2019 Workshop, arXiv 1906.02975)](https://arxiv.org/abs/1906.02975)

### Writeups by rank

- 1st, Ruslan Baikulov: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924)
- 2nd, the art of ensemble: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815)
- 3rd, Dmytro Danevskyi: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97926)
- 4th, [kaggler-ja/AIMS] OUmed: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440), [DCASE technical report (Akiyama)](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Akiyama_94_t2.pdf)
- 5th, Janek Ebbers: [DCASE 2019 workshop paper](https://dcase.community/documents/workshop2019/proceedings/DCASE2019Workshop_Ebbers_54.pdf)
- 6th, Miguel Pinto: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96680)
- 7th, [kaggler-ja] Shirogane: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97812), [solution kernel](https://www.kaggle.com/hidehisaarai1213/freesound-7th-place-solution)
- 8th, Eric Bouteillon: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382), [follow-up post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96446), [DCASE technical report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Bouteillon_27_t2.pdf)
- 9th, 4 people: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409), [follow-up post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97736), [modeling kernel](https://www.kaggle.com/theoviel/9th-place-modeling-kernel)
- 10th, [ods.ai] Beyer Dynamic 770 Pro: no writeup found
- 11th, Kuaiyu: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344), [DCASE technical report (Liu)](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Liu_38_t2.pdf)
- 13th, VFA: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95429)
- 18th, [ods.ai] Ilya: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97756), [video post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/105826)
- 19th, ryanzhang: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95785)
- 20th, 3x6min: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97829), [DCASE technical report (Zhang)](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Zhang_87_t2.pdf)
- 21st, [dsmlkz] Dombra Power: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95347)
- 28th, Maxwell is observing...: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97804)
- 38th, daisukelab: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95323)
- 78th, Audio4Fun: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95890)
- 107th, 03:00 AM: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95383)
- 210th, Robert Bracco: [Kaggle writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95202)

### Code

- [lRomul/argus-freesound (1st place)](https://github.com/lRomul/argus-freesound), including [losses.py (Lsoft)](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py), [mixers.py (SigmoidConcatMixer)](https://github.com/lRomul/argus-freesound/blob/master/src/mixers.py) and [train_folds.py (sampling probabilities)](https://github.com/lRomul/argus-freesound/blob/master/train_folds.py)
- [qrfaction/2nd-Freesound-Audio-Tagging-2019 (2nd place)](https://github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019)
- [ex4sperans/freesound-classification (3rd place)](https://github.com/ex4sperans/freesound-classification)
- [OsciiArt/Freesound-Audio-Tagging-2019 (4th place)](https://github.com/OsciiArt/Freesound-Audio-Tagging-2019)
- [fgnt/upb_audio_tagging_2019 (5th place)](https://github.com/fgnt/upb_audio_tagging_2019)
- [mnpinto/audiotagging2019 (6th place)](https://github.com/mnpinto/audiotagging2019)
- [ebouteillon/freesound-audio-tagging-2019 (8th place)](https://github.com/ebouteillon/freesound-audio-tagging-2019)
- [daisukelab/freesound-audio-tagging-2019 (38th place, widely reused preprocessing)](https://github.com/daisukelab/freesound-audio-tagging-2019)

### Papers and other sources

- [Fonseca et al., "Learning Sound Event Classifiers from Web Audio with Noisy Labels" (arXiv 1901.01189), source of Lsoft](https://arxiv.org/abs/1901.01189)
- [Li et al., "Improving Pairwise Ranking for Multi-label Image Classification" (arXiv 1704.03135), source of LSEP](https://arxiv.org/abs/1704.03135)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)

**Related posts in this series**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
