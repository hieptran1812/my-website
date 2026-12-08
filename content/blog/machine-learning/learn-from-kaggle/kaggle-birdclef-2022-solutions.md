---
title: "Kaggle BirdCLEF 2022: what to do with a bird that has five recordings"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 25 published solution sources from BirdCLEF 2022: 21 scored Hawaiian bird species, some with two training recordings, a recall-heavy metric with no labelled soundscapes to tune on, and how the winners split rare birds from common ones, moved thresholds per species, and in two cases leaned on the host's own pretrained model."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "sound-event-detection", "class-imbalance", "thresholding", "pseudo-labeling", "spectrogram"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 32
---

> **TL;DR.** BirdCLEF 2022 (February 15 to May 24, 2022, 801 teams, USD 10,000) asked a simple question about Hawaiian forest recordings: in each 5-second window of a 1-minute soundscape, is each of **21 scored bird species** singing, yes or no? Training data was 152 species of clean, single-bird recordings from Xeno-canto; some scored species had **two** recordings, and not one labelled soundscape of the scored birds was given. The metric weighed a missed bird far more than a false alarm. **KDL won (private 0.8527)** with a blend of sound-event-detection CNNs and the host's own pretrained BirdNET; **2nd place submitted BirdNET itself**, edited down to the scored birds, and beat their own ensemble by 0.05. The best solution with no BirdNET in it, **UEMU & slime in 3rd**, split the birds in two at "10 training samples" and gave the rare seven their own loss and their own thresholds. **The lesson:** when a class has five recordings, the model matters less than how you decide "yes", and the deciding happens per species.

![Rank 1 recipe strip: six slots from front end to inference, filled with the choices the KDL writeup describes](/imgs/blogs/kaggle-birdclef-2022-solutions-2.webp)

This post covers every published solution of BirdCLEF 2022: **21 writeups linked from the leaderboard plus 4 forum posts, 25 sources found, all covered**, together with the five CLEF working notes the teams published afterwards. If you have never looked at a spectrogram, start with [how sound becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and the series opener, [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work). Most of this year's action happened in the strip's last slot.

## 1. The task by ear

Picture two recordings. In the first, a birder points a microphone at one ʻapapane; the bird is close, loud and alone. That is a **training sample**: a focal recording from [Xeno-canto](https://xeno-canto.org/), the volunteer bird-sound archive, tagged with the species the recordist was after (the *primary label*) and sometimes a few others they noticed in the background (*secondary labels*). The data page warns that "an empty list does not mean that no background birds are audible".

The second is a weatherproof recorder strapped to a tree, switching itself on to record on a schedule. Nobody is aiming it. Rain, wind and insects fill it, and somewhere far away two honeycreepers trade calls. That is a **test sample**: one of 5,356 one-minute soundscapes (about 90 hours) recorded by the LOHE bioacoustics lab of the University of Hawaiʻi at Hilo at seven sites on Hawaiʻi, Maui and Kauaʻi, according to the [overview paper](https://ceur-ws.org/Vol-3180/paper-154.pdf).

![Sound card: a loud, clean training recording of one bird next to a faint, crowded 60-second test soundscape cut into twelve 5-second windows (synthetic)](/imgs/blogs/kaggle-birdclef-2022-solutions-1.webp)

The figure redraws both as **spectrograms**: time runs left to right, pitch runs bottom to top, and darkness means loudness. A song becomes a shape, which is why every team fed audio to an image network. On the left, the song fills the frame. On the right, the target is a smudge in a few of the twelve windows, and most windows contain no scored bird at all: the overview paper counts "about one third of segments" with at least one target species.

As an ML task, the submission is a table of rows `soundscape_species_endtime` with a `True` or `False` for each of the 21 scored species in each 5-second window. It is a code competition: your notebook runs on hidden audio with internet off, within 9 hours on CPU or 9 hours on GPU. Public external data and pretrained models are allowed, a rule that mattered more than anyone expected.

## 2. What made it hard

Three things, and they compound.

**The long tail.** The training set has "more than 14,800 recordings covering 152 species", but only 21 are scored: 15 endemic Hawaiian species and 6 introduced ones. Endemic Hawaiian birds are some of the rarest birds on earth, so their recordings are rare too. The overview paper quotes Miyaguchi et al. that "some bird species only had a mere two training recordings", and the 5th-place writeup notes that `maupar` (the Maui parrotbill, or kiwikiu) "appears only in one file".

![The 152 training species as a grid: 21 scored species highlighted (15 endemic, 6 introduced), seven of them with fewer than 10 training recordings](/imgs/blogs/kaggle-birdclef-2022-solutions-3.webp)

The grid makes the imbalance concrete. Seven of the 21 scored birds (`crehon`, `ercfra`, `hawgoo`, `hawhaw`, `hawpet1`, `maupar`, `puaioh`) have fewer than 10 training samples, the cut the 3rd-place team used.

**No labelled soundscapes.** Earlier BirdCLEF editions gave a small set of annotated soundscapes to validate on. This one did not ("there were no soundscapes with labels given for this competition", 17th place), and only one test soundscape was downloadable. Teams built proxies (held-out focal clips, artificial soundscapes, recordist-grouped folds), and most say they tracked the leaderboard poorly; [sqrt4kaido](https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment) "could not correlate them with LB at all".

**A thresholded, recall-heavy metric.** Earlier editions ranked probabilities; this one scored hard True and False answers. The threshold is per species and tuned blind, and the next section shows why the metric pushes it low.

## 3. The metric on a toy example

The evaluation page calls it a weighted classification accuracy, "most similar to the macro F1 score". Unscored rows are dropped, then weights are set so that within each species the positives and the negatives carry the same total weight, and every species carries the same total weight. The [BirdsStandWithUkraine writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s) reimplemented it as **balanced accuracy averaged over species**, which is the cleanest way to think about it.

In plain words: per species, average the fraction of real calls you caught and the fraction of silent windows you left alone; then average over species.

$$
\text{score} = \frac{1}{S}\sum_{s=1}^{S} \frac{1}{2}\left(\frac{TP_s}{P_s} + \frac{TN_s}{N_s}\right)
$$

Here $P_s$ is the number of windows where species $s$ is really present, $N_s$ the number where it is absent, $TP_s$ the present windows you marked True and $TN_s$ the absent windows you marked False.

![Worked metric: ten windows of one species, two real calls, the model catches one and raises one false alarm, scoring 0.6875 against 0.5 for saying False everywhere](/imgs/blogs/kaggle-birdclef-2022-solutions-4.webp)

Work it by hand with the figure. One species, ten windows, the bird is really there in two. The model says True in two windows: one is a real call, one is a false alarm. Caught calls: 1 of 2, so 0.5. Correctly silent: 7 of 8, so 0.875. Species score: (0.5 + 0.875) / 2 = 0.6875. Saying False everywhere gives (0 + 1) / 2 = 0.5.

Now look at the prices. Because the two positives share half the weight, each **missed bird costs 0.25**. Because the eight negatives share the other half, each **false alarm costs 0.0625**, four times less, and the ratio is exactly 8 / 2, the negatives-to-positives ratio. For a rare species the ratio is much larger than four. The overview paper says it plainly: "this weighting strongly emphasizes recall over precision".

```python
# Illustrative toy, not a team's code: the metric for one species.
import numpy as np

def species_score(truth, pred):
    """Balanced accuracy for one species: positives and negatives weigh the same."""
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    recall_present = (pred & truth).sum() / truth.sum()
    correct_absent = (~pred & ~truth).sum() / (~truth).sum()
    return 0.5 * (recall_present + correct_absent)

truth = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0]          # bird present in windows 3 and 7
model = [0, 0, 1, 0, 1, 0, 0, 0, 0, 0]          # catches one, one false alarm
print("model      ", species_score(truth, model))
print("all False  ", species_score(truth, [0] * 10))
print("all True   ", species_score(truth, [1] * 10))
print("catch both, 3 false alarms", species_score(truth, [0, 1, 1, 0, 1, 0, 1, 1, 0, 0]))
```

```console
model       0.6875
all False   0.5
all True    0.5
catch both, 3 false alarms 0.8125
```

The last line is the whole competition in one number: catching both calls at the price of three false alarms scores 0.8125, far above the careful model. Our reading: this is why winners ended with very low thresholds or rules that *lower* a threshold once a bird is heard. The real all-False baseline scored 0.5112 private, close to the 0.5 the toy predicts, and 665 of 801 teams beat it.

## 4. The scorecard

![Top 10 private scores as dots with each team's public rank, BirdNET marked on ranks 1 and 2, and a 0.0401 gap between first and third](/imgs/blogs/kaggle-birdclef-2022-solutions-5.webp)

The public leaderboard used 16% of the test (880 soundscapes). The private top four are the public top four reshuffled, but lower down Iafoss climbed from 30th to 7th and the public 5th fell to 12th. The gap that matters: 1st and 2nd both used BirdNET and sit 0.0401 and 0.0312 above the best BirdNET-free score in 3rd.

| Rank | Team | Private | Public rank | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | KDL | 0.8527 | 2 | SED CNNs + BirdNET blend | stride-1 SED, 15 s context scored on the centre 5 s, pretrain then finetune on scored birds | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet) |
| 2 | LeonShangguan | 0.8438 | 1 | host's BirdNET | BirdNET-Analyzer with its species list cut to the scored birds; own 0.79 ensemble not selected | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten) |
| 3 | UEMU & slime | 0.8126 | 4 | CNN + SED, bird split | BCE models for 14 common birds, focal SED for 7 rare ones, per-group thresholds | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution) |
| 4 | =( | 0.8037 | 3 | own 2020/2021 pipeline | train on all birds, finish on 21; per-species thresholds | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/4th-place) |
| 5 | Common Kestrel | 0.8004 | 10 | 2021 2nd-place CNN | Audacity hand cuts for minority classes; 90th-percentile thresholds | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution) |
| 6 | shinmura0 | 0.8000 | 6 | SED, human in the loop | 2,000 clips verified by ear; per-file threshold lowering | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop) |
| 7 | Iafoss | 0.7964 | 30 | CQT + transformer sequence model | multistep pseudo-labels as segmentation targets | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution) |
| 8 | Kolya Forrat | 0.7906 | 18 | SED | manual trimming, class-weight multiply at inference, last-day pseudo-label model | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a) |
| 9 | FLY | 0.7898 | 12 | SED + CNN | out-of-fold soft targets; product ensemble, top 33% True | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary) |
| 10 | yuvaramsingh | 0.7860 | 37 | not known | not known | no writeup |
| 11 | Kakapoo | 0.7847 | 9 | 2021 2nd-place CNN | top-K percentile threshold, shift and soundscape boosting | [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/kakapoo-11th-place-solution) |

Rank 10 has no writeup, so 11th place takes its slot in the detailed sections below. The overview paper's summary: "most approaches were based on convolutional neural network ensembles", with percentile thresholds and focal loss the notable tricks. The host adds: "The winning submission was made in the final 16 hours!"

## 5. The winning solution: KDL

KDL was four people (selimsef, vladimirsydor, ivanpan, realsleim). Its writeup, titled "models, it's not all BirdNET", describes **one member's models only** (vladimirsydor's); BirdNET and the other three members' models are in the final blend but not described. So what follows is the part of a 1st-place solution we can actually see, and the decision log says "not stated" wherever the writeup is silent.

### The intuition: hear more, score less

A 5-second window can cut a phrase in half, and a faint call is easier to recognise next to its louder repetition. So feed the model **15 seconds** but only *score* the middle 5; the rest is context, like the sentences around a word you are trying to read.

### The mechanism

The model is a **sound event detection (SED)** network in the style of tattaka's [BirdCLEF 2021 4th-place solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243293). A CNN turns the spectrogram into a feature map with time along one axis; the SED head predicts **for every time frame** (a "framewise" output) plus an attention weight per frame, and the clip answer is the weighted sum. You train on clip labels but get a timeline for free.

![KDL's mechanism: a 15-second input where only the centre 5 seconds are scored by the maximum of the per-frame curve, and the first convolution's stride changed from 2 to 1 so the feature map has four times as many cells](/imgs/blogs/kaggle-birdclef-2022-solutions-7.webp)

Panel A is the trick from the intuition. Training runs on 15-second chunks with a plain BCE loss on the clip-level logits. At inference the model takes 15 seconds in, keeps only the framewise outputs of the **centre 5 seconds** of the feature map, and takes the **maximum over those frames** as the window's score. Panel B is the second trick. The first convolution of an image backbone normally has stride (2, 2): it halves the resolution immediately. KDL changed it to (1, 1), "a trick from SETI" (the [Breakthrough Listen competition](https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385)). Halving the stride gives four times as many feature cells: finer time and pitch detail for more compute. Two backbones carried it: `tf_efficientnet_b3_ns` and `eca_nfnet_l0`.

Training ran in two stages. Stage one pretrained on all of the 2021 and 2022 training data. Stage two fine-tuned on "samples which contain scored_bird in primary_label OR secondary_labels", so the second stage sees only recordings where a scored bird can be heard. Class weights computed from the primary label went into both the data sampler and the loss, "in order to cope with unbalanced dataset (especially for `scored_birds`)". Augmentation was Gaussian and pink noise, "OR Mixup on waveforms" (mix two recordings and keep both labels as 1, the logical OR, instead of blending labels), and background noise from [ESC-50](https://www.kaggle.com/datasets/mmoreaux/environmental-sound-classification-50) plus no-call segments cut from the 2021 soundscapes. The single `maupar` file was split into five samples so every fold had one ([team repo](https://github.com/Selimonder/birdclef-2022)).

The three best checkpoints were weight-averaged, "kind of naive SWA". A fixed threshold of 0.2 to 0.3 worked better for ensembles, a **quantile threshold** of 0.25 for a single 5-fold model. Each backbone scored public 0.82 and private 0.78 on its own, with validation 0.8789 for EfficientNet-B3 and 0.8864 for NFNet-L0. The team blend, with BirdNET inside, scored 0.8527.

A baby version of the inference rule:

```python
# Illustrative toy of "15 s in, centre 5 s scored", not KDL's code.
import torch

def score_window(sed_model, wave_15s, frames_per_second):
    framewise = sed_model(wave_15s)            # (time_frames, n_species), sigmoid outputs
    t = framewise.shape[0]
    lo, hi = t // 3, 2 * t // 3                # the centre third = the centre 5 seconds
    return framewise[lo:hi].max(dim=0).values  # max over frames, one score per species
```

### The decision log

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| Not stated (the writeup cites the SETI trick, not an observation about birds) | A higher-resolution feature map helps | not stated | not stated | First conv stride (2,2) changed to (1,1) |
| The dataset is unbalanced, "especially for `scored_birds`" | Rare classes need more weight | not stated | not stated | Class weights by primary label in the sampler and in the loss |
| 152 species to learn from, 21 to score | not stated | Pretrain on 2021 + 2022, then fine-tune on files with a scored bird in either label | not stated | Two-stage training |
| not stated | 15 s of context helps a 5 s decision | Option 1: AND of 5 s and 15 s predictions. Option 2: 15 s input, head on the centre 5 s | "Overall second option worked better for me" | Option 2 |
| not stated | not stated | Fixed threshold vs quantile threshold | Quantile better for a solo 5-fold model, fixed better for ensembles | Fixed 0.2 to 0.3 in the blend |
| The host's BirdNET is allowed (a teammate, ivanpan, opened the licence issue, per the 2nd-place writeup) | not stated | not stated | Team private 0.8527 | BirdNET included in the final blend |

Unpacked: class weights make rare birds louder in training, the context window makes every bird easier to hear at inference. The stride change has no ablation, and the writeup does not say how BirdNET was weighted.

## 6. Second place: LeonShangguan, and the host wins

The title says it all: "[Public #1 Private #2] + [Private #7/8 (potential)] solutions. The host wins." The submission that finished 2nd was **not the team's model**. It was the host's.

### The idea: someone already trained a bird model

[BirdNET](https://birdnet.cornell.edu/) is a bird-sound classifier built by Stefan Kahl, one of the BirdCLEF hosts, and its [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer) repository was public. The team noticed the host mentioned it in the [Meet the host](https://www.kaggle.com/competitions/birdclef-2022/discussion/307941) thread. Its global label file for checkpoint V2.1 (`BirdNET_GLOBAL_2K_V2.1_Labels.txt`) is far larger than this competition, and the team found "20 out of 21 scored birds are the same (except aniani)".

![BirdNET, the host's model: 20 of 21 scored birds are in its label list (aniani is not), it runs in under 2 hours on CPU against about 8 hours on GPU for the team's own ensemble, and it lost about 0.07 from public to private](/imgs/blogs/kaggle-birdclef-2022-solutions-6.webp)

### The mechanism

Mechanically it is almost nothing: edit BirdNET-Analyzer's `species_list.txt` to the overlapping scored birds, so it only answers for those, upload the repo as a Kaggle dataset, run it, and post-process the output in [their inference notebook](https://www.kaggle.com/code/leonshangguan/birdnet-inference) (the writeup does not describe the post-processing). It ran "on CPU less than 2h", against "about 8h to run on GPU" for their own ensemble.

The licence was the catch: it carries a non-commercial clause. A KDL member opened [issue 40](https://github.com/kahst/BirdNET-Analyzer/issues/40) and the host replied "we won't enforce the 'non-commercial' clause in the license for BirdCLEF, and you can use BirdNET in your submissions". Only then did the team pick it: "we didn't originally intend to use this model as a final submission until we notice the issue mentioned above".

Their own pipeline started from [kaerunantoka's public notebook](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0) and the 2021 2nd-place solution, with BCEWithLogits plus `BCEFocal2WayLoss`, gain changes up to 15 dB, noise injections, background noise at 0 to 2 dB SNR, cutmix and mixup. Post-processing added neighbours: "if a bird is detected in the previous or next 5s, we will rank the probs and add the top5 bird species". It scored 0.79 private; they estimate that "should rank 7-8".

### The decision log

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| The host mentioned BirdNET; the repo is public | A large pretrained bird model may beat ours | Map BirdNET V2.1 labels to the scored list | "20 out of 21 scored birds are the same (except aniani)" | Edit `species_list.txt` to the overlap |
| The licence is non-commercial | It may be disallowed | Ask the host (issue 40) | "you can use BirdNET in your submissions." | BirdNET becomes eligible |
| BirdNET drops harder from public to private than expected | "I guess the BirdNet was trained on the data for the public leaderboard but not the private one" | Compare public and private after the deadline | "(0.91 --> 0.84; 0.85 --> 0.78)" (which run is which is not stated) | Not a decision; a post-mortem |
| Own ensemble is slow (about 8 h GPU) and scores lower | not stated | Select BirdNET as a final | Private 0.8438 vs own 0.79 | Ship the host's model |

Unpacked: they noticed the test domain is where the hosts' own model should be strongest, checked coverage, cleared the licence, and shipped. The third row is their hypothesis, unverified. How `aniani` was answered is not stated.

Where they disagreed with the winner: KDL used BirdNET as one voice in a blend of trained models; LeonShangguan used it alone. The private gap between them, 0.0089, is the measured value of having your own models alongside it.

## 7. Third place: UEMU & slime, splitting the birds

UEMU & slime is the best solution **without BirdNET** ("we didn't use BirdNet model"), and its writeup and [CLEF paper](https://ceur-ws.org/Vol-3180/paper-170.pdf) explain the most reasoning.

### The idea: two kinds of model for two kinds of bird

The team had two model families from two people. slime trained a **CNN** in the style of the [BirdCLEF 2021 2nd-place solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243463) with BCE loss. UEMU trained an **SED** model (tattaka's 2021 design again) with **focal loss**. Focal loss shrinks the loss on examples the model already gets right, shifting effort to hard and rare ones. Comparing out-of-fold predictions by class size, they saw that the two "performs very differently ... depending on number of training samples". The focal SED was conservative but caught small classes; the BCE CNN was better where data was plentiful.

![The bird split: 21 scored birds ordered by training samples and cut at 10, the 14 common birds going to BCE models with a 0.05 threshold and the 7 rare birds to focal SED with a percentile threshold, and the private scores of each family alone versus combined](/imgs/blogs/kaggle-birdclef-2022-solutions-8.webp)

So they split the birds. **Group 1**: the 14 birds with at least 10 training samples, answered by an ensemble of 8 CNNs and 8 SED models trained with BCE. **Group 2**: the 7 rare birds, answered by 12 focal-loss SED models. Each group got its own threshold rule: a flat **0.05** for Group 1 (except the common skylark, `skylar`, at 0.35), and for Group 2 the **91st percentile of each bird's out-of-fold scores on clips where it is not the target**, so each rare bird's threshold sits just above its own background noise level. The right panel of the figure is the evidence: CNN ensemble alone 0.7898 private, SED alone 0.7823, the split 0.8052, and the final with more Group 1 models 0.8126.

### The mechanism

The CNN used 32 kHz audio and two mel front ends (2048-sample window, 512 hop, 0 to 16,000 Hz, 256 mel bands; or 1024, 320, 50 to 14,000 Hz, 64 bands). Backbones were `tf_efficientnet_b0_ns`, `tf_efficientnetv2_s_in21k`, `resnet34` and `eca_nfnet_l0`, trained 40 epochs with Adam at 3e-4 and cosine decay. The paper adds that it took random 30-second crops reshaped into six 5-second parts and predicted on 5-second crops. Mixup was "the most impactful" augmentation; augmentations as a whole moved a single fold from 0.7715 / 0.7278 to 0.7761 / 0.7359 (public / private).

The SED models used 10 to 15 second crops, backbones `seresnext26t_32x4d`, `resnet34`, `resnest50` and `tf_efficientnetv2s`, 30 to 40 epochs at 1e-3. Soft labels: primary 0.9995, secondary 0.5, everything else 0.0025. Augmentations were Gaussian noise at random SNR, 2021 no-call soundscapes, spec-augment (masking random stripes of time and frequency), random cutmix and "random power" (raising the spectrogram to a random exponent, which changes contrast); together they "improved by 0.06 or more in Public LB". A **pseudo-label** is a label made by a model: here a pretrained SED's framewise output chose *where* to crop, so stage two trained on crops where the bird probably sings.

For the rare birds they also cut segments by hand ("This work took 4-5 hours, as it was done only for small classes") and oversampled every rare bird to 10 samples.

### The decision log

| Observation | Hypothesis | Experiment | Evidence (public / private) | Decision |
|---|---|---|---|---|
| Focal SED and BCE CNN behave differently by class size (OOF) | Focal SED is conservative but catches small classes | Assign birds to the family that does best on them | Split at 10 samples is "optimal" | 14 common birds to BCE models, 7 rare to focal SED |
| Each family alone is weaker | Combining by group beats either | Submit CNN ens, SED ens, split | 0.8327 / 0.7898, 0.8339 / 0.7823, 0.8532 / 0.8052 | Ship the split |
| Random crops of long files often miss the bird (paper) | "for good performance of SED models pseudo-labels are crucial" | OOF pseudo-labels choose crop times | not stated | Two-stage SED with pseudo-labelled crops |
| Rare classes have under 10 samples | More, cleaner samples help | Hand-cut segments, oversample to 10 | not stated | Keep |
| Thresholds decide the score | Low thresholds protect recall | 0.05 for Group 1, 91st percentile for Group 2; a safer low-threshold variant | Final 0.8750 / 0.8126; safe 0.8556 / 0.8071 | Submit best public + safe low-threshold run |

Unpacked: they did not argue which family is better; out-of-fold scores showed *where* each is better. After the deadline, 0.04 instead of 0.05 for Group 1 "gives >0.82 in private LB": lower was better, as the toy metric predicts. Against the winner: no BirdNET, no 15-second context, decisions per group of birds.

## 8. Ranks 4 to 9, and 11

### 4th: =( (vlomme)

A one-person team that reran its own [2020](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183269) and [2021](https://www.kaggle.com/competitions/birdclef-2021/discussion/243351) pipelines ([code](https://github.com/vlomme/Birdcall-Identification-compet)). The writeup is three lines of method: "First I train on all birds, then I finish training on 21", and use "a different lb threshold for each species". One fold scored 0.78 private. Pretraining on 152 species gives the 21-species finish good features even for a bird with five recordings. It also has the most pointed comment of the competition: "It's sad that a model trained on non-public data won".

### 5th: Common Kestrel (yokuyama)

A reimplementation of the 2021 2nd-place CNN via [julian3833's notebook](https://www.kaggle.com/code/julian3833/birdclef-21-2nd-place-model-submit-0-66), nine models (four `eca_nfnet_l0`, two `tf_efficientnetv2_s_in21k`, two `resnet34`, one `convnext_tiny`), all pretrained on BirdCLEF 2021 data, BCE weighted by the Xeno-canto quality rating. Two things stand out. First, **hand cuts in Audacity**: for every minority class with fewer than 20 files, the author cut 10 to 30 second segments where the bird actually sings and added noise reduction, reverb or gain, for "5-20 additional sample files per target minority class". Second, **percentile thresholds**: each class's threshold is the 90th percentile of that class's own test predictions, corrected by a [call/no-call classifier](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place/blob/main/configs/pp_binary_ext3_1.py), and each window's probability is averaged with its neighbours.

![Percentile thresholds on synthetic score histograms: for a confident species the 90th percentile sits near 0.70, while for a shy species a fixed 0.25 catches nothing and the percentile still lands in its tail](/imgs/blogs/kaggle-birdclef-2022-solutions-10.webp)

A fixed threshold assumes every species is calibrated alike. A rare bird often comes out *shy*: its real calls score 0.15, and a fixed 0.25 never fires, losing the whole recall half of its score. A percentile asks "which windows are this species' top 10%?" instead:

```python
# Illustrative toy: a shy species, fixed vs percentile threshold.
import numpy as np

rng = np.random.default_rng(0)
# One species' scores on 1,000 test windows. Real calls only reach about 0.15.
scores = np.concatenate([rng.beta(1, 40, 900), rng.uniform(0.08, 0.18, 100)])

fixed = scores >= 0.25
cut = np.quantile(scores, 0.90)          # 90th percentile of this species' test scores
pct = scores >= cut
print(f"fixed 0.25      -> {fixed.sum():4d} windows True")
print(f"90th percentile -> {pct.sum():4d} windows True (cut at {cut:.3f})")
```

```console
fixed 0.25      ->    0 windows True
90th percentile ->  100 windows True (cut at 0.096)
```

Failures: SED ("could not make it past 0.72"), CoordConv, MC dropout, label smoothing, undersampling, ViT and Swin.

### 6th: shinmura0, human in the loop

shinmura0 did what a field ornithologist would do: listened. An SED model (`eca_nfnet_l0`, `dm_nfnet_f0`, 5-second inputs, mel 250 bands, 50 to 14,000 Hz) trained on primary labels picked high-confidence clips of scored birds, and the author **verified them by ear**, building "2,000 clean data" (including [external Hawaiian recordings](https://www.kaggle.com/code/amandanavine/hawaiian-bird-species)), following a [human-in-the-loop method from another competition](https://www.kaggle.com/competitions/happy-whale-and-dolphin/discussion/319813). Training mixed verified clips, ~130 non-scored species and pseudo-labelled clips at 1 : 4 : 1, the pseudo-label blending 0.25 × the label, 0.25 × a first-generation and 0.5 × a second-generation model; about 14 hours on Colab.

![shinmura0's post-processing staircase from 0.79 / 0.76 to 0.84 / 0.80, and ThreshD on one file: once a rare bird crosses the normal threshold, the threshold drops for the rest of the minute and two more faint windows turn True](/imgs/blogs/kaggle-birdclef-2022-solutions-9.webp)

The staircase (public / private): bare model 0.79 / 0.76; neighbour smoothing (`prediction_TA`) 0.78 / 0.75; one-second-shift TTA 0.78 / 0.74; per-species thresholds (`ThreshO`) 0.82 / 0.77; and **ThreshD**, which lowers a rare species' threshold for the whole file once it is detected *once*, 0.84 / 0.80. The two threshold steps added 0.06 private.

The intuition: birds repeat themselves, so once a bird is clearly *in this recording*, a weak signal elsewhere in it deserves more trust. The smoothing step works like this:

<figure class="blog-anim">
<svg viewBox="0 0 960 400" role="img" aria-label="A 60-second soundscape split into twelve 5-second windows; a highlight slides window by window and lights up the two windows on each side with weights 0.25, 0.5, 1, 0.5, 0.25, showing how neighbour smoothing borrows evidence" style="width:100%;height:auto;max-width:900px">
<style>
.bc1-frame{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.bc1-div{stroke:var(--border,#d1d5db);stroke-width:1;stroke-dasharray:4 4}
.bc1-call{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:3;stroke-linecap:round}
.bc1-bar{fill:var(--surface,#f3f4f6);stroke:var(--text-secondary,#6b7280);stroke-width:1.2}
.bc1-txt{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.bc1-hd{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.bc1-w{fill:var(--accent,#6366f1)}
.bc1-c{fill:none;stroke:var(--accent,#6366f1);stroke-width:3}
.bc1-wl{font:700 14px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle}
@keyframes bc1-slide{0%{transform:translateX(0)}100%{transform:translateX(840px)}}
.bc1-mv{animation:bc1-slide 18s steps(12,end) infinite}
@media (prefers-reduced-motion:reduce){.bc1-mv{animation:none;transform:translateX(280px)}}
</style>
<defs><clipPath id="bc1-clip"><rect x="60" y="40" width="840" height="305"/></clipPath></defs>
<text class="bc1-hd" x="60" y="26">60-second soundscape, 12 windows of 5 s (synthetic; probabilities illustrative)</text>
<rect class="bc1-frame" x="60" y="50" width="840" height="100"/>
<line class="bc1-div" x1="130" y1="50" x2="130" y2="150"/>
<line class="bc1-div" x1="200" y1="50" x2="200" y2="150"/>
<line class="bc1-div" x1="270" y1="50" x2="270" y2="150"/>
<line class="bc1-div" x1="340" y1="50" x2="340" y2="150"/>
<line class="bc1-div" x1="410" y1="50" x2="410" y2="150"/>
<line class="bc1-div" x1="480" y1="50" x2="480" y2="150"/>
<line class="bc1-div" x1="550" y1="50" x2="550" y2="150"/>
<line class="bc1-div" x1="620" y1="50" x2="620" y2="150"/>
<line class="bc1-div" x1="690" y1="50" x2="690" y2="150"/>
<line class="bc1-div" x1="760" y1="50" x2="760" y2="150"/>
<line class="bc1-div" x1="830" y1="50" x2="830" y2="150"/>
<path class="bc1-call" d="M290 110 q12 -22 26 0 q8 -13 16 4" opacity="0.68"/>
<path class="bc1-call" d="M360 110 q12 -28 26 0 q8 -17 16 4" opacity="0.77"/>
<path class="bc1-call" d="M430 110 q12 -12 26 0 q8 -7 16 4" opacity="0.53"/>
<path class="bc1-call" d="M640 110 q12 -16 26 0 q8 -10 16 4" opacity="0.59"/>
<text class="bc1-txt" x="30" y="105">audio</text>
<text class="bc1-txt" x="30" y="245">p(bird)</text>
<line class="bc1-div" x1="60" y1="290" x2="900" y2="290" style="stroke-dasharray:none"/>
<rect class="bc1-bar" x="77" y="284" width="36" height="6"/>
<text class="bc1-txt" x="95" y="278">0.05</text>
<text class="bc1-txt" x="95" y="308">0-5 s</text>
<rect class="bc1-bar" x="147" y="278" width="36" height="12"/>
<text class="bc1-txt" x="165" y="272">0.10</text>
<text class="bc1-txt" x="165" y="308">5-10 s</text>
<rect class="bc1-bar" x="217" y="272" width="36" height="18"/>
<text class="bc1-txt" x="235" y="266">0.15</text>
<text class="bc1-txt" x="235" y="308">10-15 s</text>
<rect class="bc1-bar" x="287" y="224" width="36" height="66"/>
<text class="bc1-txt" x="305" y="218">0.55</text>
<text class="bc1-txt" x="305" y="308">15-20 s</text>
<rect class="bc1-bar" x="357" y="206" width="36" height="84"/>
<text class="bc1-txt" x="375" y="200">0.70</text>
<text class="bc1-txt" x="375" y="308">20-25 s</text>
<rect class="bc1-bar" x="427" y="254" width="36" height="36"/>
<text class="bc1-txt" x="445" y="248">0.30</text>
<text class="bc1-txt" x="445" y="308">25-30 s</text>
<rect class="bc1-bar" x="497" y="280" width="36" height="10"/>
<text class="bc1-txt" x="515" y="274">0.08</text>
<text class="bc1-txt" x="515" y="308">30-35 s</text>
<rect class="bc1-bar" x="567" y="284" width="36" height="6"/>
<text class="bc1-txt" x="585" y="278">0.05</text>
<text class="bc1-txt" x="585" y="308">35-40 s</text>
<rect class="bc1-bar" x="637" y="242" width="36" height="48"/>
<text class="bc1-txt" x="655" y="236">0.40</text>
<text class="bc1-txt" x="655" y="308">40-45 s</text>
<rect class="bc1-bar" x="707" y="276" width="36" height="14"/>
<text class="bc1-txt" x="725" y="270">0.12</text>
<text class="bc1-txt" x="725" y="308">45-50 s</text>
<rect class="bc1-bar" x="777" y="283" width="36" height="7"/>
<text class="bc1-txt" x="795" y="277">0.06</text>
<text class="bc1-txt" x="795" y="308">50-55 s</text>
<rect class="bc1-bar" x="847" y="285" width="36" height="5"/>
<text class="bc1-txt" x="865" y="279">0.04</text>
<text class="bc1-txt" x="865" y="308">55-60 s</text>
<g clip-path="url(#bc1-clip)">
<g class="bc1-mv">
<rect class="bc1-w" x="-78" y="46" width="66" height="250" opacity="0.1"/>
<text class="bc1-wl" x="-45" y="332">x0.25</text>
<rect class="bc1-w" x="-8" y="46" width="66" height="250" opacity="0.18"/>
<text class="bc1-wl" x="25" y="332">x0.5</text>
<rect class="bc1-w" x="62" y="46" width="66" height="250" opacity="0.3"/>
<text class="bc1-wl" x="95" y="332">x1</text>
<rect class="bc1-w" x="132" y="46" width="66" height="250" opacity="0.18"/>
<text class="bc1-wl" x="165" y="332">x0.5</text>
<rect class="bc1-w" x="202" y="46" width="66" height="250" opacity="0.1"/>
<text class="bc1-wl" x="235" y="332">x0.25</text>
<rect class="bc1-c" x="61" y="46" width="68" height="250" rx="4"/>
</g>
</g>
<text class="bc1-hd" x="60" y="372">smoothed(t) = p(t) + 0.5 x [p(t-1) + p(t+1)] + 0.25 x [p(t-2) + p(t+2)]</text>
<text class="bc1-txt" x="480" y="394">6th place (shinmura0) prediction_TA weights: now, plus the 5 s and 10 s before and after</text>
</svg>
<figcaption>Neighbour smoothing borrows evidence from the windows around each one: a bird that sings at 20 s probably also sings at 15 s or 25 s, so each window adds half of its neighbours' scores and a quarter of the next ones out (illustrative probabilities).</figcaption>
</figure>

Failures: AST, PCEN, ImportantAug, ArcFace, an STFT transformer, co-occurrence maps, the 2021 data.

### 7th: Iafoss, a different picture of sound

Iafoss jumped from 30th public to 7th private with the most unusual front end in the top 10: the **constant-Q transform (CQT)** instead of a mel spectrogram, settings `fmin=256`, `n_bins=160`, `bins_per_octave=27`, hop 250 at 32 kHz, then `log(64x + 1)`.

![The same synthetic chirp drawn at three pitches on a mel axis and on a constant-Q axis: on the CQT every octave gets 27 rows from 256 Hz to about 15.6 kHz, so the shape keeps its size when the pitch moves](/imgs/blogs/kaggle-birdclef-2022-solutions-11.webp)

A CQT gives every **octave** (a doubling of pitch) the same number of rows: 160 / 27 ≈ 5.9 octaves, from 256 Hz to about 15.6 kHz (our arithmetic). A call sung higher keeps its shape and slides up, which suits a convolution.

The model collapses the CNN feature map into a sequence (1,024 dimensions per step), adds a transformer layer, and ends in an attention head with sequence and clip outputs. Backbones were a semi-supervised pretrained ResNeXt50 and MiT-B2 (the SegFormer encoder). Four stages: pretrain on 2022 + 2021 and pseudo-label; retrain with [Rainforest](https://www.kaggle.com/c/rfcx-species-audio-detection/data) noise and a **segmentation loss** on the pseudo-labels; freeze the backbone and fine-tune on 2022 with √N sampling; repeat. Unscored species became one "unknown" class; focal loss γ = 1. Inference ran the whole file at once and cut the sequence into 5-second chunks, with "very low thresholds". One model scored 0.7971 private / 0.7859 public, two models 0.7964 / 0.7936. Using "more reasonable thresholds, capable of nocall separation" dropped the score "by ~0.05": the same recall lesson from another direction.

### 8th: Kolya Forrat, gold on the last day

A three-step diary on an SED `tf_efficientnet_b0_ns`: step 1 **manually trimmed no-bird segments** from scored-bird audio; step 2 cut about 40,000 15- or 30-second chunks; step 3 switched to an AST-style Kaldi filterbank with mixup decaying from 0.4 to 0. Focal BCE, secondary labels 0.3 to 0.5, 7-fold CV.

![Kolya Forrat's inference multiplier as a function of training recordings per class: 500 / count capped at 10, and the step-3 version (500 / count capped at 8) to the power 0.6, which caps rare-class boosts at 3.48](/imgs/blogs/kaggle-birdclef-2022-solutions-12.webp)

The distinctive move is at inference: **multiply each class's output by a weight that grows as its training data shrinks**, `500 / count`, clamped (at 10, later 8) and later softened by a power between 0.25 and 0.75 (0.6 in step 3). A cousin of the percentile threshold.

```python
# Illustrative: the step-3 multiplier, (500 / count, capped at 8) ** 0.6
for count in [20, 100, 500, 1000]:
    w = min(500 / count, 8) ** 0.6
    print(f"count {count:5d} -> multiplier {w:.2f}")
```

```console
count    20 -> multiplier 3.48
count   100 -> multiplier 2.63
count   500 -> multiplier 1.00
count  1000 -> multiplier 0.66
```

Public LB: class weights 0.77, secondary labels + ensembling 0.79, step 2 0.81, step 3 0.82. On the last two days a 0.8 confidence filter kept "~15.000 ... from ~40.000" records; that model averaged with the previous best gave "0.79 private, when my previous best private was 0.78", the gold. Failures: noise reduction, oversampling, weighted loss, PaSST, AST.

### 9th: FLY, soft targets from the model's own ears

FLY combined an SED model on `tf_efficientnet_b5_ns` (5-second crops) with a mel CNN on `resnest50d_1s4x24d` (7-second crops) and trained in two rounds. The second round changed the labels.

![FLY's round-2 targets: the training target for a labelled bird depends on the round-1 out-of-fold probability, from 0.2 when the model hears nothing to 1.0 when it is confident, with a separate lane for secondary labels](/imgs/blogs/kaggle-birdclef-2022-solutions-13.webp)

A Xeno-canto label says "in this recording", not "in this crop", and a crop may hold only wind. So round 2 set each target from how loudly the out-of-fold ensemble heard the bird *in that crop*: for the primary label, 1.0 if the OOF score was above 0.5, 0.9975 above 0.1, 0.5 above 0.01, otherwise 0.2; for secondary labels 0.9975, 0.8, or 0.0025. Inference multiplied the two models' probabilities and set "the top 33% highest confidence score in the test set as True", a single global percentile. SED alone 0.76, CNN alone 0.77, product 0.79 private. Weighted averaging "does not bring much improvement".

### 11th (taking rank 10's place): Kakapoo

Five 2021-2nd-place CNNs (`seresnext26t_32x4d`, `eca_nfnet_l0`, `seresnext50_32x4d`), each about 0.81 public; SpecAugment "worked really well". Then post-processing: a top-K **percentile threshold** (0.69 early, 0.78 for the ensemble, with 0.75 "even worked slightly better on the private"); a **shifted window**, `p = 0.5 p0 + 0.25 p_right + 0.25 p_left` with ±1.5-second shifts (an [Iafoss trick from 2021](https://www.kaggle.com/competitions/birdclef-2021/discussion/243343)); and a **per-soundscape boost** that raises a bird in every window of a file if it is 90th-percentile confident somewhere in it, the same intuition as shinmura0's ThreshD. Failures: waveform augmentation, ff1010 noise, rating filters, balanced class weights, co-occurrence, YamNet crop sampling.

## 9. Every other writeup

Grouped by approach, each with its front end, model, labels and loss, augmentation, inference and reported effect, in its own numbers.

**The 2021 2nd-place CNN, reused.** [Ari + Enzo (17th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0-) ran the julian3833 pipeline (30-second clips cut into six 5-second parts) with five timm backbones (`eca_nfnet_l0`/`l1`, `tf_efficientnetv2_m_in21k`, `seresnext50_32x4d`, `resnest50d_4s2x40d`), primary plus secondary targets, no background noise or label smoothing, AdamW at 1e-3 for 25 epochs, 5 folds each, plain averaging. The one change they credit: **resizing spectrograms to 256 × 512**, "a boost of 0.01 in public and private". PCEN, 2021 data, an attention head, noise augmentations and SED did not help. [Golden birds (18th)](https://ceur-ws.org/Vol-3180/paper-161.pdf) published a CLEF paper instead (a best-working-note winner): the same six-part input at 128 mel bands, 22 SED models over 9 backbones, `tf_efficientnet_b0_ns` best single (0.7817 public / 0.7548 private), focal BCE, rating-weighted loss, and **selective mixup** that mixes scored birds into every batch ("boosted + 0.03"). Class-wise quantile thresholds gave the ensemble 0.7971 / 0.7733, which matches their 18th place.

**Pretrain wide, fine-tune narrow.** [furu (15th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/furu-15th-place-summary) pretrained `eca_nfnet_l0`, `convnext_tiny` and `resnest50d` (128 mels, 5 and 7 second chunks) on 2020 to 2022 data *without* the scored birds, then fine-tuned on them. Inference: three shifted 7-second windows weighted 0.25 / 0.5 / 0.25, percentile thresholds, and **voting re-weighting** (count how many models exceed their own threshold) "to grab more rare bird's TP". Teammate syamoji141chan published [A Journey of Hand Labeling](https://www.kaggle.com/competitions/birdclef-2022/discussion/327065): labels for every 5 seconds, up to three birds, released as a [dataset](https://www.kaggle.com/datasets/syamoji141chan/birdclef2022-handlabel) with its [notebook](https://www.kaggle.com/code/syamoji141chan/birdclef2022-handlabelingnotebook/notebook). [pnq (19th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/pnq-19th-place-solution-single-cnn-model) used a **single ResNeSt50** on 7-second, 128-band mels, pretrained on 2021 + 2022 and fine-tuned on 2022, with folds grouped by recordist. Its BCE weights each item by a no-call detector's call probability, scored birds ×1.5, secondary labels 0.3, plus auxiliary heads for bird **family and order**; model selection used artificial soundscapes. Multiplying six underrepresented birds by 2.0 "boosted my both public and private scores by 0.03", a neighbour boost about 0.02. MixIT separation, PaSST and PANNs were dropped.

**Validation and distillation.** [bilzard (23rd)](https://www.kaggle.com/competitions/birdclef-2022/writeups/bilzard-23th-place-solution) built the most honest validation: 21 scored species split into 3 folds **grouped by recordist** ([notebook](https://www.kaggle.com/code/tatamikenn/birdclef22-meta-sub-clip-60sec-group-by-author/notebook)), so a fold never hears the same microphone twice. Four PANNs ResNet-34 models (20-second windows, mixup, cutmix) taught four [PaSST](https://github.com/kkoutini/PaSST) transformers through pseudo-labels, focal loss, GeM-pooled ensemble, fixed quantile thresholds per four species groups. "PaSST have no positive effect".

**SED starters and imbalance tricks.** [Kinosuke (43rd)](https://www.kaggle.com/competitions/birdclef-2022/writeups/kinosuke-44th-place-solution) published the cleanest ablation of the year on the 2021 SED starter (`tf_efficientnet_b0_ns`, BCEFocal2WayLoss, 20-second sections), fold 0, public / private: baseline 0.6406 / 0.6843; oversampling rare species ×3 and ×4, 0.7025 / 0.6916; secondary labels 0.7053 / 0.6871; **a 153rd "nocall" class** from ff1010bird clips 0.7572 / 0.7473, +0.0602 private from one class. Threshold 0.02. [Enemy PIDGEY used SAND-ATTACK (65th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/enemy-pidgey-used-sand-attack-65th-place-writeup-b) ran a 5-fold SED ensemble (`seresnext26tn_32x4d`, `tf_efficientnet_b0_ns`, cutmix, mixup) and found **focal loss with α = 0.75, γ = 5** gave "a huge boost" and made CV track the LB; threshold 0.25. [sqrt4kaido (34th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment) logged experiments ([blog](https://sqrt4kaido.hatenablog.com/entry/2022/05/29/034449)): an LSTM in place of PANNs' linear layer ("slight improvement"); an [STFT transformer](https://github.com/jfpuget/STFT_Transformer) and a [Swin SED](https://arxiv.org/abs/2202.00874) that lost to PANNs; [CMO](https://arxiv.org/abs/2112.00412) minority oversampling at cutmix time; focal loss beating CB, [ASL](https://arxiv.org/abs/2009.14119) and IB losses; thresholds linear in data count from 0.3 down to 0.05.

**Other backbones and ensembles.** [Node (50th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/node-50th-place-solution) used 20-second mels, ResNet101d and ResNeXt50d with GeM pooling, focal loss and the [SAM optimizer](https://github.com/davda54/sam) ("improved by about 0.02" public). The redesign took private 0.711 to 0.7210, and a **logical-OR ensemble** of two thresholded models reached 0.7292 from 0.7176 and 0.7008. [BirdsStandWithUkraine (13th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s) used TensorFlow EfficientNets and seresnet101 on mels or **PCEN** (an adaptive gain control that flattens steady background noise), per-file denoising, AutoPool, a 152-way multiclass branch and a weighted multilabel branch, mixup across up to five consecutive 5-second parts, and thresholds of at least 0.25 for seven rare birds. Their verdict: "the host solution is the best".

**Small budgets.** [Lovely Bird (70th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/lovely-bird-70th-place-solution): 5-second clips, PCEN, two-recording mixing, a percentage threshold; focal loss hurt; private 0.7124 on one RTX 3080 Ti. [thacrobatheskis (571st)](https://www.kaggle.com/competitions/birdclef-2022/writeups/thacrobatheskis-571st-place-solution): a from-scratch 1D CNN on linear-frequency spectrograms; every model overfit, and dropping the threshold from 0.5 to 0.3 (0.51 to 0.57) was the only gain.

**CLEF notes and forum posts.** [paper-168](https://ceur-ws.org/Vol-3180/paper-168.pdf) predicted taxonomy step by step with an LSTM (70% on its own split, no leaderboard rank). [paper-171 (DS@GT)](https://ceur-ws.org/Vol-3180/paper-171.pdf), the other award winner, mined repeated call motifs and embedded them with a triplet loss; best public 0.48, below the all-False baseline. [paper-174](https://ceur-ws.org/Vol-3180/paper-174.pdf) ablated eight augmentations (best combination raised F1 from 0.55 to 0.67) and reports a self-stated 69th place at 0.7126. The host [recap](https://www.kaggle.com/competitions/birdclef-2022/discussion/327565) counts 807 teams and 23,352 submissions (the API shows 801; the gap is probably the disqualification clean-up it mentions); jingwora1's [gold summary](https://www.kaggle.com/competitions/birdclef-2022/discussion/327744) and the [working-note award post](https://www.kaggle.com/competitions/birdclef-2022/discussion/333581) add links, not techniques.

![Technique matrix: 10 teams with writeups by rank against 11 techniques, filled when the writeup says it was used, with N-of-10 counts per row](/imgs/blogs/kaggle-birdclef-2022-solutions-14.webp)

Over the top 10 writeups (ranks 1 to 9 and 11): SED heads, mixup, background noise and per-species thresholds or boosts are each 6 of 10; hand labelling 5 of 10; BirdNET 2 of 10, the top two. The 4th-place column is mostly question marks: its writeup is three lines.

## 10. What did not work

Aggregated across writeups, with who reported it:

- **Audio transformers (AST, PaSST, ViT, Swin, STFT transformer):** 5th, 6th, 8th, 19th, 23rd, 34th, 50th.
- **PCEN instead of a log-mel:** 3rd, 6th, 17th, 34th, 65th (13th kept it as an option).
- **Noise reduction / denoising:** 8th, 65th. (13th denoised per file and kept it.)
- **Loss re-weighting or resampling alone:** 3rd ("loss x10 for scored birds"), 5th, 8th, 11th, 571st; but 43rd's oversampling helped (+0.0073 private on fold 0).
- **Pitch shift:** 3rd, both families.
- **Species co-occurrence post-processing:** 6th, 11th, 34th.
- **The Xeno-canto rating as a filter:** 3rd, 11th, 17th (5th and 18th kept it as a loss weight).
- **Generic OOF pseudo-labels:** 34th, 50th, 65th; targeted ones (crop choice, segmentation targets, confidence filter, soft targets) helped 3rd, 7th, 8th, 9th.
- **Focal loss:** helped 3rd, 7th, 8th, 34th, 65th; hurt 70th and 571st.
- **"Reasonable" thresholds:** 7th lost about 0.05 with thresholds "capable of nocall separation". 3rd found 0.04 beat 0.05.

## 11. Lessons that transfer

1. **Under a recall-heavy metric, the threshold is the model's last layer.** shinmura0's threshold steps added 0.06 private; Iafoss lost 0.05 by raising them. Price a miss and a false alarm first.
2. **Decide per species.** Percentile thresholds (5th, 9th, 11th, 18th), group rules (3rd, 23rd), multipliers (8th) and boosts (6th, 19th) agree: a rare class's 0.15 can mean "yes".
3. **Split the problem where your models disagree.** UEMU & slime's split beat both families by at least 0.0154 private.
4. **Repetition is evidence.** Neighbour smoothing (2nd, 5th, 6th, 11th) and once-found-lower-the-bar rules (6th ThreshD, 11th soundscape boost, 34th) exploit the fact that birds call more than once in a minute.
5. **For five recordings, a human hour beats a GPU day.** Hand cuts (3rd, 5th), verification (6th), trimming (8th), the maupar split (1st).
6. **Look for a pretrained model of the exact domain, and read the licence.** The two BirdNET teams finished 1st and 2nd. Our reading: find out what already exists before you train.

**If you enter a competition like this:**

- Rewrite the metric as per-class balanced accuracy and price a miss for your rarest class.
- Validate with recordist-grouped folds and clips mixed into real noise.
- Pretrain on every species you have, fine-tune on the scored ones.
- Give rare classes their own treatment: hand-cut clean segments, a separate loss, a separate threshold rule.
- Feed more context than you score (15 s in, 5 s out) and smooth with neighbouring windows.
- Use per-class percentile thresholds, then try lowering them; submit one safe low-threshold run as your second final.
- Before the deadline, search for a public pretrained model of the target domain and confirm its licence with the host.

Next, BirdCLEF 2023 moves to Kenya with CPU-only inference. Earlier: [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions), [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals).

## References

### Competition

- [BirdCLEF 2022 competition overview](https://www.kaggle.com/competitions/birdclef-2022)
- [Overview of BirdCLEF 2022, Kahl et al., CEUR-WS Vol-3180 paper-154](https://ceur-ws.org/Vol-3180/paper-154.pdf)
- [Host recap: Leaderboard Finalized (327565)](https://www.kaggle.com/competitions/birdclef-2022/discussion/327565)
- [Meet the host (307941)](https://www.kaggle.com/competitions/birdclef-2022/discussion/307941)
- [Best working note award (333581)](https://www.kaggle.com/competitions/birdclef-2022/discussion/333581)
- [Solution and code summary, gold zone (327744)](https://www.kaggle.com/competitions/birdclef-2022/discussion/327744)
- [Xeno-canto](https://xeno-canto.org/)

### Writeups by rank

- 1st, KDL: [models, it's not all BirdNET](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)
- 2nd, LeonShangguan: [Public 1 Private 2 + Private 7/8 (potential)](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten)
- 3rd, UEMU & slime: [3rd place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution)
- 4th, =(: [4th place](https://www.kaggle.com/competitions/birdclef-2022/writeups/4th-place)
- 5th, Common Kestrel: [5th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution)
- 6th, shinmura0: [human in the loop](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop)
- 7th, Iafoss: [7th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution)
- 8th, Kolya Forrat: [8th place and gold on the last day](https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a)
- 9th, FLY: [9th place summary](https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary)
- 10th, yuvaramsingh: no writeup
- 11th, Kakapoo: [11th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/kakapoo-11th-place-solution)
- 13th, BirdsStandWithUkraine: [few words about the 14th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s)
- 15th, furu: [15th place summary](https://www.kaggle.com/competitions/birdclef-2022/writeups/furu-15th-place-summary) and [A Journey of Hand Labeling (327065)](https://www.kaggle.com/competitions/birdclef-2022/discussion/327065)
- 17th, Ari + Enzo: [simple 17th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0-)
- 18th, Golden birds: [Few-shot Long-Tailed Bird Audio Recognition, CEUR paper-161](https://ceur-ws.org/Vol-3180/paper-161.pdf)
- 19th, pnq: [single CNN model](https://www.kaggle.com/competitions/birdclef-2022/writeups/pnq-19th-place-solution-single-cnn-model)
- 23rd, bilzard: [23rd place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/bilzard-23th-place-solution)
- 34th, sqrt4kaido: [35th experiment](https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment) and [blog post (Japanese)](https://sqrt4kaido.hatenablog.com/entry/2022/05/29/034449)
- 43rd, Kinosuke: [44th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/kinosuke-44th-place-solution)
- 50th, Node: [50th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/node-50th-place-solution)
- 65th, Enemy PIDGEY used SAND-ATTACK: [65th place writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/enemy-pidgey-used-sand-attack-65th-place-writeup-b)
- 70th, Lovely Bird: [70th place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/lovely-bird-70th-place-solution)
- 571st, thacrobatheskis: [571st place solution](https://www.kaggle.com/competitions/birdclef-2022/writeups/thacrobatheskis-571st-place-solution)

### Code

- [KDL repository](https://github.com/Selimonder/birdclef-2022)
- [LeonShangguan BirdNET inference notebook](https://www.kaggle.com/code/leonshangguan/birdnet-inference)
- [kaerunantoka, use-2nd-label notebook](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0)
- [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer) and [licence issue 40](https://github.com/kahst/BirdNET-Analyzer/issues/40)
- [vlomme, Birdcall Identification code (4th)](https://github.com/vlomme/Birdcall-Identification-compet)
- [julian3833, BirdCLEF 2021 2nd-place model notebook](https://www.kaggle.com/code/julian3833/birdclef-21-2nd-place-model-submit-0-66)
- [BirdCLEF 2021 2nd place, call/no-call classifier config](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place/blob/main/configs/pp_binary_ext3_1.py)
- [Hawaiian bird species external data notebook](https://www.kaggle.com/code/amandanavine/hawaiian-bird-species)
- [furu hand-label dataset](https://www.kaggle.com/datasets/syamoji141chan/birdclef2022-handlabel) and [labelling notebook](https://www.kaggle.com/code/syamoji141chan/birdclef2022-handlabelingnotebook/notebook)
- [bilzard, author-grouped CV notebook](https://www.kaggle.com/code/tatamikenn/birdclef22-meta-sub-clip-60sec-group-by-author/notebook)
- [PaSST](https://github.com/kkoutini/PaSST)
- [STFT Transformer](https://github.com/jfpuget/STFT_Transformer)
- [SAM optimizer](https://github.com/davda54/sam)

### Papers and other sources

- [BirdNET](https://birdnet.cornell.edu/)
- [Dealing with Class Imbalance in Bird Sound Classification, Martynov and Uematsu, CEUR paper-170](https://ceur-ws.org/Vol-3180/paper-170.pdf)
- [Bird Species Classification: One Step at a Time, Krishnan et al., CEUR paper-168](https://ceur-ws.org/Vol-3180/paper-168.pdf)
- [Motif Mining and Unsupervised Representation Learning for BirdCLEF 2022, Miyaguchi et al., CEUR paper-171](https://ceur-ws.org/Vol-3180/paper-171.pdf)
- [TUC Media Computing at BirdCLEF 2022, Sampathkumar and Kowerko, CEUR paper-174](https://ceur-ws.org/Vol-3180/paper-174.pdf)
- [tattaka, BirdCLEF 2021 4th-place SED](https://www.kaggle.com/competitions/birdclef-2021/discussion/243293)
- [BirdCLEF 2021 2nd-place solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243463)
- [vlomme, BirdCLEF 2021 solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243351) and [Cornell Birdcall 2020 solution](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183269)
- [Iafoss, BirdCLEF 2021 shift trick](https://www.kaggle.com/competitions/birdclef-2021/discussion/243343)
- [SETI Breakthrough Listen, first-stride trick](https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385)
- [Happy Whale and Dolphin, human-in-the-loop method](https://www.kaggle.com/competitions/happy-whale-and-dolphin/discussion/319813)
- [ESC-50 dataset](https://www.kaggle.com/datasets/mmoreaux/environmental-sound-classification-50)
- [Rainforest Connection Species Audio Detection data](https://www.kaggle.com/c/rfcx-species-audio-detection/data)
- [Swin SED](https://arxiv.org/abs/2202.00874)
- [CMO: context-rich minority oversampling](https://arxiv.org/abs/2112.00412)
- [ASL: asymmetric loss](https://arxiv.org/abs/2009.14119)
