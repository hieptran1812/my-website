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
readTime: 52
---

> **TL;DR.** BirdCLEF 2022 (February 15 to May 24, 2022, 801 teams, USD 10,000) asked a simple question about Hawaiian forest recordings: in each 5-second window of a 1-minute soundscape, is each of **21 scored bird species** singing, yes or no? Training data was 152 species of clean, single-bird recordings from Xeno-canto; some scored species had **two** recordings, and not one labelled soundscape of the scored birds was given. The metric weighed a missed bird far more than a false alarm. **KDL won (private 0.8527)** with a blend that included the host's own pretrained BirdNET (in the inference notebook the team links, BirdNET carries three quarters of the weight); **2nd place submitted BirdNET itself**, edited down to the scored birds, and beat their own ensemble by 0.05. The best solution with no BirdNET in it, **UEMU & slime in 3rd**, split the birds in two at "10 training samples" and gave the rare seven their own loss and their own thresholds. **The lesson:** when a class has five recordings, the model matters less than how you decide "yes", and the deciding happens per species.

![Rank 1 recipe strip: six slots from front end to inference, filled with the choices the KDL writeup describes](/imgs/blogs/kaggle-birdclef-2022-solutions-2.webp)

This post covers every published solution of BirdCLEF 2022: **21 writeups linked from the leaderboard plus 4 forum posts, 25 sources found, all covered**, together with the five CLEF working notes the teams published afterwards. If you have never looked at a spectrogram, start with [how sound becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and the series opener, [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work). Most of this year's action happened in the strip's last slot.

## 1. The task by ear

Picture two recordings. In the first, a birder points a microphone at one ʻapapane; the bird is close, loud and alone. That is a **training sample**: a focal recording from [Xeno-canto](https://xeno-canto.org/), the volunteer bird-sound archive, tagged with the species the recordist was after (the *primary label*) and sometimes a few others they noticed in the background (*secondary labels*). The data page warns that "an empty list does not mean that no background birds are audible".

The second is a weatherproof recorder strapped to a tree, switching itself on to record on a schedule. Nobody is aiming it. Rain, wind and insects fill it, and somewhere far away two honeycreepers trade calls. That is a **test sample**: one of 5,356 one-minute soundscapes (about 90 hours) recorded by the LOHE bioacoustics lab of the University of Hawaiʻi at Hilo at seven sites on Hawaiʻi, Maui and Kauaʻi, according to the [overview paper](https://ceur-ws.org/Vol-3180/paper-154.pdf).

![Sound card: a loud, clean training recording of one bird next to a faint, crowded 60-second test soundscape cut into twelve 5-second windows (synthetic)](/imgs/blogs/kaggle-birdclef-2022-solutions-1.webp)

The figure redraws both as **spectrograms**: time runs left to right, pitch runs bottom to top, and darkness means loudness. A song becomes a shape, which is why every team fed audio to an image network. On the left, the song fills the frame. On the right, the target is a smudge in a few of the twelve windows, and most windows contain no scored bird at all: the overview paper counts "about one third of segments" with at least one target species.

As an ML task, the submission is a table of rows `soundscape_species_endtime` with a `True` or `False` for each of the 21 scored species in each 5-second window. It is a code competition: your notebook runs on hidden audio with internet off, within 9 hours on CPU or 9 hours on GPU. Public external data and pretrained models are allowed, a rule that mattered more than anyone expected.

The rules, data description and timeline are on the [competition page](https://www.kaggle.com/competitions/birdclef-2022).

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

One anchor for the numbers that follow: the [host overview](https://ceur-ws.org/Vol-3180/paper-154.pdf) reports that answering False everywhere scores 0.5112 on the private set (0.4849 public), and that 665 teams beat it. The distance from doing nothing to winning is therefore about 0.34, not 0.85.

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

KDL was four people (selimsef, vladimirsydor, ivanpan, realsleim). Three public artefacts describe the win, and they do not describe the same system: the writeup, a [team repository](https://github.com/Selimonder/birdclef-2022) with training code, and a [team inference notebook](https://www.kaggle.com/code/ivanpan/fork-of-fork-of-cls-exp-1-870246-021187-967146). The writeup, titled "models, it's not all BirdNET", describes **one member's models only** (vladimirsydor's); it says nothing about how BirdNET or the other members' work entered the blend. So this section takes the writeup first, then what the notebook and repository add, and the decision log says "not stated" wherever the writeup is silent.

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
| The host's BirdNET is allowed (a teammate, ivanpan, opened the licence issue, per the 2nd-place writeup) | not stated | not stated | Team private 0.8527 | BirdNET included; the linked notebook weights it 3 to 1 |

Unpacked: class weights make rare birds louder in training, the context window makes every bird easier to hear at inference. The stride change has no ablation, and the writeup does not say how BirdNET was weighted; the notebook below does.

### What the team's inference notebook runs

The [notebook](https://www.kaggle.com/code/ivanpan/fork-of-fork-of-cls-exp-1-870246-021187-967146) is short and blunt. We read its current version (5); the writeup-era link pins an older script version that we could not confirm is identical, so treat this as strong evidence about the submission rather than proof.

- The team's own side is **five folds of one model**, config `cls_nf0_v3`: an `eca_nfnet_l0` **clip classifier**, not an SED network. It reads 5-second windows at 32 kHz and takes the **maximum** sigmoid over the folds. Neither the EfficientNet-B3 nor the SED heads from the writeup appear in it.
- BirdNET V2.1 (the 2,000-class float32 TFLite file) runs on **5-second chunks** at 48 kHz, although its own default is 3 seconds, and its outputs are cut to the 20 scored species it knows.
- The two are blended **3 to 1 in BirdNET's favour** and compared with a **single global threshold of 0.1**. There is no smoothing, no quantile rule and no per-species threshold. `aniani`, which BirdNET does not have, is taken entirely from the team's model.

The blend lines, quoted from the notebook (the API shows no licence field for it):

```python
preds_bn[:, :, 1] = prob_array[:, :, 1]
## fix aniani
avg_preds = (3 * preds_bn + prob_array) / 4
...
threshold = 0.1
```

Line by line: column 1 of the species axis is `aniani`, so BirdNET's empty column is overwritten with the team's own probability; the next line then averages four "votes", three of them BirdNET's; and one number decides all 21 birds. Working backwards from the arithmetic, BirdNET alone turns a window True above ${0.133}$, while the team's classifier alone needs ${0.4}$.

![KDL's linked blend as a decision region: with BirdNET weighted 3 to 1 and a 0.1 threshold, BirdNET alone needs more than 0.133 and the team's own classifier alone needs more than 0.4](/imgs/blogs/kaggle-birdclef-2022-solutions-15.webp)

The same rule as a toy, with made-up scores:

```python
# Illustrative toy of the linked notebook's blend rule, not KDL's code.
THRESHOLD = 0.1

def blend(birdnet, own, in_birdnet=True):
    if not in_birdnet:          # aniani: only the team's own model knows it
        birdnet = own
    return (3 * birdnet + own) / 4

cases = [("BirdNET alone is fairly sure", 0.20, 0.01, True),
         ("own model alone is fairly sure", 0.00, 0.35, True),
         ("own model alone is very sure", 0.00, 0.45, True),
         ("both faint", 0.09, 0.15, True),
         ("aniani, own model only", 0.00, 0.12, False)]

for name, b, o, known in cases:
    s = blend(b, o, known)
    print(f"{name:32s} score {s:.3f} -> {s > THRESHOLD}")
```

```console
BirdNET alone is fairly sure     score 0.153 -> True
own model alone is fairly sure   score 0.087 -> False
own model alone is very sure     score 0.113 -> True
both faint                       score 0.105 -> True
aniani, own model only           score 0.120 -> True
```

**What this does and why it worked.** The two models fail differently. BirdNET was trained on far more audio, including field recordings from the Macaulay Library and a Hawaiian soundscape set, so it knows what these birds sound like in a forest. The team's classifier was trained on clean Xeno-canto clips. A weighted average with a low bar lets the field-trained model lead and lets the own model add a detection when it is strongly sure, which is the right asymmetry under a metric that charges more for a miss. The team's own numbers support the direction: ivanpan writes in the [2nd-place thread](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten) that their own models sat at about 0.78 to 0.79 private after "a couple of months" of tuning, before BirdNET went in. From there to 0.8527 is roughly ${+0.06}$, and no modelling trick on this page is worth that much.

### What the training repository shows

The [repository](https://github.com/Selimonder/birdclef-2022) carries the code, the fold file and pretrained weights, but **no licence file**, so what follows is paraphrase and pseudocode rather than a copy. It is a different branch from the writeup: `5folds.sh` trains exactly the `cls_nf0_v3` classifier the notebook loads.

| Setting | `cls_nf0_v3` |
|---|---|
| Input | 15-second crop, split into three 5-second pieces |
| Front end | 32 kHz, FFT 2048, hop 320, 128 mels, 50 to 14,000 Hz, dB, then ${(x+80)/80}$ |
| Network | `eca_nfnet_l0`, last feature map, GeM pooling ($p=3$, learnable), linear head, 21 classes; dropout 0.5, drop-path 0.2 |
| Optimiser | AdamW ${7 \times 10^{-4}}$, weight decay 0.01, cosine to ${10^{-5}}$, 20 epochs, batch 16, mixed precision, gradient clip 5 |
| Loss | plain BCE (the other configs add per-species positive weights or a soft sensitivity/specificity term) |
| Sampling | weight ${\sqrt{N / n_{\text{species}}}}$; waveform mixup with probability 0.5 |
| Data | 1,270 rows (992 from 2022, 278 from 2021), 5 folds, 21 species, `maupar` cut into five |

The mechanism worth copying is how 15 seconds go in while the model still "thinks" in 5-second units. As pseudocode, following [the classifier file](https://github.com/Selimonder/birdclef-2022/blob/main/zoo/classifiers.py):

```python
# pseudocode, training path
crops = reshape(wave_15s, (batch * 3, five_seconds))  # three pieces per file
fmap  = backbone(mel(crops))                          # (batch*3, channels, time, freq)
fmap  = concat_along_time(fmap, groups_of=3)          # (batch, channels, 3*time, freq)
logit = linear(gem_pool(fmap))                        # one answer per 15 s file
```

Line 1 turns one long crop into three short ones, so the convolutions see exactly the length they will see at inference. Line 3 stitches the three feature maps back together before pooling, so one weak label ("this file has an iiwi") can be satisfied by whichever third contains the bird. At inference the reshape is skipped and the model simply reads 5 seconds. It is the writeup's idea (long context, short answer) reached by a second route.

Two details in the code are worth knowing before reusing it. The dataset class overwrites the augmentation set in training mode, so the wider augmentations that the `v3` config asks for (noise at 0 to 40 dB, gain, time shift, low-pass) are never applied; what runs is background noise at 0 to 3 dB from `ff1010bird` no-call clips, 2021 soundscapes and aircrowd-2020 noise. And the checkpoint metric printed as "TPR/TNR" is computed by [two functions](https://github.com/Selimonder/birdclef-2022/blob/main/training/losses.py) that return ${TP/(TP+FP)}$ and ${TN/(TN+FN)}$, which are **precision** and negative predictive value, on the first 5 seconds of each file at a fixed 0.5. The model that won was therefore selected by a validation number that did not measure what the leaderboard measured, and was rescued by a threshold chosen on the leaderboard.

### BirdNET, the licence and the objection

The permission came late. ivanpan opened [issue 40](https://github.com/kahst/BirdNET-Analyzer/issues/40) on May 18. On May 23, five hours before the eventual yes, the host's first answer was that using it was "no, definitively not" allowed and would mean disqualification; later that afternoon he said the non-commercial clause would not be enforced for BirdCLEF. The deadline was May 24 at 23:59 UTC. In the [2nd-place thread](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten), several competitors (Psi, Giba and CPMP among them) objected that BirdNET was built partly on Macaulay Library audio that competitors had been told not to use. The host, Stefan Kahl, answered that BirdNET was not trained on the test data, that with competition data alone it "probably would not score in the top 10", and that he would have restricted it had he foreseen this.

**Assessment.** The winning margin over the best BirdNET-free team is 0.0401, and the linked blend gives BirdNET three quarters of the weight, so the host's model carries most of this result. The team's own craft is still real: 0.0089 over BirdNET alone, plus the only route to `aniani`. The 15-second training is cheap, general and worth copying for any weakly labelled audio; the first-stride change has no ablation and should be treated as a hunch; the validation metric is a warning. What does not transfer is the decisive ingredient, a domain model trained on data you are not allowed to have. In real work that is excellent news (use the pretrained domain model); in a competition it depends on a licence answer that can arrive on the last day.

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

### What the two notebooks do

The "post-processing" in the selected [BirdNET notebook](https://www.kaggle.com/code/leonshangguan/birdnet-inference) (current version 22; its header says version 18 was scored) turns out to be only a format conversion. BirdNET-Analyzer runs with `--overlap 0 --min_conf 0.9` on CPU, emits detections on 3-second segments, and a species is marked True for a 5-second row if one of its detections starts or ends inside that row. There is no smoothing and no model of the team's own.

The unselected [ensemble notebook](https://www.kaggle.com/code/leonshangguan/private-7-8-final-of-submission) is far more elaborate: 18 SED checkpoints over 152 classes, four mel resolutions, a flat mean of the framewise maximum, threshold 0.015.

| Backbone | Checkpoints | Mels, FFT, hop | Band (Hz) |
|---|---|---|---|
| `eca_nfnet_l0` | 5 | 128, 1024, 320 | 50 to 14,000 |
| `tf_efficientnetv2_m_in21k` | 5 | 64, 1024, 320 | 50 to 14,000 |
| `tf_efficientnet_b0_ns` | 3 | 256, 2048, 512 | 16 to 16,386 |
| `resnext50_32x4d` and one B0 | 5 | 384, 2048, 417 | 300 to 16,000 |

Its neighbour rule adds the previous and next window's above-threshold probabilities to the current window's, keeps the five species with the largest sums, and unions them with the window's own detections. No ablation is published for it. The writeup gives that ensemble 0.79 private and an estimated rank of 7 to 8 (the author's own later comment says 9).

**Assessment.** Eighteen checkpoints and about 8 GPU hours bought 0.79; one edited species list and under 2 CPU hours bought 0.8438. The lesson is not that ensembling failed but that both routes were limited by training domain, and only one of them had field audio behind it. Note the risk profile too: the BirdNET run fell about 0.07 from public to private, so its public rank of 1 overstated it, and the team could not have known that. As a transferable habit (search for a domain model, check label coverage, clear the licence in public) it is excellent. As a method it teaches nothing about modelling, and it depended on a ruling that reversed within a day.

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

### The ablations, including the ones published afterwards

The writeup and the [CLEF paper](https://ceur-ws.org/Vol-3180/paper-170.pdf) report a ladder, and the writeup was then updated with three more rows.

| Submission (public / private) | Public | Private |
|---|---|---|
| CNN, single fold, no augmentation | 0.7715 | 0.7278 |
| CNN, single fold, augmented | 0.7761 | 0.7359 |
| CNN ensemble (BCE) | 0.8327 | 0.7898 |
| SED, 4 folds, focal loss | 0.8339 | 0.7823 |
| Bird split: focal SED for rare, BCE CNN for common | 0.8532 | 0.8052 |
| Plus BCE SED on the common birds (selected, best public) | 0.8750 | 0.8126 |
| Safe submission, lower thresholds (selected) | 0.8556 | 0.8071 |
| Update: SED ensemble, BCE only | 0.8139 | 0.7563 |
| Update: CNN ensemble, BCE only | 0.8360 | 0.7678 |
| Update: SED ensemble, focal only | 0.8507 | 0.8135 |

![3rd place ablation chart of public and private scores, with the rows published after the deadline showing a focal-loss SED ensemble alone at 0.8135 private, above the selected 0.8126](/imgs/blogs/kaggle-birdclef-2022-solutions-16.webp)

The last row changes the reading. A **focal-loss SED ensemble on its own**, thresholded properly, scored 0.8135 private, above the selected split submission at 0.8126. The earlier rows that make the split look strong compare it with a 4-fold focal SED (0.7823) under different thresholds, so model family and threshold rule are confounded. The team's own update concludes that thresholds are needed to see a model's true level and states that the split "can bring 0.02-0.03" once they are set well; that is a claim without a row that isolates it. What the table does support: augmentation is worth about 0.008 on a single CNN, ensembling about 0.05, and focal loss on SED beats BCE on SED by 0.057 (0.8135 against 0.7563, with different member sets). The paper labels one more row differently: it reports the 0.8707 / 0.8274 run as lowering the rare-bird threshold from 0.05 to 0.03, while the writeup calls the same scores extra models that had not helped on the public board.

### What the code does at the end

The [final inference notebook](https://www.kaggle.com/code/asaliquid1011/birdclef2022-3rd-place-inference) shows the blend. The CNN side is eight entries with unequal weights (the largest, 12, is a 100-epoch 5-fold EfficientNetV2-S). CNN and BCE SED predictions are smoothed over time with the kernel ${[0.5, 1, 7, 1, 0.5]/10}$, the focal SED is not, and the 14 common birds get ${0.35 \cdot \text{CNN} + 0.65 \cdot \text{SED}}$ at 0.05 (skylark 0.35). The routing for the seven rare birds, abridged from the notebook (its licence field was not visible to us):

```python
bird_Focal = ['crehon','ercfra','hawgoo','hawhaw','hawpet1','maupar','puaioh']
...
targets = []
for idx in range(len(df_ens_Team)):
    if df_ens_Team['bird'][idx] in bird_Focal:
        targets.append(df_ens_Team['target_Focal'][idx])
    else:
        targets.append(df_ens_Team['target_NonFocal'][idx])
df_ens_Team['target'] = targets
```

The list names the rare birds; the loop walks every submission row; a rare bird takes the already-thresholded answer of the focal SED alone, every other bird takes the blended answer. The two families are never averaged for the same species, so the split is a hard switch, not a weighting.

![3rd place temporal smoothing: the kernel 0.5, 1, 7, 1, 0.5 over ten turns an isolated spike of 1.0 into 0.7 with small neighbours, checked against the 0.05 threshold](/imgs/blogs/kaggle-birdclef-2022-solutions-17.webp)

The kernel matters at a 0.05 bar: an isolated spike of 1.0 drops to 0.7, its neighbours rise to 0.1 (still True) and the windows two steps away to 0.05 (exactly at the bar). The writeup puts time smoothing at about +0.01 public with nothing on private.

### Code, budget, and where the code disagrees with the text

The [repository](https://github.com/dazzle-me/birdclef-2022-3rd-place-solution) holds the CNN half only and has no licence, so it is linked rather than quoted. It trains by folding a 30-second crop into six 5-second pieces for the backbone and unfolding the feature maps before pooling, the same move KDL made with three pieces. The hardware was one RTX 3090 with an i9-10940X and 64 GB of memory; from the log timestamps a single CNN fold took about 4.3 to 6.1 hours at 40 epochs and 6.8 hours at 100. SED training code and compute are not published.

Reading the configs against the writeup turns up differences worth knowing: the learning rate is 4e-4 in the configs we read, not 3e-4; two of the blended experiments train with pitch shift, which the writeup lists as not working; the blended CNN backbones are EfficientNetV2-S, B1, B3 and ResNet-34; and the loss is still weighted by the Xeno-canto rating. A writeup is a summary from memory; the configs are what ran.

**Assessment.** This is the most instructive solution because it published enough to be checked. The real sources of gain are a focal-loss SED, ensembling, and low per-species thresholds. The bird split is a sensible way to use two people's models, but the team's own later numbers say it was not needed to reach 0.813. It transfers as a diagnostic (compare out-of-fold behaviour by class size) more than as an architecture, and its fragility is that thresholds were tuned on a public board drawn from 16% of the test.

## 8. Ranks 4 to 9, and 11

### 4th: =( (vlomme)

A one-person team that reran its own [2020](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183269) and [2021](https://www.kaggle.com/competitions/birdclef-2021/discussion/243351) pipelines (the [public repository](https://github.com/vlomme/Birdcall-Identification-competition) holds the 2020 Cornell code, 265 classes, not a 2022 run; it has no licence file). The writeup is three lines of method: "First I train on all birds, then I finish training on 21", and use "a different lb threshold for each species". One fold scored 0.78 private. Pretraining on 152 species gives the 21-species finish good features even for a bird with five recordings. It also has the most pointed comment of the competition: "It's sad that a model trained on non-public data won".

The comment thread adds the mechanics. Vlomme kept **all layers trainable** during the 21-bird finish; swapping in a fresh 21-class head "didn't help much"; no 2021 weights were loaded, only ImageNet followed by an all-bird stage, which the author credits with less overfitting (ImageNet with faster convergence). The one snippet posted balances each epoch per species: draw 10 files with replacement if the species has fewer than 10, 30 if fewer than 30, otherwise 60.

![4th place epoch sampling: files drawn per species per epoch against files available, 10, then 30, then 60, so a two-file species is heard about five times per epoch and a 500-file species is cut to 60](/imgs/blogs/kaggle-birdclef-2022-solutions-18.webp)

That rule is a two-sided clamp. A species with two recordings is heard about five times per epoch; a species with 500 contributes 60, so it cannot dominate the batches. The 2020 code explains the rest of the style: no-bird segments deleted by hand from 20,000 files, contrast augmentation by raising the spectrogram to a power between 0.5 and 3, a 0.3 background label and random low-pass filtering.

**Assessment.** 0.8037 private with no external model is the best return on effort in the top 10, and most of it is accumulated skill from two earlier editions. The pretrain-then-finish schedule and the clamped sampler transfer to any long-tailed problem at no cost. The part that does not transfer is the per-species thresholds chosen on the leaderboard, for which no values are published, and no ablation separates any of these pieces.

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

The thread also shows how the backbones were wired: `convnext_tiny` was created through `timm` with `num_classes=0`, `global_pool=""`, one input channel and drop-path 0.1, turning a mel of shape (1, 1, 64, 500) into a (1, 768, 2, 15) feature map with no extra resizing. We found no repository or slides.

**Assessment.** The percentile rule is the part to take away, with its hidden assumption stated: a 90th percentile forces about 10% of windows True for every species, present or not. That is profitable under a metric where a false alarm is cheap and a missed rare bird is expensive, and harmful wherever precision matters. The hand cuts are cheap (files for minority classes only) and, like KDL's `maupar` split and UEMU & slime's 4 to 5 hours of segmenting, they suggest that a few hours of listening was a normal part of a top-6 entry. The SED ceiling of 0.72 is one person's result; 1st and 3rd made SED work, so read it as a tuning failure rather than a property of the method.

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

Two details come from outside the writeup. In the comments, shinmura0 says the per-species thresholds were found by **manual trial and error on the leaderboard**, and that "mainly, the threshold for the majority species was raised" (the example given adds 0.2 to skylark and six other common birds). And the public [augmentation notebook](https://www.kaggle.com/code/shinmurashinmura/birdclef2022-basic-augmentation), which may not be the final training code, shows the noise chain:

```python
augmenter = Compose([AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
                     AddGaussianSNR(p=0.5),
                     Gain(min_gain_in_db=-12, max_gain_in_db=12, p=0.5),
                     AddBackgroundNoise(sounds_path=noise_dir, min_snr_in_db=3, max_snr_in_db=30, p=0.5),
                     AddShortNoises(noise_dir)
                    ])
```

Each line is one corruption a field recorder would add: hiss, hiss at a set signal-to-noise ratio, a different microphone gain, pink or brown background at 3 to 30 dB, and short bursts. The same notebook places 3 seconds of audio at a random offset inside a silent 5-second buffer, so the call's position is randomised.

**Assessment.** The thresholds carry this solution (0.76 to 0.82 private across the last two steps of the staircase, after smoothing and TTA had cost 0.02), and they were fitted by hand on the board, so their private survival is partly luck. The human-verified clips are the durable part. The amount by which ThreshD lowers a threshold is not published, so it cannot be reproduced exactly.

### 7th: Iafoss, a different picture of sound

Iafoss jumped from 30th public to 7th private with the most unusual front end in the top 10: the **constant-Q transform (CQT)** instead of a mel spectrogram, settings `fmin=256`, `n_bins=160`, `bins_per_octave=27`, hop 250 at 32 kHz, then `log(64x + 1)`.

![The same synthetic chirp drawn at three pitches on a mel axis and on a constant-Q axis: on the CQT every octave gets 27 rows from 256 Hz to about 15.6 kHz, so the shape keeps its size when the pitch moves](/imgs/blogs/kaggle-birdclef-2022-solutions-11.webp)

A CQT gives every **octave** (a doubling of pitch) the same number of rows: 160 / 27 ≈ 5.9 octaves, from 256 Hz to about 15.6 kHz (our arithmetic). A call sung higher keeps its shape and slides up, which suits a convolution.

The model collapses the CNN feature map into a sequence (1,024 dimensions per step), adds a transformer layer, and ends in an attention head with sequence and clip outputs. Backbones were a semi-supervised pretrained ResNeXt50 and MiT-B2 (the SegFormer encoder). Four stages: pretrain on 2022 + 2021 and pseudo-label; retrain with [Rainforest](https://www.kaggle.com/c/rfcx-species-audio-detection/data) noise and a **segmentation loss** on the pseudo-labels; freeze the backbone and fine-tune on 2022 with √N sampling; repeat. Unscored species became one "unknown" class; focal loss γ = 1. Inference ran the whole file at once and cut the sequence into 5-second chunks, with "very low thresholds". One model scored 0.7971 private / 0.7859 public, two models 0.7964 / 0.7936. Using "more reasonable thresholds, capable of nocall separation" dropped the score "by ~0.05": the same recall lesson from another direction.

The comment thread is unusually frank about validation: "In this competition CV strategy for threshold identification doesn't exist", because of the gap between clean training clips and soundscapes and because nobody knew which species and windows are scored per file. Iafoss calibrated the threshold on the leaderboard, called that "a kind of cheating" that overstates the model, and judged models mainly by listening to and looking at their outputs on test audio. The attention head in the writeup forms the clip output as the softmax-over-time attention times the class scores, summed over time; the inference post-process instead softmaxes three times the attention **across classes** and multiplies by the sigmoid of three times the class scores, so that species compete for each moment. An idea left unbuilt was an ArcFace-style loss weighted along the sequence toward where the bird is expected.

**Assessment.** The CQT and the sequence model are the most original engineering in the top 10, but no ablation shows the CQT beating a mel spectrogram, so the jump from 30th to 7th cannot be credited to it. The segmentation loss on pseudo-labels is the transferable idea: it turns clip labels into time labels and then supervises time. A commenter reports this as a solo gold in 25 submissions, which if right makes it a cheap result in leaderboard probing for a competition where probing was the only calibration.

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

Kolya Forrat's partner repository, [published separately](https://github.com/ffs333/BirdCLEF_2022_8th_place) (notebooks only, no licence), adds three things the writeup leaves out. The global threshold is **0.0795**. The final ensemble is two groups averaged equally (seven step-2 folds plus three AST-front-end models, and three pseudo-label models), with the class-weight exponent 0.35 in the first group. And within each group the fold outputs are combined as the average of median and mean, then boosted per file:

```python
# pseudocode of the inference notebook's last step, per species and per file
if max(windows) > 2.5 * T:      # the file clearly contains this bird
    windows += 0.5 * T          # so give every window of the file a lift
answer = windows >= T           # T = 0.0795
```

![8th place file-level adder: when a species' peak in a file exceeds 2.5 times the threshold, half a threshold is added to all twelve windows and faint ones cross the line](/imgs/blogs/kaggle-birdclef-2022-solutions-19.webp)

This is shinmura0's ThreshD and Kakapoo's soundscape boost under a third name: three independent teams found that one confident detection should lower the bar for the rest of the minute. The published train notebook also disagrees with the writeup (15 folds with three of them trained, and a cap of 500 files per species, against a stated 7 folds and up to 300), so it may be a later variant.

**Assessment.** The class-count multiplier is a cheap, tuning-free substitute for per-species thresholds, which is how the author describes it in the comments. Its weakness is that it encodes "rare in training means shy at test", which is only partly true. Manual trimming and the confidence-filtered pseudo-labels are reported with public-board steps (0.77, 0.79, 0.81, 0.82), but each step changes several things, so no single trick can be priced.

### 9th: FLY, soft targets from the model's own ears

FLY combined an SED model on `tf_efficientnet_b5_ns` (5-second crops) with a mel CNN on `resnest50d_1s4x24d` (7-second crops) and trained in two rounds. The second round changed the labels.

![FLY's round-2 targets: the training target for a labelled bird depends on the round-1 out-of-fold probability, from 0.2 when the model hears nothing to 1.0 when it is confident, with a separate lane for secondary labels](/imgs/blogs/kaggle-birdclef-2022-solutions-13.webp)

A Xeno-canto label says "in this recording", not "in this crop", and a crop may hold only wind. So round 2 set each target from how loudly the out-of-fold ensemble heard the bird *in that crop*: for the primary label, 1.0 if the OOF score was above 0.5, 0.9975 above 0.1, 0.5 above 0.01, otherwise 0.2; for secondary labels 0.9975, 0.8, or 0.0025. Inference multiplied the two models' probabilities and set "the top 33% highest confidence score in the test set as True", a single global percentile. SED alone 0.76, CNN alone 0.77, product 0.79 private. Weighted averaging "does not bring much improvement".

The comments settle one detail: the "top 33%" is one cut over **all submission rows together**, ranked by confidence, not per species and not per clip. EfficientNet-B5 was chosen after trying B0, B4, B5 and B7 for the best match between validation and leaderboard. A [repository named for this solution](https://github.com/lee-gwang/BirdCLEF-2022-9th-solution) exists but holds only a README saying code is coming.

**Assessment.** The soft targets are the interesting part: they are a graded form of pseudo-labelling that never discards a label, only discounts it, and they can be copied into any weakly labelled task with one out-of-fold pass. The floor of 0.2 protects against the round-1 model simply being deaf to a rare bird. The inference rule is the fragile part. A global top third hands most of the positives to whichever species the model scores high, so a shy rare bird can receive none, which is the opposite of what the metric rewards. The product of the two models (0.79 private against 0.76 and 0.77) acts as an agreement filter; no ablation isolates the targets themselves.

### 10th: yuvaramsingh, no writeup but a probable repository

There is no writeup. There is a [repository](https://github.com/yuvaramsingh94/birdclif_2022) under an account name that matches the solo entrant's (our inference, not confirmed; no licence; last commits after the deadline, so it may not equal the submission). It describes two stages: a bird or no-bird detector trained on an open noisy-label dataset, then an SED model over all 152 species. The code is TensorFlow on TPU with a ResNet-50 from `tfimm`, 44.1 kHz audio, 128 mels, 10-second training crops, sigmoid focal loss, a peak learning rate of 5e-6, 20 epochs and 8 folds. The submission rule, as pseudocode:

```python
# pseudocode of the inference notebook's decision rule
keep = clips whose bird_score is above the 10th percentile
for species in scored_birds:
    answer[keep, species]  = prob[keep, species] > median(prob[all, species])
    answer[~keep, species] = False
```

![10th place decision rule: the tenth of clips the bird detector scores lowest are all False, and each species is True where it exceeds its own median over the test clips](/imgs/blogs/kaggle-birdclef-2022-solutions-20.webp)

Read it literally: for every species, roughly half of the surviving clips are True. No bird appears in half of all windows, so this is the recall-heavy metric pushed to its limit.

**Assessment.** If this is the submitted code, it shows how much score the metric gives away to aggressive positives, 0.7860 with a rule that ignores how confident the model is in absolute terms. It would be useless in a monitoring system. No scores per component are published, so the detector gate's contribution is unknown, and nothing here should be read as a confirmed method of the 10th-place team.

### 11th (taking rank 10's place): Kakapoo

Five 2021-2nd-place CNNs (`seresnext26t_32x4d`, `eca_nfnet_l0`, `seresnext50_32x4d`), each about 0.81 public; SpecAugment "worked really well". Then post-processing: a top-K **percentile threshold** (0.69 early, 0.78 for the ensemble, with 0.75 "even worked slightly better on the private"); a **shifted window**, `p = 0.5 p0 + 0.25 p_right + 0.25 p_left` with ±1.5-second shifts (an [Iafoss trick from 2021](https://www.kaggle.com/competitions/birdclef-2021/discussion/243343)); and a **per-soundscape boost** that raises a bird in every window of a file if it is 90th-percentile confident somewhere in it, the same intuition as shinmura0's ThreshD. Failures: waveform augmentation, ff1010 noise, rating filters, balanced class weights, co-occurrence, YamNet crop sampling.

![11th place shifted window: a call straddling a window edge gets 0.5 of the centred score plus 0.25 of each window shifted by 1.5 seconds, lifting a 0.2 to 0.275](/imgs/blogs/kaggle-birdclef-2022-solutions-21.webp)

The shift trick exists because the scoring grid is arbitrary: a call that straddles a 5-second boundary is halved in both windows, and reading the audio again 1.5 seconds earlier and later recovers it. In the comments the team adds that EfficientNet and EfficientNetV2 scored "much lower than the resnext backbones" for them and that blend weights were hard to tune with no soundscape validation set. No code repository was found; there is a [recorded talk](https://www.youtube.com/watch?v=MXZKNnuoQXw) by one member, which we list but did not watch.

**Assessment.** A clean, inexpensive inference stack on a reused baseline. The percentile (0.69 to 0.78, with 0.75 reported slightly better on private) is the lever, and it was tuned on the public board. The shift and file boosts carry over to any sliding-window detector: they cost a few extra forward passes and no training. Against the teams above it, what is missing is any treatment of the rare birds during training, which is consistent with balanced class weights appearing in their list of failures.

## 9. Every other writeup

Grouped by approach, each with its front end, model, labels and loss, augmentation, inference and reported effect, in its own numbers.

**The 2021 2nd-place CNN, reused.** [Ari + Enzo (17th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0-) ran the julian3833 pipeline (30-second clips cut into six 5-second parts) with five timm backbones (`eca_nfnet_l0`/`l1`, `tf_efficientnetv2_m_in21k`, `seresnext50_32x4d`, `resnest50d_4s2x40d`), primary plus secondary targets, no background noise or label smoothing, AdamW at 1e-3 for 25 epochs, 5 folds each, plain averaging. The one change they credit: **resizing spectrograms to 256 × 512**, "a boost of 0.01 in public and private". PCEN, 2021 data, an attention head, noise augmentations and SED did not help. [Golden birds (18th)](https://ceur-ws.org/Vol-3180/paper-161.pdf) published a CLEF paper instead (a best-working-note winner): the same six-part input at 128 mel bands, 22 SED models over 9 backbones, `tf_efficientnet_b0_ns` best single (0.7817 public / 0.7548 private), focal BCE, rating-weighted loss, and **selective mixup** that mixes scored birds into every batch ("boosted + 0.03"). Class-wise quantile thresholds gave the ensemble 0.7971 / 0.7733, which matches their 18th place.

Golden birds' paper is one of the few places a whole table of backbones is published, and it includes a BirdNET reference row:

| Model (18th place paper) | CV (micro-F1) | Public | Private | Post-processing |
|---|---|---|---|---|
| `tf_efficientnet_b0_ns` | 0.8745 | 0.7922 | 0.7240 | prior correction |
| `tf_efficientnet_b0_ns` | 0.8745 | 0.7817 | 0.7548 | class-wise quantiles |
| `eca_nfnet_l0` | 0.8761 | 0.7510 | 0.7387 | class-wise |
| `resnest50d` | 0.8822 | 0.7550 | 0.7372 | class-wise |
| `tf_efficientnet_b2_ns` | 0.8848 | 0.7277 | 0.7046 | class-wise |
| Ensemble | n/a | 0.7971 | 0.7733 | class-wise |
| Ensemble | n/a | 0.8359 | 0.7630 | prior correction |
| BirdNET | n/a | 0.85 | 0.78 | n/a |

Two readings. The highest validation score (B2, 0.8848) is among the worst on the leaderboard, so this CV carried almost no information. And the post-processing choice moves private by 0.03 on an unchanged model, more than most backbone swaps. The paper's [code](https://github.com/Choiuijin1125/bclef2022) is public, without a root licence; its README uses a penalty factor of 0.4 where the paper's figure is 0.8, and lists Conformer, frequency-dynamic convolution and HTS-AT as not working. The BirdNET row is given without its settings, and it is lower than the 2nd team's 0.8438 from the same model, so configuration mattered there too.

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
- **Pitch shift:** 3rd reports it for both families, although two CNN experiments in its blend train with it.
- **Species co-occurrence post-processing:** 6th, 11th, 34th.
- **The Xeno-canto rating as a filter:** 3rd, 11th, 17th (5th and 18th kept it as a loss weight).
- **Generic OOF pseudo-labels:** 34th, 50th, 65th; targeted ones (crop choice, segmentation targets, confidence filter, soft targets) helped 3rd, 7th, 8th, 9th.
- **Focal loss:** helped 3rd, 7th, 8th, 34th, 65th; hurt 70th and 571st.
- **"Reasonable" thresholds:** 7th lost about 0.05 with thresholds "capable of nocall separation". 3rd found 0.04 beat 0.05.

## 11. Lessons that transfer

1. **Under a recall-heavy metric, the threshold is the model's last layer.** shinmura0's threshold steps added 0.06 private; Iafoss lost 0.05 by raising them. Price a miss and a false alarm first.
2. **Decide per species.** Percentile thresholds (5th, 9th, 11th, 18th), group rules (3rd, 23rd), multipliers (8th) and boosts (6th, 19th) agree: a rare class's 0.15 can mean "yes".
3. **Compare models class by class, then check that the split is needed.** UEMU & slime's split beat both families by at least 0.0154 private at submission time, but a properly thresholded focal SED ensemble alone later scored 0.8135, above the selected 0.8126.
4. **Repetition is evidence.** Neighbour smoothing (2nd's unselected ensemble, 3rd, 5th, 6th, 11th) and once-found-lower-the-bar rules (6th ThreshD, 8th max adder, 11th soundscape boost) exploit the fact that birds call more than once in a minute.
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

Ranks and private scores come from the competition leaderboard; component scores come from each team's own writeup, paper or code.

**Competition**

- [BirdCLEF 2022 overview](https://www.kaggle.com/competitions/birdclef-2022)
- [Host recap](https://www.kaggle.com/competitions/birdclef-2022/discussion/327565)
- [Meet the host](https://www.kaggle.com/competitions/birdclef-2022/discussion/307941)
- [Best working note award](https://www.kaggle.com/competitions/birdclef-2022/discussion/333581)
- [Gold solution and code summary](https://www.kaggle.com/competitions/birdclef-2022/discussion/327744)
- [A Journey of Hand Labeling](https://www.kaggle.com/competitions/birdclef-2022/discussion/327065)
- [Xeno-canto](https://xeno-canto.org/)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | KDL | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet) | [repo](https://github.com/Selimonder/birdclef-2022) · [notebook](https://www.kaggle.com/code/ivanpan/fork-of-fork-of-cls-exp-1-870246-021187-967146) | - |
| 2nd | LeonShangguan | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten) | [BirdNET run](https://www.kaggle.com/code/leonshangguan/birdnet-inference) · [ensemble](https://www.kaggle.com/code/leonshangguan/private-7-8-final-of-submission) | - |
| 3rd | UEMU & slime | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution) | [repo](https://github.com/dazzle-me/birdclef-2022-3rd-place-solution) · [notebook](https://www.kaggle.com/code/asaliquid1011/birdclef2022-3rd-place-inference) | [paper](https://ceur-ws.org/Vol-3180/paper-170.pdf) |
| 4th | =( | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/4th-place) | [2020 code](https://github.com/vlomme/Birdcall-Identification-competition) | - |
| 5th | Common Kestrel | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution) | - | - |
| 6th | shinmura0 | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop) | [notebook](https://www.kaggle.com/code/shinmurashinmura/birdclef2022-basic-augmentation) | - |
| 7th | Iafoss | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution) | - | - |
| 8th | Kolya Forrat | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a) | [repo](https://github.com/ffs333/BirdCLEF_2022_8th_place) | - |
| 9th | FLY | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary) | [placeholder repo](https://github.com/lee-gwang/BirdCLEF-2022-9th-solution) | - |
| 10th | yuvaramsingh | no writeup | [probable repo](https://github.com/yuvaramsingh94/birdclif_2022) | - |
| 11th | Kakapoo | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/kakapoo-11th-place-solution) | - | [talk](https://www.youtube.com/watch?v=MXZKNnuoQXw) |
| 13th | BirdsStandWithUkraine | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s) | - | - |
| 15th | furu | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/furu-15th-place-summary) | - | - |
| 17th | Ari + Enzo | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0-) | - | - |
| 18th | Golden birds | - | [repo](https://github.com/Choiuijin1125/bclef2022) | [paper](https://ceur-ws.org/Vol-3180/paper-161.pdf) |
| 19th | pnq | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/pnq-19th-place-solution-single-cnn-model) | - | - |
| 23rd | bilzard | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/bilzard-23th-place-solution) | - | - |
| 34th | sqrt4kaido | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment) | - | [blog](https://sqrt4kaido.hatenablog.com/entry/2022/05/29/034449) |
| 43rd | Kinosuke | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/kinosuke-44th-place-solution) | - | - |
| 50th | Node | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/node-50th-place-solution) | - | - |
| 65th | Enemy PIDGEY | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/enemy-pidgey-used-sand-attack-65th-place-writeup-b) | - | - |
| 70th | Lovely Bird | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/lovely-bird-70th-place-solution) | - | - |
| 571st | thacrobatheskis | [discussion](https://www.kaggle.com/competitions/birdclef-2022/writeups/thacrobatheskis-571st-place-solution) | - | - |

**Code and earlier work**

- [Tattaka, BirdCLEF 2021 4th-place SED](https://www.kaggle.com/competitions/birdclef-2021/discussion/243293)
- [SETI Breakthrough Listen, first-stride trick](https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385)
- [ESC-50 dataset](https://www.kaggle.com/datasets/mmoreaux/environmental-sound-classification-50)
- [KDL classifier file](https://github.com/Selimonder/birdclef-2022/blob/main/zoo/classifiers.py)
- [KDL loss and metric file](https://github.com/Selimonder/birdclef-2022/blob/main/training/losses.py)
- [BirdNET-Analyzer licence issue 40](https://github.com/kahst/BirdNET-Analyzer/issues/40)
- [BirdNET project site](https://birdnet.cornell.edu/)
- [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer)
- [Kaerunantoka, use-2nd-label notebook](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0)
- [BirdCLEF 2021 2nd-place solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243463)
- [Cornell Birdcall 2020 solution](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183269)
- [Vlomme, BirdCLEF 2021 solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243351)
- [Julian3833, BirdCLEF 2021 2nd-place model notebook](https://www.kaggle.com/code/julian3833/birdclef-21-2nd-place-model-submit-0-66)
- [BirdCLEF 2021 2nd place, call/no-call classifier config](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place/blob/main/configs/pp_binary_ext3_1.py)
- [Hawaiian bird species external data notebook](https://www.kaggle.com/code/amandanavine/hawaiian-bird-species)
- [Happy Whale and Dolphin, human-in-the-loop method](https://www.kaggle.com/competitions/happy-whale-and-dolphin/discussion/319813)
- [Rainforest Connection Species Audio Detection data](https://www.kaggle.com/c/rfcx-species-audio-detection/data)
- [Iafoss, BirdCLEF 2021 shift trick](https://www.kaggle.com/competitions/birdclef-2021/discussion/243343)
- [Furu hand-label dataset](https://www.kaggle.com/datasets/syamoji141chan/birdclef2022-handlabel)
- [Labelling notebook](https://www.kaggle.com/code/syamoji141chan/birdclef2022-handlabelingnotebook/notebook)
- [Bilzard, author-grouped CV notebook](https://www.kaggle.com/code/tatamikenn/birdclef22-meta-sub-clip-60sec-group-by-author/notebook)
- [PaSST](https://github.com/kkoutini/PaSST)
- [STFT Transformer](https://github.com/jfpuget/STFT_Transformer)
- [SAM optimizer](https://github.com/davda54/sam)

**Papers**

- [Overview of BirdCLEF 2022 (Kahl et al., 2022)](https://ceur-ws.org/Vol-3180/paper-154.pdf)
- [One Step at a Time (Krishnan et al., 2022)](https://ceur-ws.org/Vol-3180/paper-168.pdf)
- [Motif Mining for BirdCLEF (Miyaguchi et al., 2022)](https://ceur-ws.org/Vol-3180/paper-171.pdf)
- [TUC Media Computing (Sampathkumar and Kowerko, 2022)](https://ceur-ws.org/Vol-3180/paper-174.pdf)
- [Swin SED](https://arxiv.org/abs/2202.00874)
- [CMO oversampling](https://arxiv.org/abs/2112.00412)
- [Asymmetric loss](https://arxiv.org/abs/2009.14119)

**Related posts on this blog**

- [How sound becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [The 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
