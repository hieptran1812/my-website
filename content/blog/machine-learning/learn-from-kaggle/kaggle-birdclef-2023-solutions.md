---
title: "Kaggle BirdCLEF 2023: the two-hour CPU clock and the data everyone else missed"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 19 published solution writeups from BirdCLEF 2023: 264 Kenyan bird species, a padded average-precision metric, a 2-hour CPU-only inference budget, and how the winners re-downloaded the data past a hidden 500-file cap, distilled a model too slow to submit, attended over pitch instead of time, and raced ONNX against OpenVINO."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "sound-event-detection", "knowledge-distillation", "pseudo-labeling", "onnx", "openvino", "spectrogram"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** BirdCLEF 2023 (March 7 to May 24, 2023, 1,189 teams, USD 50,000) asked: in each 5-second window of about 200 ten-minute soundscapes recorded near Lake Baringo in Kenya, how likely is each of **264 bird species** to be singing? Two rules were new: the metric became **padded cmAP**, an average precision with five free "correct" rows per species, and inference had to finish in **2 hours on CPU**. **Volodymyr won (private 0.76392)** with only three sound-event-detection models; his edge was data, because the training set's cap of exactly 500 files per species was a download bug. **griffith (2nd, 0.76369)** squeezed seven models into the clock with OpenVINO. **adsr (3rd, 0.76309)** pointed the attention head at pitch bands instead of time. The top three sat **0.00083 apart**. **The lesson:** when compute caps the model, the free gains are in the data and in the export.

![Rank 1 recipe strip: six slots from front end to inference, filled with the choices the Volodymyr writeup describes](/imgs/blogs/kaggle-birdclef-2023-solutions-2.webp)

This post covers every published solution of BirdCLEF 2023: **19 writeups found (17 on Kaggle, 2 as CLEF working notes only), all covered**, plus the organisers' overview paper. If you have never looked at a spectrogram, start with [how sound becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and the series opener, [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work). The previous year is in [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions).

## 1. The task by ear

Picture two recordings. In the first, a birder points a microphone at one bird. It is close, loud and alone. That is a **training sample**: a short *focal* recording from [Xeno-canto](https://xeno-canto.org/), the volunteer bird-sound archive, resampled to 32 kHz and tagged with the species the recordist was after (the **primary label**) and sometimes others heard behind it (**secondary labels**). The training set had more than 16,900 of these across 264 species.

In the second, a recorder strapped to a tree west of Lake Baringo runs unattended for ten minutes. Birds call from far away, species overlap, insects buzz, and every call carries an echo. That is a **test sample**: a *soundscape*. The organisers' [overview paper](https://ceur-ws.org/Vol-3497/paper-164.pdf) says 191 of them were annotated by Francis Cherutich, with "10,294 labels for 176 species".

![Sound card: a loud, clean training recording of one bird next to a 10-minute Kenyan soundscape strip, zoomed into one 5-second window where a faint, echoing target call is circled beside a higher-pitched second species (synthetic)](/imgs/blogs/kaggle-birdclef-2023-solutions-1.webp)

A **spectrogram** is a picture of sound: time runs left to right, pitch bottom to top, darkness means loudness. On the left of the sound card the bird's phrase is a crisp dark shape. On the right the same species is a pale smear with a tail, because distance drains energy and echo stretches each note. The job: for every 5-second window, output 264 probabilities, one per species, in a row keyed by `row_id` (soundscape id plus the window's end time).

In machine-learning terms this is **multi-label classification under domain shift**. *Multi-label* because two species can sing at once; *domain shift* because training audio (close, clean, one bird) differs from test audio (far, noisy, many birds). No Kenyan soundscapes were given for training, but past years' test soundscapes were on Zenodo, a source of real background.

## 2. What made it hard: a two-hour CPU clock

The overview paper names two changes from earlier years. One was the metric (section 3). The other was the **inference limit**: a CPU-only notebook, at most 120 minutes, GPU disabled, internet off, "to ensure that the developed models can run efficiently on modest compute resources". The organisers noted the side effect: "reducing the impact of ensembling".

![The CPU clock: 120 minutes shared across about 200 ten-minute soundscapes, about 24,000 five-second windows, about 0.3 seconds per window for the whole ensemble, and the speed-ups teams reported for ONNX, OpenVINO, TorchScript and batched loading](/imgs/blogs/kaggle-birdclef-2023-solutions-3.webp)

Do the arithmetic once and the competition makes sense. About 200 soundscapes of 10 minutes is about 2,000 minutes of audio, about **24,000 five-second windows**. Two hours is 7,200 seconds, so the whole ensemble gets about **0.3 seconds per window**, decoding and spectrogram included. Make each model 40% faster and about two-thirds more models fit.

So three words recur below: **ONNX**, **OpenVINO** and **TorchScript**, three ways to export a trained PyTorch network into a form a CPU runs faster. Teams disagreed about which was fastest.

The other difficulties are older: the **focal-to-soundscape gap** every BirdCLEF since [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) has had, and **imbalance**, with some species at hundreds of files and others at one.

## 3. The metric on a toy example

Average precision (**AP**) asks, per species: sort all test windows by your probability, highest first; how early do the real calls appear? **cmAP** is the mean AP over species, computed with scikit-learn's `average_precision_score(average='macro')`.

The catch: 264 species were scored but only 176 appear in the test labels. AP is undefined for a species with no true windows, and a species with one true window swings wildly on a single prediction. The [evaluation page](https://www.kaggle.com/competitions/birdclef-2023/overview/evaluation) fixes this with **padding**: before scoring, add **5 rows where every species is present and predicted 1.0** to both truth and submission. Those rows always sort first and always count as hits.

![Worked padded cmAP: eight windows and three species with five all-ones padding rows stacked on top; species A scores 0.917 before and 0.986 after padding, species B 0.333 and 0.958, species C (never present) undefined and 1.000; padded macro 0.981](/imgs/blogs/kaggle-birdclef-2023-solutions-4.webp)

Work it by hand. Species A has true windows predicted 0.9, 0.8 and 0.4, with a false alarm at 0.6 between them. Sorted, the hits land at positions 1, 2 and 4, so precision at each hit is 1, 1 and 3/4, and AP is 0.917. With five padding rows on top the hits land at 6, 7 and 9 behind five free hits, and AP is 0.986. Species B has one true window ranked third: 1/3 unpadded, (5 + 6/8) / 6 = 0.958 padded. Species C never sings: undefined unpadded, exactly 1.0 padded, for every team.

```python
# Illustrative toy, not a team's code: padded cmAP on 8 windows x 3 species.
import numpy as np
from sklearn.metrics import average_precision_score

truth = np.array([[1,0,0],[0,1,0],[1,0,0],[0,0,0],
                  [1,0,0],[0,0,0],[0,0,0],[0,0,0]])
pred  = np.array([[.90,.10,.05],[.60,.30,.10],[.80,.20,.02],[.20,.70,.10],
                  [.40,.10,.03],[.30,.05,.20],[.10,.40,.01],[.05,.02,.04]])

def padded_cmap(truth, pred, pad=5):
    ones = np.ones((pad, truth.shape[1]))
    return average_precision_score(np.vstack([truth, ones]),
                                   np.vstack([pred, ones]), average=None)

for name, ap in zip("ABC", padded_cmap(truth, pred)):
    print(f"species {name}: padded AP = {ap:.3f}")
print(f"padded cmAP = {padded_cmap(truth, pred).mean():.3f}")
```

```console
species A: padded AP = 0.986
species B: padded AP = 0.958
species C: padded AP = 1.000
padded cmAP = 0.981
```

Three consequences. The metric needs **no threshold**: unlike the F1 scores of 2021 and 2022, only the *order* of probabilities within a species matters. Scores are compressed: "even a baseline submission will get a relatively strong score", and the 88 absent species give everyone 1.0. And a blend can average raw outputs or ranks; 2nd place tested both.

## 4. The scorecard

![Top 10 private scores as dots with each team's public rank and move, the top three inside 0.00083, and the host's BirdNET 2.2 baseline at 0.664 on a full-scale strip](/imgs/blogs/kaggle-birdclef-2023-solutions-5.webp)

The public board used 35% of the test data, the private one 65%. The host's baseline, BirdNET 2.2 unchanged, scored 0.771 public and 0.664 private; the winner beat it by 0.10.

| Rank | Team | Private | Public rank | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | Volodymyr | 0.76392 | 2 | SED, ONNX | More Xeno-canto past the 500 cap | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y) |
| 2 | griffith | 0.76369 | 3 | SED + CNN, OpenVINO | Seven past designs in the clock | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-) |
| 3 | adsr | 0.76309 | 1 | SED, TorchScript | Attention over pitch; reverb | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-) |
| 4 | atfujita | 0.75688 | 4 | CNN, JIT | Distil a too-slow teacher | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) |
| 5 | Yevhenii Maslov | 0.75498 | 5 | SED, ONNX | 15 fold models, pseudo labels | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution) |
| 6 | anonamename | 0.75384 | 10 | CNN + BirdNET, ONNX | Frozen BirdNET embedding | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c) |
| 7 | MSU+YSDA+HSE | 0.75347 | 9 | CNN, OpenVINO | `sumix`, self-distillation | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d) |
| 8 | furu-nag | 0.75285 | 7 | CNN | YOLOv8 boxes, geographic mixup | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda) |
| 9 | Synergy | 0.75201 | 8 | CNN, OpenVINO | Four rounds, pseudo labels | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) |
| 10 | LeonShangguan | 0.74962 | 14 | SED, ONNX | Progressive mel pretraining | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution) |

Two terms first. A **SED model** (sound event detection) is a CNN that outputs a probability for every short time frame, then pools frames into one clip probability with learned **attention**, a weight per frame meaning "listen here". The **"2021 2nd-place CNN"** is the design the [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) runner-up published: train on long clips, predict on short ones, plain CNN head. Four of the top ten reused it.

## 5. The winning solution: Volodymyr

Volodymyr (Kaggle `vladimirsydor`) was part of KDL, the 2022 winners. His 2023 writeup, "Correct Data is All You Need", reports **294 experiments**, "half of them with 5 folds and half of them with full data training". [Code](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place) and the [inference notebook](https://www.kaggle.com/code/vladimirsydor/bird-clef-2023-inference-v1/notebook) are public.

### The intuition: count before you model

Volodymyr ran `value_counts()` on the labels and saw many species at exactly 500 files. Diagnosis: the Xeno-canto API returns results in pages and the dataset builder kept only the first 500-file page per species. Download properly and the common species get much more data: the fixed API "can hugely enrich our training dataset".

![The data fix: training files per species with many bars flat-topped at exactly 500 and dashed extensions after re-download (illustrative counts), and the sampling shares for species with 500, 50 and 5 files under plain sampling (90.1%, 9.0%, 0.9%) and under count to the power minus one half (71%, 22%, 7%)](/imgs/blogs/kaggle-birdclef-2023-solutions-6.webp)

### The mechanism, slot by slot

**Data and two stages.** The 2023 data, 2020 to 2022 competition data, 2020 extra data and fresh Xeno-canto downloads, deduplicated by author plus primary label. Stage 1 pretrains on **822 species** (every species with more than 10 samples); stage 2 tunes on the 264 scored ones with the same setup.

**Front end and backbones.** 5-second chunks as mel spectrograms (settings not listed), feeding three SED models: `eca_nfnet_l0`, `convnext_small_fb_in22k_ft_in1k_384` and `convnextv2_tiny_fcmae_ft_in22k_in1k_384`, ImageNet-pretrained image networks from `timm`.

**Labels and sampling.** Focal loss (cross-entropy that down-weights easy examples), 50 epochs, Adam, cosine schedule, batch 64. Then the line marked "SUPER IMPORTANT": each file is drawn with weight `(count / total) ** -0.5`. In the figure, species with 500, 50 and 5 files are drawn 90.1%, 9.0% and 0.9% of the time under plain sampling, and 71%, 22% and 7% with the weights: the rare species is seen eight times more often, yet the common one still dominates, so the model does not forget it.

```python
# Illustrative toy, not the 1st-place code: inverse-square-root class sampling.
import numpy as np

counts = np.array([500, 50, 5])           # files per species
w_file = (counts / counts.sum()) ** -0.5  # weight of one file, as in the writeup
share = counts * w_file / (counts * w_file).sum()
print("plain share of draws: ", np.round(counts / counts.sum(), 3))
print("weighted share:       ", np.round(share, 3))
```

```console
plain share of draws:  [0.901 0.09  0.009]
weighted share:        [0.706 0.223 0.071]
```

**Augmentation.** OR-mixup at 0.5 (sum two clips and label both species present), background noise cut from no-call stretches of past soundscapes on Zenodo, a random equaliser, and SpecAugment time and frequency masks.

**Head and inference.** Clip probability = `0.75 x attention-pooled + 0.25 x max over frames`; models combined by `(pred ** 2).mean(axis=0) ** 0.5`, a root-mean-square rather than a mean.

![SED head on one 5-second window: a per-frame probability curve, attention weights that peak where the call is, the attention-pooled value, the max, and their 0.75/0.25 mix; inset: three model probabilities 0.9, 0.2 and 0.1 average to 0.40 plainly and 0.54 by root-mean-square (illustrative numbers)](/imgs/blogs/kaggle-birdclef-2023-solutions-7.webp)

Why blend attention and max? Our reading, not the writeup's: attention is a soft average that can dilute a short call, max catches the loudest frame but also the loudest noise, and 75/25 keeps the stable average with a little of the spike. The RMS does the same across models: 0.9, 0.2 and 0.1 average to 0.40 but have an RMS of 0.54, so a confident model pulls harder. The writeup calls these "marginal improvements", then adds "it is was a matter of first 3 places". With a 0.00023 margin over second, it was.

Final submission: three models in ONNX, which "improved the inference time slightly"; a week of quantisation brought "no success"; OpenVINO was not tried. CV 0.9083, public 0.84444, private 0.76392.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Many species at exactly 500 files | API bug kept only the first page | Re-download; add 2020 to 2023 data, filter to 2023 species | not stated | Extra data in the final stage |
| 2 | Pretraining stopped helping LB after extra data (still helped CV) | Duplicates made it dirty | Dedup by author + label, keep species with more than 10 samples | "one position up" public, "two positions up" private | Keep two-stage training |
| 3 | cmAP has no threshold | Plain CV will track LB | Stratified 5-fold, fold scores averaged, not out-of-fold | CV 0.9083 vs public 0.84444; "rank correlation was pretty good" | Tune on CV, retrain on full data |
| 4 | 500 files vs 1 | Inverse-sqrt sampling helps rare species | `(counts / counts.sum()) ** (-0.5)` | not stated | Used in every stage |
| 5 | 2-hour CPU limit | Export or quantise | ONNX; a week of quantisation | ONNX "slightly" faster; quantisation "no success" | 3 SED models in ONNX |
| 6 | Need background diversity | Zenodo no-call is realistic noise | vs 2021 noise and ESC-50 | Those two "did not work"; no numbers | Zenodo only |
| 7 | Small tweaks left | Better time and model aggregation | RMS blend; 0.75 attention + 0.25 max | "marginal improvements" | Kept |

Row 2 holds the writeup's most reusable sentence: "don't forget to revisit even rejected hypotheses". Pretraining was rejected, then came back once the data under it was clean.

**Did not work for him:** pretraining on all of Xeno-canto, a 32 kHz-or-better quality filter, longer chunks, coloured noise, CQT and LEAF front ends, gentler fine-tuning, a loss on both attention and max outputs, deep supervision, other mixup strengths, ECAPA-TDNN and other transformers, and the 2021 2nd-place model. One conflict: the overview paper says he trained "on longer 30-second segments"; the writeup says 5-second chunks and lists longer ones as a failure. We follow the writeup.

## 6. Second place: griffith, seven models inside two hours

Lihang Hong (griffith) built the opposite: a wide ensemble of proven designs, fitted to the clock by engineering. See the [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), the CLEF [working note](https://ceur-ws.org/Vol-3497/paper-172.pdf), [GitHub](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution) and the kernel [OpenVINO is all you need](https://www.kaggle.com/code/honglihang/openvino-is-all-you-need).

### The idea: borrow the past, then buy time

"I spent a lot of time gathering the solution shared by the top teams in the past competitions." The ensemble: **three SED models** (`tf_efficientnetv2_s_in21k`, `seresnext26t_32x4d`, `tf_efficientnet_b3_ns`) on 10-second clips, and **four 2021 2nd-place CNNs** (`tf_efficientnetv2_s_in21k`, `resnet34d`, `tf_efficientnet_b3_ns` on 15 seconds, `tf_efficientnet_b0_ns` on 20). Each had its own mel settings (64 to 128 bands, hop 320 to 627), a cheap way to make seven models hear differently. A detail worth copying: the SED models see 10 seconds but the head reads only the **centre 5 seconds** of the feature map, so context comes free and judgment stays on the scored window.

### The mechanism

**Data.** 2020 to 2023 competition data, 2020 extra data and Xeno-canto, including files where a 2023 species is only in the background.

**Training.** Pretrain on 834 species, fine-tune on 264; each stage CrossEntropy first, then `BCEWithLogitsLoss(reduction='sum')` ("gives better score"), two models left on CE for diversity; sampling pushed toward uniform species; a Colab A100. **Augmentation** was the broadest in the top three: Gaussian and pink noise, gain, six no-call background sets, pitch and time shift, masks, OR-mixup on waves, mixup on spectrograms, lowered upper frequencies, and **self-mixup**: cut a 60-second background-only recording into six 10-second pieces and sum them into one dense background.

![2nd place ablation on one SED model: CV, public and private cmAP across five steps (baseline, more audio, more background noise, OR-mixup, class-balanced sampling); CV falls while the leaderboard rises; side bars compare raw-logit averaging (0.84 / 0.76) with rank averaging (0.83 / 0.75)](/imgs/blogs/kaggle-birdclef-2023-solutions-8.webp)

The working note's ablation on one SED EfficientNetV2-S shows what each ingredient bought on private: 0.71667 baseline, 0.72584 with more audio, 0.73047 with more background noise, 0.73141 with OR-mixup, 0.73008 with class-balanced sampling. Now look at the CV line: it *falls* from 0.86741 to 0.85610 while private climbs. "CV does not show correlation with LB", so CV became a guardrail. Background noise also helped the SED models but hurt the CNNs.

**Inference.** PyTorch to ONNX to OpenVINO cut time "about 40%" (the paper says about 45%); `eca_nfnet_l0` would not convert because its convolutions call batch norm in training mode. Seven models were blended by weighted average of **raw logits** (0.84 public / 0.76 private) rather than ranks (0.83 / 0.75), knowingly, "to have a gamble". "That is the magic of ensembling 7 models."

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Past solutions are reusable | Top-team tricks transfer | Rebuilt SED and 2021 CNN pipelines | not stated | Two families |
| 2 | eBird could add data | Allowed as external | Asked the host | Not public | Xeno-canto only |
| 3 | Pseudo labels may hide missed no-calls | Hand labels would clean them | About 1,800 records labelled by ear | "did not see improvement" | Dropped |
| 4 | Loss affects convergence | CE faster, BCE better | CE then BCE | not stated | CE then BCE |
| 5 | 2-hour CPU limit | OpenVINO is faster | Convert to OpenVINO | "about 40%" | 7 models in OpenVINO |
| 6 | How to blend? | Ranks principled, logits maybe better | Logit vs rank average | 0.84/0.76 vs 0.83/0.75 | Logits |
| 7 | CV does not track LB | Changes that keep CV are safe | Tune on LB, watch CV | not stated | CV as guardrail |

**Where griffith disagreed with the winner.** Volodymyr trusted CV; Hong could not. Their validation designs differed (whole clips vs the first 60 seconds), our untested guess at why. And they bet on opposite ends of the clock: three models and more data versus seven models and a faster runtime, finishing 0.00023 apart. **Did not work:** contrast augmentation, EMA, BirdNET, neighbour-window logit adjustment, the Q-transform, hand labelling.

## 7. Third place: adsr, attention across pitch

Mario Lasseck (adsr) led the public board and finished third. His [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-) and [working note](https://ceur-ws.org/Vol-3497/paper-175.pdf) won one of two USD 2,500 working note awards; the [inference notebook](https://www.kaggle.com/mariotsaberlin/bc23-3rd-place-solution-refactored) and an [extended Xeno-canto metadata dataset](https://www.kaggle.com/datasets/mariotsaberlin/xeno-canto-extended-metadata-for-birdclef2023) are public.

### The idea: two birds at once differ in pitch

Two choir singers start on the same beat. A microphone that tracks only *when* hears one event; an ear that also tracks *how high* hears two. A standard SED head is the first kind: one attention weight per time frame. Lasseck noted that simultaneous species often sit in different frequency bands, so he made attention run over **frequency bands**. The implementation is almost a joke: **rotate the mel spectrogram 90 degrees** before a standard SED network, and the same attention code now weighs pitch bands.

![Frequency attention on a synthetic 5-second spectrogram with two birds calling at the same time at different pitches: attention over time merges them into one peak, attention over pitch bands on the rotated mel gives two separate peaks; private cmAP 74.246 for frequency attention vs 74.002 for time attention](/imgs/blogs/kaggle-birdclef-2023-solutions-9.webp)

His reason: "it can help to distinguish species vocalizing at the same time but with different pitch". The note's Table 3: frequency attention 74.246 private (cmAP in percent) against 74.002 for time attention. (The overview paper says "over time"; we trust his own paper.)

### The mechanism

**Front end and labels.** 32 kHz, 5-second chunks, n_fft 2048, hop 512, 128 mel bands from 40 to 15,000 Hz, scaled to 0 to 255 as a 3-channel image. One run on **659 classes** (all 2021 and 2023 species plus "nocall"), background species at 0.3, pseudo labels adding up to 8 species per chunk, output cut to 264 at the end. No pretrain-then-finetune.

**Where to cut the 5 seconds.** A long focal file is mostly silence between calls, so a random chunk may hold no bird while still labelled with one. Lasseck weighted chunk positions by RMS energy and by an earlier model's pseudo-label probability: 71.553 unweighted, 71.786 with 75% RMS and 25% pseudo label, and 73.010 at 45% and 15% alongside other changes.

**Reverb, the domain-shift trick.** Soundscape birds are weaker, more reverberant and short of high frequencies, so he added echo on purpose: with 20% probability, convolve the audio with an impulse response from a reverb plug-in, dry/wet mix 0.2 to 1.0. An *impulse response* is a room's recorded answer to one click; convolving a clean call with it places the call in that room.

![Reverb augmentation on one synthetic call: the clean focal recording, the same call with reverb from an impulse response, and how a distant soundscape call looks (weaker, smeared tail, fewer highs); private cmAP 73.733 before and 74.246 with reverb](/imgs/blogs/kaggle-birdclef-2023-solutions-10.webp)

Table 3 puts reverb at 73.733 to 74.246. Around it sat cyclic shift, random filters, three kinds of mixup, pitch shift, time stretch and coloured noise. Backbones: `tf_efficientnet_b0_ns` and `tf_efficientnetv2_s_in21k`; ResNet-50 had the best private single score (0.7482) but was not selected, visible only after the deadline.

**Inference: speed over diversity.** CPU speed varied between Kaggle machines and submissions timed out. First fix: a timer that stops at about 118 minutes and masks what is unfinished. Better fix: compute the mel spectrograms **once**, keep them in RAM and feed every TorchScript model the same input. Capacity rose from 3 models to "at least 7" (for example 4 x B0 + 3 x V2-S). ONNX and OpenVINO gave "speed up was only achieved for small batch sizes"; the overview paper attributes that to OpenVINO's vector instructions working across the batch.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Simultaneous species sit in different bands | Band attention separates them | Rotate the mel 90 degrees | 74.246 vs 74.002 private | Core architecture |
| 2 | Soundscape birds are far | Distance can be simulated | Impulse-response reverb, 20% | 73.733 to 74.246 | Kept |
| 3 | Speed varies; timeouts | Timer, then shared inputs | Mask at 118 min; precomputed mels + TorchScript | 3 models to "at least 7" | Speed over diversity |
| 4 | Many backbones | Small nets win on speed | ResNets, EfficientNets, others | V2-S 0.74104; ResNet-50 0.7482 unused | B0 + V2-S |
| 5 | Pretrain-then-finetune is common | not stated | Fine-tune on 2023 species only | "did not work well enough" | One run, 659 classes |
| 6 | ONNX/OpenVINO popular | They would help | Converted | Only small batches faster | TorchScript |

**Where adsr disagreed with the top two.** No pretraining, no ONNX or OpenVINO; the effort went into the input: where to cut, how to fake distance. His best possible ensemble (0.76365, 5 x B0 + 3 x V2-S) would also have been third. **Did not work:** model soup, MultiLabelSoftMarginLoss, knowledge distillation, neighbour-window or file-level post-processing, weighted ensembling.

## 8. Ranks 4 to 10

### 4th: atfujita, distilling the teacher you cannot submit

Google's **Bird Vocalization Classifier** on Kaggle Models was strong but too slow for 2 hours on CPU. Atsunori Fujita's [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) used it as a **teacher**: its answers computed once, offline, then imitated by a fast student. An apprentice learns not only "robin" but the master's hesitation, "mostly robin, a bit like a thrush", which a one-hot label throws away.

Mechanically the loss is `0.1 x BCE(student, label) + 0.9 x KL(student, teacher)`, where **KL** (Kullback-Leibler divergence) measures how far one probability spread is from another. Teacher logits are divided by a **temperature** T = 20 (5, 10 and 30 also tried), which flattens the spread so the small "a bit like a thrush" values become learnable. Following ["A good teacher is patient and consistent"](https://arxiv.org/abs/2106.05237), training runs long: up to 400 epochs.

![Knowledge distillation: a one-hot label next to teacher probabilities for illustrative logits 4, 2, 0.5 and -1 at T = 1 (0.853, 0.115, 0.026, 0.006) and T = 20 (0.284, 0.257, 0.238, 0.221); the loss 0.1 x BCE + 0.9 x KL; and the real staircase from 0.70782 to 0.75688 private with distillation adding 0.0197](/imgs/blogs/kaggle-birdclef-2023-solutions-11.webp)

The cleanest ablation of the competition (public / private): base 0.80603 / 0.70782; **+ distillation 0.82073 / 0.72752**; + Xeno-canto 0.82905 / 0.74038; + pretraining on 2021 and 2022 0.8312 / 0.74424; + 4-model ensemble 0.84019 / 0.75688. Distillation alone: +0.0147 public, +0.0197 private. Students: four `eca_nfnet_l0` 2021-style CNNs with different front ends (128 mels; 128 with balanced sampling; PCEN, a loudness normalisation that suppresses steady background; 64 mels), 20-second random clips, Zenodo and ESC-50 noise, mixup at 1.0 ("better than 0.5"), 9 to 12 hours each on one RTX 3090. PyTorch JIT, "total 110min". [Code](https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes). **Did not work:** focal loss, other backbones and optimisers, CQT, a stride-1 first layer, distilling without pretraining.

### 5th: Yevhenii Maslov, fifteen fold models in parallel threads

The most standard recipe in the top ten, done carefully ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution), [code](https://github.com/yevmaslov/birdclef-2023-5th-place-solution)). SED models from the 2021 4th-place design on `tf_efficientnet_b1_ns`, `b2_ns`, `b3_ns` and `tf_efficientnetv2_s_in21k`; primary and secondary labels, each sample's BCE weighted by its Xeno-canto quality rating; pretrain on 2021 and 2022, then 40 epochs on 2023 with AdamW at 5e-4; 4 folds plus a full-data model. Augmentation: waveform mixup at 1.0, one of white, pink or brown noise, ESC-50 or no-call at 0.5, two time masks and one frequency mask. Some models were fine-tuned on **pseudo labels** (the model's own confident predictions fed back as targets); the best single, with hard pseudo labels on Xeno-canto, scored 0.81836 / 0.72714 in a 10-minute submission. Inference: 15 fold models in ONNX Runtime spread across cores with `ThreadPoolExecutor`.

### 6th: anonamename, BirdNET as a second opinion

BirdNET, the Cornell Lab's own classifier, set the host baseline. This [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c) uses its **embedding**, the vector BirdNET computes just before its last layer, a summary of "what this sounds like" in BirdNET's terms, **concatenated** with the output of a 2021-style CNN (`eca_nfnet_l1` or `seresnext26t_32x4d`), then linear layers.

![BirdNET embedding: the 5-second spectrogram goes to the CNN and its first 3 seconds go to frozen BirdNET V2.2; the two feature vectors are concatenated, then linear layers, then 264 outputs; private / public 0.71 / 0.80, then 0.74 / 0.82 with BirdNET and augmentation, then 0.75 / 0.83 with oversampling and a 2-model ensemble](/imgs/blogs/kaggle-birdclef-2023-solutions-12.webp)

BirdNET listens in 3-second windows, so it gets the first 3 seconds of each 5; V2.2 beat V2.3 on CV. Labels: primary 0.9995, secondary 0.4 or 0.5. Oversampling to 20 files per class, plus reverb copies of rare classes (effect "minimal"). Staircase (private / public): 0.71 / 0.80, then 0.74 / 0.82 with BirdNET and augmentation, then 0.75 / 0.83 with oversampling and a 2-model ONNX blend. They found OpenVINO no faster than ONNX, contradicting 2nd place. **Did not work:** background noise, MFCC, CQT, taxonomic family features.

### 7th: MSU+YSDA+HSE, mixing sounds by loudness

"`sumix` augmentation did all the work", says the [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d). `sumix` adds two **waveforms** at random volumes, like two birds near one microphone, and scales each clip's label by how loud it is in the mix, with mixing percentages bounded by `min_percent=0.3` and `max_percent=1.0`. A loud bird gets a confident label, a quiet one a hesitant label.

<figure class="blog-anim">
<svg viewBox="0 0 960 400" role="img" aria-label="sumix augmentation: two synthetic bird clips, one low-pitched and one high-pitched, are added at changing volumes; the mixed spectrogram shows each call darker or paler as its volume changes, and the two label bars rise and fall with the volumes" style="width:100%;height:auto;max-width:900px">
<style>
.sx-frame{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.sx-a{fill:none;stroke:var(--accent,#6366f1);stroke-width:5;stroke-linecap:round}
.sx-b{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:5;stroke-linecap:round}
.sx-hd{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.sx-tx{font:500 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.sx-big{font:700 22px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.sx-ga{font:700 16px ui-sans-serif,system-ui;fill:var(--accent,#6366f1)}
.sx-gb{font:700 16px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.sx-ba{fill:var(--accent,#6366f1)}
.sx-bb{fill:var(--text-secondary,#6b7280)}
@keyframes sx-show{0%{opacity:1}30%{opacity:1}34%{opacity:0}97%{opacity:0}100%{opacity:1}}
.sx-f{opacity:0;animation:sx-show 12s linear infinite}
.sx-f1{animation-delay:0s}
.sx-f2{animation-delay:4s}
.sx-f3{animation-delay:8s}
@media (prefers-reduced-motion:reduce){.sx-f{animation:none;opacity:0}.sx-f2{opacity:1}}
</style>
<text class="sx-hd" x="40" y="30">sumix: add two waveforms at random volumes, scale each label by its volume (synthetic; values illustrative)</text>
<text class="sx-tx" x="40" y="62">clip A (low call)</text>
<rect class="sx-frame" x="40" y="72" width="230" height="110"/>
<path class="sx-a" d="M60 160 q20 -14 40 0 M130 160 q20 -14 40 0 M200 160 q20 -14 40 0"/>
<text class="sx-tx" x="40" y="222">clip B (high call)</text>
<rect class="sx-frame" x="40" y="232" width="230" height="110"/>
<path class="sx-b" d="M75 262 l30 -12 M150 262 l30 -12 M215 262 l30 -12"/>
<text class="sx-big" x="330" y="215">+</text>
<text class="sx-tx" x="420" y="62">mixed clip (pitch up, time right)</text>
<rect class="sx-frame" x="420" y="72" width="300" height="270"/>
<text class="sx-tx" x="770" y="62">training labels</text>
<line x1="770" y1="320" x2="930" y2="320" stroke="var(--border,#d1d5db)" stroke-width="1.5"/>
<text class="sx-tx" x="785" y="342">A</text>
<text class="sx-tx" x="875" y="342">B</text>
<g class="sx-f sx-f1">
<text class="sx-ga" x="285" y="132">x0.9</text>
<text class="sx-gb" x="285" y="292">x0.3</text>
<path class="sx-a" opacity="0.9" d="M450 280 q25 -18 50 0 M540 280 q25 -18 50 0 M630 280 q25 -18 50 0"/>
<path class="sx-b" opacity="0.3" d="M465 130 l40 -16 M560 130 l40 -16 M650 130 l40 -16"/>
<rect class="sx-ba" x="770" y="140" width="50" height="180"/>
<rect class="sx-bb" x="860" y="260" width="50" height="60"/>
<text class="sx-ga" x="776" y="130">0.9</text>
<text class="sx-gb" x="866" y="250">0.3</text>
</g>
<g class="sx-f sx-f2">
<text class="sx-ga" x="285" y="132">x0.6</text>
<text class="sx-gb" x="285" y="292">x0.6</text>
<path class="sx-a" opacity="0.6" d="M450 280 q25 -18 50 0 M540 280 q25 -18 50 0 M630 280 q25 -18 50 0"/>
<path class="sx-b" opacity="0.6" d="M465 130 l40 -16 M560 130 l40 -16 M650 130 l40 -16"/>
<rect class="sx-ba" x="770" y="200" width="50" height="120"/>
<rect class="sx-bb" x="860" y="200" width="50" height="120"/>
<text class="sx-ga" x="776" y="190">0.6</text>
<text class="sx-gb" x="866" y="190">0.6</text>
</g>
<g class="sx-f sx-f3">
<text class="sx-ga" x="285" y="132">x0.35</text>
<text class="sx-gb" x="285" y="292">x1.0</text>
<path class="sx-a" opacity="0.35" d="M450 280 q25 -18 50 0 M540 280 q25 -18 50 0 M630 280 q25 -18 50 0"/>
<path class="sx-b" opacity="1" d="M465 130 l40 -16 M560 130 l40 -16 M650 130 l40 -16"/>
<rect class="sx-ba" x="770" y="250" width="50" height="70"/>
<rect class="sx-bb" x="860" y="120" width="50" height="200"/>
<text class="sx-ga" x="773" y="240">0.35</text>
<text class="sx-gb" x="866" y="110">1.0</text>
</g>
<text class="sx-tx" x="40" y="385">7th place (MSU+YSDA+HSE): sumix(min_percent=0.3, max_percent=1.0) with probability 1, before mel mixup and cutmix</text>
</svg>
<figcaption>sumix adds two clips at random volumes and lets each label follow its clip's volume, so the model learns that a quiet bird in a busy recording is still a bird, just a less certain one (illustrative volumes and labels).</figcaption>
</figure>

On top came concatmix, mel mixup Beta(1.5, 1.5) and cutmix. Backbones: `rexnet150` and `efficientnet_b2`, plus "-time" variants with a multi-head self-attention head. Training: AdamW at a constant 1e-3, EMA 0.999, 200 epochs, one A100. Then **self-distillation**: a same-architecture student learns from a trained teacher with `0.33 BCE + 0.34 KL(s || t) + 0.33 KL(t || s)`. 19 models in OpenVINO; five `rexnet150-time` alone scored 0.75151 private, the final 0.75347. Their failure list is the most contrarian: pretraining, any noise, LR schedulers, focal loss, weighted samplers, SpecAugment.

### 8th: furu-nag, augmentation from three directions

This [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda) pulls information from outside the label. **Where the sound is:** a YOLOv8 detector, trained on Zenodo annotations to box calls on a spectrogram, picks crop offsets that contain a call and steers frequency masking. **Where the bird lives:** **geographic mixup** mixes recordings whose latitude and longitude match to two decimals, a plausible local chorus. **Who sings together:** "resonance" mixup pairs species by collaborative filtering, the recommender trick "people who liked X also liked Y" turned into "species recorded with X".

![8th place: synthetic spectrogram with YOLOv8 sound-object boxes steering the 5-second crop and the frequency mask; a latitude/longitude scatter where two recordings in the same rounded cell are mixed; a time curriculum from 15 segments per sample early to 1 late (synthetic points, illustrative step shape)](/imgs/blogs/kaggle-birdclef-2023-solutions-13.webp)

Underneath runs a **time curriculum**: early epochs see 15 segments per sample, late epochs 1. Backbone: `eca_nfnet_l0` in the 2021 design, pretrained on 2020 to 2022, at 128 and 64 mels. Six single models scored 0.72850 to 0.73777 private; their blend 0.75285, a +0.015 gain. [Code](https://github.com/furu-kaggle/birdclef2023). Loss, export and failures are not stated.

### 9th: Synergy, four rounds of teaching yourself

Synergy's [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) is a schedule more than a model. Round 1: 2022 and 2023 labels (CV about 0.79). Round 2: distil from round 1 (about 0.79). Round 3: add 2021 data, **AWP** (adversarial weight perturbation: push the weights in the worst direction during training so the model settles somewhere sturdier), **SWA** (average late-epoch weights) and an attention head (about 0.80). Round 4: run the model over the 2023 audio and add confident detections as **new secondary labels at 0.5** (about 0.81, "mild leak" admitted), which "improved our score a lot".

![9th place: four training rounds with CV rising from about 0.79 to about 0.81, ending in a 7-model OpenVINO ensemble (2 B0, 2 eca_nfnet_l0, 3 ConvNeXt-T) at 0.75201 private](/imgs/blogs/kaggle-birdclef-2023-solutions-14.webp)

Inputs were 64 mels at hop 320 (64 x 501, B0 upscaled to 128 x 1002); augmentation was flips, cutout, pixel dropout, noise and volume. Inference: OpenVINO with 8 files per loader for about 20% more speed, 7 models, and **more than 60 timeouts**. SED models and the Q-transform did not work.

### 10th: LeonShangguan, the progressive front end

The 2022 runner-up rose from public 14th to private 10th. His [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution) describes **progressive pretraining**: train on one set of mel parameters, continue on another, and finish at 128 mels, n_fft 1024, hop 320. The intermediate settings and the gain are not stated.

The model is a SED design from a public 2022 notebook by kaerunantoka, on six or seven small backbones (`efficientnetv2_m`, `eca_nfnet_l0`, an EfficientNet-B0, `mnasnet_100`, `spnasnet_100`, `mobilenetv2_100`). Labels: primary 1, secondary 0.3; BCE plus a two-way focal BCE on clip and frame outputs; noise, gain, cutmix and mixup ("very helpful"). Inference: quantised ONNX with `ThreadPoolExecutor`, 1 or 2 folds per model, and **more than 70 timeouts**.

## 9. Every other writeup

Nine writeups sit below the top ten: five Kaggle writeups, two forum posts and two CLEF-only working notes.

| Writeup | Front end | Backbone | Head | Augmentation | Pseudo labels | Inference |
|---|---|---|---|---|---|---|
| 12 Aphysict | 2 configs, Convmelspec | 4 CNNs x 2 configs | 2021 CNN | bg noise, mixup, cutmix, FilterAugment | none stated | OpenVINO, 8 models |
| 14 Yurasova | 144 x 244, 100 to 15,000 Hz | EffNetV2-S (+ coordinates), SED | CNN and SED | mixup, noise, fades, filters | not stated | 6 models, PyTorch |
| 18 tjamali | 224 mels, 5 s | EffNet-B0 | 2 attention blocks | composite mels, CutMix, MixUp | none | not stated |
| 20 yokuyama | 128 mels, hop 320 | NFNet, EffNet, MobileNetV3 | SED and CNN | bg noise, mixup, cutmix | none stated | ONNX, 5 models |
| 24 hyeongchan kim | 256 mels, hop 320 | EffNet-B0 | SED, clip + max loss | OR-mixup, noise, SpecAugment | none | ONNX, 5 folds |
| 37 Kirderf | TF spectrograms | 5 TF EfficientNets + BirdNET | CNN, XGBoost | masks, CutMix, MixUp | none stated | ONNX + TFLite, 12 models |
| 592 DS@GT | BirdNET 3 s, source separation | BirdNET embedding | LogReg, XGBoost | interpolated tokens | semi-automatic labels | embeddings only |
| 763 Nussbaum | 8-bit grayscale images | sequential CNN | not stated | not stated | none | 4 notebooks |
| 772 Minut | 128 x 128 mel, raw wave | 1-D/2-D CNN, EffNetV2-B0 | not stated | offline mixup, noise | none | best 3 models |

**OpenVINO CNN ensembles.** **Aphysict (12th, public 6th)**, [forum post](https://www.kaggle.com/competitions/birdclef-2023/discussion/412768), the biggest faller near the top: eight 2021-style CNNs on `seresnext26t_32x4d`, `tf_efficientnetv2_s_in21k`, `tf_efficientnet_b3_ns` and `eca_nfnet_l0`, two spectrogram configurations each. Swapping torchaudio's MelSpectrogram for the Convmelspec layer let the whole model, front end included, go to ONNX and then OpenVINO, about 50% faster; one model took about 15 minutes. Background noise included a no-call set cut from 2022 test soundscapes. Best single 0.72463, final 0.74673; FilterAugment beat a low-pass filter on public and lost on private.

**Small inputs, many models.** **Natalia Yurasova (14th, up from public 20th)**, [forum post](https://www.kaggle.com/competitions/birdclef-2023/discussion/413209), shrank each window to a 144 x 244 image so six models fit without ONNX. One EfficientNetV2-S took the recording's coordinates (converted to Cartesian) as extra input; another was SED on 15 to 25-second clips. Loss: BCE on species plus BCE on bird families.

**SED with careful heads.** **Overfitted! / tjamali (18th)**, [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/18th-place-solution-sed-with-attention) posted in 2025 with [code](https://github.com/tjamali/kaggle-birdclef-2023): an EfficientNet-B0 with two parallel attention blocks on **composite** spectrograms mixed from up to three clips, background labels about 0.3, rare birds forced into training folds, two-way focal BCE; no scores reported. **yokuyama & moritake04 & nyamoke (20th)**, [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/yokuyama-moritake04-nyamoke-20th-place-solution-se): five SED and CNN models, secondary labels 0.5, nocall clips with all-zero labels, oversampling to 50 per class, half random crops and half first 5 seconds; ONNX was "considerably faster than torchscript", with preprocessing cached once for all models. Pink noise, focal loss, an LSTM head and rank ensembling failed. **hyeongchan kim (24th)**, [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/hyeongchan-kim-24th-place-solution-pre-training-si), about 7 days of work: one SED EfficientNet-B0 pretrained on 2020 to 2022 plus Xeno-canto, 5 folds in ONNX with multiprocessing; a loss on the clip output plus 0.5 x BCE on the max over segments scored 0.73641 private against 0.73604 without it. `eca_nfnet_l0` had better CV but was too slow (0.71845).

**BirdNET as features.** **Kirderf (37th)**, [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/kirderf-37th-place-solution-tf-cnn-birdnet-emb-cls): twelve models in 2 hours, five TensorFlow EfficientNets in ONNX, BirdNET V2.3 in TFLite (124 of the 264 species), a head and an XGBoost on BirdNET embeddings. Private / public: CNNs .71621 / .81447; + BirdNET classifier .72391 / .81885; + embedding XGBoost .72459 / .81996; everything, re-weighted after the deadline, .73132 / .82337. **DS@GT (592nd)**, CLEF [paper-177](https://ceur-ws.org/Vol-3497/paper-177.pdf) (Miyaguchi, Zhong, Gustineli, Hayduk), the other working note award: separate each training file into four sources with Bird-MixIT, give the loudest source the primary label when BirdNET is confident, and train classical models on the 320-number BirdNET embedding. Logistic regression scored 0.78541 / 0.68369 public / private, XGBoost on interpolated pairs 0.79068 / 0.68181, beating the Google starter notebook (0.72 / 0.61); context from neighbouring windows was "substantially lower".

**Teaching and interpretation.** **Paul Nussbaum (763rd)**, [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/paul-nussbaum-phd-763rd-place-solution-for-the-bir) and [paper-178](https://ceur-ws.org/Vol-3497/paper-178.pdf): a simple sequential CNN used for "reading the robot mind", reconstructing by pseudo-inverse what each layer or output class responds to and playing it back as audio for a bird expert to judge. **Mihai Minut (772nd)**, [paper-176](https://ceur-ws.org/Vol-3497/paper-176.pdf) with Simionescu and Iftene: 1-D and 2-D CNNs from scratch against EfficientNetV2-B0 transfer learning, with an offline mixup set of 100,000 items; the best submission was a 1-D CNN with uniform noise (0.63115), and augmentation was "sometimes even being detrimental".

![Technique matrix: 11 techniques against ranks 1 to 10, filled when the writeup says it was used, empty when not used or dropped, ? when not stated; mixup in 9 of 10, pretraining in 8, noise in 8, SED in 5, extra Xeno-canto in 5, ONNX in 4, distillation, pseudo labels and OpenVINO in 3 each, TorchScript in 2, BirdNET in 1](/imgs/blogs/kaggle-birdclef-2023-solutions-15.webp)

Read the matrix by rows. **Mixup: 9 of 10.** **Pretraining on past years: 8 of 10**, but the exceptions, 3rd and 7th, placed well, so it is common rather than necessary. **SED heads and extra Xeno-canto: 5 each.** Runtimes split ONNX 4, OpenVINO 3, TorchScript 2. **BirdNET inside the model: 1.**

## 10. What did not work

- **Generic noise.** 1st (ESC-50, 2021 noise), 6th, 7th, 20th (pink). Yet 2nd's SED models gained from more background, and 1st and 4th kept Zenodo no-call stretches. Real soundscape background survived; synthetic noise did not.
- **Other front ends.** CQT (1st, 4th, 6th), Q-transform (2nd, 9th), LEAF (1st), MFCC (6th). No top-ten team replaced the mel spectrogram.
- **Focal loss** (4th, 7th, 20th, 24th), though 1st used it and won: the loss was not the lever.
- **Neighbour-window post-processing** (2nd, 3rd, 9th, 14th, 20th, 24th). A staple under 2021 and 2022's thresholds; under a threshold-free metric it stopped paying.
- **Bigger models**: ECAPA-TDNN (1st), SwinV2 and ConvNeXt (7th), large models (20th), `eca_nfnet_l0` (24th, too slow). The clock decided.
- **BirdNET**: 2nd listed it as a failure, 37th's non-bird trick found "nothing of use"; yet 6th built on it and 9th's unselected BirdNET blend scored better on private.

## 11. Lessons that transfer

1. **Audit the data before the model.** The winning gain came from noticing that 500 was a suspicious number. Count per class, look for flat tops, look for duplicates by author.
2. **Revisit rejected ideas when the ground changes.** Pretraining failed, then worked on clean data: "don't forget to revisit even rejected hypotheses".
3. **Under a compute cap, speed is accuracy.** Shared mels (3rd), OpenVINO (2nd, 7th, 9th), threaded ONNX (5th, 6th, 10th), batched loading (9th). Measure on the target machine: OpenVINO was 40 to 50% faster for 2nd and 12th, no faster for 6th, small-batch only for 3rd.
4. **A model you cannot submit can still teach.** Precomputed teacher outputs gave 4th place +0.0197 private.
5. **Simulate the test domain.** Reverb, real no-call backgrounds, `sumix` and geographic mixup all make training audio sound more like a far, crowded soundscape.
6. **Know what your CV measures.** It tracked the board for 1st and not for 2nd; each was right about its own validation.

**If you enter a competition like this:** compute the per-window time budget on day one and time every model on the submission machine; export early and benchmark ONNX, OpenVINO and TorchScript yourself; compute the spectrogram once for all models; count files per class and read the download script; pretrain on past species, but test without it once; prefer real soundscape backgrounds to synthetic noise; distil any strong public model too slow to submit; and add a timer that masks unfinished work, so a slow machine costs points rather than the submission.

Next in this series: [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions) and [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions), where the clock tightens further, then [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes).

## References

### Competition

- [BirdCLEF 2023 competition overview](https://www.kaggle.com/competitions/birdclef-2023)
- [Evaluation page (padded cmAP)](https://www.kaggle.com/competitions/birdclef-2023/overview/evaluation)
- [Top Solutions Post (community index)](https://www.kaggle.com/competitions/birdclef-2023/discussion/412712)
- [BirdCLEF Working Notes. Announcing winners!](https://www.kaggle.com/competitions/birdclef-2023/discussion/392897)
- [Xeno-canto](https://xeno-canto.org/)

### Writeups by rank

1. [Volodymyr: Correct Data is All You Need](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y)
2. [griffith: SED + CNN with 7 models ensemble](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-)
3. [adsr: SED with attention on Mel frequency bands](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-)
4. [atfujita: Knowledge Distillation Is All You Need](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation)
5. [Yevhenii Maslov: 5th place solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution)
6. [anonamename: BirdNET embedding + CNN](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c)
7. [MSU+YSDA+HSE: sumix augmentation did all the work](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d)
8. [furu-nag: Implementing Multimodal Data Augmentation Methods](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda)
9. [Synergy: 7 CNN Models Ensemble](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble)
10. [LeonShangguan: 10th place solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution)
11. [Aphysict (12th): 8 CNN models ensemble with OpenVINO](https://www.kaggle.com/competitions/birdclef-2023/discussion/412768)
12. [Natalia Yurasova (14th): 14-th place solution](https://www.kaggle.com/competitions/birdclef-2023/discussion/413209)
13. [Overfitted! (18th): SED with attention](https://www.kaggle.com/competitions/birdclef-2023/writeups/18th-place-solution-sed-with-attention)
14. [yokuyama & moritake04 & nyamoke (20th): SED + CNN ensemble using onnx](https://www.kaggle.com/competitions/birdclef-2023/writeups/yokuyama-moritake04-nyamoke-20th-place-solution-se)
15. [hyeongchan kim (24th): pre-training and single model](https://www.kaggle.com/competitions/birdclef-2023/writeups/hyeongchan-kim-24th-place-solution-pre-training-si)
16. [Kirderf (37th): TF CNN + BirdNet emb. cls. and XGB](https://www.kaggle.com/competitions/birdclef-2023/writeups/kirderf-37th-place-solution-tf-cnn-birdnet-emb-cls)
17. [DS@GT (592nd): Transfer Learning with Semi-Supervised Dataset Annotation for Birdcall Classification (CEUR paper-177)](https://ceur-ws.org/Vol-3497/paper-177.pdf)
18. [Paul Nussbaum (763rd): 763rd Place Solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/paul-nussbaum-phd-763rd-place-solution-for-the-bir) and [CEUR paper-178](https://ceur-ws.org/Vol-3497/paper-178.pdf)
19. [Mihai Minut et al. (772nd): Classic Approaches to Bird Song Classification (CEUR paper-176)](https://ceur-ws.org/Vol-3497/paper-176.pdf)

### Code

- [1st place GitHub (VSydorskyy)](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place)
- [1st place inference notebook](https://www.kaggle.com/code/vladimirsydor/bird-clef-2023-inference-v1/notebook)
- [2nd place GitHub (LIHANG-HONG)](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution)
- [2nd place notebook: OpenVINO is all you need](https://www.kaggle.com/code/honglihang/openvino-is-all-you-need)
- [2nd place inference kernel](https://www.kaggle.com/code/honglihang/2nd-place-solution-inference-kernel)
- [3rd place inference notebook](https://www.kaggle.com/mariotsaberlin/bc23-3rd-place-solution-refactored)
- [3rd place Xeno-canto extended metadata dataset](https://www.kaggle.com/datasets/mariotsaberlin/xeno-canto-extended-metadata-for-birdclef2023)
- [4th place GitHub (AtsunoriFujita)](https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes)
- [5th place GitHub (yevmaslov)](https://github.com/yevmaslov/birdclef-2023-5th-place-solution)
- [8th place GitHub (furu-kaggle)](https://github.com/furu-kaggle/birdclef2023)
- [18th place GitHub (tjamali)](https://github.com/tjamali/kaggle-birdclef-2023)

### Papers and other sources

- [Kahl et al., Overview of BirdCLEF 2023: Automated Bird Species Identification in Eastern Africa (CEUR-WS Vol-3497, paper-164)](https://ceur-ws.org/Vol-3497/paper-164.pdf)
- [L. Hong, Acoustic Bird Species Recognition at BirdCLEF 2023: Training Strategies for Convolutional Neural Network and Inference Acceleration using OpenVINO (paper-172)](https://ceur-ws.org/Vol-3497/paper-172.pdf)
- [M. Lasseck, Bird Species Recognition using Convolutional Neural Networks with Attention on Frequency Bands (paper-175)](https://ceur-ws.org/Vol-3497/paper-175.pdf)
- [CEUR-WS Vol-3497 index (LifeCLEF 2023 working notes)](https://ceur-ws.org/Vol-3497/)
- [Beyer et al., Knowledge distillation: A good teacher is patient and consistent (arXiv 2106.05237)](https://arxiv.org/abs/2106.05237)
- [How sound becomes a picture: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Kaggle Cornell Birdcall Identification solutions](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Kaggle BirdCLEF 2021 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [Kaggle BirdCLEF 2022 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
