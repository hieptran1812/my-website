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
readTime: 48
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

Volodymyr Sydorskyi (Kaggle `vladimirsydor`) was part of KDL, the 2022 winners. His 2023 writeup, "Correct Data is All You Need", reports **294 experiments**, "half of them with 5 folds and half of them with full data training". The [repository](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place), with its one-page [model summary](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/blob/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/BirdCLEF_2023_1st_place.pdf), and the [inference notebook](https://www.kaggle.com/code/vladimirsydor/bird-clef-2023-inference-v1/notebook) are public, and reading them changes several details. The repository carries **no licence file**, so all rights are reserved; where code is shown here it is my paraphrase as pseudocode, not his lines.

### The intuition: count before you model

Volodymyr ran `value_counts()` on the labels and saw that the maximum was exactly 500 files per species. Diagnosis: the Xeno-canto API returns results in pages and the dataset builder kept only the first 500-file page. Download properly and the common species get much more data: the fixed API "can hugely enrich our training dataset".

![The data fix: training files per species with many bars flat-topped at exactly 500 and dashed extensions after re-download (illustrative counts), and the sampling shares for species with 500, 50 and 5 files under plain sampling (90.1%, 9.0%, 0.9%) and under count to the power minus one half (71%, 22%, 7%)](/imgs/blogs/kaggle-birdclef-2023-solutions-6.webp)

The repository ships the metadata tables, so the effect can be counted rather than guessed. The competition table has 16,941 rows over 264 species, with exactly five species sitting at 500. The tables used to tune the `eca_nfnet_l0` model add up to 32,454 rows, almost double.

![Real counts from the winner's repository: files per species before and after the re-download for wlwwar 500 to 4,497, eaywag1 500 to 2,146, barswa 500 to 1,642, comsan 500 to 1,446 and thrnig1 500 to 753; species with ten files or fewer fall from 52 to 22 and the median rises from 29.5 to 48](/imgs/blogs/kaggle-birdclef-2023-solutions-17.webp)

| Species code | Competition files | Final-stage files (eca_nfnet) |
|---|---|---|
| wlwwar | 500 | 4,497 |
| eaywag1 | 500 | 2,146 |
| barswa | 500 | 1,642 |
| comsan | 500 | 1,446 |
| thrnig1 | 500 | 753 |
| Species with 10 files or fewer | 52 | 22 |
| Median files per species | 29.5 | 48 |

These are my counts from the [published CSVs](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/tree/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/data). The second half of the table matters as much as the first: the re-download did not only fatten common birds, it more than halved the number of near-empty classes, which is what a macro-averaged metric punishes.

### The pipeline, stage by stage

**Data and two stages.** The 2023 data, 2020 to 2022 competition data, 2020 extra data and fresh Xeno-canto downloads, deduplicated by author plus primary label. Stage 1 pretrains on species with more than 10 samples (the writeup says **822**; the shipped pretrain CSV has 150,475 rows over 820 primary labels, and 822 is the size of the label map). Stage 2 tunes on the pretrained weights with the same setup.

**Front end.** The writeup lists no spectrogram settings; the [configs](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/tree/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/train_configs) do. All three models share one front end: 32 kHz waveform in, `n_fft` 2048, hop 512, 128 mel bands from 20 Hz up, clipped to 80 dB of dynamic range, then standardised and rescaled to 0 to 1 per sample, one channel. A 5-second chunk is therefore about 313 frames wide.

**Models.** Three SED models on ImageNet-pretrained `timm` backbones.

| Backbone | Pretrain | Tune rows | Start learning rate | SpecAugment |
|---|---|---|---|---|
| `eca_nfnet_l0` (drop path 0.2) | 822 classes, fold 0 | 32,454 | 1e-3 | yes |
| `convnext_small_fb_in22k_ft_in1k_384` | 822 classes, fold 0 | 33,111 | 1e-4 | yes |
| `convnextv2_tiny_fcmae_ft_in22k_in1k_384` | none, 264 classes | 33,111 | 1e-4 | none in the config |

All use batch 64, 50 epochs, one cosine cycle down to 1e-6, seed 1243, no mixed precision. The README reports an A100 with 40 GB, 1.5 TB of disk and 500 GB of RAM. Training hours and inference time are not published anywhere.

![One ONNX graph from raw audio to 264 scores: mel front end, then three backbones with a frequency pooling and attention head each, the 0.75 and 0.25 blend of attention and max per model, then a root-mean-square across the three](/imgs/blogs/kaggle-birdclef-2023-solutions-16.webp)

**Head.** The feature map is pooled over **frequency** with GeM (generalised mean pooling, a learnable knob between average and max), passed through two small linear layers, and then two 1x1 convolutions give, for every time step, an attention score and a class logit. There is no recurrent layer. In pseudocode (paraphrase of [`blocks.py`](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/blob/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/code_base/models/blocks.py#L278-L297)):

```python
# Pseudocode, my paraphrase of the SED head's inference branch.
weights = softmax(tanh(attention(feat)), over="time")    # where to listen, per class
frame_p = sigmoid(classify(feat))                        # probability per time step
clip_att = sum(frame_p * weights, over="time")           # soft average
clip_max = max(frame_p, over="time")                     # loudest moment
clip = 0.75 * clip_att + 0.25 * clip_max
```

Line by line: `weights` sum to one over time for each species, so the head can listen to different moments for different birds. `clip_att` is a weighted average, stable but easy to dilute when a call lasts half a second in a five-second window. `clip_max` cannot be diluted, and cannot ignore a click that looks like a bird either. The 3 to 1 blend keeps mostly the stable estimate with a little of the spike.

![SED head on one 5-second window: a per-frame probability curve, attention weights that peak where the call is, the attention-pooled value, the max, and their 0.75/0.25 mix; inset: three model probabilities 0.9, 0.2 and 0.1 average to 0.40 plainly and 0.54 by root-mean-square (illustrative numbers)](/imgs/blogs/kaggle-birdclef-2023-solutions-7.webp)

**Ensemble.** `(pred ** 2).mean(axis=0) ** 0.5`, a root mean square across the three models. 0.9, 0.2 and 0.1 average to 0.40 but have an RMS of 0.54, so one confident model pulls harder. The writeup calls these two tweaks "marginal improvements", then adds "it is was a matter of first 3 places". With a 0.00023 margin over second, it was.

**Loss, labels and sampling.** Sigmoid focal loss (alpha 0.25, gamma 2), applied to the attention-pooled output only. The code treats secondary labels as **full positives**, the same as the primary label, which the writeup never says. Then the line marked "SUPER IMPORTANT": each file is drawn with weight `(count / total) ** -0.5`. Species with 500, 50 and 5 files are drawn 90.1%, 9.0% and 0.9% of the time under plain sampling, and 71%, 22% and 7% with the weights.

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

**Augmentation, as the code has it.** A random 5-second crop (short files are padded on the left), peak-normalised. With probability 0.5, mixup as a plain average of two waveforms with the **union** of their labels. With probability 0.5, a background clip blended in at a random level between 0.25 and 0.75, mostly no-call stretches of past soundscapes on Zenodo. A random equaliser on **every** training batch: four random gains between -20 and 0 dB, interpolated across the frequency bins. Then SpecAugment, up to 3 time masks (length up to 20) and 3 frequency masks (up to 10), each with probability 0.3.

**Export.** The mel front end and all three models are inside **one ONNX file** that takes raw audio, so the spectrogram is computed once. Each 822-class model is sliced down to 264 outputs inside the graph. The notebook runs onnxruntime on CPU with batch size 4.

### Where the code and the writeup disagree

Both shipped **pretrain** configs pick, with equal chance, either a no-call background or an ESC-50 environmental clip (dog, rain, insects, chainsaw and others), so about 25% of samples get ESC-50. The writeup lists ESC-50 under "did not work"; that can only be true of the tune stage, where only no-call is used. The ConvNeXtV2 config has no SpecAugment although the writeup says the final models used it. The pretrain stage trains on one fold, not on full data. And the [overview paper](https://ceur-ws.org/Vol-3497/paper-164.pdf) says he trained "on longer 30-second segments"; all five configs use 5 seconds and the writeup lists longer chunks as a failure. We follow code and writeup.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Many species at exactly 500 files | API bug kept only the first page | Re-download; add 2020 to 2023 data | not stated | Extra data in the final stage |
| 2 | Pretraining stopped helping LB after extra data (still helped CV) | Duplicates made it dirty | Dedup by author + label, keep species with more than 10 samples | "one position up" public, "two positions up" private | Keep two-stage training |
| 3 | cmAP has no threshold | Plain CV will track LB | Stratified 5-fold, fold scores averaged, not out-of-fold (pooled out-of-fold gets only 5 padded rows in total) | CV 0.9083 vs public 0.84444; "rank correlation was pretty good" | Tune on CV, retrain on full data |
| 4 | 500 files vs 1 | Inverse-sqrt sampling helps rare species | `(counts / counts.sum()) ** (-0.5)` | not stated | Used in every stage |
| 5 | 2-hour CPU limit | Export or quantise | ONNX; more than a week of quantisation | ONNX "slightly" faster; quantisation "no success" | 3 SED models in ONNX |
| 6 | Need background diversity | Zenodo no-call is realistic noise | vs 2021 noise and ESC-50 | Those two "did not work"; no numbers | Zenodo in the tune stage |

Row 2 holds the writeup's most reusable sentence: "don't forget to revisit even rejected hypotheses". Pretraining was rejected, then came back once the data under it was clean.

**Did not work for him:** pretraining on all of Xeno-canto, a 32 kHz-or-better quality filter, longer chunks, coloured noise, CQT and LEAF front ends, gentler fine-tuning, a loss on both attention and max outputs, deep supervision, other mixup strengths, ECAPA-TDNN and other transformers, and the 2021 2nd-place model. OpenVINO was not tried. Final scores: CV 0.9083, public 0.84444, private 0.76392.

### Assessment: why he beat second place

There is **no ablation table** in the writeup or the repository, so nothing here can be attributed with a number. What can be said: his ensemble was the smallest in the top three (three models against seven), so the edge cannot be model diversity. Griffith's own ablation shows extra audio worth +0.0092 private on a single model, the largest step in that table, which makes data the most likely source of Volodymyr's margin, although griffith also re-downloaded Xeno-canto and the two gaps cannot be compared directly. The data fix transfers to any project; the RMS blend and the max term are fine-tuning at the fourth decimal; the focal loss is incidental, since four other teams dropped it. The fragile part is the margin itself: 0.00023 on 65% of about 200 soundscapes is well inside what a different random seed could move. One more data point from after the competition: his team's [BirdCLEF+ 2025 paper](https://ceur-ws.org/Vol-4038/paper_256.pdf) started from this 2023 design and reports that extra data brought no substantial gain that year. "More data" paid in 2023 because the official set was cut off; it is not a law.

## 6. Second place: griffith, seven models inside two hours

Lihang Hong (griffith), solo, built the opposite: a wide ensemble of proven designs, fitted to the clock by engineering. He published more than anyone: the [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), a CLEF [working note](https://ceur-ws.org/Vol-3497/paper-172.pdf) with ablations, an Apache-2.0 [repository](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution), the kernel [OpenVINO is all you need](https://www.kaggle.com/code/honglihang/openvino-is-all-you-need) and the [submission kernel](https://www.kaggle.com/code/honglihang/2nd-place-solution-inference-kernel).

### The idea: borrow the past, then buy time

"I spent a lot of time gathering the solution shared by the top teams in the past competitions." The result is three SED models and four [2021 2nd-place CNNs](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions), each with its own spectrogram settings, a cheap way to make seven models hear differently.

| Model | Backbone | Mels | fmin to fmax (Hz) | n_fft / hop | Channels | Train clip |
|---|---|---|---|---|---|---|
| SED | `tf_efficientnetv2_s_in21k` | 128 | 0 to 16,000 | 2048 / 417 | 3 | 10 s |
| SED | `tf_efficientnet_b3_ns` | 128 | 50 to 14,000 | 1024 / 535 | 3 | 10 s |
| SED | `seresnext26t_32x4d` | 128 | 0 to 16,000 | 2048 / 627 | 1 | 10 s |
| CNN | `tf_efficientnetv2_s_in21k` | 64 | 50 to 14,000 | 1024 / 320 | 3 | 15 s |
| CNN | `tf_efficientnet_b3_ns` | 128 | 50 to 14,000 | 1024 / 535 | 3 | 15 s |
| CNN | `tf_efficientnet_b0_ns` | 128 | 0 to 16,000 | 2048 / 627 | 1 | 20 s |
| CNN | `resnet34d` | 128 | 0 to 16,000 | 2048 / 627 | 3 | 15 s |

The 3-channel inputs are the mel spectrogram plus its first and second time differences (delta and delta-delta), which make onsets explicit.

### Training

**Data.** 2020 to 2023 competition data, 2020 extra data and about 21,000 extra Xeno-canto files, including "background audios": clips under 60 seconds where a 2023 species is heard only behind something else. He asked whether eBird audio was allowed and the host's [answer](https://www.kaggle.com/competitions/birdclef-2023/discussion/393023) led him to leave it out. **Schedule.** Pretrain on 834 species (about 119,000 files), fine-tune on 264; each stage CrossEntropy first, then BCE with sum reduction; 50 to 80 epochs for the CE stages, 30 to 45 for BCE, a short 10-epoch head fine-tune on 30-second clips for three of the models; Adam, learning rates between 3e-4 and 1e-3, batch 96 to 156, on a Colab A100. **Labels.** Secondary labels at 0.9, sampling weight one over class count, background-only clips down-weighted to 0.8.

**Augmentation** was the broadest in the top three: Gaussian and pink noise, gain, six no-call background sets, pitch and time shift, masks, a lowered upper frequency band, mixup on spectrograms, OR-mixup on waves (sum two or three clips, take the union of labels), and **self-mixup**: cut a 60-second background recording into six 10-second pieces and sum them, so a faint bird that could be anywhere in the file is guaranteed to be in the chunk. His own comment: "I have not confirmed whether it is useful, but there was a marginal improvement".

### The ablations

![2nd place ablation on one SED model: CV, public and private cmAP across five steps (baseline, more audio, more background noise, OR-mixup, class-balanced sampling); CV falls while the leaderboard rises; side bars compare raw-logit averaging (0.84 / 0.76) with rank averaging (0.83 / 0.75)](/imgs/blogs/kaggle-birdclef-2023-solutions-8.webp)

The working note's Table 3, on an SED EfficientNetV2-S (the last three rows bring in his ResNet34d CNN):

| No | Model | CV | Public | Private | Private step |
|---|---|---|---|---|---|
| 1 | SED baseline | 0.86547 | 0.81257 | 0.71667 | |
| 2 | 1 + additional audio | 0.86741 | 0.81725 | 0.72584 | +0.0092 |
| 3 | 2 + more background noise | 0.86484 | 0.81935 | 0.73047 | +0.0046 |
| 4 | 3 + OR-mixup | 0.86053 | 0.82349 | 0.73141 | +0.0009 |
| 5 | 4 + class-balanced sampling | 0.85610 | 0.82209 | 0.73008 | -0.0013 |
| 6 | ResNet34d CNN (additional audio) | 0.86511 | 0.81127 | 0.71187 | |
| 7 | Ensemble 4 + 6 | | 0.82922 | 0.73869 | |
| 8 | Ensemble 5 + 6 | | 0.83110 | 0.74318 | |

Two things stand out. CV **falls** while the board climbs, which is why he wrote "CV does not show correlation with LB". And row 5 versus row 8 is the surprise: class-balanced sampling makes the single model slightly worse but the two-model ensemble 0.0045 better. A change that decorrelates errors can be worth keeping even when it loses alone.

Table 4 isolates background noise: it helps the SED model (0.72584 to 0.73047) and **hurts** the CNN (0.73684 to 0.73426), so the same augmentation is not a free setting across heads.

![Single models and the ensemble, private cmAP from the working note: SED v2s 0.73754, SED b3 0.73602, SED seresnext 0.72688, CNN v2s 0.73681, CNN b3 0.71963, CNN b0 0.71734, CNN resnet34d 0.73985, and the seven-model ensemble 0.76369](/imgs/blogs/kaggle-birdclef-2023-solutions-19.webp)

Table 5 gives the seven singles: best 0.73985 (ResNet34d), worst 0.71734 (B0), ensemble 0.76369, a gain of +0.0238 over the best member. The note lists the ensemble's public score as 0.84123, while the leaderboard table quoted in adsr's paper shows 0.84292 for his submission; the private figure agrees, and I cannot explain the public gap.

### Inference: the part that bought the seventh model

PyTorch to ONNX to OpenVINO with 16-bit weights. The paper's timing for the SED EfficientNetV2-S on a 10-minute soundscape is 25.36 s in PyTorch and 13.69 s in OpenVINO, 46% less (the writeup says "about 40%", the paper's text "about 45%"). `eca_nfnet_l0` would not convert, because its weight-standardised convolutions call batch norm in training mode inside `forward`. The submission kernel blends **raw logits** with weights 0.25, 0.10 and 0.21 for the three SED models (0.56 together) and 0.10, 0.15, 0.15, 0.04 for the CNNs. Rank averaging scored 0.83 / 0.75 against 0.84 / 0.76 for logits, and he took logits "to have a gamble".

One trick is only visible in the code. Each 5-second target is given a 10-second window, the backbone runs **once**, and the cheap head is evaluated three times on slices shifted left and right in feature space. From [`modules/model.py`](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution/blob/main/modules/model.py) (Apache-2.0):

```python
pred = self.attention_infer(start,end,x,time_att)
start_minus = start-tta_delta
end_minus=end-tta_delta
pred_minus = self.attention_infer(start_minus,end_minus,x,time_att)
start_plus = start+tta_delta
end_plus=end+tta_delta
pred_plus = self.attention_infer(start_plus,end_plus,x,time_att)
pred = 0.5*pred + 0.25*pred_minus + 0.25*pred_plus
```

`start` and `end` mark the centre 5 seconds on the feature map; `tta_delta` is 2 or 3 feature frames (about 1.25 to 1.6 s by my stride-32 estimate); the last line weights the centre view twice as much as each shifted one. Test-time augmentation normally multiplies inference cost; here it multiplies only the head, which is almost free.

![Shifted-slice test-time augmentation: one 10-second feature map encoded once, three 5-second slices read by the head at left, centre and right with weights 0.25, 0.5 and 0.25](/imgs/blogs/kaggle-birdclef-2023-solutions-18.webp)

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | Past solutions are reusable | Top-team tricks transfer | Rebuilt SED and 2021 CNN pipelines | not stated | Two families |
| 2 | Pseudo labels may hide missed no-calls | Hand labels would clean them | About 1,800 records labelled by ear | "did not see improvement" | Dropped |
| 3 | Loss affects convergence | CE faster, BCE better | CE then BCE | not stated | CE then BCE |
| 4 | 2-hour CPU limit | OpenVINO is faster | Convert | 25.36 s to 13.69 s | 7 models in OpenVINO |
| 5 | How to blend? | Ranks principled, logits maybe better | Logit vs rank average | 0.84/0.76 vs 0.83/0.75 | Logits |
| 6 | CV does not track LB | Changes that keep CV are safe | Tune on LB, watch CV | ablation Table 3 | CV as guardrail |

**Did not work:** contrast augmentation, EMA, BirdNET, neighbour-window logit adjustment, the Q-transform, hand labelling. The repository README adds that pseudo labels did not improve the score.

**Assessment.** This is the most transferable solution in the top three: nothing in it needs a lucky discovery. The ablation says the gain is extra audio first, background noise second, and ensembling largest of all, about twice the sum of the single-model tricks. Its weakness is that without a trustworthy CV, several choices were tuned on the public board; with 35% of about 200 soundscapes that is a real overfitting risk that happened not to bite (public 3rd, private 2nd). The released code also trains on all data with an empty validation split, so the CV numbers cannot be reproduced from it. Against Volodymyr: similar result, opposite spend, and his route needs more engineering hours but less insight.

## 7. Third place: adsr, attention across pitch

Mario Lasseck (adsr), of the Museum für Naturkunde Berlin, led the public board (0.84735) and finished third (0.76309). His [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-) and [working note](https://ceur-ws.org/Vol-3497/paper-175.pdf), one of the two [award winners](https://www.kaggle.com/competitions/birdclef-2023/discussion/392897), come with an [inference notebook](https://www.kaggle.com/mariotsaberlin/bc23-3rd-place-solution-refactored), an earlier [pre-deadline notebook](https://www.kaggle.com/code/mariotsaberlin/bc23-s225-e) and an [extended Xeno-canto metadata dataset](https://www.kaggle.com/datasets/mariotsaberlin/xeno-canto-extended-metadata-for-birdclef2023). No training code is public.

### The idea: two birds at once differ in pitch

Two choir singers start on the same beat. A microphone that tracks only *when* hears one event; an ear that also tracks *how high* hears two. A standard SED head is the first kind: it averages away frequency and gives one attention weight per time step. Lasseck made attention run over **frequency bands** instead, and the implementation is almost a joke: **rotate the mel spectrogram 90 degrees** before a standard SED network.

![Frequency attention on a synthetic 5-second spectrogram with two birds calling at the same time at different pitches: attention over time merges them into one peak, attention over pitch bands on the rotated mel gives two separate peaks; private cmAP 74.246 for frequency attention vs 74.002 for time attention](/imgs/blogs/kaggle-birdclef-2023-solutions-9.webp)

His stated limit: after the CNN's pooling, the frequency axis has very few cells left, so the resolution is coarse; combining time and frequency attention is left as future work.

### The pipeline

**Data.** 141,580 files and 78 days of audio: the 2023 set (16,940 files), an extended 2023 Xeno-canto pull (32,729), 2020 and 2021 sets, soundscapes and DCASE background, **659 classes** including "nocall". One stage, no pretrain-then-finetune; background species at target 0.3; output cut to 264 at the end.

**Front end.** 32 kHz, 5-second chunks, `n_fft` 2048, hop 512, 128 mel bands from 40 to 15,000 Hz, scaled to 0 to 255 and fed as a 3-channel image to `tf_efficientnet_b0_ns` or `tf_efficientnetv2_s_in21k`. BCE loss, Adam, one-cycle cosine from 1e-3.

**Where to cut the 5 seconds.** A long focal file is mostly silence between calls, so a random chunk may hold no bird while still carrying its label. Lasseck drew chunk positions in proportion to loudness (RMS energy) or to an earlier model's pseudo-label probability. **Pseudo labels** also add up to 8 species per chunk, hard above 0.8 and soft below.

**Reverb.** Soundscape birds are weaker, more echoing and short of high frequencies, so with 20% probability he convolved audio with an impulse response recorded from a reverb plug-in (Valhalla Vintage Verb), dry/wet 0.2 to 1.0. An *impulse response* is a room's recorded answer to one click; convolving a clean call with it places the call in that room. Around it sat cyclic shift, random filters, several mixups, pitch shift, time stretch, coloured noise and colour jitter.

![Reverb augmentation on one synthetic call: the clean focal recording, the same call with reverb from an impulse response, and how a distant soundscape call looks (weaker, smeared tail, fewer highs); private cmAP 73.733 before and 74.246 with reverb](/imgs/blogs/kaggle-birdclef-2023-solutions-10.webp)

### The ablation, every row

The working note's Table 3 (cmAP in percent):

| ID | Change | Private | Public |
|---|---|---|---|
| M1 | EffNet-B0, unweighted chunks | 71.553 | 80.949 |
| M2 | M1 + chunk weighting 75% RMS, 25% pseudo label | 71.786 | 81.289 |
| M3 | M2 with EffNetV2-S | 71.713 | 81.853 |
| M4 | M3 with weighting 45% RMS, 15% pseudo label | 73.010 | 82.299 |
| M5 | M4 with EffNet-B0 and extended 2023 Xeno-canto | 73.733 | 82.808 |
| M6 | M5 + reverb | 74.246 | 83.164 |
| M7 | M6 with the usual time-attention head | 74.002 | 82.897 |
| M8 | M6 with ResNet50 | 74.820 | 83.288 |
| M9 | M6 with EffNetV2-S | 74.104 | 83.386 |

![adsr's ablation ladder, private cmAP in percent: M1 71.55, M2 71.79, M3 71.71, M4 73.01, M5 73.73, M6 74.25, with the time-attention variant M7 at 74.00, ResNet50 M8 at 74.82 and V2-S M9 at 74.10](/imgs/blogs/kaggle-birdclef-2023-solutions-20.webp)

Read it with care. The largest step, M3 to M4 (+1.30), is mostly chunk selection: more uniform random positions again, less reliance on loudness and pseudo labels. M4 to M5 changes backbone **and** data at once, so the value of the extra Xeno-canto is not isolated. Reverb is +0.51 private. The headline idea, frequency against time attention (M6 against M7), is +0.24 private and +0.27 public, one run each with no variance estimate. And the best single model by private score, ResNet50, was left out of the final ensemble for cost, visible only after the deadline.

### Inference: a timer and a two-pass schedule

CPU speed varied between Kaggle machines and submissions timed out. First fix: a timer that stops at about 118 minutes and masks what is unfinished. Better fix: compute the mel spectrograms **once**, hold them in RAM and feed every TorchScript model the same input, which raised capacity from 3 models to "at least 7". ONNX and OpenVINO were only faster at small batch sizes, so he did not use them.

The public notebook holds something neither the writeup nor the paper mentions. It loads **9 checkpoints** and runs them in two passes. Five score every segment. Each segment is then ranked by (spread between those five models) times (mean probability), and only the **top 70%** go to the other four; skipped cells are masked out of the average. The pre-deadline notebook has the same setting. In pseudocode (my paraphrase; the notebook's licence was not verified):

```python
# Pseudocode paraphrase of the two-pass schedule.
first = stack(model(x) for model in models[:5])          # every segment
disagreement = mean(std(first, over="models"), over="classes")
activity = mean(first, over=["models", "classes"])
keep = top_fraction(disagreement * activity, 0.70)       # hardest, busiest segments
second = stack(model(x[keep]) for model in models[5:])
pred = masked_mean(first, second)                        # skipped cells ignored
```

Lines 3 and 4 measure how much the first models argue and how much is going on; line 5 spends the remaining budget there. This is an early-exit cascade: quiet segments where everyone agrees cannot gain much from four more opinions.

![Two-pass inference: all segments scored by five checkpoints, ranked by disagreement times activity, the top 70 percent sent to four more checkpoints and the rest keeping the first-pass average](/imgs/blogs/kaggle-birdclef-2023-solutions-21.webp)

His best ensemble, 5 x B0 plus 3 x V2-S, scored 0.76365 and was not selected; it would also have been third. **Did not work:** model soup (averaging weights), MultiLabelSoftMarginLoss, knowledge distillation, fine-tuning on 2023 species only, neighbour-window or file-level post-processing, weighted ensembling.

**Assessment.** The gains in his table come mainly from treating the training input honestly: where to crop, what else is audible, how distance sounds. Those transfer to any field-recording problem. Frequency attention is elegant and nearly free, but its measured value is small and unreplicated; I would try it, not rely on it. The two-pass cascade is the most underrated item here, a general way to buy ensemble size under a compute cap, at the price of added complexity and a timing risk he still had to guard with a timer. Compared with griffith, he got similar speed-up from sharing inputs instead of changing runtime.

## 8. Ranks 4 to 10

### 4th: atfujita, distilling the teacher you cannot submit

Google's **Bird Vocalization Classifier** on Kaggle Models was strong but too slow for 2 hours on CPU. Atsunori Fujita's [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) and MIT-licensed [code](https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes) use it as a **teacher**: its answers are computed once, offline, then imitated by a fast student. The student learns not only "robin" but the teacher's hesitation, "mostly robin, a bit like a thrush". Teacher logits are divided by a **temperature** of 20, which flattens the spread so the small values become learnable; following ["A good teacher is patient and consistent"](https://arxiv.org/abs/2106.05237), training may run to 400 epochs (the logs show folds stopping between 126 and 175). The loss, from [`train_net.py`](https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes/blob/main/src/train_net.py#L445-L469):

```python
loss = nn.BCEWithLogitsLoss(
    weight=rating,
    reduction='mean',
)(input_, target)

KD_loss = nn.KLDivLoss()(
    F.log_softmax(input_ / self.T, dim=1),
    F.softmax(teacher_preds / self.T, dim=1)
    ) * (self.weights[1] * self.T * self.T)

return self.weights[0] * loss + KD_loss
```

The first block is ordinary BCE, weighted by the recording's quality rating. The second is the **KL** divergence (how far one probability spread is from another) between softened student and teacher, scaled by 0.9 times T squared, which is 360. One subtlety: `nn.KLDivLoss()` with its default averages over classes as well as over the batch, so it divides by 264. The writeup's "0.1 BCE + 0.9 KL" is therefore, against the textbook per-sample KL, about 0.1 BCE + 1.36 KL. It worked; copy the numbers only with the same reduction.

![Knowledge distillation: a one-hot label next to teacher probabilities for illustrative logits 4, 2, 0.5 and -1 at T = 1 (0.853, 0.115, 0.026, 0.006) and T = 20 (0.284, 0.257, 0.238, 0.221); the loss 0.1 x BCE + 0.9 x KL; and the real staircase from 0.70782 to 0.75688 private with distillation adding 0.0197](/imgs/blogs/kaggle-birdclef-2023-solutions-11.webp)

The cleanest ablation of the competition:

| Step | Public | Private | Private gain |
|---|---|---|---|
| Base model | 0.80603 | 0.70782 | |
| + knowledge distillation | 0.82073 | 0.72752 | +0.0197 |
| + more Xeno-canto | 0.82905 | 0.74038 | +0.0129 |
| + pretraining on 2021 and 2022 | 0.8312 | 0.74424 | +0.0039 |
| + 4-model ensemble | 0.84019 | 0.75688 | +0.0126 |

Two facts from the code that the writeup does not state: the teacher target is **one vector per file** (its logits averaged over all 5-second windows), so a random 20-second crop is distilled toward the file's average; and teacher logits are mixed with the same mixup weights as the labels. Students: four `eca_nfnet_l0` 2021-style CNNs, each on a different fold and front end (128 mels; balanced sampling; PCEN, a loudness normalisation that suppresses steady background; 64 mels), 20-second clips, Zenodo and ESC-50 noise, mixup at 1.0. Budget on one RTX 3090: 30 to 40 hours of pretraining and 9 to 12 hours of training per model; PyTorch JIT saved about 20% and four models took "total 110min". **Did not work:** focal loss, other backbones and optimisers, CQT, a stride-1 first layer, distilling without pretraining.

**Assessment.** Distillation carries about 40% of the whole 0.049 gain and is the single largest measured step any top-10 team published. It depends on a strong public model in your domain, which is now common. Compare anonamename below, who spent inference time on BirdNET at test time; atfujita paid for Google's model once, in training, and kept the clock for his own.

### 5th: Yevhenii Maslov, shared encoders and fifteen heads

The most standard recipe in the top ten, done at scale ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution), [code](https://github.com/yevmaslov/birdclef-2023-5th-place-solution) with no licence, [inference notebook](https://www.kaggle.com/code/evgeniimaslov2/birdclef-5th-place-code), and his [Xeno-canto download](https://www.kaggle.com/datasets/evgeniimaslov2/birdclef-2023-xc-primary) of 47 GB). SED models from the 2021 4th-place design on `tf_efficientnet_b1_ns`, `b2_ns`, `b3_ns` and `tf_efficientnetv2_s_in21k`; primary and secondary labels, each sample's BCE weighted by its Xeno-canto quality rating; pretraining on 2021 and 2022, then 40 epochs on 2023 with AdamW at 5e-4; 4 folds plus a full-data model. The writeup lists no spectrogram settings, but the configs do: 128 mels, 20 to 16,000 Hz, window 2048, hop 512.

**Augmentation.** Waveform mixup with Beta(1.6, 1.6) that blends audio, label and sample weight with the same ratio; one of white, pink or brown noise; ESC-50 or no-call at 0.5; two time masks and one frequency mask.

**Pseudo labels, in generations.** A model's confident predictions become targets for the next one. The configs show a chain the writeup only sketches: early models label data, ensembles of 11 and then 12 experiments relabel it, and the last experiments initialise from those runs. His best single, with hard pseudo labels on Xeno-canto, scored 0.81836 / 0.72714 in a 10-minute submission. Soft against hard was not reported, and neither was what failed. The one number for full-data training: it beat one fold by 0.002 to 0.003 on both boards. The README puts the whole training at about three weeks on one A6000 or A100.

**The speed trick.** Each model is exported as three ONNX files: encoder (the spectrogram part), backbone and head. Ten encoder passes feed fifteen heads, and six heads of one experiment family share a single encoder output held in memory, with four threads on CPU.

![Split export: one spectrogram encoder output is computed once and reused by several backbone and head pairs; ten encoder passes feed fifteen heads](/imgs/blogs/kaggle-birdclef-2023-solutions-22.webp)

The final score is a plain mean of the 15 probabilities. In pseudocode (paraphrase of the notebook's loop):

```python
# Pseudocode: reuse each spectrogram pass for every head that was trained on it.
for enc, heads in experiments:            # 10 encoder groups, 15 heads in total
    spec = enc(audio)                     # the expensive front end, once per group
    for backbone, head in heads:
        preds.append(head(backbone(spec)))
final = mean(preds)
```

**Assessment.** Nothing here is novel, and 5th from nothing novel is the lesson: fold ensembling plus pseudo-label generations plus careful export. The cost is compute, three GPU-weeks against a few days for some neighbours, and no ablation exists to say which part paid. Encoder sharing is the piece I would copy; it is the same idea as adsr's precomputed mels and Volodymyr's single graph.

### 6th: anonamename, BirdNET as a second opinion

BirdNET, the Cornell Lab's own classifier, set the host baseline. This [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c) uses its **embedding**, the vector BirdNET computes just before its last layer, a summary of "what this sounds like" in BirdNET's terms. It goes through a small block (linear to 320, layer norm, ReLU), is **concatenated** with the output of a 2021-style CNN, and a linear layer reads both.

![BirdNET embedding: the 5-second spectrogram goes to the CNN and its first 3 seconds go to frozen BirdNET V2.2; the two feature vectors are concatenated, then linear layers, then 264 outputs; private / public 0.71 / 0.80, then 0.74 / 0.82 with BirdNET and augmentation, then 0.75 / 0.83 with oversampling and a 2-model ensemble](/imgs/blogs/kaggle-birdclef-2023-solutions-12.webp)

BirdNET listens in 3-second windows at 48 kHz (his comment), so it gets the first 3 seconds of each 5; V2.2 beat V2.3 on CV. Labels: primary 0.9995, secondary 0.4 or 0.5; oversampling to 20 files per class; reverb copies of rare classes, with "minimal" effect. There is no GitHub repository, but a [model dataset](https://www.kaggle.com/datasets/anonamename/birdclef2023-models) (licence "Unknown") holds weights, ONNX files, configs and logs. They show 30-second training crops, a mel setup of hop 320, window 1024 and 128 bins, two mel-level mixups at 0.5, label smoothing 0.01, 30 epochs at batch 16, and a run of experiments that moved from focal to an AUC-style loss class, none of which the writeup mentions. Which of those runs was submitted cannot be told from outside.

| Stage | Private | Public |
|---|---|---|
| 2021 2nd-place CNN with 2021 and 2022 pretraining | 0.71 | 0.80 |
| + augmentation + BirdNET embedding | 0.74 | 0.82 |
| + oversampling + 2-model ensemble | 0.75 | 0.83 |

The final blend is two models (`eca_nfnet_l1` and `seresnext26t_32x4d`) in ONNX with a thread pool. They found OpenVINO no faster than ONNX, contradicting 2nd place. **Did not work:** background noise, MFCC, CQT, taxonomic family features.

**Assessment.** The middle row bundles augmentation with the embedding, so BirdNET's own share of the +0.03 is unknown. The idea, frozen pretrained features beside a trainable network, is cheap to build and transfers well; its limit here is that you pay for two networks at inference, on different sample rates and windows. Against atfujita's distillation, this is the more expensive way to borrow knowledge and it finished 0.003 behind.

### 7th: MSU+YSDA+HSE, mixing sounds by loudness

"`sumix` augmentation did all the work", says the [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d). Each of two waveforms gets its own random volume between 0.3 and 1.0, they are added, and each clip's label follows its volume: full 1.0 if the volume is at least 0.5, otherwise twice the volume (so 0.6 at the quietest). Plain mixup forces the two labels to share one unit of probability; here both birds can be fully present, and only a really faint one is marked uncertain.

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
<text class="sx-hd" x="40" y="30">sumix: add two waveforms at random volumes, label = 1 if volume is at least 0.5, else twice the volume (synthetic)</text>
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
<rect class="sx-ba" x="770" y="120" width="50" height="200"/>
<rect class="sx-bb" x="860" y="200" width="50" height="120"/>
<text class="sx-ga" x="776" y="110">1.0</text>
<text class="sx-gb" x="866" y="190">0.6</text>
</g>
<g class="sx-f sx-f2">
<text class="sx-ga" x="285" y="132">x0.6</text>
<text class="sx-gb" x="285" y="292">x0.6</text>
<path class="sx-a" opacity="0.6" d="M450 280 q25 -18 50 0 M540 280 q25 -18 50 0 M630 280 q25 -18 50 0"/>
<path class="sx-b" opacity="0.6" d="M465 130 l40 -16 M560 130 l40 -16 M650 130 l40 -16"/>
<rect class="sx-ba" x="770" y="120" width="50" height="200"/>
<rect class="sx-bb" x="860" y="120" width="50" height="200"/>
<text class="sx-ga" x="776" y="110">1.0</text>
<text class="sx-gb" x="866" y="110">1.0</text>
</g>
<g class="sx-f sx-f3">
<text class="sx-ga" x="285" y="132">x0.35</text>
<text class="sx-gb" x="285" y="292">x1.0</text>
<path class="sx-a" opacity="0.35" d="M450 280 q25 -18 50 0 M540 280 q25 -18 50 0 M630 280 q25 -18 50 0"/>
<path class="sx-b" opacity="1" d="M465 130 l40 -16 M560 130 l40 -16 M650 130 l40 -16"/>
<rect class="sx-ba" x="770" y="180" width="50" height="140"/>
<rect class="sx-bb" x="860" y="120" width="50" height="200"/>
<text class="sx-ga" x="773" y="170">0.7</text>
<text class="sx-gb" x="866" y="110">1.0</text>
</g>
<text class="sx-tx" x="40" y="385">7th place (MSU+YSDA+HSE): sumix(min_percent=0.3, max_percent=1.0) with probability 1, before mel mixup and cutmix</text>
</svg>
<figcaption>sumix adds two clips at random volumes and lets each label follow its clip's volume, so a bird at half volume or more counts as fully present and only a fainter one is marked less certain (illustrative volumes, labels by the published rule).</figcaption>
</figure>

On top came concatmix (joining clips end to end), mel mixup with Beta(1.5, 1.5) and cutmix. Backbones: `rexnet150` and `efficientnet_b2`, plus "-time" variants with a multi-head attention head (24 heads, learned per-class queries). Training: AdamW at a constant 1e-3, batch 336 in bfloat16, EMA 0.999, 200 epochs, one A100. Then **self-distillation**: a same-architecture student learns from a trained teacher with `0.33 BCE + 0.34 KL(s || t) + 0.33 KL(t || s)`.

| Ensemble | Public | Private |
|---|---|---|
| 5 x `rexnet150`, full data, distilled | 0.83194 | 0.7471 |
| 5 x `rexnet150-time` (attention head) | 0.83261 | 0.75151 |
| CV-best ensemble of 20 | 0.83328 | 0.75021 |
| Final 19 models | 0.83442 | 0.75347 |

For all the title's claim, **no with-and-without number for sumix is published**, and no code repository or working notebook exists (the linked inference notebook is not accessible). The writeup's timing chart for one random input on a Kaggle CPU reads, by eye, about 0.024 for OpenVINO, 0.026 for ONNX and 0.041 for TorchScript. Their explanation for why added noise did not help is that sumix already mixes real noisy recordings. The rest of the failure list is the most contrarian in the top ten: pretraining, any noise, learning-rate schedulers, focal loss, weighted samplers, SpecAugment.

**Assessment.** The measured piece is the attention head: +0.0044 private over the plain five-model set. sumix is plausible and became popular in later BirdCLEF codebases, but treat its effect here as claimed, not shown. It is cheap enough that testing it yourself costs an afternoon.

### 8th: furu-nag, augmentation from three directions

This [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda) pulls information from outside the label, and its [code](https://github.com/furu-kaggle/birdclef2023) (no licence) has one folder per submitted model. **Where the sound is:** a small YOLOv8 detector (the nano size, trained for just 3 epochs on six Zenodo soundscape sets, per his [training notebook](https://www.kaggle.com/code/kunihikofurugori/birdclef2023-soundobjectdetectiontrain)) boxes calls on a spectrogram, picks crop offsets by detection confidence and puts frequency masks where there is little box mass. **Who sings together:** "resonance" mixup draws a partner from the species recorded as secondary labels with this primary label, a simple co-occurrence table in the spirit of "people who liked X also liked Y". **Where the bird lives:** the writeup describes **geographic mixup**, mixing recordings whose coordinates match to two decimals. In the published dataset files that mention coordinates, that block is **commented out**, so whether any submitted model used it cannot be confirmed.

![8th place: synthetic spectrogram with YOLOv8 sound-object boxes steering the 5-second crop and the frequency mask; a latitude/longitude scatter where two recordings in the same rounded cell are mixed; a time curriculum from 15 segments per sample early to 1 late (synthetic points, illustrative step shape)](/imgs/blogs/kaggle-birdclef-2023-solutions-13.webp)

Underneath run a **time curriculum** (early epochs see many segments per sample, late epochs one) and an "inner mixup" that shuffles the 5-second segments of a long mel and adds them back to the original. Backbone `eca_nfnet_l0` in the 2021 design with attention pooling over time, pretrained on 2020 to 2022, MADGRAD optimiser at 5e-3, 40 to 55 epochs, a single train/test split "due to resource limitations". The [inference kernel](https://www.kaggle.com/code/kunihikofurugori/8th-place-solution-inference-kernel), in its current version, uses Intel's PyTorch extension rather than ONNX or OpenVINO and weights the two spectrogram sizes differently for the 50 rarest classes.

| Model | Public | Private |
|---|---|---|
| Three 128-mel singles | 0.82475 to 0.82786 | 0.73301 to 0.73777 |
| Three 64-mel singles | 0.82149 to 0.82279 | 0.72850 to 0.73223 |
| Six-model blend | 0.83616 | 0.75285 |

The blend adds +0.015 over the best single. No per-augmentation ablation exists, and failures are not reported.

**Assessment.** Detector-guided cropping attacks the same weak-label problem adsr solved with loudness weighting, at much higher cost, and without an ablation we cannot say it did better. The co-occurrence mixup is a few lines and worth trying. The gap between the writeup and the code on geography is a reminder to check what actually ran before crediting an idea.

### 9th: Synergy, four rounds of teaching yourself

Synergy's [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) (harshitsheoran, nischaydnk, ivanaerlic) is a schedule more than a model. Round 1 trains on 2022 and 2023 labels (CV about 0.79). Round 2 distils from round 1 (about 0.79). Round 3 adds 2021 data, **AWP** (adversarial weight perturbation: push the weights in the worst direction during training so the model settles somewhere sturdier), **SWA** (average late-epoch weights) and an attention head (about 0.80). Round 4 runs the model over the 2023 audio and adds confident detections as **new secondary labels at 0.5** (about 0.81, "mild leak" admitted), which "improved our score a lot".

![9th place: four training rounds with CV rising from about 0.79 to about 0.81, ending in a 7-model OpenVINO ensemble (2 B0, 2 eca_nfnet_l0, 3 ConvNeXt-T) at 0.75201 private](/imgs/blogs/kaggle-birdclef-2023-solutions-14.webp)

Inputs were 64 mels at hop 320, upscaled for B0; augmentation was flips, cutout, pixel dropout, noise and volume. The only public code is an [OpenVINO conversion notebook](https://www.kaggle.com/code/harshitsheoran/openvino-opt), and it solves the problem that stopped griffith: `eca_nfnet_l0` exports once the standardised convolution is rewritten to call batch norm with `training=False`. Their advice: FP32 (16-bit does not help a CPU), a fixed batch size of 20, and 8 files per data loader for about 20% more speed. Even so, seven models produced **more than 60 timeouts**, four of five submissions on the second-to-last day.

They also report that their best private submission included BirdNET and was not selected (a teammate estimates about +0.005), that sigmoid overtook softmax once scores passed about 0.82 public, and that a 1.5x boost for any class above 0.96 somewhere in a file helped public and not private. SED models and the Q-transform did not work.

**Assessment.** Iterated self-labelling is the same lever as Maslov's generations and it paid in both, but the CV gain includes a known leak and no leaderboard breakdown is given. The transferable item is the conversion fix. Living one slow machine away from a failed submission is not a strategy; adsr's timer is the cure.

### 10th: LeonShangguan, small backbones and a quiet post-process

The 2022 runner-up rose from public 14th to private 10th. His [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution) credits **progressive pretraining**: train on one set of mel parameters, continue on another, finish at 128 mels, `n_fft` 1024, hop 320. He says it was "much better" but gives no number. The model is a SED design from a public [2022 notebook](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0), labels primary 1 and secondary 0.3, BCE plus a two-way focal BCE on clip and frame outputs, noise, gain, cutmix and mixup ("very helpful"), 2023 data (three models with 2022 pretraining), the best one or two of 5 folds. He picked small `timm` backbones partly by asking ChatGPT.

The public [inference notebook](https://www.kaggle.com/code/leonshangguan/fork-of-fork-of-onnx-final-combine-bs4-b9daf6) shows what ran: **six** ONNX models, one each, weighted 0.20 for `eca_nfnet_l0` and `tf_efficientnetv2_m` and 0.15 for `mnasnet_100`, `mobilenetv2`, `spnasnet_100` and `tf_efficientnet_b0`. Each model's score is itself an average of three views of the same forward pass (sigmoid of the clip logit, the clip output, and the max over time segments). Then a step absent from the writeup: in every row only the **top 245 of 264** classes keep their score and the other 19 are set to zero. Under a rank metric that pushes the least likely species of each window to a tie at the bottom; no ablation says what it was worth.

![10th place inference: one forward pass gives three clip scores (clip logit, clip output, max over segments) that are averaged, and then the 19 lowest of 264 classes in the row are set to zero](/imgs/blogs/kaggle-birdclef-2023-solutions-23.webp)

The speed of his ONNX setup came from a shared [EfficientNet-B0 inference notebook](https://www.kaggle.com/code/leonshangguan/faster-eb0-sed-model-inference) and [thread](https://www.kaggle.com/competitions/birdclef-2023/discussion/401587) that the 4th, 5th and 6th place writeups also reused. Batch-4 graphs, 8 threads over files, and still more than 70 timeouts. No training code is public.

**Assessment.** A community speed notebook may have been his largest contribution to the field. The solution itself is small diverse backbones plus blending, which is solid and unremarkable; the top-245 cut is competition-specific and I would not carry it anywhere without measuring it.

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

### The techniques, one verdict each

- **Mixup (9 of 10).** Adds two recordings so the model practises overlap, which the test soundscapes are full of. Teams differed on labels: union (1st, 2nd), loudness-scaled (7th), blended (4th, 5th). Keep it for any audio tagging; prefer union-style labels, since two birds in one clip are both fully there.
- **Pretraining on past years (8 of 10).** Borrows a larger species set before the 264. Measured at +0.0039 private by 4th, and it only helped 1st after deduplication. Cheap insurance, not a winning move; 3rd and 7th did without.
- **Background noise (8 of 10).** Moves clean focal audio toward the field recordings. Helped griffith's SED models (+0.0046) and hurt his CNNs, and real soundscape no-call was preferred over synthetic noise. Test it per head.
- **SED heads (5) against 2021-style CNNs.** SED localises within the clip; the CNN design is simpler and was just as strong (griffith's best single was a CNN). Run both if the clock allows, for the diversity.
- **Extra Xeno-canto (5).** The biggest single step in griffith's table (+0.0092), second in atfujita's (+0.0129). Specific to 2023's truncated download in size, general in principle.
- **ONNX, OpenVINO, TorchScript.** No runtime won everywhere: OpenVINO was 46% faster for griffith, no faster than ONNX for 6th, and only at small batch for 3rd. Benchmark your own graph on the target machine.
- **Distillation (3).** +0.0197 for 4th from a public teacher, part of 7th's and 9th's chains, failed for 3rd and for 4th without pretraining. High value when a strong teacher exists.
- **Pseudo labels (3).** Fill in unlabelled birds. Helped 3rd, 5th and 9th, not 2nd. Fragile: confident mistakes become ground truth, and 9th's CV leaked.
- **BirdNET inside the model (1).** Borrowed features at double inference cost; worth it only if the embedding sees something your backbone cannot.

## 10. What did not work

- **Generic noise.** 1st (ESC-50 and 2021 noise in the tune stage, though his pretrain configs still use ESC-50), 6th, 7th, 20th (pink). Yet 2nd's SED models gained from more background, and 1st and 4th kept Zenodo no-call stretches. Real soundscape background survived; synthetic noise did not.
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
5. **Simulate the test domain.** Reverb, real no-call backgrounds, `sumix` and co-occurrence mixup all make training audio sound more like a far, crowded soundscape.
6. **Know what your CV measures.** It tracked the board for 1st and not for 2nd; each was right about its own validation.

**If you enter a competition like this:** compute the per-window time budget on day one and time every model on the submission machine; export early and benchmark ONNX, OpenVINO and TorchScript yourself; compute the spectrogram once for all models; count files per class and read the download script; pretrain on past species, but test without it once; prefer real soundscape backgrounds to synthetic noise; distil any strong public model too slow to submit; and add a timer that masks unfinished work, so a slow machine costs points rather than the submission.

Next in this series: [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions) and [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions), where the clock tightens further, then [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes).

## References

Ranks and scores come from the team writeups, the host's overview paper and the competition leaderboard as quoted in the working notes.

**Competition**

- [BirdCLEF 2023 overview](https://www.kaggle.com/competitions/birdclef-2023)
- [Evaluation page](https://www.kaggle.com/competitions/birdclef-2023/overview/evaluation)
- [Top Solutions Post](https://www.kaggle.com/competitions/birdclef-2023/discussion/412712)
- [Working note winners](https://www.kaggle.com/competitions/birdclef-2023/discussion/392897)
- [eBird question](https://www.kaggle.com/competitions/birdclef-2023/discussion/393023)
- [Inference speed thread](https://www.kaggle.com/competitions/birdclef-2023/discussion/401587)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Volodymyr | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y) | [repo](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place) · [notebook](https://www.kaggle.com/code/vladimirsydor/bird-clef-2023-inference-v1/notebook) | [summary PDF](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/blob/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/BirdCLEF_2023_1st_place.pdf) |
| 2nd | griffith | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-) | [repo](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution) · [OpenVINO](https://www.kaggle.com/code/honglihang/openvino-is-all-you-need) · [inference](https://www.kaggle.com/code/honglihang/2nd-place-solution-inference-kernel) | [paper-172](https://ceur-ws.org/Vol-3497/paper-172.pdf) |
| 3rd | adsr | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-) | [notebook](https://www.kaggle.com/mariotsaberlin/bc23-3rd-place-solution-refactored) · [earlier](https://www.kaggle.com/code/mariotsaberlin/bc23-s225-e) · [metadata](https://www.kaggle.com/datasets/mariotsaberlin/xeno-canto-extended-metadata-for-birdclef2023) | [paper-175](https://ceur-ws.org/Vol-3497/paper-175.pdf) |
| 4th | atfujita | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) | [repo](https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes) | none found |
| 5th | Yevhenii Maslov | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution) | [repo](https://github.com/yevmaslov/birdclef-2023-5th-place-solution) · [notebook](https://www.kaggle.com/code/evgeniimaslov2/birdclef-5th-place-code) · [data](https://www.kaggle.com/datasets/evgeniimaslov2/birdclef-2023-xc-primary) | none found |
| 6th | anonamename | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c) | [models dataset](https://www.kaggle.com/datasets/anonamename/birdclef2023-models) | none found |
| 7th | MSU+YSDA+HSE | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d) | none accessible | none found |
| 8th | furu-nag | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda) | [repo](https://github.com/furu-kaggle/birdclef2023) · [detector](https://www.kaggle.com/code/kunihikofurugori/birdclef2023-soundobjectdetectiontrain) · [inference](https://www.kaggle.com/code/kunihikofurugori/8th-place-solution-inference-kernel) | none found |
| 9th | Synergy | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) | [conversion notebook](https://www.kaggle.com/code/harshitsheoran/openvino-opt) | none found |
| 10th | LeonShangguan | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution) | [inference](https://www.kaggle.com/code/leonshangguan/fork-of-fork-of-onnx-final-combine-bs4-b9daf6) · [speed notebook](https://www.kaggle.com/code/leonshangguan/faster-eb0-sed-model-inference) | none found |
| 12th | Aphysict | [post](https://www.kaggle.com/competitions/birdclef-2023/discussion/412768) | | |
| 14th | Natalia Yurasova | [post](https://www.kaggle.com/competitions/birdclef-2023/discussion/413209) | | |
| 18th | Overfitted! | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/18th-place-solution-sed-with-attention) | [repo](https://github.com/tjamali/kaggle-birdclef-2023) | |
| 20th | yokuyama team | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/yokuyama-moritake04-nyamoke-20th-place-solution-se) | | |
| 24th | hyeongchan kim | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/hyeongchan-kim-24th-place-solution-pre-training-si) | | |
| 37th | Kirderf | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/kirderf-37th-place-solution-tf-cnn-birdnet-emb-cls) | | |
| 592nd | DS@GT | | | [paper-177](https://ceur-ws.org/Vol-3497/paper-177.pdf) |
| 763rd | Paul Nussbaum | [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/paul-nussbaum-phd-763rd-place-solution-for-the-bir) | | [paper-178](https://ceur-ws.org/Vol-3497/paper-178.pdf) |
| 772nd | Mihai Minut et al. | | | [paper-176](https://ceur-ws.org/Vol-3497/paper-176.pdf) |

**Code and earlier work**

- [CEUR-WS Vol-3497 index](https://ceur-ws.org/Vol-3497/)
- [Winner data tables](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/tree/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/data)
- [4th place loss source](https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes/blob/main/src/train_net.py#L445-L469)
- [2nd place model source](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution/blob/main/modules/model.py)
- [1st place head source](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/blob/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/code_base/models/blocks.py#L278-L297)
- [1st place training configs](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place/tree/aeead29509e1ec5d8c3d84345d6dd99a8236f9bf/train_configs)
- [2022 SED notebook (kaerunantoka)](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0)
- [Xeno-canto](https://xeno-canto.org/)

**Papers**

- [Overview of BirdCLEF 2023 (Kahl et al.)](https://ceur-ws.org/Vol-3497/paper-164.pdf)
- [BirdCLEF+ 2025 solution (Sydorskyi, Goncalves)](https://ceur-ws.org/Vol-4038/paper_256.pdf)
- [Knowledge distillation (Beyer et al., 2021)](https://arxiv.org/abs/2106.05237)

**Related posts on this blog**

- [How sound becomes a picture: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Kaggle Cornell Birdcall Identification solutions](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Kaggle BirdCLEF 2021 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [Kaggle BirdCLEF 2022 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
