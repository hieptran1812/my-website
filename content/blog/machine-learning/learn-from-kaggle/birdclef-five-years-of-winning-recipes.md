---
title: "BirdCLEF 2021 to 2026: six years of winning recipes, side by side"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of the top three solutions of every BirdCLEF from 2021 to 2026: how the rules (GPU then CPU only, F1 then ROC-AUC, unlabelled then expert-labelled soundscapes) reshaped the winning recipe, which techniques rose (pseudo-labelling, distillation, Perch), which fell (nocall detectors, thresholds), and why."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "pseudo-labeling", "knowledge-distillation", "self-training", "sound-event-detection", "spectrogram"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 32
---

> **TL;DR.** BirdCLEF is the same question asked six times: here are thousands of clean recordings of single animals, now tell us which species call in every 5-second window of hours of messy field audio. The organisers changed almost everything else: no GPU from 2023, 90 CPU minutes from 2025, threshold-free metrics from 2023, unlabelled target soundscapes in 2024, expert-labelled ones in 2026. Each change killed one trick and promoted another. **Nocall detectors and tuned thresholds won 2021 and were gone by 2024. Pseudo-labelling unlabelled soundscapes was used by 0 of the top 9 in 2021 to 2023 and by 9 of the top 9 in 2024 to 2026. Distilling a big teacher into a small CPU student went from 0 of 9 to 6 of 9.** What never changed: a mel spectrogram into an ImageNet-style CNN, ensembles, and top threes within 0.006 in five of six years. The lesson: the recipe follows the rules.

![Six winners, one strip: 2021 to 2026 winning recipes in six slots](/imgs/blogs/birdclef-five-years-of-winning-recipes-1.webp)

Read the strip top to bottom. The left columns barely move; the years differ in *what the labels are made of* and *what has to fit into the inference budget*.

## 1. Why read six years at once

The companion posts on [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions), [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions) and [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions) do that for the newer years, and [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) and [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions) are already out. One year at a time hides which ideas survived a rule change and which only worked because of a rule.

A quick picture of the task for anyone new to audio. A **soundscape** is what a recorder strapped to a tree hears: a minute (or ten) of wind, insects, rain, distant birds, a passing truck. A **focal recording** is what a birder uploads to Xeno-canto: one loud bird, close to the microphone. Training data is mostly focal; test data is all soundscape. Both become a **spectrogram**: time left to right, pitch bottom to top, loudness as brightness. If that picture is new to you, [the waveforms and spectrograms primer](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) builds it from scratch, and [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) explains the competition machinery.

The labels are **weak**: a training file says "this 40-second recording contains species X", not *where* in those 40 seconds X sings. The test asks for an answer every 5 seconds. Bridging that gap is the problem every year; only the rules around it change.

Section 4 walks the six years in order, top three teams each, and opens every new year with a "what changed and why" table. Every rank, score and hyperparameter is from the teams' writeups or the CLEF overview papers; where we explain *why* from general knowledge, we say it is our reading.

## 2. Six rulebooks

![Rules timeline 2021 to 2026 with inference budgets drawn to scale](/imgs/blogs/birdclef-five-years-of-winning-recipes-2.webp)

Look at the bars: a GPU until 2022, then 120 CPU minutes, then 90. The metric breaks at the same line: before 2023 you said yes or no; after, you only rank.

| Year | Region, classes | Test audio | Metric | Inference limit | Teams | Prize |
| --- | --- | --- | --- | --- | --- | --- |
| 2021 | 4 recording sites, 397 bird species | about 80 soundscapes of 10 min | row-wise micro F1, `nocall` as a label | GPU 3 h or CPU 9 h | 816 | USD 5,000 |
| 2022 | Hawaii, 152 species, 21 scored | 5,356 one-minute soundscapes | weighted, macro-F1-like accuracy | GPU 9 h or CPU 9 h | 801 | USD 10,000 |
| 2023 | Kenya, 264 species | about 200 soundscapes of 10 min | padded cmAP | CPU 120 min, no GPU | 1,189 | USD 50,000 |
| 2024 | Western Ghats (India), 182 species | about 1,100 soundscapes of 4 min | macro ROC-AUC, skips empty classes | CPU 120 min | 974 | USD 50,000 |
| 2025 | Colombia, 206 species of birds, frogs, insects, mammals | about 700 one-minute soundscapes | macro ROC-AUC | CPU 90 min | 2,031 | USD 50,000 |
| 2026 | Pantanal (Brazil), 234 classes incl. reptiles and insect "sonotypes" | about 600 one-minute soundscapes | macro ROC-AUC | CPU 90 min | 4,094 | USD 50,000 |

Three data changes matter as much as the budget:

- **2024: unlabelled soundscapes.** 8,444 recordings from the test locations, no labels: raw material for pseudo-labelling.
- **2025: more than birds.** Per-taxon mean ROC-AUC over the top 25: insects 0.667, amphibians 0.840, birds 0.936.
- **2026: expert-labelled training soundscapes.** 1,478 labelled 5-second intervals covering 75 species; 28 test classes had no focal recordings at all.

The 2023 overview explains the CPU limit as a way "to ensure that the developed models can run efficiently on modest compute resources", with a side effect of "reducing the impact of ensembling". That sentence predicts the next four years of winning recipes.

## 3. The metric change, on a toy

The metric change between 2022 and 2023 explains why half of the 2021 tricks disappeared. An **F1 score** grades yes/no answers: it is high when you catch the real calls (recall) without too many false alarms (precision). To produce yes/no answers from probabilities you need a **threshold**: everything above it is "yes". A **ROC-AUC** grades a ranking: pick a random window that contains the bird and a random window that does not; AUC is the chance the model gave the first one the higher score. No threshold is involved; only the order of the scores matters. The 2023 metric, padded cmAP (average precision with 5 fake "positive" rows added per class so rare species do not explode the average), is also threshold-free.

![Toy windows: F1 moves with the threshold, AUC depends only on order](/imgs/blogs/birdclef-five-years-of-winning-recipes-5.webp)

The left panel is the F1 world: move the cut and the score moves. The right panel is the AUC world: the same six scores sorted, both birds above every empty window, so AUC is 1.0 whatever you do to the scale. Here it is as code you can run (illustrative toy, not any team's code):

```python
# Illustrative toy: six 5-second windows, one species, bird present in windows 2 and 5.
truth = [0, 1, 0, 0, 1, 0]
probs = [0.10, 0.60, 0.20, 0.35, 0.45, 0.05]

def f1(p, t, thr):
    pred = [int(x >= thr) for x in p]
    tp = sum(a and b for a, b in zip(pred, t))
    fp = sum(a and not b for a, b in zip(pred, t))
    fn = sum((not a) and b for a, b in zip(pred, t))
    return round(2 * tp / (2 * tp + fp + fn), 3)

def auc(p, t):
    pos = [x for x, y in zip(p, t) if y]
    neg = [x for x, y in zip(p, t) if not y]
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))

half = [x / 2 for x in probs]
print("F1 @0.5:", f1(probs, truth, 0.5), " F1 @0.3:", f1(probs, truth, 0.3))
print("halved probs, F1 @0.3:", f1(half, truth, 0.3))
print("AUC:", auc(probs, truth), " AUC halved:", auc(half, truth))
```

```console
F1 @0.5: 0.667  F1 @0.3: 0.8
halved probs, F1 @0.3: 0.667
AUC: 1.0  AUC halved: 1.0
```

Our reading: in 2021 and 2022 a better threshold could gain as much as a better network, and adding a less confident model to an ensemble (which shrinks probabilities) silently broke it. From 2023 that layer of work vanished and effort moved to the ranking itself: more data, better labels, more models inside the budget. Because AUC is computed per class across all files, file-level rescaling (multiply every window by the file's maximum for that species) keeps reappearing from 2024 on.

## 4. Six years, top three each

### 2021: silence is a class

The setup: 397 species, 80 hidden ten-minute soundscapes from 4 sites, and an F1 metric in which an empty window had to be answered with the word `nocall`. An all-`nocall` submission scored 0.4799 private. The winners all noticed the same thing: most windows are empty.

| Rank | Team | Private | Public rank | One-line recipe |
| --- | --- | --- | --- | --- |
| 1 | Dr.北村の愉快な仲間たち (Dr. Kitamura's team) | 0.6932 | 17 | nocall detector, detector-weighted labels, LightGBM over candidates |
| 2 | new baseline | 0.6893 | 3 | train on 30 s, predict 5 s; percentile threshold |
| 3 | Shiro | 0.6891 | 4 | SED on 20 s clips, attention over four 5 s segments, double threshold |

**1st, Dr. Kitamura's team** ([quick writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), [detailed](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927), [paper-136](https://ceur-ws.org/Vol-2936/paper-136.pdf), [code](https://github.com/namakemono/kaggle-birdclef-2021)). They started by submitting all-`nocall` to *measure* how much of the test was empty: "0.637 for train_soundscapes and 0.54 for Public LB". Their hypothesis was that "is anyone singing?" and "who is singing?" are different questions. Stage 1 was a ResNeXt50 **nocall detector** trained on freefield1010 (5,755 no-bird and 1,935 bird segments). Using it as a hard gate "did not work". What worked was using it softly:

![Nocall-weighted labels: detector call probability becomes the training target](/imgs/blogs/birdclef-five-years-of-winning-recipes-4.webp)

A 7-second chunk of a file labelled "species X" might be pure silence, so they multiplied the label by the detector's call probability and a silent chunk gets a low target. Stage 2 was ten ResNeSt50 classifiers on 7-second, 128-bin mels (32 kHz, FFT window 3200, hop 800), mixup, secondary labels at 0.6 times the detector output. Single models scored 0.737 to 0.757 F1 on the train soundscapes, their average 0.788 (paper). Stage 3 put each window's top 5 candidates, neighbour-window probabilities, site and month into LightGBM ("we created another table competition by ourselves"), then a ternary-search threshold and **nocall injection** (add `nocall` to likely-empty rows): CV 0.833286 to 0.837063 (paper). It ran in 15 minutes of 3 hours.

**2nd, new baseline** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution), [paper-134](https://ceur-ws.org/Vol-2936/paper-134.pdf), [code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place)). Their key observation was about weak labels: "30 seconds was beneficial as we do not know where the labels are". A random 30-second crop is cut into six 5-second parts, each part goes through the backbone (resnet34, EfficientNetV2-S and M, eca_nfnet_l0), the parts are glued back and pooled, and the loss uses the file label. At inference the model sees 5-second snippets. Mixup ran between recordings and between the six parts of one recording; a separate bird/no-bird model nudged probabilities by `p_bird * (1 + p_binary * 0.8)`. The threshold was a **percentile** of all predictions (0.9981 in the final), because fixed thresholds "can be problematic when you introduce new blends". Their bootstrapped validation (500 subsets) had a standard deviation of 0.0365, larger than the entire top-10 spread of 0.0194: the clearest statement that year of how much luck sat on the board.

**3rd, Shiro** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission)). Same diagnosis, different cure: training on short clips "will introduce noise", so train on 20 seconds split into four 5-second spectrograms, and let an attention block decide which segments carry the label. This is a **sound event detection (SED)** head, and it deserves a picture because it shows up in 12 of the 18 top-three solutions in this post.

![SED attention pooling over time frames, and 2023 frequency-band attention](/imgs/blogs/birdclef-five-years-of-winning-recipes-6.webp)

The analogy: a teacher grading a group project who first asks which part shows the skill. The network predicts a probability per short frame ($p_t$) and a weight per frame ($w_t$, softmax so they sum to 1), and the clip prediction is the weighted sum $p_{clip} = \sum_t w_t p_t$. In the toy, the two frames with the call get 85% of the weight, so the clip probability is 0.74: higher than the mean (0.39), which dilutes the call with silence, and lower than the max (0.9), which trusts one frame blindly. The loss sees only the clip label, yet the frames learn *where* the bird is. Shiro used SeResNet50 and EfficientNet B2 to B7 backbones, label smoothing 0.05, mixup on signal and spectrogram, and kept a bird only if it passed a segment threshold *and* a clip threshold, over 18 checkpoints.

All three looked beyond the 5-second window, all three tuned a threshold, two built an "is anyone singing?" model. By 2024 none of these is in a winning recipe.

### 2022: five recordings and the host's model

| What changed in the data or rules | What the winners changed | Evidence |
| --- | --- | --- |
| Only 21 of 152 species scored; some had 2 training recordings; no labelled soundscapes | Pretrain on everything, finish on the scored birds | KDL two-stage training; 4th: "First I train on all birds, then I finish training on 21" |
| Recall-heavy metric weighted per species | Per-species or per-group thresholds | 3rd: bird split gave 0.8052 private vs 0.7898 (CNN only) and 0.7823 (SED only) |
| Host ruled BirdNET usable despite its non-commercial licence | A pretrained bird model as a model or ensemble member | 2nd's BirdNET submission 0.8438 private vs their own ensemble 0.79 |

| Rank | Team | Private | Public rank | One-line recipe |
| --- | --- | --- | --- | --- |
| 1 | KDL | 0.8527 | 2 | stride-1 SED on 15 s, pretrain 2021+2022, blend with BirdNET |
| 2 | LeonShangguan | 0.8438 | 1 | the host's BirdNET, species list edited, post-processing |
| 3 | UEMU & slime | 0.8126 | 4 | split birds at 10 training samples: BCE CNN+SED vs focal SED |

**1st, KDL** ([writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)). The writeup covers one member's models: the 2021 4th-place SED architecture with `tf_efficientnet_b3_ns` and `eca_nfnet_l0`, the first convolution's stride changed from (2,2) to (1,1) for a higher-resolution feature map, 15-second training chunks, and at inference a 15-second input scored only on the centre 5 seconds. Training was two-stage: pretrain on all 2021 and 2022 data, then finetune on files containing a scored bird, with class weights. Augmentation included "OR Mixup" (mix two recordings, keep both labels at 1). Single 5-fold models: eca_nfnet_l0 validation 0.886, public 0.82, private 0.78. The team's final blend "used BirdNet along with other models".

**2nd, LeonShangguan** ([writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten)). Their title ends "The host wins". Their own SED/CNN pipeline would have scored 0.79 private. They noticed the host's BirdNET covered "20 out of 21 scored birds", asked whether the licence allowed it, got a yes, edited the species list and submitted BirdNET with post-processing. It ran on CPU in under 2 hours against 8 GPU hours for their own models. Its score fell from public to private ("0.91 --> 0.84"); the team guesses BirdNET had seen public-like data, a hypothesis, not a fact.

**3rd, UEMU & slime** ([writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution), [paper-170](https://ceur-ws.org/Vol-3180/paper-170.pdf)), the best solution without BirdNET. Their out-of-fold comparison showed a focal-loss SED "tend[s] to make more conservative predictions" but catches small classes, while a BCE CNN wins on large ones. So they split the 21 birds at 10 training samples: 14 common birds got 8 CNNs plus 8 SEDs with BCE and a flat threshold of 0.05; 7 rare birds got 12 focal-loss SEDs with a threshold at the 91st percentile of each bird's out-of-fold scores on clips where it is not the target. Pseudo-labels appeared in an early form: a pretrained SED chose *where in the file* to crop for the second stage.

### 2023: no GPU, no threshold

| What changed in the data or rules | What the winners changed | Evidence |
| --- | --- | --- |
| GPU removed; 120 CPU minutes | Export to ONNX, OpenVINO or TorchScript; small backbones; shared spectrograms | 2nd: OpenVINO "about 40%" faster, 7 models fit; 3rd: from 3 safe models to "at least 7" after precomputing mels |
| Padded cmAP: no threshold | Thresholds and nocall gates vanish; post-processing stops paying | 3rd lists "any postprocessing" under did not work; 2nd: neighbour-window adjustment did not work |
| Xeno-canto downloads capped at 500 files per species by an API bug | Re-download beyond the cap; pretrain on past years' species | 1st: cleaned pretraining "one position up in the public leaderboard and two positions up in the private" |

| Rank | Team | Private | Public rank | One-line recipe |
| --- | --- | --- | --- | --- |
| 1 | Volodymyr | 0.76392 | 2 | more and cleaner Xeno-canto data, 3 SED models in ONNX |
| 2 | griffith | 0.76369 | 3 | 3 SED + 4 CNN, made to fit by OpenVINO |
| 3 | adsr (Mario Lasseck) | 0.76309 | 1 | SED attention over frequency bands, reverb augmentation |

The top three finished within 0.00083 of each other. The host's untouched BirdNET 2.2 scored 0.664 private, so the 2022 shortcut was now a baseline, not a winner.

**1st, Volodymyr** ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y), [code](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place)), titled "Correct Data is All You Need", from 294 experiments. Observation: `value_counts()` topped out at exactly 500 for many species. That was not nature, it was the Xeno-canto API returning only the first page of results. Re-downloading with the fixed API, plus 2020 to 2022 competition data, "can hugely enrich our training dataset". Pretraining on dirty past data had stopped helping; deduplicating by author and label and keeping 822 species with more than 10 samples brought it back. Then: 5-second chunks, focal loss, class sampling weights `count ** -0.5` ("SUPER IMPORTANT"), three SED models (eca_nfnet_l0, ConvNeXt-S, ConvNeXtV2-T) in ONNX. CV 0.9083, public 0.84444, private 0.76392.

**2nd, griffith** ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), [paper-172](https://ceur-ws.org/Vol-3497/paper-172.pdf), [code](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution)). A 7-model ensemble: 3 SED models on 10-second clips and 4 CNNs in the 2021 2nd-place design (15 and 20 seconds). Pretrain on 834 species, finetune on 264, first with cross-entropy (faster to converge) then BCE (better score). The enabling move was converting everything to OpenVINO, "about 40%" faster ("about 45%" in the paper); eca_nfnet_l0 would not convert, so it was left out. Raw logit averaging (0.84 public, 0.76 private) beat rank averaging (0.83, 0.75).

**3rd, adsr** ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-), [paper-175](https://ceur-ws.org/Vol-3497/paper-175.pdf)). Two ideas aimed straight at the soundscape problem. First, the right panel of the SED figure above: rotate the mel spectrogram 90 degrees so the attention runs over **frequency bands** instead of time, because two species calling at once often sit at different pitches. In his paper the frequency head beat the original time head on private (74.246 vs 74.002). Second, **reverb**: soundscape birds are distant, weaker and echoey, so 20% of training clips were convolved with impulse responses. For the budget he precomputed mels once, used TorchScript and a timer at about 118 minutes: from 3 safe models to at least 7. He trained once on 659 classes (2021 and 2023 species plus nocall).

No top-three team tuned a threshold or gained from post-processing; all three exported to a CPU runtime and used data beyond the year's own training set. Outside the top three, the 4th place [distilled Google's Bird Vocalization Classifier](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation), too slow for 2 hours, into four eca_nfnet_l0 CNNs, for +0.0147 public and +0.0197 private. That small entry is the seed of 2024 to 2026.

### 2024: the unlabelled soundscapes

| What changed in the data or rules | What the winners changed | Evidence |
| --- | --- | --- |
| 8,444 unlabelled soundscapes from the test locations | Pseudo-label them and train on them | 1st: private 0.615368 to 0.639777; 2nd: ensemble private 0.61738 to 0.69035 over two rounds |
| Macro ROC-AUC, threshold-free and per class | Sigmoid outputs even from softmax-trained models; file-level rescaling | 1st: softmax to sigmoid at inference, private 0.544028 to 0.588338 |
| Big pretrained classifiers still too slow for 120 CPU minutes | Use them offline as teachers and data filters | 1st: Google-classifier filtering, private 0.642781 to 0.655190; 3rd: two-level distillation |

| Rank | Team | Private | Public rank | One-line recipe |
| --- | --- | --- | --- | --- |
| 1 | Team Kefir | 0.690391 | 4 | CE-trained B0/RegNetY on 10 s, filtered data, pseudo-labelled soundscapes, `min()` ensemble |
| 2 | adsr | 0.690354 | 6 | soundscape clips mixed into training samples, 3 pseudo-label rounds, checkpoint soups |
| 3 | NVBird | 0.689970 | 3 | big offline teachers, 14 fast students in ONNX |

The top three are 0.000421 apart; Team Kefir called it "just luck".

**1st, Team Kefir** ([writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution)), two people on Kaggle notebooks only. Their log is a list of small, measured wins. Train as a single-label problem with cross-entropy (BCE and focal "significantly worse"), but pass logits through a sigmoid at inference: 0.544028 to 0.588338 private. Add pseudo-labelled soundscapes: 0.615368 to 0.639777. Drop training chunks where Google's bird classifier disagrees with the label ("maybe there is no bird sound"): 0.642781 to 0.655190. Use 10-second inputs, centred on the target chunk at inference, to hear "full chirps": 0.655190 to 0.670410. Ensemble with `min()` instead of mean, because `min()` "just lowers uncertain predictions": 0.686169 to 0.688977 for five B0 models. Backbones: EfficientNet-B0 and RegNetY-008, OpenVINO, about 18 minutes per model. Extra Xeno-canto data hurt.

**2nd, adsr** ([writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution), [paper-199](https://ceur-ws.org/Vol-3740/paper-199.pdf)). Lasseck's 2023 methods did not transfer, so he restarted from a public notebook with EfficientNet-B0 and **checkpoint soups** (averaging the weights of many epochs for stability). His key step is the clearest pseudo-labelling mechanism in six years:

![Pseudo-label mixing: train clip plus soundscape segment, max of targets](/imgs/blogs/birdclef-five-years-of-winning-recipes-9.webp)

The analogy: a language student practising with street noise from the city they will move to, plus a transcript of what a good listener could make out. A random 5-second soundscape segment, scaled by a random amplitude, is added to a training clip in 25 to 45% of samples; the target becomes the elementwise maximum of the clip's label and the segment's pseudo-label. The model hears the test region's acoustics (domain adaptation), gets more labels (data) and learns from the ensemble that made the labels (distillation), all in one move. Then relabel with the new ensemble and repeat. The inset gives the real numbers: private 0.61738 at stage 0, 0.67084 after one round, 0.69035 after two. Stage 3 was better still on private (0.69527) but not on public, so it was not selected.

**3rd, NVBird** ([writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution), code by [jfpuget](https://github.com/jfpuget/birdclef-2024), [Christof Henkel](https://github.com/ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter) and [Theo Viel](https://github.com/TheoViel/kaggle_birdclef2024)) made the budget logic explicit: "the CPU limit binds submission, not pseudo-label generation".

![Two-level distillation: offline teachers, small CPU students](/imgs/blogs/birdclef-five-years-of-winning-recipes-8.webp)

Level 0 is everything too big to submit: ensembles of EfficientViT, small CNNs, an SED EfficientNetV2-S and AVES (a pretrained bioacoustic transformer). They label 5-second soundscape clips. Level 1 is two tiny students (EfficientViT-B0 and MnasNet-100 on 224 by 224 log-mel) trained on batches of 128 labelled clips plus 192 pseudo-labelled ones, exported to ONNX, five folds in 40 minutes. In their words: "When ensembling several models larger than the ones used at second level we perform what is known as model distillation". Masking the loss on secondary labels (timing unknown) gave "about 0.01", and ONNX beat OpenVINO by about 0.01 in score.

### 2025: self-training, four rounds deep

| What changed in the data or rules | What the winners changed | Evidence |
| --- | --- | --- |
| Frogs, insects, mammals join; their calls are long and repetitive | Longer inputs and finer mel resolution; taxon specialist models | 1st: 5 s 0.842 to 20 s 0.872 public; Amphibia/Insecta model +0.002 to 0.003 |
| Budget cut to 90 CPU minutes | OpenVINO or ONNX, spectrograms computed once for all models | 1st and 5th OpenVINO; 3rd ONNX |
| Unlabelled soundscapes, again from non-test sites | Several rounds of pseudo-labelling with explicit noise control | 1st: 0.909 to 0.93 over 4 rounds; 2nd: 0.86 to 0.895 after the first round |

| Rank | Team | Private | Public rank | One-line recipe |
| --- | --- | --- | --- | --- |
| 1 | Nikita Babych | 0.93067 | 1 | 20 s SED, 4 rounds of noisy-student self-training, power-sharpened labels |
| 2 | volodymyr vialactea | 0.92893 | 6 | massive Xeno-canto pretraining, confidence-filtered pseudo-labels, file-max post-processing |
| 3 | Leon&Simon | 0.92801 | 5 | CNN + SED on 5 backbones, 102 extra classes as a validation set, ONNX |

**1st, Nikita Babych** ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)), titled "Multi-Iterative Noisy Student Is All You Need". The window first:

![Window length sweep and each winner's chosen input length](/imgs/blogs/birdclef-five-years-of-winning-recipes-13.webp)

The left panel is his chunk sweep: from 5 to 20 seconds the score climbs 0.03, from 20 to 30 it stops. His reason: for amphibians and insects "the long duration and repetitiveness of their calls are distinctive features". The right panel shows the winners' choices: no trend, because the best length depends on taxa and labels. His front end: 224 mel bins, n_fft 4096, hop 1252, 20-second chunks; SED head from the 2021 4th place with GeM pooling over frequency; cross-entropy loss.

Then the self-training. A **noisy student** is a model trained on labels made by a teacher, but under extra noise (augmentation, dropout), so it can end up better than the teacher; it then becomes the next teacher. His version: every training clip is mixed 50/50 on the raw waveform with a random pseudo-labelled 20-second soundscape window.

![Noisy student gains by mix share and by self-training round](/imgs/blogs/birdclef-five-years-of-winning-recipes-10.webp)

The left panel says "mix more": mixing every training sample beat every smaller share, 0.898 against 0.872 for none. The right panel shows the rounds: 0.909, 0.918, 0.927, 0.93. Rounds 2 and 3 each add 0.009, round 4 only 0.003, and a fifth added nothing. Two details made it converge. Soundscapes were sampled by pseudo-label confidence, and between rounds the pseudo-labels were **sharpened** by raising them to a power above 1:

![Power sharpening of pseudo-labels for three exponents](/imgs/blogs/birdclef-five-years-of-winning-recipes-11.webp)

The curve shows why it works. A power above 1 crushes small numbers much more than large ones: 0.3 becomes 0.157 at power 1/0.65, while 0.9 only drops to 0.85. Doubtful labels fade, confident ones survive, or as he put it, "only initially confident labels survive". Without it, re-labelling with self-trained models made later rounds fail to converge. Backbones grew each round (B0 to B3 to B4 and eca_nfnet_l0), stochastic depth 0.15 added model noise ("up to +0.005"), a B0 trained on 700 amphibian and insect species added its columns, and inference averaged overlapping SED frames and smoothed with [0.1, 0.2, 0.4, 0.2, 0.1]. Validation was the public board only, and it held: 0.93376 public, 0.93067 private.

<figure class="blog-anim">
<svg viewBox="0 0 760 340" role="img" aria-label="Self-training loop: a teacher labels 5 second soundscape windows, a student trains on train clips mixed with those windows, then the student becomes the next teacher; the public leaderboard score steps 0.909, 0.918, 0.927, 0.93 over four rounds" style="width:100%;height:auto;max-width:820px">
<style>
.st-box{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.st-lbl{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.st-sub{font:500 12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.st-win{fill:var(--background,#fff);stroke:var(--border,#d1d5db);stroke-width:1.5}
.st-tag{fill:var(--accent,#6366f1);opacity:.12}
.st-tagtxt{font:600 12px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle;opacity:0}
.st-line{stroke:var(--text-secondary,#6b7280);stroke-width:1.5;fill:none}
.st-hot{stroke:var(--accent,#6366f1);stroke-width:2.5;fill:none;stroke-dasharray:6 6}
.st-num{font:700 30px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle;opacity:0}
.st-rnd{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle;opacity:0}
@keyframes st-light{0%,8%{opacity:0}18%,80%{opacity:1}92%,100%{opacity:0}}
@keyframes st-glow{0%,8%{opacity:.12}18%,80%{opacity:.45}92%,100%{opacity:.12}}
@keyframes st-train{0%,40%{opacity:0}55%,80%{opacity:1}95%,100%{opacity:0}}
@keyframes st-promote{0%,70%{stroke-dashoffset:48;opacity:0}78%{opacity:1}95%{stroke-dashoffset:0;opacity:1}100%{opacity:0}}
@keyframes st-show{0%,1%{opacity:0}4%,23%{opacity:1}25%,100%{opacity:0}}
.st-a{animation:st-light 4s ease-in-out infinite}
.st-g{animation:st-glow 4s ease-in-out infinite}
.st-d1{animation-delay:.15s}.st-d2{animation-delay:.3s}.st-d3{animation-delay:.45s}.st-d4{animation-delay:.6s}.st-d5{animation-delay:.75s}
.st-tr{animation:st-train 4s ease-in-out infinite}
.st-pr{animation:st-promote 4s ease-in-out infinite}
.st-c{animation:st-show 16s linear infinite}
.st-c2{animation-delay:4s}.st-c3{animation-delay:8s}.st-c4{animation-delay:12s}
@media (prefers-reduced-motion:reduce){.st-a,.st-g,.st-tr,.st-pr,.st-c{animation:none}.st-tagtxt{opacity:1}.st-tag{opacity:.45}.st-tr{opacity:1}.st-pr{opacity:1;stroke-dashoffset:0}.st-c{opacity:0}.st-c4{opacity:1}}
</style>
<rect class="st-box" x="20" y="30" width="150" height="70" rx="10"/>
<text class="st-lbl" x="95" y="62">teacher</text>
<text class="st-sub" x="95" y="82">labels soundscapes</text>
<text class="st-sub" x="420" y="24">unlabelled soundscape, 5 s windows</text>
<rect class="st-win" x="210" y="36" width="64" height="58" rx="6"/><rect class="st-tag st-g" x="210" y="36" width="64" height="58" rx="6"/><text class="st-tagtxt st-a" x="242" y="70">0.9</text>
<rect class="st-win" x="280" y="36" width="64" height="58" rx="6"/><rect class="st-tag st-g st-d1" x="280" y="36" width="64" height="58" rx="6"/><text class="st-tagtxt st-a st-d1" x="312" y="70">0.1</text>
<rect class="st-win" x="350" y="36" width="64" height="58" rx="6"/><rect class="st-tag st-g st-d2" x="350" y="36" width="64" height="58" rx="6"/><text class="st-tagtxt st-a st-d2" x="382" y="70">0.7</text>
<rect class="st-win" x="420" y="36" width="64" height="58" rx="6"/><rect class="st-tag st-g st-d3" x="420" y="36" width="64" height="58" rx="6"/><text class="st-tagtxt st-a st-d3" x="452" y="70">0.0</text>
<rect class="st-win" x="490" y="36" width="64" height="58" rx="6"/><rect class="st-tag st-g st-d4" x="490" y="36" width="64" height="58" rx="6"/><text class="st-tagtxt st-a st-d4" x="522" y="70">0.4</text>
<rect class="st-win" x="560" y="36" width="64" height="58" rx="6"/><rect class="st-tag st-g st-d5" x="560" y="36" width="64" height="58" rx="6"/><text class="st-tagtxt st-a st-d5" x="592" y="70">0.8</text>
<path class="st-line" d="M170 65 L204 65"/>
<path class="st-line" d="M417 100 L417 150"/>
<text class="st-sub" x="520" y="130">pseudo-labelled windows</text>
<rect class="st-box" x="210" y="160" width="140" height="60" rx="10"/>
<text class="st-lbl" x="280" y="186">train clips</text>
<text class="st-sub" x="280" y="206">focal recordings</text>
<text class="st-lbl" x="380" y="196">+</text>
<rect class="st-box" x="410" y="160" width="150" height="60" rx="10"/>
<rect class="st-tag st-tr" x="410" y="160" width="150" height="60" rx="10"/>
<text class="st-lbl" x="485" y="186">student</text>
<text class="st-sub" x="485" y="206">trains on the mix</text>
<path class="st-line" d="M350 190 L404 190"/>
<path class="st-hot st-pr" d="M485 226 L485 270 L95 270 L95 106"/>
<text class="st-sub" x="290" y="290">the student becomes the next teacher</text>
<rect class="st-box" x="600" y="140" width="140" height="120" rx="10"/>
<text class="st-sub" x="670" y="162">public LB</text>
<text class="st-rnd st-c" x="670" y="240">round 1</text><text class="st-num st-c" x="670" y="210">0.909</text>
<text class="st-rnd st-c st-c2" x="670" y="240">round 2</text><text class="st-num st-c st-c2" x="670" y="210">0.918</text>
<text class="st-rnd st-c st-c3" x="670" y="240">round 3</text><text class="st-num st-c st-c3" x="670" y="210">0.927</text>
<text class="st-rnd st-c st-c4" x="670" y="240">round 4</text><text class="st-num st-c st-c4" x="670" y="210">0.93</text>
<text class="st-sub" x="670" y="318">5th round: no gain</text>
<text class="st-sub" x="310" y="330">window label values illustrative; LB values from the 2025 1st-place writeup</text>
</svg>
<figcaption>Noisy-student self-training, 2025 1st place: each round the teacher relabels the soundscape windows, the student trains on train clips mixed with them and takes over as teacher; public LB 0.909, 0.918, 0.927, 0.93 over four rounds.</figcaption>
</figure>

The animation runs the same loop: a teacher labels soundscape windows, a student trains on clips mixed with them, the student becomes the teacher, and the counter steps through the four real public scores.

**2nd, volodymyr vialactea** ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab), [paper_256](https://ceur-ws.org/Vol-4038/paper_256.pdf), [code](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place)). The 2023 winner again, data first. Backbones (tf_efficientnetv2_s, eca_nfnet_l0) were pretrained on a massive Xeno-canto download of roughly 7,400 to 7,800 species, excluding the 2025 species: public 0.83 to 0.84 became 0.86 to 0.87, "a killer feature". Pseudo-labelling had three filters: keep windows whose top probability exceeds 0.5, zero every label below 0.1 ("a key step for removing noisy, unconfident labels"), and swap a soundscape clip in for a training clip with probability 0.4. Public went 0.86, 0.87, 0.89, 0.895 through the first round, 0.90 to 0.91 after the second. Post-processing multiplied every chunk by the file's top probability for the class: "+0.01 weaker models, about +0.005 stronger".

**3rd, Leon&Simon** ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution)). The LeonShangguan of 2022, three years on. Their fix for unreliable validation is a neat one: add 102 species from BirdCLEF 2023, train on 80% of them and validate on the other 20%, which was "much more consistent" than earlier splits. They removed human speech from archive files and added voices as background noise. CNN and SED models on five backbones, focal BCE, model soups, ONNX. A 20-model ensemble reached 0.927 private, but their best leaderboard came from 6 models of each kind without the two NAS backbones.

### 2026: Perch, and labels in the target domain

| What changed in the data or rules | What the winners changed | Evidence |
| --- | --- | --- |
| Perch v2 public and strong; public notebooks using only Perch beat home-grown self-training | Distil Perch embeddings into every CNN; keep Perch native in the blend | 1st: self-training without Perch 0.931 LB; with Perch distillation 0.935+ before any self-training |
| Expert-labelled train soundscapes (1,478 labelled 5 s intervals) | Inject them into batches with capped label weight; validate on them; build site and hour priors | 1st: label sum normalised to 0.5, "After that it started working pretty well" |
| 28 classes with no focal recordings | Learn them from soundscapes, pseudo-labels or external data | overview: focal-only models averaged 0.521 AUC on them, other approaches 0.842 |

| Rank | Team | Private | Public rank | One-line recipe |
| --- | --- | --- | --- | --- |
| 1 | Nikita Babych | 0.96574 | 1 | Perch-distilled CNNs, capped injectors, 2 noisy-student rounds, 0.8/0.2 rank blend with Perch |
| 2 | tennogh | 0.96013 | 12 | own CNNs through 5 pseudo-label rounds without Perch KD, soft AUC + 0.25 BCE, insect specialist |
| 3 | kapenon | 0.95992 | 541 | 3-model OpenVINO ensemble, careful sampling, site and hour priors |

**1st, Nikita Babych again** ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)), and his first finding was that "None of last year's ideas were producing competitive results". A 2-round self-training ensemble without Perch scored 0.931, below public notebooks that used only Perch v2, Google's pretrained bird model ([Perch 2.0 paper](https://doi.org/10.48550/arXiv.2508.04665)). So "I accepted the rules of the club": every CNN is first trained to reproduce Perch v2's embedding of the same clip through a linear projection, with a cosine loss ("converged faster and better than unnormalized MSE"), and only then fine-tuned on labels. That alone gave 0.935+. A few hundred perfect in-domain labels can dominate a batch, so the new labelled soundscapes went in through two **injectors**:

![2026 injectors: labelled and pseudo-labelled chunks on separate focal clips](/imgs/blogs/birdclef-five-years-of-winning-recipes-12.webp)

Each tile is one training sample. The labelled-soundscape injector mixes a real expert-labelled chunk into some focal clips with its labels scaled to sum to 0.5 ("instead of assigning 1 to each label"); before that change it "overfitted quickly". The pseudo-label injector mixes a pseudo-labelled chunk into *other* focal clips with its label sum capped at 0.75, so pseudo-labels cannot "pull the entire signal toward themselves". The rule printed in bold in his writeup: "the two injectors **must not overlap**". The inset: 0.935 supervised, 0.950 after two rounds, 0.949 after three.

Three more choices reverse earlier years. Inputs went *back* to 5 seconds: "Stripping context beyond the labeled 5-second chunk tells the model where to focus". Extra Xeno-canto and iNaturalist data "made results consistently worse" (except for the amphibian and insect specialist, trained on 41,127 samples of 1,903 species). And diversity was engineered on purpose: "I re-distilled backbone each time", with SED, MLP and genus-level heads (a genus model "was enough to get the main genus signal" for rare frogs, about +0.001 to 0.002). Nine fine-tuned models (regnety_032, eca_nfnet_l0, tf_efficientnetv2_s, a tf_efficientnet_b3 specialist, one distilled from AudioProtoPNet) were rank-blended at 0.8 with native Perch v2 at 0.2. He used Claude Code for the software and kept the modelling decisions himself.

**2nd, tennogh** ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a), [code](https://github.com/FlorentinGe/Birdclef2026-2ndplace)), a self-described "relative beginner". The interesting decision is a refusal: Perch distillation gave about +0.02 per backbone (0.881 to 0.896 at the time) but made models more correlated with each other, so "I decided to not use it at all to preserve ensembling potential (unclear if that was a good idea or not)". His CNNs started from the 2025 2nd place's Xeno-canto-pretrained backbones, went through five soundscape pseudo-label rounds with soundscape chunks *substituted* for training clips, and ended on soft AUC loss plus 0.25 BCE. An insect specialist added 0.002 to 0.004. The final ensemble added a public Perch notebook and a public Distilled SED at near-equal weights: "I credit the equal-weighted ensemble and the relative lack of LB overfitting strategies with my final result".

**3rd, kapenon** ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution)), who climbed from public 541 to private 3, the biggest jump in six years. Three OpenVINO models: the 2025 2nd-place EfficientNetV2-S fine-tuned without pseudo-labels (weight 0.4), the same with pseudo-labels (0.2, because the two share features), and a Perch-distilled seresnext26t (0.4). One pseudo-label round only. His stated lever was sampling: "**I paid special attention to the sampling strategy.**" Batch shares of focal, labelled and unlabelled windows (0.7 / 0.1 / 0.2 in one setting), rare-species upsampling, and site weighting by `1/sqrt(site_count)`. Post-processing fused site and hour priors in logit space. His honest admission: "My own ideas could not beat methods based on publicly shared information".

## 5. The cross-year matrix

![Cross-year technique matrix: 11 techniques by 18 top-three teams](/imgs/blogs/birdclef-five-years-of-winning-recipes-3.webp)

Filled means the writeup states the technique; empty means it describes that part without it; a question mark means it does not say. Per-year split in order 2021 to 2026:

| Technique | N of 18 | Per year | Direction |
| --- | --- | --- | --- |
| Temporal or file-level post-processing | 13 | 3, 2, 0, 3, 3, 2 | dipped to zero with cmAP, back with AUC |
| SED or attention-pooling head | 12 | 1, 2, 3, 0, 3, 3 | dominant except 2024 |
| Past-year or extra Xeno-canto training data | 12 | 0, 1, 3, 2, 3, 3 | rose, then became a pretraining asset |
| Pseudo-labels on unlabelled soundscapes | 9 | 0, 0, 0, 3, 3, 3 | appeared the year the data did |
| Input longer than 5 s | 8 | 3, 2, 1, 1, 1, 0 | fell |
| CPU export (ONNX, OpenVINO, TorchScript) | 8 | 0, 0, 3, 2, 2, 1 | arrived with the CPU rule (several "not stated") |
| Pretrained bioacoustic model in any role | 7 | 0, 2, 0, 2, 0, 3 | in and out, then everywhere |
| Distillation into a faster student | 6 | 0, 0, 0, 2, 1, 3 | rose |
| Tuned decision threshold | 5 | 3, 2, 0, 0, 0, 0 | gone with the F1 metric |
| Two or more pseudo-label rounds | 5 | 0, 0, 0, 1, 2, 2 | rose |
| Separate nocall model or class | 3 | 2, 0, 1, 0, 0, 0 | gone |

Top three is a small sample, but over the full top 10 the picture holds: pseudo-labelling at 7 of 10 in 2024 and 10 of 10 in 2025. The 2026 2nd place's distillation cell counts a public Distilled SED member; his own models were not distilled.

## 6. What rose, what fell, and why

**Fell: the nocall detector.** In 2021 more than half the windows were empty and the metric scored `nocall` like a species. Once the metric stopped scoring silence, silence was just "low score for everyone", which any classifier already outputs. The last trace is adsr's 2023 "nocall" class among 659 outputs. Team Kefir tried a 183rd nocall class in 2024: "There was no improvement in the public score."

**Fell: thresholds.** From 2023 the metric needs none, which (our reading) freed effort for data and labels.

**Dipped and returned: post-processing.** None of 2023's top three gained from it; under AUC it came straight back (smoothing kernels, file-maximum multipliers, site and hour priors). The 2026 overview measured the priors across the top 20: macro AUC "by an average of 0.024 (from 0.938 to 0.962)".

**Rose: pseudo-labelling, then self-training.** Before 2024 there were no unlabelled target soundscapes to label; the year they appeared, all three winners used them. The method then got deeper (one round in 2024, four in 2025) and more careful about noise: sharpening powers, confidence thresholds, zeroing small values, capped label sums. The open design question is how pseudo-labelled audio enters the batch: added on top of a clip (2024 2nd, 2025 1st), substituted for it (2025 2nd, 2026 2nd), or injected with capped weight (2026 1st).

**Rose: distillation into a small student.** The CPU budget made big models useless at submission time but priceless before it:

![Where the pretrained bird model sits in the pipeline, 2022 to 2026](/imgs/blogs/birdclef-five-years-of-winning-recipes-7.webp)

2022: the model is the submission. 2023: a teacher copied by small students. 2024: a data cleaner and labeller. 2026: inside every student's backbone *and* in the final blend. It got more useful the earlier it moved, because earlier positions do not count against the clock.

**Fell, then reversed: long inputs.** 2021's top three all trained on more than 5 seconds; the 2026 winner went back to 5. Our reading of the two forces: long inputs help when labels are vague in time and calls are long (frogs and insects in 2025); short inputs help when you have labels that are exact to the 5-second window (2026's expert-labelled soundscapes), because extra context then only adds noise. Same technique, opposite verdict, both correct for their data.

**Came and went: SED heads.** 12 of 18 slots, but none in 2024's top three, where plain backbones were faster under 120 minutes. By 2025 SED was back everywhere.

## 7. What stayed the same

![Top-1 to top-10 and top-1 to top-3 private score gaps per year](/imgs/blogs/birdclef-five-years-of-winning-recipes-14.webp)

Scores cannot be compared across years (different metrics), but gaps within a year can. Outside 2022 the top ten finished within 0.02 every year. Five things held throughout:

1. **The front end.** Every winner fed a log-mel spectrogram, at 32 kHz, into a 2D CNN. Constant-Q transforms, PCEN, LEAF and other learned front ends appear in the "did not work" lists of 2023 1st, 2023 4th, 2024 4th and 2025 7th. The parameters moved, the idea did not.
2. **ImageNet-pretrained image backbones, small.** EfficientNet B0 to B4 and V2-S, eca_nfnet_l0, RegNetY, ResNeSt, ConvNeXt. The budget kept them small from 2023 on.
3. **Mixup in some form.** Within and between recordings (2021), OR-mixup (2022, 2023), soundscape mixing (2024, 2025), injectors (2026). Our reading: adding two sounds and their labels is honest augmentation, because that is what a soundscape is.
4. **Ensembles.** From 18 checkpoints (2021 3rd) to 3 models (2023 1st) to 9 plus Perch (2026 1st). The CPU limit shrank them; diversity got engineered instead of bought with size.
5. **No trustworthy validation.** 2021's bootstrapped CV had a spread wider than the top ten; 2023's 2nd place: "CV does not show correlation with LB"; 2025's 1st validated on the public board only. Only 2026's labelled soundscapes gave the winner a split he trusted. 2024's 1st, 2nd and 3rd all left a better private run unselected.

## 8. What did not work, across years

| Idea | Who reported it failing | Year |
| --- | --- | --- |
| Hard-gating windows with the nocall detector | 1st (Dr. Kitamura's team) | 2021 |
| Hand-labelling candidate no-calls to clean pseudo-labels | 2nd (griffith) | 2023 |
| CQT and LEAF front ends; transformers like ECAPA-TDNN; the 2021 2nd-place model | 1st (Volodymyr) | 2023 |
| Knowledge distillation; any post-processing | 3rd (adsr) | 2023 |
| BCE and focal loss vs cross-entropy; extra Xeno-canto data | 1st (Team Kefir) | 2024 |
| Concatenating pseudo-labelled data in batches; low Beta mixup weights; extra target-species Xeno-canto | 1st (Babych) | 2025 |
| Inputs longer than 5 s; any pseudo-labels on distilled models without capping; extra data | 1st (Babych) | 2026 |
| GeM pooling; smoothing; pseudo-labelling the insect specialist | 2nd (tennogh) | 2026 |

Each failure worked somewhere else: distillation failed for adsr in 2023 and won 2024 and 2026; extra Xeno-canto data won 2023 and hurt 2024 and 2026; long inputs won 2025 and failed 2026. This is a list of ideas checked against the wrong year, not of bad ideas.

## 9. Lessons that transfer

1. **Read the rules as a design document.** GPU removed, export arrives; threshold-free metric, thresholds vanish; unlabelled target audio, pseudo-labels arrive; labelled target audio, injectors and priors arrive.
2. **Spend unlimited compute where the clock does not run.** The submission budget only covers inference. Big teachers, many pseudo-label rounds and ensembles of ensembles all fit before submission time (NVBird 2024: "The CPU limit binds submission, not pseudo-label generation").
3. **Measure the data before modelling it.** The 2021 winner submitted all-`nocall` to learn the empty share; the 2023 winner found the 500-file cap in a `value_counts()`.
4. **Control pseudo-label noise explicitly.** Sharpen, threshold, zero the tail, cap label sums, sample by confidence. The 2025 winner's later rounds would not converge without it.
5. **Make ensemble members different on purpose.** Different mels, heads, teachers and label spaces beat more copies of the best model (2026 1st and 3rd; 2026 2nd gave up a +0.02 single-model gain to keep it).
6. **Do not reuse last year's recipe without re-testing it.** Lasseck in 2024 and Babych in 2026 both found their previous year's methods stopped working, then won or nearly won by rebuilding.

**If you enter a competition like this:**

- Write down the budget, the metric's threshold behaviour and the target-domain data before any model code.
- Submit trivial baselines to measure the board.
- Build the fast CPU pipeline first: spectrograms once, ONNX or OpenVINO, a timer.
- Use the biggest pretrained bird model offline, as filter, labeller or teacher.
- Pseudo-label target audio; add rounds only with a noise control.
- Keep the ensemble diverse and near-equally weighted.

[Cornell Birdcall Identification](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) and [Rainforest Connection Species Audio Detection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) show where the 2021 recipe came from.

## References

### Competition

- BirdCLEF 2021, Kaggle: [competition page](https://www.kaggle.com/competitions/birdclef-2021)
- BirdCLEF 2022, Kaggle: [competition page](https://www.kaggle.com/competitions/birdclef-2022)
- BirdCLEF 2023, Kaggle: [competition page](https://www.kaggle.com/competitions/birdclef-2023)
- BirdCLEF 2024, Kaggle: [competition page](https://www.kaggle.com/competitions/birdclef-2024)
- BirdCLEF+ 2025, Kaggle: [competition page](https://www.kaggle.com/competitions/birdclef-2025)
- BirdCLEF+ 2026, Kaggle: [competition page](https://www.kaggle.com/competitions/birdclef-2026)
- CLEF overview papers: [BirdCLEF 2021 (paper-123)](https://ceur-ws.org/Vol-2936/paper-123.pdf), [BirdCLEF 2022 (paper-154)](https://ceur-ws.org/Vol-3180/paper-154.pdf), [BirdCLEF 2023 (paper-164)](https://ceur-ws.org/Vol-3497/paper-164.pdf), [BirdCLEF 2024 (paper-184)](https://ceur-ws.org/Vol-3740/paper-184.pdf), [BirdCLEF+ 2025 (paper_232)](https://ceur-ws.org/Vol-4038/paper_232.pdf), [BirdCLEF+ 2026 (paper317)](https://ceur-ws.org/Vol-4283/paper317.pdf)

### Writeups by rank

- 2021 1st, Dr.北村の愉快な仲間たち: [quick solution](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), [detailed solution](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927), [CLEF paper-136](https://ceur-ws.org/Vol-2936/paper-136.pdf)
- 2021 2nd, new baseline: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution), [CLEF paper-134](https://ceur-ws.org/Vol-2936/paper-134.pdf)
- 2021 3rd, Shiro: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission)
- 2022 1st, KDL: [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)
- 2022 2nd, LeonShangguan: [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten)
- 2022 3rd, UEMU & slime: [writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution), [CLEF paper-170](https://ceur-ws.org/Vol-3180/paper-170.pdf)
- 2023 1st, Volodymyr: [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y)
- 2023 2nd, griffith: [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), [CLEF paper-172](https://ceur-ws.org/Vol-3497/paper-172.pdf)
- 2023 3rd, adsr: [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-), [CLEF paper-175](https://ceur-ws.org/Vol-3497/paper-175.pdf)
- 2023 4th, atfujita: [writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation)
- 2024 1st, Team Kefir: [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution)
- 2024 2nd, adsr: [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution), [CLEF paper-199](https://ceur-ws.org/Vol-3740/paper-199.pdf)
- 2024 3rd, NVBird: [writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution)
- 2025 1st, Nikita Babych: [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- 2025 2nd, volodymyr vialactea: [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab), [CLEF paper_256](https://ceur-ws.org/Vol-4038/paper_256.pdf)
- 2025 3rd, Leon&Simon: [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution)
- 2026 1st, Nikita Babych: [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)
- 2026 2nd, tennogh: [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a)
- 2026 3rd, kapenon: [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution)

### Code

- 2021 1st: [namakemono/kaggle-birdclef-2021](https://github.com/namakemono/kaggle-birdclef-2021)
- 2021 2nd: [ChristofHenkel/kaggle-birdclef2021-2nd-place](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place)
- 2023 1st: [VSydorskyy/BirdCLEF_2023_1st_place](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place)
- 2023 2nd: [LIHANG-HONG/birdclef2023-2nd-place-solution](https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution)
- 2024 3rd: [jfpuget/birdclef-2024](https://github.com/jfpuget/birdclef-2024), [ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter](https://github.com/ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter), [TheoViel/kaggle_birdclef2024](https://github.com/TheoViel/kaggle_birdclef2024)
- 2025 2nd: [VSydorskyy/BirdCLEF_2025_2nd_place](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place)
- 2026 2nd: [FlorentinGe/Birdclef2026-2ndplace](https://github.com/FlorentinGe/Birdclef2026-2ndplace)

### Papers and other sources

- Xie et al., Self-training with Noisy Student improves ImageNet classification: [arXiv 1911.04252](https://arxiv.org/abs/1911.04252)
- Huang et al., Deep Networks with Stochastic Depth: [arXiv 1603.09382](https://arxiv.org/abs/1603.09382)
- Perch 2.0: [arXiv 2508.04665](https://doi.org/10.48550/arXiv.2508.04665)
- [How Kaggle audio competitions work: from whale calls to soundscapes](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Kaggle BirdCLEF 2021: how the winners learned to hear silence](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [Kaggle BirdCLEF 2022: what to do with a bird that has five recordings](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [Kaggle Cornell Birdcall Identification: training on clean birds, grading on a noisy forest](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Kaggle Rainforest Connection Species Audio Detection: what the winners did with the labels nobody gave them](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
