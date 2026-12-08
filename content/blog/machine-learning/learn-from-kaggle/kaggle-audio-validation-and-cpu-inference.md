---
title: "Validation and CPU inference for audio competitions"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of 20 Kaggle audio and speech competitions from 2013 to 2026 on two problems that decide the private leaderboard: building a validation that predicts a test set recorded somewhere else, and fitting an ensemble into a CPU-only clock with ONNX, OpenVINO, a shared front end and a timer. Every claim traced to a team, a rank and the number its writeup reports."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "speech", "cross-validation", "domain-shift", "openvino", "onnx", "cpu-inference", "birdclef"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Two problems sit between a good audio model and a good private score. **Validation:** training audio (clean, close-up recordings) rarely sounds like test audio (faint, crowded field recordings), so random k-fold CV flatters you; in 11 of the 20 competitions here a writeup reports that CV failed to track the leaderboard. Teams that still trusted a number built it to sound like the test: folds grouped by recording, labelled soundscapes held out, synthetic soundscapes with the right share of silence, a bootstrap of the private split to measure the luck (BirdCLEF 2021 2nd: standard deviation 0.0365, wider than the whole top-ten spread of 0.0194), and adversarial validation (G2Net 2021 3rd: AUC 0.5, trust CV). Where nothing worked, they used the public board and **hedged the final pick**. **The CPU clock:** since BirdCLEF 2023 the GPU is off, leaving 0.14 to 0.75 seconds per 5-second window. Winners spent it on many small models: spectrogram computed **once**, ONNX or OpenVINO (20 to 50% faster as reported), quantisation only after measuring its cost (0.01 for two 2024 teams), and a **timer** in the loop. Two 2023 top-ten teams report more than 60 and more than 70 timeouts.

This technique post draws on all 20 competitions of the series; every "team X did Y" names the competition, the rank and the reported number, or says "no delta reported".

![Synthetic close-up training clip split into folds next to a faint test soundscape](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-1.webp)

If spectrograms are new, start with [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception); [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) covers code competitions and CPU budgets. The **public leaderboard** scores a visible slice of the test set during the contest; the **private leaderboard** scores the rest at the end and decides the prizes.

## 1. The problem, shown on sound

Think of a driving test. You practise on an empty car park on a sunny afternoon, then sit the exam in city traffic at night. Your practice lap times are precise and repeatable, and they tell you almost nothing about the exam. That is what local validation looks like in most audio competitions.

In the figure above, the training clip on the left is a typical Xeno-canto recording: one bird, close to the microphone, loud, repeated. The test clip on the right is a field soundscape: the same species far away, two others calling over it, rain filling the low band, and long stretches of nothing. A model can score near-perfect on held-out chunks of the left kind and far lower on the right kind. Team Epoch (BirdCLEF 2024, 247th) reported exactly this pattern: once local AUROC reached about 0.995, it stopped predicting the public score above about 0.98.

The cost of a validation that lies shows up as the **shake-up**: the reshuffle between the public and the private board.

![Public to private rank arrows for fourteen teams across seven competitions](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-2.webp)

Look at where the arrows start. The Cornell 2020 winner was public 7th; HOPE (21st) rose from about 364th "by trusting its own validation"; BirdCLEF+ 2026's kapenon went from 541st to 3rd. Public leaders fall: NUDT (Freesound 2018), Milakov (MLSP 2013) and Team Cerberus (BirdCLEF 2024), each to 4th.

The quiet boards (RFCx 2021, G2Net 2021, BirdCLEF+ 2025, whose public 1st stayed 1st) are where test data looked like training data. Part one is about getting there on purpose.

## 2. Validation that predicts the private board

A validation set has one job: rank two models the same way the private board will. It does not need to match the private score; it needs to **agree on the order**. Five variants appear in the writeups, and they stack.

### 2.1 Folds that respect the recording

**Analogy.** If you cut one photo into twenty tiles and put ten in the exam, a student who memorised the other ten tiles recognises the photo, not the subject.

**Picture.** A 2-minute recording cut into 5-second chunks gives 24 training examples that share a microphone, a room, a distance and often the same individual bird. A random split scatters them on both sides of the line.

![Random chunk split leaks recordings across folds; grouped split does not (toy: 1.000 vs 0.858)](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-3.webp)

**Mechanism.** The model learns the recording's fingerprint (hiss, reverb, gain) as a shortcut to the label. In a random split, validation chunks carry the fingerprint of their training siblings, so the shortcut works and the score inflates. Grouping by recording, or by the person who recorded it, removes the shortcut from validation. The toy below is illustrative, not any team's code: 60 synthetic recordings of 20 chunks, each with its own random fingerprint, and a 1-nearest-neighbour classifier.

```python
# Illustrative toy: chunks of the same recording leak across a random split.
import numpy as np
rng = np.random.default_rng(0)
n_rec, chunks, dim = 60, 20, 16
species = rng.integers(0, 2, n_rec)                  # 2 species
rec_fingerprint = rng.normal(0, 1.0, (n_rec, dim))   # microphone, room, distance
species_signal = np.array([[0.35] * dim, [-0.35] * dim])
X = np.concatenate([species_signal[species[r]] + rec_fingerprint[r]
                    + rng.normal(0, 0.3, (chunks, dim)) for r in range(n_rec)])
y = np.repeat(species, chunks); rec = np.repeat(np.arange(n_rec), chunks)

def knn_acc(tr, va):                                  # 1-nearest-neighbour
    d = ((X[va][:, None, :] - X[tr][None, :, :]) ** 2).sum(-1)
    return (y[tr][d.argmin(1)] == y[va]).mean()

idx = rng.permutation(len(y)); va_rand = idx[:len(y) // 5]
tr_rand = idx[len(y) // 5:]
va_recs = rng.choice(n_rec, n_rec // 5, replace=False)
va_grp = np.where(np.isin(rec, va_recs))[0]; tr_grp = np.where(~np.isin(rec, va_recs))[0]
print(f"random chunk split : {knn_acc(tr_rand, va_rand):.3f}")
print(f"grouped by recording: {knn_acc(tr_grp, va_grp):.3f}")
```

```console
random chunk split : 1.000
grouped by recording: 0.858
```

A perfect 1.000 is the warning sign: the nearest neighbour of every validation chunk is a sibling from the same recording. Grouped, the same model drops to 0.858, which is what it actually knows about species.

**Who did it.** SidChin (RFCx 2021, 3rd) split 5 folds by recording; bilzard (BirdCLEF 2022, 23rd) grouped 3 folds by recordist (no delta reported). Most BirdCLEF winners stratified by species instead; Volodymyr (BirdCLEF 2023, 1st) found its "rank correlation was pretty good" (CV 0.9083, private 0.76392). Grouping fixes the leak inside the training data, not the focal-to-soundscape gap.

### 2.2 A validation set that sounds like the test

**Analogy.** If the exam is in night traffic, practise a few laps in night traffic, even if you have only a few.

**Picture.** The test is a long recording cut into 5-second windows, many of them empty. A test-like validation set has the same shape: windows, background, and the right share of silence.

![A synthetic test-like soundscape with call and no-call windows, plus four real recipes](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-4.webp)

**Mechanism.** There are two ways to get one. Use the few **labelled soundscapes** the host provides, or **synthesise** soundscapes by pasting focal calls over background noise. The share of "nocall" windows matters because the metrics punish false alarms on empty windows: Cornell 2020 and BirdCLEF 2021 scored "nocall" as a class.

**Who did it.**

- **Cornell 2020.** The Birds by Alfred Hitchcock (5th) built "500-800 clips" from 6 external records plus 2 example soundscapes, as three sets at 50%, 60% and 80% nocall (no delta reported). Birdcall of Duty (18th) used 46% multi-bird and 54% nocall clips, "correlated with public and private LB". [DimaBert]UsuSani (4th) scored the host's example audio, which "correlates well with LB till 0.607 point" and then stopped ranking models.
- **BirdCLEF 2021.** Dr.北村の愉快な仲間たち (1st) searched the threshold on the labelled `train_soundscapes` (CV 0.833286 to 0.837063). Ed and Satoru (10th) weighted the score 0.63 nocall F1 plus 0.37 call F1; CPMP (11th) 0.54 plus 0.46.
- **Later.** Team Cerberus (BirdCLEF 2024, 4th) used a synthetic validation set (no delta reported). Leon&Simon (BirdCLEF+ 2025, 3rd) held out 20% of 102 BirdCLEF 2023 classes: "much more consistent". DT_shakeup (Bengali.AI Speech 2023, 11th) validated on the out-of-distribution example clips, which "aligns well with the public LB". Nikita Babych (BirdCLEF+ 2026, 1st) tuned post-processing on two labelled-soundscape splits averaged and beat leaderboard-tuned values (private 0.96574).

The test-like set is always small, so averaging over several splits or several silence rates is what makes it stable.

### 2.3 Measure the luck: bootstrap the private split

**Analogy.** Before trusting a poll that says 52 to 48, ask how much the number moves if you call a different thousand people.

**Picture.** Draw many random subsets the size of the private board from your validation set, score each, and look at the spread.

![Bootstrap spread of BirdCLEF 2021 2nd place (std 0.0365) against the top-ten spread of 0.0194](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-5.webp)

**Mechanism.** If the per-file scores have standard deviation $\sigma$ and the private board holds $n$ files, the standard error of the private mean is roughly

$$
\mathrm{SE} \approx \frac{\sigma}{\sqrt{n}},
$$

and two submissions whose true difference is smaller than about two standard errors are a coin toss on the board. The bootstrap measures this without the formula's assumptions.

**Who did it.** "new baseline" (BirdCLEF 2021, 2nd) dropped three bird-free files from its soundscape CV (which had run "close to 0.84"), then drew 10 subsets of 80%, each resampled 50 times at 65%, the private share: 500 subsets. Mean 0.800, standard deviation 0.0365, range 0.706 to 0.906. The whole private top ten sat within 0.0194. Their final ensemble: CV 0.8000, public 0.7998, private 0.6893. The CV predicted public almost exactly and missed private by 0.11; the bootstrap said that was possible. GOGOGO (G2Net 2021, 3rd) did the same thing a different way: its second submission held 16% of the out-of-fold predictions out of the blend-weight fit to simulate the private board, and the holdout estimate matched the private 0.8828 for one submission.

The toy shows the public-slice version of the same luck: two models where B is slightly better, scored on random 35% slices of 80 files. Illustrative, not any team's code.

```python
# Illustrative toy: how often does a 35% public slice rank two models wrongly?
import numpy as np
rng = np.random.default_rng(1)
n_files = 80                                   # e.g. 80 test soundscapes
a = rng.normal(0.80, 0.15, n_files)                 # model A, per-file score
b = a + 0.01 + rng.normal(0, 0.05, n_files)         # model B, about 0.01 better
wrong, gaps = 0, []
for _ in range(10_000):
    pub = rng.permutation(n_files)[:int(0.35 * n_files)]   # 28 files public
    gaps.append(b[pub].mean() - a[pub].mean())
    wrong += b[pub].mean() < a[pub].mean()
print(f"true gap on all files : {b.mean() - a.mean():+.4f}")
print(f"public gap, std       : {np.std(gaps):.4f}")
print(f"public slice says A>B : {wrong / 10_000:.1%} of draws")
```

```console
true gap on all files : +0.0037
public gap, std       : 0.0072
public slice says A>B : 31.3% of draws
```

With a true gap of 0.0037 and a public-slice standard deviation of 0.0072, the public board ranks the worse model first in almost a third of draws. In BirdCLEF 2023 the top three finished within 0.00083 and in BirdCLEF 2024 within 0.000421, far inside that noise.

### 2.4 Adversarial validation: can a model tell train from test?

**Analogy.** Shuffle exam questions into your practice deck and ask a friend to pick them out. If they cannot, your practice is representative.

**Picture.** Train a classifier to label each example "train" or "test" and look at its scores.

![Adversarial validation: overlapping score humps (AUC 0.5) versus separated humps (AUC near 1)](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-6.webp)

**Mechanism.** The classifier's ROC AUC is the probability that a random test example scores higher than a random training example:

$$
\mathrm{AUC} = P\big(s(x_{\text{test}}) > s(x_{\text{train}})\big).
$$

At 0.5 the two sets are indistinguishable and an ordinary k-fold CV is a fair estimate. Near 1 they are separable, and the examples the classifier finds most test-like are the ones to validate on.

**Who did it.** GOGOGO (G2Net 2021, 3rd) got adversarial AUC 0.5 and concluded "trust CV"; G2Net's board barely moved and EventHorizon (2nd) saw CV, public and private move together. Camphora (Bengali.AI Speech 2023, 3rd) trained a model on the validation split and used it to filter training data, "something like an adversarial validation"; it reports no isolated delta for that step. Bengali is the counter-case: 17 of the 18 test domains were out of distribution, and neilus (14th) went to "LB-only validation" because the shift was "too significant".

### 2.5 When CV breaks: the public board and the hedge

Sometimes nothing local tracks the leaderboard. The writeups describe three shapes of failure, shown below with their real numbers.

![CV and leaderboard moving together, CV flat, and CV falling while private rises](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-7.webp)

- **Moves together.** EventHorizon (G2Net 2021, 2nd): 5 models at CV 0.88242, public 0.8839, private 0.8825; 20 models at 0.88283, 0.8845, 0.8829. Here CV is a fine guide.
- **Flat CV, rising LB.** birdcall revenge (RFCx 2021, 5th): CV 0.7889, 0.7766, 0.7887 over three stages while public went 0.842, 0.874, 0.949 and private 0.865, 0.878, 0.951. The CV could not see what the stages were fixing.
- **Falling CV, rising private.** griffith (BirdCLEF 2023, 2nd): over an ablation, CV fell from 0.86741 to 0.85610 while private climbed from 0.71667 to 0.73141. "CV does not show correlation with LB", so CV became a guardrail against bugs rather than a selector.

Others report the same without numbers: Ryan Wong (Cornell 2020, 1st), "My CV didn't match the public LB at all"; Watercooled (RFCx 2021, 1st), "no good correlation" after 173 submissions; Lasseck (BirdCLEF 2024, 2nd), "Almost all attempts that improved local CV didn't improve or even decreased public LB score"; tennogh (BirdCLEF+ 2026, 2nd), about 0.2 correlation. In speech, Heng-Ryan-See (TF Speech 2018, 1st) saw 0.95 to 0.97 validation against 0.86 to 0.88 on the board, and sergey.kozub (Text Normalization English, 1st) validated on the board because local CV (0.9990) was "much" higher.

When the public board is the signal, the risk moves to the **final pick**: Kaggle lets you choose two submissions, and the best one is often not chosen.

![Selected versus best unselected private scores for four top teams](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-8.webp)

The longest dumbbell is Lasseck's: his third pseudo-label round would have scored 0.69527 and won BirdCLEF 2024, but public "didn't show the expected improvement". The hedge is simple: UEMU & slime (BirdCLEF 2022, 3rd) "couldn't find a good CV" and picked one best-public and one low-threshold submission "to prevent the shake-up" (0.8126 and 0.8071 private). The counter-lesson: Dorfer (Freesound 2018, 2nd) selected on 4-fold CV over about 900 verified clips per fold, three times the public slice, and rose from public 9th to private 2nd; "default" (MLSP 2013, 8th) wrote "I should have trusted the 10-fold CV results" (0.94042, two places higher).

A related trap is the **leak**, a feature that predicts the label only because of how the data was assembled: file order in Whale Detection 2013 (legal there, about +0.003 for SluiceBox), file size and timestamp in the ICML 2013 Redux (0.9973 "without reading the audio files", reported by the 2nd-place team and fixed, after which it scored 0.59). A leaked CV predicts nothing.

## 3. Fitting an ensemble into a CPU clock

### 3.1 The clock, per window

**Analogy.** A kitchen has 90 minutes to serve 700 plates. The question is not "how good is the chef" but "how many seconds per plate".

From BirdCLEF 2023 onward, inference runs in an offline Kaggle notebook with the GPU switched off. Divide the budget by the number of 5-second windows and you get the number that decides the architecture.

![Seconds of CPU per 5-second window, Cornell 2020 to BirdCLEF+ 2026](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-9.webp)

$$
t_{\text{window}} = \frac{T_{\text{budget}}}{N_{\text{files}} \cdot W_{\text{per file}}}
$$

For BirdCLEF 2024: 120 minutes is 7,200 seconds, about 1,100 files of 4 minutes is 1,100 × 48 = 52,800 windows, so about 0.14 seconds per window for loading, spectrograms and every model. BirdCLEF+ 2025: 90 minutes, about 700 one-minute files, 0.64 s per window. BirdCLEF+ 2026: 90 minutes on 2 cores, about 600 files, 0.75 s, where one unoptimised Perch 2.0 pass took 30 to 45 minutes. Earlier contests allowed 9 hours on CPU; Bengali.AI Speech 2023 allowed 9 hours but 13 GB of RAM, which bound its language models.

The budget turns into a model count. The toy below uses made-up per-window costs, so its outputs are illustrative only.

```python
# Illustrative toy: how many models fit a CPU budget?
budget_min, safety = 90, 0.85         # keep 15% for machine-speed variance
files, windows_per_file = 700, 12     # 700 one-minute files, 5-second windows
mel_once_min = 4.0                    # front end computed once, shared
per_window_ms = {"b0_224": 55, "b0_small": 30, "v2s": 120, "big_teacher": 600}

windows = files * windows_per_file
left = budget_min * safety - mel_once_min
print(f"windows: {windows}, minutes for models: {left:.1f}")
for name, ms in per_window_ms.items():
    per_model = windows * ms / 1000 / 60
    print(f"{name:12s} {per_model:6.1f} min/model -> fits {int(left // per_model)}")
```

```console
windows: 8400, minutes for models: 72.5
b0_224          7.7 min/model -> fits 9
b0_small        4.2 min/model -> fits 17
v2s            16.8 min/model -> fits 4
big_teacher    84.0 min/model -> fits 0
```

The big teacher does not fit, which is why the BirdCLEF recipe became "big teacher offline, small students online" (see [*Pseudo-labelling and distillation for audio*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation)). atfujita (BirdCLEF 2023, 4th) distilled a Google classifier too slow for 2 CPU hours; distillation alone moved private from 0.70782 to 0.72752.

### 3.2 Compute the front end once

**Analogy.** Peel the potatoes once, not once per dish.

**Picture.** Every model in a BirdCLEF ensemble reads a mel spectrogram. If each model computes its own, you pay for the spectrogram N times.

![One shared spectrogram feeding many models versus one spectrogram per model](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-10.webp)

**Mechanism.** Decoding audio and computing the short-time Fourier transform is a fixed cost per window that can rival a small CNN's forward pass on CPU. Computed once and cached in RAM, it is paid once for the whole ensemble.

**Who did it.** adsr (Lasseck, BirdCLEF 2023, 3rd) computed mels once in RAM for every TorchScript model: 3 models became "at least 7". NVBird (BirdCLEF 2024, 3rd) ran 14 weight sets from one mel computation, 5 folds of EfficientViT-B0 in 40 minutes. Sinan Calisir (BirdCLEF+ 2026, 6th) exported each ensemble as one OpenVINO graph, waveform in, log-mel once, which saved 7 to 8 minutes spent on more models. Aphysict (BirdCLEF 2023, 12th) used a Convmelspec layer so the front end exports with the model; Babych (BirdCLEF+ 2025, 1st) computed the spectrogram once over overlapping 20-second chunks (+0.002 to 0.003).

### 3.3 Export and quantise

**Analogy.** A recipe written for a home kitchen runs faster once a professional kitchen rewrites it for its own stations.

**Mechanism.** PyTorch in eager mode runs one Python call per layer. **TorchScript** and **ONNX** freeze the graph so a runtime can fuse operations; **ONNX Runtime** runs it on CPU with its own kernels; **OpenVINO** is Intel's CPU runtime, which compiles the graph further for Intel cores. **Quantisation** stores weights (and sometimes activations) as 8-bit integers or 16-bit floats, so each multiply is cheaper, at some cost in accuracy.

![Reported speed-ups and accuracy costs of ONNX, OpenVINO and INT8](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-11.webp)

**Who did it, and what it bought.**

- **Gains.** Aphysict (BirdCLEF 2023, 12th) about 50% faster; griffith (2023, 2nd) "about 40%" for 7 models, though `eca_nfnet_l0` would not convert; Synergy (2023, 9th) about 20%; Team Cerberus (2024, 4th) OpenVINO INT8 via NNCF, 30 to 40%; Team Unicorn (2024, 7th) INT8 on the SED encoder, 100 to 80 minutes.
- **Costs.** Team Unicorn's CNN lost 0.01 to quantisation. NVBird (2024, 3rd): OpenVINO 2× faster than PyTorch but "a drop of about 0.01" against ONNX, so they shipped ONNX. Arunodhayan (BirdCLEF+ 2026, 19th): FP16 OpenVINO "did not work" (0.923).
- **Nothing.** anonamename (2023, 6th): OpenVINO "no faster than ONNX". adsr (2023, 3rd): faster "only for small batch sizes", so TorchScript. Volodymyr (2023, 1st): ONNX "slightly" faster, a week of quantisation with "no success".

A 0.01 drop is larger than the whole top three of BirdCLEF 2023 or 2024, so measure speed and score on your own validation before shipping.

### 3.4 Model count versus model size

Once the per-window cost is known, the remaining question is how to spend the clock: one strong model, a few distilled ones, or many small ones.

![How four teams filled a 120-minute CPU budget with models](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-12.webp)

The winners' answer since 2023 has been **many small models**. Team Kefir (BirdCLEF 2024, 1st) chose plain EfficientNet-B0 and RegNetY-008 because they ran faster than SED heads, and fit 6 in about 2 hours. Lasseck (2024, 2nd) found his baseline took over an hour, switched to small-image B0 at under 12 minutes, and gave each model a time slot inside a 2-hour timer; in 2023 he left a ResNet-50 that scored 0.7482 unused in favour of more fast backbones. Yevhenii Maslov (2023, 5th) spread 15 fold models across cores in ONNX Runtime; volodymyr vialactea (BirdCLEF+ 2025, 2nd) ran 15 FP16 OpenVINO models picked by Optuna on out-of-fold AUC. The animation plays out the 2026 version.

<figure class="blog-anim">
<svg viewBox="0 0 880 360" role="img" aria-label="A 90-minute CPU budget bar fills with seven model segments of 23, 25, 17, 6, 6, 9 and 8 minutes while a 5-second window sweeps a synthetic spectrogram; the solo times sum to 94 minutes, about 87 in the real run" style="width:100%;height:auto;max-width:880px">
<style>
.k1-t{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.k1-s{font:13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.k1-n{font:700 14px ui-sans-serif,system-ui;fill:var(--background,#fff);text-anchor:middle}
.k1-c{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:.5}
.k1-e{fill:var(--accent,#6366f1);opacity:.45}
.k1-a{fill:var(--accent,#6366f1)}.k1-b{fill:var(--accent,#6366f1);opacity:.6}
.k1-frame{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.k1-lim{stroke:#e03131;stroke-width:2.5;stroke-dasharray:6 4}
.k1-lt{font:600 14px ui-sans-serif,system-ui;fill:#e03131}
.k1-win{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:2.5}
.k1-real{fill:var(--text-secondary,#6b7280);opacity:.5}
.k1-g{transform-box:fill-box;transform-origin:left center}
@keyframes k1-sweep{0%,5%{transform:translateX(0)}75%,100%{transform:translateX(680px)}}
.k1-mv{animation:k1-sweep 14s ease-in-out infinite}
@keyframes k1-s0{0%,5%{transform:scaleX(0);opacity:0}5.1%{opacity:1}22.1%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n0{0%,22.1%{opacity:0}23.1%,92%{opacity:1}100%{opacity:0}}
.k1-s0{animation:k1-s0 14s ease-in-out infinite}.k1-n0{animation:k1-n0 14s ease-in-out infinite}
@keyframes k1-s1{0%,22.1%{transform:scaleX(0);opacity:0}22.2%{opacity:1}40.7%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n1{0%,40.7%{opacity:0}41.7%,92%{opacity:1}100%{opacity:0}}
.k1-s1{animation:k1-s1 14s ease-in-out infinite}.k1-n1{animation:k1-n1 14s ease-in-out infinite}
@keyframes k1-s2{0%,40.7%{transform:scaleX(0);opacity:0}40.8%{opacity:1}53.4%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n2{0%,53.4%{opacity:0}54.4%,92%{opacity:1}100%{opacity:0}}
.k1-s2{animation:k1-s2 14s ease-in-out infinite}.k1-n2{animation:k1-n2 14s ease-in-out infinite}
@keyframes k1-s3{0%,53.4%{transform:scaleX(0);opacity:0}53.5%{opacity:1}57.9%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n3{0%,57.9%{opacity:0}58.9%,92%{opacity:1}100%{opacity:0}}
.k1-s3{animation:k1-s3 14s ease-in-out infinite}.k1-n3{animation:k1-n3 14s ease-in-out infinite}
@keyframes k1-s4{0%,57.9%{transform:scaleX(0);opacity:0}58.0%{opacity:1}62.3%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n4{0%,62.3%{opacity:0}63.3%,92%{opacity:1}100%{opacity:0}}
.k1-s4{animation:k1-s4 14s ease-in-out infinite}.k1-n4{animation:k1-n4 14s ease-in-out infinite}
@keyframes k1-s5{0%,62.3%{transform:scaleX(0);opacity:0}62.4%{opacity:1}69%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n5{0%,69%{opacity:0}70.0%,92%{opacity:1}100%{opacity:0}}
.k1-s5{animation:k1-s5 14s ease-in-out infinite}.k1-n5{animation:k1-n5 14s ease-in-out infinite}
@keyframes k1-s6{0%,69%{transform:scaleX(0);opacity:0}69.1%{opacity:1}75%,92%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1);opacity:0}}
@keyframes k1-n6{0%,75%{opacity:0}76.0%,92%{opacity:1}100%{opacity:0}}
.k1-s6{animation:k1-s6 14s ease-in-out infinite}.k1-n6{animation:k1-n6 14s ease-in-out infinite}
@keyframes k1-r{0%,78%{opacity:0}84%,92%{opacity:1}100%{opacity:0}}
.k1-rv{animation:k1-r 14s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.k1-mv,.k1-rv,.k1-s0,.k1-n0,.k1-s1,.k1-n1,.k1-s2,.k1-n2,.k1-s3,.k1-n3,.k1-s4,.k1-n4,.k1-s5,.k1-n5,.k1-s6,.k1-n6{animation:none}}
</style>
<text class="k1-t" x="60" y="22">One clock, seven models: BirdCLEF+ 2026, 2nd place (tennogh)</text>
<text class="k1-s" x="12" y="62">pitch</text>
<text class="k1-s" x="760" y="40">synthetic</text>
<rect class="k1-e" x="60" y="48" width="20" height="20"/>
<rect class="k1-c" x="60" y="68" width="20" height="20"/>
<rect class="k1-c" x="60" y="88" width="20" height="20"/>
<rect class="k1-c" x="60" y="108" width="20" height="20"/>
<rect class="k1-c" x="80" y="48" width="20" height="20"/>
<rect class="k1-c" x="80" y="68" width="20" height="20"/>
<rect class="k1-c" x="80" y="88" width="20" height="20"/>
<rect class="k1-c" x="80" y="108" width="20" height="20"/>
<rect class="k1-c" x="100" y="48" width="20" height="20"/>
<rect class="k1-c" x="100" y="68" width="20" height="20"/>
<rect class="k1-c" x="100" y="88" width="20" height="20"/>
<rect class="k1-c" x="100" y="108" width="20" height="20"/>
<rect class="k1-c" x="120" y="48" width="20" height="20"/>
<rect class="k1-c" x="120" y="68" width="20" height="20"/>
<rect class="k1-c" x="120" y="88" width="20" height="20"/>
<rect class="k1-c" x="120" y="108" width="20" height="20"/>
<rect class="k1-c" x="140" y="48" width="20" height="20"/>
<rect class="k1-e" x="140" y="68" width="20" height="20"/>
<rect class="k1-c" x="140" y="88" width="20" height="20"/>
<rect class="k1-c" x="140" y="108" width="20" height="20"/>
<rect class="k1-c" x="160" y="48" width="20" height="20"/>
<rect class="k1-c" x="160" y="68" width="20" height="20"/>
<rect class="k1-c" x="160" y="88" width="20" height="20"/>
<rect class="k1-e" x="160" y="108" width="20" height="20"/>
<rect class="k1-c" x="180" y="48" width="20" height="20"/>
<rect class="k1-c" x="180" y="68" width="20" height="20"/>
<rect class="k1-c" x="180" y="88" width="20" height="20"/>
<rect class="k1-c" x="180" y="108" width="20" height="20"/>
<rect class="k1-c" x="200" y="48" width="20" height="20"/>
<rect class="k1-c" x="200" y="68" width="20" height="20"/>
<rect class="k1-e" x="200" y="88" width="20" height="20"/>
<rect class="k1-c" x="200" y="108" width="20" height="20"/>
<rect class="k1-c" x="220" y="48" width="20" height="20"/>
<rect class="k1-c" x="220" y="68" width="20" height="20"/>
<rect class="k1-c" x="220" y="88" width="20" height="20"/>
<rect class="k1-c" x="220" y="108" width="20" height="20"/>
<rect class="k1-c" x="240" y="48" width="20" height="20"/>
<rect class="k1-e" x="240" y="68" width="20" height="20"/>
<rect class="k1-c" x="240" y="88" width="20" height="20"/>
<rect class="k1-c" x="240" y="108" width="20" height="20"/>
<rect class="k1-c" x="260" y="48" width="20" height="20"/>
<rect class="k1-c" x="260" y="68" width="20" height="20"/>
<rect class="k1-c" x="260" y="88" width="20" height="20"/>
<rect class="k1-c" x="260" y="108" width="20" height="20"/>
<rect class="k1-e" x="280" y="48" width="20" height="20"/>
<rect class="k1-c" x="280" y="68" width="20" height="20"/>
<rect class="k1-c" x="280" y="88" width="20" height="20"/>
<rect class="k1-c" x="280" y="108" width="20" height="20"/>
<rect class="k1-c" x="300" y="48" width="20" height="20"/>
<rect class="k1-c" x="300" y="68" width="20" height="20"/>
<rect class="k1-c" x="300" y="88" width="20" height="20"/>
<rect class="k1-c" x="300" y="108" width="20" height="20"/>
<rect class="k1-c" x="320" y="48" width="20" height="20"/>
<rect class="k1-e" x="320" y="68" width="20" height="20"/>
<rect class="k1-c" x="320" y="88" width="20" height="20"/>
<rect class="k1-c" x="320" y="108" width="20" height="20"/>
<rect class="k1-c" x="340" y="48" width="20" height="20"/>
<rect class="k1-c" x="340" y="68" width="20" height="20"/>
<rect class="k1-c" x="340" y="88" width="20" height="20"/>
<rect class="k1-c" x="340" y="108" width="20" height="20"/>
<rect class="k1-c" x="360" y="48" width="20" height="20"/>
<rect class="k1-c" x="360" y="68" width="20" height="20"/>
<rect class="k1-c" x="360" y="88" width="20" height="20"/>
<rect class="k1-c" x="360" y="108" width="20" height="20"/>
<rect class="k1-c" x="380" y="48" width="20" height="20"/>
<rect class="k1-c" x="380" y="68" width="20" height="20"/>
<rect class="k1-c" x="380" y="88" width="20" height="20"/>
<rect class="k1-e" x="380" y="108" width="20" height="20"/>
<rect class="k1-c" x="400" y="48" width="20" height="20"/>
<rect class="k1-c" x="400" y="68" width="20" height="20"/>
<rect class="k1-c" x="400" y="88" width="20" height="20"/>
<rect class="k1-c" x="400" y="108" width="20" height="20"/>
<rect class="k1-c" x="420" y="48" width="20" height="20"/>
<rect class="k1-c" x="420" y="68" width="20" height="20"/>
<rect class="k1-e" x="420" y="88" width="20" height="20"/>
<rect class="k1-c" x="420" y="108" width="20" height="20"/>
<rect class="k1-c" x="440" y="48" width="20" height="20"/>
<rect class="k1-c" x="440" y="68" width="20" height="20"/>
<rect class="k1-c" x="440" y="88" width="20" height="20"/>
<rect class="k1-c" x="440" y="108" width="20" height="20"/>
<rect class="k1-c" x="460" y="48" width="20" height="20"/>
<rect class="k1-e" x="460" y="68" width="20" height="20"/>
<rect class="k1-e" x="460" y="88" width="20" height="20"/>
<rect class="k1-c" x="460" y="108" width="20" height="20"/>
<rect class="k1-c" x="480" y="48" width="20" height="20"/>
<rect class="k1-c" x="480" y="68" width="20" height="20"/>
<rect class="k1-c" x="480" y="88" width="20" height="20"/>
<rect class="k1-c" x="480" y="108" width="20" height="20"/>
<rect class="k1-e" x="500" y="48" width="20" height="20"/>
<rect class="k1-e" x="500" y="68" width="20" height="20"/>
<rect class="k1-c" x="500" y="88" width="20" height="20"/>
<rect class="k1-c" x="500" y="108" width="20" height="20"/>
<rect class="k1-c" x="520" y="48" width="20" height="20"/>
<rect class="k1-c" x="520" y="68" width="20" height="20"/>
<rect class="k1-c" x="520" y="88" width="20" height="20"/>
<rect class="k1-c" x="520" y="108" width="20" height="20"/>
<rect class="k1-c" x="540" y="48" width="20" height="20"/>
<rect class="k1-c" x="540" y="68" width="20" height="20"/>
<rect class="k1-c" x="540" y="88" width="20" height="20"/>
<rect class="k1-c" x="540" y="108" width="20" height="20"/>
<rect class="k1-c" x="560" y="48" width="20" height="20"/>
<rect class="k1-c" x="560" y="68" width="20" height="20"/>
<rect class="k1-c" x="560" y="88" width="20" height="20"/>
<rect class="k1-c" x="560" y="108" width="20" height="20"/>
<rect class="k1-c" x="580" y="48" width="20" height="20"/>
<rect class="k1-c" x="580" y="68" width="20" height="20"/>
<rect class="k1-c" x="580" y="88" width="20" height="20"/>
<rect class="k1-c" x="580" y="108" width="20" height="20"/>
<rect class="k1-c" x="600" y="48" width="20" height="20"/>
<rect class="k1-c" x="600" y="68" width="20" height="20"/>
<rect class="k1-c" x="600" y="88" width="20" height="20"/>
<rect class="k1-e" x="600" y="108" width="20" height="20"/>
<rect class="k1-c" x="620" y="48" width="20" height="20"/>
<rect class="k1-c" x="620" y="68" width="20" height="20"/>
<rect class="k1-c" x="620" y="88" width="20" height="20"/>
<rect class="k1-c" x="620" y="108" width="20" height="20"/>
<rect class="k1-c" x="640" y="48" width="20" height="20"/>
<rect class="k1-c" x="640" y="68" width="20" height="20"/>
<rect class="k1-e" x="640" y="88" width="20" height="20"/>
<rect class="k1-c" x="640" y="108" width="20" height="20"/>
<rect class="k1-c" x="660" y="48" width="20" height="20"/>
<rect class="k1-c" x="660" y="68" width="20" height="20"/>
<rect class="k1-c" x="660" y="88" width="20" height="20"/>
<rect class="k1-c" x="660" y="108" width="20" height="20"/>
<rect class="k1-c" x="680" y="48" width="20" height="20"/>
<rect class="k1-e" x="680" y="68" width="20" height="20"/>
<rect class="k1-c" x="680" y="88" width="20" height="20"/>
<rect class="k1-c" x="680" y="108" width="20" height="20"/>
<rect class="k1-c" x="700" y="48" width="20" height="20"/>
<rect class="k1-c" x="700" y="68" width="20" height="20"/>
<rect class="k1-c" x="700" y="88" width="20" height="20"/>
<rect class="k1-c" x="700" y="108" width="20" height="20"/>
<rect class="k1-e" x="720" y="48" width="20" height="20"/>
<rect class="k1-c" x="720" y="68" width="20" height="20"/>
<rect class="k1-e" x="720" y="88" width="20" height="20"/>
<rect class="k1-c" x="720" y="108" width="20" height="20"/>
<rect class="k1-c" x="740" y="48" width="20" height="20"/>
<rect class="k1-c" x="740" y="68" width="20" height="20"/>
<rect class="k1-c" x="740" y="88" width="20" height="20"/>
<rect class="k1-c" x="740" y="108" width="20" height="20"/>
<rect class="k1-c" x="760" y="48" width="20" height="20"/>
<rect class="k1-c" x="760" y="68" width="20" height="20"/>
<rect class="k1-c" x="760" y="88" width="20" height="20"/>
<rect class="k1-c" x="760" y="108" width="20" height="20"/>
<rect class="k1-win k1-mv" x="60" y="44" width="40" height="88" rx="4"/>
<text class="k1-s" x="60" y="148">5-second window sweeping the test audio; time -&gt;</text>
<rect class="k1-frame" x="60" y="196" width="720" height="44" rx="3"/>
<rect class="k1-a k1-g k1-s0" x="60" y="196" width="184" height="44"/>
<text class="k1-n k1-n0" x="152" y="223">23</text>
<rect class="k1-b k1-g k1-s1" x="244" y="196" width="200" height="44"/>
<text class="k1-n k1-n1" x="344" y="223">25</text>
<rect class="k1-a k1-g k1-s2" x="444" y="196" width="136" height="44"/>
<text class="k1-n k1-n2" x="512" y="223">17</text>
<rect class="k1-b k1-g k1-s3" x="580" y="196" width="48" height="44"/>
<text class="k1-n k1-n3" x="604" y="223">6</text>
<rect class="k1-a k1-g k1-s4" x="628" y="196" width="48" height="44"/>
<text class="k1-n k1-n4" x="652" y="223">6</text>
<rect class="k1-b k1-g k1-s5" x="676" y="196" width="72" height="44"/>
<text class="k1-n k1-n5" x="712" y="223">9</text>
<rect class="k1-a k1-g k1-s6" x="748" y="196" width="64" height="44"/>
<text class="k1-n k1-n6" x="780" y="223">8</text>
<line class="k1-lim" x1="780" y1="170" x2="780" y2="314"/>
<text class="k1-lt" x="688" y="164">90 min limit</text>
<text class="k1-s" x="60" y="186">seven models, solo minutes, back to back</text>
<text class="k1-s" x="60" y="258">0 min</text>
<text class="k1-s" x="300" y="258">30 min</text>
<text class="k1-s" x="540" y="258">60 min</text>
<text class="k1-s" x="788" y="258">94</text>
<g class="k1-rv"><rect class="k1-real" x="60" y="272" width="696" height="18" rx="3"/>
<text class="k1-s" x="60" y="312">real run: about 87 min, because work overlaps (solo times sum to 94)</text></g>
</svg>
<figcaption>Watch the bar fill model by model: seven models summing to 94 solo minutes fit a 90-minute CPU clock because their work overlaps, finishing at about 87.</figcaption>
</figure>

tennogh (BirdCLEF+ 2026, 2nd) timed each of seven members solo at 23, 25, 17, 6, 6, 9 and 8 minutes. That sums to 94, over the 90-minute limit, yet the real run took about 87 minutes; the writeup gives the two numbers without the reason, and overlapping loading and spectrogram work is our guess. The team also reports what did not fit: PaSST missed the budget and ConvNeXt was too slow.

Counter-examples exist: coolz (BirdCLEF+ 2026, 10th) found a "single model is good enough"; kapenon placed 8th in 2024 and 3rd in 2026 with 3 OpenVINO models; Leon&Simon (BirdCLEF+ 2025, 3rd) chose a 6-per-family set (0.92801) over a 20-model set that would have scored 0.927. Count matters less than whether each member adds something new.

### 3.5 Never time out

**Analogy.** Leave for the airport assuming the traffic of the worst day, not the average one.

![Scaling the public run, an in-loop timer, and a tally of reported timeouts](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-13.webp)

**Mechanism.** The notebook you submit runs on the hidden test set, which is larger than the public one, on a machine whose speed varies. A run that exceeds the limit scores nothing, and in a code competition you often learn that only after hours. Two defences appear in the writeups. **Scale your public timing:** Eric Bouteillon (Freesound 2019, 8th) predicted the public test in under 1,000 seconds because the hidden stage-2 set was about three times larger, so the private run would take about 3,000 of the 3,600 seconds, a 20% margin. **Put a timer inside the loop:** adsr (BirdCLEF 2023, 3rd) stopped at about 118 minutes and filled unfinished windows with a mask, so a slow machine cost a little score instead of all of it.

**Who did not.** Synergy (BirdCLEF 2023, 9th) reported "more than 60 timeouts" with 7 OpenVINO models, and LeonShangguan (2023, 10th) "more than 70" with quantised ONNX in a thread pool. finally not overfitting (BirdCLEF+ 2025, 9th) lost its multi-threaded 4-model set to a timeout; single-threaded after the deadline it scored 0.924 against the selected 0.921. In 2026, Mehmet Özer (127th) fell back from 5 folds to 4 (87 minutes, 0.949), and one CEUR working note (Menta) counts "14 silent runtime timeout failures". Two of these involve multi-threading; our reading is that extra threads fight over 2 to 4 cores, so a timing from a quiet run does not hold.

## 4. The evidence table

Every team in the series that reported a validation or inference practice. "No delta" means none reported.

| Competition | Team (rank) | Practice | Reported effect |
|---|---|---|---|
| Whale 2013 | SluiceBox (1) | 10-fold CV checked vs LB; file order | "matches up pretty well"; ~0.981 to 0.9838 |
| ICML Redux 2013 | Swedish Chef (2) | Reported a leak | 0.9973, then 0.59 |
| MLSP 2013 | default (8) | Picked public over CV | CV-best 0.94042, two places higher |
| NIPS4B 2013 | les bricoleurs (2) | Skipped a leak-like trick | worth "0.002" |
| Text Norm. EN 2017 | sergey.kozub (1) | Validated on LB | Public and private 1st |
| Text Norm. RU 2017 | thousandvoices | ~1% public board | Public 2nd to private 8th |
| TF Speech 2018 | Heng-Ryan-See (1) | Dropped validation; distilled model | 90.8%, ~80 ms on a Pi |
| TF Speech 2018 | Little Boat (3), high five (4) | Public-LB weights; CV did not correlate | 0.91013 vs 0.91084 unpicked |
| Freesound 2018 | Dorfer (2) | 4-fold CV, ignored public | Public 9th to private 2nd |
| Freesound 2018 | Cochlear.ai (1) | CV-weighted 30 models | 0.9538 vs 0.9405 (5 models) |
| Freesound 2019 | Eric Bouteillon (8) | Public run under 1,000 s | 0.75190 |
| Freesound 2019 | OUmed (4) | Soft labels, suspected leak | CV +0.021, public +0.001 |
| Cornell 2020 | Ryan Wong (1) | LB over CV; 13-model vote | 4 votes +0.002 |
| Cornell 2020 | Hitchcock (5), Birdcall of Duty (18) | Synthetic soundscape CV | No delta; "correlated" |
| Cornell 2020 | HOPE (21) | Trusted CV | ~364th to 21st |
| RFCx 2021 | Watercooled (1), birdcall revenge (5) | Proxy CVs then LB; flat CV | "no good correlation"; public 0.842 to 0.949 |
| BirdCLEF 2021 | Dr.北村 (1) | Labelled-soundscape threshold | CV 0.833286 to 0.837063 |
| BirdCLEF 2021 | new baseline (2) | 500-subset bootstrap | std 0.0365; private 0.6893 |
| G2Net 2021 | GOGOGO (3), EventHorizon (2) | Adversarial AUC; OOF holdout | AUC 0.5; matched 0.8828 |
| BirdCLEF 2022 | UEMU & slime (3) | Hedged picks | 0.8126 vs 0.8071 |
| BirdCLEF 2022 | LeonShangguan (2) | Host BirdNET on CPU | 0.91 to 0.84 |
| BirdCLEF 2023 | Volodymyr (1), griffith (2) | 5-fold CV; ONNX to OpenVINO | "pretty good"; ~40% faster, CV fell |
| BirdCLEF 2023 | adsr (3), atfujita (4) | Mels once, timer; distillation | 3 to 7+ models; 110 min |
| BirdCLEF 2023 | Synergy (9), LeonShangguan (10), Aphysict (12) | OpenVINO; quantised ONNX | 60+ and 70+ timeouts; ~50% faster |
| Bengali 2023 | Camphora (3), DT_shakeup (11), neilus (14) | Adversarial-like filter; OOD validation; LB-only | No delta; "aligns well" |
| Bengali 2023 | chimege (1) | Small tokenizer for the 9 h limit | Beam 8 in under 7 h |
| BirdCLEF 2024 | Team Kefir (1), adsr (2) | Mels in RAM, OpenVINO; small B0 | 6 models; unpicked 0.69527 |
| BirdCLEF 2024 | NVBird (3), Cerberus (4), Unicorn (7) | Shared mel; INT8 | OpenVINO −0.01; 30 to 40%; 100 to 80 min |
| BirdCLEF+ 2025 | Babych (1), vialactea (2), Leon&Simon (3) | Public only; 15 FP16 models; holdout | 0.93376 to 0.93067; "more consistent" |
| BirdCLEF+ 2025 | finally not overfitting (9) | Multi-threaded ONNX | Timed out; 0.924 vs 0.921 |
| Brain-to-text 2025 | BIT (3) | Validation-chosen settings | 1.757% to 1.773% |
| BirdCLEF+ 2026 | Babych (1), tennogh (2) | Soundscape splits; holdouts then LB | 0.96574; ~0.2 correlation |
| BirdCLEF+ 2026 | kapenon (3), Sinan Calisir (6) | 3 OpenVINO models; fused graph | 541st to 3rd; 7 to 8 min saved |

That is 33 rows covering all 20 competitions; the matrix collapses them to nine practices.

![Matrix of 20 competitions by nine validation and inference practices](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-14.webp)

Recounted from the cells: CV failed to track the LB in 11 of 20 competitions and tracked it in 9 (some competitions report both, from different teams). Test-like validation appears in 6, all from 2020 onward. Runtime export appears in 5 and runtime budgeting in 7, concentrated in BirdCLEF 2023 to 2026 once the GPU went away. Timeouts are reported in 3 of 20, all in that same CPU era.

## 5. Where it won and where it failed

**Validation won where the test could be imitated:** labelled test-site soundscapes (BirdCLEF 2021 1st and 2nd, BirdCLEF+ 2026 1st), adversarial AUC 0.5 (G2Net 2021), or a verified set three times the public slice (Freesound 2018, Dorfer).

**It failed where the test could not be imitated:** no labelled soundscapes (BirdCLEF 2024, where six of the top ten distrusted local validation), partial labels (RFCx 2021, where Selim Seferbekov's best-CV model had validation AUC 0.999 and scored 0.95), or out-of-distribution speakers (Bengali 2023). Also reported by sqrt4kaido (BirdCLEF 2022, "CV never correlated with LB"), griffith (2023), Team Epoch (2024) and Dylan Liu (BirdCLEF+ 2025: "significantly better" CV, "significantly worse" LB).

**Following the public board failed too:** Yannan Chen (BirdCLEF+ 2026) fell from public 2nd to 9th; DataMogger (Brain-to-text '25) went from 1.636% to 2.997% word error, cause not stated; alijs (Text Normalization EN, 4th) regretted trusting a public board that "was only 1% of data!".

**Runtime tricks won when measured, failed when assumed.** No writeup reports a shared front end hurting; export helped most teams by 20 to 50% and two not at all; quantisation cost 0.01 twice; multi-threading caused two of the timeouts.

## 6. How to choose

![Decision guide for validation and for the CPU budget](/imgs/blogs/kaggle-audio-validation-and-cpu-inference-15.webp)

In the order to do it on day one:

1. **Group folds** by recording or recordist; a random-chunk CV near 1.0 is a leak.
2. **Run adversarial validation.** At about 0.5, trust k-fold CV.
3. **Build a test-like set**: labelled soundscapes if any, else calls pasted over real background at the test's silence share, in several versions.
4. **Bootstrap the private split.** If its spread exceeds the gaps you chase, stop tuning decimals.
5. **If nothing tracks the board**, use public but hedge the second pick.
6. **Compute seconds per window.** Under about 0.5, plan small backbones.
7. **Cache the spectrogram once**, export to ONNX, then try OpenVINO and quantisation, keeping each only if validation agrees.
8. **Time the public run, scale by the hidden-set ratio, keep about 20% margin**, and put a masking timer in the loop.

The other technique posts in this wave cover what the ensembles are made of: [*front ends*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt), [*weak labels and SED heads*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads), [*pseudo-labelling and distillation*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation) and [*augmentation*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook); the capstone is the [*audio and speech playbook*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-speech-competitions-playbook). For the year-by-year view, read [BirdCLEF 2021 to 2026: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes).

## References

**Series posts used as sources**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [The 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
- [Text Normalization Challenge](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions)
- [TensorFlow Speech Recognition Challenge](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions)
- [Freesound Audio Tagging 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [Cornell Birdcall Identification](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Rainforest Connection Species Audio Detection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [G2Net Gravitational Wave Detection](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions)
- [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [Bengali.AI Speech Recognition](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [BirdCLEF 2021 to 2026: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)

**Competitions**

- [Marinexplore and Cornell Whale Detection](https://www.kaggle.com/competitions/whale-detection-challenge), [ICML 2013 Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux), [MLSP 2013 Birds](https://www.kaggle.com/competitions/mlsp-2013-birds), [NIPS4B 2013](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013)
- [Text Normalization English](https://www.kaggle.com/competitions/text-normalization-challenge-english-language), [Text Normalization Russian](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language), [TensorFlow Speech Recognition](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge)
- [Freesound 2018](https://www.kaggle.com/competitions/freesound-audio-tagging), [Freesound 2019](https://www.kaggle.com/competitions/freesound-audio-tagging-2019), [Cornell Birdcall](https://www.kaggle.com/competitions/birdsong-recognition), [RFCx](https://www.kaggle.com/competitions/rfcx-species-audio-detection), [G2Net](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection)
- [BirdCLEF 2021](https://www.kaggle.com/competitions/birdclef-2021) ([code requirements](https://www.kaggle.com/competitions/birdclef-2021/overview/code-requirements)), [BirdCLEF 2022](https://www.kaggle.com/competitions/birdclef-2022), [BirdCLEF 2023](https://www.kaggle.com/competitions/birdclef-2023), [BirdCLEF 2024](https://www.kaggle.com/competitions/birdclef-2024), [BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025) ([code requirements](https://www.kaggle.com/competitions/birdclef-2025/overview/code-requirements)), [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)
- [Bengali.AI Speech Recognition](https://www.kaggle.com/competitions/bengaliai-speech), [Brain-to-text '25](https://www.kaggle.com/competitions/brain-to-text-25)

**Writeups and threads, by competition and rank**

- Whale 2013: [SluiceBox, 1st](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#21933). ICML Redux 2013: [SluiceBox, 1st](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25901). MLSP 2013: [default, 8th](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29038).
- Text Normalization RU: [Dmitriy Umerenkov, 2nd](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/discussion/43917), [AInstein, 6th](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language/writeups/ainstein-6th-place-solution-differentiable-neural-).
- TF Speech 2018: [Heng-Ryan-See, 1st](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728), [Little Boat, 3rd](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722), [high five, 4th](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674).
- Freesound 2018: [Dorfer, 2nd (DCASE report)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Dorfer_999.pdf). Freesound 2019: [Eric Bouteillon, 8th](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382).
- Cornell 2020: [Ryan Wong, 1st](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution), [Is this a Pigeon?, 3rd](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution), [DimaBert UsuSani, 4th](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution), [The Birds by Alfred Hitchcock, 5th](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution), [Birdcall of Duty, 18th](https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-), [HOPE, 21st](https://www.kaggle.com/competitions/birdsong-recognition/writeups/hope-21st-place-write-up-stack-up).
- RFCx 2021: [Watercooled, 1st](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution), [birdcall revenge, 5th](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat).
- BirdCLEF 2021: [Dr.北村の愉快な仲間たち, 1st](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), [new baseline, 2nd](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution), [CPMP, 11th](https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code).
- G2Net 2021: [EventHorizon, 2nd](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl), [GOGOGO, 3rd](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution).
- BirdCLEF 2022: [LeonShangguan, 2nd](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten), [UEMU & slime, 3rd](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution), [sqrt4kaido, experiment log](https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment).
- BirdCLEF 2023: [Volodymyr, 1st](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y), [griffith, 2nd](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), [adsr, 3rd](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-), [atfujita, 4th](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation), [Yevhenii Maslov, 5th](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution), [anonamename, 6th](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c), [Synergy, 9th](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble), [LeonShangguan, 10th](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution), [Aphysict, 12th](https://www.kaggle.com/competitions/birdclef-2023/discussion/412768).
- Bengali.AI Speech 2023: [Camphora, 3rd](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution), [DT_shakeup, 11th](https://www.kaggle.com/competitions/bengaliai-speech/writeups/dt-shakeup-11th-place-solution), [neilus, 14th](https://www.kaggle.com/competitions/bengaliai-speech/writeups/neilus-14th-place-solution-for-the-bengali-ai-spee).
- BirdCLEF 2024: [Team Kefir, 1st](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution), [adsr, 2nd](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution), [NVBird, 3rd](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution), [Team Cerberus, 4th](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-cerberus-4th-place-solution-team-cerberus), [Team Unicorn, 7th](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2), [kapenon, 8th](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution), [Aphysict, 9th](https://www.kaggle.com/competitions/birdclef-2024/writeups/aphysict-9th-place-recap), [Team Epoch, 247th](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-epoch-team-epoch-best-working-notes).
- BirdCLEF+ 2025: [Nikita Babych, 1st](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n), [volodymyr vialactea, 2nd](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab), [Leon&Simon, 3rd](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution), [finally not overfitting, 9th](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution).
- BirdCLEF+ 2026: [Nikita Babych, 1st](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati), [tennogh, 2nd](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a), [kapenon, 3rd](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution), [Sinan Calisir, 6th](https://www.kaggle.com/competitions/birdclef-2026/writeups/6th-place-solution), [Arunodhayan, 19th](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-solution-writeup-19th-place-sel).

**Code**

- [kapenon, BirdCLEF+ 2026 3rd place submission notebook](https://www.kaggle.com/code/kapenon/birdclef2026-3rd-place-submission)
- [Yevhenii Maslov, BirdCLEF 2023 5th place solution](https://github.com/yevmaslov/birdclef-2023-5th-place-solution)
- [neilus, Bengali.AI ASR solution repository](https://github.com/Neilsaw/kaggle_Bengali.AI_ASR_16th_solution)

**Other sources**

- [sqrt4kaido's BirdCLEF 2022 experiment notes](https://sqrt4kaido.hatenablog.com/entry/2022/05/29/034449)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- Wave 4: [Front ends](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt) · [Weak labels](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads) · [Pseudo-labels](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation) · [Augmentation](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook) · [Playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-speech-competitions-playbook)
