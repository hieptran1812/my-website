---
title: "The Kaggle audio and speech playbook: 13 years, 20 competitions, one decision tree"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "The capstone of the Learn from Kaggle audio and speech series: the 2013 to 2026 era timeline of 20 competitions, the people and codebases that kept winning, and a playbook that maps a new audio task (label type, train/test gap, data size, time budget) to a starting recipe, a first validation and a pseudo-labelling decision."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "speech", "bioacoustics", "birdclef", "pseudo-labeling", "sound-event-detection", "spectrogram", "playbook"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 20
---

> **TL;DR.** From April 2013 to June 2026 Kaggle ran 20 audio and speech competitions that matter: 18,520 teams, USD 424,300 in prizes and 332 published writeups. Read in order, they tell one story: **the field learned to treat sound as a picture, then learned that the picture lies.** Template matching and gradient boosting won all four 2013 contests; log-mel CNNs with mixup took over in 2018; sound event detection (SED) heads answered weak labels from 2020; and from 2024 every BirdCLEF was won by the same loop: **a teacher labels unlabelled audio from the test world, and a small student learns from those labels inside a CPU clock.** Speech ran in parallel and ended in the same place: a pretrained model, cleaned data, and most of the gain outside the network. The same names kept returning: Mario Lasseck won in 2013 and was 2nd in 2024; Volodymyr Sydorskyi and Selim Seferbekov sat on three top-two teams each; Nikita Babych won 2025 and 2026 alone. This post turns all of it into four questions to ask about a new audio task, the recipe each answer points to, the first thing to validate, and a rule for when pseudo-labelling pays.

This is the last post of the series. Each competition post took one contest apart; this one asks what a person facing a *new* audio problem should take from all of them. The figure below is the whole series: 20 competitions, one dot each, in lanes by the family of the winning solution.

![Era timeline of 20 Kaggle audio competitions in six lanes](/imgs/blogs/kaggle-audio-speech-competitions-playbook-1.webp)

The dots climb lane by lane, from hand features to self-training, and they grow. The lanes are our grouping; winners and dates are from the writeups.

New to spectrograms? Start with [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) and [waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception). One sentence is enough here: a **spectrogram** is a picture of sound with time left to right, pitch bottom to top and loudness as darkness, and most winners fed that picture to an image network.

## 1. Thirteen years in four eras

**2013: the picture, read by hand.** Four contests, all won by cutting real calls out of spectrograms as templates, scoring each clip by template match, and feeding thousands of such numbers to a tree ensemble. Nick Kridler's SluiceBox won both whale contests (0.98384 and 0.99379 AUC); Gabor Fodor (beluga) won MLSP Birds with about 6,000 image-processed patterns; Mario Lasseck borrowed Fodor's method and won NIPS4B. Convolutional networks appeared in 7 of the 29 writeups and finished as high as 3rd, never 1st. In the first whale contest, file order alone lifted the two best models by 0.003 to 0.008 AUC ([2013 challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)).

**2017 to 2019: the picture, read by a CNN.** After a three-year gap, the [Text Normalization](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions) twins tested the front end of a text-to-speech system with no audio at all (Kaggle has never run a TTS competition). Then [TensorFlow Speech Commands](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions) (1,313 teams), [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions) and [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) made one recipe the default: log-mel spectrogram, an image CNN, mixup, an ensemble. Every one of the ten top Freesound 2018 writeups the series analysed used a mel front end, mixing and an ensemble. The fight moved from the network to the labels: which noisy tags to believe.

**2020 to 2021: the picture lies.** [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) trained on clean recordings of one bird held close to a microphone and tested on ten-minute field recordings where birds are far, faint and overlapping. That gap, **focal recordings in training, soundscapes at test**, defines bioacoustics on Kaggle to this day. SED heads (a network that predicts a score for every short frame, then pools frames into a clip score) became standard, [RFCx](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) taught teams to train on labels with holes in them, and [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) was won by learning to hear silence. [G2Net](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions), gravitational waves solved with the audio toolbox, was won by KDL with 1D CNNs on the raw signal, a reminder that the picture is a choice.

**2022 to 2026: the test world becomes the training set.** BirdCLEF removed the GPU from inference in 2023, cut the CPU clock to 90 minutes in 2025, and from 2024 handed out unlabelled recordings from the test sites. The winning recipe became a loop: big teacher, pseudo-label the unlabelled soundscapes, distil into small fast students, export to ONNX or OpenVINO. Speech ran a parallel track: [Bengali.AI](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions) was won by a single Whisper-medium and three rounds of label cleaning, and [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions) transplanted the speech-recognition stack onto signals from a brain.

![Teams and writeups per competition, 2013 to 2026](/imgs/blogs/kaggle-audio-speech-competitions-playbook-2.webp)

The field grew about 17 times, from 245 teams to 4,094, and writeups from 7 to 44. The late competitions carry far more evidence per claim, so the playbook leans on them.

## 2. Six BirdCLEF winners, one strip

BirdCLEF asked the same question six years running: which species call in every 5-second window of messy field audio, given clean recordings of single animals? The question stayed fixed while the rules moved, so it is the series' cleanest experiment on *how rules shape recipes*. Shaded cells changed from the year before.

![BirdCLEF winning recipes 2021 to 2026 in six slots](/imgs/blogs/kaggle-audio-speech-competitions-playbook-3.webp)

Look at the columns, not the rows. The left two barely move: a mel spectrogram into an ImageNet-pretrained CNN every year. The shading piles up in **Labels** and **Inference**. In 2021 Dr. Kitamura's team softened bird labels with a separate "is anyone singing?" detector and stacked a LightGBM model over neighbouring windows, site and date. In 2022 KDL blended SED models with the host's BirdNET. In 2023 Volodymyr's edge was data: the training set's cap of exactly 500 files per species was a download bug, and re-downloading past it "can hugely enrich our training dataset". From 2024 the labels slot is about pseudo labels, and from 2025 it is about *rounds* of them.

The inference slot moved for a reason the next figure makes plain.

![Inference time limits, GPU versus CPU, by competition](/imgs/blogs/kaggle-audio-speech-competitions-playbook-8.webp)

In 2021 and 2022 a BirdCLEF submission could use a GPU for hours. From 2023 there was no GPU at test time, then 120 CPU minutes, then 90. Each rule change killed a trick and promoted another: thresholds vanished with the threshold-free metric, distillation arrived with the shrinking clock, pseudo-labelling arrived with unlabelled target audio. The full comparison is in [BirdCLEF 2021 to 2026: six years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes).

## 3. The people and codebases that kept coming back

Over 13 years the leaderboard looks less like a crowd than a small guild: the same people placed again and again, on top of the same few public notebooks.

![Repeat top finishers and shared codebases, 2013 to 2026](/imgs/blogs/kaggle-audio-speech-competitions-playbook-4.webp)

Left: one row per person, one dot per finish. Right: each chain is a piece of code or a pretrained model, pointing to the winners that built on it. **The people**, with ranks from the writeups:

- **Mario Lasseck (adsr)** spans the whole series: NIPS4B 2013 1st, BirdCLEF 2023 3rd with attention pooled over pitch bands, BirdCLEF 2024 2nd, 0.000037 behind the winner.
- **Nick Kridler** won both 2013 whale contests with the same template-matching pipeline, released as the `moby` repositories.
- **Gabor Fodor (beluga)** won MLSP 2013 and finished 9th in NIPS4B, where the winner used his method.
- **hengck23** led Heng-Ryan-See to the TF Speech 2018 win, then placed 19th in RFCx and 18th in G2Net with a learnable CQT front end.
- **Selim Seferbekov** was 2nd in RFCx with 4 to 10 rounds of soft pseudo labels, then part of KDL for G2Net 1st and BirdCLEF 2022 1st.
- **Volodymyr Sydorskyi** was in KDL for BirdCLEF 2022 1st, won BirdCLEF 2023 with "Correct Data is All You Need", and was 2nd in 2025.
- **Christof Henkel** was 2nd in BirdCLEF 2021, 8th in Bengali.AI (no public writeup), 3rd in BirdCLEF 2024 with NVBird alongside **CPMP** and **Theo Viel**, and 14th solo in 2026.
- **CPMP** was 11th in both RFCx and BirdCLEF 2021 before that NVBird 3rd; **Theo Viel** was 9th in Freesound 2019 and published the RFCx spectrogram dataset that the 5th place built on.
- **LeonShangguan** was 2nd in BirdCLEF 2022 (by submitting the host's BirdNET), 10th in 2023 and 3rd in 2025.
- **Nikita Babych** won BirdCLEF+ 2025 alone and won 2026 alone, after writing that "None of last year's ideas were producing competitive results".

Two habits recur (our reading): they measure the data before modelling it (the 2023 winner found the 500-file cap in a `value_counts()`), and they re-test last year's recipe instead of trusting it.

**The codebases.** Four lineages carry most of the field:

1. **PANNs** ([Kong et al.](https://arxiv.org/abs/1912.10211), [code](https://github.com/qiuqiangkong/audioset_tagging_cnn)), audio networks pretrained on AudioSet, gave the SED design that Hidehisa Arai turned into a [public introduction to sound event detection](https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection); Ryan Wong's Cornell 1st place started from that baseline and swapped in a DenseNet121 because "the default SED model had over 80 million parameters" for about 100 files per class.
2. **tattaka's BirdCLEF 2021 4th-place SED** ([code](https://github.com/tattaka/birdclef-2021)) became the head of BirdCLEF 2022's 1st and 3rd places, 2023's 5th, and the SED head Nikita Babych used in 2025.
3. **kkiller's public BirdCLEF 2021 notebook** was the base of the 2021 winners' second-stage bird classifier and of other pipelines that year, such as the 40th and 76th places.
4. **Pretrained bird models.** [BirdNET](https://github.com/kahst/BirdNET-Analyzer) was blended by the 2022 winner and *submitted on its own* by the 2022 runner-up; Google's **Perch v2** ([paper](https://doi.org/10.48550/arXiv.2508.04665)) was the distillation target of the 2026 winner and the gating model of the 2026 4th place.

In audio competitions a good public notebook or pretrained model is often worth more than a new architecture.

## 4. The playbook: four questions before any model

The playbook starts from what a label covers, because in this series the label decided the recipe more often than the sound did.

![Decision tree from label type to starting recipe](/imgs/blogs/kaggle-audio-speech-competitions-playbook-5.webp)

Each leaf names the competitions whose winners took that path. The four questions below unpack the branches.

### Question 1: what does one label cover?

A label is like a caption under a photograph: "a dog" says what but not where; a box says where; a full description says what happens in order. Audio labels come in four strengths, and each points to a different head.

![One synthetic 60-second strip labelled four ways](/imgs/blogs/kaggle-audio-speech-competitions-playbook-7.webp)

- **Clip tag, scored per clip:** a plain CNN classifier (Freesound, TF Speech).
- **Clip tag in training, window labels at test:** an SED head that scores each frame and pools frames into a clip score, so the model learns *where* without being told. Every Cornell and BirdCLEF year had one in its top three except 2024.
- **Partial boxes:** a loss that ignores what nobody labelled. RFCx's winner, Watercooled, masked unlabelled seconds out of the loss, then filled them with pseudo labels.
- **Transcript:** a sequence model, in practice a pretrained one. More in section 7.

### Question 2: how far is the test from the training data?

The gap between the training picture and the test picture decided more rankings than any architecture.

![Four synthetic train versus test spectrogram pairs](/imgs/blogs/kaggle-audio-speech-competitions-playbook-6.webp)

The pairs run from a small gap to the largest (our ordering). In TF Speech the test had new speakers and new "unknown" words, so validation accuracy of 0.95 to 0.97 met a leaderboard near 0.86 to 0.88. In Freesound 2019 the test was labelled like the 4,970 curated clips, not like the 19,815 noisy ones. In BirdCLEF the training bird is loud and alone, the test bird faint and in a chorus. In Bengali.AI, 17 of the 18 test domains never appear in training.

The recipe follows the size of the gap:

- **Small gap** (new speakers or items): augmentation and an ensemble, then effort on the classes you were told least about. TF Speech was won by learning "unknown" and "silence" from the test clips themselves.
- **Label gap** (different label quality): measure on the trusted slice how much noise you can afford. Ruslan Baikulov won Freesound 2019 with partly hand-relabelled curated clips, a trusted noisy slice and a softened loss on the rest.
- **Domain gap** (microphones, distance, background): make training *sound* like the test, above all by bringing in audio from the test world, labelled or not.

### Question 3: how much data per class?

With about 100 files per class, Ryan Wong shrank the PANNs SED backbone to a DenseNet121 because a smaller model "wouldn't overfit as much". With two to five recordings per class, BirdCLEF 2022's 3rd place (UEMU & slime) split species at 10 training samples and gave the rare ones their own loss and their own thresholds, while the 2nd place submitted the host's pretrained BirdNET and beat their own ensemble by 0.05. With 1,200 hours of noisy transcripts (Bengali.AI), every top team cleaned labels first.

More data is not monotone. Extra Xeno-canto recordings won 2023 for Volodymyr, then *hurt* Team Kefir in 2024 and made Nikita Babych's 2026 results "consistently worse". Our reading: extra data helps when it fixes a coverage hole (the 500-file cap) and hurts when it pulls the training distribution further from a test world you already have samples of.

### Question 4: what is the clock?

The inference clock shapes the recipe more than any other rule. Two lessons from the CPU era transfer to any constrained deployment:

- **Spend unlimited compute where the clock does not run.** NVBird, 3rd in 2024: "The CPU limit binds submission, not pseudo-label generation." Big teachers, many pseudo-label rounds and ensembles of ensembles all fit before submission time.
- **Build the fast pipeline first:** ONNX or OpenVINO export and a timer. griffith, 2nd in 2023, fit seven models into 120 CPU minutes with OpenVINO; Team Kefir ran about 18 minutes per model in 2024.

## 5. What to validate first

Every shake-up in the series shares a cause: the validation did not look like the test. Build the split before the model, to answer one question: *would it rank my submissions in the same order as the hidden test?*

![Winners' public leaderboard rank, 19 competitions](/imgs/blogs/kaggle-audio-speech-competitions-playbook-10.webp)

Nine of the 19 winners were not 1st on the public board. The Cornell winner was 7th on a public board that held only 27% of the test, and the public leader finished 39th. The BirdCLEF 2021 winner was 17th. In BirdCLEF+ 2026 the 3rd place rose from public 541. Treat a public board as one more noisy fold, not the truth.

The most common failure is a leaking split: chunks of one recording land on both sides, so the model is graded on audio it has heard.

![Random chunk split leaks, grouped split does not](/imgs/blogs/kaggle-audio-speech-competitions-playbook-11.webp)

Three checks, in order:

1. **Group the split like the test is grouped.** BirdCLEF+ 2025's 2nd place stratified by species and grouped by recording author. Bengali.AI averaged WER per domain because the test did. When target-domain labels exist, validate on them: the BirdCLEF+ 2026 winner validated on the new expert-labelled soundscapes, the first split in six BirdCLEF years he could trust.
2. **Probe the board with trivial submissions.** All-`nocall` in BirdCLEF 2021 told the winners that about half the windows were empty. In RFCx, Chris Deotte (9th) rescaled each species' odds to a test prior probed on the public board and moved from 0.926 to 0.963 private.
3. **Check that CV and the board move together before trusting either.** When they did not, the writeups say so plainly: "My CV didn't match the public LB at all" (Ryan Wong, Cornell); "CV does not show correlation with LB" (griffith, BirdCLEF 2023). The 2025 winner validated on the public board alone, steadied with small fold ensembles per experiment. In 2024 the 1st, 2nd and 3rd places all left a better private run unselected.

The sibling post [*Validation and CPU inference for audio competitions*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference) goes deeper.

## 6. When pseudo-labelling pays

Pseudo-labelling defines the last era. The analogy: a teacher marks a stack of unmarked papers from the real exam hall as best it can, a student studies them, and the improved student marks the next stack. The **teacher** is a trained model, the **unmarked papers** are unlabelled audio, and a **pseudo label** is the teacher's guess written in as if it were a label.

<figure class="blog-anim">
<svg viewBox="0 0 800 330" role="img" aria-label="One pseudo-label round as a loop: the teacher scores each 5-second window of an unlabelled soundscape, the scores are sharpened so the weak tail shrinks, a student trains on them, then the student becomes the next teacher" style="width:100%;height:auto;max-width:820px">
<style>
.k1-box{fill:var(--surface,#f3f4f6);stroke:var(--text-secondary,#6b7280);stroke-width:1.5}
.k1-win{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.k1-lbl{font:600 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.k1-sm{font:12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.k1-ph{font:600 16px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle}
.k1-bar{fill:var(--accent,#6366f1);transform-box:fill-box;transform-origin:bottom}
.k1-fill{fill:var(--accent,#6366f1);opacity:.35;transform-box:fill-box;transform-origin:left}
.k1-link{stroke:var(--text-secondary,#6b7280);stroke-width:1.5;stroke-dasharray:5 4;fill:none}
@keyframes k1-top{0%{transform:scaleY(0)}12%,25%{transform:scaleY(1)}35%,85%{transform:scaleY(.9)}95%,100%{transform:scaleY(0)}}
@keyframes k1-mid{0%{transform:scaleY(0)}12%,25%{transform:scaleY(1)}35%,85%{transform:scaleY(.5)}95%,100%{transform:scaleY(0)}}
@keyframes k1-low{0%{transform:scaleY(0)}12%,25%{transform:scaleY(1)}35%,85%{transform:scaleY(.15)}95%,100%{transform:scaleY(0)}}
@keyframes k1-train{0%,40%{transform:scaleX(0)}68%,100%{transform:scaleX(1)}}
@keyframes k1-slide{0%,72%{transform:translateX(0)}88%,100%{transform:translateX(-580px)}}
@keyframes k1-old{0%,72%{opacity:1}82%,100%{opacity:0}}
@keyframes k1-p1{0%,22%{opacity:1}26%,100%{opacity:0}}
@keyframes k1-p2{0%,24%{opacity:0}28%,40%{opacity:1}44%,100%{opacity:0}}
@keyframes k1-p3{0%,42%{opacity:0}46%,68%{opacity:1}72%,100%{opacity:0}}
@keyframes k1-p4{0%,70%{opacity:0}74%,96%{opacity:1}100%{opacity:0}}
.k1-top{animation:k1-top 12s ease-in-out infinite}
.k1-mid{animation:k1-mid 12s ease-in-out infinite}
.k1-low{animation:k1-low 12s ease-in-out infinite}
.k1-fill{animation:k1-train 12s ease-in-out infinite}
.k1-stu{animation:k1-slide 12s ease-in-out infinite}
.k1-teach{animation:k1-old 12s ease-in-out infinite}
.k1-p1{animation:k1-p1 12s ease-in-out infinite}
.k1-p2{animation:k1-p2 12s ease-in-out infinite}
.k1-p3{animation:k1-p3 12s ease-in-out infinite}
.k1-p4{animation:k1-p4 12s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.k1-top,.k1-mid,.k1-low,.k1-fill,.k1-stu,.k1-teach{animation:none}.k1-p1,.k1-p2,.k1-p3,.k1-p4{animation:none;opacity:0}.k1-p2{opacity:1}}
</style>
<g class="k1-teach">
<rect class="k1-box" x="40" y="24" width="150" height="56" rx="8"/>
<text class="k1-lbl" x="115" y="58">teacher</text>
</g>
<path class="k1-link" d="M190 52 H330"/>
<path class="k1-link" d="M470 52 H610"/>
<text class="k1-ph k1-p1" x="400" y="57">1. teacher scores each window</text>
<text class="k1-ph k1-p2" x="400" y="57">2. sharpen: the weak tail shrinks</text>
<text class="k1-ph k1-p3" x="400" y="57">3. student trains on them</text>
<text class="k1-ph k1-p4" x="400" y="57">4. student is the next teacher</text>
<g class="k1-stu">
<rect class="k1-box" x="620" y="24" width="150" height="56" rx="8"/>
<rect class="k1-fill" x="620" y="24" width="150" height="56" rx="8"/>
<text class="k1-lbl" x="695" y="58">student</text>
</g>
<line x1="40" y1="200" x2="760" y2="200" stroke="var(--border,#d1d5db)" stroke-width="1.5"/>
<rect class="k1-bar k1-top" x="62" y="119" width="20" height="81"/>
<rect class="k1-bar k1-mid" x="90" y="155" width="20" height="45"/>
<rect class="k1-bar k1-low" x="118" y="182" width="20" height="18"/>
<rect class="k1-bar k1-top" x="182" y="128" width="20" height="72"/>
<rect class="k1-bar k1-mid" x="210" y="146" width="20" height="54"/>
<rect class="k1-bar k1-low" x="238" y="191" width="20" height="9"/>
<rect class="k1-bar k1-top" x="302" y="173" width="20" height="27"/>
<rect class="k1-bar k1-low" x="330" y="182" width="20" height="18"/>
<rect class="k1-bar k1-low" x="358" y="191" width="20" height="9"/>
<rect class="k1-bar k1-top" x="422" y="119" width="20" height="81"/>
<rect class="k1-bar k1-mid" x="450" y="164" width="20" height="36"/>
<rect class="k1-bar k1-low" x="478" y="182" width="20" height="18"/>
<rect class="k1-bar k1-top" x="542" y="137" width="20" height="63"/>
<rect class="k1-bar k1-mid" x="570" y="155" width="20" height="45"/>
<rect class="k1-bar k1-low" x="598" y="191" width="20" height="9"/>
<rect class="k1-bar k1-top" x="662" y="119" width="20" height="81"/>
<rect class="k1-bar k1-low" x="690" y="173" width="20" height="27"/>
<rect class="k1-bar k1-low" x="718" y="182" width="20" height="18"/>
<rect class="k1-win" x="40" y="212" width="120" height="50"/>
<text class="k1-sm" x="100" y="242">0 to 5 s</text>
<rect class="k1-win" x="160" y="212" width="120" height="50"/>
<text class="k1-sm" x="220" y="242">5 to 10 s</text>
<rect class="k1-win" x="280" y="212" width="120" height="50"/>
<text class="k1-sm" x="340" y="242">10 to 15 s</text>
<rect class="k1-win" x="400" y="212" width="120" height="50"/>
<text class="k1-sm" x="460" y="242">15 to 20 s</text>
<rect class="k1-win" x="520" y="212" width="120" height="50"/>
<text class="k1-sm" x="580" y="242">20 to 25 s</text>
<rect class="k1-win" x="640" y="212" width="120" height="50"/>
<text class="k1-sm" x="700" y="242">25 to 30 s</text>
<text class="k1-sm" x="400" y="290">unlabelled soundscape, cut into 5-second windows; bars = teacher scores for three species</text>
<text class="k1-sm" x="400" y="312">illustrative numbers; real rounds: BirdCLEF+ 2025 winner ran 4, the fifth gave no gain</text>
</svg>
<figcaption>One pseudo-label round as a loop: the teacher scores every 5-second window, sharpening shrinks the weak scores, a student trains on the result and then takes the teacher slot for the next round.</figcaption>
</figure>

The evidence, with the numbers the writeups report:

![Reported pseudo-labelling gains in five competitions](/imgs/blogs/kaggle-audio-speech-competitions-playbook-9.webp)

| Competition, rank, team | What they pseudo-labelled | Reported effect |
| --- | --- | --- |
| TF Speech 2018, 1st, Heng-Ryan-See | test clips, accepted only if the new model beat the old on validation and leaderboard | no delta reported |
| RFCx 2021, 2nd, Selim Seferbekov | the unlabelled parts of training minutes, 4 to 10 soft rounds | "0.86 on TP/FP alone easily reached 0.96x" (LB) |
| BirdCLEF 2024, 1st, Team Kefir | unlabelled target-site soundscapes | 0.615368 to 0.639777 private (+0.0244) |
| BirdCLEF+ 2025, 1st, Nikita Babych | soundscapes, 4 noisy-student rounds | 0.909, 0.918, 0.927, 0.93; a 5th round added nothing |
| BirdCLEF+ 2025, 2nd, Volodymyr Sydorskyi and Fernando Gonçalves | soundscapes | 0.86 to 0.895 after the first round |
| Bengali.AI 2023, 1st, chimege | YouTube audio | public WER about 0.370 to 0.360, later 0.325 to 0.312 with more |

Three conditions separate the paying cases from the rest.

**It pays when you have unlabelled audio from the test world.** BirdCLEF 2021 to 2023 gave no unlabelled target soundscapes, and 0 of the top 9 in those years pseudo-labelled them. The year they arrived, all three winners used them, and every one of the 2025 top ten did.

**It pays when the teacher is already decent on that world.** A teacher that is often wrong teaches its mistakes back, so the order matters: first a model that handles field audio, then pseudo labels. The 2026 winner did Perch distillation first (0.935+), self-training on top.

**It pays when you control the noise.** Every multi-round winner added a guard, and the 2025 winner's later rounds would not converge without one:

![Sharpen, zero the tail, cap: one window worked through](/imgs/blogs/kaggle-audio-speech-competitions-playbook-12.webp)

**Sharpen**: raise each probability to a power above 1, so weak guesses fade (2025 winner). **Zero the tail** below a small threshold. **Cap**: never let a guess outshout a trusted label (2026 winner, after uncapped pseudo labels on distilled models failed). The illustrative toy below runs the same arithmetic.

```python
# Illustrative toy: three guards on one window's pseudo labels (not any team's code).
import numpy as np

teacher = np.array([0.90, 0.60, 0.30, 0.08])   # teacher probabilities, 4 species
sharp = teacher ** 2                            # sharpen: power above 1
sharp[sharp < 0.1] = 0.0                        # zero the tail
capped = np.minimum(sharp, 0.5)                 # never louder than a trusted label

for name, v in [("teacher", teacher), ("sharpened+tail", sharp), ("capped", capped)]:
    print(f"{name:15s}", np.round(v, 4), " sum =", round(float(v.sum()), 4))
```

```console
teacher         [0.9  0.6  0.3  0.08]  sum = 1.88
sharpened+tail  [0.81 0.36 0.   0.  ]  sum = 1.17
capped          [0.5  0.36 0.   0.  ]  sum = 0.86
```

The label mass falls from 1.88 to 0.86. In formula form, with teacher probability $p$, power $\gamma > 1$, tail threshold $\tau$ and cap $c$, the trained target is $\tilde{y} = \min\left(c,\ p^{\gamma}\cdot\mathbb{1}[p^{\gamma} \ge \tau]\right)$.

**When it did not pay.** griffith (2nd, 2023) hand-labelled candidate no-calls to clean pseudo labels and reported it did not help; Nikita Babych reported that concatenating pseudo-labelled data in batches worked worse than mixing it into training clips; tennogh (2nd, 2026) found that pseudo-labelling his insect specialist did not help. So the rule we take from the series: **pseudo-label when you have unlabelled target-domain audio and a teacher that already handles that domain; add rounds only with an explicit noise guard; and mix pseudo-labelled audio into real clips rather than appending it as a separate pile.** The sibling post [*Pseudo-labelling and distillation for audio*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation) covers every variant.

## 7. Speech is the same playbook with a language model attached

The four questions give speech the same kind of answers: a transcript label means a sequence model, the gap is speakers and domains, and the decisive work happened in the data and in the text around the model. The transfer from the bird side is direct: clean labels with your own model, bring in test-world audio, and expect much of the gain outside the acoustic model.

![Bengali.AI and Brain-to-text speech pipelines](/imgs/blogs/kaggle-audio-speech-competitions-playbook-13.webp)

Top row: chimege won Bengali.AI (private WER 0.372, 0.040 ahead of 2nd) with a single Whisper-medium, a new 12k-token Bengali tokenizer that shortened sequences enough to run beam search inside the time limit, three rounds of keeping only clips the model could transcribe with WER below 15%, pseudo-labelled YouTube audio, and four punctuation models that took public WER from about 0.360 to about 0.325. Bottom row: Brain-to-text '25's public writeups converged on a cascade: a neural encoder that outputs **phonemes** (speech sounds) with CTC, an n-gram language model that turns them into word candidates, and an LLM that picks or merges the best sentence, wrapped in seed ensembles. The winners, Infera-Neuro, reached 1.537% private WER against the host baseline's 6.70% public, and described their method only in a private summary, so the row is the field's consensus, not theirs. Inside the models:  [how Whisper works](/blog/machine-learning/speech-to-text/whisper-under-the-hood) and [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment).

## 8. What did not transfer

The most useful failures are ideas that worked a year earlier or later:

| Idea | Failed for | Worked for |
| --- | --- | --- |
| Distillation into a small student | adsr, BirdCLEF 2023 3rd | NVBird, 2024 3rd; Babych, 2026 1st |
| Extra Xeno-canto data | Team Kefir, 2024 1st; Babych, 2026 1st | Volodymyr, 2023 1st |
| Inputs longer than 5 seconds | Babych, 2026 1st | Babych, 2025 1st (20 s); the 2021 top three |
| Hard-gating windows with a nocall detector | Dr. Kitamura's team, 2021 1st (used it softly instead) | none in later years |
| CQT and learned front ends instead of mel | Volodymyr, 2023 1st; the 2023 4th, 2024 4th and 2025 7th places | CQT was the field's default in G2Net, which is not audio |

Each was checked against a year whose rules or data made it wrong. Long inputs help when labels are vague in time and calls are long (frogs and insects in 2025); they hurt when labels are exact to the 5-second window (2026's expert-labelled soundscapes).

## 9. The playbook on one page

1. **Read the rules as a design document:** label type, metric, inference clock, test-world audio.
2. **Measure the data:** files per class, ten test-like clips by ear, trivial baseline submissions.
3. **Build the timed, exported pipeline and the grouped split first.**
4. **Start from the recipe your label type points to** (the decision tree above).
5. **Bring the test world in:** target background noise, a pretrained domain model as teacher, then guarded pseudo labels.
6. **Make ensemble members different on purpose**, and re-test anything carried over from last year.

## 10. Series map

**Orientation**

- [How Kaggle audio competitions work: from whale calls to soundscapes](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)

**Speech and text**

- [Text Normalization 2017: how the English and Russian winners taught a speech engine to read](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions)
- [TensorFlow Speech Recognition Challenge: the words that were not on the list](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions)
- [Bengali.AI Speech Recognition: why cleaning the labels beat every model choice](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions)
- [Brain-to-text '25: decoding attempted speech from neurons](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions)

**General audio tagging and off-domain**

- [Freesound Audio Tagging 2018: log-mel CNNs, mixup and noisy-label tricks](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
- [Freesound Audio Tagging 2019: which noisy labels to trust](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [G2Net Gravitational Wave Detection: not audio, solved like audio](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions)

**Bioacoustics**

- [The 2013 whale and bird challenges: template matching and tree ensembles](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
- [Cornell Birdcall Identification: training on clean birds, grading on a noisy forest](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Rainforest Connection: the labels nobody gave them](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [BirdCLEF 2021: how the winners learned to hear silence](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [BirdCLEF 2022: what to do with a bird that has five recordings](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF 2023: the two-hour CPU clock and the data everyone else missed](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF 2024: when the unlabeled soundscapes became the training set](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025: teaching a model to listen to its own homework](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026: what the Pantanal winners kept and dropped](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [BirdCLEF 2021 to 2026: six years of winning recipes, side by side](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)

**Cross-cutting techniques (final wave)**

- [From waveform to picture: audio front ends on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt)
- [Weak labels and SED heads](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads)
- [Pseudo-labelling and distillation for audio](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation)
- [The audio augmentation playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook)
- [Validation and CPU inference for audio competitions](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference)

## References

### Competitions

- [Marinexplore and Cornell University Whale Detection Challenge](https://www.kaggle.com/competitions/whale-detection-challenge)
- [ICML 2013 Whale Challenge, Right Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux)
- [MLSP 2013 Bird Classification Challenge](https://www.kaggle.com/competitions/mlsp-2013-birds)
- [Multi-label Bird Species Classification, NIPS 2013](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013)
- [Text Normalization Challenge, English](https://www.kaggle.com/competitions/text-normalization-challenge-english-language)
- [Text Normalization Challenge, Russian](https://www.kaggle.com/competitions/text-normalization-challenge-russian-language)
- [TensorFlow Speech Recognition Challenge](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge)
- [Freesound General-Purpose Audio Tagging Challenge](https://www.kaggle.com/competitions/freesound-audio-tagging)
- [Freesound Audio Tagging 2019](https://www.kaggle.com/competitions/freesound-audio-tagging-2019)
- [Cornell Birdcall Identification](https://www.kaggle.com/competitions/birdsong-recognition)
- [Rainforest Connection Species Audio Detection](https://www.kaggle.com/competitions/rfcx-species-audio-detection)
- [BirdCLEF 2021](https://www.kaggle.com/competitions/birdclef-2021)
- [G2Net Gravitational Wave Detection](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection)
- [BirdCLEF 2022](https://www.kaggle.com/competitions/birdclef-2022)
- [BirdCLEF 2023](https://www.kaggle.com/competitions/birdclef-2023)
- [Bengali.AI Speech Recognition](https://www.kaggle.com/competitions/bengaliai-speech)
- [BirdCLEF 2024](https://www.kaggle.com/competitions/birdclef-2024)
- [BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025)
- [Brain-to-text '25](https://www.kaggle.com/competitions/brain-to-text-25)
- [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)

### Writeups by rank

Winners, in date order:

- [Whale Detection 2013, 1st, SluiceBox (approaches thread)](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156)
- [ICML Right Whale Redux 2013, 1st, SluiceBox](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871)
- [MLSP 2013 Birds, 1st, beluga](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457)
- [NIPS4B 2013, 1st, Mario Lasseck](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383)
- [Text Normalization English, 1st, sergey.kozub](https://www.kaggle.com/competitions/text-normalization-challenge-english-language/discussion/43963)
- [TF Speech 2018, 1st, Heng-Ryan-See](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728)
- [Freesound 2018, 1st, Cochlear.ai (DCASE technical report)](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Jeong_102.pdf)
- [Freesound 2019, 1st, Ruslan Baikulov](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924)
- [Cornell Birdcall 2020, 1st, Ryan Wong](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution)
- [RFCx 2021, 1st, Watercooled](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution)
- [BirdCLEF 2021, 1st, Dr. Kitamura's team (quick solution)](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution)
- [G2Net 2021, 1st, KDL (deep learning part)](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part)
- [BirdCLEF 2022, 1st, KDL](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)
- [BirdCLEF 2023, 1st, Volodymyr](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y)
- [Bengali.AI Speech 2023, 1st, chimege](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution)
- [BirdCLEF 2024, 1st, Team Kefir](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution)
- [BirdCLEF+ 2025, 1st, Nikita Babych](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [BirdCLEF+ 2026, 1st, Nikita Babych](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)

Other placings cited above:

- [RFCx 2021, 2nd, Selim Seferbekov](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution)
- [RFCx 2021, 9th, Chris Deotte](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb)
- [RFCx 2021, 11th, CPMP](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/cpmp-11th-place-the-0-931-magic-explained-image-cl)
- [G2Net 2021, 18th, hengck23 (learnable CQT)](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275318)
- [BirdCLEF 2022, 2nd, LeonShangguan](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten)
- [BirdCLEF 2023, 3rd, adsr (Mario Lasseck)](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-)
- [BirdCLEF 2023, 10th, LeonShangguan](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution)
- [BirdCLEF 2024, 2nd, adsr (Mario Lasseck)](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution)
- [BirdCLEF 2024, 3rd, NVBird](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution)
- [BirdCLEF+ 2025, 2nd, volodymyr vialactea](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab)
- [BirdCLEF+ 2025, 3rd, Leon&Simon](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution)
- [BirdCLEF+ 2026, 2nd, tennogh](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a)
- [BirdCLEF+ 2026, 3rd, kapenon](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution)

### Code

- [SluiceBox whale detection code (moby)](https://github.com/nmkridler/moby)
- [beluga MLSP 2013 code](https://github.com/gaborfodor/MLSP_2013)
- [Ryan Wong, Cornell Birdcall 1st place code](https://github.com/ryanwongsa/kaggle-birdsong-recognition)
- [Christof Henkel, BirdCLEF 2021 2nd place code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place)
- [tattaka, BirdCLEF 2021 4th place SED](https://github.com/tattaka/birdclef-2021)
- [BirdCLEF 2021 1st place code](https://github.com/namakemono/kaggle-birdclef-2021)
- [Volodymyr Sydorskyi, BirdCLEF 2023 1st place code](https://github.com/VSydorskyy/BirdCLEF_2023_1st_place)
- [Volodymyr Sydorskyi, BirdCLEF+ 2025 2nd place code](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place)
- [Hidehisa Arai, introduction to sound event detection notebook](https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection)
- [PANNs code (audioset_tagging_cnn)](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer)

### Papers and other sources

- [Kong et al., PANNs: large-scale pretrained audio neural networks (arXiv 1912.10211)](https://arxiv.org/abs/1912.10211)
- [Perch 2.0 paper (arXiv 2508.04665)](https://doi.org/10.48550/arXiv.2508.04665)
- [Henkel, Pfeiffer, Singer, BirdCLEF 2021 2nd place working note (CEUR-WS paper-134)](https://ceur-ws.org/Vol-2936/paper-134.pdf)
- [Murakami, Tanaka, Nishimori, BirdCLEF 2021 1st place working note (CEUR-WS paper-136)](https://ceur-ws.org/Vol-2936/paper-136.pdf)
- [BIT, Brain-to-text '25 third place method (arXiv 2511.21740)](https://arxiv.org/abs/2511.21740)
- [NIPS4B 2013 proceedings](https://sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf)

**Posts linked above.** [Orientation](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) · [Spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) · [2013](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions) · [Text Norm](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions) · [TF Speech](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions) · [FS 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions) · [FS 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) · [Cornell](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) · [RFCx](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) · [BC 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) · [G2Net](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions) · [Bengali](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions) · [B2T '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions) · [BC synthesis](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes) · [Whisper](/blog/machine-learning/speech-to-text/whisper-under-the-hood) · [CTC](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment) · [BC 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions) · [BC 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions) · [BC 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions) · [BC 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions) · [BC 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions) · [Front ends](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt) · [Weak labels](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads) · [Pseudo-labels](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation) · [Augmentation](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook) · [Validation](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference)
