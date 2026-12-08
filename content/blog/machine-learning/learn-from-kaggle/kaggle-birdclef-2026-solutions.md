---
title: "Kaggle BirdCLEF+ 2026: what the Pantanal winners kept and dropped from five years of recipes"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 44 published solution writeups from BirdCLEF+ 2026: 234 birds, frogs, insects and mammals in Brazilian wetland soundscapes, a 90-minute CPU budget, the first expert-labelled training soundscapes, and how the winners combined Perch v2 distillation, capped pseudo labels and rank blending."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "knowledge-distillation", "pseudo-labeling", "sound-event-detection", "perch", "spectrogram"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 38
---

> **TL;DR.** BirdCLEF+ 2026 (March 11 to June 3, 2026, **4,094 teams**, USD 50,000) asked which of **234 species** (162 birds, 35 amphibians, 28 insects, 8 mammals, 1 reptile) call in each 5-second window of 1-minute recordings from the Brazilian Pantanal, on 2 CPU cores within **90 minutes**. Two things were new: Google's **Perch v2** bird model was public and strong, and the hosts released **expert-labelled training soundscapes** for the first time. **Nikita Babych, the 2025 winner, won again alone (private 0.96574)**, 0.00561 clear of a field where ranks 2 to 10 sat within 0.00386. The recipe: teach every CNN to imitate Perch first, then self-train on unlabelled soundscapes with pseudo labels **capped so they can never outshout the trusted labels**, and blend nine models with native Perch in rank space. 2nd place climbed five pseudo-label rounds and refused Perch distillation to stay different; 3rd place rose from public 541 to private 3 on sampling and priors. **The lesson:** when a strong pretrained model is free to everyone, the edge moves to how you mix trusted, borrowed and self-made labels.

![Rank 1 recipe strip: six slots from front end to inference, filled with the choices the 1st place writeup describes](/imgs/blogs/kaggle-birdclef-2026-solutions-2.webp)

This is the newest competition in the series. If spectrograms are new to you, the series opener [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) and [representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) cover the basics in ten minutes. The bank behind this post found **44 published writeups, and all 44 are covered**: ranks 1 to 10 in full sections, the other 34 in a technique paragraph each plus a parameter table.

## 1. The task by ear

Picture a microphone strapped to a tree in a Brazilian wetland, recording a minute at a time: a bird calls twice, frogs chorus, a cricket holds one high note, wind blows. For each 5-second slice, say how likely each of 234 species is to be in it.

![Sound card: a loud, clean 5-second training recording of one bird next to a faint, crowded 60-second test soundscape with a frog chorus, an insect band and the target call circled (synthetic)](/imgs/blogs/kaggle-birdclef-2026-solutions-1.webp)

The figure is the whole problem in one picture. A **spectrogram** is a picture of sound: time runs left to right, pitch runs bottom to top, and darker means louder. On the left is a training sample: a **focal recording**, made by a person pointing a microphone at one bird, loud and clean. On the right is a test sample: a **soundscape**, recorded by an unattended device, where the target call is faint and shares the picture with a frog chorus (a smeared texture) and an insect buzz (a thin band that runs all minute). Training data came from Xeno-canto and iNaturalist at 32 kHz: 35,549 focal clips. The hidden test set held about 600 one-minute soundscapes from 35 recorders at 18 locations, cut into 7,200 scored 5-second windows and labelled by 12 Brazilian experts.

In ML terms this is **multi-label classification** (several species at once) under **domain shift** (train and test sound different). The usual model is a **sound event detection (SED)** network: a CNN reads the spectrogram as an image, scores each species per time frame, and attention pools the frames into one score per window. The [Cornell Birdcall post](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) builds that head from scratch.

## 2. What made it hard

Three constraints decided the competition.

**Most classes had almost no training sound.** Look at the bars: birds own 34,799 of the 35,549 focal clips. Amphibians have 451, insects 199, mammals 99 and the single reptile class 1. Worse, **28 classes (25 insects, 3 amphibians) had no focal clip at all**, and most insects are not even species but **sonotypes**: a recurring sound pattern an expert can name (`47158son16`) without knowing which animal makes it.

![The 234 classes by taxon with the 28 no-focal-data classes hatched, focal clips per taxon on a log scale, and the CLEF overview's 0.521 versus 0.842 AUC on those 28 classes](/imgs/blogs/kaggle-birdclef-2026-solutions-3.webp)

The organisers' overview paper put a number on it: on those 28 classes, models trained only on focal clips averaged ROC-AUC **0.521**, a coin flip. Teams that used soundscapes, pseudo labels or external data reached **0.842**.

**The labelled soundscapes were new, and few.** For the first time the hosts shipped `train_soundscape_labels.csv`: expert labels on 5-second windows of training soundscapes from the same region (the overview counts 1,478 labelled 5-second intervals covering 75 species; writeups describe 66 labelled files). Some test species appear only there. Every top team had to decide how much weight a few hundred trusted windows deserve next to 35,000 focal clips.

**Inference ran on a CPU, in 90 minutes.** Two cores, 16 GB of RAM, no GPU, no internet. The overview notes that one unoptimised pass of Perch 2.0 over the test set took about 30 to 45 minutes. Every extra model had to buy its minutes.

And one thing made it easier: **Perch v2**, Google's bioacoustics model trained on a large multi-taxa corpus, was public, ran on CPU, and already knew many of the 234 classes. The public notebooks built around it (Perch embeddings fed to a small state-space model called **ProtoSSM**) scored about 0.950 public; one negative-results post counted about 890 teams parked there. The question for everyone above that line was what to add to Perch, not whether to use it.

## 3. The metric on a toy example

The score is **macro-averaged ROC-AUC that skips classes with no true positive**. ROC-AUC for one species is the chance that a randomly chosen window where the species calls gets a higher score than a randomly chosen window where it does not. 1.0 is perfect ordering, 0.5 is guessing. "Macro" means compute that per species and average, so a frog with nine positives counts exactly as much as a common bird with nine hundred.

![Worked metric: eight windows by three classes, AUC 0.917 for a bird, 0.867 for a frog, the insect with no positives skipped, macro AUC 0.892](/imgs/blogs/kaggle-birdclef-2026-solutions-4.webp)

Work it by hand. Class A has two positives (scores 0.80 and 0.35) and six negatives. The 0.80 beats all six; the 0.35 beats five and loses to the 0.40 in window 7. That is 11 wins out of 12 pairs, 0.917. Class B has three positives and five negatives; the 0.25 positive loses to the two 0.30 negatives, so 13 of 15, 0.867. Class C has no positive, so it is dropped no matter how wild its predictions look. The macro score is the mean of 0.917 and 0.867.

```python
# Illustrative toy, not a team's code: BirdCLEF-style macro ROC-AUC
# that skips classes with no positive window.
from sklearn.metrics import roc_auc_score
import numpy as np

truth = np.array([[0,1,0,0,1,0,0,0],    # class A, a bird
                  [0,0,1,1,0,1,0,0],    # class B, a frog
                  [0,0,0,0,0,0,0,0]])   # class C, an insect nobody heard
pred  = np.array([[.10,.80,.20,.30,.35,.05,.40,.15],
                  [.20,.10,.60,.70,.30,.25,.30,.05],
                  [.90,.80,.70,.90,.60,.90,.80,.70]])

aucs = {}
for name, y, p in zip("ABC", truth, pred):
    if y.sum() == 0:            # no true positive: dropped from the average
        print(f"class {name}: skipped")
        continue
    aucs[name] = roc_auc_score(y, p)
    print(f"class {name}: AUC = {aucs[name]:.3f}")
print(f"macro AUC = {np.mean(list(aucs.values())):.3f}")
```

```console
class A: AUC = 0.917
class B: AUC = 0.867
class C: skipped
macro AUC = 0.892
```

Two consequences shaped every solution. First, only the **order** of scores within a species matters, never their absolute size, which is why so many teams blended models by rank. Second, a rare frog with a handful of test positives moves the average as much as the commonest bird, so the long tail of amphibians and insects decided the board.

## 4. The scorecard

![Top 10 private scores as dots with each team's public rank underneath, a 0.00561 gap from 1st to 2nd, ranks 2 to 10 within 0.00386, kapenon rising from public 541 and Yannan Chen falling from public 2](/imgs/blogs/kaggle-birdclef-2026-solutions-5.webp)

The winner sits alone; the next nine are packed into a band narrower than the winner's lead. The public board (34 percent of the test) was a weak guide: only 4 of the public top 10 stayed in the private top 10, and the overview paper reports the top 20 separated by about 0.010.

| Rank | Team | Private | Public rank | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Nikita Babych | 0.96574 | 1 | Perch-distilled CNNs + Noisy Student | Cosine distillation, capped pseudo labels, LSS injector, 0.8/0.2 rank blend with Perch | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati) |
| 2 | tennogh | 0.96013 | 12 | Own CNNs + public Perch | Five pseudo-label rounds, no Perch distillation, soft AUC loss, Insecta specialist | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a) |
| 3 | kapenon | 0.95992 | 541 | Three OpenVINO SEDs | Sampling shares, site and hour priors, per-file scaling | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution) |
| 4 | BirdCLEF+ 2026 Team | 0.95902 | 3 | Perch + distilled SEDs | Perch as rank-gating prototype, CPU lane scheduler | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution) |
| 5 | Jiacheng Ma | 0.95824 | 26 | Perch-distilled CNNs + public | dB-domain filter augmentation "bug" worth 0.01+ | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/5th-place-solution-both-are-all-you-need) |
| 6 | Sinan Calisir | 0.95762 | 9 | Own CNNs + public Perch | Independent pseudo-label tracks, one fused OpenVINO graph | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/6th-place-solution) |
| 7 | 空飛ぶ宝石 | 0.95715 | 45 | Distilled 10 s SEDs | Hand re-labelled about 4k clips into 10 s windows | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2026-birdclef-7th-solution) |
| 8 | kazumax | 0.95675 | 73 | Distilled SEDs + stackers | GRU, LSTM and GBDT second stage over 60 s | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/8th-place-solution) |
| 9 | Yannan Chen | 0.95661 | 2 | 10 s EffNetV2-S | Class-interaction module on clean labelled soundscapes | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution) |
| 10 | coolz | 0.95627 | 11 | Fine-tuned Perch | Perch v2 ported to PyTorch with a transformer SED head | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/10th-solution-simple-model-as-always) |

Read the family column and one fact jumps out: **nine of the ten use Perch v2 somewhere**, as a teacher, an ensemble member or the backbone itself. Only the 9th place has no Perch at all.

## 5. The winning solution: Nikita Babych

The 2025 winner came back and found, in the writeup's words, that "None of last year's ideas were producing competitive results". The 2025 recipe, iterative self-training without Perch, scored LB 0.931 while agent-written public notebooks using only Perch were higher. So Babych "accepted the rules of the club", and split the work in an unusual way: modelling decisions stayed human, software was written by Claude Code.

### The intuition: copy the expert, then practise on the field

An analogy. A junior birder learns fastest by sitting next to an expert and imitating what the expert notices, then going out alone into the marsh and checking themselves against their own best guesses. The 1st place does both steps literally. The expert is Perch v2. The marsh is the unlabelled training soundscapes. And the guardrail is that a guess the junior made up must never count more than what a real expert wrote down.

### Mechanism 1: distil every backbone to Perch with a cosine loss

**Knowledge distillation** means training a student model to reproduce something a teacher outputs. Here the teacher output is Perch's **embedding**: a list of 1,536 numbers that summarises a 5-second clip. A fast timm CNN (regnety_032, eca_nfnet_l0, EfficientNetV2-S, EfficientNet-B3) reads the same clip, a linear layer projects its features to 1,536 numbers, and the loss pushes the two lists together.

![Perch distillation: a student vector pointing the same way as the teacher but half as long has cosine loss 0, a vector rotated 40 degrees has cosine loss 0.23; distil 11 epochs at LR 5e-4, then fine-tune 8 to 15 epochs at LR 2e-4](/imgs/blogs/kaggle-birdclef-2026-solutions-6.webp)

The choice of loss is the subtle part. **Cosine loss** only measures the angle between the two vectors; **MSE** also punishes a difference in length. Look at the picture: a student pointing exactly where Perch points but at half the length has cosine loss 0. The writeup reports that cosine "converged faster and better than unnormalized MSE" (no number given). Our reading, labelled as ours: the direction of an embedding carries what kind of sound it is, while the length mostly carries loudness and confidence, which a fine-tuning phase can relearn anyway. Distillation runs 11 epochs at LR 5e-4, then the model is fine-tuned on species labels at LR 2e-4. Distillation alone, with no self-training, reached LB **0.935+**. Crucially, the backbone was **re-distilled for every model**, so the nine students did not share one copy of Perch's opinion.

### Mechanism 2: two injectors that must not overlap

The labelled soundscapes (LSS) are the most valuable data in the competition and also the easiest to overfit, because there are so few. The 1st place feeds them through an **injector**: a labelled soundscape chunk is mixed into a focal clip, and the combined label is the element-wise maximum of the two. At first this "overfitted quickly even at a few injections per batch". The fix was to **rescale the soundscape labels so they sum to 0.5** instead of giving each species a full 1.0.

![A batch of eight focal clips: two receive a labelled-soundscape chunk with labels rescaled to sum 0.5, six receive a pseudo-labelled chunk with labels capped at sum 0.75, none receive both; inset LB 0.935, 0.946, 0.950, 0.949 across self-training rounds](/imgs/blogs/kaggle-birdclef-2026-solutions-7.webp)

Then came self-training, the **Noisy Student** loop from the 2025 win: a teacher ensemble predicts soft labels (**pseudo labels**) for the unlabelled soundscapes, a student trains on them plus the real labels, and the student becomes the next teacher. On the pre-distilled models, any pseudo labels at first made results "much worse". The writeup's diagnosis: noisy pseudo labels "pull the entire signal toward themselves". Two changes made it work. Pseudo-label sums are **capped at 0.75**, below the focal label of 1.0. And the LSS injector (ratio 0.1875 during self-training) and the pseudo-label injector (ratio 0.75) act on **separate focal samples**: "the two injectors **must not overlap**". The inset shows what it bought on a two-seed eca_nfnet_l0 SED: supervised 0.935, round 1 0.946, round 2 0.950, round 3 0.949. Most models stopped at two rounds.

<figure class="blog-anim">
<svg viewBox="0 0 900 600" role="img" aria-label="One Noisy Student round as practised by the 1st place team. Step 1: a 60 second unlabelled soundscape split into twelve 5 second windows appears and the teacher ensemble's soft scores rise as small bars above each window. Step 2: the label bars of one chosen window are scaled down so they sum to at most 0.75, under a cap line. Step 3: that 5 second chunk slides down and is mixed into a clean focal training clip whose own label stays 1.0. Step 4: the student, a new model, is trained on the mixed clip and becomes the next round's teacher, and the counter moves from round 1 to round 2. The loop then repeats." style="width:100%;height:auto;max-width:880px">
<style>
.bc-t{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.bc-s{font:500 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.bc-win{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.bc-pick{fill:var(--surface,#f3f4f6);stroke:var(--accent,#6366f1);stroke-width:3}
.bc-bar{fill:var(--text-secondary,#6b7280);transform-box:fill-box;transform-origin:50% 100%;animation:bc-grow 12s ease-out infinite}
.bc-barp{fill:var(--accent,#6366f1);transform-box:fill-box;transform-origin:50% 100%;animation:bc-grow 12s ease-out infinite}
.bc-cap{transform-box:fill-box;transform-origin:50% 100%;animation:bc-capk 12s ease-in-out infinite}
.bc-seg{fill:var(--accent,#6366f1);stroke:var(--background,#fff);stroke-width:1.5}
.bc-line{stroke:var(--text-primary,#1f2937);stroke-width:2;stroke-dasharray:6 5}
.bc-chunk{fill:var(--accent,#6366f1);opacity:0;animation:bc-slide 12s ease-in-out infinite}
.bc-clip{fill:var(--surface,#f3f4f6);stroke:var(--text-primary,#1f2937);stroke-width:2}
.bc-call{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:4;stroke-linecap:round}
.bc-one{fill:var(--text-primary,#1f2937)}
.bc-stu{animation:bc-stuk 12s ease-in-out infinite}
.bc-box{fill:var(--surface,#f3f4f6);stroke:var(--accent,#6366f1);stroke-width:2.5}
.bc-arr{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:2}
.bc-r1{animation:bc-r1k 12s ease-in-out infinite}
.bc-r2{opacity:0;animation:bc-r2k 12s ease-in-out infinite}
.bc-st{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.bc-h1{animation:bc-h1k 12s linear infinite}
.bc-h2{animation:bc-h2k 12s linear infinite}
.bc-h3{animation:bc-h3k 12s linear infinite}
.bc-h4{animation:bc-h4k 12s linear infinite}
@keyframes bc-grow{0%{transform:scaleY(0)}18%,100%{transform:scaleY(1)}}
@keyframes bc-capk{0%,22%{transform:scaleY(1)}38%,100%{transform:scaleY(.625)}}
@keyframes bc-slide{0%,40%{transform:translate(0,0);opacity:0}43%{transform:translate(0,0);opacity:1}60%,100%{transform:translate(-60px,250px);opacity:1}}
@keyframes bc-stuk{0%,62%{opacity:.2}76%,100%{opacity:1}}
@keyframes bc-r1k{0%,82%{opacity:1}90%,100%{opacity:0}}
@keyframes bc-r2k{0%,82%{opacity:0}90%,100%{opacity:1}}
@keyframes bc-h1k{0%,20%{opacity:1}23%,100%{opacity:.25}}
@keyframes bc-h2k{0%,20%{opacity:.25}23%,40%{opacity:1}43%,100%{opacity:.25}}
@keyframes bc-h3k{0%,40%{opacity:.25}43%,61%{opacity:1}64%,100%{opacity:.25}}
@keyframes bc-h4k{0%,61%{opacity:.25}64%,97%{opacity:1}100%{opacity:.25}}
@media (prefers-reduced-motion:reduce){.bc-bar,.bc-barp,.bc-cap,.bc-stu,.bc-r1,.bc-h1,.bc-h2,.bc-h3,.bc-h4{animation:none;opacity:1}.bc-cap{transform:scaleY(.625)}.bc-chunk{animation:none;opacity:1;transform:translate(-60px,250px)}.bc-r2{animation:none;opacity:0}}
</style>
<text class="bc-t" x="30" y="30">One Noisy Student round (1st place)</text>
<g class="bc-r1"><text class="bc-t" x="870" y="30" text-anchor="end">round 1 → round 2</text></g>
<g class="bc-r2"><text class="bc-t" x="870" y="30" text-anchor="end">round 2 → round 3</text></g>
<text class="bc-s" x="30" y="62">teacher ensemble's soft scores per 5 s window</text>
<rect class="bc-bar" x="45" y="122" width="40" height="28"/>
<rect class="bc-bar" x="115" y="135" width="40" height="15"/>
<rect class="bc-bar" x="185" y="104" width="40" height="46"/>
<rect class="bc-bar" x="255" y="128" width="40" height="22"/>
<rect class="bc-barp" x="325" y="90" width="40" height="60"/>
<rect class="bc-bar" x="395" y="132" width="40" height="18"/>
<rect class="bc-bar" x="465" y="112" width="40" height="38"/>
<rect class="bc-bar" x="535" y="138" width="40" height="12"/>
<rect class="bc-bar" x="605" y="118" width="40" height="32"/>
<rect class="bc-bar" x="675" y="126" width="40" height="24"/>
<rect class="bc-bar" x="745" y="140" width="40" height="10"/>
<rect class="bc-bar" x="815" y="120" width="40" height="30"/>
<rect class="bc-win" x="30" y="155" width="70" height="50"/>
<rect class="bc-win" x="100" y="155" width="70" height="50"/>
<rect class="bc-win" x="170" y="155" width="70" height="50"/>
<rect class="bc-win" x="240" y="155" width="70" height="50"/>
<rect class="bc-pick" x="310" y="155" width="70" height="50"/>
<rect class="bc-win" x="380" y="155" width="70" height="50"/>
<rect class="bc-win" x="450" y="155" width="70" height="50"/>
<rect class="bc-win" x="520" y="155" width="70" height="50"/>
<rect class="bc-win" x="590" y="155" width="70" height="50"/>
<rect class="bc-win" x="660" y="155" width="70" height="50"/>
<rect class="bc-win" x="730" y="155" width="70" height="50"/>
<rect class="bc-win" x="800" y="155" width="70" height="50"/>
<text class="bc-s" x="30" y="226">0 s</text>
<text class="bc-s" x="450" y="226" text-anchor="middle">unlabelled 60 s soundscape, 12 windows</text>
<text class="bc-s" x="850" y="226" text-anchor="end">60 s</text>
<text class="bc-s" x="620" y="262">chosen window's soft labels</text>
<g class="bc-cap">
<rect class="bc-seg" x="680" y="280" width="60" height="60"/>
<rect class="bc-seg" x="680" y="340" width="60" height="40"/>
<rect class="bc-seg" x="680" y="380" width="60" height="20"/>
</g>
<line class="bc-line" x1="660" y1="325" x2="800" y2="325"/>
<text class="bc-t" x="760" y="318">sum ≤ 0.75</text>
<line x1="660" y1="400" x2="800" y2="400" stroke="var(--border,#d1d5db)" stroke-width="2"/>
<text class="bc-s" x="760" y="392">0</text>
<text class="bc-s" x="30" y="388">focal training clip (one clean call)</text>
<rect class="bc-clip" x="30" y="400" width="400" height="60" rx="4"/>
<path class="bc-call" d="M70 412 L82 432 L92 450"/>
<path class="bc-call" d="M120 412 L132 432 L142 450"/>
<path class="bc-call" d="M170 412 L182 432 L192 450"/>
<path class="bc-call" d="M350 412 L362 432 L372 450"/>
<rect class="bc-one" x="30" y="468" width="160" height="12"/>
<text class="bc-s" x="198" y="480">focal label stays 1.0</text>
<rect class="bc-chunk" x="310" y="155" width="70" height="50" rx="3"/>
<path class="bc-arr" d="M436 430 L486 430" marker-end="none"/>
<path class="bc-arr" d="M478 422 L488 430 L478 438"/>
<g class="bc-stu">
<rect class="bc-box" x="494" y="400" width="140" height="60" rx="8"/>
<text class="bc-t" x="564" y="426" text-anchor="middle">student</text>
<text class="bc-s" x="564" y="446" text-anchor="middle">(new model)</text>
<path class="bc-arr" d="M634 430 L650 430 L650 470 L870 470 L870 215"/>
<path class="bc-arr" d="M862 225 L870 213 L878 225"/>
<text class="bc-s" x="660" y="492">becomes next round's teacher</text>
</g>
<rect class="bc-st" x="30" y="520" width="200" height="60" rx="6"/>
<rect class="bc-st" x="250" y="520" width="200" height="60" rx="6"/>
<rect class="bc-st" x="470" y="520" width="200" height="60" rx="6"/>
<rect class="bc-st" x="690" y="520" width="180" height="60" rx="6"/>
<g class="bc-h1"><text class="bc-t" x="130" y="546" text-anchor="middle">1 teacher scores</text><text class="bc-s" x="130" y="566" text-anchor="middle">every window</text></g>
<g class="bc-h2"><text class="bc-t" x="350" y="546" text-anchor="middle">2 cap the labels</text><text class="bc-s" x="350" y="566" text-anchor="middle">sum ≤ 0.75 &lt; 1.0</text></g>
<g class="bc-h3"><text class="bc-t" x="570" y="546" text-anchor="middle">3 mix the chunk</text><text class="bc-s" x="570" y="566" text-anchor="middle">into a focal clip</text></g>
<g class="bc-h4"><text class="bc-t" x="780" y="546" text-anchor="middle">4 train student</text><text class="bc-s" x="780" y="566" text-anchor="middle">it becomes teacher</text></g>
</svg>
<figcaption>One Noisy Student round: the teacher labels unlabelled soundscape windows, the labels are capped below the trusted focal label, and the chunk is mixed into a focal clip to train the next model (1st place, 2 rounds for most models).</figcaption>
</figure>

A toy version of the label arithmetic (illustrative, not the team's code; the 50/50 waveform mix is our simplification):

```python
# Illustrative toy, not the 1st place code: mixing a soundscape chunk into a
# focal clip and rescaling the chunk's labels so they cannot outweigh the focal label.
import numpy as np

def inject(focal_wave, focal_label, chunk_wave, chunk_label, chunk_sum):
    mixed_wave = 0.5 * focal_wave + 0.5 * chunk_wave
    s = chunk_label.sum()
    scaled = chunk_label * (chunk_sum / s) if s > chunk_sum else chunk_label
    return mixed_wave, np.maximum(focal_label, scaled)   # element-wise max

focal = np.array([1.0, 0, 0, 0])           # a clean call of species 0
lss   = np.array([0, 1.0, 1.0, 0])         # expert soundscape labels: 2 species
pl    = np.array([0, 0.9, 0.6, 0.4])       # teacher's soft pseudo labels

_, y1 = inject(0, focal, 0, lss, chunk_sum=0.5)
_, y2 = inject(0, focal, 0, pl,  chunk_sum=0.75)
print("LSS injected:", y1.round(3))
print("PL injected: ", y2.round(3))
```

```console
LSS injected: [1.   0.25 0.25 0.  ]
PL injected:  [1.    0.355 0.237 0.158]
```

### Mechanism 3: diversity by design, and Perch blended by rank

Distillation plus self-training makes models that think alike. The 1st place manufactured diversity: different backbones, an SED head on most, one MLP head, one **genus-level** model (it predicts the genus, then copies the score to every species in that genus, worth "~0.001-0.002" when stuck at 0.96+), one student distilled from a different teacher (AudioProtoPNet-5-BirdSet-XCL), and a B3 **specialist** for amphibians and insects trained on 41,127 extra samples across 1,903 species. Native Perch then joins at 20 percent.

![Rank blending on one class: in probability space Perch's 0.2 share adds at most 0.010 to any window, in rank space it adds 0.04 to 0.20 and gets its intended say](/imgs/blogs/kaggle-birdclef-2026-solutions-8.webp)

Why ranks? Perch's probabilities for a class can live on a much smaller scale than the fine-tuned ensemble's. Blend raw probabilities 0.8/0.2 and Perch's share can be a sliver that never changes the order. Convert each model's scores to ranks within each class first and 20 percent really means 20 percent. Since the metric only reads the order, nothing is lost. Babych found native Perch "essential to the ensemble", with most of its boost on species that never appear in the labelled soundscapes.

Post-processing was tuned on validation, not the LB: a site prior, a per-file max boost, a temporal kernel by class ([0.33, 0.33, 0.33] for amphibian and insect textures, [0.2, 0.6, 0.2] otherwise) and taxonomy smoothing. Validation averaged two labelled-soundscape splits, one around Site 22 and one greedily covering species.

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | No-Perch 2-round self-training ensemble: LB 0.931, below Perch-only public notebooks | Perch knowledge is needed | Distil to Perch embeddings, then fine-tune | LB 0.935+ without self-training | Distil every model first |
| 2 | Choice of distillation loss | not stated | Cosine vs unnormalised MSE | Cosine "converged faster and better" | Cosine |
| 3 | LSS injector overfitted fast | Full labels on a few samples dominate | Normalise injected label sum to 0.5 | "started working pretty well" | Sum 0.5, 2 clean LSS chunks per batch |
| 4 | Pseudo labels on distilled models: "much worse" | Noisy labels pull the signal to themselves | Cap PL sum at 0.75; LSS and PL on separate clips | 0.935, 0.946, 0.950, 0.949 by round | Mostly 2 rounds |
| 5 | Inputs longer than 5 s underperformed | Context outside the labelled chunk distracts | 5 s vs longer | not stated numerically | 5 s chunks |
| 6 | Rare amphibians indistinguishable in crowds | Genus signal is shared | Genus-level model, scattered to species | ~0.001 to 0.002 | Keep |
| 7 | Many Site 22 samples | Non-LSS species are rare at Site 22 | Mask them at Site 22 | ~0.002 | Keep |
| 8 | Native Perch weak alone on LSS species, yet helps | It carries species with no test-domain labels | Blend tests | Most gain on non-LSS species | Rank blend 0.8 / 0.2 |
| 9 | Distilled self-trained models correlate | Diversity must be designed | Re-distil per model; vary heads, labels, teachers | Two seeds gave "a noticable boost" | 9-model diverse ensemble |
| 10 | Extra XC / iNat data for target species | not stated | Add it | "consistently worse" | Competition data only, except the specialist |
| 11 | Validation vs LB tuning | Domain-tailored splits are stable | Tune on Site-22 + greedy splits | Beat LB-readjusted params | Tune on validation |

Rows 3 and 4 are one idea: the trusted labels are few, so protect them. The 0.5 sum stopped a handful of windows from dominating; the 0.75 cap and separate clips stopped the model's own guesses from drowning those windows out. Row 10 is the counterintuitive one: more data for the target species hurt, which says the bottleneck was the soundscape domain, not the number of clean calls. Row 11 is the quiet reason Babych held rank 1 on both boards: nothing was tuned to the public LB.

## 6. Second place: tennogh, diversity on purpose

tennogh, self-described "a relative beginner", also used Claude for code. The TL;DR is four parts: "Public Perch+Improved distilled SED+Own CNN pipeline+Insecta specialist". The defining choice was strategic: strong public Perch notebooks already existed, so tennogh's own models only had value if they were **different** from them.

![2nd place round ladder: best single model from 0.881 LB on competition data through focal PL and five soundscape rounds to 0.938 LB in round 4, with the 7-member ensemble at 0.959 LB / 0.960 PB](/imgs/blogs/kaggle-birdclef-2026-solutions-9.webp)

Perch distillation gave about +0.02 across tennogh's backbones (best LB 0.881 to 0.896), and **dropped it anyway**, because it made those models correlate with the planned Perch members: "unclear if that was a good idea or not". Then the climb. A focal pseudo-label round labelled secondary species in training clips (0.917). Round 2 stalled until tennogh stopped mixing soundscape chunks into labelled clips and **substituted** them instead (probability 0.5, later 0.6). Round 3 swapped in Xeno-canto-pretrained backbones from the 2025 2nd place and broke 0.930. Round 4 changed the loss to **soft AUC + 0.25 BCE**: a differentiable stand-in for ROC-AUC that directly rewards ranking positives above negatives, with a small BCE term for stability (0.938 LB). The ensemble has seven members at near-equal weights: public Perch, a modified public Distilled SED, four of the round models and an EfficientNet-B0 Insecta specialist (50 percent of the Insecta prediction; +0.002 LB, +0.004 with 5x upweighting), "around 87min" in total.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Even 0.8+ CNNs ensembled well with public Perch | Value lies in ensembling potential | Build own pipeline, keep it decorrelated | not stated numerically | Goal: diverse own models |
| 2 | Perch KD: +0.02 but higher correlation | Correlation costs ensemble gains | With vs without KD | 0.881 vs 0.896 best LB | Drop KD |
| 3 | Validation unreliable (LSS AUC vs LB ~0.2 correlation) | not stated | Several holdouts | ~0.2 | LB as main signal |
| 4 | GeM pooling from 2025 solutions | not stated | A/B vs average pooling | GeM "hurt my scores everytime" | Average pooling |
| 5 | Round 2 stalled | Mixing soundscapes into labelled clips is wrong | Substitute instead | 0.922 LB | Substitution, 5 s |
| 6 | Wanted a stronger start | Domain pretraining helps | 2025 XC-pretrained backbones | 0.934 LB | Keep them |
| 7 | Wanted loss diversity | Soft AUC decorrelates from BCE | Soft AUC + 0.25 BCE | 0.938 LB | Keep |
| 8 | Insects weak | A taxon specialist helps | Insecta-only B0 | +0.002, +0.004 upweighted | 50% of Insecta |
| 9 | Overweighting models degraded PB | Equal weights resist LB noise | Weighting schemes | 0.959 LB / 0.960 PB | Near-equal weights |
| 10 | Post-processing | not stated | Public sonotype mirroring, temporal continuity, smoothing variants | Small boost; smoothing failed | Keep the two public steps |

Where tennogh disagreed with the winner: no distillation versus distillation everywhere, five rounds versus two, LB as the signal versus validation as the signal. Both ended above 0.96. What they share is the idea that **the ensemble, not the single model, is the unit you design**: the winner built diversity into nine Perch students, tennogh kept it by refusing Perch in its own models. The writeup credits "the equal-weighted ensemble and the relative lack of LB overfitting strategies".

## 7. Third place: kapenon, sampling as the main lever

kapenon's line is the most honest in the competition: "My own ideas could not beat methods based on publicly shared information." The ensemble is three OpenVINO models: the 2025 2nd place `tf_efficientnetv2_s_in21k` fine-tuned with an attention SED head without pseudo labels (weight 0.4), the same with pseudo labels (0.2, kept low because it shares mel settings and architecture with the first), and a Perch-distilled `seresnext26t_32x4d` with a distillation head and an SED head on 256 mel bins (0.4), built from tuckerarrants' public Distilled SED baseline.

![3rd place: a batch of 20 slots split 14 focal, 2 labelled soundscape, 4 unlabelled; per-site weights 1/sqrt(count); and prior fusion where a species at a 2-window site gets a shrunk prior while a well-sampled site keeps its own rate (illustrative numbers)](/imgs/blogs/kaggle-birdclef-2026-solutions-10.webp)

What he tuned hardest was what the model sees: "**I paid special attention to the sampling strategy.**" Macro AUC, extreme imbalance, the domain gap, soundscape-only species and site bias "all come down to sampling". So batches are 0.95 focal / 0.05 labelled soundscape without pseudo labels, or 0.7 / 0.1 / 0.2 focal / labelled / unlabelled with them; rare species are upsampled; and unlabelled windows are drawn per site with weight 1/sqrt(site_count), so a site with 100 windows contributes 10 units of weight and a site with 4 contributes 2, instead of 100 versus 4. Pseudo labels came from one round only.

Then the outputs are nudged with **priors**: how often each species occurred at this site, at this hour, and at this site and hour together. Each prior is trusted in proportion to how much data it rests on, `w = N/(N+K)` with K of 8, 8 and 4, and fused as `logit(pred) + 0.2 x logit(prior)`. The right panel shows why the shrinkage matters (our illustrative numbers): a site seen in only two windows should not move the prediction as much as one seen in forty. Per-file scaling by the mean of the top 2 scores (power 0.4), rank-aware scaling and an adaptive smoothing step close the chain.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | "ensembling gave a large boost" | Members should differ in features, backbone, recipe | Vary mel, backbone, recipe | Perch KD + FT pair "raised the score the most" | 3 diverse members |
| 2 | Two FT models share mel and architecture | Redundant members add little | Weighting | not stated numerically | w/ PL weight 0.2 |
| 3 | Imbalance, domain gap, site bias | "all come down to sampling" | Batch shares, upsampling, 1/sqrt(site) | not stated numerically | Sampling is the lever |
| 4 | Pseudo labels | not stated | One round from a 3-model ensemble | not stated | Single round |
| 5 | Own ideas vs public | Public knowledge was stronger | Adopt public post-processing and past recipes | Public 0.95087 to private 0.95992 | Final mix of shared ideas |

The contrast with the winner: one pseudo-label round, no native Perch member, public rank 541. The private board, about twice the size, rewarded per-site sampling, exactly what a 34 percent public split is too small to measure.

## 8. Ranks 4 to 10

Before the teams, one picture of a choice they disagreed on: how many seconds of sound to show the model at once.

![Input length by team on a 60-second strip: 5 s for 1st, 2nd, 3rd, 6th and 8th (8th adds a 60 s second stage), 10 s for 7th and 9th, 20 s for 10th and 11th](/imgs/blogs/kaggle-birdclef-2026-solutions-11.webp)

The top three all trained on 5 seconds, and the 1st, 2nd and 6th report longer windows failing. Longer context came back in two other ways: as a second-stage model over all 60 seconds (8th), and as 20-second Perch-style models (10th, 11th).

### 4th: BirdCLEF+ 2026 Team, Perch as the gate

yiheng, shtljw and tonylica gave frozen Perch v2 the biggest single weight (0.40) and used it as a **ranking prototype** in a "rank-gating composite" over two SED models (0.26) and two Perch-distilled SEDs (0.34). The distilled models add a linear layer into Perch's 1,536-d space, learnable GeM frequency pooling and temporal attention, and they were trained on pseudo labels from a 0.938 SED and a 0.934 distilled model (0.934 to 0.942 LB). Their v2s ladder is in the step figure below: dropping spectrum augmentation, dropping mel mixup and upsampling labelled soundscapes 5x (0.910), last year's Xeno-canto pretraining (0.928), a time-of-day prior "generated by claude code" (0.935), and hop 256 with mel power 2.5 (0.938). Inference splits 4 vCPUs (their count; the overview says 2 cores) into two lanes of 2 with a scheduler; one model runs on OpenVINO, Perch on ONNX Runtime. Their own pretraining on 814K recordings of about 7,489 species did not help, and only Perch-based pseudo labels gave "meaningful gains".

### 5th: Jiacheng Ma, the useful bug

Four Perch-distilled CNN SEDs (hgnetv2b0, EfficientNetV2-S at 5 s and at 10 s on 2025 pretraining, EfficientNet-B3 on 384x384 inputs) were blended `0.6 x CNNs + 0.4 x (0.6 x ProtoSSM + 0.4 x Distilled SED)` with two public pipelines. The title's "bug" is a filter augmentation written as `features * 10**(freq_filt/10)` with gains of -6 to +6 dB over 3 to 6 bands: a multiplicative per-band gain applied to the already-decibel spectrogram, which is not what a real filter does, and it gave "0.01+". The writeup splits the gains "Distillation(50%), various data augmentations(30%), model architecture(20%)". Dual-window TTA (normal plus a 2.5 s shift) added 0.005 to 0.008, and applying the same post-processing to every model "actually hurts LB".

![What each step bought for ranks 4, 5 and 8: green steps (distillation, pretraining, pseudo labels) are the biggest in every ladder, blue steps are other tweaks](/imgs/blogs/kaggle-birdclef-2026-solutions-13.webp)

### 6th: Sinan Calisir, one graph to save the clock

ECA-NFNet, EfficientNetV2 (2025 Xeno-canto pretraining) and SwinV2 (resized to 256x256) trained on the 2025 2nd place codebase, with focal BCE, label smoothing 0.05, a square-root class-balanced sampler and SWA of the top 3 checkpoints. Pseudo labels ran as **independent tracks per backbone** (three rounds for NFNet and SwinV2, two for EffNetV2), soft labels kept if any species reached 0.55 and zeroed below 0.05. Without pseudo labels singles sat at 0.900 to 0.915; with them 0.945 to 0.950. The engineering trick: each ensemble is exported as **one OpenVINO graph** that takes the raw waveform, computes the log-mel once and outputs the weighted average, saving 7 to 8 minutes. That time bought more models instead of TTA. The final is an equal rank blend with the public Perch, ProtoSSM and Distilled SED.

![The 90-minute CPU budget: 2nd place's seven members at 23, 25, 17, 6, 6, 9 and 8 minutes solo (94 summed, about 87 in the real run), 6th place saving 7 to 8 minutes by fusing an ensemble into one graph, and a 30 to 45 minute unoptimised Perch pass](/imgs/blogs/kaggle-birdclef-2026-solutions-12.webp)

### 7th: 空飛ぶ宝石, fixing the labels by hand

takanashihumbert's biggest investment was data: about **4k multi-label clips re-labelled by hand into 10-second windows**, three taxonomy name mismatches fixed, and Perch's ID `1595929` remapped from Lysapsus limellum to Pseudis limellum. Three 10 s SED students (`tf_efficientnetv2_s` taught by Perch v2, `mambaout_tiny` and `eca_nfnet_l0` taught by AudioProtoPNet-5-BirdSet-XCL) switch distillation on from epoch 6 or 8 without detaching the backbone, and are averaged as a model soup of epochs 24, 28 and 32. Mixup pairs nocturnal species only with nocturnal species (p 0.8). Mel tuning alone moved a single model from "can hardly break 0.92" to 0.94; singles reached 0.946 to 0.949, and a home-made ProtoSSM added about 0.005. The team dropped the public notebook's site-hour prior and heavy post-processing as overfitting risks, and found 90 minutes "more than enough".

### 8th: kazumax, a second stage over the whole minute

Three 5 s SEDs (`efficientnet_v2_b3`, `regnety_016`, `maxxvitv2_nano_rw_256`) learn online from Perch's embedding with a cosine loss at weight 10.0, with soft cross-entropy plus a small penalty on negative logits above -5. Then a **second stage** reads the first stage's scores for all twelve windows of a file: GRU and LSTM sequence models plus LightGBM and XGBoost residual stackers, with site and hour priors and neighbour logits, and separate branches for sonotypes. The private-score ladder is the cleanest in the competition: baseline 0.92496, + Perch distillation 0.94070, + pseudo labels 0.94875, + stackers 0.95675. Fine-tuning on previous BirdCLEF data, extra pseudo-label rounds and distilling Perch's label outputs (not its embedding) did not help. (The writeup header says public 0.94751; the API says 0.95396, unexplained.)

### 9th: Yannan Chen, public 2nd and the class-interaction module

Yannan Chen trained EfficientNetV2-S (2025 Xeno-canto pretraining) on 10 s inputs split into 2 sub-segments, with an attention head that scores both the clip and the max frame. The novel piece is a zero-initialised **class-interaction** MLP that learns which species co-occur, trained **only on unmixed labelled soundscape rows** (private 0.944 to 0.947 at 5 s, 0.948 to 0.950 at 10 s). External Xeno-canto and iNaturalist data capped at 200 per species added the most (0.955 private), Noisy Student about +0.01 public with private roughly flat. Submissions scored 0.967/0.956 and 0.966/0.956 public/private; a site/hour prior turned net-negative late. The author writes "I missed some good ideas this time", naming Perch distillation in particular, and the CEUR working note is the only top-10 note in the proceedings.

### 10th: coolz, fine-tune Perch itself

Instead of distilling Perch into a CNN, coolz **ported Perch v2's CNN to PyTorch** ("with the help of gpt") and fine-tuned it, with a linear layer from 1,536 to 512 dimensions, RoPE positions and a 4-layer transformer SED head over 20 s inputs (four 5 s contexts). One model family, 5 folds, ONNX via OpenVINO: "Actually single model is good enough". Training reweights labels with more than 500 files down and fewer than 80 up, and repeats labelled soundscapes 2.5x. Post-processing stacks ecological priors: site, hour, site by hour, a day/night correction and an amphibian month prior, then per-taxon smoothing. Non-Perch backbones only reached about 0.94.

## 9. Insects decided the long tail

![Top-five class means by taxon: Aves 0.972 down to Insecta 0.785; 74th place's local Insecta CV 0.5488 near a coin toss; the fixes that helped: Insecta specialist, genus model, sonotype mirroring](/imgs/blogs/kaggle-birdclef-2026-solutions-14.webp)

The overview's per-taxon means for the top five map where points remained: birds 0.972, amphibians 0.924, mammals 0.915, the reptile 0.887, insects **0.785**, with "a substantial advantage for the first-place team in Insecta" credited to its specialist. The 74th place measured Insecta CV of 0.5488 on their own validation. The fixes that moved it were all forms of borrowing: a **taxon specialist** with extra external insect data (1st, 2nd), a **genus model** that shares evidence between related species (1st), and **sonotype mirroring**, which copies a sonotype group's highest score to every member, since the experts themselves could not separate them (2nd, 4th, 8th).

## 10. Every other writeup

![Technique matrix: ranks 1 to 10 against 10 techniques; soundscape pseudo labels 9 of 10, labelled soundscapes in training 8 of 10, native Perch as member 7 of 10, Perch distillation 6 of 10](/imgs/blogs/kaggle-birdclef-2026-solutions-15.webp)

The other 34 writeups group into five families; their parameters are in the table below. Ranks are API private ranks; several titles state a different one.

**Strong own models, no Perch (11, 12, 13, 14, 16).** *11th, Oh Captain! My Captain!* trained small EfficientNets (B0_NS, V2B0, B1 and others) on 480-mel, hop-1001 spectrograms of 20 s audio that yield exactly one prediction per second, with cross-entropy over an extra "nocall" class; an unselected stage-1 ensemble scored 0.959 private, "the 3rd place that got away". *12th, Bobbing Redstart* recovered 369 corrupted files from source, removed 86 duplicates, used a class-wise asymmetric loss with per-taxon gammas and **MixMax consistency** (predictions on a mix must match the max of the parts), and won a best working note award; its post-processing chain took 0.9413 private raw to 0.9558. *13th, riesentots* blended six OpenVINO CNN/SEDs trained on public pseudo labels (hgnet single 0.881 to 0.934) 0.5/0.5 with a public Perch/ProtoSSM notebook. *14th, Dieter* (solo gold) used a 20 s EfficientNetV2-B3 SED student taught by a group-wise blend teacher, a BirdNET-v3-style attention neck branch and a ProtoSSM branch, blended per taxon after histogram matching: "20 s SED context was consistently better". *16th, goonew* pretrained on BirdCLEF 2021 to 2025, weighted hard negatives 3.0 within a file, mixed in simulated background beds with distance and reverb, and climbed from 0.921 to 0.95482 private in seven logged steps.

**Distillation and self-training variants (17, 18, 19, 21, 23, 25, 26, 27).** *17th, BUET_Perceptron* saw a same-family second self-training round hurt 3 of 4 models, so each backbone family was taught by the other ("cross-mutation"), plus a Mamba ProtoSSM over Perch embeddings; SEDs 0.953 private, 0.954 with Perch. *18th, Win or lose?* projected Perch's embedding to 512-d with a fixed random orthogonal matrix and trained an MSE head, smoothed event and texture classes with different kernels, and rank-blended three branches (0.954 / 0.955 public / private for the 4-model run). *19th, Arunodhayan* pretrained EfficientNetV2-S on 9,257 bird and non-bird species from 760,008 clips (+0.016 over bird-only), added an HGUNet-SED and a ProtoSSM branch with SWA (+0.007) and five rule-based gates. *21st, ggkush and anilclaw* ported Perch v2 to PyTorch and fine-tuned it end to end as an SED with ASL loss and a taxonomy auxiliary head; own half about 0.942 private, blended 0.45/0.55 with the best public pipeline to 0.954. *23rd, Natsume* MSE-distilled hgnetv2 and seresnet backbones from Perch on 2025 and 2026 audio with an LSE pooling head; a single hgnetv2_b0 reported 0.955 private. *25th, Tucker Arrants*, author of the public Distilled SED notebook, ran five Noisy Student rounds with a "threepool" head (softmax over mean, max and attention pooling) and a FiLM site/time model; Gaussian smoothing gave 0.005 to 0.008. *26th, The Mythos of Sisyphus* combined ConvNeXtV2, HGNetV2 and NFNet students on 15 s tiles with per-taxon temperatures and texture specialists (+0.001 to 0.002), with weight-only INT8 OpenVINO. *27th, RB, AK, S* (best working note award) used 13 OpenVINO SED checkpoints with Perch embedding MSE and cosine logit KD from a CNN teacher, rank-fused per class with a Perch/ProtoSSM branch, using "nearly the entire 90-minute CPU budget".

**Public Perch/ProtoSSM core plus own sidecars (32, 57, 60, 74, 110, 115, 127, 138, 150).** *32nd, Nakamatsu Bird Lab* hand-reviewed about 1,050 files with Silero VAD and a Tkinter tool (385 excluded, a human-voice class added: +0.004 private) and kept Noisy Student CNNs at 0.40 and 0.10 beside ProtoSSM at 0.50, moving public 963 to private 32. *57th, Alexander Gremyakov* converted the BirdNET+ V3 preview to ONNX and let it lift a class only when ProtoSSM or the SED agreed, "the largest visible jump". *60th, Musa Peker* ran six branches (a BirdSet-XCL EfficientNet-B1, a Noisy Student B0 diversifier) with LB-picked weights that "likely introduced some overfitting". *74th, yukiZ* sped the public Perch notebook from the full 90 minutes to 23, trained a stop-gradient Perch-distilled B0 SED and a pseudo-label regnety_008, and documented Insecta CV at 0.5488 (0.6974 with an SE and FiLM block, no LB gain). *110th, Taimo* blended Perch/ProtoSSM 0.75 with eca_nfnet_l1 0.15 and dm_nfnet_f0 0.10 per class in rank-percentile space; ESC-50 noise cost 0.012. *115th, DTeam* showed taxonomy smoothing in **rank space** is a trap (0.938 private versus 0.944 in probability space). *127th, Mehmet Özer* trained an EfficientNet-B0 SED with Perch MSE distillation over eight pseudo-label rounds and picked the best round per fold; "Perch distillation was the single biggest boost". *138th, payanotty* blended ProtoSSM with B0, ConvNeXt-Tiny and MobileNet SEDs and synthesised pseudo secondary labels by overlaying clips (public 0.955, private 0.944). *150th, Blue Bird of Happiness* used a 0.60/0.40 Perch/SED rank blend and a guarded "high-tail rescue" from the SED.

**Ensemble engineering on public notebooks (129, 168, 177, 272, 273, 1324).** *129th, Kirderf* blended three public Perch models with a power-3 blend (+0.002 over naive). *168th, junicus* added one ONNX NFNet SED fold at weight 0.50 to the public EoS9 ensemble (0.950 to 0.952 public, 0.943 private). *177th, pl* built a Perch temporal branch with four logit-space priors, per-class MLP probes and six-way ProtoSSM TTA, and attributes its public-private gap to LB-tuned post-processing. *272nd, chandrasen pandey* wrote a submission audit gate and accepted an own model only if macro, focus-class and weak-tier AUC all improved. *273rd, Jeki Wan Taufik* kept one anchor at 96.95 percent and bounded every sidecar correction with movement budgets. *1324th, mayakaripel* ran inference only, fusing public distilled SEDs as 0.3 clip + 0.7 frame-max with EMA smoothing (alpha 0.4) over 50 percent overlapping windows.

**Experiments, agents and negative results (96, 1504, 1945, the removed team, and two unranked posts).** *96th, Auto-Claude-Code-Rui* let a custom Claude Code harness run about 30 days autonomously; its log shows a Perch anchor at about 0.90 rank weight and a non-Perch sidecar W swept from 0.10 (0.953) to 0.40 (0.948), and its claim of a "9-hour" CPU budget contradicts the 90-minute rule. *tom99763* (titled 101st, "Got Removed from Competition", reason not stated) ran a Claude Code research loop with five gates, the last a human approval by email; the author's public progress log (0.849 to 0.938 by April 4, self-reported) influenced the 1st, 2nd and 25th places. *1504th, Mikhail Karchevskiy* built a TabPFN-inspired in-context learner over Perch embeddings with a label-attention retrieval head, unfinished by the author's account. *1945th, Z & Teacher G* combined five Perch-feature branches (logistic regression, spatial Mamba, attention, sequence SSM, a ConvNeXtV2-Atto CNN) at about 0.922 public. *whymelabs* (self-reported 289th, private 0.942) published a negative-results map: own focal SED -0.019 against the 0.950 public line, Bird-MAE and AudioMAE probes winning 0/27 classes. *rommelsharma* (self-reported private 0.92041, late) found BatchNorm recalibration on real soundscapes and an ECA-NFNet member with 0.199 correlation worth about +0.011.

| Rank | Front end | Backbone | Head / loss | Augment | Pseudo labels | Inference |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 480 mels, hop 1001, 20 s | EfficientNet B0 to B2, Lite | SED, CE + nocall | not stated | not stated | 6-model ensemble |
| 12 | not stated | EffNetV2 b0/b3/s, own XC pretrain | 2-layer, CASL + MixMax | mixup alpha 0.2 to 2 | online, per fold | 8 models, 2.5 s TTA, priors |
| 13 | 256 or 128 mels | hgnetv2b0, effnetb3, effnetv2s | focal BCE | mel mixup, noise | public labels, 1 round | 6 OpenVINO + Perch 0.5 |
| 14 | 224 mels, 20 s | EffNetV2-B3 (XCL) | SED + attention neck | forced mixup 0.3 to 0.7 | soft, blend teacher | per-taxon blend, histogram match |
| 16 | 224 or 256 mels, 10 s | EffNetV2-S, eca_nfnet_l0 | focal BCE, soft AUC | background bed, reverb | online + soundscape | 3-branch rank blend |
| 17 | 128 mels, 5 to 20 s | ECA-NFNet-L0, EffNetV2-S | BCE + focal | 50/50 PL crop mix | cross-family | 0.60 SED / 0.40 Perch |
| 18 | 256/128/192 mels, 5 s | B0, EffNetV2-S, NFNet-L0 | clip + frame BCE | focal and soundscape mixup | sharpened power 1.6 | OpenVINO, rank average |
| 19 | 256 mels, 5 s | EffNetV2-S (9,257 spp.), HGUNet | FocalBCE | RandomFiltering, PL mixup | 95,336 soft segments | 0.65 SED / 0.35 Proto, ~60 min |
| 21 | Perch frontend, 20 s | Perch v2 fine-tuned | AttBlockV2, ASL | RMS-normalised mixup | per-class 0.95 | OpenVINO ~20 min, 0.45/0.55 |
| 23 | 5 s / 20 s | hgnetv2_b0/b3, seresnet | LSE, MSE KD | mixup, FilterAug | seed ensemble | seed ensemble |
| 25 | not stated | Perch-distilled + FiLM | threepool | PL mixup 25 to 75% | 5 rounds | equal weights, Gaussian |
| 26 | 128 mels, 15 s | ConvNeXtV2, HGNetV2, NFNet | LSE, soft focal | PairMix, SpecAugment | PL1, PL2 | INT8 OpenVINO, z-score blend |
| 27 | not stated | RegNetY, HGNetV2, B0 | clip + frame BCE, KD | not stated | M1 only, vetoed | 13 OpenVINO + Perch |
| 32 | 256 mels, hop 313 | EffNetV2-B3 student | LSE, BCE | soundscape mixup | Noisy Student | ProtoSSM 0.50 + CNNs |
| 57 | Perch embeddings | ProtoSSM, BirdNET+ V3 | softmax CE (own SED) | not stated | not stated | agreement-gated lift |
| 60 | not stated | B1 BirdSet, B0 | not stated | not stated | own 0.952 notebook | rank blend + gates |
| 74 | not stated | B0, regnety_008 | ASL, stop-gradient KD | Brownian noise, mixups | top 300 per class, p ≥ 0.9 | 3x shift TTA |
| 96 | 128 mels | Perch + ProtoSSM, EffNetV2-S | Focal + KD, ASL | Mixup, CutMix | none | Perch-rank blend W 0.10 |
| 110 | 256 mels, 5 s | eca_nfnet_l1, dm_nfnet_f0 | Focal BCE | 3-way cross-source mixup | 3,593 files | ONNX, rank 0.75/0.15/0.10 |
| 115 | Perch embeddings | ProtoSSM, CatBoost | not stated | not stated | 34 files (hurt) | prob-space smoothing |
| 127 | 256 mels, 5 s | B0, ConvNeXt-Tiny teacher | BCE + MSE KD | focal-soundscape mixup | 8 rounds | 60/40 rank blend |
| 129 | Perch embeddings | 3 public Perch models | not stated | not stated | not stated | power-3 blend |
| 138 | 5 s log-mel | B0, ConvNeXt-Tiny, MobileNet | attention pooling | clip overlays | PL mixup | rank average |
| 150 | 256/128 mels | B0, EffNetV2-S, NFNet-L0 | clip + frame | not stated | pseudo-replace | 0.60/0.40 + rescue |
| 168 | not stated | NFNet SED (one fold) | not stated | not stated | not stated | EoS9 + 0.50 add-on |
| 177 | 12 x 5 s | Perch + one SED | MLP probes, ProtoSSM | not stated | none | 6-way TTA, 5 gates |
| 272 | inherited | public families | inherited | inherited | inherited | OOF-gated PCEN sidecars |
| 273 | not stated | anchor + sidecars | not stated | not stated | not stated | 96.95% anchor |
| 1324 | 256 mels, 2.5 s hop | public distilled SED | none (no training) | none | none | 0.3 clip + 0.7 frame, EMA |
| 1504 | Perch embeddings | in-context transformer | label attention | not stated | not stated | not stated |
| 1945 | Perch ONNX | LogReg, Mamba, SSM, ConvNeXtV2 | ProtoCLR aux | waveform mixup | fold-strict teacher | family3 gates |
| removed | not stated | not stated ("2-ckpt") | not stated | not stated | multi-round, Perch weight decays | ONNX FP32 + INT8 |
| 289 (self) | not stated | public Perch + B0 SED | not stated | not stated | own NS: -0.017 | 60/40 public blend |
| unranked | 128 mels, 5 s | B0, EffNetV2-S, ECA-NFNet | SED, BCE | not stated | Noisy Student | 6 ONNX, prob blend |

## 11. What did not work

- **Longer inputs on the top teams' pipelines**: 1st (beyond 5 s), 2nd (20 s framework), 6th (10 and 20 s), 9th (15 and 20 s), 13th (longer segments), 32nd (10 and 20 s). The counterexamples are 10th, 11th and 14th, all of which built around 20 s from the start.
- **Extra pseudo-label rounds**: 8th (multiple rounds), 13th (second iteration), 17th (same-family round hurt 3 of 4), 96th ("iter-2+ regresses"), rommelsharma. The 1st place's own curve peaked at round 2.
- **Pseudo labels without a guard**: 1st ("much worse" until capped), 2nd (PL on the Insecta specialist), 115th (ProtoSSM pseudo-labelling "led to overfitting").
- **Own large-scale pretraining**: 4th (814K recordings), 13th, 96th, 150th. The 2025 2nd place checkpoints beat almost every team's own attempt. 19th is the exception, with +0.016 from adding non-bird species.
- **More external data for target species**: 1st ("consistently worse"), 4th (above 100 per species), 110th (2025 train audio, -0.012).
- **Background-noise augmentation**: 2nd, 13th, 32nd (ESC-50), 110th (-0.012).
- **Site and hour priors, sometimes**: 9th (net negative above about 0.95), 12th (-0.0002 private), 168th, 1945th (public about 0.727). They helped 3rd, 4th, 8th and 10th, and the overview credits eco-temporal priors with an average +0.024 across the top 20.
- **Taxonomy smoothing in rank space**: 115th (0.938 versus 0.944).
- **Tuning to the public LB**: 60th, 177th, 273rd, and the 9th place's own fall from public 2.

## 12. Lessons that transfer

1. **When a strong public model exists, learn from it, then blend it back in by rank.** Six of the top ten distilled Perch's embedding, and seven kept a Perch model as a member. The 1st place did both, and the 2nd place's opposite bet (no distillation, for diversity) is a reminder that the goal is an ensemble that disagrees usefully.
2. **Trusted labels need protection from your own guesses.** The 1st place's 0.5 and 0.75 label sums and its non-overlapping injectors are the most transferable idea of the year: self-training gains came only after the pseudo labels were made weaker than the expert ones.
3. **Sample deliberately.** Batch shares of focal, labelled and unlabelled data, and 1/sqrt(count) site weights, took 3rd place from public 541 to private 3.
4. **Spend CPU minutes like money.** Shared log-mel graphs (6th), OpenVINO export (3rd, 6th, 8th, 10th) and lane schedulers (4th) bought the extra ensemble members that the board rewarded.
5. **The long tail is taxonomic.** Insects at 0.785 were the frontier; specialists, genus models and sonotype mirroring were the tools.

**If you enter a competition like this:**

- Draw ten training clips and ten test windows as spectrograms before you train anything.
- Build validation on the labelled soundscapes, split by site, and check its correlation with the LB early (2nd measured about 0.2 and switched to the LB; 1st built domain-tailored splits that held).
- Start from the best public pretrained model and its embeddings; distil before you self-train.
- Cap pseudo-label weight below real labels, and keep the two on separate samples.
- Time every model on the target CPU on day one, and budget the ensemble in minutes.
- Blend in rank space per class, and give the strongest outside model a fixed share.
- Pick final submissions from validation, not from the public board.

Related posts: [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions), [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions), [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions) and the synthesis [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes). Earlier steps of the same story: [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions), [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions) and [Rainforest Connection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions).

## References

### Competition

- [BirdCLEF+ 2026 competition page](https://www.kaggle.com/competitions/birdclef-2026)
- [Kaggle recap topic 705051](https://www.kaggle.com/competitions/birdclef-2026/discussion/705051)
- [Working notes and best working note awards, topic 702627](https://www.kaggle.com/competitions/birdclef-2026/discussion/702627)
- [Overview of BirdCLEF+ 2026 (CLEF 2026, CEUR-WS Vol-4283)](https://ceur-ws.org/Vol-4283/paper317.pdf)

### Writeups by rank

- [1st Nikita Babych](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)
- [2nd tennogh](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a)
- [3rd kapenon](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution)
- [4th BirdCLEF+ 2026 Team](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution)
- [5th Jiacheng Ma](https://www.kaggle.com/competitions/birdclef-2026/writeups/5th-place-solution-both-are-all-you-need)
- [6th Sinan Calisir](https://www.kaggle.com/competitions/birdclef-2026/writeups/6th-place-solution)
- [7th 空飛ぶ宝石](https://www.kaggle.com/competitions/birdclef-2026/writeups/2026-birdclef-7th-solution)
- [8th kazumax](https://www.kaggle.com/competitions/birdclef-2026/writeups/8th-place-solution)
- [9th Yannan Chen](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution)
- [10th coolz](https://www.kaggle.com/competitions/birdclef-2026/writeups/10th-solution-simple-model-as-always)
- [11th Oh Captain! My Captain!](https://www.kaggle.com/competitions/birdclef-2026/writeups/704258)
- [12th Bobbing Redstart](https://www.kaggle.com/competitions/birdclef-2026/writeups/12th-place-solution-mixmax-regularization)
- [13th riesentots](https://www.kaggle.com/competitions/birdclef-2026/writeups/13th-solution)
- [14th Dieter](https://www.kaggle.com/competitions/birdclef-2026/writeups/14th-place-solo-gold-solution)
- [16th goonew](https://www.kaggle.com/competitions/birdclef-2026/writeups/16th-place-solution)
- [17th BUET_Perceptron](https://www.kaggle.com/competitions/birdclef-2026/writeups/not-just-birds-cross-mutation-distillation-meets)
- [18th Win or lose?](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-18th-place-solution-ensemble-is-all)
- [19th Arunodhayan](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-solution-writeup-19th-place-sel)
- [21st ggkush, anilclaw](https://www.kaggle.com/competitions/birdclef-2026/writeups/22nd-place-solution)
- [23rd Natsume](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-24th-solution)
- [25th Tucker Arrants](https://www.kaggle.com/competitions/birdclef-2026/writeups/26th-place-solution)
- [26th The Mythos of Sisyphus](https://www.kaggle.com/competitions/birdclef-2026/writeups/27th-place-solution)
- [27th RB, AK, S](https://www.kaggle.com/competitions/birdclef-2026/writeups/listen-to-the-pantanal)
- [32nd Nakamatsu Bird Lab](https://www.kaggle.com/competitions/birdclef-2026/writeups/33th-place-solution-including-manually-data-cleani)
- [57th Alexander Gremyakov](https://www.kaggle.com/competitions/birdclef-2026/writeups/57th-place-writeup)
- [60th Musa Peker](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-a-multi-branch-ensemble-solution-6)
- [74th yukiZ](https://www.kaggle.com/competitions/birdclef-2026/writeups/lb-33thpb-80th-sol)
- [96th Auto-Claude-Code-Rui](https://www.kaggle.com/competitions/birdclef-2026/writeups/96th-place-solution-only-claude-code-custom-har)
- [Removed team, tom99763](https://www.kaggle.com/competitions/birdclef-2026/writeups/101-place-pure-claude-code-solution)
- [110th Taimo](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-118th-place-silver-medal-solut)
- [115th DTeam](https://www.kaggle.com/competitions/birdclef-2026/writeups/protossm-sed-blend-and-why-rank-space-taxonomy-smo)
- [127th Mehmet Özer](https://www.kaggle.com/competitions/birdclef-2026/writeups/135th-place-solution-efficientnet-b0-sed-perch)
- [129th Kirderf](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-136th-place-solution-writeup)
- [138th payanotty](https://www.kaggle.com/competitions/birdclef-2026/writeups/137th-solution-protossm-3-sed-models-ensemblep)
- [150th Blue Bird of Happiness](https://www.kaggle.com/competitions/birdclef-2026/writeups/149th-place-solution-private-0-94352)
- [168th junicus](https://www.kaggle.com/competitions/birdclef-2026/writeups/eos9-v68-nfnet-add-on-ai-assisted-birdclef-202)
- [177th pl](https://www.kaggle.com/competitions/birdclef-2026/writeups/robust-multispecies-audio-classification-for-birdc)
- [272nd chandrasen pandey](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-bronze-eos-oof-gating-and-pcen-si)
- [273rd Jeki Wan Taufik](https://www.kaggle.com/competitions/birdclef-2026/writeups/anchor-based-ensemble-with-controlled-sidecar-corr)
- [1324th mayakaripel](https://www.kaggle.com/competitions/birdclef-2026/writeups/efficient-bird-species-detection-using-distilled-s)
- [1504th Mikhail Karchevskiy](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-a-tabpfn-inspired-icl-retrieval)
- [1945th Z & Teacher G](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-1935th-place-solution)
- [Negative-results map, whymelabs, discussion 704405](https://www.kaggle.com/competitions/birdclef-2026/discussion/704405)
- [0.92+ solution approach, rommelsharma, discussion 707874](https://www.kaggle.com/competitions/birdclef-2026/discussion/707874)
- [Claude Code progress log, tom99763, discussion 681146](https://www.kaggle.com/competitions/birdclef-2026/discussion/681146)

### Code

- [1st place inference notebook](https://www.kaggle.com/code/nikitababich/birdclef2026-1st-place-inference)
- [2nd place repository](https://github.com/FlorentinGe/Birdclef2026-2ndplace)
- [3rd place submission kernel](https://www.kaggle.com/code/kapenon/birdclef2026-3rd-place-submission)
- [5th place repository](https://github.com/jak-ma/BirdCLEF2026-5th-solution)
- [9th place repository](https://github.com/yannan90/birdclef-2026-private-9th-public-2nd-solution)
- [10th place repository](https://github.com/610265158/birdclef26)
- [11th place repository](https://github.com/sahmedcodes/birdclef26-weekend-11thplace-3rd)
- [127th place repository](https://github.com/ozermehmett/birdclef-2026-126th)
- [Public Distilled SED notebook (tuckerarrants)](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed)
- [Distilled SED baseline discussion 694479](https://www.kaggle.com/competitions/birdclef-2026/discussion/694479)
- [2025 2nd place pretrained backbones](https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-pretrained-models)

### Papers and other sources

- [Perch 2.0 paper](https://doi.org/10.48550/arXiv.2508.04665)
- [AudioProtoPNet-5-BirdSet-XCL](https://huggingface.co/DBD-research-group/AudioProtoPNet-5-BirdSet-XCL)
- [BirdCLEF 2025 1st place writeup (Multi-Iterative Noisy Student)](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [BirdCLEF 2025 2nd place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab)
- [Class Interaction as Domain Recalibration (9th place working note)](https://ceur-ws.org/Vol-4283/paper330.pdf)
- [Mixup Consistency Regularization (12th place working note)](https://ceur-ws.org/Vol-4283/paper350.pdf)
- [Cross-Mutated Semi-Supervised Learning (17th place working note)](https://ceur-ws.org/Vol-4283/paper340.pdf)
- [Listening to the Pantanal (27th place working note)](https://ceur-ws.org/Vol-4283/paper323.pdf)
- [Perch-Distilled ProtoSSM (115th place working note)](https://ceur-ws.org/Vol-4283/paper334.pdf)
- [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [How Kaggle audio competitions work: from whale calls to soundscapes](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Kaggle BirdCLEF 2021: how the winners learned to hear silence](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [Kaggle BirdCLEF 2022: what to do with a bird that has five recordings](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions)
- [Kaggle Cornell Birdcall Identification: training on clean birds, grading on a noisy forest](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions)
- [Kaggle Rainforest Connection Species Audio Detection: what the winners did with the labels nobody gave them](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
