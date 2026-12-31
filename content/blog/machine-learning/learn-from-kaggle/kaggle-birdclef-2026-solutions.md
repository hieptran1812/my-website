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
readTime: 59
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

### What the released inference code shows

Babych published the full inference source as a Kaggle dataset under CC0 ([1st place source](https://www.kaggle.com/datasets/nikitababich/birdclef-2026-1st-place-src-inference)), a [submission notebook](https://www.kaggle.com/code/nikitababich/birdclef2026-1st-place-inference) and the [checkpoints](https://www.kaggle.com/datasets/nikitababich/birdclef-2026-1st-place-models). Training code is not there: in the writeup's comment thread the author said he hoped to share it in a dedicated repository, and we found none. The code answers several things the prose leaves open.

The ensemble is nine checkpoints averaged with equal weight as probabilities: two regnety (after 2 and 3 pseudo-label iterations), two eca_nfnet_l0 (one distilled from Perch, one from AudioProtoPNet), two EfficientNetV2-S (1 and 2 iterations), the B3 amphibian and insect specialist (40 epochs against 8 for most others), an MLP-head model (15 epochs) and the genus model (10 epochs), whose log prints "234 species -> 161 genera". Each class is averaged only over the models that cover it, so the specialist and genus heads never dilute classes they were not trained on. Native Perch maps 203 of the 234 classes.

The final fusion is short enough to read in full. This excerpt is from `src/inference/postprocessing.py` (CC0):

```python
rank_sed = rank_transform(sed_arr)      # per class, over all rows
rank_perch = rank_transform(perch_arr)

if e["prob_blend"]:
    sed_base, perch_base = sed_arr, perch_arr
else:
    sed_base, perch_base = rank_sed, rank_perch

w = e["weight"]                          # 0.2
final = rank_sed.copy()
final[:, mapped_mask] = (
    (1.0 - w) * sed_base[:, mapped_mask] + w * perch_base[:, mapped_mask]
)
```

Line by line: both streams are turned into ranks within each class column, so a model that outputs small probabilities loses nothing. `final` starts as the CNN ranks. Only the columns Perch knows are then overwritten with the 0.8/0.2 mix. So the "Perch at 20 percent" headline applies to 203 classes, and the other 31 are pure CNN rank. Each stream gets its own post-processing before ranking.

Other published settings: the site prior is a logit shift, $\lambda\,(\text{logit}(p_{site}) - \text{logit}(p_{global}))$ with $\lambda = 0.5$ and shrinkage 8, applied to 75 active classes (33 event, 42 texture). Test-time augmentation is a small frame shift, $0.5$ times the centre window maximum plus $0.25$ for each of the windows shifted by two frames; the 2.5 s shift TTA exists in the code but is switched off. Backbones run in OpenVINO and heads in PyTorch. In the notebook's three-file smoke run, loading the nine models took 198 s and the CNN ensemble about 9.5 s per file; the hidden-test runtime is not stated.

Two places where code and writeup disagree are worth knowing if you copy the recipe. The writeup says the mel spectrogram uses "power 1", but the shared front end calls `T.MelSpectrogram` without a `power` argument, and torchaudio's default is 2.0. The writeup says each slice is normalised by its absolute maximum, but on the CNN path the mel is computed over the whole 60 s file, normalised per file and then sliced; only the Perch path normalises each 5 s segment. The code is what produced the score, so follow the code. The Site 22 masking step does not appear in the inference source, so we cannot check it.

**Assessment:** the released code confirms that the gain is in the training recipe, not in inference tricks: equal weights, a modest site prior, a two-frame TTA and one rank blend. Distillation is the floor (0.935+), and the published curve gives self-training about +0.015 (0.935 to 0.950) on one two-seed backbone, so those two carry nearly everything we can measure. Genus and Site 22 masking are worth 0.001 to 0.002 each, which is at or below the seed noise of ±0.003 public that the 9th place measured, so treat them as plausible rather than proven. The advantage over rank 2 (0.00561 private) is not isolated by any published ablation. The overview's only lead is that the winner was far ahead on Insecta, which it attributes to the specialist. The recipe transfers well to real work (distil from a strong foundation model, cap your own pseudo labels below trusted labels, blend the teacher back by rank); the exact sums of 0.5 and 0.75 are tuned to this data.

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

### The ablation and the code

tennogh published the training repository under the MIT licence ([2nd place code](https://github.com/FlorentinGe/Birdclef2026-2ndplace)). The stage ladder, best single checkpoint with no TTA or post-processing:

| Stage | Public | Private |
| --- | --- | --- |
| Competition data only | 0.881 | 0.869 |
| With Perch distillation (later discarded) | 0.896 | 0.891 |
| Focal pseudo-label round | 0.917 | 0.91 |
| Soundscape pseudo labels, round 1 | 0.919 | 0.926 |
| Round 2 | 0.922 | 0.929 |
| Round 3 | 0.934 | 0.933 |
| Round 4 | 0.938 | 0.935 |
| Round 5 | 0.933 | 0.932 |

Read it as three jumps with small steps in between: focal pseudo labels (+0.036 public over the competition-data model, which is the fair base since distillation was dropped), the first soundscape round (private 0.91 to 0.926) and round 3, where the pretrained backbones arrived (public 0.922 to 0.934). Round 5 went down, which matches the winner's curve turning over after its second round. The single model tops out near 0.935 private while the seven-member ensemble reached 0.960, so about 0.025 came from combining unlike members.

The solo run times, from the same writeup: public Perch 23 min (0.936 / 0.930 public / private), distilled SED 25 min (0.929 / 0.938), round 1 NFNet 17 min, two V2-S rounds 6 min each, round 5 NFNet 9 min and the Insecta B0 8 min. Three models that share a mel spec run in one loop, which is why the solo times add to 94 minutes while the real submission took about 87. Compute cost about 200 dollars of remote GPU plus two months of a Claude subscription.

The most interesting file is the loss. This is the soft AUC used for the CNNs, from `birdclef/train.py` (MIT), lightly trimmed:

```python
preds      = torch.sigmoid(logits)
pos_mask   = targets > 0.5
neg_mask   = targets < 0.5
pos_preds  = preds[pos_mask]
neg_preds  = preds[neg_mask]
pos_weights = targets[pos_mask] - 0.5
neg_weights = 0.5 - targets[neg_mask]
diff        = pos_preds.unsqueeze(1) - neg_preds.unsqueeze(0)
loss_matrix = F.softplus(-diff * self.margin)
weighted    = loss_matrix * pos_weights.unsqueeze(1) * neg_weights.unsqueeze(0)
auc_loss    = weighted.mean()
```

`pos_preds` and `neg_preds` are flat lists over the whole batch **and every class**, so `diff` compares, say, a frog positive with a bird negative. The metric only ever compares rows within one class. The two weights make an uncertain soft label (close to 0.5) count almost nothing. `softplus` turns "positive should score higher than negative" into a smooth penalty, and the 0.25 BCE term added afterwards anchors the probability scale.

![Two classes each ordered correctly, so per-class AUC is 1.0, while pooling all positives against all negatives finds one inverted pair and reports 0.75](/imgs/blogs/kaggle-birdclef-2026-solutions-16.webp)

In the picture each class is perfectly ordered, so the competition metric is 1.0, yet the pooled loss still sees one wrong pair out of four and keeps pushing. That is not necessarily bad: it forces classes onto a shared scale, which may help when probabilities are later averaged. The repository also contains a second, different soft AUC in the distilled SED trainer (a squared hinge computed per class), which the writeup does not mention.

Two other details differ from the prose. "Mostly equal weights" is in code a percentile-rank blend with per-taxon weights (0.25 or 0.20 per member, lower on Insecta, where the specialist gets 1.25 and zero elsewhere). And what the writeup calls temporal continuity is a gate: if the smoothed Perch context rank is above 0.88 and the Perch rank above 0.75, 0.15 of the larger of the two is blended in. Sonotype mirroring max-pools four named groups.

**Assessment:** the transferable choice is to measure a new member by what it adds to the ensemble, not by its solo score; dropping distillation cost 0.015 per model and tennogh could not say afterwards whether it paid, because no with-and-without ensemble number exists. The soft AUC change is +0.004 public on one run, inside the noise band, so its value is mainly diversity. The LB-as-validation choice was risky (public rank 12) but survived because equal weights leave little to overfit.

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

### What the submission script adds

There is no training repository and no comment thread, but the [3rd place submission kernel](https://www.kaggle.com/code/kapenon/birdclef2026-3rd-place-submission) is complete inference code. It runs 12 OpenVINO fold models (5 Perch-distilled, 5 without pseudo labels, 2 with), averaged as probabilities inside each family, then 0.4 / 0.4 / 0.2 across families. The no-pseudo-label family also gets an 11-window half-shift TTA with weights 0.4 for the window and 0.3 per neighbour. A debug run took 44 s for 5 files, about 8.8 s per file.

The prior is more careful than the writeup's formula suggests. This is from `prior_logit_for_basename` (public Kaggle notebook; we assume the default Apache 2.0 licence):

```python
p = g.astype(np.float32).copy()                 # global rate
if hh >= 0 and hh in HOUR2I:
    w = HOUR_N[i] / (HOUR_N[i] + PRIOR_K_HOUR)  # K = 8
    p = w * HOUR_P[i] + (1.0 - w) * p
if site in SITE2I:
    w = SITE_N[i] / (SITE_N[i] + PRIOR_K_SITE)  # K = 8
    p = w * SITE_P[i] + (1.0 - w) * p
if hh >= 0 and (site, hh) in SH2I:
    w = SH_N[i] / (SH_N[i] + PRIOR_K_SH)        # K = 4
    p = w * SH_P[i] + (1.0 - w) * p
```

(The index lookups `i = ...` are trimmed.) The shrinkage is a **cascade**: the hour estimate pulls away from the global rate, the site estimate pulls away from that result, and the site-by-hour cell pulls away from that. A level with no data leaves the coarser estimate untouched. The table behind it has 739 labelled rows over 9 sites, 13 hours and 25 site-hour cells, so most cells are tiny and the back-off matters.

![Prior shrinkage as three steps on one probability axis: global 0.02, then hour 0.080, site 0.165 and site by hour 0.443, each step sized by how many rows support it (illustrative numbers)](/imgs/blogs/kaggle-birdclef-2026-solutions-20.webp)

The same vector is added to all 12 windows of a file as `logit(pred) + 0.2 * logit(prior)`. Because it includes the base rate and is not a difference from global (the 1st place uses a difference), it shifts classes against each other, which a per-class ranking metric mostly ignores within a column. A press release from the author's employer, Rist, quotes him as saying he focused on model diversity and used AI tools as assistants ([release](https://prtimes.jp/main/html/rd/p/000000127.000023649.html), which we read through a mirror).

**Assessment:** there is no ablation anywhere, so "sampling is the main lever" is the author's judgement, not a measured result, and the jump from public 541 to private 3 cannot be assigned to any one part. What is solid is the construction: hierarchical shrinkage is a standard, cheap and transferable way to use location and time metadata without trusting a two-row cell. The overview's cross-team average of +0.024 for eco-temporal priors supports the idea, while the 9th and 12th places measured zero or negative effects on already-strong ensembles.

## 8. Ranks 4 to 10

Before the teams, one picture of a choice they disagreed on: how many seconds of sound to show the model at once.

![Input length by team on a 60-second strip: 5 s for 1st, 2nd, 3rd, 6th and 8th (8th adds a 60 s second stage), 10 s for 7th and 9th, 20 s for 10th and 11th](/imgs/blogs/kaggle-birdclef-2026-solutions-11.webp)

The top three all trained on 5 seconds, and the 1st, 2nd and 6th report longer windows failing. Longer context came back in two other ways: as a second-stage model over all 60 seconds (8th), and as 20-second Perch-style models (10th, 11th).

### 4th: BirdCLEF+ 2026 Team, Perch as the gate

yiheng, shtljw and tonylica gave a Perch branch the biggest single weight (0.40) and used it as a **ranking prototype** in a "rank-gating composite" over two SED models (0.26) and two Perch-distilled SEDs (0.34). The distilled models add a linear layer into Perch's 1,536-d space, learnable GeM frequency pooling and temporal attention, and they were trained on pseudo labels from a 0.938 SED and a 0.934 distilled model (0.934 to 0.942 LB). Their v2s ladder is in the step figure below: dropping spectrum augmentation, dropping mel mixup and upsampling labelled soundscapes 5x (0.910), last year's Xeno-canto pretraining (0.928), a time-of-day prior "generated by claude code" (0.935), and hop 256 with mel power 2.5 (0.938). Inference splits 4 vCPUs (their count; the overview says 2 cores) into two lanes of 2 with a scheduler; one model runs on OpenVINO, Perch on ONNX Runtime. Their own pretraining on 814K recordings of about 7,489 species did not help, and only Perch-based pseudo labels gave "meaningful gains".

The team's ablations, single model at about 20 minutes each:

| EfficientNetV2-S SED | LB | Perch-distilled SED | LB |
| --- | --- | --- | --- |
| Baseline | 0.897 | Baseline (EffNetV2-B3) | 0.914 |
| No spectrum augmentation or mel mixup, labelled soundscapes upsampled | 0.910 | Last year's EffNetV2-S pretraining | 0.934 |
| Last year's Xeno-canto pretraining | 0.928 | Pseudo labels from two teachers | 0.942 |
| Time-of-day prior | 0.935 | SE-ResNeXt26 variant | 0.942 |
| Hop 256, mel power 2.5 | 0.938 | | |

A teammate, Tony Li, posted the [full inference notebook](https://www.kaggle.com/code/tonylica/bird-blend-lb0-963-final-so-long) in the comments, and it changes one reading of the writeup. The 0.40 "Perch" member is not frozen Perch v2: it is the public Perch plus ProtoSSM pipeline, which **trains inside the submission** (per-class MLP probes, a state-space sequence model and a residual model on Perch embeddings). In the thread the team also corrected the solo score of plain Perch from 0.949 to about 0.928, and said they trained on all the data with a validation split that was "meaningless", using the public leaderboard as CV.

"Rank-gating" turns out to be a weighted rank blend followed by three small nudges. From `blend_public_rank_gates` (public notebook, assumed Apache 2.0), trimmed:

```python
fake_only = (p_proto > 0.50) & (p_sed < 0.05)
pred = np.where(fake_only, 0.92 * pred + 0.08 * rank_proto, pred)

proto_cont = ((rank_ctx > 0.88) & (rank_proto > 0.75)
              & (p_sed < 0.12) & (~fake_only))
pred = np.where(proto_cont,
                0.85 * pred + 0.15 * np.maximum(rank_proto, rank_ctx), pred)

sed_only = ((rank_sed > 0.95) & (rank_proto < 0.80)
            & (~fake_only) & (~proto_cont))   # then a 0.12 nudge toward SED
```

(The source writes `(1.0 - 0.08)` and `(1.0 - 0.15)`.) The first gate keeps a call that Perch hears and the CNNs miss entirely; the second does the same when Perch is confident across neighbouring windows; the third protects a sharp CNN detection that Perch ignores. The notebook also keeps about 25 named blend presets, which is direct evidence that the weights were tuned on the public board.

![One species-window: Perch branch 0.60 and SED 0.02 trigger the first gate, nudging the blended rank from 0.55 to 0.578, with the three gates drawn beside it](/imgs/blogs/kaggle-birdclef-2026-solutions-19.webp)

Run time in a 20-file dry run: the four lanes of models finished in 5.55 minutes, and the gates fired on 918 cells (Perch only), 5,344 (continuity) and 1,247 (SED only). No leaderboard number isolates any gate.

**Assessment:** the measured gains are the ordinary ones (pretraining +0.018 to +0.020, pseudo labels +0.008). The gates move a cell by a few percent of rank and are unvalidated, so do not copy them expecting a gain. The lane scheduler is the reusable engineering idea. The team finished 3rd public and 4th private, so the public-board tuning did not hurt much here.

### 5th: Jiacheng Ma, the useful bug

Four Perch-distilled CNN SEDs (hgnetv2b0, EfficientNetV2-S at 5 s and at 10 s on 2025 pretraining, EfficientNet-B3 on 384x384 inputs) were blended `0.6 x CNNs + 0.4 x (0.6 x ProtoSSM + 0.4 x Distilled SED)` with two public pipelines. The title's "bug" is a filter augmentation written as `features * 10**(freq_filt/10)` with gains of -6 to +6 dB over 3 to 6 bands: a multiplicative per-band gain applied to the already-decibel spectrogram, which is not what a real filter does, and it gave "0.01+". The writeup splits the gains "Distillation(50%), various data augmentations(30%), model architecture(20%)". Dual-window TTA (normal plus a 2.5 s shift) added 0.005 to 0.008, and applying the same post-processing to every model "actually hurts LB".

![What each step bought for ranks 4, 5 and 8: green steps (distillation, pretraining, pseudo labels) are the biggest in every ladder, blue steps are other tweaks](/imgs/blogs/kaggle-birdclef-2026-solutions-13.webp)

Jiacheng Ma, a third-year undergraduate, published an MIT repository with a slide deck ([5th place code](https://github.com/jak-ma/BirdCLEF2026-5th-solution)). The ablation for the best single model, public scores as ranges:

| Step | Public |
| --- | --- |
| Baseline | 0.880 to 0.895 |
| + data augmentation | 0.895 to 0.905 |
| + Perch distillation | 0.905 to 0.915 |
| + pretrained weights | 0.915 to 0.925 |
| + self-distillation | 0.925 to 0.928 |
| + one pseudo-label round | 0.928 to 0.935 |
| + TTA | 0.005 to 0.008 more |
| + post-processing | 0.005 to 0.01 more |

The bug itself, from `birdclef/augmentations.py` and `transforms.py` (MIT), trimmed:

```python
for i in range(n_bands):                      # piecewise-linear dB curve
    l, r = int(bndry[i]), int(bndry[i + 1])
    for j in range(B):
        freq_filt[j, l:r, :] = torch.linspace(
            factors[j, i], factors[j, i + 1], r - l).unsqueeze(-1)
return features * (10 ** (freq_filt / 10))    # multiplies decibels

# caller
lms = self.db(self.mel(wave))                 # already in dB
lms = filt_aug(lms, self.filt_aug_db_range, ...)
lms = torch.clamp((lms + self.top_db) / self.top_db, 0.0, 1.0)
```

A real filter would **add** the gain in dB. Here the gain is converted to a power ratio between 0.25 and 3.98 and multiplied into values that are mostly negative. A ratio above 1 therefore makes a band quieter, often flooring it to zero, and a ratio below 1 makes it louder.

![A pixel at minus 40 dB maps to 0.50 untouched, 0.575 with a real 6 dB boost, 0.00 with the bug at plus 6 and 0.87 with the bug at minus 6](/imgs/blogs/kaggle-birdclef-2026-solutions-17.webp)

So the accidental augmentation is a violent, per-band contrast change that can erase a band entirely, closer to frequency masking plus random gamma than to a microphone's response. It runs on the whole training batch with no probability gate. The author says removing it lowered the score by more than 0.01, and that it went unnoticed until after the deadline. Other code details: MixUp is described as audio-level but mixes the normalised spectrograms, and the self-distillation targets are `p * (p > 0.4) + p ** 2` clipped at 1, which counts confident values twice.

**Assessment:** a 0.01 effect is large next to most items on this page, but it was measured after the fact on one model and no one has repeated it. The useful lesson is narrower than "keep your bugs": aggressive band-wise distortion seems to help a student survive the move to new microphones. Test it on your own data before believing it. The same author's finding that shared post-processing across all models "actually hurts LB" is a good warning against applying one chain to unlike members.

### 6th: Sinan Calisir, one graph to save the clock

ECA-NFNet, EfficientNetV2 (2025 Xeno-canto pretraining) and SwinV2 (resized to 256x256) trained on the 2025 2nd place codebase, with focal BCE, label smoothing 0.05, a square-root class-balanced sampler and SWA of the top 3 checkpoints. Pseudo labels ran as **independent tracks per backbone** (three rounds for NFNet and SwinV2, two for EffNetV2), soft labels kept if any species reached 0.55 and zeroed below 0.05. Without pseudo labels singles sat at 0.900 to 0.915; with them 0.945 to 0.950. The engineering trick: each ensemble is exported as **one OpenVINO graph** that takes the raw waveform, computes the log-mel once and outputs the weighted average, saving 7 to 8 minutes. That time bought more models instead of TTA. The final is an equal rank blend with the public Perch, ProtoSSM and Distilled SED.

![The 90-minute CPU budget: 2nd place's seven members at 23, 25, 17, 6, 6, 9 and 8 minutes solo (94 summed, about 87 in the real run), 6th place saving 7 to 8 minutes by fusing an ensemble into one graph, and a 30 to 45 minute unoptimised Perch pass](/imgs/blogs/kaggle-birdclef-2026-solutions-12.webp)

No team code was published (we found none on the author's GitHub or Hugging Face), so the writeup is the whole record. The numbers that make it reproducible: 5 s at 32 kHz, 128 mels, waveform mixup 0.5, random filtering down to -20 dB, batch 64 (SwinV2 32), RAdam at 1e-3 for the CNNs, AdamW at 5e-4 in bf16 for SwinV2, 30 to 50 epochs, and validation on labelled soundscapes stratified by site. The pseudo-label threshold was checked, not guessed: on held-out Site 22 the author looked for the lowest threshold with precision at least 0.8 and set 0.55 slightly below it. The 5-fold pairs took about 40 to 45 minutes each and scored 0.954 private before the Perch blend took the total to 0.95762. Also reported as failures: top-k and file-level scaling, five other backbones, hard labels and an own Perch pipeline after two to three weeks.

**Assessment:** the single-graph export is the most copyable engineering here, since computing one mel spectrogram for many models is free accuracy under a time limit. The threshold check is the only precision-based pseudo-label calibration we found in the top ten, and it is worth taking. The jump from about 0.91 to 0.95 with pseudo labels is large and consistent with the other ladders.

### 7th: 空飛ぶ宝石, fixing the labels by hand

takanashihumbert's biggest investment was data: about **4k multi-label clips re-labelled by hand into 10-second windows**, three taxonomy name mismatches fixed, and Perch's ID `1595929` remapped from Lysapsus limellum to Pseudis limellum. Three 10 s SED students (`tf_efficientnetv2_s` taught by Perch v2, `mambaout_tiny` and `eca_nfnet_l0` taught by AudioProtoPNet-5-BirdSet-XCL) switch distillation on from epoch 6 or 8 without detaching the backbone, and are averaged as a model soup of epochs 24, 28 and 32. Mixup pairs nocturnal species only with nocturnal species (p 0.8). Mel tuning alone moved a single model from "can hardly break 0.92" to 0.94; singles reached 0.946 to 0.949, and a home-made ProtoSSM added about 0.005. The team dropped the public notebook's site-hour prior and heavy post-processing as overfitting risks, and found 90 minutes "more than enough".

![Recording XC128801 with one whole-file label list, then cut into windows at 17 to 27 s and 65 to 75 s that each carry a different species set](/imgs/blogs/kaggle-birdclef-2026-solutions-22.webp)

The hand work is concrete. Audacity spectrograms were used to split recordings like XC128801 into windows with different species sets, secondary labels that could not be confirmed were cut, and several outright errors were found, for example a weeping frog recording labelled as a roadside hawk. The three name mismatches are synonym differences between the official list and Xeno-canto. Front end: n_fft 1024 or 2048, hop 320, 10 s inputs with the 1,000 frames resized to 128 by 512; about 30 epochs at 1e-3, one pseudo-label round, and the teacher sees a random 5 s of each 10 s crop. No code or repository was found.

**Assessment:** the author says the relabelling "may not help modelling that much", and no ablation isolates it, so we cannot credit it with the 7th place. It is the honest reverse of the usual story: clean labels matter in principle, but here the bottleneck was the soundscape domain. The cheaper parts (synonym fixes, mapping the Perch ID) are worth doing in any project that joins two taxonomies.

### 8th: kazumax, a second stage over the whole minute

Three 5 s SEDs (`efficientnet_v2_b3`, `regnety_016`, `maxxvitv2_nano_rw_256`) learn online from Perch's embedding with a cosine loss at weight 10.0, with soft cross-entropy plus a small penalty on negative logits above -5. Then a **second stage** reads the first stage's scores for all twelve windows of a file: GRU and LSTM sequence models plus LightGBM and XGBoost residual stackers, with site and hour priors and neighbour logits, and separate branches for sonotypes. The private-score ladder is the cleanest in the competition: baseline 0.92496, + Perch distillation 0.94070, + pseudo labels 0.94875, + stackers 0.95675. Fine-tuning on previous BirdCLEF data, extra pseudo-label rounds and distilling Perch's label outputs (not its embedding) did not help. (The writeup header says public 0.94751; the API says 0.95396, unexplained.)

The full ladder, as published:

| Stage | Public | Private |
| --- | --- | --- |
| Baseline | 0.90870 | 0.92496 |
| + Perch distillation | 0.91565 | 0.94070 |
| + pseudo labels | 0.93608 | 0.94875 |
| + stackers | 0.94751 | 0.95675 |

The private gains are +0.0157, +0.0081 and +0.0080, so a second-stage model was worth as much as pseudo labelling. The [inference notebook](https://www.kaggle.com/code/kazumax0720/notebook065e4f6688) shows the form. We paraphrase because it carries no licence header: a residual stacker outputs a correction `delta`, optionally bounded with `tanh`, and the final logit is `base_logit + correction_weight * delta`, with the output layer initialised to zero so training starts from the first-stage prediction. Each branch (GRU, LSTM, LightGBM, XGBoost) has a per-class mask and weight, and wherever some branch covers a class, their weighted mean in probability space replaces the first-stage value. The notebook also shows nine SED files (3 architectures by 3 folds) averaged in logit space, window scores taken as the maximum over frame outputs even though the frame loss weight was zero, and each waveform peak-normalised to 0.1, none of which the writeup mentions.

**Assessment:** a stacker over the whole minute is the most transferable alternative to longer inputs: the first-stage models keep their 5 s focus, and context is added afterwards on cheap score sequences. The risk is leakage, because the stacker learns from labelled soundscapes and pseudo labels of the same sites. The private gain says it held up; the public rank of 73 against private 8 says the public split could not see it.

### 9th: Yannan Chen, public 2nd and the class-interaction module

Yannan Chen trained EfficientNetV2-S (2025 Xeno-canto pretraining) on 10 s inputs split into 2 sub-segments, with an attention head that scores both the clip and the max frame. The novel piece is a zero-initialised **class-interaction** MLP that learns which species co-occur, trained **only on unmixed labelled soundscape rows** (private 0.944 to 0.947 at 5 s, 0.948 to 0.950 at 10 s). External Xeno-canto and iNaturalist data capped at 200 per species added the most (0.955 private), Noisy Student about +0.01 public with private roughly flat. Submissions scored 0.967/0.956 and 0.966/0.956 public/private; a site/hour prior turned net-negative late. The author writes "I missed some good ideas this time", naming Perch distillation in particular, and the CEUR working note is the only top-10 note in the proceedings.

Yannan Chen published an MIT repository ([9th place code](https://github.com/yannan90/birdclef-2026-private-9th-public-2nd-solution)) and a working note with the only multi-seed ablation in the top ten ([Chen, CLEF 2026](https://ceur-ws.org/Vol-4283/paper330.pdf)):

| Config | Input | Class interaction | Public | Private | Local (seeds) |
| --- | --- | --- | --- | --- | --- |
| A | 5 s | no | 0.939 | 0.944 | 0.937 ± 0.004 (3) |
| B | 5 s | yes | 0.939 | 0.947 | 0.937 ± 0.007 (3) |
| C | 10 s | no | 0.946 | 0.948 | 0.934 ± 0.002 (3) |
| D | 10 s | yes | 0.952 | 0.949 | 0.933 ± 0.010 (3) |
| E (+ external) | 10 s | yes | 0.957 | 0.955 | 0.979 (1) |

The note measures seed noise at about ±0.003 public and ±0.0015 private, and local validation correlated with public scores at r = -0.09.

![Private scores of the five configurations as dots with a plus or minus 0.0015 seed-noise band; the external-data step is the largest jump](/imgs/blogs/kaggle-birdclef-2026-solutions-18.webp)

| Distillation chain | Public | Private |
| --- | --- | --- |
| N0 (config D) | 0.952 | 0.949 |
| N1 | 0.953 | 0.953 |
| N2 | 0.961 | 0.952 |
| N3 | 0.962 | 0.953 |
| N5 | 0.962 | 0.951 |

Noisy Student iterations bought public score and then stalled on private. The module itself is a few lines (`train_folds.py`, MIT, trimmed):

```python
g = logits.mean(dim=1, keepdim=True).expand(-1, self.n_segments, -1)
mlp_in = torch.cat([logits, g], dim=-1)   # own 234 logits + window mean
return self.class_interaction(mlp_in)     # added back as a residual
```

Each 5 s segment sees its own 234 logits and the mean over the two segments, a small MLP (hidden 128, last layer zero) proposes a correction, and only unmixed labelled-soundscape rows pass through it in training. The catch, visible in the code: inference reads the frame-max head, which **bypasses** this residual. So whatever effect the module has comes through gradients into the shared features, and the author wrote in the comments that he was not sure it works, because results were unstable across seeds. Submissions also differ slightly between sources (the note gives 0.949 private for D, the writeup 0.950).

**Assessment:** the external data (capped at 200 per species, private +0.006) is the clearest step above the noise band, followed by 10 s inputs without the module (A to C, +0.004). Class interaction is +0.001 to +0.003 private, at the edge of it, with an inference path that skips the module: a promising hypothesis, not a result. The method of reporting seed spread is the most valuable thing to copy, and it should make you doubt many third-decimal claims elsewhere in this post. Note also that the raw blend of D and E (0.958 private in the writeup) beat both submitted files (0.956).

### 10th: coolz, fine-tune Perch itself

Instead of distilling Perch into a CNN, coolz **ported Perch v2's CNN to PyTorch** ("with the help of gpt") and fine-tuned it, with a linear layer from 1,536 to 512 dimensions, RoPE positions and a 4-layer transformer SED head over 20 s inputs (four 5 s contexts). One model family, 5 folds, ONNX via OpenVINO: "Actually single model is good enough". Training reweights labels with more than 500 files down and fewer than 80 up, and repeats labelled soundscapes 2.5x. Post-processing stacks ecological priors: site, hour, site by hour, a day/night correction and an amphibian month prior, then per-taxon smoothing. Non-Perch backbones only reached about 0.94.

![A 20 second clip is encoded as tokens, attention spans all 20 seconds, then the tokens are cut into four 5 second chunks each scored separately; three clips cover a minute](/imgs/blogs/kaggle-birdclef-2026-solutions-21.webp)

The [10th place code](https://github.com/610265158/birdclef26) has no licence file, so we paraphrase it. The order of operations is the point: the Perch tokens pass through the four transformer blocks while the whole 20 s is still one sequence, the SED head computes attention and max logits, and only then is the time axis cut into four chunks that are pooled into four 5 s predictions. Each window therefore knows what its neighbours sounded like. Training: 5 folds, about 10 epochs, cosine schedule at 2.5e-4, weight decay 0.05, batch 32, gain of ±4 dB and time or frequency masks, mixup on every batch. The writeup reports the base model without pseudo labels at 0.951 public and calls the pseudo-label benefit "unclear". The repository disagrees with the writeup in places (256 mel features against 128, different sampler settings), and the post-processing priors are not in it, so the published code alone does not reproduce the submission.

**Assessment:** the simplest pipeline in the top ten (one family, five folds) reached private 0.95627, which says that a fine-tuned foundation model plus 20 s context is a strong baseline for anyone who can port the weights. Its weakness is diversity: with one family there is little left to blend.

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

## What the working notes measured

The organisers' [overview](https://ceur-ws.org/Vol-4283/paper317.pdf) has no cross-team ablation table, but several teams wrote working notes with real ones. Only the 9th place note above is from the top ten.

**12th place, loss and consistency** ([Masquelier](https://ceur-ws.org/Vol-4283/paper350.pdf), 5 folds):

| Loss | Consistency term | Soundscape AUC | Public | Private |
| --- | --- | --- | --- | --- |
| BCE | no | 0.900 ± 0.041 | 0.926 | 0.931 |
| BCE | yes | 0.894 ± 0.033 | 0.924 | 0.932 |
| Asymmetric | no | 0.898 ± 0.036 | 0.925 | 0.931 |
| Asymmetric | yes | 0.918 ± 0.024 | 0.938 | 0.940 |

Neither change works alone; together they add about 0.009 to 0.012. The same note's inference chain went 0.941 (ensemble) to 0.952 (sliding window), 0.956 (smoothing) and 0.956 (priors, no gain), on private.

**17th place, self-training stages** ([Farazi and Reza](https://ceur-ws.org/Vol-4283/paper340.pdf)): supervised 0.920 private, pseudo-label concatenation 0.939, Noisy Student 0.943, cross-family distillation 0.945, SED ensemble 0.953, full pipeline 0.954. Their other table shows same-family self-training making all four backbones worse, for example RegNetY from 0.938 to 0.929 private.

**27th place, pseudo-label and distillation variants** ([Banthia and others](https://ceur-ws.org/Vol-4283/paper323.pdf), with [code](https://github.com/rashmibanthia/birdclef_2026)): no pseudo labels 0.945 private, positive-only 0.948, dense Perch pseudo labels 0.927, Perch logit distillation 0.943, dual teacher 0.936.

**115th place, what moved private score** ([Deng and Deng](https://ceur-ws.org/Vol-4283/paper334.pdf)): top-1 file scaling +0.011, SED ensemble +0.010, ResidualSSM, taxonomy smoothing and mixup about +0.004 to +0.005, date features -0.005, and manual labels, distillation, temperature and rank space each below 0.001.

Two more notes show how weak validation was. The [13th place](https://ceur-ws.org/Vol-4283/paper349.pdf) found that the correlation between focal-clip validation and the public board fell from 0.68 over 67 submissions to 0.09 among those above 0.92, and to -0.09 above 0.925. The [18th place](https://ceur-ws.org/Vol-4283/paper331.pdf) gained 0.918 to 0.942 public through sampling, file scaling, full audio, class-type smoothing and a bug fix.

**Assessment:** most of these are single runs, and with seed noise near ±0.003 public, only differences of about 0.01 are safe to believe. Three findings repeat across independent notes: the teacher and mixing recipe decide whether pseudo labels help at all, post-processing is worth about as much as a modelling improvement, and local validation stops ranking models exactly when they get good.

## 11. What did not work

- **Longer inputs on the top teams' pipelines**: 1st (beyond 5 s), 2nd (20 s framework), 6th (10 and 20 s), 9th (15 and 20 s), 13th (longer segments), 32nd (10 and 20 s). The counterexamples are 10th, 11th and 14th, all of which built around 20 s from the start.
- **Extra pseudo-label rounds**: 8th (multiple rounds), 13th (second iteration), 17th (same-family round hurt 3 of 4), 96th ("iter-2+ regresses"), rommelsharma. The 1st place's own curve peaked at round 2.
- **Pseudo labels without a guard**: 1st ("much worse" until capped), 2nd (PL on the Insecta specialist), 115th (ProtoSSM pseudo-labelling "led to overfitting").
- **Own large-scale pretraining**: 4th (814K recordings), 13th, 96th, 150th. The 2025 2nd place checkpoints beat almost every team's own attempt. 19th is the exception, with +0.016 from adding non-bird species.
- **More external data for target species**: 1st ("consistently worse"), 4th (above 100 per species), 110th (2025 train audio, -0.012).
- **Background-noise augmentation**: 2nd, 13th, 32nd (ESC-50), 110th (-0.012).
- **Site and hour priors, sometimes**: 9th (net negative above about 0.95), 12th (-0.0002 private), 168th, 1945th (public about 0.727). 3rd, 4th and 10th used them, and the overview credits eco-temporal priors with an average +0.024 across the top 20, but states no control for that figure.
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

## References

Ranks and private scores come from the Kaggle leaderboard and API; public scores and ablations come from each linked writeup, repository or note.

**Competition**

- [Competition page](https://www.kaggle.com/competitions/birdclef-2026)
- [Kaggle recap](https://www.kaggle.com/competitions/birdclef-2026/discussion/705051)
- [Working note awards](https://www.kaggle.com/competitions/birdclef-2026/discussion/702627)
- [Overview of BirdCLEF+ 2026](https://ceur-ws.org/Vol-4283/paper317.pdf)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Nikita Babych | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati) | [inference](https://www.kaggle.com/code/nikitababich/birdclef2026-1st-place-inference) · [source](https://www.kaggle.com/datasets/nikitababich/birdclef-2026-1st-place-src-inference) · [models](https://www.kaggle.com/datasets/nikitababich/birdclef-2026-1st-place-models) |  |
| 2nd | tennogh | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a) | [repo](https://github.com/FlorentinGe/Birdclef2026-2ndplace) |  |
| 3rd | kapenon | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution) | [kernel](https://www.kaggle.com/code/kapenon/birdclef2026-3rd-place-submission) | [release](https://prtimes.jp/main/html/rd/p/000000127.000023649.html) |
| 4th | BirdCLEF+ 2026 Team | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution) | [notebook](https://www.kaggle.com/code/tonylica/bird-blend-lb0-963-final-so-long) |  |
| 5th | Jiacheng Ma | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/5th-place-solution-both-are-all-you-need) | [repo](https://github.com/jak-ma/BirdCLEF2026-5th-solution) |  |
| 6th | Sinan Calisir | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/6th-place-solution) |  |  |
| 7th | 空飛ぶ宝石 | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2026-birdclef-7th-solution) |  |  |
| 8th | kazumax | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/8th-place-solution) | [notebook](https://www.kaggle.com/code/kazumax0720/notebook065e4f6688) |  |
| 9th | Yannan Chen | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution) | [repo](https://github.com/yannan90/birdclef-2026-private-9th-public-2nd-solution) | [note](https://ceur-ws.org/Vol-4283/paper330.pdf) |
| 10th | coolz | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/10th-solution-simple-model-as-always) | [repo](https://github.com/610265158/birdclef26) |  |
| 11th | Oh Captain! My Captain! | deleted | [repo](https://github.com/sahmedcodes/birdclef26-weekend-11thplace-3rd) |  |
| 12th | Bobbing Redstart | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/12th-place-solution-mixmax-regularization) |  | [note](https://ceur-ws.org/Vol-4283/paper350.pdf) |
| 13th | riesentots | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/13th-solution) |  | [note](https://ceur-ws.org/Vol-4283/paper349.pdf) |
| 14th | Dieter | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/14th-place-solo-gold-solution) |  |  |
| 16th | goonew | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/16th-place-solution) |  |  |
| 17th | BUET_Perceptron | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/not-just-birds-cross-mutation-distillation-meets) |  | [note](https://ceur-ws.org/Vol-4283/paper340.pdf) |
| 18th | Win or lose? | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-18th-place-solution-ensemble-is-all) |  | [note](https://ceur-ws.org/Vol-4283/paper331.pdf) |
| 19th | Arunodhayan | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-solution-writeup-19th-place-sel) |  |  |
| 21st | ggkush and anilclaw | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/22nd-place-solution) |  |  |
| 23rd | Natsume | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-24th-solution) |  |  |
| 25th | Tucker Arrants | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/26th-place-solution) |  |  |
| 26th | The Mythos of Sisyphus | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/27th-place-solution) |  |  |
| 27th | RB and AK and S | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/listen-to-the-pantanal) | [repo](https://github.com/rashmibanthia/birdclef_2026) | [note](https://ceur-ws.org/Vol-4283/paper323.pdf) |
| 32nd | Nakamatsu Bird Lab | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/33th-place-solution-including-manually-data-cleani) |  |  |
| 57th | Alexander Gremyakov | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/57th-place-writeup) |  |  |
| 60th | Musa Peker | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-a-multi-branch-ensemble-solution-6) |  |  |
| 74th | yukiZ | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/lb-33thpb-80th-sol) |  |  |
| 96th | Auto-Claude-Code-Rui | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/96th-place-solution-only-claude-code-custom-har) |  |  |
| 110th | Taimo | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-118th-place-silver-medal-solut) |  |  |
| 115th | DTeam | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/protossm-sed-blend-and-why-rank-space-taxonomy-smo) |  | [note](https://ceur-ws.org/Vol-4283/paper334.pdf) |
| 127th | Mehmet Özer | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/135th-place-solution-efficientnet-b0-sed-perch) | [repo](https://github.com/ozermehmett/birdclef-2026-126th) |  |
| 129th | Kirderf | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-136th-place-solution-writeup) |  |  |
| 138th | payanotty | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/137th-solution-protossm-3-sed-models-ensemblep) |  |  |
| 150th | Blue Bird of Happiness | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/149th-place-solution-private-0-94352) |  |  |
| 168th | junicus | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/eos9-v68-nfnet-add-on-ai-assisted-birdclef-202) |  |  |
| 177th | pl | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/robust-multispecies-audio-classification-for-birdc) |  |  |
| 272nd | chandrasen pandey | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-bronze-eos-oof-gating-and-pcen-si) |  |  |
| 273rd | Jeki Wan Taufik | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/anchor-based-ensemble-with-controlled-sidecar-corr) |  |  |
| 1324th | mayakaripel | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/efficient-bird-species-detection-using-distilled-s) |  |  |
| 1504th | Mikhail Karchevskiy | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-a-tabpfn-inspired-icl-retrieval) |  |  |
| 1945th | Z & Teacher G | [writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-1935th-place-solution) |  |  |

**Other writeups and threads**

- [Removed team, tom99763](https://www.kaggle.com/competitions/birdclef-2026/writeups/101-place-pure-claude-code-solution)
- [Negative-results map, whymelabs, discussion 704405](https://www.kaggle.com/competitions/birdclef-2026/discussion/704405)
- [0.92+ solution approach, rommelsharma, discussion 707874](https://www.kaggle.com/competitions/birdclef-2026/discussion/707874)
- [Claude Code progress log, tom99763, discussion 681146](https://www.kaggle.com/competitions/birdclef-2026/discussion/681146)

**Code and earlier work**

- [Public Distilled SED notebook](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed)
- [Distilled SED baseline thread](https://www.kaggle.com/competitions/birdclef-2026/discussion/694479)
- [2025 2nd place pretrained backbones](https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-pretrained-models)

**Papers**

- [Perch 2.0](https://doi.org/10.48550/arXiv.2508.04665)
- [AudioProtoPNet-5-BirdSet-XCL](https://huggingface.co/DBD-research-group/AudioProtoPNet-5-BirdSet-XCL)
- [BirdCLEF 2025 1st place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [BirdCLEF 2025 2nd place writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab)

**Related posts on this blog**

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
- [representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
