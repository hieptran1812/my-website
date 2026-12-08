---
title: "Pseudo-labelling and distillation for audio: how Kaggle winners trained on sound nobody labelled"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis across 20 Kaggle audio and speech competitions of teacher, pseudo-label, student, round after round: hard and soft labels, relabelling noisy tags, mixing soundscapes into clips, sharpening, entropy selection, logit and embedding distillation, with every reported gain and failure, and the guards winners used so a model would not confirm its own mistakes."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "speech", "pseudo-labeling", "knowledge-distillation", "self-training", "noisy-student", "birdclef"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** In Kaggle audio, the labelled audio and the test audio rarely sound alike: clean close-up bird calls versus faint forest recordings, curated clips versus noisy web tags. **Pseudo-labelling** closes the gap: a trained model (the **teacher**) guesses labels for unlabeled audio, and a new model (the **student**) trains on those guesses. **Distillation** is its sibling: the student copies a teacher's full output, or its internal embedding, so a small fast model inherits a big slow one. Across the top-10 writeups of the 20 competitions in this series, **13 of 20 used at least one form**; in BirdCLEF+ 2025 all ten top teams pseudo-labelled the soundscapes. The winning versions share one habit: **they never let the model grade its own homework unsupervised**. Real labels stay in every batch, low guesses are shrunk with a power, label sums are capped, and rounds stop when a held-out labelled set stops improving, usually after 2 to 4 rounds.

![Clean labelled call spectrogram beside a faint, crowded unlabelled test soundscape](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-1.webp)

The picture above is the whole problem in one frame. On the left, the kind of audio the labels come with; on the right, the kind of audio the score is computed on. If you have never read a spectrogram, the [waveforms and spectrograms primer](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) takes ten minutes: time runs left to right, pitch runs bottom to top, and darkness is loudness.

## 1. The problem, shown on sound

Think of a language student who learned from textbook dialogues and is then dropped into a loud market. The vocabulary is the same; the sound is not. Every Kaggle audio competition in this series has some version of that gap, and the place it hides decides which kind of pseudo-labelling helps:

| Where the labels are missing | Competitions | What gets pseudo-labelled |
|---|---|---|
| Unlabeled audio from the test sites | [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions), [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions) | 5 to 20 s soundscape windows |
| Labels are noisy (web tags, unverified) | [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions), [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions), [Bengali.AI Speech](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions) | The training labels themselves |
| Labels are weak (a clip, not a moment) | [Cornell Birdcall](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions), [RFCx](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions), [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) to [2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions) | Frames inside each training file |
| The test set itself is visible | [TF Speech 2018](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions), [G2Net](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions) | The public test clips |

Seven competitions never used it in a top-10 writeup: the four 2013 whale and bird contests ([covered here](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)), the two [Text Normalization](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions) contests and [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions). The closest 2013 case is the ICML whale redux 2nd place, who fed an average of his own first-round test predictions back as a feature: transductive stacking, not pseudo-labelling. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) places the "teacher, pseudo-label, student" family on the era timeline from 2024.

## 2. The loop, and the one way it fails

A **pseudo-label** is a label a model wrote instead of a human. The basic loop has four steps, and every variant below is a change to one of them.

![Teacher scores soundscape windows, student trains on them and becomes the next teacher](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-2.webp)

1. Train a **teacher** on the labelled audio.
2. Run it over the unlabeled audio and keep its predictions as targets.
3. Train a **student** on real labels plus pseudo-labels. Google's "noisy student" recipe adds noise to the student (augmentation, dropout, stochastic depth) so it must generalize beyond the teacher instead of memorizing it.
4. The student becomes the next teacher. Repeat while a held-out labelled set improves.

Why should a student beat the teacher that wrote its labels? Because the student sees **test-domain sound** with mostly correct targets, and averaging over many windows washes out individual errors. Why can it fail? Because the errors are not random. If the teacher thinks an insect buzz is "bird X", the student learns that, scores it higher, and the next student learns it harder.

![Insect buzz's bird X score climbs without a guard, fades with real-label anchoring](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-3.webp)

That spiral is **confirmation bias**, and the numbers in the figure are illustrative, but the failure is reported. Selim Seferbekov (RFCx 2nd) found that without anchoring, "labels can become very soft and the score decreases after 2 or 3 rounds". The animation below is one round from the student's side: the teacher scores each window, the confident ones (here above an illustrative 0.6) slide into the batch next to a labelled clip.

<figure class="blog-anim">
<svg viewBox="0 0 760 420" role="img" aria-label="One pseudo-label round: a teacher scores six soundscape windows, and the windows above the threshold slide into the student training batch beside a labelled clip" style="width:100%;height:auto;max-width:820px">
<style>
.p1-frame{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.p1-call{fill:none;stroke:var(--text-primary,#1f2937);stroke-linecap:round}
.p1-faint{fill:none;stroke:var(--text-secondary,#6b7280);stroke-linecap:round;opacity:.6}
.p1-lbl{font:500 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.p1-hd{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.p1-bar{fill:var(--text-secondary,#6b7280);opacity:.45;transform-box:fill-box;transform-origin:50% 100%}
.p1-keep{fill:var(--accent,#6366f1);opacity:.9}
.p1-th{stroke:var(--accent,#6366f1);stroke-width:2;stroke-dasharray:6 5}
.p1-sweep{fill:var(--accent,#6366f1);opacity:.16}
.p1-glow{fill:none;stroke:var(--accent,#6366f1);stroke-width:3}
.p1-box{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:1.5}
.p1-tile{fill:var(--surface,#f3f4f6);stroke:var(--accent,#6366f1);stroke-width:2}
.p1-lab{fill:var(--surface,#f3f4f6);stroke:var(--text-primary,#1f2937);stroke-width:1.5}
@keyframes p1-sweep{0%,7.92%{transform:translateX(0px);opacity:1}8.33%,16.25%{transform:translateX(100px);opacity:1}16.67%,24.58%{transform:translateX(200px);opacity:1}25%,32.92%{transform:translateX(300px);opacity:1}33.33%,41.25%{transform:translateX(400px);opacity:1}41.67%,49.58%{transform:translateX(500px);opacity:1}50%,100%{transform:translateX(500px);opacity:0}}
.p1-sw{animation:p1-sweep 12s linear infinite}
@keyframes p1-g0{0%,1.25%{transform:scaleY(0)}6.67%,94.17%{transform:scaleY(1)}98.33%,100%{transform:scaleY(0)}}
.p1-b0{animation:p1-g0 12s ease-in-out infinite}
@keyframes p1-g1{0%,9.58%{transform:scaleY(0)}15%,94.17%{transform:scaleY(1)}98.33%,100%{transform:scaleY(0)}}
.p1-b1{animation:p1-g1 12s ease-in-out infinite}
@keyframes p1-g2{0%,17.92%{transform:scaleY(0)}23.33%,94.17%{transform:scaleY(1)}98.33%,100%{transform:scaleY(0)}}
.p1-b2{animation:p1-g2 12s ease-in-out infinite}
@keyframes p1-g3{0%,26.25%{transform:scaleY(0)}31.67%,94.17%{transform:scaleY(1)}98.33%,100%{transform:scaleY(0)}}
.p1-b3{animation:p1-g3 12s ease-in-out infinite}
@keyframes p1-g4{0%,34.58%{transform:scaleY(0)}40%,94.17%{transform:scaleY(1)}98.33%,100%{transform:scaleY(0)}}
.p1-b4{animation:p1-g4 12s ease-in-out infinite}
@keyframes p1-g5{0%,42.92%{transform:scaleY(0)}48.33%,94.17%{transform:scaleY(1)}98.33%,100%{transform:scaleY(0)}}
.p1-b5{animation:p1-g5 12s ease-in-out infinite}
@keyframes p1-glow{0%,51.67%{opacity:0}56.67%,94.17%{opacity:1}98.33%,100%{opacity:0}}
.p1-gl{animation:p1-glow 12s ease-in-out infinite}
@keyframes p1-s0{0%,56.67%{transform:translate(-180px,-285px);opacity:0}58.33%{transform:translate(-180px,-285px);opacity:1}73.33%,94.17%{transform:translate(0,0);opacity:1}98.33%,100%{transform:translate(0,0);opacity:0}}
.p1-t0{animation:p1-s0 12s ease-in-out infinite}
@keyframes p1-s1{0%,56.67%{transform:translate(-100px,-285px);opacity:0}58.33%{transform:translate(-100px,-285px);opacity:1}75.83%,94.17%{transform:translate(0,0);opacity:1}98.33%,100%{transform:translate(0,0);opacity:0}}
.p1-t1{animation:p1-s1 12s ease-in-out infinite}
@keyframes p1-s2{0%,56.67%{transform:translate(80px,-285px);opacity:0}58.33%{transform:translate(80px,-285px);opacity:1}78.33%,94.17%{transform:translate(0,0);opacity:1}98.33%,100%{transform:translate(0,0);opacity:0}}
.p1-t2{animation:p1-s2 12s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.p1-sw,.p1-gl,.p1-b0,.p1-b1,.p1-b2,.p1-b3,.p1-b4,.p1-b5,.p1-t0,.p1-t1,.p1-t2{animation:none}.p1-sw{opacity:0}}
</style>
<text class="p1-hd" x="40" y="32">1. teacher scores each 5 s window of an unlabelled soundscape (synthetic)</text>
<rect class="p1-frame" x="40" y="50" width="100" height="100"/>
<path class="p1-call" stroke-width="4.8" d="M54 80 q8 4 12 14 t8 16 M80 80 q8 4 12 14 t8 16 M106 80 q8 4 12 14 t8 16"/>
<rect class="p1-frame" x="140" y="50" width="100" height="100"/>
<path class="p1-faint" stroke-width="3" stroke-dasharray="5 4" d="M148 66 h84 M148 74 h84"/>
<rect class="p1-frame" x="240" y="50" width="100" height="100"/>
<path class="p1-call" stroke-width="4.6" d="M254 80 q8 4 12 14 t8 16 M280 80 q8 4 12 14 t8 16 M306 80 q8 4 12 14 t8 16"/>
<rect class="p1-frame" x="340" y="50" width="100" height="100"/>
<path class="p1-faint" stroke-width="2.0" d="M354 90 q8 4 12 14 t8 16 M380 90 q8 4 12 14 t8 16 M406 90 q8 4 12 14 t8 16"/>
<rect class="p1-frame" x="440" y="50" width="100" height="100"/>
<path class="p1-faint" stroke-width="1.5" d="M460 130 l4 4 M500 70 l4 4 M485 110 l4 4"/>
<rect class="p1-frame" x="540" y="50" width="100" height="100"/>
<path class="p1-call" stroke-width="4.3" d="M554 90 q8 4 12 14 t8 16 M580 90 q8 4 12 14 t8 16 M606 90 q8 4 12 14 t8 16"/>
<rect class="p1-sweep p1-sw" x="40" y="46" width="100" height="108" rx="4"/>
<rect class="p1-glow p1-gl" x="42" y="52" width="96" height="96" rx="3"/>
<rect class="p1-glow p1-gl" x="242" y="52" width="96" height="96" rx="3"/>
<rect class="p1-glow p1-gl" x="542" y="52" width="96" height="96" rx="3"/>
<rect class="p1-bar p1-keep p1-b0" x="70" y="184" width="40" height="101" rx="2"/>
<text class="p1-lbl" x="90" y="303">0.92</text>
<rect class="p1-bar p1-b1" x="170" y="268" width="40" height="17" rx="2"/>
<text class="p1-lbl" x="190" y="303">0.15</text>
<rect class="p1-bar p1-keep p1-b2" x="270" y="196" width="40" height="89" rx="2"/>
<text class="p1-lbl" x="290" y="303">0.81</text>
<rect class="p1-bar p1-b3" x="370" y="233" width="40" height="52" rx="2"/>
<text class="p1-lbl" x="390" y="303">0.47</text>
<rect class="p1-bar p1-b4" x="470" y="279" width="40" height="6" rx="2"/>
<text class="p1-lbl" x="490" y="303">0.05</text>
<rect class="p1-bar p1-keep p1-b5" x="570" y="212" width="40" height="73" rx="2"/>
<text class="p1-lbl" x="590" y="303">0.66</text>
<line x1="40" y1="285" x2="640" y2="285" stroke="var(--border,#d1d5db)" stroke-width="1.5"/>
<line class="p1-th" x1="36" y1="219" x2="650" y2="219"/>
<text class="p1-hd" x="652" y="224" font-size="13">0.6</text>
<text class="p1-lbl" x="690" y="180">threshold</text>
<text class="p1-lbl" x="690" y="196">(illustrative)</text>
<text class="p1-hd" x="40" y="168">2. probability bar per window</text>
<rect class="p1-box" x="40" y="325" width="680" height="80" rx="8"/>
<rect class="p1-lab" x="56" y="335" width="140" height="60" rx="4"/>
<path class="p1-call" stroke-width="3" d="M72 352 q8 4 12 14 t8 16 M100 352 q8 4 12 14 t8 16 M128 352 q8 4 12 14 t8 16"/>
<text class="p1-lbl" x="170" y="371" style="text-anchor:middle">A = 1</text>
<g class="p1-t0"><rect class="p1-tile" x="220" y="335" width="100" height="60" rx="4"/><text class="p1-lbl" x="270" y="370">PL 0.92</text></g>
<g class="p1-t1"><rect class="p1-tile" x="340" y="335" width="100" height="60" rx="4"/><text class="p1-lbl" x="390" y="370">PL 0.81</text></g>
<g class="p1-t2"><rect class="p1-tile" x="460" y="335" width="100" height="60" rx="4"/><text class="p1-lbl" x="510" y="370">PL 0.66</text></g>
<text class="p1-hd" x="590" y="360">3. student's</text>
<text class="p1-hd" x="590" y="380">training batch</text>
</svg>
<figcaption>One pseudo-label round: the highlight walks the soundscape, a probability bar rises under each window, and only windows above the dashed threshold slide down into the student's training batch next to a real labelled clip (synthetic windows, illustrative numbers).</figcaption>
</figure>

Every technique in the rest of this post is either a way to write better pseudo-labels or a guard against this spiral.

## 3. Variant 1: hard labels behind a confidence bar

The simplest guard is a bar: keep a window only if the teacher is sure, and give it a 0 or 1 target. Analogy: you copy a classmate's answer only when they say "certain".

![Eight 5 s windows; only three bars clear the 0.8 threshold](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-4.webp)

```python
# Illustrative: one teacher's top probability for eight 5-second windows of a soundscape
windows = [0.92, 0.15, 0.81, 0.47, 0.05, 0.66, 0.95, 0.30]

# Hard pseudo-labels: keep a window only if the teacher is sure enough
threshold = 0.8
kept = [i for i, p in enumerate(windows) if p >= threshold]
print("hard, kept windows:", kept, f"({len(kept)} of {len(windows)})")

# Soft pseudo-labels: keep every window, the target is the probability itself
print("soft, targets:", windows)

# adsr (BirdCLEF 2024, 2nd): when a soundscape clip is mixed into a training clip,
# the target is the elementwise max of the clip's label and the soundscape's soft label
train_label = [1, 0, 0]
soundscape_pl = [0.4, 0.7, 0.05]
print("mixed target:", [max(l, p) for l, p in zip(train_label, soundscape_pl)])
```

```console
hard, kept windows: [0, 2, 6] (3 of 8)
soft, targets: [0.92, 0.15, 0.81, 0.47, 0.05, 0.66, 0.95, 0.3]
mixed target: [1, 0.7, 0.05]
```

The bar throws away five of eight windows, including the 0.66 that was probably a real call. That waste is why hard labels faded. The best hard-label user was the oldest: the TF Speech 2018 winners (Heng-Ryan-See) labelled test clips at 0.8 for commands and 0.5 for silence/unknown, and added the strongest guard in the series, an **acceptance test**: the new student was kept only if it beat the old model on both validation and the public leaderboard, otherwise the thresholds changed. Kolya Forrat (BirdCLEF 2022, 8th) filtered at 0.8, kept "~15.000 left from ~40.000" recordings, and moved private from 0.78 to 0.79 in the last two days. penguin46 (BirdCLEF 2024, 6th) reported the reverse: hard thresholds failed, soft labels gave +0.02 to 0.03 public.

## 4. Variant 2: let the model re-check the labels you were given

When labels exist but are noisy, the teacher does not invent labels; it **audits** them. Analogy: a teacher who marks which answers in an unchecked answer key look right.

![Twelve noisy clips judged by three strict tests; accuracy climbs to 96.01%](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-5.webp)

Matthias Dorfer (Freesound 2018, 2nd) ran the cleanest version. A held-out-fold model averaged 25 random crops of each unverified clip, and the given label was accepted only if three tests passed: it was the top prediction, its mean probability exceeded 0.95, and its class had fewer than 40 self-verified clips, a cap "to avoid shifting the original label distribution". Folds were built so no clip was ever verified by a model that trained on it. Over 10 rounds, local accuracy went 93.87% to 95.56% after round 1 and peaked at 96.01% in round 7. Surrey CVSSP (3rd) stated the precondition outright: the classifier's error rate must be lower than the label noise, "stated to be 35 % at most".

Freesound 2019 turned the audit into a curriculum. The 9th-place team's CV: curated only 0.858, curated plus 15k best noisy clips 0.865, curated plus **5k best 0.872**. More was worse. Ruslan Baikulov (1st) used a bootstrapped target for the rest:

$$t = \beta\, y + (1-\beta)\, p, \qquad \beta = 0.7$$

where $y$ is the given noisy label, $p$ is the model's own prediction (with no gradient through it), and $t$ is the target. The model is allowed to disagree with the label by at most 30%.

Speech got the same idea with word error rate (WER, the share of words a transcript gets wrong) as the audit. chimege (Bengali.AI Speech, 1st) trained on clean audio, transcribed four noisy corpora, kept utterances under 15% WER, retrained, and repeated for 3 rounds; then pseudo-labelled unlabeled YouTube audio, which moved public WER from about 0.370 to about 0.360, and more YouTube to 0.312.

## 5. Variant 3: soft frame labels, anchored to real boxes

Weak labels name a species for a whole file but not the moment. Here the teacher writes **soft labels** per frame: the probability itself becomes the target, so a 0.66 counts as two-thirds of a call instead of zero.

![Soft frame-label curve under a 60 s soundscape; half the crops sit on human boxes](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-6.webp)

RFCx 2021 is where this was worked out. Seferbekov (2nd) labelled every training minute with a sliding 0.5 s window from a 4-fold out-of-fold ensemble (out-of-fold: each prediction comes from a model that never saw that file), retrained from scratch, and ran 4 to 10 rounds until the public score stopped rising. His guard is the figure: with probability 0.5 a training crop is centred on a **real human-labelled box**, otherwise a random crop with pseudo-labels, which "partially solves confirmation bias problem". A model "0.86 on TP/FP alone easily reached 0.96x with pseudo labeling". Team birdcall revenge (5th) added a second rule: frames with ensemble average above 0.5 became soft positives at loss weight 0.5, and low frames were **never** used as soft negatives. Their public score went 0.842, 0.874, then **0.949** at the pseudo-label stage. Watercooled (1st) weighted pseudo-labels at 0.3 to 0.5 against 1 for real labels and drew a random teacher from a pool for every sample, so no student met the same teacher's error twice.

The same idea in 2020 needed a leash. Deepでポン (Cornell, 6th) thresholded frame outputs and then took a logical AND with the file's own labels, so a pseudo-label could only confirm a species the file already listed; public went from about 0.575 to "around 0.61x". 这也太难了吧 (8th) found pseudo strong labels gave "too many false positives" when applied to every file.

## 6. Variant 4: mix pseudo-labelled soundscapes into every clip

From 2024 on, the unlabeled soundscapes come from the test sites, and the winning move was not to append them as extra rows but to **mix** them into labelled clips. Analogy: practise the textbook dialogue with the market playing in the background, and grade the market noise too.

![Clip plus soundscape waveform mixed 0.5/0.5, targets max-merged; LB rises with mix share](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-7.webp)

adsr (Mario Lasseck, BirdCLEF 2024 2nd) added a random 5 s soundscape clip to 25 to 45% of samples, scaled by ${10^{U(-1.0,\,0.2)}}$, with target $\max(y, p)$, as in the code above: the clip's label survives, and anything the soundscape probably contains is added. He framed it as noise augmentation, extra data and distillation at once. Nikita Babych (BirdCLEF+ 2025 1st) went further: **every** training clip was mixed 0.5/0.5 on the raw waveform with a 20 s pseudo-labelled window, and the target carries both. The bottom of the figure is his own ablation on public LB: mixing share 0 gave 0.872, 0.25 gave 0.883, 0.5 gave 0.887, 0.75 gave 0.890 and 1.0 gave 0.898. Appending pseudo-labelled clips as plain extra rows did not converge for him.

Mixing is a guard in disguise. Every batch still carries real labels, so the student can never drift entirely onto the teacher's beliefs. Babych's 2026 version made that explicit: pseudo-labelled and expert-labelled soundscapes were injected at ratios 0.75 and 0.1875 into separate focal samples that "must not overlap". tennogh (BirdCLEF+ 2026, 2nd) went the other way and **substituted** soundscape chunks for the clip with probability 0.5, later 0.6.

## 7. Variant 5: sharpen the guesses, or pick the confident windows

A soft label of 0.3 says "maybe". Summed over a million windows, maybes become a fog of half-birds. Two fixes appear in the writeups.

**Sharpening** raises each soft label to a power $\gamma > 1$: $\tilde p = p^{\gamma}$. High values barely move; low values shrink hard.

![Power 1.54 sharpening curve: low guesses shrink most, toy points and winners' powers](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-8.webp)

Babych (2025) used powers 1, 1/0.65, 1/0.55 and 1/0.6 across four rounds; tennogh (2026) 1.55, 1.0, 1.2, 1.2, 1.2; Sinan Calisir (2026, 6th) 1.5; Yannan Chen (2026, 9th) 1.3 to 1.4. Babych also **capped** the label sum of a pseudo-labelled window at 0.75, below the 1.0 of a focal clip; uncapped pseudo-labels were "much worse".

**Selection** keeps only windows the teacher is sure about, measured by **entropy**, $H = -\sum_k p_k \ln p_k$, which is small when one species dominates and large when the guess is spread out.

![Peaked versus flat species bars by entropy; lowest-entropy 10% of 48 windows kept](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-9.webp)

```python
import math

# Power sharpening (Babych, BirdCLEF+ 2025): raise soft labels to a power above 1
pl = [0.9, 0.6, 0.3, 0.1]
power = 1 / 0.65
print(f"power {power:.2f}:", [round(p ** power, 3) for p in pl])

# Entropy: how unsure is the teacher about one window? (natural log)
def entropy(p):
    return round(-sum(x * math.log(x) for x in p if x > 0), 3)

print("confident window:", entropy([0.85, 0.05, 0.05, 0.05]))
print("unsure window:   ", entropy([0.30, 0.30, 0.20, 0.20]))

# Temperature: soften a teacher's logits before the student copies them
def softmax(z, T):
    e = [math.exp(v / T) for v in z]
    return [round(v / sum(e), 3) for v in e]

logits = [4.0, 2.0, 0.5, -1.0]
print("T=1: ", softmax(logits, 1))
print("T=20:", softmax(logits, 20))
```

```console
power 1.54: [0.85, 0.456, 0.157, 0.029]
confident window: 0.588
unsure window:    1.366
T=1:  [0.853, 0.115, 0.026, 0.006]
T=20: [0.284, 0.257, 0.238, 0.221]
```

Tamo (BirdCLEF 2024, 10th) cut each 4-minute file into 48 segments and kept the lowest-entropy 10%, for about +0.04 LB. Baiph (2025, 11th) kept the lowest 20% and zeroed values under each class's 92nd percentile. InnerVoice (2024, 15th) measured uncertainty differently: one clean prediction against 8 dropout-noisy ones, keeping about 21,000 frames whose disagreement was below the mean minus one standard deviation.

## 8. Variant 6: distillation, three kinds

**Distillation** trains a student to copy a teacher's outputs rather than human labels. In audio it solves a different problem from pseudo-labelling: the CPU time limit. BirdCLEF inference ran on CPU in about two hours, so a great slow model is useless unless something small can inherit it.

**Logit distillation.** A logit is the raw score before the probability squashing. Dividing logits by a temperature $T$ flattens the teacher's output so the student also learns which wrong answers were nearly right:

$$\mathcal{L} = 0.1\,\mathrm{BCE}(y, s) + 0.9\,\mathrm{KL}\big(\sigma(z_t/T)\,\|\,\sigma(z_s/T)\big)$$

where $z_t, z_s$ are teacher and student logits, $\sigma$ the softmax, $y$ the human label.

![Same logits at T = 1 and T = 20: soft targets keep near-miss answers visible](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-10.webp)

atfujita (BirdCLEF 2023, 4th) distilled the Google Bird Vocalization Classifier, too slow for the CPU limit, into four eca_nfnet_l0 students with exactly that loss at $T = 20$ (5, 10 and 30 tried), for up to 400 epochs. It moved public from 0.80603 to 0.82073 (+0.0147) and private from 0.70782 to 0.72752 (+0.0197). Team Unicorn (2024, 7th) used the same 0.1/0.9 split with a $T^2$ factor.

**Self-distillation.** Same architecture, teacher and student. Noir (BirdCLEF+ 2025, 5th) ran "born-again" rounds with fresh initialization each time on training audio, then two more with soundscapes at 1:1 per batch: EfficientNetV2-S public went 0.839, 0.884, **0.921**. MSU+YSDA+HSE (2023, 7th) used 0.33 BCE + 0.34 KL in one direction + 0.33 KL in the other.

**Embedding distillation.** In 2026, Google's Perch v2 was public: a bird model whose 1,536-number embedding (a compact description of a sound) was better than anything trainable in the time. Teams made the student's embedding point the same way.

![Small CNN embedding pulled toward frozen Perch v2 by cosine loss; score ladder](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-11.webp)

$$\mathcal{L}_{emb} = 1 - \cos\big(W h_s,\; e_{\text{Perch}}\big)$$

where $h_s$ is the student's embedding, $W$ a learned linear projection to 1,536 numbers. Babych (2026, 1st) found cosine "converged faster and better than unnormalized MSE". kazumax (2026, 8th) published the clearest ladder on private: 0.92496 base, **0.94070** with Perch embedding distillation (+0.01574), 0.94875 with pseudo-labels on top (+0.00805). Distilling Perch's label outputs instead of its embedding did not help him. Six of the 2026 top ten distilled Perch.

## 9. How many rounds?

![LB score per pseudo-label round for three pipelines: gains shrink, then dip](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-12.webp)

Three pipelines reported a score per round, and they draw the same shape: big first gain, smaller second, then flat or down.

| Pipeline | Score by round | Step gains |
|---|---|---|
| Babych, BirdCLEF+ 2025 (public) | 0.909, 0.918, 0.927, 0.930; 5th no gain | +0.009, +0.009, +0.003 |
| Babych, BirdCLEF+ 2026 (2-seed SED) | 0.935, 0.946, 0.950, 0.949 | +0.011, +0.004, -0.001 |
| tennogh, BirdCLEF+ 2026 (best single LB) | 0.919, 0.922, 0.934, 0.938, 0.933 | peak at round 4 |
| adsr, BirdCLEF 2024 (ensemble private) | 0.61738, 0.67084, 0.69035, 0.69527 | +0.05346, +0.01951, +0.00492 |

The adsr row carries a warning. He selected the round-2 submission on public LB; his round-3 private score, 0.69527, would have won the competition. Rounds are cheap to add and expensive to judge, which is why the guard that matters most is a **validation set the pseudo-labels never touched**.

## 10. The evidence table

![Matrix of 16 competition rows by 9 pseudo-label and distillation variants, with column totals](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-13.webp)

Every top-10 team in the series that used pseudo-labels, model relabelling or distillation, with the effect as its writeup reports it. Counting rows per competition gives **13 of 20 competitions**, and 72 team uses.

| Competition | Team (rank) | What they did | Reported effect |
|---|---|---|---|
| TF Speech 2018 | [Heng-Ryan-See](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728) (1) | Hard test PL at 0.8 / 0.5, acceptance test; KD to a 1.25M-weight model | No PL delta; student 90.8% private |
| TF Speech 2018 | [Little Boat](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722) (3) | 10-model teacher; 20 to 35% of test per epoch | "0.87 to above 0.90" |
| TF Speech 2018 | [high five](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674) (4) | Semi-supervised silence model | +0.001 private |
| TF Speech 2018 | [GREAT@SHU](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730) (7) | KD of a VGG11 ensemble | 0.90 vs 0.909 ensemble |
| Freesound 2018 | [Dorfer](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Dorfer_999.pdf) (2) | Self-verify at 0.95, cap 40 per class | 93.87% to 96.01% local |
| Freesound 2018 | [Surrey CVSSP](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Iqbal_89.pdf) (3) | Relabel, promote at 0.7, weighted loss | Promotion alone "no effect" |
| Freesound 2018 | [Emilia_NTU](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Nguyen_106.pdf) (5) | Verify at 0.5, 4 rounds, 3,710 to 8,039 clips | Below all-data ensemble |
| Freesound 2019 | [Baikulov](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924) (1) | Trusted noisy subset; bootstrap at 0.7 | No delta reported |
| Freesound 2019 | [Danevskyi](https://www.kaggle.com/c/freesound-audio-tagging-2019/discussion/97926) (3) | Best 1k to 5k noisy; predictions replace the rest | No delta reported |
| Freesound 2019 | [OUmed](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440) (4) | Soft PL, sharpened at T = 2 | CV 0.849 to 0.870; public +0.001 |
| Freesound 2019 | [Ebbers](https://github.com/fgnt/upb_audio_tagging_2019) (5) | 15-model relabel | 0.721 to 0.722 |
| Freesound 2019 | [Bouteillon](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382) (8) | Model-filtered noisy clips | Public 0.723 to 0.724 |
| Freesound 2019 | [4 people](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409) (9) | Curated + 5k model-chosen noisy | CV 0.858 to 0.872 |
| Cornell 2020 | [Is this a Pigeon?](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution) (3) | OOF confidence picks crops | No delta reported |
| Cornell 2020 | [Hitchcock](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution) (5) | Model-derived segment labels | No delta reported |
| Cornell 2020 | [Deepでポン](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts) (6) | 3-stage correction, AND with file labels | ~0.575 to ~0.61x public |
| Cornell 2020 | [这也太难了吧](https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution) (8) | Strong labels on secondary-label files only | No delta reported |
| RFCx 2021 | [Watercooled](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution) (1) | PL weight 0.3 to 0.5, random teacher per sample | No delta reported |
| RFCx 2021 | [Seferbekov](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution) (2) | Soft frame PL, real-box crops, 4 to 10 rounds | 0.86 to 0.96x |
| RFCx 2021 | [SidChin](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution) (3) | PL at 0.8 on some models | "not much boost" |
| RFCx 2021 | [Hot Pursuit](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb) (4) | SED frame PL incl. test | 0.940/0.938 to 0.965/0.969 |
| RFCx 2021 | [birdcall revenge](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat) (5) | Soft positives > 0.5, no soft negatives | Public 0.874 to 0.949 |
| RFCx 2021 | [Tropic Thunder](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l) (6) | OOF PL mines true positives | No delta reported |
| RFCx 2021 | [Beluga & Peter](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter) (7) | PL, then retrain all | 0.950 to 0.96x |
| RFCx 2021 | [RNA](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup) (10) | Only very high or very low frames | No delta reported |
| BirdCLEF 2021 | [Dr.北村](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution) (1) | Bird/no-bird detector weights labels | No delta reported |
| BirdCLEF 2021 | [Third time's the charm](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution) (4) | Per-file relabel at 0.2 | ~0.01 single models |
| BirdCLEF 2021 | [KDL](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup) (8) | OOF soft PL masks the loss | No delta reported |
| G2Net 2021 | [EventHorizon](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl) (2) | Soft test PL + smoothing | ~+0.001 AUC |
| G2Net 2021 | [GOGOGO](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution) (3) | Soft ensemble PL for 1D models | No delta reported |
| G2Net 2021 | [KAGRA](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433) (8) | Unrounded test predictions | CV +0.0008, LB +0.0002 |
| BirdCLEF 2022 | [UEMU & slime](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution) (3) | SED output picks crops | Not stated; "crucial" |
| BirdCLEF 2022 | [shinmura0](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop) (6) | Ear-verified clips; 0.25/0.25/0.5 label blend | No delta reported |
| BirdCLEF 2022 | [Iafoss](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution) (7) | 4-stage PL + segmentation | No delta reported |
| BirdCLEF 2022 | [Kolya Forrat](https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a) (8) | 0.8 filter | Private 0.78 to 0.79 |
| BirdCLEF 2022 | [FLY](https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary) (9) | Stepped targets from OOF | No delta reported |
| BirdCLEF 2023 | [adsr](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-) (3) | Up to 8 species per chunk; PL weights crops | cmAP 71.553 to 71.786 |
| BirdCLEF 2023 | [atfujita](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) (4) | Logit KD, T = 20 | +0.0147 public, +0.0197 private |
| BirdCLEF 2023 | [Maslov](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution) (5) | Hard PL on Xeno-canto | No delta reported |
| BirdCLEF 2023 | [MSU+YSDA+HSE](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d) (7) | Two-way self-distillation | No delta reported |
| BirdCLEF 2023 | [Synergy](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) (9) | KD round, then detections as 0.5 labels | CV ~0.79 to ~0.81 |
| Bengali 2023 | [chimege](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution) (1) | WER filter 3 rounds; YouTube PL | WER ~0.370 to ~0.360 public |
| Bengali 2023 | [qdv206](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution) (2) | Drop ~10% highest-WER | Not stated |
| Bengali 2023 | [Camphora](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution) (3) | Keep WER under 0.75 | No delta reported |
| Bengali 2023 | [benedikt.d](https://www.kaggle.com/competitions/bengaliai-speech/writeups/benedikt-d-5th-place-solution-ensembling-works) (5) | Drop WER over 0.5 | WER 0.472 to 0.452 |
| BirdCLEF 2024 | [Team Kefir](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution) (1) | One labelling by Perch + own models | Private +0.0244 |
| BirdCLEF 2024 | [adsr](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution) (2) | Mix 25 to 45%, max target, 3 rounds | Private +0.05346, +0.01951 |
| BirdCLEF 2024 | [NVBird](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution) (3) | Unlimited teachers to CPU students | No delta reported |
| BirdCLEF 2024 | [penguin46](https://www.kaggle.com/competitions/birdclef-2024/writeups/penguin46-6th-place-solution) (6) | Soft PL, per-chunk loss | +0.02 to 0.03 public |
| BirdCLEF 2024 | [Team Unicorn](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2) (7) | BirdNET mining at 0.3; KD at T = 20 | Private 0.637508 to 0.675409 |
| BirdCLEF 2024 | [kapenon](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution) (8) | One round | No delta reported |
| BirdCLEF 2024 | [Tamo](https://www.kaggle.com/competitions/birdclef-2024/writeups/tamo-10th-solution) (10) | Lowest-entropy 10% | ~+0.04 LB |
| BirdCLEF+ 2025 | [Babych](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) (1) | Mix every clip, power, 4 rounds | Public 0.909 to 0.930 |
| BirdCLEF+ 2025 | [vialactea](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) (2) | Keep window at 0.5, zero under 0.1 | 0.86 to 0.895, then 0.91 |
| BirdCLEF+ 2025 | [Leon&Simon](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) (3) | Ensemble PL | No delta reported |
| BirdCLEF+ 2025 | [Dylan Liu](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution) (4) | 10 SED labellers; soft AUC loss | Single 0.850 to 0.901 |
| BirdCLEF+ 2025 | [Noir](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y) (5) | Born-again rounds, then 1:1 soundscapes | 0.839 to 0.921 |
| BirdCLEF+ 2025 | [Takoi](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) (6) | Max segment logit as PL | No delta reported |
| BirdCLEF+ 2025 | [yokuyama & RihanPiggy](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) (7) | Half batch PL, 4 rounds | 0.866 to 0.898 public |
| BirdCLEF+ 2025 | [Starry](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324) (8) | PL at 0.4, online PL, KD | 0.870 to 0.893 |
| BirdCLEF+ 2025 | [finally not overfitting](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) (9) | Top 10% classes per chunk | +0.02 |
| BirdCLEF+ 2025 | [lhwcv](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) (10) | Two thresholds, middle excluded | No delta reported |
| BirdCLEF+ 2026 | [Babych](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati) (1) | Perch embedding KD + PL, cap 0.75 | 0.935 to 0.950 |
| BirdCLEF+ 2026 | [tennogh](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a) (2) | 5 rounds, substitution, powers | Best single 0.881 to 0.938 LB |
| BirdCLEF+ 2026 | [kapenon](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution) (3) | One round, PL model weight 0.2 | Not stated |
| BirdCLEF+ 2026 | [4th place](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution) (4) | PL at 0.5 on Perch-distilled SEDs | 0.934 to 0.942 LB |
| BirdCLEF+ 2026 | [Jiacheng Ma](https://www.kaggle.com/competitions/birdclef-2026/writeups/5th-place-solution-both-are-all-you-need) (5) | Perch KD, PL, self-distill | Distillation "50%" of gains |
| BirdCLEF+ 2026 | [Calisir](https://www.kaggle.com/competitions/birdclef-2026/writeups/6th-place-solution) (6) | Per-backbone PL; 0.55 / 0.05; power 1.5 | 0.900-0.915 to 0.945-0.950 |
| BirdCLEF+ 2026 | [空飛ぶ宝石](https://www.kaggle.com/competitions/birdclef-2026/writeups/2026-birdclef-7th-solution) (7) | KD from Perch and AudioProtoPNet; 1 round | No delta reported |
| BirdCLEF+ 2026 | [kazumax](https://www.kaggle.com/competitions/birdclef-2026/writeups/8th-place-solution) (8) | Cosine Perch KD; PL at 0.40 | +0.01574 KD, +0.00805 PL |
| BirdCLEF+ 2026 | [Yannan Chen](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution) (9) | 2 rounds, power 1.3 to 1.4 | ~+0.01 public, private flat |
| BirdCLEF+ 2026 | [coolz](https://www.kaggle.com/competitions/birdclef-2026/writeups/10th-solution-simple-model-as-always) (10) | 10 to 12 PL samples | "Unclear benefit" |

Below rank 10, about 40 more teams reported a use; each competition post covers them. Two are worth knowing here. Ryan Epp (RFCx, 13th) used **co-teaching**, where the model may ignore pseudo-labels it finds implausible but never human labels: 0.865 with a mean teacher became 0.906. Moyashii (BirdCLEF 2024, 18th) compared distillation losses: plain student 0.681507 public / 0.638541 private, logit KD 0.674996 / 0.639671, multi-label KD 0.695467 / 0.655356.

## 11. Where it won, and where it failed

It won where three things lined up: **unlabeled audio from the test domain, a held-out labelled check, and a CPU budget that rewarded a small student**. That is BirdCLEF from 2024 on: 7 of the top 10 in 2024, 10 of 10 in 2025, and soundscape pseudo-labels in 9 of 10 in 2026. Team Kefir (2024, 1st) moved private from 0.615368 to 0.639777 with a single labelling pass.

It failed, or did nothing, in four recognizable situations:

| Failure | Who reported it | Numbers |
|---|---|---|
| Teacher not better than label noise | Emilia_NTU (Freesound 2018, 5th); Ebbers (2019, 5th) | PL ensemble below the all-data ensemble; 0.721 vs 0.722 |
| Unrestricted labels on weak data | Niw (Cornell, 2nd); 这也太难了吧 (8th); griffith (BirdCLEF 2023, 2nd) | "quality decreased slightly"; "too many false positives"; "more FP rather than FN" |
| Too many rounds | Seferbekov (RFCx, 2nd); BUET_Perceptron (2026, 17th); tennogh (2026, 2nd) | Drop after 2 or 3 rounds; 3 of 4 models hurt; round 5 0.933 below 0.938 |
| Hard labels, or PL appended as rows | penguin46 (2024, 6th); Babych (2025, 1st) | Hard thresholds did not help; extra rows "fail to converge" |
| Teacher too different from the task | bilzard (BirdCLEF 2022, 23rd); Dylan Liu (2025, 4th); yokuyama (2025, 7th) | PaSST students "no positive effect"; KD "didn't help"; BirdNET distillation failed |

And some top teams skipped it on purpose. Thomas O'Malley (TF Speech, 2nd) attacked the shift from the input side and finished 0.00012 behind the winner. Team Cerberus (BirdCLEF 2024, 4th) listed "pseudo labeling using unlabeled data" among failures and finished 4th without it. tennogh (2026, 2nd) tried Perch distillation, got best single 0.881 to 0.896 (+0.015), and dropped it because those models correlated with the Perch members of his ensemble. In G2Net, where train and test came from the same simulator, the gains were a thousandth of an AUC.

## 12. How to choose

![Decision guide: when to pseudo-label, relabel, sharpen, add rounds, or distil](/imgs/blogs/kaggle-audio-pseudo-labeling-and-distillation-14.webp)

| Your situation | Start from | Guard first | Evidence |
|---|---|---|---|
| Unlabeled test-site audio, CPU limit | One soft round, PL windows mixed into labelled clips | Labelled soundscapes held out; cap label sums | Babych 2025, adsr 2024 |
| Noisy training labels, no extra audio | Model audit with strict acceptance and per-class caps | Teacher error below label noise | Dorfer 2018, chimege 2023 |
| Weak file labels | Soft frame labels, crops anchored to real boxes | Never use soft negatives | Seferbekov, birdcall revenge |
| Strong slow teacher, small fast student | Logit KD at T about 20, or embedding KD with cosine | Check ensemble correlation | atfujita 2023, kazumax 2026 |
| Train and test from one generator | Skip it | Not applicable | G2Net: +0.0002 LB |

The order matters: first build a validation set the teacher never labels, then run one round, then add sharpening and caps, and only then add rounds while that set keeps improving. The companion posts in this wave, [*Validation and CPU inference for audio competitions*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference) and [*The audio augmentation playbook*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook), cover the held-out set and the mixing augmentation in depth; [*Weak labels and SED heads*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads) covers the frame-level heads soft labels train.

## References

**Competitions (series posts).** [Orientation](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) · [2013 whale and bird](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions) · [Text Normalization](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions) · [TF Speech](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions) · [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions) · [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) · [Cornell](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions) · [RFCx](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) · [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) · [G2Net](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions) · [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions) · [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions) · [Bengali.AI Speech](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions) · [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions) · [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions) · [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions) · [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions) · [Five years of BirdCLEF](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [Weak labels and SED heads](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads)
- [The audio augmentation playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook)
- [Validation and CPU inference for audio competitions](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference)

**Writeups by rank.** All 72 linked in the evidence table above. Additional: [Freesound 2019, 20th (two-head teacher)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97829); [Cornell 8th](https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution); [BirdCLEF+ 2026, 9th code](https://github.com/yannan90/birdclef-2026-private-9th-public-2nd-solution).

**Code.** [Ebbers, Freesound 2019](https://github.com/fgnt/upb_audio_tagging_2019).

**Primers and papers.** [Waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) · [The mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) · [Training ASR models](/blog/machine-learning/speech-to-text/training-asr-models) · [Distillation for recommender systems](/blog/machine-learning/recommendation-systems/distillation-and-compression-for-recsys) · [Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network" (2015)](https://arxiv.org/abs/1503.02531) · [Xie et al., "Self-training with Noisy Student" (2020)](https://arxiv.org/abs/1911.04252) · [Furlanello et al., "Born-Again Neural Networks" (2018)](https://arxiv.org/abs/1805.04770) · [Reed et al., "Training Deep Neural Networks on Noisy Labels with Bootstrapping" (2015)](https://arxiv.org/abs/1412.6596)

**Writeups cited in the evidence table, by competition**

*tensorflow-speech-recognition-challenge*

- [Heng-Ryan-See](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728)
- [Little Boat](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722)
- [high five](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674)
- [GREAT@SHU](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730)

*Other sources*

- [Dorfer](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Dorfer_999.pdf)
- [Surrey CVSSP](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Iqbal_89.pdf)
- [Emilia_NTU](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Nguyen_106.pdf)

*freesound-audio-tagging-2019*

- [Baikulov](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924)
- [Danevskyi](https://www.kaggle.com/c/freesound-audio-tagging-2019/discussion/97926)
- [OUmed](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440)
- [Bouteillon](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382)
- [4 people](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409)

*birdsong-recognition*

- [Is this a Pigeon?](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution)
- [Hitchcock](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution)
- [Deepでポン](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts)

*rfcx-species-audio-detection*

- [Watercooled](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution)
- [Seferbekov](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution)
- [SidChin](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution)
- [Hot Pursuit](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb)
- [birdcall revenge](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat)
- [Tropic Thunder](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l)
- [Beluga & Peter](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter)
- [RNA](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup)

*birdclef-2021*

- [Dr.北村](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution)
- [Third time's the charm](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution)
- [KDL](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup)

*g2net-gravitational-wave-detection*

- [EventHorizon](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl)
- [GOGOGO](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution)
- [KAGRA](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433)

*birdclef-2022*

- [UEMU & slime](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution)
- [shinmura0](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop)
- [Iafoss](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution)
- [Kolya Forrat](https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a)
- [FLY](https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary)

*birdclef-2023*

- [adsr](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-)
- [atfujita](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation)
- [Maslov](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution)
- [MSU+YSDA+HSE](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d)
- [Synergy](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble)

*bengaliai-speech*

- [chimege](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution)
- [qdv206](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution)
- [Camphora](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution)
- [benedikt.d](https://www.kaggle.com/competitions/bengaliai-speech/writeups/benedikt-d-5th-place-solution-ensembling-works)

*birdclef-2024*

- [Team Kefir](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution)
- [adsr](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution)
- [NVBird](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution)
- [penguin46](https://www.kaggle.com/competitions/birdclef-2024/writeups/penguin46-6th-place-solution)
- [Team Unicorn](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2)
- [kapenon](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution)
- [Tamo](https://www.kaggle.com/competitions/birdclef-2024/writeups/tamo-10th-solution)

*birdclef-2025*

- [Babych](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)
- [vialactea](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab)
- [Leon&Simon](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution)
- [Dylan Liu](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution)
- [Noir](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y)
- [Takoi](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution)
- [yokuyama & RihanPiggy](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution)
- [Starry](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324)
- [finally not overfitting](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution)
- [lhwcv](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution)

*birdclef-2026*

- [Babych](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)
- [tennogh](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a)
- [kapenon](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution)
- [4th place](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution)
- [Jiacheng Ma](https://www.kaggle.com/competitions/birdclef-2026/writeups/5th-place-solution-both-are-all-you-need)
- [Calisir](https://www.kaggle.com/competitions/birdclef-2026/writeups/6th-place-solution)
- [空飛ぶ宝石](https://www.kaggle.com/competitions/birdclef-2026/writeups/2026-birdclef-7th-solution)
- [kazumax](https://www.kaggle.com/competitions/birdclef-2026/writeups/8th-place-solution)
- [Yannan Chen](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution)
- [coolz](https://www.kaggle.com/competitions/birdclef-2026/writeups/10th-solution-simple-model-as-always)
