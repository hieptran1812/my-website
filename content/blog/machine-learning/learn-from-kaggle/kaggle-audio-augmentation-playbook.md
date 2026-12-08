---
title: "The audio augmentation playbook: mixup, background noise, masking and pitch shift across 20 Kaggle competitions"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "Which audio augmentations actually moved the leaderboard in 20 Kaggle audio and speech competitions from 2013 to 2026: mixup and its union-label variants, recorded background noise, time and frequency masking, pitch, speed, EQ and reverb, with every reported gain and every reported failure traced to the team that measured it."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "speech", "data-augmentation", "mixup", "specaugment", "birdclef"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Across the 20 Kaggle audio and speech competitions in this series, 18 used some audio augmentation (the two text-normalization contests had no audio to augment). Two families are almost universal: **cropping and shifting** (16 of 20 competitions) and **mixing two clips into one** (15 of 20). The version of mixing that wins in bioacoustics is not the textbook one: teams **add** the clips and say *both* labels are present (OR-mixup, max-label mixup, sumix), because two overlapping birds are both fully audible. **Recorded background** from the target domain beats synthetic white or pink noise, and several top teams found coloured noise useless. **Masking, pitch, speed and EQ** help in some years and hurt in others. Where a writeup reports a number, an augmentation is worth 0.001 to about 0.03 on the leaderboard, and in at least five writeups it cost score. **The lesson:** augment to fake the specific gap between your training clips and the test audio, and judge it on target-like validation, because in BirdCLEF 2023 the augmentations that raised the private score lowered cross-validation.

This is the augmentation chapter of the series. New to spectrograms? Read [how sound becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) first. Every claim below comes from a writeup; "no delta reported" means the team gave no number, and explanations the teams did not give are marked as ours.

## Why augment sound at all

Think of training a dog to fetch only in your quiet back yard, then taking it to a busy park. The dog knows the ball, but nothing in the park looks like the yard. Augmentation is bringing a bit of the park into the yard during training.

The picture below is the whole problem in one frame. On the left is a typical training clip from xeno-canto, the crowd-sourced bird archive behind every BirdCLEF: one bird, close to the microphone, loud, centred, with its harmonics reaching high up the pitch axis. On the right is a 5-second test window cut from a soundscape, a long recording left running in a forest. The same call is fainter, its upper harmonics have faded, a second species sings on top of it, rain and insects paint a band across the top, and the window edge cuts the call in half.

![Two redrawn spectrograms side by side: a clean, loud, centred training call on the left and the same call in a test soundscape window on the right, fainter, overlapped by a second bird, under a rain and insect band, and cut at the window edge](/imgs/blogs/kaggle-audio-augmentation-playbook-1.webp)

Each callout is a gap, and each augmentation family fakes one: **mixing** fakes overlap, **added background** fakes the forest bed, **EQ, low-pass and reverb** fake distance, **crops and shifts** fake timing. A fifth family, **masking**, hides parts of the picture so the model cannot lean on one region.

In a spectrogram, time runs left to right, pitch bottom to top, and darkness is loudness. Most teams fed a log-mel spectrogram (pitch axis squeezed to match human hearing) to an image network, so augmenting can edit the waveform or the picture.

## Crop and shift: the oldest trick

The simplest augmentation is to cut a different 5-second window out of a long recording every time the model sees it. A 60-second recording becomes dozens of training samples. This is the audio version of random cropping in images, and it is the oldest trick in the series.

![A 30-second spectrogram strip with four calls and three 5-second windows: two catch a call and are ticked, one catches only background and is labelled with the wrong species; below, a cyclic roll where the end of the window wraps to the start](/imgs/blogs/kaggle-audio-augmentation-playbook-2.webp)

In 2013, Daniel Nouri extracted random spectrogram patches "to fight overfitting" (6th, whale) and random 100 by 100 crops that were "pretty important to avoid overfitting" (3rd, ICML whale), and Maxim Milakov rolled spectrograms in time (4th, MLSP; 5th, NIPS4B). None reported a delta.

The danger is the third window: a recording labelled "robin" has a robin somewhere, not in every 5 seconds, so a crop of silence teaches that silence is a robin. That weak-label problem (see [*Weak labels and SED heads*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads)) is why later teams cropped with intent. In Cornell Birdcall 2020, "Is this a Pigeon?" (3rd) moved its resnest50 from 0.617 to 0.620 with improved crops alone. In Rainforest Connection (RFCx), where the labels came with time stamps, SidChin (3rd) cropped around the annotated event. In BirdCLEF 2023, Mario Lasseck (adsr, 3rd) weighted random chunks by signal energy or by pseudo-label confidence.

A cyclic roll (wrap the end round to the start) keeps the whole call but adds a seam; in G2Net, a detector-signal contest, Yan Zhang (7th) rolled by up to 500 points.

## Mixing two clips into one

### Classic mixup and the Beta knob

Mixup is the augmentation most often credited in this series. In plain words: take two training clips, blend them, and blend their labels the same way. The textbook version, from image classification, is a weighted average:

$$
\tilde{x} = \lambda x_a + (1-\lambda) x_b, \qquad \tilde{y} = \lambda y_a + (1-\lambda) y_b, \qquad \lambda \sim \mathrm{Beta}(\alpha, \alpha)
$$

Here $x$ is the waveform or spectrogram, $y$ is the vector of class labels, and $\lambda$ is the blending weight. $\lambda$ is drawn fresh for every pair from a Beta distribution, and the single number $\alpha$ decides what kind of blends you get. This is the knob teams argued about, so here is what it does.

![Four histograms of the mixup weight lambda for Beta(0.4, 0.4), Beta(1, 1), Beta(2, 2) and Beta(8, 8), with the 0.3 to 0.7 blend band shaded: 22, 40, 57 and 90 percent of draws fall in the band](/imgs/blogs/kaggle-audio-augmentation-playbook-3.webp)

A small $\alpha$ such as 0.4 puts most draws near 0 or 1, so most "mixes" are near-copies of one clip; a large $\alpha$ such as 8 makes almost every draw a real blend. Our illustrative simulation counts it:

```python
# Illustrative toy: how often each Beta(a, a) gives a "real" blend (lambda in [0.3, 0.7])
import random
random.seed(0)
N = 100_000
for a in (0.4, 1.0, 2.0, 8.0):
    lams = [random.betavariate(a, a) for _ in range(N)]
    mid = sum(0.3 <= l <= 0.7 for l in lams) / N
    edge = sum(l < 0.1 or l > 0.9 for l in lams) / N
    print(f"Beta({a}, {a}): blended (0.3-0.7) {mid:.0%}   near-copy (<0.1 or >0.9) {edge:.0%}")
```

```console
Beta(0.4, 0.4): blended (0.3-0.7) 22%   near-copy (<0.1 or >0.9) 48%
Beta(1.0, 1.0): blended (0.3-0.7) 40%   near-copy (<0.1 or >0.9) 20%
Beta(2.0, 2.0): blended (0.3-0.7) 57%   near-copy (<0.1 or >0.9) 6%
Beta(8.0, 8.0): blended (0.3-0.7) 90%   near-copy (<0.1 or >0.9) 0%
```

Teams chose all over this range. In Freesound 2018, a sound-tagging contest, Cochlear.ai (1st) drew $\lambda$ from Beta(0.4, 0.4) and forced $\lambda > 0.5$ so the target class dominated; CPJKU (2nd) used $\alpha$ 0.3; Surrey CVSSP (3rd) used Beta(1, 1). In the TensorFlow Speech Commands keyword-spotting contest, GREAT@SHU (7th) mixed waveforms and "tried 2, 4, 6. And '2' works best." In Cornell Birdcall 2020 the 17th-place team kept Beta(8, 8) because Beta(0.4, 0.4) and Beta(1, 1) raised true positives but produced "much more FalsePositive". Ryan Epp (13th, RFCx) used Beta(5, 5), and Nikita Babych (1st, BirdCLEF+ 2025) listed low Beta mixup weights as not working. Our reading: one-label classification contests tolerated a small $\alpha$; detection contests with overlapping species preferred real blends.

### Why audio wants union labels

Now the bioacoustics twist. Two friends talking at once are not heard as 60% of one and 40% of the other: you hear both, fully. Sound adds.

![A robin spectrogram plus a wren spectrogram make a mix in which both calls are visible; under it, classic mixup labels say robin 0.6 and wren 0.4, OR-mixup labels say robin 1 and wren 1](/imgs/blogs/kaggle-audio-augmentation-playbook-4.webp)

If both birds are audible, the right target is "robin present, wren present", so the bird teams replaced the weighted average with a union, an element-wise maximum:

$$
\tilde{y} = \max(y_a,\, y_b)
$$

The animation shows the difference as the weight moves.

<figure class="blog-anim">
<svg viewBox="0 0 760 470" role="img" aria-label="Mixup in motion: a robin and a wren spectrogram slide into one mix while lambda sweeps from 0.2 to 0.8; classic target bars follow lambda, OR-mixup bars stay at 1" aria-labelledby="kaa1-t kaa1-d" style="width:100%;height:auto;max-width:860px">
<title id="kaa1-t">Mixup in motion: classic labels follow lambda, OR-mixup labels stay at one</title>
<desc id="kaa1-d">A robin spectrogram and a wren spectrogram slide together into one mix while a lambda marker sweeps between 0.2 and 0.8. The classic mixup target bars change with lambda (robin equals lambda, wren equals one minus lambda); the OR-mixup target bars stay at one for both birds. Synthetic illustration.</desc>
<style>
.kaa1-fr{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.kaa1-mix{fill:var(--surface,#f3f4f6);stroke:var(--text-secondary,#6b7280);stroke-width:1.5;stroke-dasharray:6 4}
.kaa1-rob{fill:none;stroke:var(--accent,#6366f1);stroke-width:3.5;stroke-linecap:round}
.kaa1-wre{fill:none;stroke:#d97706;stroke-width:3;stroke-linejoin:round}
.kaa1-t{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.kaa1-s{font:400 12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.kaa1-axis{stroke:var(--text-secondary,#6b7280);stroke-width:1.5}
.kaa1-ref{stroke:var(--border,#d1d5db);stroke-width:1.5;stroke-dasharray:4 4}
.kaa1-br{fill:var(--accent,#6366f1)}
.kaa1-bw{fill:#d97706}
.kaa1-bar{transform-box:fill-box;transform-origin:center bottom}
.kaa1-dot{fill:var(--accent,#6366f1)}
@keyframes kaa1-a{0%,10%{transform:translate(-220px,-100px)}50%,100%{transform:translate(0,0)}}
@keyframes kaa1-b{0%,10%{transform:translate(-220px,130px)}50%,100%{transform:translate(0,0)}}
@keyframes kaa1-lam{0%{transform:translateX(-160px)}100%{transform:translateX(80px)}}
@keyframes kaa1-r{0%{transform:scaleY(.3333)}100%{transform:scaleY(1.3333)}}
@keyframes kaa1-w{0%{transform:scaleY(2)}100%{transform:scaleY(.5)}}
.kaa1-ga{animation:kaa1-a 10s ease-in-out infinite alternate}
.kaa1-gb{animation:kaa1-b 10s ease-in-out infinite alternate}
.kaa1-gl{animation:kaa1-lam 10s ease-in-out infinite alternate}
.kaa1-ar{animation:kaa1-r 10s ease-in-out infinite alternate}
.kaa1-aw{animation:kaa1-w 10s ease-in-out infinite alternate}
@media (prefers-reduced-motion:reduce){.kaa1-ga,.kaa1-gb,.kaa1-gl,.kaa1-ar,.kaa1-aw{animation:none}}
</style>
<text class="kaa1-t" x="30" y="24">A: robin, B: wren slide into one mix</text>
<text class="kaa1-s" x="30" y="42">synthetic spectrograms: time to the right, pitch up</text>
<rect class="kaa1-mix" x="250" y="150" width="200" height="110" rx="4"/>
<text class="kaa1-s" x="250" y="280">mix: both calls fully audible</text>
<g class="kaa1-ga">
<rect class="kaa1-fr" x="250" y="150" width="200" height="110" rx="4"/>
<path class="kaa1-rob" d="M268 226 Q280 214 300 238"/>
<path class="kaa1-rob" d="M318 226 Q330 214 350 238"/>
<path class="kaa1-rob" d="M368 226 Q380 214 400 238"/>
<path class="kaa1-rob" style="stroke-width:2;opacity:.6" d="M268 198 Q280 186 300 210"/>
<path class="kaa1-rob" style="stroke-width:2;opacity:.6" d="M318 198 Q330 186 350 210"/>
<path class="kaa1-rob" style="stroke-width:2;opacity:.6" d="M368 198 Q380 186 400 210"/>
</g>
<g class="kaa1-gb">
<rect class="kaa1-fr" x="250" y="150" width="200" height="110" rx="4"/>
<polyline class="kaa1-wre" points="272,178 282,166 292,178 302,166 312,178 322,166 332,178 342,166 352,178 362,166 372,178 382,166 392,178 402,166 412,178 422,166 432,178"/>
</g>
<text class="kaa1-t" x="238" y="66">A</text>
<text class="kaa1-t" x="238" y="296">B</text>
<line class="kaa1-axis" x1="60" y1="430" x2="460" y2="430"/>
<text class="kaa1-s" x="56" y="452">0</text>
<text class="kaa1-s" x="456" y="452">1</text>
<text class="kaa1-s" x="130" y="452">0.2</text>
<text class="kaa1-s" x="370" y="452">0.8</text>
<text class="kaa1-t" x="476" y="435">λ: weight of A</text>
<g class="kaa1-gl">
<circle class="kaa1-dot" cx="300" cy="430" r="9"/>
<line class="kaa1-axis" x1="300" y1="412" x2="300" y2="421"/>
<text class="kaa1-t" x="294" y="406">λ</text>
</g>
<text class="kaa1-t" x="520" y="96">classic</text>
<text class="kaa1-t" x="650" y="96">OR-mixup</text>
<line class="kaa1-ref" x1="510" y1="140" x2="750" y2="140"/>
<text class="kaa1-s" x="496" y="144">1</text>
<line class="kaa1-axis" x1="510" y1="300" x2="750" y2="300"/>
<text class="kaa1-s" x="496" y="304">0</text>
<rect class="kaa1-br kaa1-bar kaa1-ar" x="520" y="204" width="40" height="96"/>
<rect class="kaa1-bw kaa1-bar kaa1-aw" x="575" y="236" width="40" height="64"/>
<rect class="kaa1-br" x="650" y="140" width="40" height="160"/>
<rect class="kaa1-bw" x="705" y="140" width="40" height="160"/>
<text class="kaa1-s" x="524" y="318">robin</text>
<text class="kaa1-s" x="580" y="318">wren</text>
<text class="kaa1-s" x="654" y="318">robin</text>
<text class="kaa1-s" x="710" y="318">wren</text>
<text class="kaa1-s" x="510" y="372">robin = λ</text>
<text class="kaa1-s" x="510" y="390">wren = 1 - λ</text>
<text class="kaa1-s" x="650" y="372">both = 1,</text>
<text class="kaa1-s" x="650" y="390">whatever λ is</text>
</svg>
<figcaption>Classic mixup's labels follow λ; OR-mixup's do not, because both birds stay audible.</figcaption>
</figure>

Illustrative toy, both targets for one pair:

```python
# Illustrative toy: labels for one mixed clip, robin (lambda 0.6) + wren
lam = 0.6
a = [1, 0, 0]  # robin
b = [0, 1, 0]  # wren
classic = [round(lam * x + (1 - lam) * y, 2) for x, y in zip(a, b)]
or_mix = [max(x, y) for x, y in zip(a, b)]
print("classic mixup target:", classic)
print("OR-mixup target:     ", or_mix)
```

```console
classic mixup target: [0.6, 0.4, 0.0]
OR-mixup target:      [1, 1, 0]
```

The union rule turns up under many names: "max of targets" (DimaBert UsuSani, 4th, Cornell 2020), "OR Mixup on waveforms" (KDL, 1st, BirdCLEF 2022), OR-mixup at probability 0.5 (Volodymyr, 1st, and griffith, 2nd, BirdCLEF 2023), max-label waveform mixup (volodymyr vialactea, 2nd, BirdCLEF+ 2025) and "Hard MixUp" (AfterParty, 23rd, G2Net).

**Sumix** (sum-mix) is the 2023 refinement. The MSU+YSDA+HSE team titled its BirdCLEF 2023 writeup "sumix augmentation did all the work" and finished 7th with it. Instead of one weight that splits the pie, each clip gets its own random gain (their parameters were `min_percent=0.3, max_percent=1.0`, applied with probability 1), the clips are summed, and the labels are scaled with the loudness the clip ended up at. Sumix spread fast: Team Unicorn (7th) and kapenon (8th, who found Sumix best among the mixups tried) used it in 2024, and at BirdCLEF+ 2025 H&K&Z (13th) reported "Sumix instead of mixup (+0.01)", one of the few clean head-to-head numbers in the whole series.

### Sum or splice

There is a second way to combine two clips: put them side by side in time instead of on top of each other.

![Two panels: on the left, clips A and B overlap across the whole 5-second window, each scaled by its own random gain; on the right, the first 3 seconds come from A and the last 2 from B](/imgs/blogs/kaggle-audio-augmentation-playbook-5.webp)

Splicing is **cutmix** in time (paste a time slice of one clip into another) or **concatmix** (join two clips). It fakes a new bird starting mid-window. Team Kefir, the BirdCLEF 2024 winner, kept "horizontal cutmix" and XY masking and dropped almost everything else; in RFCx, the 23rd-place team moved from "0.85x" to "0.88x" with time cutmix.

Splicing can fail where summing cannot: Team Epoch (247th, BirdCLEF 2024) dropped CutMix because it "cuts out calls", the same trap as a crop that misses the call.

Speech spliced for another reason. In Bengali.AI Speech Recognition 2023, qdv206 (2nd) and hanx (4th) concatenated two augmented utterances, and DarioAr (10th) showed about 80% of the data as pairs while keeping singles "to prevent hallucinations".

## Background noise: synthetic colour or the real thing

The cheapest way to fake a noisy forest is to add synthetic noise. Teams used three colours, named by how their energy tilts with pitch.

![Power against frequency on a log axis: white noise flat, pink noise falling 3 dB per octave, brown noise falling 6 dB per octave, and an illustrative real rainforest background with a bump in the insect band](/imgs/blogs/kaggle-audio-augmentation-playbook-6.webp)

White noise is flat, a hiss; pink noise falls as $1/f$ (3 dB per octave), like steady rain; brown noise falls as $1/f^2$ (6 dB per octave), a rumble. All three are smooth. A real forest is lumpy: insects in a narrow band, rain in bursts. That difference decides most of the evidence below.

The quantity that sets "how much noise" is the signal-to-noise ratio, SNR, measured in decibels:

$$
\mathrm{SNR}_{\mathrm{dB}} = 20 \log_{10} \frac{\mathrm{RMS}_{\mathrm{call}}}{\mathrm{RMS}_{\mathrm{bg}}}, \qquad g = \frac{\mathrm{RMS}_{\mathrm{call}}}{\mathrm{RMS}_{\mathrm{bg}} \cdot 10^{\mathrm{SNR}/20}}
$$

RMS (root mean square) is average loudness and $g$ is the gain applied to the background; every 20 dB is a factor of 10. Illustrative toy for the next figure:

```python
# Illustrative toy: scale a background so the call sits at a chosen SNR
import math
call_rms, noise_rms = 0.20, 0.05          # illustrative loudness of the two clips
for snr_db in (20, 10, 0):
    gain = call_rms / (noise_rms * 10 ** (snr_db / 20))
    print(f"SNR {snr_db:>2} dB -> multiply background by {gain:.2f}"
          f" (background RMS {noise_rms * gain:.3f} vs call {call_rms})")
```

```console
SNR 20 dB -> multiply background by 0.40 (background RMS 0.020 vs call 0.2)
SNR 10 dB -> multiply background by 1.26 (background RMS 0.063 vs call 0.2)
SNR  0 dB -> multiply background by 4.00 (background RMS 0.200 vs call 0.2)
```

![The same call mixed with background at 20, 10 and 0 dB SNR: obvious at 20 dB, visible at 10 dB, nearly buried at 0 dB](/imgs/blogs/kaggle-audio-augmentation-playbook-7.webp)

Typical ranges: 5 to 20 dB (LeonShangguan, 2nd, BirdCLEF 2022), 5 to 30 dB (qdv206, 2nd, Bengali).

The alternative is **recorded background**: habitat audio with no target sound in it. Is this a Pigeon? (3rd, Cornell 2020) cut bird-free parts of the example test audio, the 2nd-place BirdCLEF 2021 team used no-call soundscape parts, Volodymyr (1st, 2023) used no-call regions of Zenodo soundscapes, and the Bengali teams used MUSAN, a public music, speech and noise set.

The evidence says real background wins when it matches the test habitat, and synthetic colour often adds nothing. Volodymyr's 2023 log kept Zenodo no-call background and listed ESC-50 (public environmental sounds), the 2021 noise set and coloured noise as not working, with no numbers. Iafoss reported 0.7231 / 0.6401 with soundscape plus pink noise and 0.7598 / 0.6486 with Rainforest noise, both scores higher with the real recordings. MSU+YSDA+HSE (7th) and anonamename (6th) in 2023, and tennogh (2nd), riesentots (13th) and Nakamatsu Bird Lab (32nd) in 2026, all listed background noise as not working. By 2026 teams had a better target-domain source: pseudo-labelled soundscapes, the topic of [*Pseudo-labelling and distillation for audio*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation).

Noise also costs precision: Niw (2nd, Cornell 2020) and Kramarenko Vladislav (5th, BirdCLEF 2021) both wrote that it "increases recall, but reduces precision". Our explanation: a model trained to dig calls out of noise also finds calls in noise that has none.

## Masking stripes: SpecAugment

SpecAugment comes from speech recognition. Think of a jigsaw with a few pieces missing: you still see the picture. Mechanically, you blank vertical stripes (time masks) and horizontal stripes (frequency masks) of the spectrogram.

![A spectrogram with two vertical time stripes and one horizontal frequency stripe blanked; the frequency stripe covers the whole band of a narrow call, removing the only evidence](/imgs/blogs/kaggle-audio-augmentation-playbook-8.webp)

The parameters are a count and a maximum width. Ruslan Baikulov (1st, Freesound 2019) used `num_mask=2, freq_masking=0.15, time_masking=0.20` at probability 0.5. Volodymyr (1st, BirdCLEF 2023) used at most 3 frequency stripes of at most 10 bins and 3 time stripes of at most 20 frames, each at probability 0.3. kapenon (3rd, BirdCLEF+ 2026) used one frequency mask and two time masks, each at most 10 wide.

Masking has the most split verdicts. Kakapoo (11th, BirdCLEF 2022) said SpecAugment "worked really well"; the art of ensemble (2nd, Freesound 2019), MSU+YSDA+HSE (7th, 2023) and Vasiliy Kotov (21st, RFCx) said it did not, OUmed (4th, Freesound 2019) dropped time masking, and Aphysict's (9th, 2024) one masked model overfit.

The callout is our explanation: a bird call often sits in a narrow band, and a frequency mask on that band removes the only evidence while the label still says "present". Broadband sounds such as speech survive it. In speech, masking stayed standard: in Brain-to-text '25, a contest decoding speech from neural recordings, the BIT team (3rd) masked during pretraining and removed time masking at fine-tuning because pretraining "with extensive data augmentations has already mitigated overfitting".

## Pitch, speed, EQ and reverb

The last family reshapes the sound: the same song on a fast record player, a cheap speaker, or from the next room.

![Four variants of one call: pitch shifted up 2 semitones, stretched to 0.8 times speed, randomly equalised with some bands fainter, and smeared by reverb like a distant bird](/imgs/blogs/kaggle-audio-augmentation-playbook-9.webp)

**Pitch shift** moves the call up or down: $k$ semitones multiply every frequency by ${2^{k/12}}$, so +2 semitones is about 12% higher. **Time stretch** changes speed without changing pitch. Emilia_NTU (5th, Freesound 2018) did both offline, pitch by plus or minus 1 and 2 semitones and stretch by 0.9 to 1.1, and wrote that the augmentation "improves the performance of the algorithm" without a number. In speech, Thomas O'Malley (2nd, TF Speech Commands) used vocal tract length perturbation (VTLP, a warp of the frequency axis that imitates longer or shorter vocal tracts) and found "the greatest benefit using the same VTLP factor within a batch". qdv206 (2nd, Bengali) stretched speech 0.8 to 2.0 times at probability 0.5.

Pitch shift has a specific risk for birds, our reading: many species are told apart partly by pitch, so a large shift can turn one species into another. UEMU & slime (3rd, BirdCLEF 2022) listed pitch-shift as not working in both their CNN and SED models, and the 22nd-place Bengali team saw pitch shift, time stretch and pixabay noise together push word error rate (lower is better) from 0.397 to 0.415.

**Random EQ** (turning some frequency bands up or down) fakes another microphone or air path: Volodymyr's "RandomFiltering" (2023), kapenon's 4 bands at minus 20 to 0 dB (2026), and Jiacheng Ma's dB filter, credited with "0.01+" (5th, 2026). Lowering the highs (Niw 2020, griffith 2023) fakes distance, because high frequencies die first in air.

**Reverb** fakes the smear of a distant call bouncing off trees. Lasseck (3rd, BirdCLEF 2023) convolved clips with reverb impulse responses with a 20% chance and a dry/wet mix of 0.2 to 1.0, reasoning in the decision log that soundscape birds are distant, so weaker, more reverberant and with attenuated highs compared with focal recordings. No number was reported for it.

## The evidence table

The matrix below is the bird's-eye view: 20 competitions down the side, six families across, a filled cell meaning at least one writeup in that competition used or tested the family.

![A matrix of 20 competitions by six augmentation families; column totals read crop or shift 16 of 20, mixing 15, synthetic noise 11, recorded background 11, masking 13, pitch, speed, gain, EQ or reverb 14; the two text-normalization rows are empty](/imgs/blogs/kaggle-audio-augmentation-playbook-10.webp)

The table below lists every writeup in the series banks that gives a verdict on an augmentation: a number, a "worked", or a "did not work". Teams that used an augmentation without judging it are counted in the matrix, not here. Ranks are final private leaderboard ranks.

| Competition | Team (rank) | What they did | Reported effect |
| --- | --- | --- | --- |
| Whale Detection 2013 | Daniel Nouri (6th) | random spectrogram patches | "to fight overfitting"; no delta reported |
| ICML Whale Redux 2013 | Daniel Nouri (3rd) | random 100 by 100 crop, mixing of cases | "pretty important to avoid overfitting"; no delta reported |
| MLSP Birds 2013 | Maxim Milakov (4th) | cyclic time roll up to 8 units | no delta reported |
| NIPS4B Birds 2013 | Maxim Milakov (5th) | time roll up to 8, frequency shift up to 3 | no delta reported |
| TF Speech Commands 2018 | Thomas O'Malley (2nd) | time stretch, VTLP | same VTLP factor per batch "the greatest benefit"; mixup listed as not working |
| TF Speech Commands 2018 | Little Boat (3rd) | gain 75 to 125%, up to 2 noise sounds, time shift | no delta reported |
| TF Speech Commands 2018 | GREAT@SHU (7th) | waveform mixup, alpha 2, 4, 6 tried | alpha "2 works best" |
| Freesound 2018 | Cochlear.ai (1st) | mixup Beta(0.4, 0.4), lambda above 0.5, scale aug | no delta reported |
| Freesound 2018 | Emilia_NTU (5th) | pitch shift, time stretch, mixup, random erasing | "improves the performance"; no number |
| Freesound 2018 | Gyat (21st) | mixup tested | hurt: 0.907 with vs 0.915 without (private) |
| Freesound 2019 | Ruslan Baikulov (1st) | RandomResizedCrop, SpecAugment, MixUp | crop "helps a lot", mixup "beneficial"; no numbers |
| Freesound 2019 | the art of ensemble (2nd) | mixup, random 5 s crop | "SpecAugment didn't work for us" |
| Freesound 2019 | OUmed (4th) | slicing, mixup, frequency masking, gain | resizing, warping, time masking, white noise "don't work" |
| Freesound 2019 | 4 people (9th) | SpecAugment, flips | horizontal flip "decreased CV" |
| Cornell Birdcall 2020 | Niw (2nd) | mix 1 to 3 files, non-bird sounds, coloured noise, lowered highs | noise "increases recall, but reduces precision" |
| Cornell Birdcall 2020 | Is this a Pigeon? (3rd) | real background, mixup p 0.5, improved crops | crops 0.617 to 0.620 |
| Cornell Birdcall 2020 | DimaBert UsuSani (4th) | gain, background, low cut, max-label mixup | augmentations "boosted performance (~2%)" |
| Cornell Birdcall 2020 | 17th place | mixup Beta(8, 8) | Beta(0.4, 0.4) and (1, 1) gave "much more FalsePositive" |
| RFCx 2021 | SidChin (3rd) | coloured noise, reverb, stretch | distractor-species noise, rain and plane sounds did not work |
| RFCx 2021 | Ryan Epp (13th) | log-mel mixup, 60%, Beta(5, 5), OR labels | 0.906 to 0.940 public; waveform mixup did not work |
| RFCx 2021 | Some Team Name (23rd) | time cutmix | 0.85x to 0.88x |
| BirdCLEF 2021 | Iafoss (18th) | max-label mixup, pink noise, Rainforest noise | 0.7231 / 0.6401 to 0.7598 / 0.6486 with Rainforest noise |
| BirdCLEF 2021 | teyo (66th) | modified mixup | +0.02 public LB |
| G2Net 2021 | KDL (1st) | shifts, masks, channel shuffle early | final models none: augmentation "negatively affected CV" |
| G2Net 2021 | NVIDIA KAGRA (8th) | zebra mixup (alternate samples) | +0.001 |
| BirdCLEF 2022 | UEMU & slime (3rd) | mixup, background, SpecAugment, cutmix | mixup "the most impactful"; cutmix "just a little"; pitch shift did not work |
| BirdCLEF 2022 | Kakapoo (11th) | SpecAugment | "worked really well"; waveform aug and ff1010 background did not |
| BirdCLEF 2022 | Node (50th) | noise augs, mixup p 0.25 | noise lowered CV but raised public |
| BirdCLEF 2023 | Volodymyr (1st) | OR-mixup, Zenodo no-call background, RandomFiltering, SpecAug | ESC-50, 2021 noise, coloured noise did not work; no numbers |
| BirdCLEF 2023 | griffith (2nd) | more background noise; OR-mixup | background: CV -0.0026, public +0.0021, private +0.0046; OR-mixup: CV -0.0043, public +0.0041, private +0.0009 |
| BirdCLEF 2023 | adsr (3rd) | reverb 20%, dry/wet 0.2 to 1.0 | no delta reported |
| BirdCLEF 2023 | MSU+YSDA+HSE (7th) | sumix, concatmix, mixup, cutmix | "sumix did all the work"; background, coloured noise, SpecAugment did not work |
| BirdCLEF 2023 | Aphysict (12th) | FilterAugment vs low-pass | better on public, worse on private |
| Bengali 2023 | qdv206 (2nd) | stretch, room simulation, MUSAN and DNS noise, SpecAugment | no delta reported |
| Bengali 2023 | neilus (14th) | white noise only | +0.001 LB; other noises did not help |
| Bengali 2023 | 22nd place | noise, pitch shift, time stretch | hurt: WER 0.397 to 0.415 |
| BirdCLEF 2024 | Team Kefir (1st) | random segment, XY masking, time cutmix | mixup, noise, blur, flip, 1D augs did not work |
| BirdCLEF 2024 | Aphysict (9th) | cutmix, mixup; masks on one model | the masked model overfit |
| BirdCLEF 2024 | Team Epoch (247th) | 1D mixup, CutMix | 1D mixup about +0.03; CutMix "cuts out calls" |
| BirdCLEF+ 2025 | Nikita Babych (1st) | mixup p 0.5 on raw audio | low Beta mixup weights did not work |
| BirdCLEF+ 2025 | volodymyr vialactea (2nd) | mixup, background, SpecAug, RandomFiltering | turning off filter and SpecAug: slightly better CV, worse LB; kept |
| BirdCLEF+ 2025 | yokuyama & RihanPiggy (7th) | mixup variants | insect-only mixup hurt private |
| BirdCLEF+ 2025 | H&K&Z (13th) | sumix instead of mixup | +0.01 |
| Brain-to-text 2025 | BIT (3rd) | masking in pretraining | time masking removed at fine-tune; no delta reported |
| BirdCLEF+ 2026 | tennogh (2nd) | waveform mixup, masking | background noise did not work |
| BirdCLEF+ 2026 | 4th place team | removing spectrum aug, mel mixup, LSS upsampling | 0.897 to 0.910 |
| BirdCLEF+ 2026 | Jiacheng Ma (5th) | dB filter aug, mixup, gain | filter "0.01+"; augmentations about 30% of total gain |
| BirdCLEF+ 2026 | riesentots (13th) | mel mixup, coloured noise, gain | background noise did not work |

That is 48 rows from 18 of the 20 competitions; the two text-normalization contests had no audio to augment. Read the "Reported effect" column alone and four things stand out. Mixing collects most of the positive numbers. Recorded or synthetic background collects most of the "did not work" lines after 2022. Masking and pitch shift are split. And the numbers are small: the largest clean gain is Epp's +0.034, and several entries are the size of leaderboard noise.

## Where augmentation won, and where it failed

The most instructive numbers in the series come from griffith's BirdCLEF 2023 paper, because it reports cross-validation (CV, the team's own held-out score) and both leaderboards for every step of the recipe.

![Change versus baseline, in thousandths, for CV, public and private scores across five recipe steps: adding background noise and OR-mixup lowers CV while raising public and private](/imgs/blogs/kaggle-audio-augmentation-playbook-11.webp)

More background noise moved CV from 0.86741 to 0.86484 (down 0.0026) while public rose 0.0021 and private 0.0046; OR-mixup cut CV by another 0.0043 while public rose 0.0041 and private 0.0009. Trusting CV would have rejected both. Our reading: a CV built from clean focal recordings rewards a model specialised to them. Node (50th, BirdCLEF 2022) saw the same thing ("noise augs lowered CV but raised Public"), and volodymyr vialactea (2nd, BirdCLEF+ 2025) logged the mirror image: turning off RandomFiltering and SpecAugment gave "slightly better CV, worse LB", so they kept the augmentations with the line "don't make life easier for the model". How to build a validation set that does not fool you this way is the subject of [*Validation and CPU inference for audio competitions*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference).

![Horizontal bars of every reported augmentation effect, each in its own competition's metric: gains from +0.001 to +0.034 in green, and losses including Freesound 2018 mixup, Bengali noise plus pitch plus stretch, and BirdCLEF+ 2026 4th place where removing augmentation helped, in red](/imgs/blogs/kaggle-audio-augmentation-playbook-12.webp)

The failures cluster in three situations, each reported by the team that hit it:

1. **Strong models and data no longer needed the regularisation.** KDL (1st, G2Net) dropped all augmentation; Team Kefir won BirdCLEF 2024 after listing mixup, noise and flips as failures; the BirdCLEF+ 2026 4th-place team went from 0.897 to 0.910 by removing spectrum augmentation, mel mixup and LSS upsampling together (a combined change).
2. **The augmentation fought the label.** CutMix that "cuts out calls", crops on weak labels, masks over narrow calls, insect-only mixup that hurt private (yokuyama & RihanPiggy, 7th, 2025).
3. **The fake did not resemble the test.** Distractor species and rain in RFCx (SidChin, 3rd), pixabay noise in Bengali (22nd), ESC-50 and coloured noise in BirdCLEF 2023, heavy background music in Bengali (DT_shakeup, 11th).

Where augmentation clearly won, it matched a real feature of the test audio: overlap, habitat or channel. Jiacheng Ma's split of the 5th-place 2026 gains, "Distillation(50%), various data augmentations(30%), model architecture(20%)", is a fair summary of where the family sits by the end of the series: real, but never the main event.

## How to choose

![A decision tree starting from what differs between training clips and test audio, with five branches: overlapping sources to sum-style union mixing, recordable background to real background at random SNR, distance or channel to EQ, low-pass and reverb, speech to speed perturbation, room simulation and noise at 5 to 30 dB with SpecAugment, and train close to test to light crops, shifts and masks; all branches end in validating on target-like data](/imgs/blogs/kaggle-audio-augmentation-playbook-13.webp)

Our synthesis of the evidence:

1. **Write down the gap first.** Every augmentation should name the gap it fakes; if it cannot, skip it.
2. **Several sources at once in the test audio? Use sum-style mixing with union labels.** Waveform mixing at probability 0.5 to 1 was used by the BirdCLEF winners of 2022, 2023 and 2025 (Team Kefir in 2024 is the exception). Try sumix next (+0.01 for H&K&Z); prefer a large $\alpha$ if false positives hurt.
3. **Can you record the test habitat without targets? Inject that, at a random SNR.** No-call soundscape segments beat ESC-50 and coloured noise where compared; watch precision.
4. **Test audio farther away, or from another device?** Random EQ, lowered highs, reverb; expect about 0.01 at best.
5. **Speech with new speakers and rooms?** Speed perturbation, room simulation, MUSAN or DNS noise at 5 to 30 dB, and SpecAugment, lighter for spontaneous speech than read speech, as qdv206 did.
6. **Training data already looks like the test?** Keep it light: crops, shifts, mild masking (KDL, Team Kefir).
7. **Be careful with pitch shift for species, frequency masks for narrow calls, and splices for short calls.** Each can erase the evidence while the label stays.
8. **Judge on target-like validation, never on augmented-train CV.** griffith's ablation is the warning: the augmentations that raised private lowered CV.

## References

**Competitions**

- [Marinexplore and Cornell Whale Detection Challenge (2013)](https://www.kaggle.com/competitions/whale-detection-challenge)
- [ICML 2013 Whale Challenge, Right Whale Redux](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux)
- [MLSP 2013 Bird Classification Challenge](https://www.kaggle.com/competitions/mlsp-2013-birds)
- [Multi-label Bird Species Classification, NIPS 2013](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013)
- [TensorFlow Speech Recognition Challenge](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge)
- [Freesound General-Purpose Audio Tagging (2018)](https://www.kaggle.com/competitions/freesound-audio-tagging)
- [Freesound Audio Tagging 2019](https://www.kaggle.com/competitions/freesound-audio-tagging-2019)
- [Cornell Birdcall Identification](https://www.kaggle.com/competitions/birdsong-recognition)
- [Rainforest Connection Species Audio Detection](https://www.kaggle.com/competitions/rfcx-species-audio-detection)
- [BirdCLEF 2021](https://www.kaggle.com/competitions/birdclef-2021), [BirdCLEF 2022](https://www.kaggle.com/competitions/birdclef-2022), [BirdCLEF 2023](https://www.kaggle.com/competitions/birdclef-2023), [BirdCLEF 2024](https://www.kaggle.com/competitions/birdclef-2024), [BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025), [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)
- [G2Net Gravitational Wave Detection](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection)
- [Bengali.AI Speech Recognition](https://www.kaggle.com/competitions/bengaliai-speech)
- [Brain-to-text '25](https://www.kaggle.com/competitions/brain-to-text-25)

**Writeups, by competition and rank**

- Whale 2013, Daniel Nouri (6th): [discussion 4156](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156)
- ICML Whale Redux 2013, Daniel Nouri (3rd): [discussion 4871](https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871)
- MLSP 2013, Maxim Milakov (4th): [discussion 5457](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457)
- NIPS4B 2013, Maxim Milakov (5th): [discussion 6383](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383)
- TF Speech Commands: [Thomas O'Malley (2nd)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715), [Little Boat (3rd)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722), [GREAT@SHU (7th)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730)
- Freesound 2018: [Gyat (21st)](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/62422); Cochlear.ai (1st), CPJKU (2nd), Surrey CVSSP (3rd) and Emilia_NTU (5th) via their DCASE 2018 technical reports, summarised in [the Freesound 2018 post](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
- Freesound 2019: [Ruslan Baikulov (1st)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924), [the art of ensemble (2nd)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815), [OUmed (4th)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440)
- Cornell Birdcall 2020: [Niw (2nd)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution), [Is this a Pigeon? (3rd)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution), [DimaBert UsuSani (4th)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution), [17th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process)
- RFCx: [Ryan Epp (13th)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/ryan-epp-13th-place-solution-mean-co-teachers-and-), [Some Team Name (23rd)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/some-team-name-23rd-place-solution-supervised-cont)
- BirdCLEF 2021: [Iafoss (18th)](https://www.kaggle.com/competitions/birdclef-2021/writeups/just-do-it-part-of-the-18th-place-solution-iafoss-), [teyo](https://www.kaggle.com/competitions/birdclef-2021/writeups/teyo-68-place-solution)
- G2Net: [KDL (1st)](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part), [NVIDIA KAGRA (8th)](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part)
- BirdCLEF 2022: [UEMU & slime (3rd)](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution), [Kakapoo (11th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/kakapoo-11th-place-solution), [Node (50th)](https://www.kaggle.com/competitions/birdclef-2022/writeups/node-50th-place-solution)
- BirdCLEF 2023: [Volodymyr (1st)](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y), [griffith (2nd)](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), [adsr (3rd)](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-), [atfujita (4th)](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation), [anonamename (6th)](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c), [MSU+YSDA+HSE (7th)](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d), [Aphysict (12th)](https://www.kaggle.com/competitions/birdclef-2023/discussion/412768)
- Bengali.AI Speech: [qdv206 (2nd)](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution), [neilus (14th)](https://www.kaggle.com/competitions/bengaliai-speech/writeups/neilus-14th-place-solution-for-the-bengali-ai-spee), [22nd place](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448119)
- BirdCLEF 2024: [Team Kefir (1st)](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution), [Aphysict (9th)](https://www.kaggle.com/competitions/birdclef-2024/writeups/aphysict-9th-place-recap), [Team Epoch](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-epoch-team-epoch-best-working-notes)
- BirdCLEF+ 2025: [Nikita Babych (1st)](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n), [volodymyr vialactea (2nd)](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab), [H&K&Z (13th)](https://www.kaggle.com/competitions/birdclef-2025/writeups/h-k-z-13rd-solution-for-birdclef-2025)
- BirdCLEF+ 2026: [tennogh (2nd)](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a), [4th place team](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution), [Jiacheng Ma (5th)](https://www.kaggle.com/competitions/birdclef-2026/writeups/5th-place-solution-both-are-all-you-need), [riesentots (13th)](https://www.kaggle.com/competitions/birdclef-2026/writeups/13th-solution)

**Papers and other sources**

- Zhang, Cisse, Dauphin and Lopez-Paz, [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412) (2017)
- Park et al., [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779) (2019)
- Jaitly and Hinton, [Vocal Tract Length Perturbation (VTLP) improves speech recognition](https://www.cs.toronto.edu/~hinton/absps/perturb.pdf) (2013)
- Snyder, Chen and Povey, [MUSAN: A Music, Speech, and Noise Corpus](https://arxiv.org/abs/1510.08484) (2015)
- Piczak, [ESC: Dataset for Environmental Sound Classification](https://github.com/karolpiczak/ESC-50) (ESC-50)
- BIT team (Brain-to-text '25, 3rd), [arXiv 2511.21740](https://arxiv.org/abs/2511.21740)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [How Kaggle audio competitions work: from whale calls to soundscapes](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Weak labels and SED heads](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads)
- [Pseudo-labelling and distillation for audio](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation)
- [Validation and CPU inference for audio competitions](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference)
