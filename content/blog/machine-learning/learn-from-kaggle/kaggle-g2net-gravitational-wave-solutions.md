---
title: "Kaggle G2Net Gravitational Wave Detection: not audio, solved like audio"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 24 published writeups from G2Net Gravitational Wave Detection (2021): two seconds of noise from three detectors, a black-hole chirp hidden in half of them, and the fight between CQT spectrogram CNNs and 1D CNNs on the raw signal. Plus a footnote on the 2023 continuous-wave sequel, which was won without machine learning."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "gravitational-waves", "signal-processing", "1d-cnn", "cqt", "whitening", "synthetic-data", "pseudo-labeling"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** G2Net Gravitational Wave Detection (June 30 to September 29, 2021, 1,219 teams, USD 15,000) handed out two-second recordings from three gravitational-wave detectors and asked one question per recording: is there a black-hole merger "chirp" hidden in this noise? The data was simulated, the chirps were almost never visible by eye, and the metric was ROC AUC. Most of the field did what audio had taught it: turn the signal into a spectrogram (the CQT) and fine-tune an ImageNet CNN. **KDL won (private AUC 0.88538, 0.0024 clear of second) by doing the opposite**: 1D CNNs reading the filtered raw signal, one encoder per detector, fused by a ResNet34, pretrained for 200 epochs on millions of samples they generated after realising "everything in the data was generated." **The lesson:** a picture of a signal is a choice, and when the evidence lives in phase and timing between sensors, a fixed picture throws some of it away.

The recipe strip is the series' running summary, filled with the winner's choices. Compare it with the Freesound posts: the **Front end** slot, "log-mel spectrogram" for four years, holds no spectrogram at all.

![Rank 1 recipe strip: six slots from front end to inference, with KDL's choices for G2Net 2021](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-2.webp)

**24 writeups found, all covered**: ten get full sections (ranks 1 to 8, 10 and 11, because rank 9 published nothing), the other fourteen a technique paragraph each. The 2023 sequel gets a short footnote with its top 3. New to spectrograms? Read [*representing sound: waveforms, spectrograms and perception*](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) first; the series opener [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) covers CSV-upload competitions and the metric zoo.

## 1. The task by ear

Drop a heavy stone in a pond and a cork far away bobs as the ripple passes. Two black holes spiralling into each other are the stone, space is the pond, and a **gravitational wave** is the ripple: it stretches one direction of space and squeezes the other by a fraction far smaller than a proton across 4 km.

The cork is an **interferometer**, an L-shaped instrument with two 4 km arms and a laser that notices when one arm gets longer than the other. The measured stretch is called **strain**. G2Net used three: LIGO Hanford, LIGO Livingston and Virgo, "simulated gravitational wave measurements from a network of 3 gravitational wave interferometers".

Why is this in an audio series? As the black holes spiral inward they orbit faster, so the wave rises in **pitch** and **loudness** together until they merge, then stops. Through a speaker it is a short upward "whoop", and physicists call it a **chirp**, like birders. Each sample is 2 seconds "sampled at 2,048 Hz", so 4,096 numbers per detector and a ${3 \times 4096}$ array per example. A pitch-rising sound inside a hiss: the Freesound and BirdCLEF toolkit applies almost unchanged.

![Sound card: a training sample with label 1 and a test sample, each as three noisy detector traces and a time-pitch picture, with the faint rising chirp circled; synthetic signals](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-1.webp)

Read the sound card top to bottom. **The three wiggly traces** are raw strain, one per detector, and they look like pure noise; the data page warns that "in nearly all cases ... these signals are not visible by eye in the time series". **The time-pitch picture** below (time to the right, pitch up, darkness = loudness) sometimes shows a faint curve rising to the right after cleaning: that is the chirp. **Train versus test** look the same, unlike every other post in this series, because they are the same: 3rd place's adversarial validation (a classifier trained to tell train from test) "gave 0.5 AUC = train and test data are indistinguishable". There is no domain shift. The fight is entirely about signal-to-noise ratio.

The label is one bit: `target=1` means noise plus a simulated binary black hole signal, `target=0` noise only. The fifteen physical parameters of each merger (masses, sky position, distance, spins, orientation, polarisation, arrival time, phase) were "randomised according to astrophysically motivated prior distributions" and not provided. Submissions were a CSV with one probability per test `id`, five per day.

## 2. What made it hard: the SNR wall

**Signal-to-noise ratio (SNR)** is how loud the thing you want is compared with the hiss: a friend in a quiet room is high SNR, the same friend across a stadium is low. For gravitational waves the useful version is the **integrated SNR**, the evidence for the chirp summed over its whole duration. The data page gives the rule of thumb: detectable above an integrated SNR of about 8.

The simulators did not stop at 8. Parameters came from astrophysical priors, so many mergers were far away or badly oriented and their SNR was tiny. Those positives are, physically, noise. KDL: "quite a lot of our samples are indistinguishable from noise (if noise present) by SNR". That is why the whole top 10 sits between 0.881 and 0.886 AUC: the ceiling is set by physics, not by architecture.

![A synthetic chirp rising in pitch and loudness to the merger, then the same chirp added to detector noise at a high and a low signal-to-noise ratio; at the low setting it vanishes](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-3.webp)

Two more things shaped the winning solutions. **The noise is coloured**: enormous at low pitch (seismic rumble shaking the mirrors), with sharp lines at particular frequencies, like recording a violin next to a running truck. KDL: "the NN could not even start learning without filtering". **The evidence is spread across detectors**: a real wave reaches the three sites milliseconds apart and with different strengths. 3rd place: "GW is not just a signal of the specific shape, but rather a correlation in signal between multiple detectors." A chirp in one detector could be a glitch; the same chirp, correctly shifted, in two detectors is a detection.

<figure class="blog-anim">
<svg viewBox="0 0 760 330" role="img" aria-label="Three detector lanes, Hanford, Livingston and Virgo, carry faint noise. The same rising chirp appears first in Hanford, a few milliseconds later in Livingston, then in Virgo; the same shape, shifted, across detectors is a detection, while a blip in one lane only is probably a glitch. Timing illustrative." style="width:100%;height:auto;max-width:800px">
<style>
.g1-lbl{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.g1-note{font:12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.g1-cap{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);opacity:0}
.g1-noise{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:1;opacity:.45}
.g1-ch{fill:none;stroke:var(--accent,#6366f1);stroke-width:2.2;opacity:0}
.g1-mark{stroke:var(--accent,#6366f1);stroke-width:1.2;stroke-dasharray:4 4;opacity:0}
.g1-blip{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:1.8;opacity:0}
.g1-axis{stroke:var(--border,#d1d5db);stroke-width:1}
@keyframes g1-inH{0%,8%{opacity:0;transform:translateX(-30px)}16%,90%{opacity:1;transform:translateX(0)}100%{opacity:0;transform:translateX(0)}}
@keyframes g1-inL{0%,28%{opacity:0;transform:translateX(-30px)}36%,90%{opacity:1;transform:translateX(0)}100%{opacity:0;transform:translateX(0)}}
@keyframes g1-inV{0%,48%{opacity:0;transform:translateX(-30px)}56%,90%{opacity:1;transform:translateX(0)}100%{opacity:0;transform:translateX(0)}}
@keyframes g1-c1{0%,8%{opacity:0}12%,26%{opacity:1}30%,100%{opacity:0}}
@keyframes g1-c2{0%,28%{opacity:0}32%,46%{opacity:1}50%,100%{opacity:0}}
@keyframes g1-c3{0%,48%{opacity:0}52%,66%{opacity:1}70%,100%{opacity:0}}
@keyframes g1-c4{0%,68%{opacity:0}72%,92%{opacity:1}97%,100%{opacity:0}}
.g1-H{animation:g1-inH 14s ease-in-out infinite}
.g1-L{animation:g1-inL 14s ease-in-out infinite}
.g1-V{animation:g1-inV 14s ease-in-out infinite}
.g1-s1{animation:g1-c1 14s ease-in-out infinite}
.g1-s2{animation:g1-c2 14s ease-in-out infinite}
.g1-s3{animation:g1-c3 14s ease-in-out infinite}
.g1-s4{animation:g1-c4 14s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.g1-H,.g1-L,.g1-V{animation:none;opacity:1;transform:none}.g1-s1,.g1-s2,.g1-s3{animation:none;opacity:0}.g1-s4{animation:none;opacity:1}}
</style>
<text class="g1-note" x="740" y="24" text-anchor="end">timing illustrative, not to scale</text>
<line class="g1-axis" x1="120" y1="275" x2="740" y2="275"/>
<text class="g1-note" x="740" y="292" text-anchor="end">time →</text>
<text class="g1-lbl" x="16" y="95">Hanford</text>
<path class="g1-noise" d="M120 97.2 L124 94.8 L128 90.9 L132 90.9 L136 90.2 L140 92.6 L144 89.9 L148 86.8 L152 83.8 L156 89.6 L160 92.9 L164 94.9 L168 92.2 L172 91.7 L176 96.3 L180 92.4 L184 93.9 L188 94.9 L192 95.0 L196 90.5 L200 93.7 L204 93.2 L208 89.0 L212 92.3 L216 90.8 L220 88.2 L224 92.2 L228 91.0 L232 87.5 L236 92.0 L240 93.4 L244 93.7 L248 94.7 L252 88.0 L256 90.5 L260 90.7 L264 93.1 L268 91.5 L272 92.7 L276 90.5 L280 88.4 L284 90.8 L288 91.8 L292 89.1 L296 87.5 L300 88.6 L304 96.9 L308 95.2 L312 96.2 L316 92.2 L320 93.7 L324 96.7 L328 95.5 L332 95.1 L336 98.7 L340 93.3 L344 88.4 L348 90.7 L352 90.3 L356 92.6 L360 91.6 L364 90.3 L368 86.4 L372 88.5 L376 84.5 L380 83.0 L384 85.1 L388 83.3 L392 90.2 L396 94.9 L400 97.4 L404 95.6 L408 89.9 L412 89.6 L416 87.4 L420 87.7 L424 86.7 L428 86.2 L432 86.6 L436 88.1 L440 88.6 L444 89.8 L448 88.2 L452 92.0 L456 88.6 L460 90.6 L464 93.8 L468 90.1 L472 86.3 L476 90.5 L480 93.1 L484 90.6 L488 89.4 L492 88.6 L496 90.3 L500 88.5 L504 90.5 L508 89.4 L512 87.2 L516 90.1 L520 89.8 L524 88.7 L528 89.3 L532 91.1 L536 95.2 L540 89.6 L544 88.9 L548 87.9 L552 87.0 L556 87.5 L560 86.7 L564 86.8 L568 84.8 L572 88.5 L576 89.4 L580 88.3 L584 86.5 L588 88.3 L592 91.2 L596 86.7 L600 87.2 L604 87.2 L608 89.1 L612 90.9 L616 90.7 L620 95.3 L624 93.6 L628 92.3 L632 91.3 L636 85.0 L640 87.0 L644 83.6 L648 84.9 L652 82.2 L656 79.1 L660 79.2 L664 83.1 L668 83.7 L672 87.1 L676 87.0 L680 87.7 L684 87.4 L688 91.4 L692 96.5 L696 94.4 L700 95.8 L704 91.4 L708 91.9 L712 92.3 L716 92.9 L720 93.3 L724 98.6 L728 95.0 L732 92.7 L736 87.0 L740 83.0"/>
<text class="g1-lbl" x="16" y="165">Livingston</text>
<path class="g1-noise" d="M120 161.2 L124 155.4 L128 160.2 L132 160.0 L136 159.0 L140 160.3 L144 161.3 L148 160.4 L152 159.4 L156 158.7 L160 155.8 L164 156.0 L168 152.8 L172 153.8 L176 154.8 L180 156.0 L184 154.5 L188 157.5 L192 153.3 L196 153.7 L200 157.8 L204 161.7 L208 159.1 L212 158.4 L216 159.4 L220 157.8 L224 154.0 L228 158.5 L232 158.9 L236 159.7 L240 161.2 L244 158.9 L248 159.6 L252 151.6 L256 153.2 L260 157.9 L264 154.7 L268 155.6 L272 153.2 L276 150.1 L280 151.6 L284 154.0 L288 156.3 L292 157.4 L296 156.3 L300 156.2 L304 157.0 L308 158.8 L312 157.5 L316 158.1 L320 158.8 L324 160.2 L328 158.2 L332 158.5 L336 156.7 L340 156.4 L344 160.5 L348 164.0 L352 166.1 L356 163.8 L360 160.4 L364 168.8 L368 169.1 L372 164.4 L376 162.8 L380 160.0 L384 158.2 L388 157.2 L392 158.1 L396 153.8 L400 156.0 L404 155.0 L408 153.6 L412 156.3 L416 157.0 L420 159.3 L424 160.8 L428 157.2 L432 153.2 L436 158.9 L440 153.7 L444 154.5 L448 150.1 L452 154.3 L456 155.5 L460 157.3 L464 160.6 L468 160.9 L472 160.3 L476 159.3 L480 160.6 L484 160.7 L488 155.1 L492 156.7 L496 156.0 L500 156.9 L504 151.0 L508 156.7 L512 152.5 L516 152.7 L520 155.5 L524 157.2 L528 160.8 L532 159.4 L536 160.4 L540 163.5 L544 160.7 L548 159.8 L552 162.8 L556 160.8 L560 160.6 L564 160.0 L568 161.1 L572 162.2 L576 162.0 L580 161.2 L584 159.0 L588 162.5 L592 161.9 L596 161.6 L600 158.4 L604 156.5 L608 155.7 L612 158.3 L616 161.8 L620 163.7 L624 160.1 L628 161.5 L632 163.8 L636 160.1 L640 165.6 L644 159.6 L648 161.1 L652 162.3 L656 163.9 L660 158.7 L664 157.5 L668 159.9 L672 154.5 L676 158.2 L680 157.5 L684 156.3 L688 154.9 L692 154.4 L696 157.2 L700 161.9 L704 160.6 L708 161.2 L712 162.7 L716 164.3 L720 161.5 L724 161.3 L728 162.0 L732 162.3 L736 159.7 L740 160.4"/>
<text class="g1-lbl" x="16" y="235">Virgo</text>
<path class="g1-noise" d="M120 228.9 L124 230.8 L128 231.0 L132 227.0 L136 229.2 L140 234.7 L144 236.5 L148 236.1 L152 232.6 L156 229.1 L160 223.8 L164 229.2 L168 225.7 L172 224.1 L176 226.7 L180 233.0 L184 231.7 L188 229.9 L192 231.5 L196 230.2 L200 225.8 L204 233.2 L208 233.8 L212 228.5 L216 233.0 L220 230.8 L224 230.3 L228 226.6 L232 230.6 L236 232.0 L240 232.7 L244 233.7 L248 233.1 L252 235.0 L256 236.0 L260 237.4 L264 237.3 L268 237.5 L272 234.7 L276 241.7 L280 241.3 L284 236.5 L288 233.8 L292 231.1 L296 228.0 L300 231.7 L304 228.3 L308 228.8 L312 228.8 L316 230.5 L320 228.3 L324 227.4 L328 226.6 L332 230.3 L336 233.7 L340 233.1 L344 233.9 L348 231.1 L352 232.9 L356 237.7 L360 235.1 L364 231.5 L368 230.6 L372 227.9 L376 232.8 L380 232.4 L384 230.0 L388 231.0 L392 230.9 L396 229.2 L400 229.5 L404 227.9 L408 232.5 L412 232.3 L416 228.1 L420 228.5 L424 225.7 L428 227.8 L432 228.4 L436 225.5 L440 229.4 L444 228.3 L448 228.3 L452 228.2 L456 235.5 L460 231.7 L464 231.1 L468 229.1 L472 230.4 L476 226.8 L480 229.5 L484 228.9 L488 232.5 L492 233.5 L496 227.8 L500 228.5 L504 231.5 L508 234.7 L512 230.5 L516 226.5 L520 225.2 L524 227.5 L528 225.0 L532 231.2 L536 234.4 L540 235.6 L544 236.5 L548 231.0 L552 233.8 L556 234.6 L560 238.2 L564 235.4 L568 232.2 L572 231.0 L576 227.9 L580 227.3 L584 233.2 L588 233.4 L592 230.8 L596 229.5 L600 226.7 L604 225.2 L608 222.9 L612 225.6 L616 229.4 L620 226.0 L624 230.0 L628 230.2 L632 228.0 L636 230.0 L640 231.7 L644 234.2 L648 233.2 L652 231.5 L656 227.4 L660 230.7 L664 228.3 L668 227.3 L672 230.5 L676 227.6 L680 230.7 L684 230.3 L688 226.5 L692 229.3 L696 229.1 L700 231.0 L704 227.8 L708 223.8 L712 225.0 L716 225.8 L720 223.1 L724 226.2 L728 227.4 L732 224.0 L736 226.3 L740 231.8"/>
<path class="g1-ch g1-H" d="M330 90.0 L331 89.2 L332 88.4 L333 87.7 L334 87.1 L335 86.6 L336 86.2 L337 86.0 L338 86.0 L339 86.1 L340 86.5 L341 86.9 L342 87.5 L343 88.3 L344 89.1 L345 89.9 L346 90.8 L347 91.6 L348 92.4 L349 93.1 L350 93.6 L351 94.0 L352 94.2 L353 94.2 L354 94.0 L355 93.6 L356 93.0 L357 92.3 L358 91.5 L359 90.6 L360 89.7 L361 88.7 L362 87.8 L363 87.0 L364 86.3 L365 85.8 L366 85.5 L367 85.5 L368 85.6 L369 86.0 L370 86.5 L371 87.3 L372 88.2 L373 89.3 L374 90.4 L375 91.5 L376 92.5 L377 93.4 L378 94.2 L379 94.7 L380 95.1 L381 95.1 L382 94.9 L383 94.3 L384 93.6 L385 92.6 L386 91.4 L387 90.2 L388 88.9 L389 87.6 L390 86.5 L391 85.5 L392 84.7 L393 84.3 L394 84.2 L395 84.4 L396 85.0 L397 85.8 L398 87.0 L399 88.4 L400 89.9 L401 91.5 L402 93.0 L403 94.4 L404 95.5 L405 96.3 L406 96.7 L407 96.7 L408 96.2 L409 95.3 L410 94.1 L411 92.5 L412 90.7 L413 88.8 L414 86.9 L415 85.2 L416 83.8 L417 82.8 L418 82.3 L419 82.3 L420 82.9 L421 84.0 L422 85.6 L423 87.5 L424 89.8 L425 92.1 L426 94.3 L427 96.2 L428 97.7 L429 98.7 L430 99.0 L431 98.5 L432 97.3 L433 95.5 L434 93.2 L435 90.6 L436 87.8 L437 85.1 L438 82.8 L439 81.0 L440 80.0 L441 79.8 L442 80.6 L443 82.3 L444 84.8 L445 87.8 L446 91.2 L447 94.5 L448 97.5 L449 99.8 L450 101.2 L451 101.5 L452 100.6 L453 98.5 L454 95.5 L455 91.7 L456 87.7 L457 83.8 L458 80.4 L459 78.1 L460 77.1 L461 77.7 L462 79.7 L463 83.2 L464 87.6 L465 92.4 L466 97.1 L467 101.0 L468 103.5 L469 104.2 L470 102.9 L471 99.6 L472 94.7 L473 89.0 L474 83.2 L475 78.3 L476 75.2 L477 74.5 L478 76.5 L479 81.1 L480 87.5 L481 94.6 L482 101.1 L483 105.5 L484 106.8 L485 104.4 L486 98.5 L487 90.3 L488 81.6 L489 74.8 L490 72.0 L491 74.4 L492 81.9 L493 92.5 L494 102.9 L495 108.7 L496 106.8 L497 96.5 L498 81.9 L499 71.2 L500 73.7"/>
<line class="g1-mark g1-H" x1="500" y1="62" x2="500" y2="118"/>
<path class="g1-ch g1-L" d="M356 160.0 L357 159.2 L358 158.4 L359 157.7 L360 157.1 L361 156.6 L362 156.2 L363 156.0 L364 156.0 L365 156.1 L366 156.5 L367 156.9 L368 157.5 L369 158.3 L370 159.1 L371 159.9 L372 160.8 L373 161.6 L374 162.4 L375 163.1 L376 163.6 L377 164.0 L378 164.2 L379 164.2 L380 164.0 L381 163.6 L382 163.0 L383 162.3 L384 161.5 L385 160.6 L386 159.7 L387 158.7 L388 157.8 L389 157.0 L390 156.3 L391 155.8 L392 155.5 L393 155.5 L394 155.6 L395 156.0 L396 156.5 L397 157.3 L398 158.2 L399 159.3 L400 160.4 L401 161.5 L402 162.5 L403 163.4 L404 164.2 L405 164.7 L406 165.1 L407 165.1 L408 164.9 L409 164.3 L410 163.6 L411 162.6 L412 161.4 L413 160.2 L414 158.9 L415 157.6 L416 156.5 L417 155.5 L418 154.7 L419 154.3 L420 154.2 L421 154.4 L422 155.0 L423 155.8 L424 157.0 L425 158.4 L426 159.9 L427 161.5 L428 163.0 L429 164.4 L430 165.5 L431 166.3 L432 166.7 L433 166.7 L434 166.2 L435 165.3 L436 164.1 L437 162.5 L438 160.7 L439 158.8 L440 156.9 L441 155.2 L442 153.8 L443 152.8 L444 152.3 L445 152.3 L446 152.9 L447 154.0 L448 155.6 L449 157.5 L450 159.8 L451 162.1 L452 164.3 L453 166.2 L454 167.7 L455 168.7 L456 169.0 L457 168.5 L458 167.3 L459 165.5 L460 163.2 L461 160.6 L462 157.8 L463 155.1 L464 152.8 L465 151.0 L466 150.0 L467 149.8 L468 150.6 L469 152.3 L470 154.8 L471 157.8 L472 161.2 L473 164.5 L474 167.5 L475 169.8 L476 171.2 L477 171.5 L478 170.6 L479 168.5 L480 165.5 L481 161.7 L482 157.7 L483 153.8 L484 150.4 L485 148.1 L486 147.1 L487 147.7 L488 149.7 L489 153.2 L490 157.6 L491 162.4 L492 167.1 L493 171.0 L494 173.5 L495 174.2 L496 172.9 L497 169.6 L498 164.7 L499 159.0 L500 153.2 L501 148.3 L502 145.2 L503 144.5 L504 146.5 L505 151.1 L506 157.5 L507 164.6 L508 171.1 L509 175.5 L510 176.8 L511 174.4 L512 168.5 L513 160.3 L514 151.6 L515 144.8 L516 142.0 L517 144.4 L518 151.9 L519 162.5 L520 172.9 L521 178.7 L522 176.8 L523 166.5 L524 151.9 L525 141.2 L526 143.7"/>
<line class="g1-mark g1-L" x1="526" y1="132" x2="526" y2="188"/>
<path class="g1-ch g1-V" d="M388 230.0 L389 229.2 L390 228.4 L391 227.7 L392 227.1 L393 226.6 L394 226.2 L395 226.0 L396 226.0 L397 226.1 L398 226.5 L399 226.9 L400 227.5 L401 228.3 L402 229.1 L403 229.9 L404 230.8 L405 231.6 L406 232.4 L407 233.1 L408 233.6 L409 234.0 L410 234.2 L411 234.2 L412 234.0 L413 233.6 L414 233.0 L415 232.3 L416 231.5 L417 230.6 L418 229.7 L419 228.7 L420 227.8 L421 227.0 L422 226.3 L423 225.8 L424 225.5 L425 225.5 L426 225.6 L427 226.0 L428 226.5 L429 227.3 L430 228.2 L431 229.3 L432 230.4 L433 231.5 L434 232.5 L435 233.4 L436 234.2 L437 234.7 L438 235.1 L439 235.1 L440 234.9 L441 234.3 L442 233.6 L443 232.6 L444 231.4 L445 230.2 L446 228.9 L447 227.6 L448 226.5 L449 225.5 L450 224.7 L451 224.3 L452 224.2 L453 224.4 L454 225.0 L455 225.8 L456 227.0 L457 228.4 L458 229.9 L459 231.5 L460 233.0 L461 234.4 L462 235.5 L463 236.3 L464 236.7 L465 236.7 L466 236.2 L467 235.3 L468 234.1 L469 232.5 L470 230.7 L471 228.8 L472 226.9 L473 225.2 L474 223.8 L475 222.8 L476 222.3 L477 222.3 L478 222.9 L479 224.0 L480 225.6 L481 227.5 L482 229.8 L483 232.1 L484 234.3 L485 236.2 L486 237.7 L487 238.7 L488 239.0 L489 238.5 L490 237.3 L491 235.5 L492 233.2 L493 230.6 L494 227.8 L495 225.1 L496 222.8 L497 221.0 L498 220.0 L499 219.8 L500 220.6 L501 222.3 L502 224.8 L503 227.8 L504 231.2 L505 234.5 L506 237.5 L507 239.8 L508 241.2 L509 241.5 L510 240.6 L511 238.5 L512 235.5 L513 231.7 L514 227.7 L515 223.8 L516 220.4 L517 218.1 L518 217.1 L519 217.7 L520 219.7 L521 223.2 L522 227.6 L523 232.4 L524 237.1 L525 241.0 L526 243.5 L527 244.2 L528 242.9 L529 239.6 L530 234.7 L531 229.0 L532 223.2 L533 218.3 L534 215.2 L535 214.5 L536 216.5 L537 221.1 L538 227.5 L539 234.6 L540 241.1 L541 245.5 L542 246.8 L543 244.4 L544 238.5 L545 230.3 L546 221.6 L547 214.8 L548 212.0 L549 214.4 L550 221.9 L551 232.5 L552 242.9 L553 248.7 L554 246.8 L555 236.5 L556 221.9 L557 211.2 L558 213.7"/>
<line class="g1-mark g1-V" x1="558" y1="202" x2="558" y2="258"/>
<path class="g1-blip g1-s4" d="M640 90 L646 90 L649 74 L653 106 L657 82 L660 90 L668 90"/>
<text class="g1-note g1-s4" x="620" y="62">one lane only: glitch?</text>
<text class="g1-cap g1-s1" x="120" y="318">chirp reaches Hanford</text>
<text class="g1-cap g1-s2" x="120" y="318">a few ms later, Livingston</text>
<text class="g1-cap g1-s3" x="120" y="318">then Virgo</text>
<text class="g1-cap g1-s4" x="120" y="318">same shape, shifted: a detection; a blip in one lane only: probably a glitch</text>
</svg>
<figcaption>The evidence is a correlation: the same chirp arriving at each detector a few milliseconds apart. One encoder per detector, compared later, is the architecture that follows from this.</figcaption>
</figure>

Compute was not the constraint: no Code Requirements page, so training anywhere and uploading a CSV. KDL report early 1D models trained in under an hour on one GPU. The fight was over the last 0.003 AUC below a ceiling everyone was already near.

## 3. The metric on a toy example

The metric was "area under the ROC curve between the predicted probability and the observed target". The ROC curve has a formal definition; the number it yields has a simple one:

> **AUC is the probability that a randomly chosen positive gets a higher score than a randomly chosen negative.**

![AUC worked by hand: four chirp samples and four noise samples on a score line, sixteen pairs, fourteen won, AUC 0.875](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-4.webp)

Four chirp samples score 0.90, 0.70, 0.40 and 0.35; four noise samples 0.60, 0.30, 0.20 and 0.10. That makes ${4 \times 4 = 16}$ pairs. The 0.90 and 0.70 beat all four noise samples (8 wins); the 0.40 and 0.35 each lose to the 0.60 and beat the rest (6 wins). AUC $= 14/16 = 0.875$, roughly where the real leaderboard sat. The illustrative code recomputes it.

```python
# Illustrative toy: AUC as "fraction of (positive, negative) pairs ranked correctly"
pos = [0.90, 0.70, 0.40, 0.35]   # model scores for 4 samples that hide a chirp
neg = [0.60, 0.30, 0.20, 0.10]   # model scores for 4 pure-noise samples

def auc(pos, neg):
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins, len(pos) * len(neg), wins / (len(pos) * len(neg))

print("pairs won, total, AUC:", auc(pos, neg))
# Any order-preserving change of the scores leaves AUC untouched:
print("after x**3          :", auc([p**3 for p in pos], [n**3 for n in neg])[2])
# One more positive buried below the SNR wall, scored like noise:
print("plus a buried chirp :", round(auc(pos + [0.15], neg)[2], 4))
```

```console
pairs won, total, AUC: (14.0, 16, 0.875)
after x**3          : 0.875
plus a buried chirp : 0.75
```

**Only the order matters.** Cubing every score changes nothing, which is why G2Net teams blended **ranks** or **logits** and ignored calibration. **Buried positives cap the score.** One chirp scored like noise (0.15) drops AUC to ${15/20 = 0.75}$, because it beats only the 0.10. A large slice of real positives sat below the SNR wall, so the top 10 fought over the narrow band of chirps that were faint but not hopeless.

## 4. The scorecard

![Top 11 private AUC as a dot plot: KDL at 0.88538 clear of the pack, ranks 2 to 6 within 0.0007, ranks 7 to 11 within 0.0002, public ranks marked](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-5.webp)

| Rank | Team | Private | Public | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | KDL | 0.88538 | 1 | raw 1D | per-detector 1D encoders into ResNet34, self-generated data | [DL](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part), [DSP](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275507) |
| 2 | [Aillis.jp] EventHorizon | 0.88299 | 2 | learned front end | trainable front ends, soft pseudo-labels, Ridge stack | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl) |
| 3 | GOGOGO [JarvisLabs.ai] | 0.88291 | 4 | 1D + 2D | mean-PSD whitening, detector branches, CMA-ES | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution) |
| 4 | OGOGOG [JarvisLabs.ai] | 0.88272 | 3 | 1D + 2D | stacked waves, residual 1D CNN, LSTM head | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/ogogog-jarvislabs-ai-4th-place-solution-brief-summ) |
| 5 | Gleb | 0.88233 | 8 | CQT 2D | mean-PSD whitening, RegNet/ResNet | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gleb-5th-place-solution-instead-of) |
| 6 | [YUAN.AI] outrunner | 0.88230 | 5 | learned front end | trainable band-pass in DCT domain | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuan-ai-outrunner-6th-place-solution) |
| 7 | Yan Zhang | 0.88165 | 6 | learned front end | shared WaveNet front end | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yan-zhang-7th-place-solution) |
| 8 | [NVIDIA] KAGRA | 0.88150 | 11 | CQT 2D | label-safe augs, CQT over mean noise image | [aug](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part), [cpmpml](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433) |
| 9 | Young for you | 0.88149 | 9 | not known | not known | no writeup |
| 10 | Alex&Myles&Coolz&Jonny | 0.88148 | 10 | learned front end | swap CWT for a same-size 1D conv | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/alex-myles-coolz-jonny-10th-place-solution-cwt-1d-) |
| 11 | Hoyeol Sohn | 0.88148 | 7 | raw 1D | dilated residual 1D CNNs | [writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/hoyeol-sohn-11th-place-brief-solution) |

**Almost no shake-up**: the top 2 held public ranks 1 and 2, and the private top 10 all came from the public top 11; with no train/test shift, the public board was honest. **Tiny margins**: ranks 2 and 3 differ by 0.00008, ranks 7 to 11 span 0.00017. **Except at the top**: KDL beat second by 0.00239, about thirty times the gap between second and third. Something about their approach was categorically different.

## 5. Three ways to show a network the signal

Every writeup answers one question: **what does the network see?**

![The same synthetic chirp three ways: as a raw wave for a 1D CNN, as a CQT picture for an ImageNet CNN, and as a CWT picture; the CQT bins are spaced like piano keys](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-6.webp)

**The raw wave.** A **1D convolution** is a short template that slides along the signal and lights up where the signal resembles it; stacked layers learn templates for "a rising wiggle". Nothing is lost: phase, timing and the offsets between detectors stay in the numbers.

**A fixed picture.** The **constant-Q transform (CQT)** is a spectrogram whose pitch rows are spaced like piano keys (each octave gets the same number of rows), so a chirp sweeping up through octaves becomes a clean rising curve, and any ImageNet CNN can be fine-tuned on it. A popular public notebook did exactly that with `nnAudio`'s GPU CQT. The **continuous wavelet transform (CWT)** is a cousin with different filter shapes. The cost: a spectrogram keeps loudness per pitch and drops **phase**, the exact position of the wave's peaks, which is part of the evidence across three detectors.

**A learned picture.** Put a small 1D network, or a CQT with trainable kernels, in front of a 2D CNN and let training decide what the picture should be: ranks 2, 6, 7 and 10.

KDL tried the fixed picture first: "CQT - could not make it past 0.87". They never came back, and that line is why this post is in an audio series.

## 6. The winning solution: KDL

KDL (denisbsu and selimsef) published a [deep learning part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part), a [DSP part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275507) and their [generation code](https://github.com/denisbsu/g2net-generation).

### The intuition: if the data is simulated, simulate more of it

If every exam question came from one machine, you could memorise the practice set, or find the machine and print a million new questions. KDL noticed the noise spectrum was too smooth to be real detector noise: "We realized that everything in the data was generated." So they rebuilt the generator, and a network could then train far longer than the provided set allows without memorising it.

### The mechanism, slot by slot

**Front end: filter, then stop.** "Double application (filtfilt) of 5th order high-pass filter with critical frequency at 20.43Hz": a **high-pass filter** removes the rumble below about 20 Hz, and running it forward then backward (`filtfilt`) cancels the time shift a single pass adds, which matters when inter-detector timing is the evidence. A **notch filter** removed a 300 Hz noise injection found in both LIGO channels. They skipped **whitening** (dividing by the noise spectrum so every pitch has equal noise): two-second pieces are too short to estimate the spectrum, and whitening "is equivalent to applying an arbitrary frequency-domain filter", which a network can learn. "We decided just to skip it."

**Backbone: one encoder per detector, then a 2D CNN.** The path was a ladder of measured steps.

![KDL's public leaderboard ladder: from a simple conv1d at 0.877 to SGD at 0.880, Inception-style multi-kernel blocks at 0.8823, synthetic pretraining at 0.8836, per-detector encoders at 0.8842 and the ResNet34 fusion at 0.8858](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-7.webp)

A simple 1D CNN (conv, batch norm, SiLU, max pool; kernels 64, 32, 16, 8) scored 0.877 public with 5 folds. "Switching to SGD with weight decay and nesterov momentum improved LB score to" 0.880. An **Inception-like block** runs several kernel sizes in parallel and concatenates them: "Inception like block with 5 different kernels (16, 32, 64, 128, 256) allowed us to get 0.8823 single model LB score." A chirp has slow cycles early and fast ones late, so templates of many lengths help at once. Synthetic pretraining took a single model to 0.8836. Because Virgo's noise differs, "it makes sense to use a separate conv1d encoder for each channel": 0.8842. Finally the per-detector feature maps were stacked into a 2D map for a **ResNet34**: "surprisingly it worked better than other 2D models", 0.8858 public, 0.88538 private. The 2D CNN is back, but reading a picture the 1D encoders **learned**.

**Labels: binary, plus physics homework.** On synthetic data, where the truth is known, the network also regressed "(SNR, chirp mass, Q)": signal strength, the **chirp mass** (the mass combination that sets how fast the pitch rises) and a shape parameter. Regressing physical quantities pushes it toward features that measure the chirp. Loss names are not stated.

**Synthetic data: the factory.**

![KDL's synthetic data factory: noise drawn from the data's own spectrum, chirps from PyCBC SEOBNRv4_opt, added to make positives; 2 million noise samples and 1 million signals; pretrain 200 epochs, fine-tune 1 epoch](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-8.webp)

Noise came from the data's **power spectral density (PSD)**, the average noise loudness per pitch, estimated with a modified Welch method (average the spectra of many overlapping windows). Chirps came from the open-source PyCBC and LALSuite physics libraries: "We used SEOBNRv4_opt approximant for speed and functionality", a formula family for binary black-hole chirps. The organisers' parameter distributions were unknown, so KDL estimated them in a loop: train a network to regress one parameter, predict it on real positives, adjust the synthetic distribution, regenerate. They landed on chirp mass roughly 5 to 50, distance initially (500, 3000), mergers "(Almost) All" in the second half of the window. Volume: 2 million noise samples and 1 million signals, positive = random noise + random signal.

The subtle part is how they used it. Mixing synthetic samples into the training set failed; augmenting them hurt. "Pretraining on synthetic data and fine tuning on the train set works great": **200 epochs** of pretraining, then a 5-fold fine-tune of "just 1 epoch". The pretrained network already knows chirps; the fine-tune corrects the gap between their generator and the organisers'.

**Augmentation: none.** Early models used Hanford/Livingston shuffle, 5 ms shifts and masking; finally "the best models are without any augmentations and trained with AdamW optimizer". With a generator you need not fake variety. **Inference**: not stated.

### The reverse-labels mystery

Training on subsets of hard out-of-fold examples produced predictions that scored better flipped to ${1 - p}$, on synthetic data too. KDL's explanation is the SNR wall: "some positive samples can be considered as just noise". A model forced onto hard cases learns contradictions, which is also why **OHEM** (online hard example mining, up-weighting the highest-loss samples) collapsed their model.

### A toy version of the front end

Illustrative, not KDL's code:

```python
# Illustrative toy, not KDL's code: high-pass filter + per-detector multi-kernel 1D encoders
import torch, torch.nn as nn
from scipy.signal import butter, sosfiltfilt

sos = butter(5, 20.43, btype="highpass", fs=2048, output="sos")   # 5th order, 20.43 Hz
def front_end(x):                     # x: (3, 4096) strain, one row per detector
    return sosfiltfilt(sos, x, axis=-1).copy()   # forward + backward: no phase shift

class MultiKernel(nn.Module):         # Inception-like: several template lengths in parallel
    def __init__(self, c_in, c_out, ks=(16, 32, 64, 128, 256)):
        super().__init__()
        self.branches = nn.ModuleList(nn.Conv1d(c_in, c_out, k, padding=k // 2) for k in ks)
        self.fuse = nn.Conv1d(c_out * len(ks), c_out, 1)
    def forward(self, x):
        n = x.shape[-1]
        return self.fuse(torch.cat([b(x)[..., :n] for b in self.branches], 1))

encoders = nn.ModuleList(MultiKernel(1, 32) for _ in range(3))  # one per detector
```

### The decision log

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | CQT and nnAudio spectrograms stalled | not stated | compare front ends | "could not make it past 0.87" | raw signal, 1D CNN |
| 2 | "could not even start learning without filtering" | low-pitch noise swamps signal | 20.43 Hz high-pass, filtfilt, 300 Hz notch | not stated | filter; skip whitening |
| 3 | AdamW plateaued | not stated | SGD, Nesterov | 0.877 to 0.880 | SGD at this stage |
| 4 | not stated | not stated | 5-kernel Inception block | 0.8823 single | multi-kernel blocks |
| 5 | "everything in the data was generated" | a replica gives unlimited data | PyCBC chirps + PSD noise, tuned distributions | mixing fails; pretrain + fine-tune 0.8836 | pretrain, then fine-tune |
| 6 | Virgo noise differs | detectors need own encoders | one conv1d encoder per channel | 0.8842 | per-detector encoders |
| 7 | not stated | not stated | ResNet34 fusion, aux regression, 200-epoch pretrain | 0.8858 public | final model |

Row 1 matters most: they **measured** the community default instead of assuming it. Row 2's second half is an argument, not a habit: whitening is just a filter, and they had a better way to choose filters. Row 5 changes the problem from a fixed labelled set to unlimited labelled data, and rows 6 and 7 (bigger models, more capacity) pay off only on top of it.

## 7. Second place: [Aillis.jp] EventHorizon

[analokamus's writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl) is short; the experiment table lives in the [public repo](https://github.com/analokmaus/kaggle-g2net-public).

**The idea: let the network draw its own spectrogram.** "Neural network architecture played the most important role for improving the performance," and "Trainable frontend in general outperformed fixed frontend." EventHorizon kept ImageNet 2D backbones and replaced the fixed CQT with a trainable CWT, a **WaveNet** (dilated 1D convolutions, each layer looking at samples spaced further apart) or a CNN front end.

**The mechanism.** Band-pass [16, 512] Hz for 2D models, [30, 300] Hz for 1D; "Whitening did not work." 2D backbones from EfficientNet-B2 to B7, EfficientNetV2-M/L, DenseNet201, XCiT-tiny, ResNet200D at 128x1024 to 384x768; 1D ResNet1d-18, WaveNet, DenseNet1d-121. Best single: WaveNet front end + EfficientNetV2-M, CV 0.87861, public 0.8831, private 0.8815. Training: 8 epochs, Adam, CosineAnnealingWarmRestarts(8), BCE, target-stratified 5 folds. Only "a few of wave augmentations worked": Gaussian noise for 2D, **amplitude flip** (times -1) for 1D, also as TTA; an inverted gravitational wave is still physical. **Pseudo-labelling** (training on the model's own predictions for the unlabelled test set) used **soft** probabilities with label smoothing: "improved AUC by ~0.001". **Stacking**: a Ridge regression over every model's out-of-fold predictions, with greedy model selection.

![EventHorizon's stacking curve: 5, 10 and 20 greedily selected models raise CV, public and private AUC together; soft pseudo-labels add about 0.001](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-11.webp)

"A constant improvement in both CV and LB was observed as I add more model into the stacking model": 5 models CV 0.88242 / public 0.8839 / private 0.8825; 10 models 0.88270 / 0.8842 / 0.8827; 20 models 0.88283 / 0.8845 / 0.8829. CV, public and private moving together is what a trustworthy validation set looks like.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | not stated | architecture is the main lever | many front end x backbone pairs | not stated | focus on front ends |
| 2 | fixed CWT/CQT underperform | trainable front end adapts | CWT, WaveNet, CNN front ends | "outperformed fixed frontend" | trainable front ends |
| 3 | not stated | not stated | many wave augmentations | "only a few ... worked" | noise (2D), flip (1D) |
| 4 | not stated | not stated | soft pseudo-labels | ~+0.001 AUC | all final models |
| 5 | more models keep helping | not stated | Ridge stack of 5, 10, 20 | private 0.8825 to 0.8829 | greedy 20 |

**Versus KDL**: both rejected whitening and fixed spectrograms. KDL bet on one architecture plus unlimited synthetic data; EventHorizon on many trainable front ends and a stack. EventHorizon's best single model (0.8815 private) is far below KDL's; the stack carried it to second.

## 8. Third place: GOGOGO [JarvisLabs.ai]

[GOGOGO's writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution) (anjum48, iafoss, yamsam, richx86, vincentwang25) is the clearest on how each piece was measured.

**The idea: make whitening work.** Most teams said whitening failed; GOGOGO found why. The standard `pycbc` whitening estimates the noise spectrum from the sample itself, and two seconds give an estimate so noisy that dividing by it injects garbage and corrupts the edges. Their fix: "We reduce the variance of estimated PSD by taking the average PSD for all negative training samples. This is the key to make whitening work". Every negative is a free measurement of pure noise.

![Whitening: the noise spectrum of one 2-second clip is jagged while the average over many negatives is smooth; dividing by the smooth average flattens the noise so a chirp stands out; rank 8 divides a CQT picture by the mean negative picture instead](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-9.webp)

Our toy (made-up coloured noise, not their code) shows the size of the effect: one clip's spectrum deviates about 50% from the truth, the mean of 2,000 clips about 1%.

```python
# Illustrative toy: why 3rd place averaged the noise spectrum over many negatives
import numpy as np
rng = np.random.default_rng(0)
n, fs = 4096, 2048
f = np.fft.rfftfreq(n, 1 / fs)
true_asd = 1.0 + 30.0 / (1.0 + (f / 25.0) ** 4)     # made-up "coloured" noise: loud at low frequency

def noise_sample():
    white = rng.standard_normal(n)
    return np.fft.irfft(np.fft.rfft(white) * true_asd, n)

one = np.abs(np.fft.rfft(noise_sample()))                     # spectrum of ONE 2-second clip
avg = np.mean([np.abs(np.fft.rfft(noise_sample())) for _ in range(2000)], axis=0)

band = (f > 20) & (f < 500)
for name, est in [("one clip", one), ("mean of 2000", avg)]:
    ratio = est[band] / true_asd[band]
    print(f"{name:13s} spread of estimate / truth: {ratio.std() / ratio.mean():.3f}")
```

```console
one clip      spread of estimate / truth: 0.503
mean of 2000  spread of estimate / truth: 0.011
```

They also extended each wave to 8,192 samples keeping the first derivative continuous and applied a **Tukey window** (alpha 0.5), a taper that fades the edges to zero.

**The mechanism: per-detector branches.** How should three detectors with millisecond offsets meet inside a network?

![Three ways to feed three detectors: rank 4 lays the waves end to end, V0 stacks them as channels at the input, V1 and V2 give each detector its own branch and merge later; CV 0.8768, 0.8789, 0.8804](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-10.webp)

V0 stacks them as channels from the first layer: CV 0.8768. V1 gives each detector its own branch, with **shared weights for the two LIGO detectors**, and concatenates late: 0.8789. V2 adds a second concatenation one block later: 0.8804, a +0.0036 climb. Details: SiLU, **GeM pooling** (a learnable blend of average and max) instead of strided convolutions, CBAM attention, stochastic depth, width 16 or 32.

**Simulation pretraining**: chirps varying total mass and mass ratio, injected at SNR "max(random.gauss(3.6,1),1)", mostly below the detectability rule of thumb, for 2 to 4 epochs: +2 to 8 bps (1 bp = 0.0001 AUC). **Fine-tuning**: soft "leak-free" pseudo-labels for 4 to 6 epochs, then 2 epochs of **rank loss** (directly rewarding positives ranked above negatives) for about 1 bp. **TTA**: sign flip and LIGO swap about 2 bps; "64 fold MC dropout" (64 passes with dropout on, averaged) about 1 bp. Best 1D single: CV 0.8819, public 0.8827, private 0.8820, "~8 hours of training". **2D side**: `CQT1992v2(sr=2048, fmin=20, fmax=1000, window='flattop', bins_per_octave=48, filter_scale=0.25, hop_length=8)` on whitened data plus CWT, 128x128 to 512x512, with a fourth channel holding a gradient along frequency (so the CNN knows which pitch it sees); best 2D single 0.8787 private. **Ensemble**: 15 1D + 8 2D models blended by **CMA-ES** (an evolutionary optimiser that samples weight candidates and moves toward better ones) on logits, which beat CMA-ES on ranks, scipy and a neural network. Best submission 0.8829.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|---|
| 1 | pycbc whitening corrupts edges | single-sample PSD too noisy | mean PSD of negatives, extension, Tukey | not stated | "the key to make whitening work" |
| 2 | detection is a cross-detector correlation | early concat mixes too soon | V0, V1, V2 | CV 0.8768, 0.8789, 0.8804 | V2 |
| 3 | not stated | low-SNR examples teach hard cases | simulated chirps at SNR max(N(3.6, 1), 1) | +2 to 8 bps | pretrain every 1D model |
| 4 | not stated | not stated | rank loss, TTA, MC dropout | ~1, ~2, ~1 bps | keep all |
| 5 | does CV transfer? | not stated | adversarial validation | AUC 0.5 | trust CV |
| 6 | not stated | not stated | CMA-ES vs scipy vs NN | CMA-ES logits best, 0.8829 | final blend |

**Versus KDL**: on whitening, directly opposed, both for good reasons. Both converged on per-detector encoders and simulation pretraining, but KDL pretrained for 200 epochs and fine-tuned for one, while GOGOGO pretrained for 2 to 4 and spent its effort on a 23-model blend. One habit worth stealing: their second submission held 16% of out-of-fold predictions out of weight fitting to simulate the private board, and that estimate matched one submission's private 0.8828.

## 9. Ranks 4 to 8, 10 and 11

Rank 9 published no writeup, so rank 11 takes the tenth slot. Grouped by what the network sees.

### Raw-wave 1D CNNs: ranks 4 and 11

**4th, OGOGOG [JarvisLabs.ai]** ([writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/ogogog-jarvislabs-ai-4th-place-solution-brief-summ)) laid the three band-passed detectors **end to end** as one signal of ${3 \times 4096 = 12288}$ samples, read by a deep residual 1D CNN with an **LSTM** head (a recurrent layer with memory), which beat linear, GRU, transformer and BERT-style heads. A simple 8-layer conv1d scored CV 0.8766 / public 0.8788; the final single 1D model 0.8838 public / 0.8823 private, gold-zone alone. Their 2D side (Tukey, band-pass, fixed per-detector scaling, nnAudio CQT with fmin 30, fmax 400, hop 4, 12 bins per octave; CWT; coloured-noise and shift augmentations) reached "top 15x". Whitening, denoising autoencoders and sequence models in place of convolution all lost.

**11th, Hoyeol Sohn** ([writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/hoyeol-sohn-11th-place-brief-solution)): two 1D CNNs of about 24 layers and 2 million parameters, mixing **dilated convolutions** (templates with gaps, seeing further at the same cost) with standard ones, trained with mixup on two band-passes, 30 to 500 Hz and 25 to 1,020 Hz. v1 alone 0.8800; v1 + v2 about 0.882x; both preprocessings public 0.8830; whole-dataset training 0.8833; stacking a weaker public CQT model (CV 0.875x) 0.8836, because it made different mistakes.

### Fixed spectrogram 2D CNNs: ranks 5 and 8

**5th, Gleb** ([writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gleb-5th-place-solution-instead-of)), the strongest pure-CQT result: whitening with a precomputed **mean PSD per detector**, a "mirrored sigmoid" window, CQT from 16 to 1,024 Hz with hop 12, and 1D augmentations before it (shift, noise, mixup, cutmix, channel shuffle). RegNet and ResNet beat EfficientNet "on the first try" and are "4x times faster"; transformers were "barely able to go into 88.+ on LB". Best EfficientNet ensemble 0.8830 public; final five 2D CNNs with TTA and EMA weights.

**8th, [NVIDIA] KAGRA** (titericz, cpmpml, onodera). [cpmpml's part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433): data scaled by 1e19 so FP16 does not underflow; nnAudio CQT as the first layer (hop 5, fmin 22, fmax ${22 \times 16 = 352}$, 8 bins per octave, Kaiser window); the three CQTs stacked along frequency into one 96 x 820 image; then the key step, division by **the mean image of all negatives**, "quite better than whitening": whitening done in picture space. EfficientNetV2-S and -M, BCE, Adam with OneCycle, the best model "went through 4 training cycles". Pseudo-labels: CV +0.0008, LB +0.0002; best single 0.8826 public / 0.8805 private; logistic regression, scipy and XGBoost blends lifted public to 0.8832. Failed: extra generated positives, ResNet34, a backbone per detector, detectors as RGB channels, and 1D models, which cpmpml admits they missed.

[onodera's augmentation part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part) is the best augmentation catalogue, built on **label safety**: anything that could break a chirp is applied only where there is no chirp.

![Augmentations that keep the label true: zebra mixup interleaves samples of two waves, negative flip reverses time only on noise, negative swap trades one detector between two noise samples, LIGO swap exchanges Hanford and Livingston, sign flip inverts the wave](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-13.webp)

**Zebra mixup** takes even-indexed samples from one wave and odd from another (`wave_new[:, 0:4096:2] = wave1[:, 0:4096:2]`): "+0.001". **Negative flip** reverses time, which makes a chirp fall in pitch, so it "Worked for only negative sample". **Swap with other negative** replaces each channel (p = 0.5) with another noise sample's; a chirp would lose its cross-detector consistency, so negatives only. **LIGO swap** exchanges the near-identical LIGO channels, safe for positives too.

### Trainable front ends: ranks 6, 7 and 10

![Three learned front ends: rank 6 learns a band-pass mask in the DCT domain, rank 7 runs a shared WaveNet over each detector, rank 10 trains with a CWT and then swaps it for a same-size 1D conv stack](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-12.webp)

**6th, [YUAN.AI] outrunner** ([writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuan-ai-outrunner-6th-place-solution)): "wave -> dct -> trainable bp filter -> idct -> 1dcnn/cwt". The **DCT** turns the wave into "how much of each pitch", a learned mask weights each pitch (a band-pass the network tunes), and the inverse DCT turns it back: KDL's "arbitrary frequency-domain filter", made literally trainable. Best single: a 1D CNN mapping 4096x3 to a 512x256x3 image for ResNet34, private 0.8810 on one fold with TTA. Augmentations: shift each detector separately by up to 1/32 second, random phase change; fine-tuning on cropped waves added blend diversity.

**7th, Yan Zhang** ([writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yan-zhang-7th-place-solution), TensorFlow on TPU): 30 Hz high-pass, normalisation by absolute mean, then two WaveNet stacks (dim 128, 12 dilations, kernel 5) with the detectors folded into the batch, so **one shared front end** reads each detector separately. Heads: EfficientNet-B3 at 128x128, WaveNet + GRU, WaveNet alone. Augmentations at p = 0.5: roll up to 500 samples, scale 0.85 to 1.15, times -1. CVs 87.79 to 88.07 across the three.

**10th, Alex&Myles&Coolz&Jonny** ([writeup](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/alex-myles-coolz-jonny-10th-place-solution-cwt-1d-)): a trainable CWT did not work, so they trained CWT + CNN first (valid AUC 0.87x), then **replaced the CWT with "a multiple layers 1D Conv, the same size as CWT"** and kept training: 0.880x. The CNN already reads CWT-shaped pictures; the new front end fills that slot and learns a better one. Augmentations: trim to (3, 3904), shifts of up to 65 samples overall and 5 per channel, random channel off, channel swap between negatives. Single 0.8790 private; 10 models varying band-pass, shift and channel-off 0.8803; with other models 0.8816, not selected.

**The best contrasting idea here** is rank 8's division by the mean negative image: GOGOGO's insight (divide by average noise) reached from the other end of the pipeline.

## 10. Every other writeup

Fourteen more, grouped by approach.

**CQT and CWT 2D CNNs.** **SiN Nakaism924 (12th)** [reused SETI code](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/sin-nakaism924-12th-place-solution-sin-nakaism924): nnAudio CQT with a random window (flattop, Blackman-Harris or Nuttall, reused as TTA) plus CWT in one channel at 384x512, tf_efficientnet_b4_ap; mixup before the spectrogram with label `y1 + y2 - y1*y2` ("either is positive") and time roll; pseudo-labels "not a lot"; a 137-model stack gave a "significant score increase". **solvers club, 4Curry&1Lasagna (13th)** [whitened by hand](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/solvers-club-4curry-1lasagna-13th-place-solution): Tukey window, 24 to 364 Hz Butterworth band-pass, FFT divided by the running-mean |FFT| of negatives; inputs from native channels to detector permutations end to end and a double CWT, plus a two-backbone "Parallel" model. About 50 models (best single 0.8808): weighted average 0.8823 public, an MLP stack 0.8830 (0.88133 private); they regret having no 1D CNNs. **Fumihiro Kaneko (15th)** [measured small things](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/fumihiro-kaneko-15th-place-solution) ([code](https://github.com/Fkaneko/kaggle_g2net_gravitational_wave_detection)): average-PSD whitening per site, CQT magnitude and phase as channels, log STFT models; random-crop time shift "ROC +0.002", GeM fixed at p = 3 +0.001; input size mattered (B0 CQT 181x513 0.8768 to B3 273x1024 0.8802). **We did it? (19th)** [added H+L and H-L channels](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/we-did-it-19th-place-solution) to H, L, V (sum and difference of the LIGO pair); augmentation adds a random sample with target 1 if either is positive; ResNet34d and EfficientNet singles near 0.880; soft pseudo-labels from a high-LB submission; 6 weighted models private 0.8805. **Yuki & schulta & Chizuchizu (54th)** [compared add-ons](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuki-schulta-chizuchizu-public-69th-private-54th-s): EfficientNet-B7 with [Triplet Attention](https://arxiv.org/abs/2010.03045) CV 0.87706 / LB 0.8798, Swin 0.8723 LB, a [public 1D GeM kernel](https://www.kaggle.com/scaomath/g2net-1d-cnn-gem-pool-pytorch-train-inference) 0.8769; the SAM optimiser worked, mixup, VQT and SETI pretraining did not. **Omastar (72nd)** [asked for feedback](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/omastar-lb61th-pb72th-solution-please-tell-me-your) on 21 CWT-heavy models (EfficientNet to ViT; 1D CNNs best at LB 0.8759, larger kernels beating stacked small ones), Ridge-weighted to LB 0.8808 / private 0.8783.

**Learnable CQT.** **hengck23 (18th)** [made the CQT kernels trainable](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275318) ([gist](https://gist.github.com/hengck23/0dd338bed8aad0e98b7477a6f17f9de7)) under a ResNet34, frozen for the first epoch so the backbone adapts to a normal CQT first. Band-pass "a necessity"; "I cannot get whitening to work". Final 0.8806 private / 0.8822 public.

**Blends of 1D and 2D.** **AfterParty (23rd)** [blended 6 2D and 3 1D models](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/afterparty-23rd-place-solution): "Adding Any 1D model boosted all of our blends". CQT EfficientNets (some with a (1,2) stride stem, frozen but for BatchNorm for 2 epochs), a 1D ResNet with transformer head (about 0.879 LB); **Hard MixUp** averages two waves with label `max(target1, target2)`; a final low-LR fine-tune without augmentation "boosted us past 0.88 LB". **Neutron Net (21st)** [listed everything](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/neutron-net-notes-on-g2-comp) across 96 full-fold models: real LIGO pretraining ("very messy"), PyCBC injection, trainable CQT, wide kernels, PCA/ICA channel augmentations, whitening on self-concatenated 6-second signals ("worked" but no gain), Swin, a Galerkin transformer. Lesson: abandon what doesn't work quickly.

**Training tricks.** **brachester (73rd)** [built batches by difficulty](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/brachester-a-technique-that-worked-for-me-0-001-0-): 30% "low SNR" samples (proxied by a strong model's error) per batch helped a 1D model (0.8738 to 0.8760) and a B0 (0.8749 to 0.8757) but hurt a B3 (0.8783 to 0.8777); decreasing-SNR ordering overfit "within the first epoch". **meaninglesslives** (rank not stated) [tried self-supervision](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275390) with [Barlow Twins](https://arxiv.org/pdf/2103.03230.pdf) (two networks taught to agree on two views of one thing), using the detectors as natural views: 0.851 LB from a frozen backbone and a linear probe. **yassinealouini** (rank not stated) [wrote lessons](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/276146): TFRecord on TPU was the fastest baseline, and setting aside 1D models "in hindsight, was a mistake".

## 11. The technique matrix

![Technique matrix: ten teams with writeups (ranks 1 to 8, 10 and 11) against thirteen techniques, filled where the writeup reports using it, empty where it says no, a question mark where it is silent, with N of 10 per row](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-14.webp)

Counts are filled cells out of 10; "?" cells count as not filled.

- **Time-shift augmentation, 8 of 10**: a chirp can arrive anywhere, and per-detector shifts mimic sky positions.
- **1D CNN on the wave, 7 of 10; CQT or CWT 2D CNN, 7 of 10.** Most teams ran both and blended. KDL measured fixed spectrograms and dropped them; Gleb and KAGRA reported only 2D models, which KAGRA names as its miss.
- **Band-pass or high-pass, 7 of 10.** No one who mentioned it skipped it.
- **Learned 1D front end into a 2D CNN, 5 of 10** (ranks 1, 2, 6, 7, 10): the architecture idea of the competition.
- **Detector swap or shuffle, 5 of 10; mixup variants, 4 of 10**, each with a changed label rule or mixing, because averaging a chirp with noise lowers its SNR.
- **Divide by average noise, per-detector branches, pseudo-labels, learned stacking, sign flip: 3 of 10 each.**
- **Synthetic chirp pretraining, 2 of 10**: the rarest, and shared by first and third.

Rank 1's augmentation cells reflect early models only. Brief writeups leave many "?" cells: "not reported", never "not used".

## 12. What did not work

- **Naive whitening**: "Whitening did not work" (2nd); "I cannot get whitening to work" (18th); single-sample pycbc whitening corrupted edges (3rd). It worked with a spectrum averaged over many negatives (3rd, 5th, 13th, 15th) or as division by a mean negative image (8th).
- **Fixed spectrograms alone**: "could not make it past 0.87" (1st); fixed front ends lost to trainable ones (2nd); 2D-only teams regretted it (8th, 13th, yassinealouini).
- **Trainable transforms from scratch**: trainable CWT (10th), FFT-domain learnable extractors (3rd). Good initialisation fixed it (18th, 10th).
- **Hard-example mining**: OHEM collapsed (1st); decreasing-SNR order overfit (73rd); hard-positive weighting (3rd); dropping confident positives (23rd). All four hit the SNR wall.
- **Sequence models and transformers instead of convolution**: 4th, 5th, 3rd (MHSA, bottleneck transformers), 21st, 72nd.
- **Denoising autoencoders**: 1st, 4th, 72nd.
- **Synthetic data used naively**: mixing into train or augmenting it (1st), extra positives (8th), real LIGO pretraining (21st).
- **Image augmentations**: mixup and cutout on 2D (3rd), flips and plain mixup (23rd), mixup (54th). A spectrogram's axes are pitch and time; flipping them destroys the chirp.
- **Bigger or deeper**: deeper nets (3rd), more kernel sizes (1st), EfficientNet versus RegNet/ResNet (5th).

## 13. Footnote: the 2023 sequel, won without machine learning

[G2Net Detecting Continuous Gravitational Waves](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves) (October 2022 to January 3, 2023, 936 teams, USD 25,000; 14 writeups) hunted a **continuous wave**: a steady hum from a spinning neutron star, present for months in both LIGO detectors, "one or two orders of magnitude lower than the amplitude of the detector noise". The Earth's motion **Doppler-shifts** it (the pitch change of a passing ambulance) into a faint wobbling line in the time-pitch picture. The host gave "a small example set" and expected teams to generate training data.

![2023 continuous waves: a faint line wobbling with the Doppler shift across 120 days of a time-pitch picture, invisible per pixel; 1st place sums the power along thousands of candidate tracks and keeps the maximum; synthetic, illustrative](/imgs/blogs/kaggle-g2net-gravitational-wave-solutions-15.webp)

- **1st, Jun Koda (0.86376)**: ["No machine learning"](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jun-koda-1st-place-solution-summing-the-power-with) ([code](https://github.com/junkoda/kaggle_g2net2_solution)). After a month he chose to "give up adding the wave and add the power": undo the Doppler shift for 4,000 patterns, weight by expected amplitude, sum power along 360 frequencies x 241 slopes, keep the maximum. "This took 5 days using GPU RTX 3090." A sinc-kernel re-sum gave "a surprisingly large boost to the public score 0.825 -> 0.848".
- **2nd, PreferredWave (0.85545)**: [GPU random search](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/preferredwave-2nd-place-solution-gpu-accelerated-r) over the signal's parameters, "3276800 points in around 20 seconds per data on NVIDIA V100", plus a late identical-noise leak (stated 0.855/0.849 with it, 0.835/0.826 without).
- **3rd, BearWaves, not prize eligible (0.82634)**: [deep learning](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/bearwaves-not-prize-eligible-3rd-place-solution-ho) on "infinite" online-generated noise matched to each test sample, Ridge stacking, and leak-based denoising of about 1,100 samples (private 0.801 to 0.826).

In 2021 the winners learned their own front end instead of trusting a picture. In 2023, with a signal whose shape physics fixes exactly, the winner skipped learning and searched the physics. Same lesson twice: use what you know about how the signal was made.

## 14. Lessons that transfer

1. **Measure the default front end; do not inherit it.** "CQT - could not make it past 0.87" cost KDL one experiment and won them the competition.
2. **If the data was generated, find the generator.** Pretrain on the rebuild, fine-tune briefly on real data, and do not simply mix them (1st).
3. **Give each sensor its own encoder, fuse later**: +0.0036 CV for 3rd, 0.8836 to 0.8842 for 1st. Multi-microphone audio and multi-channel EEG share the structure.
4. **Estimate noise over every negative you have**, never from one sample (3rd, 5th, 8th, 13th, 15th).
5. **Know where your ceiling comes from before mining hard examples.** When some positives are indistinguishable from negatives, hard mining trains on contradictions (1st, 3rd, 23rd, 73rd).
6. **Augment with label safety**: if an augmentation could break a positive, restrict it to negatives (8th) or change the label rule (12th, 19th, 23rd).

### If you enter a competition like this

- Build a 1D model and a spectrogram model in week one and compare them on the same folds.
- Look at the noise spectrum; if it is too regular to be real, try to reproduce the simulator.
- Run adversarial validation early (3rd); if train and test match, trust CV.
- Filter before anything learns; keep sensors separate in the first layers.
- For AUC, blend ranks or logits, and hold out part of the OOF from weight fitting to simulate the private board (3rd).

Published alongside this post in the same wave: Cornell Birdcall, RFCx, BirdCLEF 2021, BirdCLEF 2022 and Bengali Speech Recognition, which return to the clean-train, messy-test gap that G2Net did not have.

## References

### Competition

- [G2Net Gravitational Wave Detection, overview and data](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection)
- [G2Net Detecting Continuous Gravitational Waves (2022 to 2023)](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves)

### Writeups by rank

- 1st, KDL, [deep learning part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part) and [DSP part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275507)
- 2nd, [[Aillis.jp] EventHorizon](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl)
- 3rd, [GOGOGO [JarvisLabs.ai]](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution)
- 4th, [OGOGOG [JarvisLabs.ai]](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/ogogog-jarvislabs-ai-4th-place-solution-brief-summ)
- 5th, [Gleb](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gleb-5th-place-solution-instead-of)
- 6th, [[YUAN.AI] outrunner](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuan-ai-outrunner-6th-place-solution)
- 7th, [Yan Zhang](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yan-zhang-7th-place-solution)
- 8th, [NVIDIA] KAGRA, [augmentation part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part) and [cpmpml part](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433)
- 9th, Young for you: no writeup
- 10th, [Alex&Myles&Coolz&Jonny](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/alex-myles-coolz-jonny-10th-place-solution-cwt-1d-)
- 11th, [Hoyeol Sohn](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/hoyeol-sohn-11th-place-brief-solution)
- 12th, [SiN Nakaism924](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/sin-nakaism924-12th-place-solution-sin-nakaism924)
- 13th, [solvers club, 4Curry&1Lasagna](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/solvers-club-4curry-1lasagna-13th-place-solution)
- 15th, [Fumihiro Kaneko](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/fumihiro-kaneko-15th-place-solution)
- 18th, [hengck23](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275318)
- 19th, [We did it?](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/we-did-it-19th-place-solution)
- 21st, [Neutron Net](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/neutron-net-notes-on-g2-comp)
- 23rd, [AfterParty](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/afterparty-23rd-place-solution)
- 54th, [Yuki & schulta & Chizuchizu](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuki-schulta-chizuchizu-public-69th-private-54th-s)
- 72nd, [Omastar](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/omastar-lb61th-pb72th-solution-please-tell-me-your)
- 73rd, [brachester](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/brachester-a-technique-that-worked-for-me-0-001-0-)
- Rank not stated, [meaninglesslives, self-supervised](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275390)
- Rank not stated, [yassinealouini, lessons](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/276146)
- 2023 sequel: [1st Jun Koda](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jun-koda-1st-place-solution-summing-the-power-with), [2nd PreferredWave](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/preferredwave-2nd-place-solution-gpu-accelerated-r), [3rd BearWaves](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/bearwaves-not-prize-eligible-3rd-place-solution-ho)

### Code

- [KDL synthetic data generation](https://github.com/denisbsu/g2net-generation)
- [EventHorizon public repo](https://github.com/analokmaus/kaggle-g2net-public)
- [Fumihiro Kaneko's solution code](https://github.com/Fkaneko/kaggle_g2net_gravitational_wave_detection)
- [hengck23's learnable CQT gist](https://gist.github.com/hengck23/0dd338bed8aad0e98b7477a6f17f9de7)
- [Public 1D CNN GeM kernel](https://www.kaggle.com/scaomath/g2net-1d-cnn-gem-pool-pytorch-train-inference)
- [Jun Koda's 2023 solution](https://github.com/junkoda/kaggle_g2net2_solution)

### Papers and other sources

- [Triplet Attention](https://arxiv.org/abs/2010.03045)
- [Barlow Twins](https://arxiv.org/pdf/2103.03230.pdf)
- [Representing sound: waveforms, spectrograms and perception](https://halleywiki.com/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [How Kaggle audio competitions work](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
