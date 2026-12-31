---
title: "Kaggle Cornell Birdcall Identification: training on clean birds, grading on a noisy forest"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 21 published writeups from Cornell Birdcall Identification (2020): 264 species learned from clean single-bird recordings, graded on ten-minute field recordings in 5-second windows, and how the winners closed that gap with sound event detection heads, field-like augmentation, test-like validation and cautious ensembles while the public leaderboard, only 27% of the test, pointed the wrong way."
tags: ["kaggle", "audio", "bioacoustics", "learn-from-kaggle", "competition", "birdcall", "sound-event-detection", "domain-shift", "spectrogram", "mixup", "pseudo-labeling"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 53
---

> **TL;DR.** Cornell Birdcall Identification (June 15 to September 15, 2020, 1,390 teams, USD 25,000) gave teams short, clean recordings of 264 North American bird species, each made by a birder pointing a microphone at one bird. It then graded them on about 150 field recordings of roughly ten minutes each, where birds are far away, overlap, and share the air with wind, rain and insects. For every 5-second window the answer was the set of birds calling, or the word `nocall`. **Ryan Wong won (private 0.681, 7th on the public board)** with a sound event detection (SED) model on a DenseNet121 backbone, trained on 30-second clips, and an inference rule so cautious that a bird had to pass two thresholds in each of four of his thirteen models. The public board held only 27% of the test, single models that looked best there fell apart on the private 73%, and the public leader finished 39th. **The lesson:** when training audio and test audio come from different worlds, the winners were the teams that made training sound like the test, measured on something that looked like the test, and refused to believe a small public board.

![Rank 1 recipe strip: six slots from front end to inference, filled with Ryan Wong's choices for Cornell Birdcall Identification](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-1.webp)

The strip above is the one every post in this series fills. Watch two slots: the head is a sound event detection head with attention pooling, and the inference slot is mostly about saying *no*. This post covers all **21 writeups found, all covered**: the top ten in full, the other eleven by technique. New to spectrograms? Read [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) first.

## 1. The task by ear

Picture two recordings. In the first, a birder points a microphone at a robin twenty metres away and records for forty seconds. The robin is loud and sharp; maybe a cardinal chips behind it. The file goes to [xeno-canto](https://xeno-canto.org/), a community archive of bird sounds, tagged with the species (the **primary label**) and sometimes other species the recordist heard (the **secondary labels**). The training set was these: around 100 files per class, per the winner.

In the second, nobody points anything. A recorder on a post at a remote North American site runs for ten minutes at dawn. Birds call from far away, two or three at once, often faint. Wind brushes the microphone. Long stretches are empty. The hidden test set was about 150 of these, from three sites.

A **spectrogram** is how a model "sees" either recording: time runs left to right, pitch bottom to top, darkness shows loudness. A bird call becomes a short bright stroke or a stack of parallel strokes. Every top team used a **log-mel spectrogram** (pitch axis warped the way ears space pitches, loudness on a log scale) and fed it to an image network.

![Sound card: a training sample from xeno-canto with one loud close bird, next to two 5-second windows of a test field recording with faint overlapping calls, wind, and an empty window answered nocall](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-2.webp)

On the left the bird fills the picture; on the right the calls are thin, fainter at high pitch, and share the frame with low-pitch noise. One window's answer is two species, the next is `nocall`.

Sites 1 and 2 were labelled in 5-second increments, so a ten-minute file became about 120 rows. Site 3 was labelled per file: "which birds are anywhere in this recording". The animation shows the windowed part.

<figure class="blog-anim">
<svg viewBox="0 0 960 420" role="img" aria-label="A 5 second window slides across a 60 second synthetic field recording in 12 steps; under it, the answer for each window fills in: nocall, amerob, amerob, nocall, norcar, amerob norcar, and so on" style="width:100%;height:auto;max-width:900px">
<style>
.c6-bg{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.c6-call{stroke:var(--text-primary,#1f2937);stroke-width:4;stroke-linecap:round;fill:none}
.c6-hiss{stroke:var(--text-secondary,#6b7280);stroke-width:2;opacity:.35}
.c6-lbl{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.c6-ttl{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.c6-cell{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5}
.c6-ans{font:600 12px ui-monospace,monospace;fill:var(--text-primary,#1f2937);text-anchor:middle}
.c6-win{fill:var(--accent,#6366f1);fill-opacity:.12;stroke:var(--accent,#6366f1);stroke-width:3}
@keyframes c6-slide{0%{transform:translateX(0)}100%{transform:translateX(840px)}}
.c6-mv{animation:c6-slide 15s steps(12,end) infinite}
@keyframes c6-r0{0%,0.00%{opacity:0}1.00%,97%{opacity:1}100%{opacity:0}}
.c6-a0{animation:c6-r0 15s linear infinite}
@keyframes c6-r1{0%,8.33%{opacity:0}9.33%,97%{opacity:1}100%{opacity:0}}
.c6-a1{animation:c6-r1 15s linear infinite}
@keyframes c6-r2{0%,16.67%{opacity:0}17.67%,97%{opacity:1}100%{opacity:0}}
.c6-a2{animation:c6-r2 15s linear infinite}
@keyframes c6-r3{0%,25.00%{opacity:0}26.00%,97%{opacity:1}100%{opacity:0}}
.c6-a3{animation:c6-r3 15s linear infinite}
@keyframes c6-r4{0%,33.33%{opacity:0}34.33%,97%{opacity:1}100%{opacity:0}}
.c6-a4{animation:c6-r4 15s linear infinite}
@keyframes c6-r5{0%,41.67%{opacity:0}42.67%,97%{opacity:1}100%{opacity:0}}
.c6-a5{animation:c6-r5 15s linear infinite}
@keyframes c6-r6{0%,50.00%{opacity:0}51.00%,97%{opacity:1}100%{opacity:0}}
.c6-a6{animation:c6-r6 15s linear infinite}
@keyframes c6-r7{0%,58.33%{opacity:0}59.33%,97%{opacity:1}100%{opacity:0}}
.c6-a7{animation:c6-r7 15s linear infinite}
@keyframes c6-r8{0%,66.67%{opacity:0}67.67%,97%{opacity:1}100%{opacity:0}}
.c6-a8{animation:c6-r8 15s linear infinite}
@keyframes c6-r9{0%,75.00%{opacity:0}76.00%,97%{opacity:1}100%{opacity:0}}
.c6-a9{animation:c6-r9 15s linear infinite}
@keyframes c6-r10{0%,83.33%{opacity:0}84.33%,97%{opacity:1}100%{opacity:0}}
.c6-a10{animation:c6-r10 15s linear infinite}
@keyframes c6-r11{0%,91.67%{opacity:0}92.67%,97%{opacity:1}100%{opacity:0}}
.c6-a11{animation:c6-r11 15s linear infinite}
@media (prefers-reduced-motion:reduce){.c6-mv{animation:none;transform:translateX(350px)}.c6-a0,.c6-a1,.c6-a2,.c6-a3,.c6-a4,.c6-a5,.c6-a6,.c6-a7,.c6-a8,.c6-a9,.c6-a10,.c6-a11{animation:none;opacity:1}}
</style>
<text class="c6-ttl" x="60" y="40">60 s of a field recording (synthetic, illustrative), graded in 5 s windows</text>
<text class="c6-lbl" x="10" y="160">pitch</text>
<text class="c6-lbl" x="18" y="176">↑</text>
<rect class="c6-bg" x="60" y="70" width="840" height="170" rx="4"/>
<line class="c6-hiss" x1="64" y1="212" x2="81" y2="212"/>
<line class="c6-hiss" x1="302" y1="212" x2="311" y2="212"/>
<line class="c6-hiss" x1="255" y1="220" x2="267" y2="220"/>
<line class="c6-hiss" x1="610" y1="204" x2="625" y2="204"/>
<line class="c6-hiss" x1="189" y1="227" x2="201" y2="227"/>
<line class="c6-hiss" x1="589" y1="221" x2="598" y2="221"/>
<line class="c6-hiss" x1="807" y1="222" x2="816" y2="222"/>
<line class="c6-hiss" x1="415" y1="204" x2="431" y2="204"/>
<line class="c6-hiss" x1="251" y1="213" x2="264" y2="213"/>
<line class="c6-hiss" x1="282" y1="230" x2="296" y2="230"/>
<line class="c6-hiss" x1="511" y1="208" x2="523" y2="208"/>
<line class="c6-hiss" x1="256" y1="212" x2="272" y2="212"/>
<line class="c6-hiss" x1="196" y1="209" x2="216" y2="209"/>
<line class="c6-hiss" x1="734" y1="225" x2="753" y2="225"/>
<line class="c6-hiss" x1="561" y1="209" x2="572" y2="209"/>
<line class="c6-hiss" x1="358" y1="227" x2="371" y2="227"/>
<line class="c6-hiss" x1="358" y1="227" x2="376" y2="227"/>
<line class="c6-hiss" x1="379" y1="226" x2="391" y2="226"/>
<line class="c6-hiss" x1="709" y1="207" x2="722" y2="207"/>
<line class="c6-hiss" x1="460" y1="216" x2="471" y2="216"/>
<line class="c6-hiss" x1="488" y1="216" x2="503" y2="216"/>
<line class="c6-hiss" x1="546" y1="204" x2="560" y2="204"/>
<line class="c6-hiss" x1="332" y1="218" x2="349" y2="218"/>
<line class="c6-hiss" x1="363" y1="217" x2="382" y2="217"/>
<line class="c6-hiss" x1="376" y1="215" x2="392" y2="215"/>
<line class="c6-hiss" x1="325" y1="211" x2="336" y2="211"/>
<line class="c6-hiss" x1="718" y1="206" x2="728" y2="206"/>
<line class="c6-hiss" x1="572" y1="230" x2="585" y2="230"/>
<line class="c6-hiss" x1="340" y1="228" x2="357" y2="228"/>
<line class="c6-hiss" x1="572" y1="202" x2="585" y2="202"/>
<line class="c6-hiss" x1="198" y1="216" x2="216" y2="216"/>
<line class="c6-hiss" x1="523" y1="203" x2="534" y2="203"/>
<line class="c6-hiss" x1="113" y1="226" x2="125" y2="226"/>
<line class="c6-hiss" x1="126" y1="211" x2="138" y2="211"/>
<line class="c6-hiss" x1="417" y1="205" x2="434" y2="205"/>
<line class="c6-hiss" x1="759" y1="232" x2="769" y2="232"/>
<line class="c6-hiss" x1="609" y1="217" x2="626" y2="217"/>
<line class="c6-hiss" x1="665" y1="209" x2="678" y2="209"/>
<line class="c6-hiss" x1="165" y1="226" x2="182" y2="226"/>
<line class="c6-hiss" x1="116" y1="215" x2="131" y2="215"/>
<line class="c6-hiss" x1="433" y1="221" x2="441" y2="221"/>
<line class="c6-hiss" x1="122" y1="228" x2="136" y2="228"/>
<line class="c6-hiss" x1="622" y1="226" x2="641" y2="226"/>
<line class="c6-hiss" x1="540" y1="219" x2="551" y2="219"/>
<line class="c6-hiss" x1="673" y1="220" x2="692" y2="220"/>
<line class="c6-hiss" x1="824" y1="217" x2="841" y2="217"/>
<line class="c6-hiss" x1="822" y1="225" x2="842" y2="225"/>
<line class="c6-hiss" x1="693" y1="209" x2="710" y2="209"/>
<line class="c6-hiss" x1="806" y1="231" x2="823" y2="231"/>
<line class="c6-hiss" x1="732" y1="224" x2="745" y2="224"/>
<line class="c6-hiss" x1="323" y1="208" x2="339" y2="208"/>
<line class="c6-hiss" x1="873" y1="214" x2="883" y2="214"/>
<line class="c6-hiss" x1="577" y1="224" x2="586" y2="224"/>
<line class="c6-hiss" x1="76" y1="225" x2="89" y2="225"/>
<line class="c6-hiss" x1="831" y1="232" x2="840" y2="232"/>
<line class="c6-hiss" x1="476" y1="228" x2="492" y2="228"/>
<line class="c6-hiss" x1="661" y1="230" x2="677" y2="230"/>
<line class="c6-hiss" x1="411" y1="218" x2="429" y2="218"/>
<line class="c6-hiss" x1="352" y1="207" x2="363" y2="207"/>
<line class="c6-hiss" x1="611" y1="205" x2="623" y2="205"/>
<line class="c6-hiss" x1="670" y1="224" x2="678" y2="224"/>
<line class="c6-hiss" x1="597" y1="224" x2="606" y2="224"/>
<line class="c6-hiss" x1="386" y1="216" x2="397" y2="216"/>
<line class="c6-hiss" x1="310" y1="221" x2="325" y2="221"/>
<line class="c6-hiss" x1="66" y1="229" x2="83" y2="229"/>
<line class="c6-hiss" x1="316" y1="209" x2="326" y2="209"/>
<line class="c6-hiss" x1="223" y1="228" x2="237" y2="228"/>
<line class="c6-hiss" x1="478" y1="204" x2="495" y2="204"/>
<line class="c6-hiss" x1="272" y1="219" x2="288" y2="219"/>
<line class="c6-hiss" x1="527" y1="216" x2="536" y2="216"/>
<path class="c6-call" opacity=".55" d="M141.2 138.0 Q145.4 141.4 149.6 168.6"/>
<path class="c6-call" opacity=".55" d="M159.4 138.0 Q163.6 141.4 167.8 168.6"/>
<path class="c6-call" opacity=".55" d="M177.6 138.0 Q181.8 141.4 186.0 168.6"/>
<path class="c6-call" opacity=".55" d="M211.2 138.0 Q215.4 141.4 219.6 168.6"/>
<path class="c6-call" opacity=".55" d="M229.4 138.0 Q233.6 141.4 237.8 168.6"/>
<path class="c6-call" opacity=".55" d="M247.6 138.0 Q251.8 141.4 256.0 168.6"/>
<path class="c6-call" opacity=".35" d="M356.8 95.5 L363.8 124.4"/>
<path class="c6-call" opacity=".35" d="M379.2 95.5 L386.2 124.4"/>
<path class="c6-call" opacity=".55" d="M421.2 138.0 Q425.4 141.4 429.6 168.6"/>
<path class="c6-call" opacity=".55" d="M439.4 138.0 Q443.6 141.4 447.8 168.6"/>
<path class="c6-call" opacity=".55" d="M457.6 138.0 Q461.8 141.4 466.0 168.6"/>
<path class="c6-call" opacity=".35" d="M426.8 95.5 L433.8 124.4"/>
<path class="c6-call" opacity=".35" d="M449.2 95.5 L456.2 124.4"/>
<path class="c6-call" opacity=".35" d="M636.8 95.5 L643.8 124.4"/>
<path class="c6-call" opacity=".35" d="M659.2 95.5 L666.2 124.4"/>
<path class="c6-call" opacity=".55" d="M701.2 138.0 Q705.4 141.4 709.6 168.6"/>
<path class="c6-call" opacity=".55" d="M719.4 138.0 Q723.6 141.4 727.8 168.6"/>
<path class="c6-call" opacity=".55" d="M737.6 138.0 Q741.8 141.4 746.0 168.6"/>
<line x1="130.0" y1="70" x2="130.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="200.0" y1="70" x2="200.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="270.0" y1="70" x2="270.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="340.0" y1="70" x2="340.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="410.0" y1="70" x2="410.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="480.0" y1="70" x2="480.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="550.0" y1="70" x2="550.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="620.0" y1="70" x2="620.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="690.0" y1="70" x2="690.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="760.0" y1="70" x2="760.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<line x1="830.0" y1="70" x2="830.0" y2="240" stroke="var(--border,#d1d5db)" stroke-width="1" stroke-dasharray="3 4"/>
<text class="c6-lbl" x="850" y="258">time →</text>
<text class="c6-lbl" x="60" y="258">0 s</text>
<rect class="c6-win c6-mv" x="60" y="64" width="70.0" height="182" rx="4"/>
<text class="c6-lbl" x="60" y="270">sites 1 and 2: one answer per 5 s window</text>
<rect class="c6-cell" x="62.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a0"><text class="c6-ans" x="95.0" y="300">nocall</text></g>
<rect class="c6-cell" x="132.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a1"><text class="c6-ans" x="165.0" y="300">amerob</text></g>
<rect class="c6-cell" x="202.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a2"><text class="c6-ans" x="235.0" y="300">amerob</text></g>
<rect class="c6-cell" x="272.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a3"><text class="c6-ans" x="305.0" y="300">nocall</text></g>
<rect class="c6-cell" x="342.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a4"><text class="c6-ans" x="375.0" y="300">norcar</text></g>
<rect class="c6-cell" x="412.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a5"><text class="c6-ans" x="445.0" y="294">amerob</text><text class="c6-ans" x="445.0" y="310">norcar</text></g>
<rect class="c6-cell" x="482.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a6"><text class="c6-ans" x="515.0" y="300">nocall</text></g>
<rect class="c6-cell" x="552.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a7"><text class="c6-ans" x="585.0" y="300">nocall</text></g>
<rect class="c6-cell" x="622.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a8"><text class="c6-ans" x="655.0" y="300">norcar</text></g>
<rect class="c6-cell" x="692.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a9"><text class="c6-ans" x="725.0" y="300">amerob</text></g>
<rect class="c6-cell" x="762.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a10"><text class="c6-ans" x="795.0" y="300">nocall</text></g>
<rect class="c6-cell" x="832.0" y="280" width="66.0" height="46" rx="4"/>
<g class="c6-a11"><text class="c6-ans" x="865.0" y="300">nocall</text></g>
<text class="c6-ttl" x="60" y="366">site 3: one answer for the whole file, here: amerob norcar</text>
</svg>
<figcaption>Sites 1 and 2 are graded window by window, so every empty 5 s stretch needs its own nocall; site 3 gets one answer per file. Values illustrative.</figcaption>
</figure>

This was a **code competition**: a Kaggle notebook read the hidden audio offline and wrote `submission.csv` within 9 hours on CPU or 2 hours on GPU. Free public external data and pretrained models were allowed; many teams used Rohan Rao's (Vopani's) extended xeno-canto crawl.

## 2. What made it hard

**Domain shift.** The model trains on close, loud, single-bird recordings and is graded on distant, overlapping soundscapes: a kind of input it has seldom seen. Every winning idea below either moves training toward the test (augmentation), moves decisions toward caution (thresholds, votes), or finds validation that resembles the test.

**Weak labels.** A file's label says "a robin is in this recording", not where. A 40-second file might hold six seconds of robin. Label a random 5-second crop "robin" and you sometimes teach the network that silence is a robin.

**Missing labels.** Secondary labels were optional; a recordist who heard a cardinal might not tag it. Teams split on using them, weighting them, or masking them out.

**`nocall` is scored.** Predicting `nocall` on an empty window was a true positive; a bird there was a false positive. Most minutes of a field recording are empty, so false alarms cost a lot.

**A small public board.** The public leaderboard used only 27% of the test (per 6th place), and the only labelled soundscapes were two example files from the California Academy of Sciences. 1st place: "My CV didn't match the public LB at all, so I mainly relied on the LB for feedback." The setup for a shake-up.

## 3. The metric on a toy example

The metric was the **row-wise micro-averaged F1 score**. In plain words: for each row (one 5-second window, or one site 3 file), compare the set of birds you predicted with the set that is true, score that row with F1, then average the row scores. F1 for one row is

$$F_1 = \frac{2\,TP}{|\text{truth}| + |\text{predicted}|}$$

where $TP$ is the number of birds in both sets. If you predict exactly the right set, $F_1 = 1$. If you predict nothing that is true, $F_1 = 0$. Partial overlap lands in between.

![Worked metric example: three 5-second windows with truth and prediction sets, per-row F1 of 1.00, 0.00 and 0.67 averaging 0.56, then the same rows with nocall predicted on the empty window averaging 0.89](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-3.webp)

Work the left panel by hand. Window A: truth {amerob}, prediction {amerob}, one match out of 1 + 1 items, $F_1 = 2/2 = 1.00$. Window B is empty, so the truth is {nocall}, but the model guessed {amerob}: no match, $F_1 = 0$. Window C holds a robin and a cardinal; the model found only the robin: $F_1 = 2 \times 1 / (2 + 1) = 0.67$. The average is $(1.00 + 0 + 0.67)/3 = 0.56$.

Now answer `nocall` on window B: its score jumps from 0 to 1 and the average goes to $(1 + 1 + 0.67)/3 = 0.89$. A correctly silent window is worth as much as a perfectly named bird, which is why the winners spent so much effort on *not* predicting.

## 4. The scorecard

![Slope chart from public rank to private rank for the top ten, with the winner rising from 7th, 10th place rising from 20th, the public leader Colibri falling to 39th and HOPE rising from about 360th to 21st](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-4.webp)

Ranks 2 to 6 were all in the public top six, but the winner came from 7th and 10th place from 20th. Colibri led the public board and finished 39th; HOPE climbed from around 360th to 21st by trusting its own validation.

| Rank | Team | Private F1 | Public rank | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Ryan Wong | 0.681 | 7 | SED, DenseNet121 | 30 s clips, 13 models, clip AND frame threshold 0.3, 4-of-13 vote | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution) |
| 2 | Niw | 0.677 | 3 | CNN on mel, 5 s | 20k files hand-cleaned, field-like augmentation, file-level boost | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution) |
| 3 | Is this a Pigeon? | 0.675 | 4 | CNN on mel, 5 s | union-target mixup, test-derived backgrounds, neighbour-window sum | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution) |
| 4 | [DimaBert]UsuSani | 0.670 | 6 | CNN on mel + deltas | EfficientNet B3 to B5, checkpoint averaging, example-audio F1 | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution) |
| 5 | The Birds by Alfred Hitchcock | 0.669 | 5 | SED, PANNs | hand-built test-like validation with 50/60/80% nocall | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution) |
| 6 | Deepでポン | 0.668 | 2 | SED, ResNeSt50 | 3-stage label correction, 11 EMA models | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts) |
| 7 | [CP-JKU] Three Geese and a GAN | 0.668 | 13 | SED, PANN CNN | 20 s species set, then 5 s search | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/cp-jku-three-geese-and-a-gan-7th-place-solution-wr) |
| 8 | 这也太难了吧 | 0.663 | 15 | CNN on mel, 5 s | 3-clip mixing, SED pseudo strong labels | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution) |
| 9 | Dee is a BIRD | 0.658 | 11 | CNN + GRU + attention | retrained one attention layer over 3 backbones | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dee-is-a-bird-9th-place-solution) |
| 10 | Barázdabillegető | 0.649 | 20 | PANNs CNN14 | additive noise datasets, eBird-informed thresholds | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/bar-zdabilleget-10th-place-solution) |

The gap from 1st to 10th is 0.032 F1, and a [forum post](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183216) noted that public weights shared during the contest would have landed near 34th. The top teams won on how they fed their models and how they listened to them.

### How much of the score is just silence

A forum post by [fkubota](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183224) reported that a submission answering `nocall` on every row scores **0.544 public and 0.577 private**. That single fact reframes the whole leaderboard. It means more than half of the winning score is earned by the empty windows, and it means the private 73% held a larger share of silence than the public 27% (the all-silent answer gains 0.033 by moving from one to the other).

![The silence baseline: an all-nocall submission scores 0.544 public and 0.577 private, the winner 0.616 and 0.681, so the gain over saying nothing is 0.072 public and 0.104 private](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-21.webp)

Subtract the floor. The winner's selected ensemble sits $0.616 - 0.544 = 0.072$ above silence on the public board and $0.681 - 0.577 = 0.104$ above it on the private one. Every choice that trades a little recall for fewer false alarms (a higher threshold, one more required vote) was therefore worth more on private than the public board could show. This is my reading of the two baseline numbers, not something a winner wrote, but it fits the README table in the next section: moving from 3 required votes to 4 cost 0.001 public and gained 0.002 private.

**Assessment:** the most useful thing a competitor could have done in the first week was submit the constant answer. It costs one submission, gives the floor of the metric, and, run against local field audio, shows whether a validation set has the right amount of silence.

## 5. The winning solution: Ryan Wong

### The intuition: one model, two locks

Think of a guard watching blurry footage who raises an alarm only if she believes someone came in today **and** can point to the moment on tape. Ryan Wong's rule was the same: a bird goes into a 5-second window only if the model believes it is in the surrounding 30-second clip and in that window. Then thirteen guards vote, and four must agree.

### The mechanism, slot by slot

**Front end.** 32 kHz audio (per his [README](https://github.com/ryanwongsa/kaggle-birdsong-recognition)) to a mel spectrogram. The writeup does not give mel parameters, but the repository configs do: window 1,024, hop 320, 64 mel bands, 50 Hz to 14,000 Hz. The key choice: **30-second training clips**, and "2 30 second clips per audio" at evaluation. A 30-second clip of a focal recording almost always contains the labelled bird, so the label is true for the clip even when false for most 5-second pieces.

**Backbone.** He started from Hidehisa Arai's public [introduction to sound event detection](https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection) notebook, built on PANNs (pretrained audio neural networks, [Kong et al., 2019](https://arxiv.org/abs/1912.10211)). Observation: "the default SED model had over 80 million parameters". Hypothesis: with ~100 files per class, something smaller "wouldn't overfit as much". So: "a pretrained densenet121", attention block reduced to 1024.

**Head and pooling.** A **sound event detection (SED) head** lets a model trained only on clip labels still say *when*. Picture a row of tiny classifiers, one per time frame, each giving a probability per species (`framewise_output`), and a second row of attention weights saying how much each frame counts. The clip answer (`clipwise_output`) is the attention-weighted average. Training sees only the clip answer; the frame answers come free. He "replaced the clamp on the attention with tanh", a smooth squash instead of a hard cut.

![Rank 1 mechanism over a 30-second spectrogram: frame-level probability and attention weight curves, the clip-level output as their weighted average, and six 5-second windows where a bird is kept only if both clip-level and frame-level scores pass 0.3](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-5.webp)

The robin's calls raise its frame curve and attention, and its clip score clears 0.3, so those windows pass. A cardinal blip reaches 0.35, but the cardinal's clip score is 0.12, so the second lock stays shut: "a threshold of 0.3 on the `framewise_output` and 0.3 on the `clipwise_output` to reduce the impact of false positives."

**Labels and loss.** A custom `SedScaledPosNegFocalLoss` with a `secondary_factor` mask, but he "mainly used the default values, which was just BCELoss" (binary cross-entropy: one yes/no question per species). Dropping primary labels at random to lift secondary birds was tried on two models and abandoned. No external data, no nocall class: thresholds handle silence.

**Augmentation.** Pink and Gaussian noise, random-SNR noise, gain, SpecAugment (random stripes blanked out of the spectrogram), and mixup on 4 of 13 models. The configs show that not every model got every item, as the next subsection sets out.

**Training.** AdamW (weight decay 0.01), cosine schedule with warm-up, batch 28, 50 epochs (100 with mixup); a 4-fold set without mixup, a 4-fold set with it, a 5-fold set without: 13 models.

**Inference.** The writeup describes ten TTA (test-time augmentation) copies ("adding the same audio sample 10 times in the batch and enabling Spec Augmentation"), then the two locks per model, then the vote. The published notebook does not actually apply that augmentation; see below.

![Rank 1 voting: thirteen model votes for three candidate birds in one window with a cut at four votes, next to the real public and private scores for three, four and five votes](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-6.webp)

The right half comes from his README. Single models scored "between 0.585-0.605 on the Public LB". The vote at 3 required scored 0.617 public / 0.679 private; at 4, 0.616 / 0.681; at 5, 0.609 / 0.679. Public preferred 3; he picked 4 ("too risky" otherwise) and gained 0.002 on private. More agreement trades recall for precision, and precision was worth more than the 27% public slice suggested.

An illustrative toy of the two locks and the vote (not his code; invented probabilities; output actually run):

```python
import numpy as np

# Illustrative toy, not Ryan Wong's code.
# One 30 s clip, 3 candidate birds, 6 windows of 5 s, 13 models.
rng = np.random.default_rng(0)
birds = ["amerob", "norcar", "bkcchi"]

def one_model_says(clip_prob, frame_prob, thr_clip=0.3, thr_frame=0.3):
    # A bird is "on" in a window only if BOTH locks open.
    return (clip_prob[:, None] > thr_clip) & (frame_prob > thr_frame)

# Fake model outputs: amerob is really calling in windows 1 and 2.
votes = np.zeros((3, 6), dtype=int)
for m in range(13):
    clip = np.array([0.62, 0.12, 0.25]) + rng.normal(0, 0.08, 3)
    frame = np.array([
        [0.10, 0.70, 0.65, 0.15, 0.10, 0.10],   # amerob
        [0.05, 0.10, 0.35, 0.05, 0.10, 0.05],   # norcar: one blip
        [0.10, 0.20, 0.30, 0.20, 0.10, 0.10],   # bkcchi
    ]) + rng.normal(0, 0.08, (3, 6))
    votes += one_model_says(clip, frame)

for b, v in zip(birds, votes):
    print(f"{b}: votes per window {v.tolist()}")
keep = votes >= 4
for w in range(6):
    found = [b for b, k in zip(birds, keep[:, w]) if k]
    print(f"window {w}: {' '.join(found) or 'nocall'}")
```

```console
amerob: votes per window [0, 13, 13, 0, 0, 0]
norcar: votes per window [0, 0, 0, 0, 0, 0]
bkcchi: votes per window [0, 1, 2, 1, 0, 0]
window 0: nocall
window 1: amerob
window 2: amerob
window 3: nocall
window 4: nocall
window 5: nocall
```

The cardinal blip gets no votes (its clip lock is shut), the chickadee's near-misses collect at most 2 of 13, and empty windows come out `nocall`. The real code: [inference notebook](https://www.kaggle.com/taggatle/cornell-birdcall-identification-1st-place-solution) and [training example](https://www.kaggle.com/taggatle/example-training-notebook).

### What the repository and notebook add

The [repository](https://github.com/ryanwongsa/kaggle-birdsong-recognition) (MIT licence) is small and complete enough to check the writeup line by line. These are readings of the source; I did not execute it.

**Three model families, not one recipe.** The 13 models are 4 folds without mixup, 5 folds without mixup and 4 folds with mixup, and their configs differ:

| Family | Augmentation in config | Batch size | Epochs |
| --- | --- | --- | --- |
| 4 folds, no mixup | Gaussian noise, Gaussian SNR (p 0.3 each), pink noise (p 0.5) | 24 | 50 |
| 5 folds, no mixup | the above family plus gain of up to 15 dB and short noise bursts | 28 | 50 |
| 4 folds, mixup | as the first row, plus spectrogram mixup with alpha 1 | 32 | 50, then 50 more resumed at learning rate 0.0005 |

So the writeup's single list (batch 28, gain, 100 epochs for mixup) is a merge of three setups. That matters if you try to reproduce it: the diversity the vote feeds on came partly from these differences.

**The attention block** is three lines. The only changes from the public baseline that the head carries are the `tanh` and the smaller width:

```python
# src/models/sed_models.py, AttBlock.forward (MIT, Ryan Wong)
# x: (n_samples, n_in, n_time)
norm_att = torch.softmax(torch.tanh(self.att(x)), dim=-1)
cla = self.nonlinear_transform(self.cla(x))
x = torch.sum(norm_att * cla, dim=2)
return x, norm_att, cla
```

Line by line: `self.att` scores every time frame for every species; `tanh` bounds those scores to between minus 1 and 1; `softmax` over time turns them into weights that sum to 1; `self.cla` plus a sigmoid gives the per-frame probability; the weighted sum is the clip answer. The bound has a concrete consequence. No frame's weight can exceed any other's by more than a factor of $e^2 \approx 7.4$, so over a 30-second clip the attention cannot collapse onto one loud frame. The source is [sed_models.py](https://github.com/ryanwongsa/kaggle-birdsong-recognition/blob/master/src/models/sed_models.py).

**The loss is plain BCE.** Every final config sets `secondary_factor=1.0`, gamma 0 and alpha 1, which turns the custom focal loss back into binary cross-entropy. Two of the no-mixup models (folds 2 and 3) keep the abandoned experiment, with `primary_drop_out_factor=0.3`.

**The SpecAugment TTA is a no-op.** The inference notebook calls `model.eval()` before predicting, and the stripe-dropping layer returns its input unchanged outside training mode. Dropout is off too. So the ten copies of a chunk are identical and their mean equals a single pass. This is a static reading of the published notebook, not a rerun, and the private score is unaffected either way: the copies cost runtime and change nothing. It is a good reason to assert in code that test-time copies actually differ.

**A site 3 rule the writeup omits.** For the whole-file rows, the notebook pools the birds voted into every 5-second row of the file and counts them again with a limit of 4, so a species must survive the model vote in at least four windows to be reported for the file. That is a third lock, on persistence.

The voting itself, paraphrased as pseudocode from the [inference notebook](https://www.kaggle.com/taggatle/cornell-birdcall-identification-1st-place-solution) (the notebook states no licence in its source):

```python
# for each row_id: pool the species names from all 13 per-model submissions
votes = count(species for model in models for species in model[row_id] if species != "nocall")
answer = [s for s, n in votes.items() if n >= vote_lim]   # vote_lim = 4; empty means nocall
```

### The ablation he did publish: votes and thresholds

The [README](https://github.com/ryanwongsa/kaggle-birdsong-recognition) carries the closest thing to an ablation table from any winner of this competition:

| Models | Votes needed | Clip / frame threshold | Public | Private |
| --- | --- | --- | --- | --- |
| 13 | 3 | 0.3 / 0.3 | 0.617 | 0.679 |
| 13 | 4 | 0.3 / 0.3 | 0.616 | **0.681** (selected) |
| 13 | 4 | 0.3 / 0.5 | 0.615 | 0.679 |
| 13 | 5 | 0.3 / 0.3 | 0.609 | 0.679 |
| 13 | 5 | 0.3 / 0.5 | 0.606 | 0.676 |
| 13 | 3 | 0.3 / 0.5 | 0.614 | 0.679 |
| 9 (no mixup) | 2 | 0.3 / 0.5 | 0.614 | 0.669 |
| 9 (no mixup) | 3 | 0.3 / 0.5 | 0.613 | 0.676 (second pick) |
| 9 (no mixup) | 4 | 0.3 / 0.5 | 0.610 | 0.675 |

![Rank 1 ensemble table as a chart: public and private F1 for 13-model and 9-model vote and threshold settings, with the selected 4-vote row highlighted](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-17.webp)

Read it in three cuts. **Votes:** with 13 models at 0.3 / 0.3, private is 0.679, 0.681, 0.679 for 3, 4 and 5 votes. The vote count is a flat optimum, so the choice of 4 over 3 is worth 0.002 and no more. **Frame threshold:** raising it from 0.3 to 0.5 costs 0.000 to 0.003 private at matched votes. Also flat. **Models:** at 3 votes and 0.3 / 0.5, going from 9 models to 13 (adding the mixup family) moves private from 0.676 to 0.679, and at 2 votes the 9-model set drops to 0.669. The mixup models are worth about as much as the vote tuning.

What is large is the step from one model to the vote. He puts single models at 0.585 to 0.605 public, and the ensemble at 0.616: the vote is worth 0.011 to 0.031 on that board. In the comments he calls voting "the major factor" and says the individual models sat in the silver region; he also mentions one early single model, not in the ensemble, that scored 0.605 public and 0.674 private. That last number is a caution against over-crediting the ensemble, since one lucky single model was within 0.007 of first place on private and nobody could have known which.

**Assessment:** the gain is real and transferable (majority voting cuts false positives when the metric pays for silence), but the fine setting is not: every row between 3 and 5 votes is within 0.006 of the winner. Compute was modest. His README shows a GCP setup with a single T4; training time and inference time were not published.

### The decision log

| # | Kind | What | Writeup says | CV / LB |
| --- | --- | --- | --- | --- |
| 1 | Observation | Baseline SED model is huge for ~100 files per class | "the default SED model had over 80 million parameters" | not stated |
| 2 | Hypothesis | A smaller backbone will overfit less | "it was much smaller and wouldn't overfit as much" | not stated |
| 3 | Decision | DenseNet121, attention block 1024, tanh instead of clamp | "I also replaced the clamp on the attention with tanh" | not stated |
| 4 | Observation | Local CV does not track the board | "My CV didn't match the public LB at all" | not stated |
| 5 | Evidence | The positive-class loss term predicts LB direction | "When loss value of `F_loss_1` increased it generally meant that it would do worse on the LB" | not stated |
| 6 | Experiment | Randomly drop primary labels to lift secondary predictions | "I gave up on the approach ... running out of time and resources" | used on 2 models, effect not stated |
| 7 | Decision | Two locks: clip and frame thresholds | "a threshold of 0.3 on the `framewise_output` and 0.3 on the `clipwise_output`" | not stated |
| 8 | Evidence | Single models are weak; the ensemble carries | "generally ranged between 0.585-0.605 on the Public LB" | 0.585 to 0.605 public |
| 9 | Decision | 4 votes over the public-best 3 votes | "I didn't select the 3 votes approach as I thought it was too risky" | 3 votes 0.617 / 0.679; 4 votes 0.616 / 0.681 (public / private) |
| 10 | Evidence | Second pick, 9 models, 3 votes | "scored 0.676 private, 0.613 public LB" | 0.676 private |

Rows 4 and 5: with no trustworthy validation he still found a local number (the positive-class loss) that moved with the board. Row 9 won the competition: the conservative setting, chosen against the public evidence.

## 6. Second place: Niw

### The idea: make the training audio sound far away

Niw ([GitHub](https://github.com/vlomme/Birdcall-Identification-competition)) attacked domain shift at the source: make training birds sound distant. "In the real world, the upper frequencies fade faster with distance", so "with a probability of 0.5" he lowered the upper frequencies of training spectrograms.

![Rank 2 and rank 10 augmentations: one clean focal call shown with high pitches faded, with power contrast at 0.5 and at 3, with rain and talking added, and with three files mixed, plus rank 10's additive noise sources](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-7.webp)

Fading the highs mimics distance. **Power contrast** raises the spectrogram to a random power between 0.5 and 3: at 0.5 faint things become visible, at 3 only the strongest stroke survives. Rain, conversations, white, pink and band noise are added; 1 to 3 files are mixed; speed is nudged slightly. His trade-off note: "Increasing the noise level increases recall, but reduces precision."

### The mechanism

**Data cleaning.** First he listened: "I manually went through 20 thousand training files and deleted large segments without the target bird." The brute-force answer to weak labels.

**Front end.** Precomputed mels for "a weak PC": 21,952 Hz, `n_fft` 892, hop 245, 224 mel bands, 224 x 448 images, mostly 5-second chunks (one model on 2.5 s).

**Backbones.** ImageNet-pretrained; "the best was efficientnet-b0, resnet50, densenet121", and "Large networks worked slightly worse than small ones", like 1st place's row 2.

**Labels and loss.** BCE with logits, primary 1, background birds 0.3: "probably there, but quieter". A 265th nocall class "didn't help much"; pseudo-labels made "the quality decreased slightly".

**Validation.** Only "validation files similar to the test sample"; how they were built is not stated.

**Inference.** Six models, predictions "squared, averaged, and the root was extracted" (a power mean that lets a confident model count more), which "slightly increased" the score. Then: "If there was a bird in the segment, I increased the probability of finding it in the entire file."

![Whole-file evidence: rank 7 finds a species set on 20-second windows at threshold 0.5 and searches only those species on 5-second windows at 0.3; ranks 2 and 17 let a confident hit in one window raise the same bird across the whole file](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-8.webp)

The bottom lane is Niw's boost: a bird heard clearly once is probably still nearby, so a faint later call gets the benefit of the doubt. The top lane is 7th place's version (section 8). His best unselected submission "would have given me first place".

### What the code shows

Niw's [repository](https://github.com/vlomme/Birdcall-Identification-competition) and [submission notebook](https://www.kaggle.com/vlomme/surfin-bird-2nd-place) carry no licence, so what follows is pseudocode in my own words. The notebook lists six checkpoints: one ResNet50, four EfficientNet-B0s (one of them trained on 150 classes, the others on 264 birds plus `nocall`) and one ResNet50 on 2.5-second inputs. He reports that three 5-second models did nearly as well as all six.

The training mixture is built in the power domain, which is how sounds add in air:

```python
image = zeros
repeat:                                      # 1 to 3 recordings, stop with p = 0.3 after each
    m = mel_power(random_crop) ** U(0.5, 3.5)     # per-recording contrast
    image += m * U(1, 101)                        # random loudness
    labels |= birds_of(recording)                 # union, background birds at 0.3
image += mel_power(no_bird_recording) * U(0.5, 1.5) * image.max()
add noise layers (each with p = 0.9), fade high frequencies (p = 0.5), contrast again
```

Three details differ from the writeup. The first-stage power runs from 0.5 to 3.5 rather than to 3, and there are later contrast stages. A bird-free recording is always added, which the writeup lists only as noise. And the **pink noise never happens**: the code builds the frequency ramp that would make the noise pink, then does not use it, and adds a second layer of flat white noise instead. The training run had two white-noise injections. It still scored 0.677, which tells you the exact noise colour was not load-bearing.

**The file-level boost, exactly.** The writeup says only that a found bird gets a higher probability across the file. The code does this, per species:

```python
boost = 0
for window in file:
    if p[window] >= 0.5:
        boost = max(boost + p[window] / 70, 0.15)   # first hit alone gives 0.15
boost = min(boost, 0.3)
p_final = p + boost                                 # every window; then threshold at 0.5
```

One confident window lowers the effective bar for that species from 0.5 to 0.35 everywhere in the file. Each further confident window adds only about 0.013, so it takes roughly a dozen more to reach the cap of 0.3 (an effective bar of 0.2).

![Rank 2 file-level boost on one bird across six windows: raw probabilities where only one window passes 0.5, then the same windows raised by 0.15 where three pass](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-22.webp)

Worked through: probabilities 0.90, 0.10, 0.42, 0.05, 0.38, 0.20 give one passing window before the boost. Adding 0.15 gives 1.05, 0.25, 0.57, 0.20, 0.53, 0.35, so windows 1, 3 and 5 pass. The model ensemble before it is a root mean square (square the six probabilities, average, take the root), which leans toward the more confident models.

No per-augmentation score deltas were published, in the writeup, the comments or the repository, so which augmentation carried the result is unknown. The author also links a [talk in Russian](https://www.youtube.com/watch?v=qo26VH7ER-k); I could not obtain a transcript and have used nothing from it. A [BirdCLEF 2021 solution by Conde and others](https://arxiv.org/abs/2107.04878) later reused this team's ResNet-50 and EfficientNet-B0 together with the winner's models, which is evidence that the weights carried over to a new field test.

**Assessment:** the file boost is the most portable idea here, cheap and applicable to any windowed detector where sources persist. The constants (70, 0.15, 0.3) are hand-set and specific to ten-minute files. Hand-cleaning 20,000 files is the least portable part: it is weeks of listening, and teams 3 and 6 bought part of the same effect with out-of-fold predictions.

### The decision log

| # | Kind | What | Writeup says | CV / LB |
| --- | --- | --- | --- | --- |
| 1 | Decision | Hand-clean the training set | "I manually went through 20 thousand training files and deleted large segments without the target bird." | not stated |
| 2 | Hypothesis | Test birds are far, so fade the highs | "In the real world, the upper frequencies fade faster with distance" | not stated |
| 3 | Observation | Noise trades recall for precision | "Increasing the noise level increases recall, but reduces precision." | not stated |
| 4 | Decision | Soft label for background birds | "For the main birds, the label was 1. For birds in the background 0.3." | not stated |
| 5 | Decision | Validate only on test-like files | "only on validation files similar to the test sample" | not stated |
| 6 | Experiment | nocall class and pseudo-labels | "it didn't help much"; "the quality decreased slightly" | not stated |
| 7 | Evidence | Power-mean beats plain averaging | "The rating slightly increased, compared to simple averaging." | not stated |
| 8 | Decision | File-level boost | "If there was a bird in the segment, I increased the probability of finding it in the entire file." | not stated |

Where he disagreed with the winner: 5-second clips cleaned by hand, against 30-second clips where attention finds the bird. Opposite routes to a model that is not taught that silence is a bird.

## 7. Third place: Is this a Pigeon?

### The idea: augmentation is the bridge, and mixup must not lie

The team ([GitHub](https://github.com/TheoViel/kaggle_birdcall_identification)) opened with: "Data augmentation is the key to reduce the discrepancy between train and test."

First, **background noise from the test world**: a public [`bird-backgrounds`](https://www.kaggle.com/theoviel/bird-backgrounds) dataset of the bird-free parts of the two example soundscapes plus hand-picked freesound bird-detection samples, a random 5-second slice added to training clips, with Gaussian noise "up to 0.5" SNR on top.

Second, a fix to **mixup**. Standard mixup blends two inputs 0.6/0.4 and blends labels the same way, which suits a cat/dog photo blend. But overlay a robin clip and a cardinal clip and both birds are fully audible. So the target is "the union of the original targets": robin 1, cardinal 1.

![Union-target mixup: a robin spectrogram plus a cardinal spectrogram overlay into one mixture whose target is robin 1 and cardinal 1, not 0.6 and 0.4, with rank 8's three-clip OR and rank 4's max-target variants](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-9.webp)

Mixing ran with probability 0.5 and Beta parameter 5 (blend weights near the middle). The inset shows the same rule found independently: 4th took the max of targets, 8th the OR of three clips' labels.

### The mechanism

**Crops.** Random 5-second crops, refined by **out-of-fold confidence**: a model trained on other folds scores each piece for its labelled bird, and training draws high-scoring pieces. A model-made version of Niw's hand-cleaning.

**Backbones and training.** ResNeXt50, ResNeXt101 (README weights `wsl`), two ResNeSt50 variants, 5 folds each. 40 epochs (30 with external data), linear schedule, 5% warm-up, LR 0.001, batch 64, halved for ResNeXt101 on "a single 2080Ti". "We had no reliable validation strategy."

**Post-processing.** Zero everything below T = 0.5; for sites 1 and 2 add each window to its two neighbours; keep at most the top 3 birds per window. The order of the first two steps matters, and the notebook also weights each neighbour by 0.5. Paraphrased from the [inference notebook](https://www.kaggle.com/theoviel/inference-theo) (latest public version):

```python
p = p * (p >= 0.5)                                   # zero first
score = p + 0.5 * p_previous_window + 0.5 * p_next_window
birds = top_k(score >= 0.5, k=min(count, 3))
```

![Rank 3 post-processing as coded: seven window probabilities, the same after zeroing values below 0.5, then neighbour-weighted scores in which the second window is filled from its two confident neighbours](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-16.webp)

With probabilities 0.62, 0.40, 0.70, 0.20, 0.35, 0.55, 0.30, zeroing leaves 0.62, 0, 0.70, 0, 0, 0.55, 0. The scores become 0.62, 0.66, 0.70, 0.35, 0.275, 0.55, 0.275, so windows 1, 2, 3 and 6 pass. Window 2 is rescued because both neighbours are confident ($0.5 \times 0.62 + 0.5 \times 0.70 = 0.66$). A bird that hovers at 0.35 to 0.40 in every window is not rescued at all, because every value is zeroed before anything is added. The rule fills gaps between confident hits; it does not accumulate weak evidence.

### The shake-up inside one team

| Model | Public F1 | Private F1 |
| --- | --- | --- |
| ResNeXt50, with extra xeno-canto | 0.606 | 0.675 |
| ResNeXt101, with extra xeno-canto | 0.606 | 0.661 |
| ResNeSt50 | 0.612 | 0.641 |
| ResNeSt50, improved crops | 0.617 | 0.620 |

Best on public (0.617) was worst on private (0.620); tied-worst on public was best on private. "Both our resnest were overfitting to public LB", and "our best submission is actually the 5-fold ResNext50 alone".

### The decision log

| # | Kind | What | Writeup says | CV / LB |
| --- | --- | --- | --- | --- |
| 1 | Hypothesis | Augmentation closes the train/test gap | "Data augmentation is the key to reduce the discrepancy between train and test." | not stated |
| 2 | Decision | Union targets in mixup | "we define the target associated to `x` as the union of the original targets" | p = 0.5, Beta 5 |
| 3 | Experiment | Crops by OOF confidence | "selecting them based on out-of-fold confidence was also used" | 0.617 public / 0.620 private |
| 4 | Observation | No trustworthy validation | "We had no reliable validation strategy" | not stated |
| 5 | Evidence | More data helps, public-tuned models overfit | "both our resnest were overfitting to public LB" | table above |
| 6 | Decision | Threshold, neighbour sum, per-site aggregation | "For the site 3, we aggregate using the max" | T = 0.5, top 3 |
| 7 | Evidence | Single model beats the blend on private | "Our best submission is actually the 5-fold ResNext50 alone" | 0.675 private |

### What the repository adds

The [code](https://github.com/TheoViel/kaggle_birdcall_identification) is MIT-licensed and keeps training logs. The union-label mixup is one line that differs from standard mixup:

```python
# src/training/train.py (MIT, Theo Viel)
if np.random.rand() < mixup_proba:
    x, y_a, y_b, _ = mixup_data(x.cuda(), y_batch.cuda(), alpha=alpha)
    y_batch = torch.clamp(y_a + y_b, 0, 1)

y_pred = model(x.cuda())
```

`mixup_data` blends the two spectrograms with a Beta(5, 5) weight and hands back both label vectors; instead of blending them with the same weight, the code adds them and clips to 1. ([train.py](https://github.com/TheoViel/kaggle_birdcall_identification/blob/master/src/training/train.py#L114-L118).) The confidence-weighted crop is equally small: `np.random.choice` over per-second probabilities picks the start second, then a random sub-second offset is added ([transforms.py](https://github.com/TheoViel/kaggle_birdcall_identification/blob/master/src/data/transforms.py#L79-L94)).

**Budget, from the logs**, on a single 2080Ti: ResNeSt50 about 270 s per epoch without external data (about 3 hours per fold), ResNeXt50 with external data about 1,060 to 1,235 s per epoch (about 9 hours per fold, 40,479 training and 4,275 validation files in fold 1). Parameters: ResNeXt50 23.5M, ResNeSt50 24.7M, ResNeXt101 87.3M. Front end: 32 kHz, 5-second crops, 128 mels from 20 Hz to 16 kHz, noise added at 0 to 2 dB signal-to-noise.

The validation numbers show why they could not choose. Final-epoch fold scores were 0.780 to 0.794 for ResNeXt50, 0.801 to 0.809 for ResNeXt101 and 0.800 to 0.809 for the confidence-cropped ResNeSt50. That ranks ResNeXt50 **last** on clean validation, and it was first on private by 0.014 or more. Clean-file validation was not merely noisy, it pointed the wrong way here.

**Two places where code and writeup differ.** For site 3 the writeup says they aggregate by max; the published notebook sums the thresholded windows. Any single surviving window still gets a bird into the candidate list either way, but the ordering under the per-duration cap (2 birds for files up to 7 s, rising to 10) then favours birds heard often. And the latest notebook ends with a vote requiring 2 of 3 model families, which the writeup does not mention; only the latest version (not the linked one) could be read, so it may not match the submission. Theo also told a commenter that the cap of 3 birds changed nothing: "Score is the same, so this part of our post-processing is useless".

**Assessment:** the union-label mixup and field backgrounds are the parts to reuse, and several other top teams arrived at them independently. The neighbour sum is a gap filler with a modest reach. The team's own conclusion, that their best submission was one ResNeXt50 alone, means the post-processing and data choices carried this finish, not the blend.

Where they disagreed with the winner: no SED head, no long clips, 0.675 with a plain CNN on 5-second crops.

## 8. Ranks 4 to 10

### 4th: [DimaBert]UsuSani

Instead of copying one log-mel into the three colour channels an ImageNet network expects, they stacked the log-mel, its **first-order delta** (how fast loudness changes) and its **second-order delta** (how fast that change changes). "It worked the best."

![Rank 4 input: one synthetic call as log-mel, first-order delta and second-order delta, stacked as three channels into an EfficientNet](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-11.webp)

In the delta panels the call's onsets light up while steady hiss goes dark: a cheap "attend to edges in time". EfficientNet B3 to B5 "pretrained on noisy student", a "2 Layer Dropout->Liner->Relu" head with multi-sample dropout, 32 kHz audio RMS-trimmed, secondary labels, BCE. Augmentation (gain, ESC-50 and example-audio backgrounds, a low-frequency cutoff, mixup with max targets) "boosted performance (~2%)". F1 on the example soundscapes "correlates well with LB till 0.607 point"; the three best checkpoints per fold by that score were weight-averaged. Final: 7 experiments, 0.624 public / 0.67 private. SE-ResNeXts "did not work at all".

**What the public notebook adds.** The team's [inference and training-tips notebook](https://www.kaggle.com/vladimirsydor/4-th-place-solution-inference-and-training-tips) annotates each experiment with its public score, which makes it the richest ablation list in the top five. All rows are 5-fold EfficientNets with deltas and secondary labels; "XC" is the extra xeno-canto crawl.

| Experiment (B3 unless stated) | Threshold | Public F1 |
| --- | --- | --- |
| Secondary labels only, no mixup, no XC | not stated | 0.582 |
| Label smoothing 0.1 | not stated | 0.593 |
| Label smoothing 0.05 | not stated | 0.596 |
| Mixup p 0.5 | not stated | 0.598 |
| Mixup p 0.75 | 0.5 | 0.601 |
| Mixup p 0.75 + XC, ReLU head | 0.5 | 0.607 |
| Mixup p 0.75 + XC, multiscale head | 0.4 | 0.613 |
| B4, mixup p 0.75 + XC | 0.4 | 0.610 |
| B5, mixup p 0.75 + XC, multiscale head | 0.5 | 0.607 |
| B3, nocall data times 10 | not stated | 0.606 |

These are single submissions against a 27% board, so differences of a few thousandths are noise. The pattern that survives: mixup at 0.75 is worth about 0.019 over no mixup, extra data about 0.006 more, label smoothing does not help, and B5 is no better than B3. The blends were nearly flat: all 14 good experiments (70 models) scored 0.623 public and 0.669 private, while 4 with external data plus 3 without (35 models) scored 0.624 and 0.670. Halving the ensemble cost nothing.

Two implementation details correct the writeup. Its "LowFrequency CutOff" augmentation is coded as a **low-pass** filter at 5 to 7 kHz, which removes high frequencies, the same distance effect Niw simulated. And the head has three linear layers, not two. The submission threshold was 0.3 with a plain mean over 35 models, `max` over windows for site 3 and no other post-processing. Mixup was a sum of waveforms with an OR of labels, then peak normalisation. Training crops were 5 seconds, drawn with probability proportional to window energy, so silent stretches are rarely sampled as "bird".

**Assessment:** delta channels and energy-weighted cropping are cheap and reusable. The example-audio score correlated with the leaderboard only up to 0.607 and then became, in their words, nearly useless, which is the expected life of a validation set made of two files.

### 5th: The Birds by Alfred Hitchcock

5th place built validation that looked like the test: "500-800 clips" from 6 external records and the 2 example soundscapes, as three sets with 50%, 60% and 80% `nocall`.

![Validation compositions: rank 5's three sets with 50, 60 and 80 percent nocall, rank 18's synthetic set of 46 percent multi-bird and 54 percent nocall clips, against a plain training-fold split with no nocall at all](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-12.webp)

A training-fold split has no empty clips, the opposite of the test; several nocall ratios show how a threshold behaves as silence grows. Models: PANNs ResNet38 and CNN14 with decision-level attention, trained on "12 and 15 second clips (128 mels)" (10 to 30 s beat 5 s), inferred on 5 s, plus a few EfficientNets. Label smoothing 0.2 and energy-based or model-derived segmentation labels; backgrounds, pink and brown noise, pitch shift, low-pass, SpecAugment, mixup. "No sophisticated postprocessing": thresholds 0.3 and 0.4, "20 mins with `kaiser_fast`" resampling. A nocall class "didn't work", nor did an EfficientNet-B4 attention head.

**The receptive-field finding.** The most transferable observation in this writeup is about why long-clip training failed for one architecture. An EfficientNet-B4 with an attention head, trained on 10 to 30 second clips, fell apart on 5-second inference. His diagnosis: the network's receptive field (how much input one output position looks at) was about 630, against about 200 for PANNs Cnn14. A model that learned to reason over that much context sees a 5-second window mostly as padding. Replacing 5x5 kernels with 3x3, or removing blocks, fixed it but threw away the pretrained weights.

![Receptive field widths drawn to scale: the rank 7 networks at 103, 119 and 284 input frames, and the figures rank 5 quoted, 630 for EfficientNet against about 200 for PANNs Cnn14](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-20.webp)

7th place reported the same quantity for its networks (103, 119 and 284 input frames wide), measured on its own front end, so the two sets of numbers should not be compared directly. Both teams treated it as a design choice worth naming.

His [posted validation curves](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183300) show the three nocall-ratio test sets rising over training from roughly 0.49 to 0.57–0.65 and from roughly 0.60 to 0.70–0.74 (read from the image by eye, so approximate). Other details from the comments: max and average-plus-max pooling segmented better than average pooling; he tried mean, voting and rank-renormalised blends, found no local gain from any, yet the mean ensemble gave a large leaderboard boost. He also had unexplained private submissions above 0.670 two weeks before the end. CPMP, a well-known grandmaster, commented that this was the only top solution with a cross-validation that mimicked the test.

No code, repository or paper from this team turned up.

**Assessment:** the validation design is the thing to copy, and it was built in the last two days from 6 external records plus 2 examples, so it is small. The receptive-field check is a five-minute calculation that would have saved a model family. The label-smoothing and segmentation-label choices have no published deltas.

### 6th: Deepでポン

Hidehisa Arai, solo on Kaggle and also the author of the public SED notebook, built on the same PANNs-style SED family as the public notebook most top teams started from. Their contribution is **label correction in three stages**, shown on one clip below.

![Rank 6 label correction in three stages on one 60-second clip: clip label only, a missing second species added from out-of-fold predictions above 0.9, then per-chunk labels from thresholded frame predictions ANDed with the given labels](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-13.webp)

Stage 1: PANNs SED on random 30-second chunks, given labels: about 0.575 to 0.578 public. Stage 2: on files with no secondary labels, add any non-primary species whose out-of-fold score exceeds 0.9: about 0.60. Stage 3: threshold out-of-fold `framewise_output` (0.3 to 0.7), max over each chunk, `logical_and` with the given labels, so a chunk keeps only labels the file has and the model hears there: "around 0.61x". Encoder ResNeSt50 (plus EfficientNet-B0 with focal loss), three input channels (log-mel, PCEN, `power_to_db(melspec ** 1.5)`), loss `1.0 * loss_att + 0.5 * loss_max`, waveform noise, pitch and volume augmentation. Final: 11 EMA models; the extended dataset "bumped up the score" only in the ensemble. Mixup, noisy student and bigger EfficientNets did not work. [Code](https://github.com/koukyo1994/kaggle-birdcall-6th-place).

**The stage ladder.** His [slides](https://speakerdeck.com/koukyo1994/6th-place-solution-to-cornell-birdcall-identification-challenge) give public and private scores per stage, the cleanest ablation-like table in the top ten:

| Stage | What changed | Public | Private |
| --- | --- | --- | --- |
| 1 | PANNs Cnn14 SED, 5 folds, given labels | 0.578 | 0.619 |
| 2 | ResNeSt50 SED, three input channels, found labels | 0.601 | 0.655 |
| 3 | 11 models with chunk labels, EMA, weighted blend | 0.628 | 0.668 |

![Rank 6 stage ladder as a chart: public and private F1 rising across three stages](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-18.webp)

Stage 2 added 0.023 public and 0.036 private; stage 3 added 0.027 and 0.013. Stage 2 bundles a bigger backbone, new channels and new labels, so the table cannot say which of the three did the work. By his account stage 1 alone was in the silver zone and stage 2 in the gold zone.

**The label correction in code.** The stage 3 rule is a `logical_and` between the labels a file claims and the labels the model hears in the chunk:

```python
# src/dataset.py (MIT, Hidehisa Arai)
weak_labels = np.zeros(len(BIRD_CODE), dtype=int)
weak_labels[BIRD_CODE[ebird_code]] = 1
for second_label in secondary_labels:
    if NAME2CODE.get(second_label) is not None:
        second_code = NAME2CODE[second_label]
        weak_labels[BIRD_CODE[second_code]] = 1
weak_labels_soft = labels.max(axis=0)
weak_labels_bin = (weak_labels_soft >= self.threshold).astype(int)

weak_labels = np.logical_and(weak_labels, weak_labels_bin).astype(int)
```

Lines 1 to 6 rebuild the file's label vector from the metadata; `labels.max(axis=0)` takes each species' highest out-of-fold frame probability in the chunk; the threshold (0.3 to 0.7 across configs, 0.5 by default) binarises it; the AND keeps only species that pass both. The model can remove a label but never invent one, which is why this version of pseudo-labelling did not run away. The stage 2 rule is the opposite and narrower: add a species above 0.9, only on clips that had exactly one label. ([dataset.py](https://github.com/koukyo1994/kaggle-birdcall-6th-place/blob/84811ab091a65aa6d7171b2eab1339d0c48b5350/src/dataset.py#L1002-L1012).)

**Configs.** Stage 1: 55 epochs, Adam at 0.001, batch 32, 30-second crops. Stages 2 and 3: 75 epochs, batch 24, 128 mels from 20 Hz to 16 kHz, 20-second training and 30-second validation crops. The [inference notebook](https://www.kaggle.com/hidehisaarai1213/birdcall-resnestsed-effnet-b0-ema-all-th04) blends the 11 models with hand-set weights (0.25 on one ResNeSt and 0.25 on the extended-data model, down to 0.01), which the slides say were chosen on the public board, then applies one threshold of 0.4 to every class.

**Where code and writeup differ.** The writeup lists focal loss for the EfficientNet-B0, but the published configs for it select a BCE loss (clip BCE plus 0.5 times BCE on the framewise maximum). The "EMA" averages weights as `0.1 * average + 0.9 * current`, so the saved weights are dominated by the latest step and the smoothing is far weaker than the usual exponential moving average. And the third input channel, `power_to_db(melspec ** 1.5)`, is 1.5 times the first channel in decibels before per-image standardisation, so it is close to a duplicate apart from how the 80 dB floor clips it (my reading; a commenter asked the same question and got no answer). The README also says it is a re-implementation whose full pipeline was not re-run.

**Assessment:** the AND rule is the best label-repair idea in the competition for its cost: one extra training pass, no hand work. It only removes labels, so it cannot recover a bird the recordist missed. The blend weights tuned on the public board are the fragile part, and 2nd on public became 6th on private.

### 7th: [CP-JKU] Three Geese and a GAN

Four researchers from JKU Linz (Jan Schlüter, Khaled Koutini, Lukas Martak, Paul Primus) reused Jan's [BirdCLEF 2018 code](https://github.com/f0k/birdclef2018), described in [his 2018 paper](http://ofai.at/~jan.schlueter/pubs/2018_birdclef.pdf), ported it to PyTorch with 15 days left and finished 7th with 23 submissions. Their [repository](https://github.com/CPJKU/kagglebirds2020) is MIT-licensed, and their [slides](https://docs.google.com/presentation/d/10m0W13sJozYmfWPcPlaBg1j-MOW7p6w_-Tp3pG5KGE0/edit) record every step with its public score.

**Models and data.** 22,050 Hz, 30-second excerpts, 80 mels from 27.5 Hz to 10 kHz with a learnable log scaling, per-band median subtraction and batch normalisation over time. A small CNN (3.6M parameters), a ResNet (3.73M) and a [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) Cnn14 (about 78M, pretrained on AudioSet), with log-mean-exp pooling over time. All labelled species, foreground and background, count as positives. Bird-free noise from [Chernobyl BiVA](https://doi.org/10.5285/be5639e9-75e9-4aa3-afdd-65ba80352591) and [BirdVox-full-night](https://zenodo.org/record/1205569) is mixed in, sometimes alone with an all-zero target. On an RTX 2080 Ti: 6 to 8 hours per model; the final 3 PANNs ran over the test in 4 minutes.

The front-end step that no other top team listed is median subtraction, three lines:

```python
# definitions/models/audioclass/frontend.py (MIT, CP-JKU)
class SubtractMedian(nn.Module):
    def forward(self, x):
        return x - x.median(-1, keepdim=True).values
```

For each mel band it subtracts the median over time, so a constant hum or wind floor becomes zero and only changes survive ([frontend.py](https://github.com/CPJKU/kagglebirds2020/blob/f86b459389b1d0b0af96ebc9252ffc8496c272e8/definitions/models/audioclass/frontend.py#L163-L168)).

**The development ladder** (slides, public F1):

| Step | Days before deadline | Public F1 |
| --- | --- | --- |
| BirdCLEF 2018 port, start | 15 | 0.570 |
| PyTorch and a larger training set | 12 | 0.570 |
| PCEN (per-channel energy normalisation) | 11 | 0.572 |
| Median subtraction | 8 | 0.578 |
| Threshold 0.3 | 6 | 0.572 |
| Random stereo downmix, ResNet, 5-model ensemble | 6 | 0.580 |
| Chernobyl and BirdVox noise | 4 | 0.581 |
| Receptive-field-regularised nets | 4 | 0.559 |
| AudioSet PANN in the ensemble | 2 | 0.587 |
| Two-stage inference | 25 hours | 0.600 |
| Different model selection | 30 minutes | 0.601 |

![Rank 7 public leaderboard development ladder, flat for most steps with a dip for the regularised networks and a jump at two-stage inference](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-19.webp)

The largest gain over the previous best is not a model: two-stage inference, 0.587 to 0.600 (the AudioSet PANN row reads as plus 0.028, but it recovers from the dip and beats the earlier 0.581 by only 0.006). On private the same comparison is 0.657 to 0.667. The noise datasets, which the writeup presents as central, show only 0.001 public at the step where they entered.

**Validation-set ablations** from the writeup (a recordist-split 10%):

| Comparison | Scores |
| --- | --- |
| Mixup on the small CNN: none / alpha 0.1 / alpha 0.3 | 0.661 / 0.653 / 0.643 |
| PANN label smoothing: 0 / 1% / 5% | 0.690 / 0.682 / 0.687 |
| PANN pretrained / from scratch | 0.688 / 0.676 |
| PANN plain / born-again (retrained on its own predictions) | 0.690 / 0.685 |

Plain label-blending mixup hurt steadily, and pretraining added only 0.012. They also report that six local tasks, computed over 16 past submissions, showed no clear correlation with the public board.

**Two-stage inference, and the threshold they left on the table.** First find the file's species from 20-second windows, then allow only those in 5-second windows. In code:

```python
# predict_kagglebirds2020.py (MIT, CP-JKU)
if not only_global and options.filter_local_by_global:
    globalpreds, preds = preds[0], preds[1:]
    preds[:, (globalpreds < options.threshold)] = -np.inf
    thr = filtered_threshold
else:
    thr = threshold
```

Line 3 sets every species that failed the file-level gate to minus infinity, so no local window can name it ([predict_kagglebirds2020.py](https://github.com/CPJKU/kagglebirds2020/blob/f86b459389b1d0b0af96ebc9252ffc8496c272e8/predict_kagglebirds2020.py#L283-L289)). Reading the script, `preds` are logits while `options.threshold` is the raw 0.5, which would make the site 1 and 2 gate a probability of about 0.62 rather than the stated 0.5 (an inference from the source; I did not run it). Once the gate exists, the local threshold can drop very low:

| Local threshold after the gate | Private | Public |
| --- | --- | --- |
| 0.3 (the selected model set) | 0.668 | 0.601 |
| 0.2 (submitted late) | 0.676 | 0.599 |
| 0.1 (submitted late) | 0.680 | 0.606 |

The 0.2 and 0.1 rows come from a slightly different model set, whose 0.3 version scored 0.670. They state that 0.2 would have been 3rd and 0.1 or lower, even 0.02, 2nd. These are after-the-fact numbers, so they show headroom, not a result anyone could have chosen.

**Assessment:** gating local detections by a file-level species set is the single most effective post-processing idea measured in this competition (0.010 private, 0.013 public, on unchanged models), and it transfers to any long-recording detector. It depends on files long enough to have a meaningful species set.

### 8th: 这也太难了吧 ("this is too hard")

ResNeSt50d and RegNetY-040 on log-mel images (256 x 512, 320 x 768, 224 x 512) from random 5-second crops, plus Rohan Rao's data. Mixing summed three clips with random gains 0.8 to 1.2, drawn only from files without secondary labels so the OR of labels was trustworthy (the union rule again). Also Gaussian and background noise, shift, drop, clipping. For files with secondary labels, SED models on 10-second clips made pseudo strong labels; used everywhere they gave "too many false positives". Validation: record-wise F1, mimicking site 3. 80 epochs, because at 40 the "score is varying a lot". Ensemble: two 5-fold ResNeSt50d sizes plus 4-fold RegNetY. A nocall classifier, mp3 fine-tuning, mixup and more mel bins did not work.

**Reported scores and reasoning.** The writeup gives one single-fold line, "0.654/0.591/CV 0.75", without saying which figure is which; 0.654 is presumably private. The final blend was 14 models: 5 folds of ResNeSt50d at 256 x 512, 5 folds at 320 x 768 and 4 folds of RegNetY-040 at 224 x 512. Test-time augmentation with two half-hop shifts had no effect on the leaderboard or on validation. Using secondary labels raised record-wise F1 and lowered clip-wise F1, a clean example of a choice that depends on which unit is scored. More mel bins raised validation and lowered the leaderboard.

Two of the failures are instructive. The binary nocall classifier was trained on simulated silence and predicted almost everything as positive on competition audio, which the author attributes to a domain gap and shortcut learning. And fine-tuning on mp3-compressed audio, tried because the test seemed to carry extra compression, raised the public score somewhat but not the private one. That suspicion had a basis: host Sohier Dane wrote in the [forum](https://www.kaggle.com/competitions/birdsong-recognition/discussion/179253) that he re-encoded the wav files to mp3 with ffmpeg. No code, threshold values, optimiser or compute were published.

**Assessment:** mixing only files without secondary labels is a tidy way to make union labels trustworthy, at the price of discarding a part of the data from mixing. Its effect was not measured separately.

### 9th: Dee is a BIRD

CNN, then GRU, then attention: Noisy Student EfficientNets (B4, two B7s) turn 5-second clips of shape (501, 64) into a feature sequence, a GRU reads it in order, attention pools it. Primary labels for pre-training, secondary for fine-tuning; validation on gt_birdclef2020 with hand-labelled no-calls; Gaussian noise and SpecAugment, "No mixup"; AdamW, cosine, "single GPU".

![Rank 9 ensemble: three frozen Noisy Student EfficientNets with GRUs feed one newly trained attention layer that outputs clip and frame predictions](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-14.webp)

Instead of averaging outputs, they removed each model's attention layer and trained one new attention layer over the concatenated features, which can learn which backbone to trust when.

**Numbers and choices from the writeup and thread.** Batch 32 for B4 and 8 for B7 on one GPU, BCE loss, 5-second inputs of 501 frames by 64 mels. The author believed 224 or 300 mel bins would help but could not afford them, and had planned to stack Noisy Student EfficientNet-L2 models, which one GPU could not hold. Asked by CPMP about the sequence model, he replied that the GRU beat a Transformer head on the leaderboard although local validation was comparable, and suspected poor initialisation or optimisation in the Transformer; no scores for either were given. Validation used hand-labelled no-call segments from the BirdCLEF 2020 soundscapes, a different competition's field data with irrelevant species removed. A code release was mentioned in the thread, but none turned up.

**Assessment:** training one attention layer over frozen features is stacking with a time axis: it can weigh backbones differently from moment to moment, which a fixed average cannot. It is also a second model fitted on the same clean data, so its choices inherit the domain gap. No comparison against plain averaging was published, so treat the gain as unmeasured.

### 10th: Barázdabillegető

A "slightly modified CNN14" on 10-second chunks of each recording's first two minutes, 128 mels, 4 folds "stratified on the author" (our reading: so one recordist's style cannot leak across folds), early stopping on xeno-canto and BirdCLEF validation. Augmentation was additive only, from freefield1010, warblrb10k, BirdVox-DCASE-20k and Berlin museum animal sounds, plus mixing 1 to 3 birds. Their first blend scored 0.570 public and was already 0.649 private, their final score; eBird-informed threshold tweaks raised public "but did not improve nor hurt the private score". Probing: White-crowned Sparrow alone scored 0.1 public. Tesla T4, 3 to 8 hours per model.

**The probing numbers.** Beluga (Gábor Fodor), who had won the 2013 [MLSP bird challenge](https://github.com/gaborfodor/MLSP_2013) with template matching and a random forest, spent most submissions learning about the hidden test. Submitting one species at a time, he ranked the 264 by two years of eBird observation counts and found that popularity among birders, not the number of recordings, predicted presence: Red Crossbill (1,223 xeno-canto recordings, 84K observations) scored 0.000 on the public board, White-crowned Sparrow (474 recordings, 1.1M observations) scored 0.1. In a [feedback thread](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183696) he asked future hosts for unlabelled soundscapes and location and time metadata, and guessed that over 70% of calls came from about a dozen species (a guess, not a measurement).

He also listed what did not work: using secondary labels to improve primary ones through out-of-fold predictions, a separate nocall classifier, species frequency priors, blending normalised with unnormalised models, mixup, and more than 128 mels. His 2021 [follow-up app](https://github.com/gaborfodor/wave-bird-recognition) (MIT) ships a CNN14 recogniser with 128 mels and a 300 Hz to 11 kHz band; it is a later demo and not the competition pipeline, so its other settings should not be read back into this solution.

**Assessment:** his first blend already scored the private 0.649 he finished with, and later threshold edits moved only the public number. That is the clearest demonstration here that leaderboard probing bought knowledge of the public 27% and nothing else.

## 9. Every other writeup

Eleven more writeups, grouped by what they teach, each with its front end, model, labels, augmentation and inference.

### Long context and whole-file reasoning

**39th, Colibri ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public)), public leader.** Mels limited to 1 to 8 kHz (128 bands), since the test looked like upsampled 16 kHz audio. ResNeXt50 with frequency collapsed, multi-head self-attention over the whole file (a step every ~0.3 s), logsumexp pooling to global and 5-second predictions; trained on 20 and 40-second segments, secondary labels at 0.1, soft-label focal loss. Augmentation: mixup, white noise, "test noise", stretch, temporal dropout. Inference kept global birds (top 3 or 4), 5-second chunks above a threshold relative to their average, and a bird if both neighbours had it ("0.001+ boost"). CV ~0.80 to 0.83, yet the model "predicts nearly nothing" on the test examples; ensemble 0.628 public, 0.622 private.

**17th, 甜过初恋 ("sweeter than first love") ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process)).** Log-mel at 32 kHz, 128 bands, `n_fft` 2048, hop 512; 5-second clips kept only if SNR above 1e-3. A custom 9-layer CNN, a CRNN with a 2-layer BiGRU, and a CNN with an 8-head Transformer; BCE, label smoothing 0.05, balanced sampling up to 150 clips per bird, 5 folds, mixup at Beta(8, 8) because lower Beta values caused "much more FalsePositive". The named idea: file-level thresholds. Once a bird clears a high threshold anywhere in a file, a low threshold applies to it across the file. The writeup gives no values; the [repository](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution) (no licence, so described rather than copied) sets the base threshold at 0.3, counts a bird as confident above 0.5, lowers that bird to 0.1 file-wide, and in windows where it ranks near the top lowers it further, to at most 0.05. The released inference script loads only the five CRNN folds, so the submitted blend cannot be rebuilt from it. Niw's boost, written as a rule.

**13th, TMZ ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest)).** An out-of-fold ensemble picks the "hot" 5-second slices of each training file and stage 2 trains on them: public 0.582 to 0.596. EfficientNet B1/B2, SEResNeXt26, ResNeSt50 with attention or max SED heads (optional GRU), a 1D DenseNet; a 265th "nobird" class in some; freefield1010 distractors; noise, pitch, band-pass cuts, 2 to 3 bird mixup. Inference: union of 8 to 10 models with public-tuned thresholds, a nobird majority vote forcing `nocall`, about 1 h 30 min.

### Making nocall a class

**18th, Birdcall of Duty ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-)).** EfficientNet B1 to B3 on log-mel clipped to 300 Hz to 16 kHz, first or last 5 seconds of each clip. A 265th nocall class trained on freefield1010 field audio was "probably the most important single improvement". Secondary labels masked out of the loss, inverse-frequency class weights, test-audio noise blended in, up to 3 clips mixed with a max target, time and pitch varied by declaring a wrong sample rate. BCE, Adam, 60 epochs; threshold 0.7 from a synthetic CV of 46% multi-bird and 54% nocall clips that tracked both boards. The PANNs attention head "led to severe overfitting".

**33rd, adityasinha ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/adityasinha-33rd-place-solution)).** One fold of ResNeSt50 fed three mels with window sizes 1024, 1536 and 2048 as channels (sharper in time to sharper in pitch). Bird-free example audio and BirdCLEF 2020 segments as noise and as a nocall class; threshold 0.5; local CV matched private.

**36th, Oriental Honey-buzzard ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/oriental-honey-buzzard-36th-place-solution)).** Two heads (primary, background) trained in three steps ending with pseudo soft labels from the background head: "+0.004 in public and 0.006 in private". Mixup in the power domain (undo the log, add, re-log: how sounds really add) with union labels, described in his [two slides](https://speakerdeck.com/hoxomaxwell/cornell-birdcall-36th-place-solution); in the thread, others reported that quiet calls vanish after power-domain mixing. A binary ResNet18 call/nocall model gave a "big improvement in privateLB".

### Pseudo-labels and synthetic soundscapes

**21st, HOPE ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/hope-21st-place-write-up-stack-up)).** Stage-1 models at 16 kHz cut training audio into 1-second clips and kept 612K whose predicted species matched the label at probability 0.5 or more, plus 103K noise clips tagged by a PANN on AudioSet. Stage 3 "stacked up" 1 to 5 such clips into a 5-second mixture with summed, clamped labels (20% noise, 80% calls) plus audiomentations noise. Cnn14_16k, ResNeSt50d, EfficientNets; 5-model mean at 0.5. CV row F1 "0.94+", public 0.533, private 0.632: synthetic soundscapes from verified pieces, and the nerve to trust them. 8th's pseudo strong labels and 6th's chunk labels belong here too.

### Augmentation-led

**43rd ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/https-youtu-be-c8veywrbbzy-43rd-place-solution)).** Log-mel or [PCEN](http://www.justinsalamon.com/uploads/4/3/9/4/4394963/lostanlen_pcen_spl2018.pdf) with a high `fmin`, long silences cut. EfficientNets, ResNeSt50, Inception-v4s, SE-ResNeXt; BCE, no secondary labels. Augmentation: pink noise, up to 3 overlaid soundscapes, random Butterworth filters (low, high, band-pass, band-stop: crude stand-ins for distance and microphones), cutout, insect noise. ONNX to fit the runtime; square, mean, square-root blending.

**52nd, yuvaramsingh ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/yuvaramsingh-my-solution-for-my-first-medal-silver)).** ResNet18 SED with [adaptive auto pooling](https://arxiv.org/pdf/1804.10070.pdf) (learns per class whether to pool like a max or a mean), 20-second mixes, low-pass filtering, provided-audio backgrounds; two fold models at 0.30. Regrets: no external data, never beyond ResNet18.

### Simpler CNN ensembles

**101st, В питере - пить ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/101st-place-solution-top-8)).** From a fastai EfficientNet-B3 baseline at 0.554 to a ResNeSt50 (with Arai's head) plus MobileNetV2 on precomputed spectrograms with Gaussian, pink and background noise. The secondary-label model scored 0.569 public and 0.616 private: weak on public, best on private.

**165th, Takamichi Toda ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/takamichi-toda-167-place-solution)).** DenseNet features averaged over frequency, two 1D convolutions with softmax attention over time ([arXiv 1908.02876](https://arxiv.org/pdf/1908.02876.pdf)); BCE, 5 folds, 55 epochs, cosine warm restarts, SWA; gamma, frequency SpecAugment and mixup. Plus the longest "did not work" list (next section).

![Technique matrix: ranks 1 to 10 against ten techniques, filled for used, empty for not used or reported not working, question mark for not stated, with N of 10 counts per row](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-15.webp)

The matrix counts the top ten: noise injection 10 of 10, ensembles 9, secondary labels 8, external xeno-canto 7 (not the winner), mixing 7, test-like validation 6. The split that defines the year: SED attention head, clips of 10 seconds or more, model-made labels and file-level post-processing, 5 of 10 each. A question mark means "not stated", not "no".

## 10. What did not work

- **A separate nocall class**: "didn't help much" (2nd), "didn't work" (5th), hurt both boards (101st), a nocall classifier "nearly all positive" (8th), no gain (10th). Yet 18th's freefield1010 class was its "most important single improvement" and 36th's binary model helped private. Our reading: it works when the nocall examples are real field audio.
- **Plain mixup**: failed for 6th, 8th, 9th and 10th; low Beta values caused false positives (17th). Union or max targets (3rd, 4th, 8th, 18th) worked.
- **Bigger networks**: 2nd ("slightly worse"), 6th (larger EfficientNets).
- **Unrestricted pseudo-labels**: 2nd, 6th (noisy student), 8th ("too many false positives"), 10th. Restricted versions worked (6th's AND, 8th's subset, HOPE's filter).
- **Attention heads on some backbones**: 18th ("severe overfitting"), 5th (EfficientNet-B4).
- **Tuning to the public board**: 3rd's ResNeSt50s, 10th's thresholds, Colibri.
- **More mel bins** (8th, 10th); **loss swaps**: dice (18th), F1 and focal (101st), ArcFace and a row-wise F1 loss (43rd).
- **Label-blending mixup, measured**: 7th's validation fell 0.661, 0.653, 0.643 as alpha rose from none to 0.1 to 0.3. 4th's sum-and-OR version gained about 0.019 public over no mixup: the target rule, not the audio mixing, is what differs.
- **165th's list**: denoising, Transformer, WaveNet, secondary labels, threshold optimisation, CutMix, label smoothing, time SpecAugment, multi-sample dropout. Also mp3 fine-tuning (8th), loudness features and SE-ResNeXts (4th), test batch-norm statistics (5th), a 781-class call-type model (6th).

## 11. Lessons that transfer

1. **Move training toward the test.** Fade the highs (2nd), add backgrounds cut from test-like audio (3rd, 4th, 18th) or real field datasets (7th, 10th). Test-shaped augmentation, not generic augmentation.
2. **Make labels match what is audible**: listen (2nd), use clips long enough to contain the bird (1st), or AND model-made labels with given ones (6th).
3. **Silence is a score.** Two locks and a vote (1st), threshold and neighbour gap filling (3rd), file thresholds (17th): the best post-processing made the model slow to speak.
4. **Validate on something that looks like the test** (5th, 18th, HOPE), or trust nothing; tuning to the 27% slice cost 3rd's ResNeSt50s.
5. **Use the file's context**: a bird heard clearly once is probably still there (2nd, 7th, 17th, 3rd). This is the best-measured trick here (7th: 0.010 private on unchanged models).
6. **Check the code against the story.** In public repositories a test-time augmentation was inactive (1st), a pink noise was white (2nd) and an EMA barely averaged (6th). All three still placed in the top six, which also says those parts were not carrying the result.
7. **When unsure, be conservative**: 4 votes over 3 won 0.002; 3rd's best private run was a single model.

### If you enter a competition like this

- Listen to training files and test-like files first; write down how they differ.
- Build field-audio validation with a realistic share of empty windows; score several thresholds.
- Augment toward the test: distance, field backgrounds, overlapping birds with union targets.
- Decide how the model says "nothing here", and measure it.
- Decide before the deadline how you will pick submissions when public and validation disagree.

Next in this series: [*Rainforest Connection Species Audio Detection*](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) (true and false positive boxes as labels) and [*BirdCLEF 2021*](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) (nocall detection and site metadata). The ancestors are [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions); the noisy-label ideas trace to [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) and [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions).

## References

Ranks and scores come from the competition leaderboard and the teams' own writeups.

**Competition**

- [Overview](https://www.kaggle.com/competitions/birdsong-recognition)
- [Evaluation](https://www.kaggle.com/competitions/birdsong-recognition/overview/evaluation)
- [Data](https://www.kaggle.com/competitions/birdsong-recognition/data)
- [Public-weights baseline](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183216)
- [Winning Solutions Collection](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183265)
- [All-nocall baseline](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183224)
- [Host notes on resampling and mp3](https://www.kaggle.com/competitions/birdsong-recognition/discussion/179253)
- [xeno-canto](https://xeno-canto.org/)
- [Xeno-canto extended, A to M](https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-a-m)
- [Xeno-canto extended, N to Z](https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-n-z)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Ryan Wong | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution) | [repo](https://github.com/ryanwongsa/kaggle-birdsong-recognition) · [inference](https://www.kaggle.com/taggatle/cornell-birdcall-identification-1st-place-solution) · [training](https://www.kaggle.com/taggatle/example-training-notebook) · [source](https://github.com/ryanwongsa/kaggle-birdsong-recognition/blob/master/src/models/sed_models.py) | none found |
| 2nd | Niw | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution) | [repo](https://github.com/vlomme/Birdcall-Identification-competition) · [notebook](https://www.kaggle.com/vlomme/surfin-bird-2nd-place) | [talk](https://www.youtube.com/watch?v=qo26VH7ER-k) |
| 3rd | Is this a Pigeon? | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution) | [repo](https://github.com/TheoViel/kaggle_birdcall_identification) · [train](https://github.com/TheoViel/kaggle_birdcall_identification/blob/master/src/training/train.py#L114-L118) · [crops](https://github.com/TheoViel/kaggle_birdcall_identification/blob/master/src/data/transforms.py#L79-L94) · [notebook](https://www.kaggle.com/theoviel/inference-theo) · [backgrounds](https://www.kaggle.com/theoviel/bird-backgrounds) | none found |
| 4th | [DimaBert]UsuSani | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution) | [notebook](https://www.kaggle.com/vladimirsydor/4-th-place-solution-inference-and-training-tips) | none found |
| 5th | The Birds by Alfred Hitchcock | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution) | none found | [thread](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183300) |
| 6th | Deepでポン | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts) | [repo](https://github.com/koukyo1994/kaggle-birdcall-6th-place) · [dataset.py](https://github.com/koukyo1994/kaggle-birdcall-6th-place/blob/84811ab091a65aa6d7171b2eab1339d0c48b5350/src/dataset.py#L1002-L1012) · [notebook](https://www.kaggle.com/hidehisaarai1213/birdcall-resnestsed-effnet-b0-ema-all-th04) | [slides](https://speakerdeck.com/koukyo1994/6th-place-solution-to-cornell-birdcall-identification-challenge) |
| 7th | [CP-JKU] Three Geese and a GAN | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/cp-jku-three-geese-and-a-gan-7th-place-solution-wr) | [repo](https://github.com/CPJKU/kagglebirds2020) · [frontend](https://github.com/CPJKU/kagglebirds2020/blob/f86b459389b1d0b0af96ebc9252ffc8496c272e8/definitions/models/audioclass/frontend.py#L163-L168) · [predict](https://github.com/CPJKU/kagglebirds2020/blob/f86b459389b1d0b0af96ebc9252ffc8496c272e8/predict_kagglebirds2020.py#L283-L289) · [2018 code](https://github.com/f0k/birdclef2018) | [slides](https://docs.google.com/presentation/d/10m0W13sJozYmfWPcPlaBg1j-MOW7p6w_-Tp3pG5KGE0/edit) · [2018 paper](http://ofai.at/~jan.schlueter/pubs/2018_birdclef.pdf) |
| 8th | 这也太难了吧 | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution) | none found | none found |
| 9th | Dee is a BIRD | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dee-is-a-bird-9th-place-solution) | none found | none found |
| 10th | Barázdabillegető | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/bar-zdabilleget-10th-place-solution) | [2021 app](https://github.com/gaborfodor/wave-bird-recognition) · [2013 code](https://github.com/gaborfodor/MLSP_2013) | [feedback](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183696) |
| 13th | TMZ | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest) | none found | none found |
| 17th | 甜过初恋 | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process) | [repo](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution) | none found |
| 18th | Birdcall of Duty | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-) | none found | none found |
| 21st | HOPE | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/hope-21st-place-write-up-stack-up) | none found | none found |
| 33rd | adityasinha | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/adityasinha-33rd-place-solution) | none found | none found |
| 36th | Oriental Honey-buzzard | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/oriental-honey-buzzard-36th-place-solution) | none found | [slides](https://speakerdeck.com/hoxomaxwell/cornell-birdcall-36th-place-solution) |
| 39th | Colibri | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public) | none found | none found |
| 43rd | 43rd place | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/https-youtu-be-c8veywrbbzy-43rd-place-solution) | none found | none found |
| 52nd | yuvaramsingh | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/yuvaramsingh-my-solution-for-my-first-medal-silver) | [repo](https://github.com/yuvaramsingh94/Cornell-Birdcall-Identification-kaggle-solution) | none found |
| 101st | В питере - пить | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/101st-place-solution-top-8) | none found | none found |
| 165th | Takamichi Toda | [writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/takamichi-toda-167-place-solution) | [repo](https://github.com/trtd56/Birdcall) | none found |

**Code and earlier work**

- [Introduction to sound event detection](https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection)
- [audioset_tagging_cnn (PANNs)](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [Chernobyl BiVA dataset](https://doi.org/10.5285/be5639e9-75e9-4aa3-afdd-65ba80352591)
- [BirdVox-full-night dataset](https://zenodo.org/record/1205569)

**Papers**

- [PANNs (Kong et al., 2019)](https://arxiv.org/abs/1912.10211)
- [Per-Channel Energy Normalization (Lostanlen et al., 2018)](http://www.justinsalamon.com/uploads/4/3/9/4/4394963/lostanlen_pcen_spl2018.pdf)
- [Adaptive pooling operators (McFee et al., 2018)](https://arxiv.org/pdf/1804.10070.pdf)
- [Attention-based sound event detection (arXiv 1908.02876)](https://arxiv.org/pdf/1908.02876.pdf)
- [BirdCLEF 2021 follow-up reusing 2020 models (Conde et al., 2021)](https://arxiv.org/abs/2107.04878)

**Related posts on this blog**

- [Representing sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [Kaggle audio competitions](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Rainforest Connection Species Audio Detection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
- [2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [Freesound Audio Tagging 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
