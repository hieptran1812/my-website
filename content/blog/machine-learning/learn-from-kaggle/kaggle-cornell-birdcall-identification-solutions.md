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
readTime: 30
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

## 5. The winning solution: Ryan Wong

### The intuition: one model, two locks

Think of a guard watching blurry footage who raises an alarm only if she believes someone came in today **and** can point to the moment on tape. Ryan Wong's rule was the same: a bird goes into a 5-second window only if the model believes it is in the surrounding 30-second clip and in that window. Then thirteen guards vote, and four must agree.

### The mechanism, slot by slot

**Front end.** 32 kHz audio (per his [README](https://github.com/ryanwongsa/kaggle-birdsong-recognition)) to a mel spectrogram; mel parameters not stated. The key choice: **30-second training clips**, and "2 30 second clips per audio" at evaluation. A 30-second clip of a focal recording almost always contains the labelled bird, so the label is true for the clip even when false for most 5-second pieces.

**Backbone.** He started from Hidehisa Arai's public [introduction to sound event detection](https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection) notebook, built on PANNs (pretrained audio neural networks, [Kong et al., 2019](https://arxiv.org/abs/1912.10211)). Observation: "the default SED model had over 80 million parameters". Hypothesis: with ~100 files per class, something smaller "wouldn't overfit as much". So: "a pretrained densenet121", attention block reduced to 1024.

**Head and pooling.** A **sound event detection (SED) head** lets a model trained only on clip labels still say *when*. Picture a row of tiny classifiers, one per time frame, each giving a probability per species (`framewise_output`), and a second row of attention weights saying how much each frame counts. The clip answer (`clipwise_output`) is the attention-weighted average. Training sees only the clip answer; the frame answers come free. He "replaced the clamp on the attention with tanh", a smooth squash instead of a hard cut.

![Rank 1 mechanism over a 30-second spectrogram: frame-level probability and attention weight curves, the clip-level output as their weighted average, and six 5-second windows where a bird is kept only if both clip-level and frame-level scores pass 0.3](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-5.webp)

The robin's calls raise its frame curve and attention, and its clip score clears 0.3, so those windows pass. A cardinal blip reaches 0.35, but the cardinal's clip score is 0.12, so the second lock stays shut: "a threshold of 0.3 on the `framewise_output` and 0.3 on the `clipwise_output` to reduce the impact of false positives."

**Labels and loss.** A custom `SedScaledPosNegFocalLoss` with a `secondary_factor` mask, but he "mainly used the default values, which was just BCELoss" (binary cross-entropy: one yes/no question per species). Dropping primary labels at random to lift secondary birds was tried on two models and abandoned. No external data, no nocall class: thresholds handle silence.

**Augmentation.** Pink and Gaussian noise, random-SNR noise, gain, SpecAugment (random stripes blanked out of the spectrogram), and mixup on 4 of 13 models. Parameters not stated.

**Training.** AdamW (weight decay 0.01), cosine schedule with warm-up, batch 28, 50 epochs (100 with mixup); a 4-fold set without mixup, a 4-fold set with it, a 5-fold set without: 13 models.

**Inference.** Ten TTA copies ("adding the same audio sample 10 times in the batch and enabling Spec Augmentation"), the two locks per model, then the vote.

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

**Post-processing.** Zero everything below T = 0.5; for sites 1 and 2 add each window to its two neighbours; keep at most the top 3 birds per window (site 3: max over the file, count tied to length).

![Rank 3 post-processing: seven windows of one bird's probability, none passing 0.5 on their own, and the neighbour-summed scores where six of seven pass, followed by the top-3 cap](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-10.webp)

With invented probabilities: a softly calling bird scores 0.35, 0.40, 0.30 in three windows, none above 0.5, but each window plus neighbours sums to about 1. A singing bird is rarely a one-window event; noise often is. The top-3 cap stops a busy window collecting every species.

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

Where they disagreed with the winner: no SED head, no long clips, 0.675 with a plain CNN on 5-second crops.

## 8. Ranks 4 to 10

### 4th: [DimaBert]UsuSani

Instead of copying one log-mel into the three colour channels an ImageNet network expects, they stacked the log-mel, its **first-order delta** (how fast loudness changes) and its **second-order delta** (how fast that change changes). "It worked the best."

![Rank 4 input: one synthetic call as log-mel, first-order delta and second-order delta, stacked as three channels into an EfficientNet](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-11.webp)

In the delta panels the call's onsets light up while steady hiss goes dark: a cheap "attend to edges in time". EfficientNet B3 to B5 "pretrained on noisy student", a "2 Layer Dropout->Liner->Relu" head with multi-sample dropout, 32 kHz audio RMS-trimmed, secondary labels, BCE. Augmentation (gain, ESC-50 and example-audio backgrounds, a low-frequency cutoff, mixup with max targets) "boosted performance (~2%)". F1 on the example soundscapes "correlates well with LB till 0.607 point"; the three best checkpoints per fold by that score were weight-averaged. Final: 7 experiments, 0.624 public / 0.67 private. SE-ResNeXts "did not work at all".

### 5th: The Birds by Alfred Hitchcock

5th place built validation that looked like the test: "500-800 clips" from 6 external records and the 2 example soundscapes, as three sets with 50%, 60% and 80% `nocall`.

![Validation compositions: rank 5's three sets with 50, 60 and 80 percent nocall, rank 18's synthetic set of 46 percent multi-bird and 54 percent nocall clips, against a plain training-fold split with no nocall at all](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-12.webp)

A training-fold split has no empty clips, the opposite of the test; several nocall ratios show how a threshold behaves as silence grows. Models: PANNs ResNet38 and CNN14 with decision-level attention, trained on "12 and 15 second clips (128 mels)" (10 to 30 s beat 5 s), inferred on 5 s, plus a few EfficientNets. Label smoothing 0.2 and energy-based or model-derived segmentation labels; backgrounds, pink and brown noise, pitch shift, low-pass, SpecAugment, mixup. "No sophisticated postprocessing": thresholds 0.3 and 0.4, "20 mins with `kaiser_fast`" resampling. A nocall class "didn't work", nor did an EfficientNet-B4 attention head.

### 6th: Deepでポン

This team built on the same PANNs-style SED family as the public notebook most top teams started from. Their contribution is **label correction in three stages**, shown on one clip below.

![Rank 6 label correction in three stages on one 60-second clip: clip label only, a missing second species added from out-of-fold predictions above 0.9, then per-chunk labels from thresholded frame predictions ANDed with the given labels](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-13.webp)

Stage 1: PANNs SED on random 30-second chunks, given labels: about 0.575 to 0.578 public. Stage 2: on files with no secondary labels, add any non-primary species whose out-of-fold score exceeds 0.9: about 0.60. Stage 3: threshold out-of-fold `framewise_output` (0.3 to 0.7), max over each chunk, `logical_and` with the given labels, so a chunk keeps only labels the file has and the model hears there: "around 0.61x". Encoder ResNeSt50 (plus EfficientNet-B0 with focal loss), three input channels (log-mel, PCEN, `power_to_db(melspec ** 1.5)`), loss `1.0 * loss_att + 0.5 * loss_max`, waveform noise, pitch and volume augmentation. Final: 11 EMA models; the extended dataset "bumped up the score" only in the ensemble. Mixup, noisy student and bigger EfficientNets did not work. [Code](https://github.com/koukyo1994/kaggle-birdcall-6th-place).

### 7th: [CP-JKU] Three Geese and a GAN

The CP-JKU team reused Jan's [BirdCLEF 2018 SED model](https://github.com/f0k/birdclef2018) with the predictor replaced by "a pretrained CNN from Qiuqiang Kong's PANN repository", trained on 30-second snippets plus Rohan Rao's crawl, random-weight stereo downmix, bird-free noise from [Chernobyl BiVA](https://doi.org/10.5285/be5639e9-75e9-4aa3-afdd-65ba80352591) and [BirdVox-full-night](https://zenodo.org/record/1205569), BCE "against all labeled foreground and background species". Inference is the top lane of the whole-file figure: species set from 20-second windows at 0.5, then only those species searched in 5-second windows at 0.3. The high first threshold keeps candidates few; the low second one catches faint calls. Details: [repository](https://github.com/f0k/kagglebirds2020).

### 8th: 这也太难了吧 ("this is too hard")

ResNeSt50d and RegNetY-040 on log-mel images (256 x 512, 320 x 768, 224 x 512) from random 5-second crops, plus Rohan Rao's data. Mixing summed three clips with random gains 0.8 to 1.2, drawn only from files without secondary labels so the OR of labels was trustworthy (the union rule again). Also Gaussian and background noise, shift, drop, clipping. For files with secondary labels, SED models on 10-second clips made pseudo strong labels; used everywhere they gave "too many false positives". Validation: record-wise F1, mimicking site 3. 80 epochs, because at 40 the "score is varying a lot". Ensemble: two 5-fold ResNeSt50d sizes plus 4-fold RegNetY. A nocall classifier, mp3 fine-tuning, mixup and more mel bins did not work.

### 9th: Dee is a BIRD

CNN, then GRU, then attention: Noisy Student EfficientNets (B4, two B7s) turn 5-second clips of shape (501, 64) into a feature sequence, a GRU reads it in order, attention pools it. Primary labels for pre-training, secondary for fine-tuning; validation on gt_birdclef2020 with hand-labelled no-calls; Gaussian noise and SpecAugment, "No mixup"; AdamW, cosine, "single GPU".

![Rank 9 ensemble: three frozen Noisy Student EfficientNets with GRUs feed one newly trained attention layer that outputs clip and frame predictions](/imgs/blogs/kaggle-cornell-birdcall-identification-solutions-14.webp)

Instead of averaging outputs, they removed each model's attention layer and trained one new attention layer over the concatenated features, which can learn which backbone to trust when.

### 10th: Barázdabillegető

A "slightly modified CNN14" on 10-second chunks of each recording's first two minutes, 128 mels, 4 folds "stratified on the author" (our reading: so one recordist's style cannot leak across folds), early stopping on xeno-canto and BirdCLEF validation. Augmentation was additive only, from freefield1010, warblrb10k, BirdVox-DCASE-20k and Berlin museum animal sounds, plus mixing 1 to 3 birds. Their first blend scored 0.570 public and was already 0.649 private, their final score; eBird-informed threshold tweaks raised public "but did not improve nor hurt the private score". Probing: White-crowned Sparrow alone scored 0.1 public. Tesla T4, 3 to 8 hours per model.

## 9. Every other writeup

Eleven more writeups, grouped by what they teach, each with its front end, model, labels, augmentation and inference.

### Long context and whole-file reasoning

**39th, Colibri ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public)), public leader.** Mels limited to 1 to 8 kHz (128 bands), since the test looked like upsampled 16 kHz audio. ResNeXt50 with frequency collapsed, multi-head self-attention over the whole file (a step every ~0.3 s), logsumexp pooling to global and 5-second predictions; trained on 20 and 40-second segments, secondary labels at 0.1, soft-label focal loss. Augmentation: mixup, white noise, "test noise", stretch, temporal dropout. Inference kept global birds (top 3 or 4), 5-second chunks above a threshold relative to their average, and a bird if both neighbours had it ("0.001+ boost"). CV ~0.80 to 0.83, yet the model "predicts nearly nothing" on the test examples; ensemble 0.628 public, 0.622 private.

**17th, 甜过初恋 ("sweeter than first love") ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process)).** Log-mel at 32 kHz, 128 bands, `n_fft` 2048, hop 512; 5-second clips kept only if SNR above 1e-3. A custom 9-layer CNN, a CRNN with a 2-layer BiGRU, and a CNN with an 8-head Transformer; BCE, label smoothing 0.05, balanced sampling up to 150 clips per bird, 5 folds, mixup at Beta(8, 8) because lower Beta values caused "much more FalsePositive". The named idea: file-level thresholds. Once a bird clears a high threshold anywhere in a file, a low threshold applies to it across the file (values not stated). Niw's boost, written as a rule.

**13th, TMZ ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest)).** An out-of-fold ensemble picks the "hot" 5-second slices of each training file and stage 2 trains on them: public 0.582 to 0.596. EfficientNet B1/B2, SEResNeXt26, ResNeSt50 with attention or max SED heads (optional GRU), a 1D DenseNet; a 265th "nobird" class in some; freefield1010 distractors; noise, pitch, band-pass cuts, 2 to 3 bird mixup. Inference: union of 8 to 10 models with public-tuned thresholds, a nobird majority vote forcing `nocall`, about 1 h 30 min.

### Making nocall a class

**18th, Birdcall of Duty ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-)).** EfficientNet B1 to B3 on log-mel clipped to 300 Hz to 16 kHz, first or last 5 seconds of each clip. A 265th nocall class trained on freefield1010 field audio was "probably the most important single improvement". Secondary labels masked out of the loss, inverse-frequency class weights, test-audio noise blended in, up to 3 clips mixed with a max target, time and pitch varied by declaring a wrong sample rate. BCE, Adam, 60 epochs; threshold 0.7 from a synthetic CV of 46% multi-bird and 54% nocall clips that tracked both boards. The PANNs attention head "led to severe overfitting".

**33rd, adityasinha ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/adityasinha-33rd-place-solution)).** One fold of ResNeSt50 fed three mels with window sizes 1024, 1536 and 2048 as channels (sharper in time to sharper in pitch). Bird-free example audio and BirdCLEF 2020 segments as noise and as a nocall class; threshold 0.5; local CV matched private.

**36th, Oriental Honey-buzzard ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/oriental-honey-buzzard-36th-place-solution)).** Two heads (primary, background) trained in three steps ending with pseudo soft labels from the background head: "+0.004 in public and 0.006 in private". Mixup in the power domain (undo the log, add, re-log: how sounds really add) with union labels. A binary ResNet18 call/nocall model gave a "big improvement in privateLB".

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
- **165th's list**: denoising, Transformer, WaveNet, secondary labels, threshold optimisation, CutMix, label smoothing, time SpecAugment, multi-sample dropout. Also mp3 fine-tuning (8th), loudness features and SE-ResNeXts (4th), test batch-norm statistics (5th), a 781-class call-type model (6th).

## 11. Lessons that transfer

1. **Move training toward the test.** Fade the highs (2nd), add backgrounds cut from test-like audio (3rd, 4th, 18th) or real field datasets (7th, 10th). Test-shaped augmentation, not generic augmentation.
2. **Make labels match what is audible**: listen (2nd), use clips long enough to contain the bird (1st), or AND model-made labels with given ones (6th).
3. **Silence is a score.** Two locks and a vote (1st), threshold plus top-3 cap (3rd), file thresholds (17th): the best post-processing made the model slow to speak.
4. **Validate on something that looks like the test** (5th, 18th, HOPE), or trust nothing; tuning to the 27% slice cost 3rd's ResNeSt50s.
5. **Use the file's context**: a bird heard clearly once is probably still there (2nd, 7th, 17th, 3rd).
6. **When unsure, be conservative**: 4 votes over 3 won 0.002; 3rd's best private run was a single model.

### If you enter a competition like this

- Listen to training files and test-like files first; write down how they differ.
- Build field-audio validation with a realistic share of empty windows; score several thresholds.
- Augment toward the test: distance, field backgrounds, overlapping birds with union targets.
- Decide how the model says "nothing here", and measure it.
- Decide before the deadline how you will pick submissions when public and validation disagree.

Next in this series: [*Rainforest Connection Species Audio Detection*](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions) (true and false positive boxes as labels) and [*BirdCLEF 2021*](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions) (nocall detection and site metadata). The ancestors are [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions); the noisy-label ideas trace to [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) and [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions).

## References

### Competition

- [Cornell Birdcall Identification, competition overview](https://www.kaggle.com/competitions/birdsong-recognition)
- [Evaluation page](https://www.kaggle.com/competitions/birdsong-recognition/overview/evaluation)
- [Data page](https://www.kaggle.com/competitions/birdsong-recognition/data)
- [Forum: "You could have gotten 34th place using XingJian Lyu's public weights"](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183216)
- [Forum: Winning Solutions Collection](https://www.kaggle.com/competitions/birdsong-recognition/discussion/183265)
- [xeno-canto](https://xeno-canto.org/)
- [Rohan Rao, xeno-canto extended A to M](https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-a-m) and [N to Z](https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-n-z)

### Writeups by rank

1. [Ryan Wong, 1st place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution)
2. [Niw, 2nd place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution)
3. [Is this a Pigeon?, 3rd place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution)
4. [[DimaBert]UsuSani, 4th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution)
5. [The Birds by Alfred Hitchcock, 5th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution)
6. [Deepでポン, 6th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts)
7. [[CP-JKU] Three Geese and a GAN, 7th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/cp-jku-three-geese-and-a-gan-7th-place-solution-wr)
8. [这也太难了吧, 8th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution)
9. [Dee is a BIRD, 9th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dee-is-a-bird-9th-place-solution)
10. [Barázdabillegető, 10th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/bar-zdabilleget-10th-place-solution)
11. [TMZ, 13th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest)
12. [甜过初恋, 17th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process)
13. [Birdcall of Duty, 18th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-)
14. [HOPE, 21st place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/hope-21st-place-write-up-stack-up)
15. [adityasinha, 33rd place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/adityasinha-33rd-place-solution)
16. [Oriental Honey-buzzard, 36th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/oriental-honey-buzzard-36th-place-solution)
17. [Colibri, 39th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public)
18. [43rd place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/https-youtu-be-c8veywrbbzy-43rd-place-solution)
19. [yuvaramsingh, 52nd place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/yuvaramsingh-my-solution-for-my-first-medal-silver)
20. [В питере - пить, 101st place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/101st-place-solution-top-8)
21. [Takamichi Toda, 165th place](https://www.kaggle.com/competitions/birdsong-recognition/writeups/takamichi-toda-167-place-solution)

### Code

- [Ryan Wong, kaggle-birdsong-recognition](https://github.com/ryanwongsa/kaggle-birdsong-recognition), [inference notebook](https://www.kaggle.com/taggatle/cornell-birdcall-identification-1st-place-solution), [training example](https://www.kaggle.com/taggatle/example-training-notebook)
- [Hidehisa Arai, introduction to sound event detection](https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection)
- [Niw, Birdcall-Identification-competition](https://github.com/vlomme/Birdcall-Identification-competition)
- [Is this a Pigeon?, kaggle_birdcall_identification](https://github.com/TheoViel/kaggle_birdcall_identification), [bird-backgrounds dataset](https://www.kaggle.com/theoviel/bird-backgrounds)
- [Deepでポン, kaggle-birdcall-6th-place](https://github.com/koukyo1994/kaggle-birdcall-6th-place)
- [CP-JKU, kagglebirds2020](https://github.com/f0k/kagglebirds2020) and [birdclef2018](https://github.com/f0k/birdclef2018)
- [Qiuqiang Kong, audioset_tagging_cnn (PANNs)](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [17th place, Kaggle_Birdcall_17th_solution](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution)
- [yuvaramsingh, Cornell-Birdcall-Identification-kaggle-solution](https://github.com/yuvaramsingh94/Cornell-Birdcall-Identification-kaggle-solution)
- [Takamichi Toda, Birdcall](https://github.com/trtd56/Birdcall)

### Papers and other sources

- [Kong et al., PANNs: Large-Scale Pretrained Audio Neural Networks](https://arxiv.org/abs/1912.10211)
- [Lostanlen et al., Per-Channel Energy Normalization](http://www.justinsalamon.com/uploads/4/3/9/4/4394963/lostanlen_pcen_spl2018.pdf)
- [McFee et al., Adaptive pooling operators for weakly labeled sound event detection](https://arxiv.org/pdf/1804.10070.pdf)
- [Attention-based sound event detection head used by 165th place (arXiv 1908.02876)](https://arxiv.org/pdf/1908.02876.pdf)
- [Chernobyl BiVA dataset](https://doi.org/10.5285/be5639e9-75e9-4aa3-afdd-65ba80352591)
- [BirdVox-full-night dataset](https://zenodo.org/record/1205569)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [Kaggle audio competitions: how they work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Rainforest Connection Species Audio Detection](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions)
- [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)
