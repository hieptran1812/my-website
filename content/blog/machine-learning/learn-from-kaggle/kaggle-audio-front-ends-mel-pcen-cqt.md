---
title: "From waveform to picture: audio front ends on Kaggle"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "How 13 years of Kaggle audio winners turned sound into the input their models see: linear spectrograms, log-mel, PCEN, CQT, raw 1D waveforms and pretrained models like PANNs, BirdNET, Perch, Whisper and wav2vec2, with every reported win and failure traced to its writeup."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "spectrogram", "mel-spectrogram", "pcen", "cqt", "bioacoustics", "speech", "perch", "birdnet"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** A front end turns a microphone's stream of numbers into the input a model looks at. In the 17 competitions of this series with a sound-like input, **log-mel appeared in a top-10 solution in 12 and was never reported as the choice that failed**. **PCEN** was reported worse or failing in 6 and used in the top 10 once; **CQT** failed in 4 wildlife contests and helped only on G2Net's gravitational waves. **Raw 1D models** lost to mel alone but paid in ensembles. From 2022 the decisive move was **borrowing someone else's ears**: BirdNET alone scored 0.8438 against a team's own 0.79 in BirdCLEF 2022, and Perch v2 distillation lifted the 2026 winner from 0.931 to 0.935+. **The lesson:** pick log-mel, tune clip length and hop, then spend your time on a pretrained teacher, not a new transform.

![From waveform to picture: the same synthetic 5-second soundscape as a raw waveform where a loud hum hides two bird calls, and as a log-mel picture where the calls show up as two rising strokes](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-1.webp)

This is the first of five technique posts that cut across all 20 competitions of the series. Every "team X did Y and gained Z" names the competition, rank, team and the number its writeup reports, or says "no delta reported". If spectrograms are new to you, [representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and the series opener [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) cover the basics.

## 1. The problem: a microphone hears a list of numbers

A microphone records air pressure 32,000 times a second, so five seconds of forest is a list of 160,000 numbers. The top of the figure above is our running example, a synthetic soundscape: a loud, steady 150 Hz hum (wind or a distant engine), a faint hiss, and two short bird calls rising from 3 to 5 kHz at 1.0 s and 3.0 s. In the waveform the calls are invisible; the hum is ten times louder and owns every wiggle.

The bottom is the same five seconds as a picture: time left to right, pitch bottom to top, darkness is loudness. Now the calls are two rising strokes, easy to circle. A **front end** is the recipe that turns the top into the bottom, and everything a team builds afterwards only ever sees the bottom. It decides three things before any learning happens:

- **What gets resolution:** rows for low versus high pitches, and how finely time is sliced.
- **What counts as loud:** raw energy, decibels, or energy relative to the recent background.
- **What prior knowledge comes free:** a pretrained bird model has heard millions of calls; a fresh CNN none.

The animation runs the toy through four front ends; watch the hum shrink and the calls grow.

<figure class="blog-anim">
<svg viewBox="0 0 800 470" role="img" aria-label="One synthetic soundscape shown as waveform, linear STFT, log-mel and PCEN in turn" aria-describedby="a1-desc" style="width:100%;height:auto;max-width:860px">
<title id="a1-title">One synthetic soundscape, four pictures</title>
<desc id="a1-desc">A synthetic 5 second clip with a loud 150 Hz hum, faint hiss and two short rising bird calls is shown four ways in turn: as a waveform where the calls are invisible, as a linear STFT where the calls are thin strokes, as a 128-band log-mel where the calls are bigger but the hum band is still darkest, and after PCEN where the background is flattened and the calls are the darkest marks.</desc>
<style>
.a1-ink{fill:var(--text-primary,#1f2937)}
.a1-st{stroke:var(--text-primary,#1f2937);fill:none;stroke-linecap:round}
.a1-ax{stroke:var(--border,#d1d5db);stroke-width:1.5;fill:none}
.a1-lbl{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.a1-sm{font:14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.a1-dot{fill:var(--border,#d1d5db)}
.a1-on{fill:var(--accent,#6366f1)}
.a1-call{stroke:var(--accent,#6366f1);fill:none;stroke-width:2;stroke-dasharray:4 3}
@keyframes a1-k1{0%,21%{opacity:1}25%,96%{opacity:0}100%{opacity:1}}
@keyframes a1-k2{0%,21%{opacity:0}25%,46%{opacity:1}50%,100%{opacity:0}}
@keyframes a1-k3{0%,46%{opacity:0}50%,71%{opacity:1}75%,100%{opacity:0}}
@keyframes a1-k4{0%,71%{opacity:0}75%,96%{opacity:1}100%{opacity:0}}
.a1-f1{animation:a1-k1 16s ease-in-out infinite}
.a1-f2{animation:a1-k2 16s ease-in-out infinite}
.a1-f3{animation:a1-k3 16s ease-in-out infinite}
.a1-f4{animation:a1-k4 16s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.a1-f1,.a1-f2,.a1-f3{animation:none;opacity:0}.a1-f4{animation:none;opacity:1}}
</style>
<text class="a1-sm" x="90" y="30">synthetic 5 s clip at 32 kHz: 150 Hz hum + faint hiss + 2 bird calls (3 to 5 kHz)</text>
<path class="a1-ax" d="M90 64 V330 H770"/>
<text class="a1-sm" x="82" y="350">0 s</text>
<text class="a1-sm" x="218" y="350">1 s</text>
<text class="a1-sm" x="354" y="350">2 s</text>
<text class="a1-sm" x="490" y="350">3 s</text>
<text class="a1-sm" x="626" y="350">4 s</text>
<text class="a1-sm" x="762" y="350">5 s</text>
<text class="a1-sm" x="710" y="370">time →</text>
<g class="a1-f1">
<path class="a1-st" stroke-width="1.2" d="M90.0 95.0 L91.7 131.8 L93.4 216.4 L95.1 289.5 L96.8 299.9 L98.5 240.2 L100.2 152.3 L101.9 97.9 L103.6 115.1 L105.3 191.8 L107.0 274.2 L108.7 304.7 L110.4 261.7 L112.1 175.5 L113.8 106.4 L115.5 103.0 L117.2 167.6 L118.9 254.9 L120.6 303.7 L122.3 279.8 L124.0 200.0 L125.7 120.2 L127.4 96.3 L129.1 145.1 L130.8 232.4 L132.5 297.0 L134.2 293.6 L135.9 224.5 L137.6 138.3 L139.3 95.3 L141.0 125.8 L142.7 208.2 L144.4 284.9 L146.1 302.1 L147.8 247.7 L149.5 159.8 L151.2 100.1 L152.9 110.5 L154.6 183.6 L156.3 268.2 L158.0 305.0 L159.7 268.2 L161.4 183.6 L163.1 110.5 L164.8 100.1 L166.5 159.8 L168.2 247.7 L169.9 302.1 L171.6 284.9 L173.3 208.2 L175.0 125.8 L176.7 95.3 L178.4 138.3 L180.1 224.5 L181.8 293.6 L183.5 297.0 L185.2 232.4 L186.9 145.1 L188.6 96.3 L190.3 120.2 L192.0 200.0 L193.7 279.8 L195.4 303.7 L197.1 254.9 L198.8 167.6 L200.5 103.0 L202.2 106.4 L203.9 175.5 L205.6 261.7 L207.3 304.7 L209.0 274.2 L210.7 191.8 L212.4 115.1 L214.1 97.9 L215.8 152.3 L217.5 240.2 L219.2 299.9 L220.9 289.5 L222.6 216.4 L224.3 131.8 L226.0 95.0 L227.7 135.8 L229.4 216.4 L231.1 285.5 L232.8 299.9 L234.5 244.2 L236.2 152.3 L237.9 93.9 L239.6 115.1 L241.3 195.8 L243.0 274.2 L244.7 300.7 L246.4 261.7 L248.1 179.5 L249.8 106.4 L251.5 99.0 L253.2 167.6 L254.9 258.9 L256.6 303.7 L258.3 275.8 L260.0 200.0 L261.7 124.2 L263.4 96.3 L265.1 141.1 L266.8 232.4 L268.5 297.0 L270.2 293.6 L271.9 224.5 L273.6 138.3 L275.3 95.3 L277.0 125.8 L278.7 208.2 L280.4 284.9 L282.1 302.1 L283.8 247.7 L285.5 159.8 L287.2 100.1 L288.9 110.5 L290.6 183.6 L292.3 268.2 L294.0 305.0 L295.7 268.2 L297.4 183.6 L299.1 110.5 L300.8 100.1 L302.5 159.8 L304.2 247.7 L305.9 302.1 L307.6 284.9 L309.3 208.2 L311.0 125.8 L312.7 95.3 L314.4 138.3 L316.1 224.5 L317.8 293.6 L319.5 297.0 L321.2 232.4 L322.9 145.1 L324.6 96.3 L326.3 120.2 L328.0 200.0 L329.7 279.8 L331.4 303.7 L333.1 254.9 L334.8 167.6 L336.5 103.0 L338.2 106.4 L339.9 175.5 L341.6 261.7 L343.3 304.7 L345.0 274.2 L346.7 191.8 L348.4 115.1 L350.1 97.9 L351.8 152.3 L353.5 240.2 L355.2 299.9 L356.9 289.5 L358.6 216.4 L360.3 131.8 L362.0 95.0 L363.7 131.8 L365.4 216.4 L367.1 289.5 L368.8 299.9 L370.5 240.2 L372.2 152.3 L373.9 97.9 L375.6 115.1 L377.3 191.8 L379.0 274.2 L380.7 304.7 L382.4 261.7 L384.1 175.5 L385.8 106.4 L387.5 103.0 L389.2 167.6 L390.9 254.9 L392.6 303.7 L394.3 279.8 L396.0 200.0 L397.7 120.2 L399.4 96.3 L401.1 145.1 L402.8 232.4 L404.5 297.0 L406.2 293.6 L407.9 224.5 L409.6 138.3 L411.3 95.3 L413.0 125.8 L414.7 208.2 L416.4 284.9 L418.1 302.1 L419.8 247.7 L421.5 159.8 L423.2 100.1 L424.9 110.5 L426.6 183.6 L428.3 268.2 L430.0 305.0 L431.7 268.2 L433.4 183.6 L435.1 110.5 L436.8 100.1 L438.5 159.8 L440.2 247.7 L441.9 302.1 L443.6 284.9 L445.3 208.2 L447.0 125.8 L448.7 95.3 L450.4 138.3 L452.1 224.5 L453.8 293.6 L455.5 297.0 L457.2 232.4 L458.9 145.1 L460.6 96.3 L462.3 120.2 L464.0 200.0 L465.7 279.8 L467.4 303.7 L469.1 254.9 L470.8 167.6 L472.5 103.0 L474.2 106.4 L475.9 175.5 L477.6 261.7 L479.3 304.7 L481.0 274.2 L482.7 191.8 L484.4 115.1 L486.1 97.9 L487.8 152.3 L489.5 240.2 L491.2 299.9 L492.9 289.5 L494.6 216.4 L496.3 131.8 L498.0 95.0 L499.7 135.8 L501.4 216.4 L503.1 285.5 L504.8 299.9 L506.5 244.2 L508.2 152.3 L509.9 93.9 L511.6 115.1 L513.3 195.8 L515.0 274.2 L516.7 300.7 L518.4 261.7 L520.1 179.5 L521.8 106.4 L523.5 99.0 L525.2 167.6 L526.9 258.9 L528.6 303.7 L530.3 275.8 L532.0 200.0 L533.7 124.2 L535.4 96.3 L537.1 141.1 L538.8 232.4 L540.5 297.0 L542.2 293.6 L543.9 224.5 L545.6 138.3 L547.3 95.3 L549.0 125.8 L550.7 208.2 L552.4 284.9 L554.1 302.1 L555.8 247.7 L557.5 159.8 L559.2 100.1 L560.9 110.5 L562.6 183.6 L564.3 268.2 L566.0 305.0 L567.7 268.2 L569.4 183.6 L571.1 110.5 L572.8 100.1 L574.5 159.8 L576.2 247.7 L577.9 302.1 L579.6 284.9 L581.3 208.2 L583.0 125.8 L584.7 95.3 L586.4 138.3 L588.1 224.5 L589.8 293.6 L591.5 297.0 L593.2 232.4 L594.9 145.1 L596.6 96.3 L598.3 120.2 L600.0 200.0 L601.7 279.8 L603.4 303.7 L605.1 254.9 L606.8 167.6 L608.5 103.0 L610.2 106.4 L611.9 175.5 L613.6 261.7 L615.3 304.7 L617.0 274.2 L618.7 191.8 L620.4 115.1 L622.1 97.9 L623.8 152.3 L625.5 240.2 L627.2 299.9 L628.9 289.5 L630.6 216.4 L632.3 131.8 L634.0 95.0 L635.7 131.8 L637.4 216.4 L639.1 289.5 L640.8 299.9 L642.5 240.2 L644.2 152.3 L645.9 97.9 L647.6 115.1 L649.3 191.8 L651.0 274.2 L652.7 304.7 L654.4 261.7 L656.1 175.5 L657.8 106.4 L659.5 103.0 L661.2 167.6 L662.9 254.9 L664.6 303.7 L666.3 279.8 L668.0 200.0 L669.7 120.2 L671.4 96.3 L673.1 145.1 L674.8 232.4 L676.5 297.0 L678.2 293.6 L679.9 224.5 L681.6 138.3 L683.3 95.3 L685.0 125.8 L686.7 208.2 L688.4 284.9 L690.1 302.1 L691.8 247.7 L693.5 159.8 L695.2 100.1 L696.9 110.5 L698.6 183.6 L700.3 268.2 L702.0 305.0 L703.7 268.2 L705.4 183.6 L707.1 110.5 L708.8 100.1 L710.5 159.8 L712.2 247.7 L713.9 302.1 L715.6 284.9 L717.3 208.2 L719.0 125.8 L720.7 95.3 L722.4 138.3 L724.1 224.5 L725.8 293.6 L727.5 297.0 L729.2 232.4 L730.9 145.1 L732.6 96.3 L734.3 120.2 L736.0 200.0 L737.7 279.8 L739.4 303.7 L741.1 254.9 L742.8 167.6 L744.5 103.0 L746.2 106.4 L747.9 175.5 L749.6 261.7 L751.3 304.7 L753.0 274.2 L754.7 191.8 L756.4 115.1 L758.1 97.9 L759.8 152.3 L761.5 240.2 L763.2 299.9 L764.9 289.5 L766.6 216.4 L768.3 131.8 L770.0 95.0"/>
<rect class="a1-call" x="220" y="80" width="53" height="240" rx="6"/>
<rect class="a1-call" x="492" y="80" width="53" height="240" rx="6"/>
<text class="a1-sm" x="20" y="80">air</text>
<text class="a1-lbl" x="90" y="400">1  waveform: hum dominates, calls invisible</text>
<text class="a1-sm" x="90" y="422">dashed boxes mark where the calls are hidden (hum drawn with fewer cycles)</text>
</g>
<g class="a1-f2">
<path class="a1-st" stroke-width="3" opacity="0.18" d="M252 210h6M340 225h6M511 90h6M103 283h6M267 133h6M757 192h6M651 193h6M520 112h6M517 291h6M442 259h6M541 90h6M599 222h6M295 82h6M670 192h6M573 294h6M570 304h6M357 274h6M390 308h6M679 98h6M185 128h6M737 183h6M511 149h6M432 170h6M328 220h6M483 300h6M548 306h6M664 322h6M541 115h6M667 315h6M697 216h6M569 127h6M648 217h6M284 90h6M663 321h6M153 274h6M367 112h6M290 266h6M675 85h6M503 85h6M572 157h6M681 319h6M431 324h6M300 93h6M493 82h6M225 176h6M501 113h6M122 291h6M303 314h6M691 168h6M401 204h6M523 223h6M466 229h6M720 201h6M381 254h6M252 149h6M745 204h6M459 77h6M371 219h6M107 228h6M515 89h6M512 191h6M546 162h6M565 259h6M109 89h6M544 315h6M261 188h6M489 154h6M336 152h6M340 223h6M294 168h6M608 81h6M473 258h6M300 130h6M629 134h6M219 183h6M559 99h6M308 157h6M649 184h6M664 116h6M318 237h6M683 187h6M244 104h6M447 122h6M631 284h6M216 144h6M632 234h6M631 160h6M180 147h6M623 142h6M325 178h6M374 176h6M707 113h6M97 310h6M680 321h6M383 312h6M712 130h6M591 283h6M536 204h6M287 159h6M245 91h6M486 146h6M634 85h6M696 247h6M709 298h6M693 218h6M103 260h6M208 149h6M535 205h6M370 309h6M502 159h6M262 289h6M412 270h6M328 123h6M450 278h6M208 272h6M708 276h6M642 76h6M513 290h6M127 142h6M273 206h6M376 192h6M611 74h6M131 106h6M177 91h6M743 288h6M151 200h6M304 153h6M328 236h6M485 164h6M221 156h6M176 213h6M571 169h6M147 119h6M343 225h6M615 169h6M628 230h6M381 167h6M424 250h6M374 248h6M401 135h6M451 248h6M142 180h6M378 294h6M718 168h6M692 272h6M269 190h6M176 277h6M535 296h6M622 241h6M583 215h6M163 221h6M97 110h6M610 85h6M155 99h6M680 119h6M110 284h6M175 285h6M543 283h6M728 219h6M626 83h6M605 202h6M570 101h6M593 308h6M135 155h6M470 281h6M255 119h6M260 228h6M596 172h6M339 173h6M327 179h6M149 199h6M742 177h6M592 114h6M554 263h6M543 203h6M416 235h6M692 111h6M158 261h6M704 203h6M389 254h6M218 141h6M227 220h6M304 132h6M554 312h6M291 250h6M369 287h6M483 141h6M239 80h6M413 170h6M209 164h6M308 268h6M190 322h6M413 224h6M406 283h6M641 213h6M415 254h6M665 174h6M583 314h6M405 131h6M250 253h6M544 314h6M663 135h6M220 139h6M219 250h6M666 299h6M264 290h6M303 180h6M579 95h6M156 282h6M288 163h6M480 243h6M99 158h6M385 195h6M234 220h6M730 172h6M457 104h6M277 240h6M169 296h6M699 98h6M721 168h6M608 263h6M291 243h6M530 276h6M271 263h6M734 242h6M451 102h6M423 162h6M572 244h6M471 119h6M524 232h6M213 296h6M530 105h6M715 109h6M315 254h6M492 213h6M525 188h6M302 118h6M140 253h6M596 210h6M587 164h6M271 170h6M675 85h6M430 136h6M606 163h6M316 175h6M455 267h6M329 286h6M169 142h6M160 102h6M613 256h6M217 121h6M371 260h6M637 261h6M488 111h6M359 122h6M445 216h6M229 137h6M615 82h6M629 297h6M726 170h6"/>
<path class="a1-st" stroke-width="2.5" d="M92 327.6 H770"/>
<path class="a1-st" d="M226.0 281.2 L266.8 248.8" stroke-width="2" opacity="0.55"/>
<path class="a1-st" d="M498.0 281.2 L538.8 248.8" stroke-width="2" opacity="0.55"/>
<text class="a1-sm" x="20" y="80">pitch ↑</text>
<text class="a1-sm" x="52" y="270">4k</text>
<text class="a1-sm" x="52" y="205">8k</text>
<text class="a1-sm" x="52" y="75">16k</text>
<text class="a1-lbl" x="90" y="400">2  linear STFT: 1025 rows, calls are thin strokes</text>
<text class="a1-sm" x="90" y="422">15.6 Hz per row: the hum is one hairline row at the bottom</text>
</g>
<g class="a1-f3">
<path class="a1-st" stroke-width="3" opacity="0.22" d="M462 220h6M516 318h6M551 149h6M667 195h6M495 256h6M96 267h6M535 197h6M443 189h6M223 206h6M119 199h6M524 185h6M471 314h6M688 108h6M622 230h6M128 164h6M249 93h6M453 306h6M309 292h6M557 108h6M666 224h6M711 253h6M587 160h6M631 307h6M668 183h6M598 195h6M167 85h6M146 124h6M201 198h6M560 208h6M375 236h6M297 190h6M598 174h6M214 299h6M573 166h6M341 206h6M491 130h6M96 126h6M616 110h6M400 123h6M233 117h6M363 116h6M112 102h6M206 197h6M134 80h6M392 176h6M562 87h6M363 173h6M112 315h6M240 98h6M410 115h6M509 161h6M177 87h6M579 143h6M619 190h6M715 149h6M260 140h6M637 231h6M324 97h6M548 316h6M488 75h6M114 97h6M207 83h6M130 238h6M694 124h6M743 193h6M629 303h6M720 83h6M297 226h6M724 96h6M289 286h6M170 171h6M317 244h6M712 118h6M587 257h6M651 212h6M709 165h6M370 131h6M613 194h6M273 116h6M574 225h6M567 171h6M418 112h6M567 80h6M405 264h6M545 98h6M252 285h6M522 294h6M675 186h6M691 257h6M316 167h6M142 174h6M730 100h6M473 102h6M148 236h6M254 86h6M196 235h6M484 77h6M247 316h6M241 215h6M373 269h6M496 271h6M450 121h6M212 94h6M644 102h6M110 316h6M227 297h6M151 190h6M242 281h6M504 234h6M601 292h6M324 225h6M391 102h6M650 223h6M637 125h6M453 190h6M579 93h6M325 195h6M142 212h6M584 180h6M526 225h6M237 162h6M757 158h6M381 95h6M239 115h6M714 256h6M677 321h6M502 307h6M451 179h6M725 300h6M726 195h6M609 176h6M758 304h6M289 308h6M217 98h6M575 148h6M440 234h6M121 260h6M278 182h6M324 260h6M591 146h6M163 149h6M368 93h6M196 265h6M560 318h6M746 293h6M342 114h6M302 190h6M444 210h6M334 287h6M284 190h6M685 276h6M292 135h6M631 77h6M182 207h6M451 115h6M127 125h6M607 190h6M746 270h6M746 83h6M217 77h6M382 159h6M128 211h6M156 152h6M259 275h6M373 139h6M123 181h6M512 243h6M702 276h6M259 108h6M599 271h6M433 282h6M462 144h6M206 78h6M522 298h6M698 191h6M537 306h6M636 225h6M370 204h6M208 120h6M549 322h6M458 176h6M328 188h6M629 187h6M733 113h6M304 204h6M368 287h6M645 307h6M502 82h6M477 211h6M419 144h6M566 302h6M162 241h6M341 203h6M691 314h6M523 123h6M707 119h6M349 281h6M305 142h6M727 310h6M305 172h6M282 107h6M261 319h6M147 131h6M227 94h6M444 260h6M652 232h6M639 75h6M282 314h6M140 141h6M416 141h6M458 86h6M251 313h6M190 300h6M212 322h6M543 236h6M189 88h6M600 118h6M220 280h6M677 86h6M734 208h6M349 101h6M354 321h6M281 107h6M191 106h6M329 303h6M145 122h6M720 323h6M747 135h6M330 312h6M417 250h6M303 79h6M324 261h6M615 216h6M403 209h6M389 208h6M649 124h6M490 307h6M659 119h6M736 284h6M206 140h6M229 87h6M746 176h6M675 103h6M103 291h6M623 322h6M551 205h6M604 97h6M454 184h6M191 224h6M309 201h6M343 154h6M333 224h6M747 308h6M668 283h6M285 318h6M274 105h6M428 257h6M321 235h6M282 316h6M396 193h6"/>
<path class="a1-st" stroke-width="12" d="M96 316.3 H764"/>
<path class="a1-st" d="M226.0 194.6 L266.8 158.9" stroke-width="8" opacity="0.6"/>
<path class="a1-st" d="M498.0 194.6 L538.8 158.9" stroke-width="8" opacity="0.6"/>
<text class="a1-sm" x="20" y="80">pitch ↑</text>
<text class="a1-sm" x="52" y="264">1k</text>
<text class="a1-sm" x="52" y="180">4k</text>
<text class="a1-sm" x="52" y="75">16k</text>
<text class="a1-lbl" x="90" y="400">3  log-mel 128: calls bigger, hum band still the darkest</text>
<text class="a1-sm" x="90" y="422">mel gives the low and middle pitches more rows</text>
</g>
<g class="a1-f4">
<path class="a1-st" stroke-width="3" opacity="0.08" d="M448 293h6M751 206h6M388 228h6M140 180h6M658 268h6M134 288h6M350 319h6M338 128h6M459 295h6M381 291h6M568 164h6M294 200h6M360 167h6M528 293h6M483 111h6M240 167h6M503 109h6M148 154h6M282 81h6M453 304h6M450 258h6M646 283h6M702 184h6M549 104h6M680 169h6M411 297h6M285 121h6M643 224h6M151 81h6M328 76h6M648 120h6M277 171h6M435 182h6M513 239h6M385 98h6M746 247h6M150 184h6M596 322h6M138 76h6M414 180h6M690 281h6M315 179h6M482 295h6M228 172h6M153 234h6M112 308h6M443 217h6M151 132h6M406 288h6M453 145h6M748 239h6M446 125h6M293 299h6M183 207h6M507 163h6M606 301h6M665 258h6M230 89h6M382 152h6M223 292h6M238 280h6M718 104h6M702 173h6M235 121h6M119 199h6M350 287h6M649 88h6M361 171h6M212 137h6M269 248h6M321 102h6M241 185h6M470 135h6M560 128h6M541 226h6M211 262h6M357 209h6M492 231h6M389 88h6M618 289h6M420 219h6M273 299h6M551 129h6M638 321h6M324 323h6M416 119h6M571 159h6M582 220h6M166 206h6M661 193h6M453 290h6M391 197h6M482 280h6M229 97h6M601 212h6M296 297h6M683 209h6M752 283h6M592 147h6M101 244h6M584 162h6M413 216h6M260 248h6M469 170h6M167 212h6M307 255h6M209 173h6M225 176h6M478 101h6M130 195h6M228 200h6M205 99h6M452 305h6M672 203h6M359 91h6M278 153h6M721 103h6M725 193h6M383 140h6M735 121h6M475 202h6M227 130h6M750 272h6M582 300h6M160 250h6M594 130h6M398 318h6M312 265h6M204 241h6M273 201h6M342 292h6M590 200h6M552 181h6M630 138h6M456 220h6M352 86h6M207 234h6M235 264h6M430 312h6M659 256h6M342 85h6M465 260h6M707 125h6M200 319h6M586 195h6M586 111h6M456 241h6M496 114h6M185 230h6M683 109h6M99 95h6M617 172h6M398 323h6M501 140h6M561 74h6M282 249h6M208 82h6M439 156h6M741 99h6M628 171h6M630 185h6M538 156h6M244 187h6M627 160h6M247 178h6M158 153h6M476 210h6M492 147h6M111 81h6M320 123h6M473 140h6M601 224h6M535 258h6M441 181h6M299 90h6M623 199h6M160 306h6M482 230h6M386 106h6M760 116h6M338 324h6M175 199h6M413 136h6M710 178h6M102 192h6M97 251h6M673 300h6M126 243h6M297 192h6M294 150h6M182 230h6M153 315h6M123 315h6M222 95h6M590 207h6M606 201h6M514 95h6M543 202h6M735 76h6M139 243h6M711 179h6M567 214h6M354 190h6M495 81h6M298 259h6M266 192h6M265 163h6M527 260h6M731 193h6M229 158h6M133 134h6M483 227h6M255 119h6M159 119h6M428 138h6M683 215h6M321 182h6M121 257h6M594 165h6M577 142h6M240 131h6M225 225h6M522 256h6M163 266h6M413 169h6M429 182h6M227 173h6M524 253h6M703 123h6M687 274h6M569 319h6M186 268h6M693 105h6M490 311h6M289 288h6M698 183h6M191 128h6M647 180h6M304 185h6M712 137h6M106 311h6M305 170h6M744 144h6M151 296h6M256 129h6M718 131h6M694 157h6M296 128h6M455 214h6M359 201h6M293 283h6M716 262h6M640 92h6M261 125h6M197 316h6M697 303h6M466 103h6M378 88h6M696 140h6M286 310h6"/>
<path class="a1-st" stroke-width="12" opacity=".15" d="M96 316.3 H764"/>
<path class="a1-st" d="M226.0 194.6 L266.8 158.9" stroke-width="9" opacity="1"/>
<path class="a1-st" d="M498.0 194.6 L538.8 158.9" stroke-width="9" opacity="1"/>
<text class="a1-sm" x="20" y="80">pitch ↑</text>
<text class="a1-sm" x="52" y="264">1k</text>
<text class="a1-sm" x="52" y="180">4k</text>
<text class="a1-sm" x="52" y="75">16k</text>
<text class="a1-lbl" x="90" y="400">4  PCEN: background flattened, calls are the darkest marks</text>
<text class="a1-sm" x="90" y="422">each band divided by its own slow-moving floor</text>
</g>
<text class="a1-sm" x="560" y="455">loudness = darkness</text>
<circle class="a1-dot" cx="110" cy="450" r="7"/>
<circle class="a1-on a1-f1" cx="110" cy="450" r="7"/>
<circle class="a1-dot" cx="136" cy="450" r="7"/>
<circle class="a1-on a1-f2" cx="136" cy="450" r="7"/>
<circle class="a1-dot" cx="162" cy="450" r="7"/>
<circle class="a1-on a1-f3" cx="162" cy="450" r="7"/>
<circle class="a1-dot" cx="188" cy="450" r="7"/>
<circle class="a1-on a1-f4" cx="188" cy="450" r="7"/>
</svg>
<figcaption>The same synthetic 5 s soundscape as four pictures: the hum owns the waveform and the log-mel, and only after PCEN do the two bird calls become the darkest marks.</figcaption>
</figure>

## 2. Variant 1: the linear spectrogram, where 2013 started

**Analogy.** A prism splits light into colours; a short-time Fourier transform (STFT) splits each short slice of sound into the energy at each frequency.

**Picture.** Cut the recording into overlapping 2,048-sample slices (64 ms at 32 kHz), a new one every 512 samples. Each slice becomes a column, each frequency a row.

**Mechanism.** For slice $m$ with hop $H$, window $w$ and FFT size $N$:

$$X(m,k) = \sum_{n} x[n]\, w[n - mH]\, e^{-2\pi i k n / N}, \qquad S(m,k) = |X(m,k)|^2$$

Row $k$ sits at $k \cdot sr / N$ Hz. With $N = 2048$ at 32 kHz there are 1,025 rows, each 15.6 Hz tall, evenly spaced to 16 kHz; our toy prints a 1,025 by 309 picture.

The 2013 contests ran on this picture plus hand-made features ([2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)). **SluiceBox (Whale 1st)** used a plain linear spectrogram (256-sample window, hop 64, 2 kHz, no log, no mel), enhanced contrast and matched about 25 binary up-call templates before gradient boosting; MFCCs and spectral rolloff "didn't have much luck". **Mario Lasseck (NIPS4B 1st)** took a 512-point Hann STFT at 22,050 Hz with 75% overlap, kept about 170 Hz to 10 kHz, and applied median clipping (keep a pixel only if louder than its row and column medians).

**MFCC** (mel-frequency cepstral coefficients) is the hand-made cousin: log mel spectrum, then a cosine transform, keep the first dozen numbers, a short vector describing the spectrum's shape. **les bricoleurs (NIPS4B 2nd)** built a custom MFCC and measured public +0.005, CV +0.005, private unchanged.

Once CNNs arrived, the linear picture lost every reported head-to-head. **Kuaiyu (Freesound 2018 11th)**: validation accuracy 0.8662 for log-mel, 0.7878 linear, 0.7834 MFCC. **Niw (Cornell 2nd)**: a spectrogram "worked slightly worse than melspectrograms". **Team Kefir (BirdCLEF 2024 1st)** lists STFT input among its failures.

## 3. Variant 2: the log-mel spectrogram, the default that never lost

**Analogy.** On a piano, A2 to A3 is 110 Hz and A6 to A7 is 1,760 Hz, yet both sound like one octave: the ear hears pitch by ratios. The mel scale is a ruler drawn the way the ear hears.

![Linear STFT rows spaced evenly every 15.6 Hz beside 128 mel triangle filters that are 45 Hz wide near the bottom and 654 Hz wide near the top](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-2.webp)

**Picture.** Left, 1,025 evenly spaced rows. Right, 128 triangular filters, narrow at the bottom where small pitch changes are audible and wide at the top: band 10 is 45 Hz wide, band 120 is 654 Hz.

**Mechanism.** Map frequency to mel with

$$\text{mel}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right)$$

space points evenly on that scale between $f_{\min}$ and $f_{\max}$, and build a triangle on each three neighbours. Each mel band is a weighted sum of the STFT rows under its triangle. Then take ${10 \log_{10}}$, because loudness is also heard in ratios; without it one loud frame sets the colour scale and the rest is black.

**Code.** An illustrative toy in plain NumPy, not any team's code:

```python
import numpy as np
sr = 32000
t = np.arange(5 * sr) / sr
rng = np.random.default_rng(0)
hum = 0.5 * np.sin(2 * np.pi * 150 * t)            # loud steady hum
noise = 0.02 * rng.standard_normal(t.size)        # faint hiss
chirp = np.zeros_like(t)
for start in (1.0, 3.0):                          # two calls, 3 to 5 kHz
    m = (t >= start) & (t < start + 0.3)
    tt = t[m] - start
    chirp[m] = 0.05 * np.sin(2 * np.pi * (3000 * tt + (2000 / 0.6) * tt**2)) * np.hanning(m.sum())
x = hum + noise + chirp

n_fft, hop = 2048, 512
win = np.hanning(n_fft)
frames = 1 + (x.size - n_fft) // hop
S = np.abs(np.stack([np.fft.rfft(win * x[i*hop:i*hop+n_fft]) for i in range(frames)], 1))**2
freqs = np.fft.rfftfreq(n_fft, 1 / sr)

hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
mel2hz = lambda m: 700 * (10**(m / 2595) - 1)
pts = mel2hz(np.linspace(hz2mel(20), hz2mel(16000), 128 + 2))
fb = np.zeros((128, freqs.size))
for i in range(128):
    l, c, r = pts[i], pts[i+1], pts[i+2]
    fb[i] = np.clip(np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)), 0, None)
M = fb @ S                                        # 128 mel bands x 309 frames
logM = 10 * np.log10(M + 1e-10)
```

Run with `python3 -I`, the full script prints:

```console
STFT: 1025 frequency rows x 309 time columns, 15.6 Hz per row
mel: 128 rows; band 10 is 45 Hz wide, band 120 is 654 Hz wide
log-mel dB: hum band 47.9, bird band during call 22.5, bird band between calls 4.5
```

Even after the log, the hum band (47.9 dB) is 25 dB above the bird band during a call (22.5 dB). The call is still 18 dB above its own band's quiet level, so a CNN can find it, but the darkest thing in the picture is the hum. Keep that in mind for PCEN.

### The knobs, and what they did on the leaderboard

Sample rate, window (`n_fft`), hop, mel count, frequency range and clip length fix the picture's size, which is what an ImageNet-pretrained CNN sees.

![Three winners' picture sizes computed from clip length, sample rate and hop: 281 by 128 for BirdCLEF 2021, about 640 by 128 for BirdCLEF 2024, 512 by 224 for BirdCLEF+ 2025](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-3.webp)

**Dr.北村 (BirdCLEF 2021 1st)**: 7 s, hop 800, 224,000 / 800 = 280, so 281 centred columns by 128 mels. **Team Kefir (BirdCLEF 2024 1st)**: 10 s, hop 500, 640 columns by 128 mels (40 Hz to 15 kHz), written 1x128x640. **Nikita Babych (BirdCLEF+ 2025 1st)**: 20 s, hop 1252, 640,000 / 1252 = 511.2, so 512 columns by 224 mels, repeated as 3x224x512. The clip grew and the hop with it, keeping a size pretrained CNNs like.

The most repeated setting is plain: 32 kHz, 128 mels, `n_fft` 2,048, hop 320 to 512, low cut 20 to 50 Hz (tattaka, BirdCLEF 2021 4th; adsr, BirdCLEF 2023 3rd; volodymyr vialactea, BirdCLEF+ 2025 2nd; Sinan Calisir and Yannan Chen, BirdCLEF+ 2026 6th and 9th).

![Before and after bars for four reported mel-knob changes: clip length 5 to 20 seconds, 5 to 10 seconds of context, hop 256 with power 2.5, and too few mel bands](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-4.webp)

The biggest reported wins came from **how much time** the picture holds: Nikita Babych's sweep went 0.842 at 5 s to 0.872 at 20 s; Team Kefir's 10 s context took 0.655190 to 0.670410. Finer knobs moved the third decimal: **the BirdCLEF+ 2026 4th place team** got 0.935 to 0.938 from hop 256, 128 mels and power 2.5. Too coarse hurts (**Freesound 2019 9th**: 32 mels dropped CV to 0.856, so 64), and more is not always better (**Oh Captain!, BirdCLEF+ 2026 11th**: above 480 mels "didn't help"; **Yannan Chen, 9th**: multi-mel, fmin sweeps and finer hop failed). **Iafoss (BirdCLEF 2021, 18th place team)** found `n_fft` 1,024 "very susceptible to the domain shift" and used 2,048.

### Three channels: the stack trick

ImageNet backbones expect three channels. Most teams repeated the mel picture three times; some put something different in each.

![Three ways teams filled three channels: log-mel with its time differences, log-mel with PCEN and a power-scaled mel, and three mel resolutions](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-5.webp)

**NUDT (Freesound 2018 4th)** stacked log-mel with its first and second time differences (delta, delta-delta), which light up where energy starts and stops; **DimaBert UsuSani (Cornell 4th)** did the same and wrote "It worked the best". **Deepでポン (Cornell 6th)** used log-mel, PCEN and `power_to_db(mel^1.5)`; **Beluga & Peter (Rainforest 7th)** three resolutions (128, 192, 256 mels); **Selim Seferbekov (Rainforest 2nd)** a channel holding each row's mel-bin index, so the network knows how high a pattern sits. **atfujita (BirdCLEF 2023 4th)** reports a mel + PCEN + CQT stack failing.

## 4. Variant 3: PCEN, the auto-exposure that usually lost

**Analogy.** Walk from sunlight into a dark room and your eyes adjust: the steady darkness fades and anything that moves stands out. Per-channel energy normalisation (PCEN) does that per frequency band, dividing each band by a slow-moving estimate of its own recent loudness, so a steady hum flattens and a sudden call pops.

![Log-mel and PCEN values for the same toy soundscape: in log-mel the hum band is the loudest at 47.9 dB against 22.5 for the call; after PCEN the call is the loudest at 2.19 against 0.56 for the hum](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-6.webp)

**Mechanism.** For mel energy $E(t,f)$, first track a smoothed floor per band, then divide by it and compress:

$$M(t,f) = (1-s)\,M(t-1,f) + s\,E(t,f)$$

$$\text{PCEN}(t,f) = \left(\frac{E(t,f)}{(\epsilon + M(t,f))^{\alpha}} + \delta\right)^{r} - \delta^{r}$$

$s$ sets how fast the floor adapts, $\alpha$ how much is divided out, and $\delta$, $r$ replace the log with a gentler root ([Lostanlen and colleagues](http://www.justinsalamon.com/uploads/4/3/9/4/4394963/lostanlen_pcen_spl2018.pdf) designed it for calls over steady background).

**Code**, continuing the toy (illustrative; common default parameters, not any team's):

```python
def pcen(E, s=0.025, alpha=0.98, delta=2.0, r=0.5, eps=1e-6):
    Msm = np.zeros_like(E); Msm[:, 0] = E[:, 0]
    for k in range(1, E.shape[1]):
        Msm[:, k] = (1 - s) * Msm[:, k-1] + s * E[:, k]
    return (E / (eps + Msm)**alpha + delta)**r - delta**r

P = pcen(M * 2**31)
```

```console
PCEN:      hum band 0.56, bird band during call 2.19, bird band between calls 0.18
```

The order flips: the call (2.19) is now four times the hum (0.56). On Kaggle it mostly lost anyway:

- **Kuaiyu (Freesound 2019 11th):** "did not show improvement".
- **SidChin (Rainforest 3rd), UEMU & slime (BirdCLEF 2022 3rd, in both CNN and SED), shinmura0 (BirdCLEF 2022 6th), Team Cerberus (BirdCLEF 2024 4th), yokuyama & RihanPiggy (BirdCLEF+ 2025 7th):** on their failure lists.
- **atfujita (BirdCLEF 2023 4th)**, the one clean ablation: PCEN 0.83005 public / 0.74134 private against mel's 0.8312 / 0.74424. A small loss, not a collapse.

The only top-10 use is Deepでポン's one channel of three (Cornell 6th); **hengck23 (Rainforest 18th)** used a "modified PCEN denoising". Our reading, which no writeup states: training clips were mostly clean recordings, so PCEN had little background to remove where the model learned, and its adaptive floor made the same call look different depending on what preceded it.

## 5. Variant 4: CQT, the piano ruler for signals that sweep

**Analogy.** Every piano octave has twelve keys, low or high. The constant-Q transform (CQT) gives every octave the same number of rows, with long windows at low pitch and short ones at high pitch.

![STFT tiles are the same shape everywhere, 15.6 Hz by 64 ms; CQT tiles are short and wide at 65 Hz, 3.9 Hz by 257 ms, and tall and narrow at 4186 Hz, 248.9 Hz by 4 ms](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-7.webp)

**Mechanism.** Bin $k$ sits at $f_k = f_0 \cdot 2^{k/b}$ with $b$ bins per octave; every bin shares the quality factor $Q = 1/(2^{1/b} - 1)$, so its window is $N_k = Q \cdot sr / f_k$ samples. At 12 bins per octave the toy prints:

```console
CQT 12 bins/octave at 65 Hz: bin width 3.9 Hz, window 257 ms
CQT 12 bins/octave at 1046 Hz: bin width 62.2 Hz, window 16 ms
CQT 12 bins/octave at 4186 Hz: bin width 248.9 Hz, window 4 ms
STFT n_fft 2048 at any frequency: bin width 15.6 Hz, window 64 ms
```

That suits a fast, wide pitch sweep such as a gravitational-wave chirp. In [G2Net](/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions) most of the top 10 ran CQT: **GOGOGO (3rd)** used nnAudio `CQT1992v2` (20 to 1,000 Hz, 48 bins per octave, hop 8) after whitening with the mean spectrum of negatives; **OGOGOG (4th)**, **Gleb (5th)** and **NVIDIA KAGRA (8th)** too. Yet **KDL (1st)** wrote that CQT "could not make it past 0.87" while their raw 1D ladder reached 0.8858, and KAGRA names staying 2D-only as their miss.

In bird contests one top-10 team used it: **Iafoss (BirdCLEF 2022 7th)**, nnAudio CQT (fmin 256 Hz, 27 bins per octave, hop 250), 30th public to 7th private, no ablation. Eight teams dropped it: SidChin (Rainforest 3rd); Volodymyr, griffith, atfujita, anonamename and Synergy (BirdCLEF 2023 1st, 2nd, 4th, 6th, 9th); Team Cerberus (2024 4th); yokuyama & RihanPiggy (2025 7th).

## 6. Variant 5: raw 1D waveforms and learnable front ends

**Analogy.** Instead of a pre-drawn map, hand the model the satellite photo. A raw 1D model reads the 160,000 numbers directly, and its first convolutions learn filters that play the STFT's role.

![Measured pairs of raw waveform versus mel models: raw usually scores a little below mel alone, the fused or ensembled result beats both, and G2Net is the exception where raw wins](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-8.webp)

**Mechanism.** A 1D convolution with stride $S$ slides a learned filter along the samples; a few large strides cut 32,000 samples a second to a few hundred vectors a second, the same job a hop does. A learnable front end sits in between: keep the mel structure, let gradient descent tune filters or compression. **Jan Schlüter (BirdCLEF 2021 12th)** trained the compression $\log(1 + 10^{a} x)$, $a$ starting at 5.

The measured pairs in the figure:

- **Deep Lake (Freesound 2018 7th):** raw 0.921, mel 0.950, fused 0.966 public.
- **OUmed (Freesound 2019 4th):** adding an EnvNet-v2 waveform model took CV / public 0.862 / 0.718 to 0.867 / 0.720.
- **coolz (BirdCLEF 2024 5th):** raw reshaped to 2x1000x80, 0.666671 private; 512-mel, 0.672360; fused model, 0.660503; 0.5 / 0.4 / 0.1 ensemble, 0.687173.
- **G2Net:** GOGOGO (3rd) 1D 0.8827 vs CQT 0.8805, joint 0.8831; KDL (1st) raw to 0.8858.

Raw sits a little below mel on real sound but adds the most as a second opinion; **Cochlear.ai (Freesound 2018 1st)** weighted log-mel 0.6, waveform 0.4. Alone it failed: **Watercooled (Rainforest 1st)**: 1D ResNets and wav2vec, "none did sufficiently well"; Hot Pursuit (Rainforest 4th) and BirdCLEF+ 2025's 5th, 9th and 11th list 1D models as failures.

Learnable front ends split the same way. In G2Net, **EventHorizon (2nd)** found trainable CWT, WaveNet and CNN front ends "outperformed fixed frontend" (best single 0.8815 private), and **Alex&Myles&Coolz&Jonny (10th)** went 0.87x to 0.880x by swapping a CWT for a 1D conv. On birds, LEAF failed for Volodymyr (BirdCLEF 2023 1st) and Team Cerberus (2024 4th).

## 7. Variant 6: borrowed ears, pretrained audio models

**Analogy.** A new hire who spent years with a field guide learns your local birds in a week; a pretrained audio model is that hire. Four families show up: [PANNs](https://arxiv.org/abs/1912.10211) (trained on AudioSet's general sounds), [BirdNET](https://github.com/kahst/BirdNET-Analyzer) (Cornell's bird classifier), Perch (Google's bird classifier, v2 by 2026), and for speech [wav2vec2](https://arxiv.org/abs/2006.11477) and [Whisper](https://arxiv.org/abs/2212.04356).

![A frozen pretrained bird model plugged in three ways, with the reported numbers: its predictions used directly, its embedding used as features, and the model used as a teacher](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-9.webp)

**A. Use its predictions.** In [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions), **LeonShangguan (2nd)** shipped BirdNET-Analyzer, species list cut to the scored birds: 0.8438 private against their own ensemble's 0.79. **KDL (1st)** blended it with their own SED models for 0.8527; the 0.0089 gap is the value of having your own models alongside.

**B. Use its embedding as features.** An embedding is the vector the model computes just before its answer, a summary of what it heard. **anonamename (BirdCLEF 2023 6th)** concatenated a frozen BirdNET V2.2 embedding with their mel features: private / public 0.71 / 0.80 to 0.74 / 0.82, together with augmentation. It failed for **Team Cerberus (4th)** and **Team Unicorn (7th)** in 2024.

**C. Use it as a teacher.** Train your own mel CNN to match its outputs, inheriting the knowledge but keeping your speed. **atfujita (BirdCLEF 2023 4th)** distilled the Google bird classifier: +0.0197 private. **Team Kefir (BirdCLEF 2024 1st)** used Perch pseudo-labels (+0.0244) and filtering (+0.0124). **Nikita Babych (BirdCLEF+ 2026 1st)** trained every CNN to match Perch v2's 1,536-number embedding with a cosine loss: 0.931 without Perch, 0.935+ with. **tennogh (2nd)** measured +0.02, then dropped it so their ensemble would differ. Perch v2 is used somewhere in 9 of the 2026 top 10; [*Pseudo-labelling and distillation for audio*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation) covers the teacher idea.

General-sound pretraining was weaker: **Hot Pursuit (Rainforest 4th)** found "ImageNet weights beat audio-pretrained PANN weights", and **Jan Schlüter (BirdCLEF 2021 12th)** found PANNs ResNet38 "really poor" on soundscapes. **In-domain** pretraining did beat ImageNet: **volodymyr vialactea (BirdCLEF+ 2025 2nd)** pretrained on Xeno-canto birds, private 0.859 to 0.889. The same year **yokuyama & RihanPiggy (7th)** report BirdNET distillation failing.

### Speech: the front end comes with the model

![Two speech front ends in Bengali.AI 2023: Whisper turns 16 kHz audio into an 80-band log-mel picture before its encoder; wav2vec2 reads raw samples through strided 1D convolutions, one vector per 20 ms, before its CTC head](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-10.webp)

In speech, front ends were inherited, not designed. In [Bengali.AI Speech Recognition](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions), **chimege (1st)** fine-tuned Whisper-medium, which reads an 80-band log-mel picture ([how Whisper works inside](/blog/machine-learning/speech-to-text/whisper-under-the-hood)); their only front-end work was augmentation (16 to 8 to 16 kHz resampling, dither). **qdv206 (2nd)** and most of ranks 3 to 7 fine-tuned wav2vec2-family models reading raw samples. **Camphora (3rd)** ran Demucs denoising with a raw-audio fallback, +0.001; other denoisers hurt (FAIR about 0.01 and CleanUNet about 0.005 worse for the 22nd place team).

## 8. The evidence table

Every top-10 team whose writeup documents its front end, plus lower ranks that reported a comparison.

| Competition | Team (rank) | Front end | Reported effect |
|---|---|---|---|
| Whale 2013 | SluiceBox (1) | Linear spectrogram templates | MFCC "didn't have much luck" |
| Whale 2013 | Tree growers (7) | PLP, MFCC statistics | no delta reported |
| Redux 2013 | Daniel Nouri (3) | Raw spectrogram crops | no delta reported |
| MLSP 2013 | beluga (1) | Spectrogram templates | no delta reported |
| MLSP 2013 | Herbal Candy (2) | MFCC-like segments | masking "a performance boost" |
| NIPS4B 2013 | Mario Lasseck (1) | STFT, median clipping | no delta reported |
| NIPS4B 2013 | les bricoleurs (2) | Custom MFCC | +0.005 public, private flat |
| Speech 2018 | Heng-Ryan-See (1) | Raw, log-mel, MFCC | log-mel beat MFCC |
| Speech 2018 | Thomas O'Malley (2) | 120 log-mel bands | single 90.9% private |
| Speech 2018 | high five (4) | Six front ends incl. raw | no delta reported |
| Speech 2018 | GREAT@SHU (7) | Log-mel + MFCC | 0.86 to 0.88 |
| Freesound 2018 | Cochlear.ai (1) | Log-mel + waveform | weighted 0.6 / 0.4 |
| Freesound 2018 | Dorfer CPJKU (2) | 128 mels or log bands | 0.9518 private |
| Freesound 2018 | NUDT (4) | Mel + deltas | single 0.942 |
| Freesound 2018 | Deep Lake (7) | Raw + mel, fused | 0.921 / 0.950 / 0.966 |
| Freesound 2018 | Kuaiyu (11) | Mel vs linear vs MFCC | 0.8662 / 0.7878 / 0.7834 |
| Freesound 2019 | Ruslan Baikulov (1) | 128 mels + deltas | no delta reported |
| Freesound 2019 | Dmytro Danevskyi (3) | Mel 2D + raw 1D | no delta reported |
| Freesound 2019 | OUmed (4) | Mel + EnvNet-v2 | 0.718 to 0.720 public |
| Freesound 2019 | 9th place (9) | 64 mels | 32 mels: CV 0.856 |
| Freesound 2019 | Kuaiyu (11) | 128 mels, PCEN tried | PCEN no gain |
| Cornell 2020 | Ryan Wong (1) | Mel, PANNs-style SED | no delta reported |
| Cornell 2020 | Niw (2) | 224 mels | STFT "slightly worse" |
| Cornell 2020 | DimaBert UsuSani (4) | Mel + deltas | "worked the best" |
| Cornell 2020 | Hitchcock team (5) | PANNs CNN14 | 10 to 30 s beat 5 s |
| Cornell 2020 | Deepでポン (6) | Mel, PCEN, mel^1.5 | no delta reported |
| Rainforest 2021 | Watercooled (1) | Log-mel on GPU | raw 1D failed |
| Rainforest 2021 | Selim Seferbekov (2) | 256 mels + bin index | no delta reported |
| Rainforest 2021 | SidChin (3) | 3 mel layers | PCEN, CQT failed |
| Rainforest 2021 | Hot Pursuit (4) | Mel CNN | ImageNet beat PANNs |
| Rainforest 2021 | Tropic Thunder (6) | Linear spectrogram | no delta reported |
| Rainforest 2021 | Beluga & Peter (7) | 3 mel resolutions | no delta reported |
| Rainforest 2021 | Chris Deotte (9) | 384 mels | no delta reported |
| BirdCLEF 2021 | Dr.北村 (1) | 128 mels, hop 800 | no delta reported |
| BirdCLEF 2021 | new baseline (2) | 256 or 64 mels | best single 0.7892 / 0.6846 |
| BirdCLEF 2021 | Jan Schlüter (12) | Learnable, PANNs | ResNet38 "really poor" |
| G2Net 2021 | KDL (1) | Raw 1D + filters | CQT under 0.87; 0.8858 |
| G2Net 2021 | EventHorizon (2) | Trainable front ends | beat fixed; 0.8815 |
| G2Net 2021 | GOGOGO (3) | CQT and 1D | 0.8805 / 0.8827 / 0.8831 |
| G2Net 2021 | Alex&Myles&Coolz&Jonny (10) | 1D conv for CWT | 0.87x to 0.880x |
| BirdCLEF 2022 | KDL (1) | Mel SED + BirdNET | 0.8527 private |
| BirdCLEF 2022 | LeonShangguan (2) | BirdNET alone | 0.8438 vs 0.79 |
| BirdCLEF 2022 | UEMU & slime (3) | Mel, PCEN tried | PCEN failed |
| BirdCLEF 2022 | Iafoss (7) | nnAudio CQT | 30th to 7th |
| BirdCLEF 2023 | Volodymyr (1) | 5 s mels | CQT, LEAF dropped |
| BirdCLEF 2023 | atfujita (4) | Mel, PCEN, teacher | PCEN -0.0029; KD +0.0197 |
| BirdCLEF 2023 | anonamename (6) | Mel + BirdNET embedding | 0.71 to 0.74 private |
| Bengali.AI 2023 | chimege (1) | Whisper log-mel | no delta reported |
| Bengali.AI 2023 | qdv206 (2) | wav2vec2 raw | no delta reported |
| Bengali.AI 2023 | Camphora (3) | Demucs, raw fallback | +0.001 |
| BirdCLEF 2024 | Team Kefir (1) | 10 s mel, Perch labels | +0.0244; +0.0152 |
| BirdCLEF 2024 | Team Cerberus (4) | Mel + raw | PCEN, CQT, LEAF failed |
| BirdCLEF 2024 | coolz (5) | Raw, mel, fused | ensemble 0.687173 |
| BirdCLEF+ 2025 | Nikita Babych (1) | 224 mels, 20 s | 0.842 to 0.872 |
| BirdCLEF+ 2025 | volodymyr vialactea (2) | Mel, Xeno-canto pretrain | 0.859 to 0.889 |
| BirdCLEF+ 2025 | yokuyama & RihanPiggy (7) | 256 mels | CQT, PCEN, BirdNET KD failed |
| BirdCLEF+ 2025 | finally not overfitting (9) | 256 / 128 mels | test fmax cut +0.002 |
| BirdCLEF+ 2026 | Nikita Babych (1) | Mel, Perch v2 distilled | 0.931 to 0.935+ |
| BirdCLEF+ 2026 | tennogh (2) | Mel, Perch KD tried | +0.02, dropped |
| BirdCLEF+ 2026 | 4th place (4) | Perch v2 + mel | 0.935 to 0.938 |
| BirdCLEF+ 2026 | Yannan Chen (9) | 128 mels, no Perch | finer hop failed |

61 rows from 17 competitions. The other three, Text Normalization English and Russian (text) and Brain-to-text '25 (neural signals), have no audio front end.

![Matrix of 17 competitions by eight front-end families: filled where a top-10 solution used it, X where a team reported it worse or failing, with column totals at the bottom](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-11.webp)

Recounted from the matrix, out of the 17 competitions with a sound-like input:

| Front end | Used in a top-10 solution | Reported worse or failing |
|---|---|---|
| Log-mel | 12 of 17 | 0 of 17 |
| Linear STFT | 6 of 17 | 3 of 17 |
| Raw 1D | 6 of 17 | 2 of 17 |
| MFCC / hand features | 5 of 17 | 1 of 17 |
| Pretrained audio model | 7 of 17 | 2 of 17 |
| CQT | 2 of 17 | 4 of 17 |
| PCEN | 1 of 17 | 6 of 17 |
| Learnable | 1 of 17 | 2 of 17 |

Freesound 2019 banned pretrained models; that cell reads "banned".

## 9. Where each won, and where it failed

![Timeline of the winning front end from 2013 to 2026: hand-made spectrogram features, then log-mel CNNs, raw 1D for G2Net, Whisper for Bengali speech, and log-mel with pretrained bird models from 2022 on](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-12.webp)

**Linear spectrograms and MFCC won 2013**, when the models were trees and templates that need a human to say what matters; against CNNs they lost every reported head-to-head.

**Log-mel won everything with a CNN on real sound from 2018 to 2026**, the only family never reported as the failing choice. Its tuning wins came from clip length: +0.030 for Nikita Babych (2025), +0.015 for Team Kefir (2024).

**Raw 1D won once, G2Net**, where the input is a detector signal with a chirp in noise and KDL designed the filtering from physics (a 20.43 Hz high-pass, a 300 Hz notch). On real sound it was a good ensemble member and a failure alone.

**CQT helped as a second view in G2Net and once in birds**; eight teams dropped it. **PCEN never won on its own**: its one clean measurement put it 0.0029 private behind mel, and six other teams report it failing.

**Pretrained models won the late era**: BirdNET in 2022, a Google teacher in 2023, Perch pseudo-labels in 2024, Perch v2 distillation in 2026, and Whisper or wav2vec2 in speech. The failures do not say the exotic transforms are wrong in principle; they say that with ImageNet-shaped CNNs and a clean-train, noisy-test gap, the extra machinery did not repay itself.

## 10. How to choose

![Decision tree for picking a front end: speech goes to a pretrained ASR model's own front end; animal and environmental sound starts with log-mel and asks about pretrained models and loud backgrounds; sound-shaped non-audio signals start with raw 1D](/imgs/blogs/kaggle-audio-front-ends-mel-pcen-cqt-13.webp)

1. **Is it speech?** Use a pretrained ASR model's own front end unchanged, as every top Bengali.AI writeup did, and spend the effort on data and decoding ([training ASR models](/blog/machine-learning/speech-to-text/training-asr-models)).
2. **Is it animal or environmental sound?** Start with log-mel at 32 kHz, 128 mels, `n_fft` 2,048, hop 320 to 512. Tune **clip length first**, hop and mel count second.
3. **Is there a strong pretrained model for your sounds?** Score it alone on your validation set before training anything (0.8438 beat a team's own 0.79), then use it as a teacher or blend member. If none exists, pretrain on in-domain recordings, not general sound.
4. **Does the test audio have a loud, steady background the training audio lacks?** Try PCEN as one channel or ensemble member, never as the replacement (reported failing in 6 of 17).
5. **Is it a sound-shaped signal that is not sound?** Start with raw 1D and a physics-designed band-pass; keep CQT as a second view.
6. **Want an ensemble member that disagrees with your mel models?** Add a raw 1D model: coolz's lost to mel by 0.006 alone, but the ensemble gained 0.015 over mel.

Next in the track: [*Weak labels and SED heads*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads), [*The audio augmentation playbook*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook) and [*Validation and CPU inference for audio competitions*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference); [*The Kaggle audio and speech playbook*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-speech-competitions-playbook) closes the series.

## References

### Competitions and series posts

- [Kaggle 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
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
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [Brain-to-text '25](/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions)
- [BirdCLEF 2021 to 2026: six years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Weak labels and SED heads](/blog/machine-learning/learn-from-kaggle/kaggle-audio-weak-labels-and-sed-heads)
- [Pseudo-labelling and distillation for audio](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation)
- [The audio augmentation playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook)
- [Validation and CPU inference for audio competitions](/blog/machine-learning/learn-from-kaggle/kaggle-audio-validation-and-cpu-inference)
- [The Kaggle audio and speech playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-speech-competitions-playbook)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [how Whisper works inside](/blog/machine-learning/speech-to-text/whisper-under-the-hood)
- [Training ASR models](/blog/machine-learning/speech-to-text/training-asr-models)

### Writeups (by competition, then rank)

- Whale 2013: [SluiceBox 1st and others, discussion 4156](https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156)
- NIPS4B 2013: [Mario Lasseck 1st, proceedings](https://sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf); [les bricoleurs 2nd](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections)
- Speech Commands: [Heng-Ryan-See 1st](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728); [Thomas O'Malley 2nd](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715)
- Freesound 2018: [Cochlear.ai 1st](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Jeong_102.pdf); [NUDT 4th](https://www.kaggle.com/competitions/freesound-audio-tagging/discussion/62634); [Deep Lake 7th](https://dcase.community/documents/challenge2018/technical_reports/DCASE2018_Wilhelm_109.pdf)
- Freesound 2019: [Ruslan Baikulov 1st](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924); [OUmed 4th](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440); [9th place](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409); [Kuaiyu 11th](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344)
- Cornell Birdcall: [Ryan Wong 1st](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution); [Niw 2nd](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution); [DimaBert UsuSani 4th](https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution); [Deepでポン 6th](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts)
- Rainforest: [Watercooled 1st](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution); [Selim Seferbekov 2nd](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution); [SidChin 3rd](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution); [Hot Pursuit 4th](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb); [Tropic Thunder 6th](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l); [Beluga & Peter 7th](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter)
- BirdCLEF 2021: [Dr.北村 1st](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution); [Jan Schlüter 12th](https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot)
- G2Net: [KDL 1st](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part); [EventHorizon 2nd](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl); [GOGOGO 3rd](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution); [OGOGOG 4th](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/ogogog-jarvislabs-ai-4th-place-solution-brief-summ); [NVIDIA KAGRA 8th](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part); [Alex&Myles&Coolz&Jonny 10th](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/alex-myles-coolz-jonny-10th-place-solution-cwt-1d-)
- BirdCLEF 2022: [KDL 1st](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet); [LeonShangguan 2nd](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten); [UEMU & slime 3rd](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution); [shinmura0 6th](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop); [Iafoss 7th](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution)
- BirdCLEF 2023: [Volodymyr 1st](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y); [griffith 2nd](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-); [atfujita 4th](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation); [anonamename 6th](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c)
- Bengali.AI: [chimege 1st](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution); [qdv206 2nd](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution); [Camphora 3rd](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution)
- BirdCLEF 2024: [Team Kefir 1st](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution); [Team Cerberus 4th](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-cerberus-4th-place-solution-team-cerberus); [coolz 5th](https://www.kaggle.com/competitions/birdclef-2024/writeups/coolz-5th-solution); [Team Unicorn 7th](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2)
- BirdCLEF+ 2025: [Nikita Babych 1st](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n); [volodymyr vialactea 2nd](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab); [yokuyama & RihanPiggy 7th](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution); [finally not overfitting 9th](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution)
- BirdCLEF+ 2026: [Nikita Babych 1st](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati); [tennogh 2nd](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a); [4th place](https://www.kaggle.com/competitions/birdclef-2026/writeups/4-th-place-solution); [Yannan Chen 9th](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution)

### Code

- [PANNs, audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer)
- [nnAudio](https://github.com/KinWaiCheuk/nnAudio)
- [kapre](https://github.com/keunwoochoi/kapre)
- [timm](https://github.com/rwightman/pytorch-image-models)

### Papers and other sources

- [PANNs: Large-Scale Pretrained Audio Neural Networks](https://arxiv.org/abs/1912.10211)
- [Per-Channel Energy Normalization: Why and How (Lostanlen et al.)](http://www.justinsalamon.com/uploads/4/3/9/4/4394963/lostanlen_pcen_spl2018.pdf)
- [wav2vec 2.0](https://arxiv.org/abs/2006.11477)
- [Whisper: Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)
