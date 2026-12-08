---
title: "Kaggle BirdCLEF 2021: how the winners learned to hear silence"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 24 published writeups from BirdCLEF 2021: 397 bird species, clean single-bird training clips, ten-minute test soundscapes that are mostly empty, and how the top teams detected nocall, borrowed context beyond the scored five seconds and used site and date metadata, from a nocall detector plus LightGBM table stage at first place to percentile and double thresholds behind it."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "birdclef", "sound-event-detection", "nocall", "thresholding", "metadata", "lightgbm"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 28
---

> **TL;DR.** BirdCLEF 2021 (April 1 to June 1, 2021, 816 teams, USD 5,000) gave out more than 60,000 short recordings of 397 bird species, each a clean clip of one bird close to the microphone, and asked for every 5-second window of 80 ten-minute **soundscapes** which species called, or `nocall`. More than half of those windows are empty. **Dr.北村の愉快な仲間たち won (private 0.6932)** from 17th on the public board with three stages: a "bird or no bird" detector, a bird classifier whose labels that detector softened, and a LightGBM model that turned audio into a table of candidates, neighbouring windows, site and date. The top ten finished within 0.0194. **The lesson:** silence, thresholds and context decided the board as much as the network did, and every top-ten team looked beyond the 5 seconds it was scored on.

This post covers all 24 published writeups (plus CLEF working notes, which fill the hole at rank 10). If you have never looked at a spectrogram, start with [how audio becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and the series opener [Kaggle audio competitions: how they work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work). The recipe strip below is the winning solution in six slots.

![Rank 1 recipe strip: six slots from front end to inference, with the winner's choices for BirdCLEF 2021](/imgs/blogs/kaggle-birdclef-2021-solutions-2.webp)

## 1. The task by ear

Imagine learning birdsong from a CD: one robin per track, singing a meter from the microphone. Then someone drops you in a forest at dawn and asks you to write down, every five seconds, who you heard. Mostly wind, insects and a distant road; sometimes a faint call; occasionally two birds at once. That gap between the CD and the forest is the competition.

The data came in two shapes ([Data page](https://www.kaggle.com/competitions/birdclef-2021/data), [CLEF overview paper](https://ceur-ws.org/Vol-2936/paper-123.pdf)):

- **`train_short_audio`**: more than 60,000 focal recordings from the xeno-canto archive, 397 species, at most 500 per species, nine species under 25. "Focal" means someone pointed a microphone at one bird. Each file has a **primary label**, optional **secondary labels** (birds in the background), a quality **rating**, recordist, coordinates and date, at 32 kHz.
- **`train_soundscapes`**: 20 ten-minute recordings from two test sites (COR, Costa Rica; SSW, Ithaca, New York), labelled per 5-second window. The only test-like data.
- **Test**: about 80 hidden ten-minute soundscapes from COL (Colombia), COR, SNE (Sierra Nevada, California) and SSW, so 9,600 rows of 5 seconds (our arithmetic: 80 files times 120 windows). File names carry site and date.

A **spectrogram** is the picture every team fed its network: time left to right, pitch bottom to top, darkness for loudness. A call is a short dark stroke, a song a row of strokes.

![Sound card: a loud 20-second training recording of one species with a faint background bird, beside 60 seconds of soundscape cut into twelve 5-second windows, eight of them nocall](/imgs/blogs/kaggle-birdclef-2021-solutions-1.webp)

On the right, calls are small, faint and rare, and two species share one window. Each submission row holds a space-separated set of eBird species codes (`amerob` is American robin) or `nocall`. The animation steps through those rows.

<figure class="blog-anim">
<svg viewBox="0 0 900 330" role="img" aria-label="A 5 second window slides across 60 seconds of a soundscape spectrogram; as it lands on each window, that row of the submission fills with its answer: a set of species codes or nocall" style="width:100%;height:auto;max-width:880px">
<style>
.b1-frame{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:1.5}
.b1-div{stroke:var(--border,#d1d5db);stroke-width:1;stroke-dasharray:3 3}
.b1-call{stroke:var(--text-primary,#1f2937);stroke-width:3;stroke-linecap:round}
.b1-faint{stroke:var(--text-secondary,#6b7280);stroke-width:2;stroke-linecap:round}
.b1-noise{stroke:var(--border,#d1d5db);stroke-width:1.5}
.b1-win{fill:var(--accent,#6366f1);fill-opacity:.16;stroke:var(--accent,#6366f1);stroke-width:2.5}
.b1-cell{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1}
.b1-t{font:500 11px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.b1-a{font:600 12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.b1-bird{fill:var(--accent,#6366f1)}
.b1-id{font:400 9.5px ui-monospace,monospace;fill:var(--text-secondary,#6b7280);text-anchor:middle}
.b1-h{font:600 13px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.b1-cover{fill:var(--background,#fff)}
@keyframes b1-step{0%{transform:translateX(0)}100%{transform:translateX(840px)}}
.b1-mv{animation:b1-step 18s steps(12,end) infinite}
@media (prefers-reduced-motion:reduce){.b1-mv{animation:none}.b1-cover{display:none}}
</style>
<text class="b1-h" x="30" y="22">60 s of a soundscape (synthetic): pitch up, time to the right, darker = louder</text>
<text class="b1-t" x="65" y="40">0-5 s</text>
<text class="b1-t" x="135" y="40">5-10 s</text>
<text class="b1-t" x="205" y="40">10-15 s</text>
<text class="b1-t" x="275" y="40">15-20 s</text>
<text class="b1-t" x="345" y="40">20-25 s</text>
<text class="b1-t" x="415" y="40">25-30 s</text>
<text class="b1-t" x="485" y="40">30-35 s</text>
<text class="b1-t" x="555" y="40">35-40 s</text>
<text class="b1-t" x="625" y="40">40-45 s</text>
<text class="b1-t" x="695" y="40">45-50 s</text>
<text class="b1-t" x="765" y="40">50-55 s</text>
<text class="b1-t" x="835" y="40">55-60 s</text>
<rect class="b1-frame" x="30" y="48" width="840" height="130"/>
<line class="b1-div" x1="100" y1="48" x2="100" y2="178"/>
<line class="b1-div" x1="170" y1="48" x2="170" y2="178"/>
<line class="b1-div" x1="240" y1="48" x2="240" y2="178"/>
<line class="b1-div" x1="310" y1="48" x2="310" y2="178"/>
<line class="b1-div" x1="380" y1="48" x2="380" y2="178"/>
<line class="b1-div" x1="450" y1="48" x2="450" y2="178"/>
<line class="b1-div" x1="520" y1="48" x2="520" y2="178"/>
<line class="b1-div" x1="590" y1="48" x2="590" y2="178"/>
<line class="b1-div" x1="660" y1="48" x2="660" y2="178"/>
<line class="b1-div" x1="730" y1="48" x2="730" y2="178"/>
<line class="b1-div" x1="800" y1="48" x2="800" y2="178"/>
<line class="b1-noise" x1="34" y1="162" x2="46" y2="162"/>
<line class="b1-noise" x1="56" y1="162" x2="75" y2="162"/>
<line class="b1-noise" x1="90" y1="162" x2="116" y2="162"/>
<line class="b1-noise" x1="127" y1="162" x2="142" y2="162"/>
<line class="b1-noise" x1="158" y1="162" x2="180" y2="162"/>
<line class="b1-noise" x1="192" y1="162" x2="221" y2="162"/>
<line class="b1-noise" x1="238" y1="162" x2="256" y2="162"/>
<line class="b1-noise" x1="269" y1="162" x2="294" y2="162"/>
<line class="b1-noise" x1="312" y1="162" x2="326" y2="162"/>
<line class="b1-noise" x1="340" y1="162" x2="361" y2="162"/>
<line class="b1-noise" x1="371" y1="162" x2="399" y2="162"/>
<line class="b1-noise" x1="414" y1="162" x2="431" y2="162"/>
<line class="b1-noise" x1="442" y1="162" x2="466" y2="162"/>
<line class="b1-noise" x1="482" y1="162" x2="495" y2="162"/>
<line class="b1-noise" x1="507" y1="162" x2="527" y2="162"/>
<line class="b1-noise" x1="544" y1="162" x2="571" y2="162"/>
<line class="b1-noise" x1="584" y1="162" x2="600" y2="162"/>
<line class="b1-noise" x1="618" y1="162" x2="641" y2="162"/>
<line class="b1-noise" x1="655" y1="162" x2="667" y2="162"/>
<line class="b1-noise" x1="677" y1="162" x2="696" y2="162"/>
<line class="b1-noise" x1="711" y1="162" x2="737" y2="162"/>
<line class="b1-noise" x1="748" y1="162" x2="763" y2="162"/>
<line class="b1-noise" x1="779" y1="162" x2="801" y2="162"/>
<line class="b1-noise" x1="813" y1="162" x2="842" y2="162"/>
<line class="b1-noise" x1="859" y1="162" x2="866" y2="162"/>
<line class="b1-noise" x1="34" y1="170" x2="46" y2="170"/>
<line class="b1-noise" x1="56" y1="170" x2="75" y2="170"/>
<line class="b1-noise" x1="90" y1="170" x2="116" y2="170"/>
<line class="b1-noise" x1="127" y1="170" x2="142" y2="170"/>
<line class="b1-noise" x1="158" y1="170" x2="180" y2="170"/>
<line class="b1-noise" x1="192" y1="170" x2="221" y2="170"/>
<line class="b1-noise" x1="238" y1="170" x2="256" y2="170"/>
<line class="b1-noise" x1="269" y1="170" x2="294" y2="170"/>
<line class="b1-noise" x1="312" y1="170" x2="326" y2="170"/>
<line class="b1-noise" x1="340" y1="170" x2="361" y2="170"/>
<line class="b1-noise" x1="371" y1="170" x2="399" y2="170"/>
<line class="b1-noise" x1="414" y1="170" x2="431" y2="170"/>
<line class="b1-noise" x1="442" y1="170" x2="466" y2="170"/>
<line class="b1-noise" x1="482" y1="170" x2="495" y2="170"/>
<line class="b1-noise" x1="507" y1="170" x2="527" y2="170"/>
<line class="b1-noise" x1="544" y1="170" x2="571" y2="170"/>
<line class="b1-noise" x1="584" y1="170" x2="600" y2="170"/>
<line class="b1-noise" x1="618" y1="170" x2="641" y2="170"/>
<line class="b1-noise" x1="655" y1="170" x2="667" y2="170"/>
<line class="b1-noise" x1="677" y1="170" x2="696" y2="170"/>
<line class="b1-noise" x1="711" y1="170" x2="737" y2="170"/>
<line class="b1-noise" x1="748" y1="170" x2="763" y2="170"/>
<line class="b1-noise" x1="779" y1="170" x2="801" y2="170"/>
<line class="b1-noise" x1="813" y1="170" x2="842" y2="170"/>
<line class="b1-noise" x1="859" y1="170" x2="866" y2="170"/>
<line class="b1-call" x1="184" y1="79" x2="192" y2="97"/>
<line class="b1-call" x1="200" y1="79" x2="208" y2="97"/>
<line class="b1-call" x1="216" y1="79" x2="224" y2="97"/>
<line class="b1-call" x1="324" y1="81" x2="332" y2="99"/>
<line class="b1-call" x1="340" y1="81" x2="348" y2="99"/>
<line class="b1-call" x1="356" y1="81" x2="364" y2="99"/>
<line class="b1-faint" x1="324" y1="53" x2="332" y2="71"/>
<line class="b1-faint" x1="340" y1="53" x2="348" y2="71"/>
<line class="b1-faint" x1="356" y1="53" x2="364" y2="71"/>
<line class="b1-faint" x1="604" y1="93" x2="612" y2="111"/>
<line class="b1-faint" x1="620" y1="93" x2="628" y2="111"/>
<line class="b1-faint" x1="636" y1="93" x2="644" y2="111"/>
<line class="b1-faint" x1="744" y1="73" x2="752" y2="91"/>
<line class="b1-faint" x1="760" y1="73" x2="768" y2="91"/>
<line class="b1-faint" x1="776" y1="73" x2="784" y2="91"/>
<rect class="b1-win b1-mv" x="30" y="46" width="70" height="134" rx="4"/>
<text class="b1-h" x="30" y="206">submission rows (row_id, birds)</text>
<rect class="b1-cell" x="32" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="65" y="241">nocall</text>
<text class="b1-id" x="65" y="274">_SSW_5</text>
<rect class="b1-cell" x="102" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="135" y="241">nocall</text>
<text class="b1-id" x="135" y="274">_SSW_10</text>
<rect class="b1-cell" x="172" y="214" width="66" height="44" rx="4"/>
<text class="b1-a b1-bird" x="205" y="241">norcar</text>
<text class="b1-id" x="205" y="274">_SSW_15</text>
<rect class="b1-cell" x="242" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="275" y="241">nocall</text>
<text class="b1-id" x="275" y="274">_SSW_20</text>
<rect class="b1-cell" x="312" y="214" width="66" height="44" rx="4"/>
<text class="b1-a b1-bird" x="345" y="232">norcar</text>
<text class="b1-a b1-bird" x="345" y="248">bkcchi</text>
<text class="b1-id" x="345" y="274">_SSW_25</text>
<rect class="b1-cell" x="382" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="415" y="241">nocall</text>
<text class="b1-id" x="415" y="274">_SSW_30</text>
<rect class="b1-cell" x="452" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="485" y="241">nocall</text>
<text class="b1-id" x="485" y="274">_SSW_35</text>
<rect class="b1-cell" x="522" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="555" y="241">nocall</text>
<text class="b1-id" x="555" y="274">_SSW_40</text>
<rect class="b1-cell" x="592" y="214" width="66" height="44" rx="4"/>
<text class="b1-a b1-bird" x="625" y="241">amerob</text>
<text class="b1-id" x="625" y="274">_SSW_45</text>
<rect class="b1-cell" x="662" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="695" y="241">nocall</text>
<text class="b1-id" x="695" y="274">_SSW_50</text>
<rect class="b1-cell" x="732" y="214" width="66" height="44" rx="4"/>
<text class="b1-a b1-bird" x="765" y="241">norcar</text>
<text class="b1-id" x="765" y="274">_SSW_55</text>
<rect class="b1-cell" x="802" y="214" width="66" height="44" rx="4"/>
<text class="b1-a" x="835" y="241">nocall</text>
<text class="b1-id" x="835" y="274">_SSW_60</text>
<rect class="b1-cover b1-mv" x="100" y="210" width="790" height="72"/>
<text class="b1-t" x="450" y="304">8 of these 12 rows are nocall (67%), close to the 63.7% nocall share in train_soundscapes</text>
<text class="b1-t" x="450" y="322">row_id form: &lt;audio_id&gt;_&lt;site&gt;_&lt;end second&gt;, e.g. ..._SSW_5</text>
</svg>
<figcaption>One row per 5 s: the window steps across a minute of soundscape and each row gets its answer, a space-separated set of species codes or nocall.</figcaption>
</figure>

It was a **code competition**: an offline notebook with at most 9 hours on CPU or 3 on GPU ([Code Requirements](https://www.kaggle.com/competitions/birdclef-2021/overview/code-requirements)), public external data and pretrained models allowed. The winner used 15 minutes. Compute was not the hard part.

## 2. What made it hard

**Domain shift.** A focal robin fills the frame; a soundscape robin 50 meters away is a whisper under insects. A network that learned "robin = loud dark stroke" must recognise a pale smudge. The 20 labelled soundscapes were too few to train on, so they became almost everyone's validation set.

**Weak labels.** A 40-second file labelled `amerob` says a robin is *somewhere* in it. A random 5-second cut may be silence still labelled robin. Ranks 1, 2, 3 and 18 each attacked this differently, and those differences are the best part of the competition.

**Silence is the majority class.** First place submitted all-`nocall`, which scores exactly the share of empty windows: 0.637 on `train_soundscapes`, 0.54 on public ([detailed writeup](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927)). The host's all-`nocall` baseline scored 0.4799 private. Every false bird costs a window you could have won for free, so deciding *when to say nothing* became a model of its own.

| Pressure | What it looks like | Typical answer in the writeups |
|---|---|---|
| Focal train, passive test | loud single bird vs faint mixtures | bird-free noise, power and frequency augmentations |
| Weak, file-level labels | silence labelled as a bird | long crops, attention over segments, detector-weighted labels |
| Empty windows dominate | 54 to 64% of rows are `nocall` | nocall detectors, nocall thresholds, nocall injection |
| Only 20 labelled soundscapes | noisy validation | bootstrapped CV, one global threshold, percentile thresholds |

## 3. The metric on a toy example

The score is a **row-wise micro F1**. Per 5-second row, precision is the share of your predicted labels that are right, recall the share of true labels you found, and F1 their harmonic mean (high only when both are). `nocall` is one more label; the score averages the row F1s ([Evaluation page](https://www.kaggle.com/competitions/birdclef-2021/overview/evaluation)). For truth set $T$ and prediction set $P$:

$$
F1_{row} = \frac{2\,|T \cap P|}{|T| + |P|}
$$

![Worked row-wise F1 on five toy rows: two perfect rows, two rows at 0.67, one row at zero, mean 0.67; the all-nocall baseline on the same rows scores 0.40](/imgs/blogs/kaggle-birdclef-2021-solutions-3.webp)

Notice: any bird predicted in a truly empty row scores zero, the most expensive mistake on the board, while one right bird plus one wrong bird still earns 0.67. That asymmetry is why adding `nocall` to an uncertain prediction can pay. An illustrative toy, with that trick on two rows:

```python
# Illustrative toy, not any team's code: the BirdCLEF 2021 row-wise micro F1
# and what "nocall injection" does to it.

def row_f1(truth: set, pred: set) -> float:
    tp = len(truth & pred)
    if tp == 0:
        return 0.0
    precision = tp / len(pred)
    recall = tp / len(truth)
    return 2 * precision * recall / (precision + recall)

rows = [  # (truth, prediction) for five 5-second windows
    ({"nocall"}, {"nocall"}),
    ({"amerob"}, {"amerob", "norcar"}),
    ({"amerob", "bkcchi"}, {"amerob"}),
    ({"nocall"}, {"norcar"}),
    ({"bkcchi"}, {"bkcchi"}),
]

def score(rows):
    return sum(row_f1(t, p) for t, p in rows) / len(rows)

print(f"model        : {score(rows):.3f}")
print(f"all nocall   : {score([(t, {'nocall'}) for t, _ in rows]):.3f}")

# Nocall injection: add "nocall" to a row's prediction when a separate
# estimate says the window is probably empty (here: rows 2 and 4).
p_empty = [0.9, 0.7, 0.2, 0.8, 0.1]
injected = [(t, p | {"nocall"} if pe > 0.5 and "nocall" not in p else p)
            for (t, p), pe in zip(rows, p_empty)]
print(f"with injection: {score(injected):.3f}")
for (t, p), (_, q) in zip(rows, injected):
    if p != q:
        print(f"  {sorted(t)} {sorted(p)} -> {sorted(q)}: "
              f"{row_f1(t, p):.2f} -> {row_f1(t, q):.2f}")
```

```console
model        : 0.667
all nocall   : 0.400
with injection: 0.767
  ['amerob'] ['amerob', 'norcar'] -> ['amerob', 'nocall', 'norcar']: 0.67 -> 0.50
  ['nocall'] ['norcar'] -> ['nocall', 'norcar']: 0.00 -> 0.67
```

Injection lost 0.17 on a row with a real bird and gained 0.67 on an empty one. The host's overview paper names the consequence: "threshold tuning (especially for 'nocall' segments) had a significant impact, often masking the real performance of the algorithms".

## 4. The scorecard

![Top 10 private scores as dots between 0.670 and 0.695, with a public-to-private slope panel: rank 1 up from public 17, rank 6 up from 21, the public leader down to 9th](/imgs/blogs/kaggle-birdclef-2021-solutions-4.webp)

Public scored 35% of the test windows, private "roughly 65% of the test data (based on a random split)". With 80 files from four different sites, 35% is a noisy sample: the winner came from 17th, sixth from 21st, the public leader finished 9th.

| Rank | Team | Private F1 | Public rank | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | Dr.北村の愉快な仲間たち | 0.6932 | 17 | CNN + GBDT stage | detector-weighted labels, LightGBM over top 5 candidates | [quick](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), [detailed](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927) |
| 2 | new baseline | 0.6893 | 3 | CNN, 30 s crops | 6 x 5 s folding, percentile threshold | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution) |
| 3 | Shiro | 0.6891 | 4 | SED + attention | 4 x 5 s clips, double threshold | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission) |
| 4 | Third time's the charm. | 0.6864 | 6 | SED + attention | 30 s context, site and month masks | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution) |
| 5 | Kramarenko Vladislav | 0.6820 | 7 | SED | power-contrast augmentation | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution) |
| 6 | Ray | 0.6790 | 21 | SED | 30 s clips, threshold voting | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution) |
| 7 | BORB | 0.6788 | 8 | post-processing | lower threshold after a confident hit | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or) |
| 8 | KDL | 0.6778 | 10 | SED | 40 s chunks, call + nocall thresholds | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup) |
| 9 | tezdhar | 0.6751 | 1 | CNN + rule | file and day maxima rule | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution) |
| 10 | Ed and Satoru | 0.6738 | 13 | CNN + LR/SVM | rolling-mean second stage | no writeup; [paper-131](https://ceur-ws.org/Vol-2936/paper-131.pdf) |

**24 writeups found, all covered:** 19 linked from the leaderboard plus 5 extra forum posts (two of them, the host recap and a split question, carry no technique). Rank 10 has no Kaggle writeup, so its section uses the team's CLEF note, and 11th place (CPMP) also gets a full section so ten Kaggle writeups get the full treatment. The winner's public score is printed as 0.7620 in its paper and 0.7736 in two others; we use neither.

## 5. The winning solution: Dr.北村の愉快な仲間たち

Naoki Murakami, Hajime Tanaka and Masataka Nishimori, all on Colab Pro, wrote a [quick writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), a [detailed writeup](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927) and [paper-136](https://ceur-ws.org/Vol-2936/paper-136.pdf); [code on GitHub](https://github.com/namakemono/kaggle-birdclef-2021).

### The intuition: "is anyone singing?" differs from "who is singing?"

A receptionist only checks whether anyone is in the waiting room; a specialist diagnoses. You would not train the specialist on photos of empty chairs. The team: "we speculated that the difference between birdcalls by bird species and the difference between birds singing and nocall might be qualitatively different". So: a receptionist (nocall detector), a specialist (bird classifier), and a manager who reads both plus the map and calendar (LightGBM).

### Stage 1: a detector that hears only "bird or no bird"

The soundscapes held too little empty audio, so the detector trained on **freefield1010**, public 10-second field clips tagged bird or no bird (5,755 no-bird, 1,935 bird, first 7 seconds of each): a ResNeXt50 on mel spectrograms with flips, normalisation and JPEG compression, Adam with cosine warm restarts, five-fold accuracy 0.89857 (paper).

The obvious use, deleting empty windows and classifying the rest, "did not work". The use that worked was at **training time**: fix the labels.

![One training file cut into four 7-second segments: the detector's call probability (0.95, 0.10, 0.55, 0.90, illustrative) becomes each segment's training target, while the hard-gate alternative is struck through](/imgs/blogs/kaggle-birdclef-2021-solutions-5.webp)

Each 7-second segment's target is its file label times the detector's call probability, so a hiss segment gets about 0.1 instead of a confident 1. Secondary labels get 0.6 times that probability, and smoothing keeps targets between 0.0025 and 0.995. Rather than guess where the bird is, ask a cheap model how likely each piece is to hold any bird.

### Stage 2: ten ResNeSt50 bird classifiers

The specialist is a ResNeSt50 multilabel classifier (the overview paper says ResNet50, contradicting the team's own paper; we follow the team). Front end: 32 kHz, 128 mels from 0 to 16,000 Hz, FFT window 3,200, hop 800, 7-second segments as 128 x 281 images precomputed to disk. Mixup with alpha 0.5 or 5.0, batch 100, Adam with cosine annealing. Some variants added freefield1010 and BirdCLEF 2020 segments with all-zero targets, teaching what nothing sounds like; some split folds by recordist so one person's microphone never sits on both sides. Checkpoints were picked by row F1 on `train_soundscapes`: singles 0.737 to 0.757, the ten-model average 0.788 (paper).

### Stage 3: turn the audio into a table

The winning move. Each window keeps its **top 5 candidate species**; each candidate becomes a table row, and LightGBM (a gradient-boosted tree library) decides whether that bird really calls there. In the team's words: "we created another table competition by ourselves".

![A probability lane for one candidate species across 13 windows, with the six windows on each side bracketed, unrolled into one LightGBM feature row with neighbour probabilities, file statistics, site and date](/imgs/blogs/kaggle-birdclef-2021-solutions-6.webp)

One window is thin evidence. A bird singing at 25 seconds probably sings at 20 and 30, and a species never recorded near the site is unlikely. Trees are good at mixing such features: year, month, sum, mean and max of the species' probability over the file, the previous and next one to six window probabilities, rank, latitude, longitude, bird id, seconds, appearance counts in the file and at the site. Labels came from out-of-fold predictions on the short audio (positive if in the primary or secondary labels, zeroed when the detector heard no bird). One global threshold was found by **ternary search** (repeatedly discarding a third of the interval around a single peak) on `train_soundscapes`.

### Stage 4: nocall injection

If a window probably is empty, add `nocall` even when a bird is predicted: the toy's 0 becomes 0.67.

![Nocall injection on two rows: an empty row rises from 0.00 to 0.67 and a bird row falls from 1.00 to 0.67, with the trade drawn to scale and the CV moving from 0.833286 to 0.837063](/imgs/blogs/kaggle-birdclef-2021-solutions-7.webp)

CV went from 0.833286 to 0.837063 (paper), a 0.0038 gain in a competition where 2nd and 3rd were 0.0002 apart. The submission used "only 15 minutes out of the 3-hour time limit".

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Submitted all-`nocall` to measure the empty share | 0.637 `train_soundscapes`, 0.54 public (2020: 0.577 / 0.544) |
| Hypothesis | Bird vs no bird is a different task from which bird | not stated |
| Experiment | Hard-gate empty windows, classify the rest | "this did not work" (no number) |
| Decision | Multiply labels by the detector's call probability; secondary 0.6 times | detector accuracy 0.89857; "This worked well" (no delta) |
| Evidence | Ten stage-2 models averaged | singles 0.737 to 0.757, average 0.788 |
| Decision | LightGBM over top 5 candidates, neighbours and metadata | no isolated delta stated |
| Experiment | Threshold chosen as if nocall were 54% of rows | "it was better not to change it" |
| Decision | Nocall injection, tuned by ternary search | CV 0.833286 to 0.837063 |

The method reads top to bottom: measure a fact about the data, name a hypothesis, try the blunt version, keep the soft one. The gap: no isolated number for the LightGBM stage.

## 6. Second place: new baseline

Christof Henkel, Pascal Pfeiffer and Philipp Singer: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution), [paper-134](https://ceur-ws.org/Vol-2936/paper-134.pdf), [code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place).

### The idea: train long, predict short

Against weak labels they took **random 30-second crops**, because "30 seconds was beneficial as we do not know where the labels are". To keep test-time input shape, the 30 seconds are cut into six 5-second tiles, run through the same CNN as a batch, glued back along time, then pooled.

![A 30-second crop cut into six 5-second tiles, run through one CNN as a batch, the feature maps joined into one 30-second map, then GeM pooling and a linear layer over 397 species](/imgs/blogs/kaggle-birdclef-2021-solutions-8.webp)

The CNN only ever sees 5-second tiles, as at test time, while the label applies to 30 seconds, where the bird almost surely is. Pooling is GeM (a learnable blend between average and max), then one linear layer.

### The mechanism

- **Backbones** (ImageNet-pretrained, timm): resnet34, tf_efficientnetv2_s_in21k, tf_efficientnetv2_m_in21k, eca_nfnet_l0; best single eca_nfnet_l0 at public 0.7892 / private 0.6846.
- **Front end**: torchaudio mels on GPU, either window 1,024, hop 320, 50 to 14,000 Hz, 256 mels, or window 2,048, hop 512, 64 mels.
- **Labels**: union of primary and secondary, loss weighted by rating over max rating, one-sided smoothing adding 0.01 to 0.025 to negatives.
- **Augmentation**: mixup between recordings and *within* a recording across the six tiles; bird-free background from freefield1010, three empty validation files and earlier years.
- **Binary bird model**: 15 averaged SED-style models (seresnext26t_32x4d, tf_efficientnet_b0_ns) on freefield1010, warblrb10k and BirdVox-DCASE-20k, applied as $p_{bird} \times (1 + 0.8\,p_{binary})$: busy windows boost every bird.
- **Ensemble**: 9 models times 6 seeds, simple mean, about 1 hour of 3.

### Percentile thresholds

"choosing hard thresholds can be problematic when you introduce new blends to your solution": averaging models shrinks or stretches probabilities, so a 0.5 tuned for one blend is wrong for the next. They thresholded **ranks** instead: flatten every (window, species) score and keep only the top slice.

![Two sorted-score curves: a fixed 0.5 cut keeps very different counts from blend A and blend B, while a top-0.19% cut keeps the same count from both; facts box with the 0.9987, 0.9980 and 0.9981 settings](/imgs/blogs/kaggle-birdclef-2021-solutions-9.webp)

Read as a quantile, 0.9981 keeps the top 0.19% of scores, about 0.75 species per window across 397 species (our arithmetic). The optimum was 0.9987 on CV and about 0.9980 on public; of 0.9981 and a 0.9973 "gamble", "The better sub was clearly 0.9981", and a slightly higher percentile might have meant "a potential first place".

### Validation they could trust

Full-soundscape CV ran "close to 0.84" because three files held no birds. Dropping them gave CV-3 (about 0.81), which they **bootstrapped**: 10 subsets of 80%, each resampled 50 times at 65% (the private share), 500 in all. Mean 0.800, standard deviation 0.0365, range 0.706 to 0.906 (paper). That spread exceeds the whole top-ten gap: the clearest statement in any writeup of how much luck sat in this board. Final: CV 0.8000, public 0.7998, private 0.6893.

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Full-soundscape CV inflated by three bird-free files | close to 0.84 |
| Decision | Drop them, bootstrap 500 subsets | CV-3 about 0.81, std 0.0365 |
| Hypothesis | 30-second crops cover weak labels | not stated as a number |
| Observation | Hard thresholds drift when the blend changes | not stated |
| Decision | Percentile threshold on flattened predictions | 0.9987 CV, about 0.9980 public, 0.9981 beat 0.9973 |
| Experiment | TTA and pseudo tagging | TTA "could not make work"; pseudo tagging "could not improve our blends" |
| Evidence | Final ensemble | 0.8000 / 0.7998 / 0.6893 |

**Versus the winner:** both built a bird/no-bird model, but 2nd applied it at *inference* as a multiplier while 1st used it at *training* to clean labels; and 2nd made the threshold blend-proof by turning it into a rank.

## 7. Third place: Shiro

Shiro's [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission) is about one gap: "there is a gap, between the label given to the model during training (sample level) and during inference (5-second segment-level)".

### The idea: let the model choose where the bird is

A **SED** model (sound event detection) scores each small time step, then pools those scores into a clip score; attention pooling learns which steps to trust. Shiro trained on **20-second clips** cut into four 5-second spectrograms, with an **attention block over the four segment outputs** producing the clip prediction used in the loss. The label says "a robin is somewhere in these 20 seconds"; attention picks the window. Training on short clips, he wrote, "will introduce noise to our training".

![Shiro's 20-second clip as four segments with per-timestep scores (segment maxima 0.62, 0.08, 0.35, 0.71, illustrative), attention giving a clip score of 0.58, and two threshold cases: a segment kept because the clip passes t2, a segment spike dropped because the clip fails t2](/imgs/blogs/kaggle-birdclef-2021-solutions-10.webp)

### The mechanism

- **Backbones** (timm): SeResNet50, EfficientNet B2 to B7; torchlibrosa mels per segment (parameters not stated).
- **Loss**: "cross entropy loss" on the attention output, label smoothing 0.05 "as the label was still noisy"; mixup on signal and spectrogram worked. Checkpoints by class-averaged PR-AUC (a threshold-free ranking score).
- **Double threshold**: one ensemble gives a 20-second clip score, another a 5-second segment score (max over time). Keep a bird only if segment > t1 **and** clip > t2: a lone blip the clip view does not believe is dropped. Values not stated.
- **Ensemble**: 18 checkpoints, not all folds trained "because of hardware issues" (a GTX 1080 Ti plus Colab).

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Clip-level labels, 5-second scoring | not stated |
| Hypothesis | Short training clips add label noise | not stated |
| Decision | 20 s as 4 x 5 s with attention over segments | not stated |
| Decision | Label smoothing 0.05; PR-AUC checkpoint selection | not stated |
| Decision | Segment > t1 AND clip > t2 | thresholds not stated |
| Evidence | Mixup on signal and spectrogram worked | private 0.6891, public 0.7919 (paper-134 table) |

No CV deltas, so this log is reasoning without numbers. **Versus the top two:** no nocall model at all; silence is whatever two views fail to agree on.

## 8. Ranks 4 to 11, grouped by approach

Three families: SED with long context (4, 5, 6, 8), ensembles with rule-based or learned post-processing (7, 9, 10) and a transformer outlier (11). The figure lines up how far beyond the scored window four teams listened.

![One 60-second axis with the scored 25 to 30 second window marked, and lanes showing the 30-second centred window of rank 4, the 40-second overlapping chunks of rank 8, the 30-second species-set windows of rank 12 and the 30-second clips of rank 6](/imgs/blogs/kaggle-birdclef-2021-solutions-11.webp)

### 4th: Third time's the charm.

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution), [code](https://github.com/tattaka/birdclef-2021). SED after [hidehisaarai1213's starter](https://www.kaggle.com/hidehisaarai1213/pytorch-training-birdclef2021-starter), "various backbones"; mels at 32 kHz, 128 bands, n_fft 2,048, hop 512, top_db 80; 10 to 30-second crops. Loss: clip BCE plus 0.5 times BCE on the max frame logit, which pushes localisation; attention fine-tuned 10 more epochs on 30-second segments. Waveform Gaussian, uniform and pink noise, mel mixup (probability 0.2 to 0.5, alpha 0.8), 40 to 50 epochs. Their own numbers: **pseudo-label relabelling** (re-predict each file, crop frame predictions to the training window; only files without secondary labels) "about 0.01" on single models; **global-information inference** (predict 30 seconds with the target centred, crop back) "about 0.03"; **double threshold** (30-second clip > 0.05 and 5-second > 0.025, tuned by dual annealing) "0.03"; site (450 m) and month masks "less than 0.01". Up to 62 models, best private 47. Masking probes (by bird 0.71 to 0.64, by site 0.71 to 0.58) revealed which sites public covered.

### 5th: Kramarenko Vladislav

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution). His [Cornell Birdcall 2nd-place code](https://github.com/vlomme/Birdcall-Identification-competition) switched to SED ("+1%"): sr 21,952, n_fft 1,536, hop 245, 224 mels, a 224 x 448 image per 5 seconds; sed_resnet50, sed_resnest50, sed_efficientnet-b0; loss averaging clip and segment-max BCE; background birds at 0.3.

![The same synthetic call four ways: original, power contrast (image raised to a power between 0.5 and 3), high frequencies faded with probability 0.5, and bird-free noise mixed in](/imgs/blogs/kaggle-birdclef-2021-solutions-14.webp)

The augmentations target the focal-to-soundscape gap. **Raising the spectrogram to a power** from 0.5 to 3 changes contrast: high powers make calls pop, low powers flatten everything to grey, roughly what distance does. **Fading high frequencies** (probability 0.5) mimics highs dying first over distance. Plus rain, noise and conversation, white, pink and band noise, slight speed changes; more noise "increases recall, but reduces precision". Inference raises a bird across the whole file once seen, ensembles 14 models as the mean of a geometric mean and a root-mean-square, and filters by region. Lower threshold "+1%", averaging "+1%", region filter "+0%"; trained in "24 hours on gtx1060".

### 6th: Ray

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution). DenseNet SED on 30-second clips for training and inference (n_fft 1,024, hop 320, 64 mels); secondary labels "treated the same as the primary label"; BCE. The broadest augmentation list in the top ten: Gaussian noise and SNR, gain, pink noise, rain and insects, nocall soundscape segments, SpecAugment, mixup. Instead of averaging, Ray **voted**: per-model thresholds from a grid search, recall-leaning, with the vote limit chosen on `train_soundscapes`; a geographic restriction "improved the score a little bit". Up from 21st public.

### 7th: BORB

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or), post-processing only. A bird that sings once usually sings again, maybe fainter. Start each bird at a median threshold; once it crosses a high threshold, drop it to a low threshold for the rest of that file. Tuned with optuna, credited to triplex's [Cornell 17th-place inference](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/master/inference.py).

![One species across a 10-minute file: faint bumps before the first confident hit at 0.85 are missed, then the threshold drops and later bumps are caught; BORB's rule took a public notebook from 0.55 to 0.62 private](/imgs/blogs/kaggle-birdclef-2021-solutions-13.webp)

On kkiller's public notebook: 0.55 to 0.62 private, "+0.07". A 360 km location variant cost 0.01 public and was not selected, though "our best submission is 0.68 with location processing". The inset lists teams with sibling "listen harder once heard" rules.

### 8th: KDL

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup). 29 EfficientNet and EfficientNetV2 SED models on 20 or 5-second chunks (n_fft 2,048, hop 512, 256 mels, two at 320), BCEFocal2Way loss, Gaussian and pink noise, volume, some pitch shift; mixup worked but was not used. Validation mirrored the metric: 0.54 times nocall F1 plus 0.46 times call F1. Soft out-of-fold pseudo-labels masked the loss for some classes. Inference on 40-second chunks (0 to 40, 20 to 60 seconds) averaged in the overlap ([notebook](https://www.kaggle.com/hidehisaarai1213/birdclef2021-infer-between-chunk)); blend weights, call and nocall thresholds searched jointly; a site mask. The host paper notes that without `nocall`, KDL "had the best average F1 over species" in the top 15: the best bird identifier finished 8th on how silence was scored.

### 9th: tezdhar

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution). The public leader. resnest50, efficientnet-b0 and densenet121 on 5 to 7-second clips, hops 200 and 320, mels raised to per-model powers, sum or mean pooling, down-weighted secondary labels, noise and nocall clips, modified mixup. Then a **hand-written rule**: a weighted, clipped sum of the 5-second probability, clip max and mean, nearby training-record counts and the whole-day maximum; test spectrograms squeezed 2 to 5% in time. Learned meta-models (LightGBM, random forest, logistic regression) did *not* beat his rule, while at first place LightGBM did; one plausible difference (ours) is that first place trained its table on short-audio out-of-fold predictions rather than 20 soundscapes.

### 10th: Ed and Satoru (no Kaggle writeup; CLEF paper)

From [paper-131](https://ceur-ws.org/Vol-2936/paper-131.pdf) ([code](https://github.com/kumar-shubham-ml/kaggle-birdclef-2021)). Librosa mels (32 kHz, 128 bands, 0 to 16,000 Hz, n_fft 3,200, 7-second overlapping windows), 1,300 Cornell 2020 files added. ResNeSt-50 was the best backbone (out-of-fold F1 0.755, soundscape 0.706); 13 models including the Cornell 2020 1st and 2nd-place ones. Image mixing of 2 or 3 clips, random power, white, pink and bandpass noise, lowered highs; 60 epochs, Adam, cosine from 0.001; validation 0.63 times nocall F1 plus 0.37 times call F1. A logistic-regression then SVM second stage over rolling means of 3 and 9 windows: "0.005-0.007 boost"; location features "+0.002". (Bird, site) pairs farther than 100 from any record were dropped (haversine; unit not printed), as were two frequent false positives. "bigger architectures did not necessarily provide better results".

### 11th: CPMP (full section in place of a 10th Kaggle writeup)

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code), [paper-137](https://ceur-ws.org/Vol-2936/paper-137.pdf), [code](https://github.com/jfpuget/STFT_Transformer). Jean-François Puget's journal has a number at every step: EfficientNet-B3 on the first and last 5 seconds of each file, public 0.69 (private 0.60); tuned thresholds 0.75 (0.64); 2 seeds times 5 folds 0.80 (0.66). Then the **STFT Transformer**: DeiT fed spectrogram *time slices* as patches (576 time steps of a 256 x 576 spectrogram on a 24 x 24 grid) to reuse ImageNet weights. DeiT alone 0.77 / 0.66; the paper argues it works because it "does not learn pitch invariant patterns" (a bird's pitch is part of its identity). The final blend: 0.80 / 0.67. Validation weighted nocall F1 by 0.54. A 384 x 384 ViT was "disappointing".

## 9. Metadata: where and when a bird can be

The plan's hook for this competition was metadata as features. File names gave site and date; training metadata gave coordinates and dates for 60,000 recordings.

![Schematic map of the four test sites, a zoom on SSW with the 360 km and 100-unit squares to scale and the 450-meter site mask smaller than the dot, a month-mask strip, and the reported payoff: incremental, under 0.01 at rank 4](/imgs/blogs/kaggle-birdclef-2021-solutions-12.webp)

Eight of the top ten used it, in three shapes: hard masks (4th, 5th, 6th, 8th), soft rules (7th's unselected 360 km variant, 9th's record counts, 10th's distance filter at "+0.002") and features for a learner (1st's latitude, longitude, month and year in LightGBM). Reported gains stayed under 0.01 per team. The host: "the overall impact of metadata (e.g., location and time) was only incremental and significantly lower than expected". Our reading: hard masks delete true birds wherever the archive is thin near a site, and the species list was already restricted to the Americas. Handing location to a learner as one feature among many was the safer pattern.

## 10. Every other writeup

Thirteen more posts sit below rank 11, plus two CLEF-only notes. Grouped by what they teach:

**Two-timescale and sequence models.**
**12th, Jan Schlüter** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot), [paper-139](https://ceur-ws.org/Vol-2936/paper-139.pdf)) submitted once. Random 30-second crops into a vanilla CNN, a small ResNet and pretrained [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) Cnn14 with a trainable log(1 + 10^a x) front end; SED head with log-mean-exp pooling; background labels at 1 or 0.6; bird-free noise, 5% pitch shift, magnitude warping, damped highs. Inference: 30-second windows (50% overlap, threshold 0.5) decide *which* species, 5-second windows with a low threshold (0.15, best 0.08) decide *when*. 18 of 27 models kept greedily: soundscape 0.773, public 0.7595 / private 0.6715, at 6 seconds per file on a GTX 1080 Ti. Geocoordinate lists, site ensembles and ResNet38 ("really poor") did not help.
**18th, Just do it, Iafoss part** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/just-do-it-part-of-the-18th-place-solution-iafoss-), [paper-141](https://ceur-ws.org/Vol-2936/paper-141.pdf)). n_fft 2,048 (1,024 was "very susceptible to the domain shift"); ResNeXt50 with self-attention over time ("0.01-0.02"); LSE pooling plus a negative-temperature LSE that forces some silence in every clip; soft-label focal loss; a three-step Train-Segment-Shift schedule using segmentation pseudo-labels. Rainforest Connection audio as noise beat soundscape noise (public / private 0.7598 / 0.6486 vs 0.7231 / 0.6401); the two-model ensemble reached 0.7736 / 0.6605.
**18th, Naoism part** ([topic 243671](https://www.kaggle.com/competitions/birdclef-2021/discussion/243671)). ResNeSt50d on 5-second chunks, hand-labelled nocall and human-voice ranges cut out, three-clip mixup, Cornell nocall and Rainforest noise; inference with power averaging, a 1.3x boost for classes seen in the recording and 2.5-second shifts. Best single model 0.7471 / 0.6206.

**Ensembles plus thresholds.**
**22nd, IN CV WE TRUST!!!!** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/in-cv-we-trust-22nd-place-solution)): three hop lengths (375, 512, 878), 5 to 10-second crops, EfficientNet-B0, RegNetX, DenseNet121 and raw-audio CNNs, rating-weighted BCE and focal loss, noise, masking, mixup and [multi-sample dropout](https://arxiv.org/abs/1905.09788), a weighted three-group ensemble with tuned thresholds; a second stage, fewer classes and 2020 checkpoints did not help. Teammate **jaideepvalani's outline** ([topic 243349](https://www.kaggle.com/competitions/birdclef-2021/discussion/243349)) adds secondary labels at 0.33 to 0.2 and post-processing that lifted ensembles "from mere 0.72 to hoping 0.78" public.
**66th, teyo** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/teyo-68-place-solution), title says 68th): log-mel plus deltas, rexnet_200 in a 5-model vote, modified mixup ("increase 0.02 in public LB"), and seven post-processing ideas that moved LB "0.65 -> 0.70". **87th, Omastar** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/omastar-87th-solution)): 65 models (13 types times 5 folds), labels 0.9 / 0.5 / 0.01, 6-second inference clips, one threshold of 0.2.

**Label weighting on a public baseline.**
**76th, CSB** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda)): kkiller's baseline with secondary labels at 0.5 (0.7 or 0.995 scored the same) and a soundscape-tuned threshold reached private 0.6109; noise, mixup and TTA did not help. A clean measurement that secondary labels alone earn a medal. **40th, Mocking Bird** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/mocking-bird-42-solution-with-code), title says 42nd): ResNet and ResNeSt variants on the same code, secondary labels at 0.3, an h3-cell and season filter ("0.01 improve").

**Front-end and post-processing craft.**
**39th, Titans** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/titans-learnings-from-the-competition-39th-place-s)): **delta stacking** (the spectrogram plus its first and second time differences as three channels), loudness-based cropping, NFNet-L0 and ResNeXt50; SED, transformers and longer mels did not help. **47th, fffrrt** ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/fffrrt-49-place-solution-meh-models-0-04-0-05-priv), title says 49th): PCEN (a per-band loudness normalisation) and mel front ends, EfficientNet-B2 and ReXNet200, and [post-processing](https://www.kaggle.com/fffrrt/location-and-time-postprocessing-birdclef-2021) with a number per piece (normalisation about 0.02, Great Horned Owl false-positive removal 0.015, distance 0.005 to 0.015, time 0.005): 0.63 / 0.68 with it against 0.59 / 0.62 without, as printed.

**CLEF-only notes and posts without technique.** Das and Aggarwal ([paper-132](https://ceur-ws.org/Vol-2936/paper-132.pdf)) paired a bird-present classifier with a multiclass one on spectrograms and raw waveforms and tried source separation first; private 0.6179. Sampathkumar and Kowerko ([paper-138](https://ceur-ws.org/Vol-2936/paper-138.pdf)) cut noise from bird-free soundscape parts and trained on six location subsets; their two reported scores disagree, so we quote neither. The [host recap](https://www.kaggle.com/competitions/birdclef-2021/discussion/243557) gives 1,004 people, 9,307 submissions and 70 countries; [vladimirsydor's question](https://www.kaggle.com/competitions/birdclef-2021/discussion/243294) about a site-based split has no answer in the opening post.

The technique matrix puts the top ten side by side. Count the rows: no technique is universal except one.

![Technique matrix: eleven techniques by ranks 1 to 10 as filled, empty or unknown cells, with N of 10 per row; only context beyond 5 seconds at inference is 10 of 10](/imgs/blogs/kaggle-birdclef-2021-solutions-15.webp)

Filled means the writeup states the technique; empty means the writeup describes that part of the pipeline without it; a question mark means the writeup does not cover that part (BORB's post is post-processing only). Site or time metadata appears in 8 of 10, mixup and secondary labels in 7 of 10, SED heads in 6 of 10, a separate nocall model and a learned second stage in only 2 of 10. **Context beyond 5 seconds at inference: 10 of 10.**

## 11. What did not work

| Idea | Who reported it failing | Counterpoint |
|---|---|---|
| Hard-gating empty windows with a detector | 1st | soft label weighting worked |
| TTA | 2nd, 76th, 12th (waveform scaling) | 18th's 2.5 s shifts helped |
| Pseudo-labelling | 2nd, 47th | 4th: +0.01 on single models |
| Soft secondary labels at 0.5 | 4th | 5th (0.3) and 76th (0.5) fine |
| Learned meta-models | 9th | 1st and 10th made them work |
| Hand-labelling rare birds | 9th, 47th | 18th's nocall ranges helped |
| Per-site models | 12th, 66th, 8th | 10th's site models lifted CV |
| Bigger backbones | 10th, 9th, 40th, 87th | |
| Noise from training soundscapes | 18th | Rainforest audio worked |
| Vision transformers at image size | 11th (384 x 384), 39th | 11th's time-slice DeiT worked |

What failed most were model-side ambitions; what worked was matching the test: context, thresholds, noise and the shape of silence.

## 12. Lessons that transfer

1. **Measure the empty class first.** First place's day-one all-`nocall` submission set up every later decision.
2. **Fix weak labels softly.** Detector-weighted labels (1st) or long crops with pooling that finds the bird (2nd, 3rd) beat hard gates.
3. **Score short, decide long.** All ten of the top ten used more than 5 seconds at inference; 4th measured "about 0.03" from it.
4. **Make thresholds survive change.** Percentile (2nd), one global threshold (1st), double thresholds (3rd, 4th, 8th). 2nd's bootstrap standard deviation of 0.0365 is why.
5. **Give metadata to a learner, not a mask.** Masks bought under 0.01.
6. **A public board on 35% of 80 files is a rumour.** The winner was 17th public.

**If you enter a competition like this:** submit the all-empty baseline first; bootstrap your test-like validation to see its noise; train on longer windows than you score; add real bird-free background before new architectures; fix the threshold method before the ensemble; spend the last week on context-aware post-processing.

The same-wave posts on Cornell Birdcall Identification and BirdCLEF 2022 continue this story. For the pre-deep-learning baseline see [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions); for mixup and noisy labels on everyday sounds, [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) and [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions).

## References

### Competition

- [BirdCLEF 2021: Birdcall Identification, competition overview](https://www.kaggle.com/competitions/birdclef-2021)
- [Data page](https://www.kaggle.com/competitions/birdclef-2021/data)
- [Evaluation page](https://www.kaggle.com/competitions/birdclef-2021/overview/evaluation)
- [Code requirements](https://www.kaggle.com/competitions/birdclef-2021/overview/code-requirements)
- [Host recap: leaderboard finalized (topic 243557)](https://www.kaggle.com/competitions/birdclef-2021/discussion/243557)
- [Question on the public/private split (topic 243294)](https://www.kaggle.com/competitions/birdclef-2021/discussion/243294)
- [Kahl et al., "Overview of BirdCLEF 2021: Bird call identification in soundscape recordings" (CEUR-WS Vol-2936, paper-123)](https://ceur-ws.org/Vol-2936/paper-123.pdf)
- [Exploring the Data notebook (Stefan Kahl)](https://www.kaggle.com/stefankahl/birdclef2021-exploring-the-data)

### Writeups by rank

- 1st, Dr.北村の愉快な仲間たち: [quick solution](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), [detailed solution (topic 243927)](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927)
- 2nd, new baseline: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution)
- 3rd, Shiro: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission)
- 4th, Third time's the charm.: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution)
- 5th, Kramarenko Vladislav: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution)
- 6th, Ray: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution)
- 7th, BORB: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or)
- 8th, KDL: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup)
- 9th, tezdhar: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution)
- 10th, Ed and Satoru: no Kaggle writeup; [CLEF paper-131](https://ceur-ws.org/Vol-2936/paper-131.pdf)
- 11th, CPMP: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code)
- 12th, Jan Schlüter: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot)
- 18th, Just do it: [Iafoss part](https://www.kaggle.com/competitions/birdclef-2021/writeups/just-do-it-part-of-the-18th-place-solution-iafoss-), [Naoism part (topic 243671)](https://www.kaggle.com/competitions/birdclef-2021/discussion/243671)
- 22nd, IN CV WE TRUST!!!!: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/in-cv-we-trust-22nd-place-solution), [jaideepvalani outline (topic 243349)](https://www.kaggle.com/competitions/birdclef-2021/discussion/243349)
- 39th, Titans: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/titans-learnings-from-the-competition-39th-place-s)
- 40th, Mocking Bird: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/mocking-bird-42-solution-with-code)
- 47th, fffrrt: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/fffrrt-49-place-solution-meh-models-0-04-0-05-priv)
- 66th, teyo: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/teyo-68-place-solution)
- 76th, CSB: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda)
- 87th, Omastar: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/omastar-87th-solution)

### Code

- [1st place code (namakemono/kaggle-birdclef-2021)](https://github.com/namakemono/kaggle-birdclef-2021)
- [2nd place code (ChristofHenkel/kaggle-birdclef2021-2nd-place)](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place)
- [4th place code (tattaka/birdclef-2021)](https://github.com/tattaka/birdclef-2021)
- [5th place: vlomme's Cornell Birdcall code](https://github.com/vlomme/Birdcall-Identification-competition)
- [7th place rule source: triplex's Cornell 17th-place inference](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/master/inference.py)
- [8th place: infer-between-chunk notebook](https://www.kaggle.com/hidehisaarai1213/birdclef2021-infer-between-chunk)
- [hidehisaarai1213's SED training starter](https://www.kaggle.com/hidehisaarai1213/pytorch-training-birdclef2021-starter)
- [10th place code (kumar-shubham-ml/kaggle-birdclef-2021)](https://github.com/kumar-shubham-ml/kaggle-birdclef-2021)
- [11th place STFT Transformer (jfpuget/STFT_Transformer)](https://github.com/jfpuget/STFT_Transformer)
- [PANNs (qiuqiangkong/audioset_tagging_cnn)](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [47th place location and time post-processing notebook](https://www.kaggle.com/fffrrt/location-and-time-postprocessing-birdclef-2021)
- [timm (pytorch-image-models)](https://github.com/rwightman/pytorch-image-models)

### Papers and other sources

- [Murakami, Tanaka, Nishimori, "Birdcall Identification Using CNN and Gradient Boosting Decision Trees with Weak and Noisy Supervision" (paper-136)](https://ceur-ws.org/Vol-2936/paper-136.pdf)
- [Henkel, Pfeiffer, Singer, "Recognizing bird species in diverse soundscapes under weak supervision" (paper-134)](https://ceur-ws.org/Vol-2936/paper-134.pdf)
- [Conde et al., "Weakly-Supervised Classification and Detection of Bird Sounds in the Wild. A BirdCLEF 2021 Solution" (paper-131)](https://ceur-ws.org/Vol-2936/paper-131.pdf)
- [Puget, "STFT Transformers for Bird Song Recognition" (paper-137)](https://ceur-ws.org/Vol-2936/paper-137.pdf)
- [Schlüter, "Learning to Monitor Birdcalls From Weakly-Labeled Focused Recordings" (paper-139)](https://ceur-ws.org/Vol-2936/paper-139.pdf)
- [Shugaev et al., "BirdCLEF 2021: building a birdcall segmentation model based on weak labels" (paper-141)](https://ceur-ws.org/Vol-2936/paper-141.pdf)
- [Das, Aggarwal, "Bird-Species Audio Identification, Ensembling 1D + 2D Signals" (paper-132)](https://ceur-ws.org/Vol-2936/paper-132.pdf)
- [Sampathkumar, Kowerko, "TUC Media Computing at BirdCLEF 2021" (paper-138)](https://ceur-ws.org/Vol-2936/paper-138.pdf)
- [freefield1010 dataset](https://academictorrents.com/details/d247b92fa7b606e0914367c0839365499dd20121)
- [DCASE 2018 bird audio detection task (freefield1010, warblrb10k, BirdVox)](http://dcase.community/challenge2018/task-bird-audio-detection)
- [Multi-sample dropout (arXiv 1905.09788)](https://arxiv.org/abs/1905.09788)
