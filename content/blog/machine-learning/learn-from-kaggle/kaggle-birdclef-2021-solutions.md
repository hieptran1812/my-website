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
readTime: 51
---

> **TL;DR.** [BirdCLEF 2021](https://www.kaggle.com/competitions/birdclef-2021) (April 1 to June 1, 2021, 816 teams, USD 5,000) gave out more than 60,000 short recordings of 397 bird species, each a clean clip of one bird close to the microphone, and asked for every 5-second window of 80 ten-minute **soundscapes** which species called, or `nocall`. More than half of those windows are empty. **Dr.北村の愉快な仲間たち won (private 0.6932)** from 17th on the public board with three stages: a "bird or no bird" detector, a bird classifier whose labels that detector softened, and a LightGBM model that turned audio into a table of candidates, neighbouring windows, site and date. The top ten finished within 0.0194. **The lesson:** silence, thresholds and context decided the board as much as the network did, and every top-ten team looked beyond the 5 seconds it was scored on.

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

The host's [data exploration notebook](https://www.kaggle.com/stefankahl/birdclef2021-exploring-the-data) is a good first look at the recordings.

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

**24 writeups found, all covered:** 19 linked from the leaderboard plus 5 extra forum posts (two of them, the host recap and a split question, carry no technique). Rank 10 has no Kaggle writeup, so its section uses the team's CLEF note, and 11th place (CPMP) also gets a full section so ten Kaggle writeups get the full treatment. The winner's public score is 0.7736 on the leaderboard; its paper prints 0.7620 for the winning submission, which was a different selection from the team's best public one.

## 5. The winning solution: Dr.北村の愉快な仲間たち

Naoki Murakami, Hajime Tanaka and Masataka Nishimori, all on Colab Pro, wrote a [quick writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), a [detailed writeup](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927) and [paper-136](https://ceur-ws.org/Vol-2936/paper-136.pdf); [code on GitHub](https://github.com/namakemono/kaggle-birdclef-2021).

### The intuition: "is anyone singing?" differs from "who is singing?"

A receptionist only checks whether anyone is in the waiting room; a specialist diagnoses. You would not train the specialist on photos of empty chairs. The team: "we speculated that the difference between birdcalls by bird species and the difference between birds singing and nocall might be qualitatively different". So: a receptionist (nocall detector), a specialist (bird classifier), and a manager who reads both plus the map and calendar (LightGBM).

### Stage 1: a detector that hears only "bird or no bird"

The soundscapes held too little empty audio, so the detector trained on [**freefield1010**](https://academictorrents.com/details/d247b92fa7b606e0914367c0839365499dd20121), public 10-second field clips from the [DCASE bird audio detection task](http://dcase.community/challenge2018/task-bird-audio-detection) tagged bird or no bird (5,755 no-bird, 1,935 bird, first 7 seconds of each): a ResNeXt50 on mel spectrograms with flips, normalisation and JPEG compression, Adam with cosine warm restarts, five-fold accuracy 0.89857 (paper).

The obvious use, deleting empty windows and classifying the rest, "did not work". The use that worked was at **training time**: fix the labels.

![One training file cut into four 7-second segments: the detector's call probability (0.95, 0.10, 0.55, 0.90, illustrative) becomes each segment's training target, while the hard-gate alternative is struck through](/imgs/blogs/kaggle-birdclef-2021-solutions-5.webp)

Each 7-second segment's target is its file label times the detector's call probability, so a hiss segment gets about 0.1 instead of a confident 1. Secondary labels get 0.6 times that probability, and smoothing keeps targets between 0.0025 and 0.995. Rather than guess where the bird is, ask a cheap model how likely each piece is to hold any bird.

### Stage 2: ten ResNeSt50 bird classifiers

The specialist is a ResNeSt50 multilabel classifier (the overview paper says ResNet50, contradicting the team's own paper; we follow the team). Front end: 32 kHz, 128 mels from 0 to 16,000 Hz, FFT window 3,200, hop 800, 7-second segments as 128 x 281 images precomputed to disk. Mixup with alpha 0.5 or 5.0, batch 100, Adam with cosine annealing. Some variants added freefield1010 and BirdCLEF 2020 segments with all-zero targets, teaching what nothing sounds like; some split folds by recordist so one person's microphone never sits on both sides. Checkpoints were picked by row F1 on `train_soundscapes`: singles 0.737 to 0.757, the ten-model average 0.788 (paper).

### Stage 3: turn the audio into a table

The winning move. Each window keeps its **top 5 candidate species**; each candidate becomes a table row, and LightGBM (a gradient-boosted tree library) decides whether that bird really calls there. In the team's words: "we created another table competition by ourselves".

![A probability lane for one candidate species across 13 windows, with the six windows on each side bracketed, unrolled into one LightGBM feature row with neighbour probabilities, file statistics, site and date](/imgs/blogs/kaggle-birdclef-2021-solutions-6.webp)

One window is thin evidence. A bird singing at 25 seconds probably sings at 20 and 30, and a species never recorded near the site is unlikely. Trees are good at mixing such features: year, month, sum, mean and max of the species' probability over the file, the previous and next one to six window probabilities, rank, latitude, longitude, bird id, seconds, appearance counts in the file and at the site. Training rows came from a CNN's predictions on the short audio (the paper's account; the published code shows one model predicting files that include its own training folds, so these are not clearly out-of-fold). A candidate is positive if in the primary or secondary labels, zeroed when the detector heard no bird). One global threshold was found by **ternary search** (repeatedly discarding a third of the interval around a single peak) on `train_soundscapes`.

### Stage 3 in code

The repository has no licence, so what follows is my pseudocode of [third_stage.ipynb](https://github.com/namakemono/kaggle-birdclef-2021/blob/026c4eb/share_solution/working/third_stage.ipynb), not a copy of it. It builds the candidate table and then adds the neighbour columns.

```python
# pseudocode, paraphrased from the winner's third_stage.ipynb
cand = argsort_descending(probs)[:, :5]          # top 5 species per segment
rows, cols = every (segment, candidate) pair
for d in -6 .. +6, d != 0:                        # 6 segments each way
    value = probs shifted by d segments, read at (rows, cols)
    value[file of shifted segment != file of this row] = NaN
    table["prev" or "next" + abs(d)] = value
table.target = candidate is in the segment's label set   # "nocall" set if call_prob < 0.5
```

Line by line. The top-5 cut turns a 397-way problem into a binary one with five rows per segment, so the trees learn one rule, "is this candidate real", that is shared across all species. The shift loop is what gives the trees time context. The NaN for a neighbour that belongs to another file matters: LightGBM routes missing values down a learned branch, and a team member confirmed in the thread that "LightGBM can accept NaN as input", which is how a short clip with no sixth neighbour still works. The target uses the detector: a segment with call probability under 0.5 has the label set `nocall`, so every bird candidate in it becomes a negative.

The feature list has 27 entries: year, month, sum, mean and max of the probability, `prev6_prob` to `next6_prob`, rank among the five candidates, latitude, longitude, bird id, seconds, two appearance counts, one appearance ratio and `prob_diff`. The notebook's comments also record features they removed, each with a number attached: `prob_avg`, `prob_avg_in_same_audio`, `prob_max_in_same_audio`, `prob_var_in_same_audio`, a z-score within the file and others. The sign convention of those numbers is not documented, so I do not rank features by them; the useful fact is that file-level statistics were tried in bulk and mostly pruned.

The model itself is close to default: binary log loss, 200 rounds with early stopping after 20, five folds grouped by file and stratified, predictions averaged. Each fold trains on 224,740 rows, 49,732 of them positive (22%), and stops near round 75 to 77. One filter appears in the code and in neither writeup nor paper: the table is built only from short recordings within 15 degrees of the four test sites, which cuts 76,854 segments to 56,188. That is a geographic prior applied to the training data of the stacker, where it cannot delete a true bird at test time.

### Stage 4: nocall injection

If a window probably is empty, add `nocall` even when a bird is predicted: the toy's 0 becomes 0.67.

![Nocall injection on two rows: an empty row rises from 0.00 to 0.67 and a bird row falls from 1.00 to 0.67, with the trade drawn to scale and the CV moving from 0.833286 to 0.837063](/imgs/blogs/kaggle-birdclef-2021-solutions-7.webp)

CV went from 0.833286 to 0.837063 (paper), a 0.0038 gain in a competition where 2nd and 3rd were 0.0002 apart. The submission used "only 15 minutes out of the 3-hour time limit".

### The score ladder, from the saved notebook outputs

The writeups give a delta for the last step only. The saved outputs of the stage 3 notebook give the whole ladder on the 20 `train_soundscapes`:

| Setup | Threshold | Row F1 | Step |
|---|---|---|---|
| 10-model average, one threshold | 0.0600 | 0.7876 | |
| plus LightGBM | 0.1004 | 0.8333 | +0.0457 |
| plus nocall injection | nocall 0.1694 | 0.8371 | +0.0038 |

![Chart of the winner's train soundscape score: ten CNN average 0.788, plus LightGBM 0.833, plus nocall injection 0.837, with single models between 0.737 and 0.757](/imgs/blogs/kaggle-birdclef-2021-solutions-16.webp)

The LightGBM stage is 92% of everything gained after the CNN ensemble (0.0457 of 0.0495). That makes it the winner's real edge, far ahead of injection. The notebook also prints candidate-level precision 0.7389 and recall 0.8517, and a positive rate of 0.0881 predicted against 0.0764 true, so the stacker leans slightly toward predicting birds.

Read the ladder with one caution. The same 20 files chose the CNN epochs, stopped LightGBM early and fitted both thresholds, so 0.8371 is a tuned score, not an estimate of unseen performance. The team's final private score was 0.6932.

For the CNN stage, the paper's model table lists ten ResNeSt50s:

| Model | mixup alpha | extra data | detector labels, author folds | epochs | F1 |
|---|---|---|---|---|---|
| M1 | 0.5 | none | no | 27 | 0.741 |
| M2 | 5.0 | none | no | 13 | 0.750 |
| M3 to M7 | 5.0 | none | yes | 20 to 34 | 0.737 to 0.755 |
| M8 to M10 | 5.0 | BirdCLEF 2020, ff1010 | yes | 27 to 84 | 0.751 to 0.757 |

Several factors change together, so this is not a controlled ablation. It is still informative: the models with and without detector labels overlap completely in single-model F1, so the paper's evidence does not show that label weighting raised a single CNN's score. The writeup's "this worked well" is the only direct claim. The ensemble jump, from a best single of 0.757 to an average of 0.788, is measured.

### The training table is not the test table

The code shows a mismatch the writeups never mention. The CNN and the LightGBM training rows use **7-second** segments of short clips, with `seconds` set to the segment start. Soundscape inference uses **5-second** windows, with `seconds` set to the segment end. So `prev6_prob` reaches 42 seconds back in training and 30 seconds back at test.

![Two timelines: training rows from 7-second segments where six previous steps reach 42 seconds, and test rows from 5-second windows where six steps reach 30 seconds](/imgs/blogs/kaggle-birdclef-2021-solutions-17.webp)

The stacker also learned from one model's probabilities (an M4 file) and was then fed the mean of ten, which is smoother. Both are limitations the team half-acknowledges (the paper lists the one-versus-ten difference). It worked anyway, probably because trees split on coarse levels and the neighbour columns carry much the same meaning at either spacing. I would not copy it: build the training table with the same window length and the same ensemble you will serve.

One more trap for anyone who clones the repository: from reading it (not running it), the published stage 3 notebook assigns `best_th` only when the labelled soundscapes are present, so its real submission path would raise a `NameError`. The saved run is the fallback path. Treat the repository as documentation of the method, not as the exact submitted file.

### Configs and compute

- **Front end:** 32 kHz, 128 mels, 0 to 16,000 Hz, `n_fft` 3200, hop 800, 7 s gives 128 x 281.
- **Detector:** 10 epochs, batch 32, Adam at `1e-4`, cosine warm restarts, horizontal and vertical flips, JPEG and WebP compression; about 90 s per epoch on a P100.
- **CNN:** Adam at `8e-4`, cosine to `1e-5`, BCE, secondary weight 0.6 (a notebook comment reads "0.6 > 0.8 > 0.3"), targets clipped to 0.0025 to 0.995; 6 to 7 minutes per epoch, "2-5 hours per model". A ResNeSt26 was faster and scored better but did not make the submission for lack of time.
- **Hardware:** mostly Colab Pro (P100, sometimes V100), Kaggle notebooks and one RTX 2080 Ti. Inference took about 15 minutes of the 3 hours, with 39 team submissions in total.

In the team's [Qiita retrospective](https://qiita.com/kami634/items/36fb395c21fb6f5919b9), [slides](https://speakerdeck.com/startjapan/birdclef2021matome) and a [member's blog post](https://zenn.dev/dena/articles/f2c90e00ffbc26), the process was about three weeks on one shared pipeline, after the same group's earlier Shopee competition. The thread also records the worry they had before the private reveal: the public score was weak and they feared they had overfitted the soundscapes, then it "was top in private LB".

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

### A toy of the winning idea

The script below is illustrative: hand-picked probabilities for one species over eight windows, and a hand-written score standing in for LightGBM.

```python
# Illustrative toy of the winner's stage 3 and 4, not the team's code.
# One species, one file of 8 windows. p = CNN probability per window.
p     = [0.02, 0.35, 0.81, 0.30, 0.05, 0.03, 0.28, 0.04]
truth = [0,    1,    1,    1,    0,    0,    0,    0   ]

def row(i, reach=1):
    """One table row: this window, its neighbours, and file statistics."""
    nb = [p[j] if 0 <= j < len(p) else float("nan")
          for j in range(i - reach, i + reach + 1)]
    return nb + [max(p), sum(p) / len(p)]

# Stand-in for LightGBM: a hand-written score over the row.
def stacker(r):
    prev, now, nxt, fmax, _ = r
    near = max(x for x in (prev, nxt) if x == x)   # x == x skips NaN
    return 0.5 * now + 0.3 * near + 0.2 * fmax

def hits(scores, th):
    pred = [int(s > th) for s in scores]
    tp = sum(a and b for a, b in zip(pred, truth))
    fp = sum(b and not a for a, b in zip(truth, pred))
    return tp, fp, sum(truth) - tp

s = [stacker(row(i)) for i in range(len(p))]
print("raw CNN, th=0.32   (tp, fp, fn):", hits(p, 0.32))
print("raw CNN, th=0.25   (tp, fp, fn):", hits(p, 0.25))
print("stacked scores     :", [round(x, 2) for x in s])
print("stacked, th=0.40   (tp, fp, fn):", hits(s, 0.40))
```

```console
raw CNN, th=0.32   (tp, fp, fn): (2, 0, 1)
raw CNN, th=0.25   (tp, fp, fn): (3, 1, 0)
stacked scores     : [0.28, 0.58, 0.67, 0.56, 0.28, 0.26, 0.31, 0.27]
stacked, th=0.40   (tp, fp, fn): (3, 0, 0)
```

No single threshold on the raw CNN gets all three calls without a false one: the lone 0.28 blip in window seven sits level with the faint real calls at 0.35 and 0.30. The row with neighbours separates them, because the real faint calls stand next to a loud one and the blip does not. That is the winner's mechanism in eight numbers.

### Assessment: why this beat second place

- **What carried the gain:** the stacker (+0.0457 on the tuned soundscapes), then ensembling the CNNs, then injection. The detector's effect on training labels is not isolated by any published number.
- **Why it fits this competition:** the metric is per row, but birds persist across rows and places, and the CNN sees one window at a time. The table stage is the cheapest way to give the decision that context.
- **Fragility:** high. Two thresholds and an early-stopping point fitted on 20 files, a private margin of 0.0039 over second, and a 17th-place public rank. A rerun on a different 65% could easily reorder the top three.
- **Transfer:** high for the pattern. A small learner over candidate scores, neighbours and metadata is standard in ranking and detection systems, and it costs minutes, not GPU-days.
- **Against the alternative:** ninth place tried LightGBM on the same kind of features and found a hand rule better. The visible difference is training data: the winner had 224,740 rows from short audio, while a meta-model fitted on 20 soundscapes has only a few thousand rows that share files.

## 6. Second place: new baseline

Christof Henkel, Pascal Pfeiffer and Philipp Singer: [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution), [paper-134](https://ceur-ws.org/Vol-2936/paper-134.pdf), [code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place).

### The idea: train long, predict short

Against weak labels they took **random 30-second crops**, because "30 seconds was beneficial as we do not know where the labels are". To keep test-time input shape, the 30 seconds are cut into six 5-second tiles, run through the same CNN as a batch, glued back along time, then pooled.

![A 30-second crop cut into six 5-second tiles, run through one CNN as a batch, the feature maps joined into one 30-second map, then GeM pooling and a linear layer over 397 species](/imgs/blogs/kaggle-birdclef-2021-solutions-8.webp)

The CNN only ever sees 5-second tiles, as at test time, while the label applies to 30 seconds, where the bird almost surely is. Pooling is GeM (a learnable blend between average and max), then one linear layer.

### The mechanism

- **Backbones** (ImageNet-pretrained, timm): resnet34, tf_efficientnetv2_s_in21k, tf_efficientnetv2_m_in21k, eca_nfnet_l0; best single eca_nfnet_l0 at public 0.7892 / private 0.6846.
- **Front end**: torchaudio mels on GPU. The released configs use either window 1,024, hop 320, 50 to 14,000 Hz with 64 or 128 mels and no top_db, or window 2,048, hop 512, 16 to 16,386 Hz with 256 mels and top_db 80. The paper's S1 and S2 definitions cross these two over, so follow the code.
- **Labels**: union of primary and secondary, loss weighted by rating over max rating, one-sided smoothing adding 0.01 to 0.025 to negatives.
- **Augmentation**: mixup between recordings and *within* a recording across the six tiles; bird-free background from freefield1010, three empty validation files and earlier years.
- **Binary bird model**: 15 averaged SED-style models (the inference notebook actually loads 16 checkpoints) (seresnext26t_32x4d, tf_efficientnet_b0_ns) on freefield1010, warblrb10k and BirdVox-DCASE-20k, applied as $p_{bird} \times (1 + 0.8\,p_{binary})$: busy windows boost every bird.
- **Ensemble**: 9 configurations times 6 seeds (54 bird models). Seeds are averaged, then the nine configurations are weighted [0.8, 1, 1, 1, 1, 1, 1, 1, 1]. About 1 hour of 3 (the public inference run took 1,131 s).

### Percentile thresholds

"choosing hard thresholds can be problematic when you introduce new blends to your solution": averaging models shrinks or stretches probabilities, so a 0.5 tuned for one blend is wrong for the next. They thresholded **ranks** instead: flatten every (window, species) score and keep only the top slice.

![Two sorted-score curves: a fixed 0.5 cut keeps very different counts from blend A and blend B, while a top-0.19% cut keeps the same count from both; facts box with the 0.9987, 0.9980 and 0.9981 settings](/imgs/blogs/kaggle-birdclef-2021-solutions-9.webp)

Read as a quantile, 0.9981 keeps the top 0.19% of scores, about 0.75 species per window across 397 species (our arithmetic). The optimum was 0.9987 on CV and about 0.9980 on public; of 0.9981 and a 0.9973 "gamble", "The better sub was clearly 0.9981", and a slightly higher percentile might have meant "a potential first place".

### Validation they could trust

Full-soundscape CV ran "close to 0.84" because three files held no birds. Dropping them gave CV-3 (about 0.81), which they **bootstrapped**: 10 subsets of 80%, each resampled 50 times at 65% (the private share), 500 in all. Mean 0.800, standard deviation 0.0365, range 0.706 to 0.906 (paper). That spread exceeds the whole top-ten gap: the clearest statement in any writeup of how much luck sat in this board. Final: CV 0.8000, public 0.7998, private 0.6893.

### The fold-and-unfold in code

The team released [MIT-licensed training code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place). This is the heart of [ps_model_11.py](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place/blob/main/models/ps_model_11.py#L88-L116) (copyright Henkel, Singer, Pfeiffer):

```python
weight2 = torch.repeat_interleave(weight, self.factor, dim=0)
for i in range(0, x.shape[0], self.factor):
    x[i : i + self.factor], _, _ = self.mixup(
        x[i : i + self.factor],
        y2[i : i + self.factor],
        weight2[i : i + self.factor],
    )

b, c, t, f = x.shape
x = x.permute(0, 2, 1, 3)
x = x.reshape(b // self.factor, self.factor * t, c, f)

if np.random.random() <= self.cfg.mixup:
    x, y, weight = self.mixup(x, y, weight)
if np.random.random() <= self.cfg.mixup2:
    x, y, weight = self.mixup(x, y, weight)

x = x.reshape(b, t, c, f)
x = x.permute(0, 2, 1, 3)

x = self.backbone(x)
```

`factor` is 30 s divided by 5 s, so 6, and the batch arrives with each clip's six tiles stacked along the batch axis. The first loop mixes tiles **within one recording**, and throws away the returned labels: all six tiles share the clip's label, so blending them changes what the audio sounds like without changing the truth, and it moves a call from a loud tile into a quiet one. The reshape then lays the six tiles back end to end so the next two mixups blend **whole 30-second clips** with each other. The last two lines cut them into tiles again for the backbone. After the backbone the same permute and reshape rebuild one 30-second feature map for pooling.

### The released ablation table

Table 1 of [paper-134](https://ceur-ws.org/Vol-2936/paper-134.pdf) is the most useful table anyone published in this competition. Each row averages six seeds and uses the same post-processing:

| Model | Backbone | Background noise | Label smoothing | CV-3 | Public | Private |
|---|---|---|---|---|---|---|
| ps-6-v2 | resnet34 | no | 0 | 0.7387 | 0.7649 | 0.6592 |
| ps-12-v8 | resnet34 | yes | 0 | 0.7698 | 0.7665 | 0.6832 |
| ps-12-v13 | effnetv2-m | yes | 0 | 0.7716 | 0.7610 | 0.6719 |
| ps-12-v21 | eca_nfnet_l0 | yes | 0 | 0.7803 | 0.7892 | 0.6846 |
| ps-12-v11 | effnetv2-s | yes | 0 | 0.7807 | 0.7848 | 0.6751 |
| ps-12-v30 | effnetv2-s | yes | 0.025 | 0.7861 | 0.7841 | 0.6667 |
| ch-12-v25a | effnetv2-s | yes | 0.010 | 0.7901 | 0.7917 | 0.6785 |
| ps-12-v32 | effnetv2-s | yes | 0.010 | 0.7855 | 0.7838 | 0.6656 |
| ch-12-v25g | effnetv2-s | yes | 0.010 | 0.7975 | 0.7869 | 0.6845 |
| Ensemble | | | | 0.8000 | 0.7998 | 0.6893 |

![Dot chart of the second place team's nine models and ensemble on CV, public and private, showing background noise lifting private by 0.024](/imgs/blogs/kaggle-birdclef-2021-solutions-18.webp)

- **Background noise is the big lever.** The first two rows share backbone and front end: CV rises 0.0311 and private 0.0240 (public only 0.0016). They also differ in epochs (20 against 30), so it is not perfectly clean, but nothing else in the table comes close.
- **Bigger is not better.** A 34-layer ResNet with noise scores 0.6832 private, above every EfficientNetV2-S row except one (0.6845) and well above V2-M at 0.6719.
- **CV does not rank private.** The best CV model (0.7975) and the best private model (0.6846, CV 0.7803) are different, and the eight noise-trained rows span only 0.6656 to 0.6846. That is inside the bootstrap noise.
- **The ensemble adds 0.0047** over the best single on private, at six seeds times nine configurations.

The team also wrote in the thread that weighting each recording's loss by its rating was probably their strongest training-side boost, worth about 0.01 to 0.03 on single models and less on the ensemble, and that label smoothing of 0.01 helped when applied to negatives only. No table isolates either.

### What the inference notebook does after the network

The [public inference notebook](https://www.kaggle.com/code/ilu000/2nd-place-birdclef2021-inference) shows a longer chain than "percentile threshold":

1. Smooth each class over plus and minus 3 windows with weights 7, 2, 2, 1, 1, 0.5, 0.5 (centre first, then pairs), then add 0.65 times that class's mean over the file.
2. Average seeds and configurations, then multiply by $1 + 0.8\,p_{binary}$.
3. Take `np.quantile(all_scores, 0.9981)` as the threshold (it came out as 0.4497 on the public run).
4. Effectively remove species with no training recording within 350 km in months plus or minus 3.
5. If no class exceeds 1.10 times the threshold, **append `nocall`** to whatever birds were predicted.

Step 5 is a form of nocall injection: a barely confident row hedges with both answers, which the metric rewards. So both of the top two teams did it, one with a searched threshold and one with a fixed multiplier. It is in neither the writeup nor the paper.

**Assessment.** The transferable parts are the rank-based threshold, the bird-free background and the bootstrap. The percentile rule assumes the test set has the call density it was tuned for, so it would break on a quiet site or a dawn chorus; a team member's remark that a slightly higher percentile might have won shows how sharp that dial is. Against first place, this system spends its complexity on a larger, cleaner CNN ensemble and hand-set smoothing where the winner learned the smoothing with trees.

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

The ensemble figure in the writeup counts 18 checkpoints: EfficientNet-B2 four times, B3 once, B4 three, B5 four, B6 two, B7 three and one SeResNet50, averaged within each family and then across, separately for the clip output and the time-step output. Compute was a GTX 1080 Ti plus Colab. No code, notebook or working note was found, and the one comment asking for code has no reply.

**Assessment.** The idea that carries over is that a label should be attached at the granularity it is true at: train on 20 seconds, let attention decide which 5 matter. The second threshold is a cheap way to use the clip head as a veto. The weak part is evidence: no experiment compares 20-second against 5-second training, the loss is described as "cross entropy" for a multi-label target, and t1 and t2 are unpublished, so the result cannot be reproduced from the text. Still, third place without any nocall model or metadata is the best argument that context alone goes a long way.

No CV deltas, so this log is reasoning without numbers. **Versus the top two:** no nocall model at all; silence is whatever two views fail to agree on.

## 8. Ranks 4 to 11, grouped by approach

Three families: SED with long context (4, 5, 6, 8), ensembles with rule-based or learned post-processing (7, 9, 10) and a transformer outlier (11). The figure lines up how far beyond the scored window four teams listened.

![One 60-second axis with the scored 25 to 30 second window marked, and lanes showing the 30-second centred window of rank 4, the 40-second overlapping chunks of rank 8, the 30-second species-set windows of rank 12 and the 30-second clips of rank 6](/imgs/blogs/kaggle-birdclef-2021-solutions-11.webp)

### 4th: Third time's the charm.

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution), [code](https://github.com/tattaka/birdclef-2021). SED after [hidehisaarai1213's starter](https://www.kaggle.com/hidehisaarai1213/pytorch-training-birdclef2021-starter), "various backbones"; mels at 32 kHz, 128 bands, n_fft 2,048, hop 512, top_db 80; 10 to 30-second crops. Loss: clip BCE plus 0.5 times BCE on the max frame logit, which pushes localisation; attention fine-tuned 10 more epochs on 30-second segments. Waveform Gaussian, uniform and pink noise, mel mixup (probability 0.2 to 0.5, alpha 0.8), 40 to 50 epochs. Their own numbers: **pseudo-label relabelling** (re-predict each file, crop frame predictions to the training window; only files without secondary labels) "about 0.01" on single models; **global-information inference** (predict 30 seconds with the target centred, crop back) "about 0.03"; **double threshold** (30-second clip > 0.05 and 5-second > 0.025, tuned by dual annealing) "0.03"; site and month masks "less than 0.01" (the writeup says 450 meters; the released mask code keeps sites within 450 **kilometers**). Up to 62 models, best private 47. Masking probes (by bird 0.71 to 0.64, by site 0.71 to 0.58) revealed which sites public covered.

tattaka released [MIT-licensed code](https://github.com/tattaka/birdclef-2021) and an [inference notebook](https://www.kaggle.com/tattaka/birdclef2021-submissions-pp-ave). The context trick is a few lines of [main.py](https://github.com/tattaka/birdclef-2021/blob/7fed193/src/stage1/main.py#L986-L999) (copyright 2021 tattaka):

```python
feat_time = feat.size(-1)
start = (
    feat_time / 2 - feat_time * (self.infer_period / self.train_period) / 2
)
end = start + feat_time * (self.infer_period / self.train_period)
start = int(start)
end = int(end)
feat = feat[:, :, start:end]
att = torch.softmax(time_att[:, :, start:end], dim=-1)
clipwise_pred = torch.sum(
    torch.sigmoid(self.fix_scale(feat)) * att,
    dim=-1,
)
```

The backbone has already seen 30 seconds. The code slices the feature map to the central 5/30 of its length and, the important line, recomputes the softmax over only that slice, so attention weights sum to one inside the scored window. The full-window output is kept too, and a bird is reported only if the central 5-second mean is at least 0.025 **and** the 30-second mean at least 0.05. Classes with fewer than 11 training recordings across the four sites get both thresholds multiplied by 4.

![A 30 second spectrogram where the network sees all of it, attention pooling is redone on the central 5 seconds, and a bird needs both a 5 second and a 30 second threshold](/imgs/blogs/kaggle-birdclef-2021-solutions-19.webp)

His comment screenshot gives the only paired submission numbers:

| Version | Description (verbatim) | Private | Public |
|---|---|---|---|
| 74 | 62 models, double threshold (0.025, 0.05) | 0.67 | 0.78 |
| 71 (selected) | same, plus rare-class high threshold and site and month removal | 0.68 | 0.78 |

The budget was three GTX 1080 Ti cards and 10 to 15 hours per 50-epoch model, over 4 folds, with many small backbones (ResNet18 to EfficientNet-B2, ResNeSt26 and 50, MixNet, RepVGG, Wide ResNet-50) and no SpecAugment, which he said did not work. A threshold near 0.05 is so low because it is one of two gates; with plain 5-second prediction he found the optimum near 0.2. He also probed the public board: forcing to `nocall` every bird unseen in `train_soundscapes` dropped public from 0.71 to 0.64, and every unseen site to 0.58.

**Assessment.** This is the cleanest ablation story in the top ten: two changes of about +0.03 each (context and the dual threshold), both measured, both costing nothing at training time. The numbers are on `train_soundscapes` and public, so treat them as directional. It transfers to any detector that must score short windows: pool attention over the window you are asked about, with features computed from a wider one.

### 5th: Kramarenko Vladislav

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution). His [Cornell Birdcall 2nd-place code](https://github.com/vlomme/Birdcall-Identification-competition) switched to SED ("+1%"): sr 21,952, n_fft 1,536, hop 245, 224 mels, a 224 x 448 image per 5 seconds; sed_resnet50, sed_resnest50, sed_efficientnet-b0; loss averaging clip and segment-max BCE; background birds at 0.3.

![The same synthetic call four ways: original, power contrast (image raised to a power between 0.5 and 3), high frequencies faded with probability 0.5, and bird-free noise mixed in](/imgs/blogs/kaggle-birdclef-2021-solutions-14.webp)

The augmentations target the focal-to-soundscape gap. **Raising the spectrogram to a power** from 0.5 to 3 changes contrast: high powers make calls pop, low powers flatten everything to grey, roughly what distance does. **Fading high frequencies** (probability 0.5) mimics highs dying first over distance. Plus rain, noise and conversation, white, pink and band noise, slight speed changes; more noise "increases recall, but reduces precision". Inference raises a bird across the whole file once seen, ensembles 14 models as the mean of a geometric mean and a root-mean-square, and filters by region. Lower threshold "+1%", averaging "+1%", region filter "+0%"; trained in "24 hours on gtx1060".

His gains are stated against his public 2020 base, which "easily gets silver": SED +1%, lower threshold +1%, region filter +0%, new ensemble averaging +1%. The averaging line is given in the writeup: take the geometric mean of the 14 probabilities, take the root mean square (square, mean, square root), and average the two. A geometric mean punishes disagreement, RMS rewards any confident model, so their mean sits between a vote and a maximum.

The file-level boost exists in his [Cornell 2020 code](https://github.com/vlomme/Birdcall-Identification-competition/blob/b10ad33/train.py#L381-L392), which has no licence, so as pseudocode: for every segment in a file, take probabilities of at least 0.5, divide by 70 and accumulate them into a per-species bonus; raise any non-zero bonus to at least 0.15; cap it at 0.3; add it to every segment of the file. The 2021 constants are not published, and no 2021 code was found. In the thread, a rival team reported that his random-power augmentation gave +0.02 CV on one fold but little in an ensemble, and he advised mixing models with and without it.

**Assessment.** This is the strongest evidence that augmentation aimed at the recording gap (distance, noise, lost highs) is cheap and durable: one GTX 1060 for 24 hours, and a rank-5 finish from a year-old base. The percentages are unrounded recollections without a metric split, so do not add them up.

### 6th: Ray

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution). DenseNet SED on 30-second clips for training and inference (n_fft 1,024, hop 320, 64 mels); secondary labels "treated the same as the primary label"; BCE. The broadest augmentation list in the top ten: Gaussian noise and SNR, gain, pink noise, rain and insects, nocall soundscape segments, SpecAugment, mixup. Instead of averaging, Ray **voted**: per-model thresholds from a grid search, recall-leaning, with the vote limit chosen on `train_soundscapes`; a geographic restriction "improved the score a little bit". Up from 21st public.

![Illustrative voting: several models each apply their own threshold to one species in one window, and the species is reported only when enough votes pass](/imgs/blogs/kaggle-birdclef-2021-solutions-22.webp)

The rest is unpublished: model count, DenseNet depth, threshold and vote values, epochs, hardware. The comment thread adds that the environment noise came from a previous-competition background set, that SpecAugment was random time and frequency masking, and that noise was mixed with the Audiomentations library. No code was found.

**Assessment.** Voting with per-model thresholds is calibration by another name: each model is converted to yes or no on its own scale before combining, which avoids averaging probabilities that mean different things. The price is that every threshold and the vote limit were fitted on 20 files. The same trick transfers to mixed ensembles, but second place's rank threshold solves the calibration problem with one constant instead of many. The jump from 21st to 6th fits a recall-leaning rule meeting a private set with more calls than public, though no number establishes that.

### 7th: BORB

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or), post-processing only. A bird that sings once usually sings again, maybe fainter. Start each bird at a median threshold; once it crosses a high threshold, drop it to a low threshold for the rest of that file. Tuned with optuna, credited to triplex's [Cornell 17th-place inference](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/master/inference.py).

![One species across a 10-minute file: faint bumps before the first confident hit at 0.85 are missed, then the threshold drops and later bumps are caught; BORB's rule took a public notebook from 0.55 to 0.62 private](/imgs/blogs/kaggle-birdclef-2021-solutions-13.webp)

On kkiller's public notebook: 0.55 to 0.62 private, "+0.07". A 360 km location variant cost 0.01 public and was not selected, though "our best submission is 0.68 with location processing". The inset lists teams with sibling "listen harder once heard" rules.

The writeup publishes no table and no model details. A comment by a teammate gives the Optuna-tuned constants: high 0.622, median 0.217, low 0.165 and a "bottom" value of 0.022. The cited [inference code](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/da20caa/inference.py#L298-L315) is third-party and unlicensed, so as pseudocode: set every threshold to median; for each file, any species above high anywhere gets low for the whole file; then, in windows where a confirmed species ranks among the top 10, its threshold drops further, to bottom scaled by rank. That last rank rule is not described in the writeup, and the third-party constants (0.5, 0.3, 0.1, 0.05) differ from the team's.

**Assessment.** On a public baseline the rule moved private from 0.55 to 0.62, the largest post-processing delta anyone reported, and it needs no retraining. The weakness is error amplification: one false confident hit lowers the bar for a whole 10-minute file. It worked because a bird really does tend to repeat within ten minutes. A commenter reproducing it saw a CV gain and no leaderboard change.

### 8th: KDL

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup). 29 EfficientNet and EfficientNetV2 SED models on 20 or 5-second chunks (n_fft 2,048, hop 512, 256 mels, two at 320), BCEFocal2Way loss, Gaussian and pink noise, volume, some pitch shift; mixup worked but was not used. Validation mirrored the metric: 0.54 times nocall F1 plus 0.46 times call F1. Soft out-of-fold pseudo-labels masked the loss for some classes. Inference on 40-second chunks (0 to 40, 20 to 60 seconds) averaged in the overlap ([notebook](https://www.kaggle.com/hidehisaarai1213/birdclef2021-infer-between-chunk)); blend weights, call and nocall thresholds searched jointly; a site mask. The host paper notes that without `nocall`, KDL "had the best average F1 over species" in the top 15: the best bird identifier finished 8th on how silence was scored.

The [inference notebook](https://www.kaggle.com/hidehisaarai1213/birdclef2021-infer-between-chunk) fills in the numbers. Framewise probabilities from 29 models are combined with searched weights; overlapping halves of neighbouring 40-second chunks are averaged; then each 5-second score is the **maximum over the central frames only**, with 80 frames trimmed from each side of the segment (a detail the writeup omits). The two submitted thresholds are constants: a segment where nothing exceeds 0.3077 is `nocall`; otherwise a per-site species mask is applied and species above 0.2485 are reported. The stricter value is the gate and the looser one picks names once the gate is open.

![Forty second chunks every twenty seconds averaged in the overlap, each five second segment scored by its central frames, then a nocall gate at 0.3077 and a call threshold at 0.2485](/imgs/blogs/kaggle-birdclef-2021-solutions-23.webp)

Hidehisa Arai's [MIT-licensed repository](https://github.com/koukyo1994/kaggle-birdclef2021) holds experiments up to mid-May, not the final ensemble. One of them ([exp008_stage_2.py](https://github.com/koukyo1994/kaggle-birdclef2021/blob/1fe3aee/teamscript/exp008_stage_2.py#L340-L346), copyright 2021 Hidehisa Arai) masks the loss for background species:

```python
labels = np.zeros(len(CFG.target_columns), dtype=float)
labels[CFG.target_columns.index(ebird_code)] = 1.0

mask = np.ones(len(CFG.target_columns), dtype=float)
for secondary_label in secondary_labels:
    if secondary_label in CFG.target_columns:
        mask[CFG.target_columns.index(secondary_label)] = 0.0
```

The primary species is the only positive, and `mask` zeroes the loss on listed background species so the model is neither rewarded nor punished for them. The final writeup says the team treated secondary labels like primary ones, so this is an alternative they tested, not the winner of their comparison.

**Assessment.** A two-threshold gate plus overlap averaging is robust and easy to copy. The organisers' overview reports that on bird-only segments this team had the best average per-species F1, so their rank-8 finish came from the silence decision, not the identifier. Their failures list is worth keeping: one-hot location input, per-site species tables for location-wise models, and many backbones and augmentations.

### 9th: tezdhar

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution). The public leader. resnest50, efficientnet-b0 and densenet121 on 5 to 7-second clips, hops 200 and 320, mels raised to per-model powers, sum or mean pooling, down-weighted secondary labels, noise and nocall clips, modified mixup. Then a **hand-written rule**: a weighted, clipped sum of the 5-second probability, clip max and mean, nearby training-record counts and the whole-day maximum; test spectrograms squeezed 2 to 5% in time. Learned meta-models (LightGBM, random forest, logistic regression) did *not* beat his rule, while at first place LightGBM did; one plausible difference (ours) is that first place trained its table on short-audio out-of-fold predictions rather than 20 soundscapes.

A [public repository](https://github.com/mohsinkhn/birdclef2021) under the author's name matches the method; the writeup does not link it, so the attribution is my inference. It has no licence, so the rule in [inference.py](https://github.com/mohsinkhn/birdclef2021/blob/6bd2046/src/inference.py#L129-L142) as pseudocode:

```console
for each file:
    seen   = 1 if species has a training record near the site, else 0
    p      = p * log(1 + seen)                 (absent: 0, present: x 0.693)
    bonus  = 0.5 * clip(file maximum before scaling, 0, 0.67)
    p      = clip(p + bonus, 0, 1)
    nocall column restored unchanged
```

![Worked example: a present species goes from 0.20 to 0.474 and a species never recorded near the site is zeroed but still receives the 0.335 file bonus](/imgs/blogs/kaggle-birdclef-2021-solutions-24.webp)

The subtlety is that the file maximum is taken **before** the site filter. A species never recorded nearby is zeroed, then handed back a bonus of up to 0.335 if the network fired on it strongly anywhere in the file. So the "filter" is a strong prior, not a veto. The version posted in the comments is a later variant with separate date-maximum, file-mean and record-count terms, so the repository may not be the final submission code. Its config shows 64 mels, `n_fft` 1,024, hop 320, secondary labels at 0.3, NovoGrad, 100 epochs and batch 64. The author found that a low backbone learning rate (0.1 to 0.5 of the head's) made EfficientNet converge, and that 30-second training scored about 0.68 F1 in one late attempt and was dropped.

**Assessment.** As the public leader who finished 9th, this is the cautionary tale; the author and 11th place both said they had likely overfitted post-processing to the public board. A hand rule with seven constants tuned on a small sample has no protection against that. Keeping a soft prior instead of a hard mask is the good design choice here.

### 10th: Ed and Satoru (no Kaggle writeup; CLEF paper)

From [paper-131](https://ceur-ws.org/Vol-2936/paper-131.pdf) ([code](https://github.com/kumar-shubham-ml/kaggle-birdclef-2021)). Librosa mels (32 kHz, 128 bands, 0 to 16,000 Hz, n_fft 3,200, 7-second overlapping windows), 1,300 Cornell 2020 files added. ResNeSt-50 was the best backbone (out-of-fold F1 0.755, soundscape 0.706); 13 models including the Cornell 2020 1st and 2nd-place ones. Image mixing of 2 or 3 clips, random power, white, pink and bandpass noise, lowered highs; 60 epochs, Adam, cosine from 0.001; validation 0.63 times nocall F1 plus 0.37 times call F1. A logistic-regression then SVM second stage over rolling means of 3 and 9 windows: "0.005-0.007 boost"; location features "+0.002". (Bird, site) pairs farther than 100 from any record were dropped (haversine; unit not printed), as were two frequent false positives. "bigger architectures did not necessarily provide better results".

The paper's second table is the only step-by-step leaderboard ablation from any top-ten team:

| Method | Public | Private |
|---|---|---|
| All site models | 0.7155 | 0.6203 |
| Ensemble | 0.7499 | 0.6450 |
| Ensemble + calibration model | 0.7744 | 0.6609 |
| + site information | 0.7711 | 0.6722 |
| + fewer false negatives (without site) | 0.7774 | 0.6630 |
| + false negative and false positive fixes | 0.7754 | 0.6780 |
| Selected submission | 0.7801 | 0.6738 |

![Chart of the tenth place ablation: public and private score at each step from site models to the selected submission](/imgs/blogs/kaggle-birdclef-2021-solutions-20.webp)

The calibration model (their second-stage LR or SVM) is worth +0.0245 public and +0.0159 private. Site information is worth +0.0113 private while costing 0.0033 public, which is the clearest case in this competition of the public board steering you wrong. A row they did not select scored 0.6780, above the submitted 0.6738. Single models from the first table: ResNeSt-50 0.755 out-of-fold and 0.706 on soundscapes, ResNeSt-101 0.748 and 0.705, EfficientNet-B0 0.722 and 0.691 on a sixth of the parameters.

The released notebook ([code](https://github.com/kumar-shubham-ml/kaggle-birdclef-2021), no licence, so summarised) reveals that for the two New York and California sites, SNE and SSW, the final probability is 0.35 of the team's own ensemble, 0.15 of the Cornell 2020 first-place models and 0.50 of the second-place ones: 65% of that blend is last year's winners, a weighting the paper does not give. The 13 models of the own ensemble are 9 ResNeSt-50 variants, 3 EfficientNet-B0 and 1 public ResNeSt-50. It also keeps at most 3 birds per window. Training used one RTX 2070 (8 GB), 7-second clips, 60 epochs. Submitted to the 2020 Cornell leaderboard, their system scored 0.659 public and 0.699 private against 0.624 and 0.681 for that year's winner.

**Assessment.** The ablation says post-processing and calibration beat architecture. The blend also shows that reusing strong published models is a legitimate, large lever, and one that a reader of the paper alone would not see.

### 11th: CPMP (full section in place of a 10th Kaggle writeup)

[Writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code), [paper-137](https://ceur-ws.org/Vol-2936/paper-137.pdf), [code](https://github.com/jfpuget/STFT_Transformer). Jean-François Puget's journal has a number at every step: EfficientNet-B3 on the first and last 5 seconds of each file, public 0.69 (private 0.60); tuned thresholds 0.75 (0.64); 2 seeds times 5 folds 0.80 (0.66). Then the **STFT Transformer**: DeiT fed spectrogram *time slices* as patches (576 time steps of a 256 x 576 spectrogram on a 24 x 24 grid) to reuse ImageNet weights. DeiT alone 0.77 / 0.66; the paper argues it works because it "does not learn pitch invariant patterns" (a bird's pitch is part of its identity). The final blend: 0.80 / 0.67. Validation weighted nocall F1 by 0.54. A 384 x 384 ViT was "disappointing".

The released [STFT Transformer code](https://github.com/jfpuget/STFT_Transformer) is MIT-licensed. This is the refolding, from [stft_transformer_final.py](https://github.com/jfpuget/STFT_Transformer/blob/main/stft_transformer_final.py#L235-L241) (copyright 2021 Jean-Francois Puget):

```python
def inv_stem(self, x):
    x1 = x.transpose(0, 1).view(24, 24, 16, 16)
    y = torch.zeros(384, 384, dtype=x.dtype)
    for i in range(24):
        for j in range(24):
            y[i*16:(i+1)*16, j*16:(j+1)*16] = x1[i, j]
    return y
```

The input is 256 frequency bins by 576 time steps. The transpose puts time first, so the view reads each time column of 256 values as one 16 x 16 block, and the two loops paste 576 blocks onto a 24 x 24 grid. The pretrained DeiT then cuts that 384 x 384 image into exactly those patches: one token per time step, with all frequencies inside it. A bird can no longer be shifted in pitch by the architecture, because pitch is now a position inside the patch.

![A 256 by 576 spectrogram whose time columns are each refolded into a 16 by 16 patch and laid on a 24 by 24 grid that feeds DeiT](/imgs/blogs/kaggle-birdclef-2021-solutions-21.webp)

Table 1 of [paper-137](https://ceur-ws.org/Vol-2936/paper-137.pdf):

| Backbone | Image size | Validation | Public | Private |
|---|---|---|---|---|
| EfficientNet-B3 | 300 x 600 | 0.7855 | 0.7906 | 0.6554 |
| EfficientNet-B3 | 200 x 600 | 0.7853 | 0.7965 | 0.6630 |
| ViT 16 x 16 | 192 x 768 | 0.7645 | 0.7445 | 0.6317 |
| DeiT 16 x 16 | 192 x 768 | 0.7631 | 0.7580 | 0.6397 |
| STFT DeiT | 256 x 576 | 0.7755 | 0.7569 | 0.6667 |

The STFT model is the best single model on private (0.6667) despite trailing both CNNs on public and validation, and it beats a square-patch DeiT by 0.027 private. Training: 60 epochs, batch 32, Adam at `1e-4` with one-cycle, waveform mixup of up to two extra clips, secondary labels masked from the loss, on a DGX Station with V100s (hours not stated). The code passes `pos_weight=10` to the loss although the paper says no class weights.

His post-processing, published as [its own thread](https://www.kaggle.com/competitions/birdclef-2021/discussion/243378), raises a species' logits across a file once its maximum passes a threshold (typical values 2.1, offset -0.2), with a bonus of 0.9 for species that co-occur; a commenter reported a gain of about 0.05 and he said his was similar. The [inference notebook](https://www.kaggle.com/cpmpml/stft-transformer-infer) uses 2.7 and -1.1 without the co-occurrence step. He named his own mistake plainly: ensembling too late, with stacking started on the last day.

**Assessment.** The token-per-time-step idea is a sound, transferable inductive bias when a pretrained ViT must read spectrograms and data is small. Its single-model private edge is 0.0037 over a CNN, inside the noise measured by second place, so the durable claim is "competitive with CNNs and different enough to blend", not "better".

## 9. Metadata: where and when a bird can be

The plan's hook for this competition was metadata as features. File names gave site and date; training metadata gave coordinates and dates for 60,000 recordings.

![Schematic map of the four test sites with a zoom on the New York site comparing the 100 distance cut, the 360 km and the 450 km masks, plus a month mask strip](/imgs/blogs/kaggle-birdclef-2021-solutions-25.webp)

Eight of the top ten used it, in three shapes: hard masks (4th, 5th, 6th, 8th), soft rules (2nd's 350 km removal, 7th's unselected 360 km variant, 9th's record counts, 10th's distance filter) and features for a learner (1st's latitude, longitude, month and year in LightGBM). The reported gains are small but not zero: under 0.01 at 4th, "+0%" at 5th, and +0.0113 private (with a 0.0033 public loss) in 10th's leaderboard table. The host: "the overall impact of metadata (e.g., location and time) was only incremental and significantly lower than expected".

**Why and when it helps.** A mask removes false birds that could not be there, which is free precision on a per-row F1. It also removes true birds wherever the training archive is thin near a site, so the radius matters: the masks in code are wide (350 to 450 km), and the species list was already restricted to the Americas.

**Assessment.** Treat location and date as a weak prior with a wide radius. Handing it to a learner as one feature among many was the safer pattern, because the model can overrule it when the audio is loud.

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

### Each technique, assessed

| Technique | Why it works here | How much it carries | Where it breaks |
|---|---|---|---|
| Long context at inference | labels and birds persist beyond 5 s | about +0.03 (4th) | dense choruses, where neighbours say little |
| Bird-free background noise | closes the gap from focal clips to soundscapes | +0.024 private (2nd, epochs also differ) | noise that itself contains unlabelled birds |
| Secondary labels as positives | many files hold a second bird | medal-level on a baseline (76th, 0.6109) | noisy background lists; 4th found 0.5 worse |
| Mixup | simulates overlapping birds and weak labels | widely used, rarely isolated | unclear; KDL left it out |
| Nocall detector | silence is most rows | unisolated at 1st, a multiplier at 2nd | it is trained on a different recorder domain |
| Learned second stage | rows are not independent | +0.0457 (1st), +0.0159 private (10th) | too few rows to fit (9th) |
| Threshold design | row F1 punishes one false bird | about +0.03 for a dual threshold (4th) | 20 files cannot pin many constants |
| Site and date prior | removes impossible species | under 0.01 to 0.011 | thin archives near a site |

The pattern in that table: the techniques with measured gains above 0.01 are all about **the decision and the noise**, not the backbone. Second place's own table has a ResNet34 with background noise beating most larger networks on private.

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

Reading the failures together: pseudo-labelling and hand-labelling failed for teams whose base model was weak on rare species, where the new labels copied its mistakes, and helped only where frames were cropped to a training window (4th). Meta-models failed or succeeded according to how many rows they were fitted on. Per-site models split an already small validation set into pieces too small to choose anything.

What failed most were model-side ambitions; what worked was matching the test: context, thresholds, noise and the shape of silence.

## 12. Lessons that transfer

1. **Measure the empty class first.** First place's day-one all-`nocall` submission set up every later decision.
2. **Fix weak labels softly.** Detector-weighted labels (1st) or long crops with pooling that finds the bird (2nd, 3rd) beat hard gates.
3. **Score short, decide long.** All ten of the top ten used more than 5 seconds at inference; 4th measured "about 0.03" from it.
4. **Make thresholds survive change.** Percentile (2nd), one global threshold (1st), double thresholds (3rd, 4th, 8th). 2nd's bootstrap standard deviation of 0.0365 is why.
5. **Give metadata to a learner, or mask widely.** Reported gains were about 0.01 at most.
6. **A public board on 35% of 80 files is a rumour.** The winner was 17th public.

**If you enter a competition like this:** submit the all-empty baseline first; bootstrap your test-like validation to see its noise; train on longer windows than you score; add real bird-free background before new architectures; fix the threshold method before the ensemble; spend the last week on context-aware post-processing.

The same-wave posts on Cornell Birdcall Identification and BirdCLEF 2022 continue this story. For the pre-deep-learning baseline see [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions); for mixup and noisy labels on everyday sounds, [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) and [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions).

## References

Ranks and scores come from the Kaggle leaderboard; mechanisms and numbers come from the writeups, papers and repositories below.

**Competition**

- [BirdCLEF 2021 overview](https://www.kaggle.com/competitions/birdclef-2021)
- [Data page](https://www.kaggle.com/competitions/birdclef-2021/data)
- [Evaluation page](https://www.kaggle.com/competitions/birdclef-2021/overview/evaluation)
- [Code requirements](https://www.kaggle.com/competitions/birdclef-2021/overview/code-requirements)
- [Host recap](https://www.kaggle.com/competitions/birdclef-2021/discussion/243557)
- [Question on the public/private split](https://www.kaggle.com/competitions/birdclef-2021/discussion/243294)
- [Exploring the Data notebook](https://www.kaggle.com/stefankahl/birdclef2021-exploring-the-data)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Dr.北村の愉快な仲間たち | [quick](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution) · [detailed](https://www.kaggle.com/competitions/birdclef-2021/discussion/243927) | [code](https://github.com/namakemono/kaggle-birdclef-2021) | [paper-136](https://ceur-ws.org/Vol-2936/paper-136.pdf) · [Qiita](https://qiita.com/kami634/items/36fb395c21fb6f5919b9) · [slides](https://speakerdeck.com/startjapan/birdclef2021matome) · [blog](https://zenn.dev/dena/articles/f2c90e00ffbc26) |
| 2nd | new baseline | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution) | [code](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place) · [inference](https://www.kaggle.com/code/ilu000/2nd-place-birdclef2021-inference) | [paper-134](https://ceur-ws.org/Vol-2936/paper-134.pdf) |
| 3rd | Shiro | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission) | none | none |
| 4th | Third time's the charm. | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution) | [code](https://github.com/tattaka/birdclef-2021) · [inference](https://www.kaggle.com/tattaka/birdclef2021-submissions-pp-ave) | none |
| 5th | Kramarenko Vladislav | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution) | [2020 code](https://github.com/vlomme/Birdcall-Identification-competition) | none |
| 6th | Ray | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution) | none | none |
| 7th | BORB | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or) | [third-party rule](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/da20caa/inference.py#L298-L315) | none |
| 8th | KDL | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup) | [notebook](https://www.kaggle.com/hidehisaarai1213/birdclef2021-infer-between-chunk) · [experiments](https://github.com/koukyo1994/kaggle-birdclef2021) | none |
| 9th | tezdhar | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution) | [repository](https://github.com/mohsinkhn/birdclef2021) | none |
| 10th | Ed and Satoru | none | [code](https://github.com/kumar-shubham-ml/kaggle-birdclef-2021) | [paper-131](https://ceur-ws.org/Vol-2936/paper-131.pdf) |
| 11th | CPMP | [writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code) | [code](https://github.com/jfpuget/STFT_Transformer) · [notebook](https://www.kaggle.com/cpmpml/stft-transformer-infer) | [paper-137](https://ceur-ws.org/Vol-2936/paper-137.pdf) |

**Other writeups**

- [12th, Jan Schlüter, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot)
- [18th, Just do it, Iafoss part](https://www.kaggle.com/competitions/birdclef-2021/writeups/just-do-it-part-of-the-18th-place-solution-iafoss-)
- [18th, Just do it, Naoism part](https://www.kaggle.com/competitions/birdclef-2021/discussion/243671)
- [22nd, IN CV WE TRUST!!!!, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/in-cv-we-trust-22nd-place-solution)
- [22nd, IN CV WE TRUST!!!!, jaideepvalani outline](https://www.kaggle.com/competitions/birdclef-2021/discussion/243349)
- [39th, Titans, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/titans-learnings-from-the-competition-39th-place-s)
- [40th, Mocking Bird, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/mocking-bird-42-solution-with-code)
- [47th, fffrrt, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/fffrrt-49-place-solution-meh-models-0-04-0-05-priv)
- [66th, teyo, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/teyo-68-place-solution)
- [76th, CSB, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda)
- [87th, Omastar, writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/omastar-87th-solution)

**Code, data and earlier work**

- [third_stage.ipynb](https://github.com/namakemono/kaggle-birdclef-2021/blob/026c4eb/share_solution/working/third_stage.ipynb)
- [ps_model_11.py](https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place/blob/main/models/ps_model_11.py#L88-L116)
- [hidehisaarai1213's SED training starter](https://www.kaggle.com/hidehisaarai1213/pytorch-training-birdclef2021-starter)
- [main.py](https://github.com/tattaka/birdclef-2021/blob/7fed193/src/stage1/main.py#L986-L999)
- [Cornell 2020 code](https://github.com/vlomme/Birdcall-Identification-competition/blob/b10ad33/train.py#L381-L392)
- [7th place rule source](https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/master/inference.py)
- [exp008_stage_2.py](https://github.com/koukyo1994/kaggle-birdclef2021/blob/1fe3aee/teamscript/exp008_stage_2.py#L340-L346)
- [inference.py](https://github.com/mohsinkhn/birdclef2021/blob/6bd2046/src/inference.py#L129-L142)
- [stft_transformer_final.py](https://github.com/jfpuget/STFT_Transformer/blob/main/stft_transformer_final.py#L235-L241)
- [its own thread](https://www.kaggle.com/competitions/birdclef-2021/discussion/243378)
- [PANNs (qiuqiangkong/audioset_tagging_cnn)](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [47th place location and time post-processing notebook](https://www.kaggle.com/fffrrt/location-and-time-postprocessing-birdclef-2021)

**Papers**

- [Kahl et al., "Overview of BirdCLEF 2021: Bird call identification in soundscape recordings" (CEUR-WS Vol-2936, paper-123)](https://ceur-ws.org/Vol-2936/paper-123.pdf)
- [Schlüter, "Learning to Monitor Birdcalls From Weakly-Labeled Focused Recordings" (paper-139)](https://ceur-ws.org/Vol-2936/paper-139.pdf)
- [Shugaev et al., "BirdCLEF 2021: building a birdcall segmentation model based on weak labels" (paper-141)](https://ceur-ws.org/Vol-2936/paper-141.pdf)
- [Multi-sample dropout (arXiv 1905.09788)](https://arxiv.org/abs/1905.09788)
- [Das, Aggarwal, "Bird-Species Audio Identification, Ensembling 1D + 2D Signals" (paper-132)](https://ceur-ws.org/Vol-2936/paper-132.pdf)
- [Sampathkumar, Kowerko, "TUC Media Computing at BirdCLEF 2021" (paper-138)](https://ceur-ws.org/Vol-2936/paper-138.pdf)
- [freefield1010 dataset](https://academictorrents.com/details/d247b92fa7b606e0914367c0839365499dd20121)
- [DCASE 2018 bird audio detection task (freefield1010, warblrb10k, BirdVox)](http://dcase.community/challenge2018/task-bird-audio-detection)

**Related posts on this blog**

- [how audio becomes a picture](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [Kaggle audio competitions: how they work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [the 2013 whale and bird challenges](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions)
- [Freesound Audio Tagging 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions)
- [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions)
