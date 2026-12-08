---
title: "Weak labels and SED heads: how Kaggle audio winners turned clip labels into frame predictions"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A cross-competition synthesis of 13 Kaggle audio contests from 2013 to 2026: why a clip label lies about most of the clip, how sound event detection heads predict per frame and pool back to the clip (max, mean, attention, LSE, GeM), what to do with secondary labels, how much label smoothing winners used, and every team's reported effect."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "bioacoustics", "sound-event-detection", "weak-labels", "attention-pooling", "label-smoothing", "birdclef", "spectrogram"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: false
readTime: 23
---

> **TL;DR.** Almost every Kaggle audio label is **weak**: it says a sound is somewhere in a recording, never *when*. The answer the field settled on is the **sound event detection (SED) head**: predict a probability for every short frame, then **pool** the frames into one clip score that the clip label can train. Max pooling catches short calls but fires on clicks; mean pooling ignores clicks but dilutes short calls; **attention pooling** learns which frames to trust, and 8 of the 13 competitions surveyed here had a team using it. Around the head sit three label decisions that moved scores by 0.01 to 0.04: the weight of **secondary labels**, the amount of **label smoothing**, and whether to train **softmax cross-entropy** on clips that are really single-species. **The lesson:** a clip label is a claim about a bag of frames. Match the pooling to how long your sound lasts, and never punish the model for a frame nobody labelled.

This post covers the 13 of the series' 20 competitions where clip-versus-frame labelling decided something. New to spectrograms? Start with [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work) and [representing sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception). The front end is covered in the sibling post [*From waveform to picture: audio front ends on Kaggle*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt).

## 1. The problem, heard: a label that covers silence

A birder records 30 seconds of a Great Kiskadee and uploads it tagged "Great Kiskadee". A dove calls once in the background, so the uploader adds it as a **secondary label**: also present, not the point. The kiskadee sings three times.

That tag is a **weak label**: true about the clip, silent about time. A **strong label** would say "kiskadee from 2.1 s to 3.4 s". BirdCLEF scores 5-second windows of long test soundscapes, so teams cut training files into short crops, and the moment you cut, the label starts to lie.

![Synthetic 30-second recording with one clip label: of six 5-second crops, three contain the labelled species, one contains only the secondary species, two contain nothing](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-1.webp)

In the redrawn example, three of six crops hold the labelled species. A crop classifier trained on the clip label sees "Species A" on wind half the time. Niw, 2nd in [Cornell Birdcall 2020](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions), hand-cleaned 20,000 files by deleting segments without the target bird ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution)). Team Kefir, 1st in [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), dropped chunks whose Google bird classifier disagreed with the primary label: private 0.642781 to 0.655190 ([writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution)).

<figure class="blog-anim">
<svg viewBox="0 0 900 380" role="img" aria-label="Synthetic 30-second spectrogram with a 5-second window stepping across six positions; the label A stays fixed while the window contents change between A present, nothing and only B" style="width:100%;height:auto;max-width:880px">
<title>A 5-second window slides over a weakly labelled 30-second recording</title>
<style>
.w1-frame{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.w1-a{fill:none;stroke:var(--text-primary,#1f2937);stroke-width:3.5;stroke-linejoin:round}
.w1-b{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:1.5}
.w1-v{stroke:var(--text-secondary,#6b7280);stroke-width:2}
.w1-wd{stroke:var(--border,#d1d5db);stroke-width:1.5}
.w1-div{stroke:var(--border,#d1d5db);stroke-width:1;stroke-dasharray:4 4}
.w1-t{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.w1-l{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.w1-c{font:600 16px ui-sans-serif,system-ui;text-anchor:middle}
.w1-chip{fill:var(--background,#fff);stroke:var(--border,#d1d5db);stroke-width:1.5}
.w1-win{fill:var(--accent,#6366f1);fill-opacity:.14;stroke:var(--accent,#6366f1);stroke-width:3}
.w1-acc{fill:var(--accent,#6366f1)}
.w1-st{opacity:.6}
@keyframes w1-step{0%{transform:translateX(0)}16.667%{transform:translateX(130px)}33.333%{transform:translateX(260px)}50%{transform:translateX(390px)}66.667%{transform:translateX(520px)}83.333%{transform:translateX(650px)}100%{transform:translateX(650px)}}
@keyframes w1-show{0%,16%{opacity:1}17%,100%{opacity:0}}
.w1-mv{animation:w1-step 12s steps(1,end) infinite}
.w1-tr{opacity:0;animation:w1-show 12s linear infinite}
.w1-k0{animation-delay:0s}
.w1-k1{animation-delay:-10s}
.w1-k2{animation-delay:-8s}
.w1-k3{animation-delay:-6s}
.w1-k4{animation-delay:-4s}
.w1-k5{animation-delay:-2s}
@media (prefers-reduced-motion:reduce){.w1-mv,.w1-tr{animation:none}.w1-mv,.w1-tr{opacity:0}.w1-st{opacity:1}.w1-trbox{display:none}}
</style>
<text class="w1-l" x="60" y="30">clip label for all 30 s: Species A (secondary: B)</text>
<text class="w1-t" x="620" y="30">synthetic illustration</text>
<rect class="w1-frame" x="60" y="50" width="780" height="170" rx="4"/>
<line class="w1-div" x1="190" y1="54" x2="190" y2="216"/>
<line class="w1-div" x1="320" y1="54" x2="320" y2="216"/>
<line class="w1-div" x1="450" y1="54" x2="450" y2="216"/>
<line class="w1-div" x1="580" y1="54" x2="580" y2="216"/>
<line class="w1-div" x1="710" y1="54" x2="710" y2="216"/>
<line class="w1-wd" x1="70" y1="201" x2="86" y2="201"/>
<line class="w1-wd" x1="104" y1="197" x2="120" y2="197"/>
<line class="w1-wd" x1="138" y1="205" x2="154" y2="205"/>
<line class="w1-wd" x1="172" y1="201" x2="188" y2="201"/>
<line class="w1-wd" x1="206" y1="197" x2="222" y2="197"/>
<line class="w1-wd" x1="240" y1="205" x2="256" y2="205"/>
<line class="w1-wd" x1="274" y1="201" x2="290" y2="201"/>
<line class="w1-wd" x1="308" y1="197" x2="324" y2="197"/>
<line class="w1-wd" x1="342" y1="205" x2="358" y2="205"/>
<line class="w1-wd" x1="376" y1="201" x2="392" y2="201"/>
<line class="w1-wd" x1="410" y1="197" x2="426" y2="197"/>
<line class="w1-wd" x1="444" y1="205" x2="460" y2="205"/>
<line class="w1-wd" x1="478" y1="201" x2="494" y2="201"/>
<line class="w1-wd" x1="512" y1="197" x2="528" y2="197"/>
<line class="w1-wd" x1="546" y1="205" x2="562" y2="205"/>
<line class="w1-wd" x1="580" y1="201" x2="596" y2="201"/>
<line class="w1-wd" x1="614" y1="197" x2="630" y2="197"/>
<line class="w1-wd" x1="648" y1="205" x2="664" y2="205"/>
<line class="w1-wd" x1="682" y1="201" x2="698" y2="201"/>
<line class="w1-wd" x1="716" y1="197" x2="732" y2="197"/>
<line class="w1-wd" x1="750" y1="205" x2="766" y2="205"/>
<line class="w1-wd" x1="784" y1="201" x2="800" y2="201"/>
<line class="w1-wd" x1="818" y1="197" x2="834" y2="197"/>
<polyline class="w1-a" points="118.0,170 124.7,100 131.3,170 138.0,100 144.7,170 151.3,100 158.0,170"/>
<polyline class="w1-a" points="326.0,170 332.7,100 339.3,170 346.0,100 352.7,170 359.3,100 366.0,170"/>
<polyline class="w1-a" points="612.0,170 618.7,100 625.3,170 632.0,100 638.7,170 645.3,100 652.0,170"/>
<polyline class="w1-b" points="485.0,185 490.7,160 496.3,185 502.0,160 507.7,185 513.3,160 519.0,185"/>
<line class="w1-v" x1="587.8000000000001" y1="120" x2="613.8000000000001" y2="120"/>
<line class="w1-v" x1="587.8000000000001" y1="134" x2="613.8000000000001" y2="134"/>
<line class="w1-v" x1="587.8000000000001" y1="148" x2="613.8000000000001" y2="148"/>
<line class="w1-v" x1="587.8000000000001" y1="162" x2="613.8000000000001" y2="162"/>
<text class="w1-l" x="133" y="82">A</text>
<text class="w1-l" x="341" y="82">A</text>
<text class="w1-l" x="627" y="82">A</text>
<text class="w1-t" x="488" y="140">B</text>
<text class="w1-t" x="583.8000000000001" y="106">voice</text>
<text class="w1-t" x="14" y="140">pitch</text>
<text class="w1-t" x="52" y="238">0 s</text>
<text class="w1-t" x="182" y="238">5 s</text>
<text class="w1-t" x="308" y="238">10 s</text>
<text class="w1-t" x="438" y="238">15 s</text>
<text class="w1-t" x="568" y="238">20 s</text>
<text class="w1-t" x="698" y="238">25 s</text>
<text class="w1-t" x="828" y="238">30 s</text>
<rect class="w1-win w1-mv" x="60" y="46" width="130" height="178" rx="6"/>
<rect class="w1-chip" x="56" y="262" width="276" height="44" rx="10"/>
<text class="w1-l" x="68" y="290">crop label: A (never changes)</text>
<rect class="w1-chip w1-trbox" x="340" y="262" width="300" height="44" rx="10"/>
<text class="w1-c w1-tr w1-k0" x="490" y="290" style="fill:var(--accent,#6366f1)">truth: A present</text>
<text class="w1-c w1-tr w1-k1" x="490" y="290" style="fill:var(--text-primary,#1f2937)">truth: nothing</text>
<text class="w1-c w1-tr w1-k2" x="490" y="290" style="fill:var(--accent,#6366f1)">truth: A present</text>
<text class="w1-c w1-tr w1-k3" x="490" y="290" style="fill:var(--text-primary,#1f2937)">truth: only B</text>
<text class="w1-c w1-tr w1-k4" x="490" y="290" style="fill:var(--accent,#6366f1)">truth: A present (+ voice)</text>
<text class="w1-c w1-tr w1-k5" x="490" y="290" style="fill:var(--text-primary,#1f2937)">truth: nothing</text>
<text class="w1-t" x="660" y="290">3 of 6 crops hold A</text>
<text class="w1-c w1-st" x="125" y="350" style="fill:var(--text-primary,#1f2937)">A</text>
<text class="w1-c w1-st" x="255" y="350" style="fill:var(--text-primary,#1f2937)">none</text>
<text class="w1-c w1-st" x="385" y="350" style="fill:var(--text-primary,#1f2937)">A</text>
<text class="w1-c w1-st" x="515" y="350" style="fill:var(--text-primary,#1f2937)">only B</text>
<text class="w1-c w1-st" x="645" y="350" style="fill:var(--text-primary,#1f2937)">A</text>
<text class="w1-c w1-st" x="775" y="350" style="fill:var(--text-primary,#1f2937)">none</text>
</svg>
<figcaption>Synthetic: the crop's label never changes; what it contains does.</figcaption>
</figure>

The structural fix is to let the model judge every frame and learn from the clip label only through a summary. Two cousins of the problem appear too: *noisy* labels in [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions) and *partial* labels in [Rainforest Connection 2021](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions).

## 2. The SED head: predict per frame, pool to the clip

A guard reviews an hour of footage to answer one question: did anyone enter? The easy method is to judge every second, then summarise. Summarise with "the most suspicious second" and a brief intruder is caught; summarise with "the average second" and the intruder vanishes into an hour of empty corridor.

An SED head does this on a spectrogram. The CNN backbone turns the spectrogram into a feature map. The head then (1) collapses the pitch axis so each time step has one vector, (2) runs a per-frame classifier giving a probability $p_{t,c}$ for frame $t$ and species $c$ (the **framewise output**, the "when"), and (3) pools those into one number per species (the **clipwise output**), which the clip label trains.

![Anatomy of a PANNs-style SED head: a spectrogram becomes a feature map, pitch is pooled away, two branches give per-frame class probabilities and per-frame attention weights, and their weighted sum is the clip score](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-2.webp)

The layout reached Kaggle from PANNs (Kong et al.), whose `Cnn14_DecisionLevelAtt` model has exactly these two outputs. Ryan Wong won Cornell 2020 with it on DenseNet121, swapping a `torch.clamp` for `torch.tanh` in the attention block ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution)). Since then "SED" in a BirdCLEF writeup almost always means this head.

The idea is older. In [MLSP 2013](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions), Maxim Milakov (4th) built a fully convolutional net with 32 overlapping 2-second outputs and a "Max 32x1 subsampling layer" on top: a frame head with max pooling, seven years before PANNs ([thread](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29092)). In NIPS4B 2013, les bricoleurs (2nd) copied clip labels onto half-second windows and averaged the window probabilities ([thread](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383)). The textbook name is **multiple-instance learning**: the clip is a bag, frames are instances, and the bag is positive if at least one instance is.

## 3. Four ways to pool frames into a clip score

### 3.1 Max and mean: the two extremes

$$\hat{y}_c^{\max} = \max_{t} \, p_{t,c} \qquad \hat{y}_c^{\text{mean}} = \frac{1}{T}\sum_{t=1}^{T} p_{t,c}$$

They fail in opposite places. Here are ten frames for one species in three illustrative clips: a short call, a single noise click, and a long frog chorus.

![Toy frame probabilities in three clips: mean dilutes a two-frame call to 0.215, max fires 0.700 on a single click, and on a long chorus mean and max agree](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-3.webp)

On the call, max gives 0.900 and mean 0.215, so mean teaches the network that a real call is weak evidence. On the click, max gives 0.700: one artefact becomes a confident detection. On the chorus they agree (0.700 and 0.648). The gradient says the same: under max only the top frame learns; under mean every frame learns equally, wind included.

Each extreme won somewhere. Dmytro Danevskyi, 3rd in Freesound 2019 (short, dense clips), used global max pooling after every block and found an RNN in its place "a bit worse" ([thread](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97926)). The bricoleurs went the other way on half-second windows: "Shorter windows + mean instead of max pooling" took private from 0.905 to 0.91. Others hedged: Eric Bouteillon (8th, Freesound 2019) concatenated average and max pooling ([thread](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382)); the art of ensemble (2nd) took max over time and average over mel bins ([thread](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815)).

### 3.2 Attention pooling: learn which frames to trust

Attention pooling adds a second per-frame branch that scores how much each frame should count. A softmax over time turns scores $a_{t,c}$ into weights:

$$w_{t,c} = \frac{\exp(a_{t,c})}{\sum_{\tau}\exp(a_{\tau,c})}, \qquad \hat{y}_c = \sum_{t} w_{t,c}\, p_{t,c}$$

![Worked attention pooling: on the call clip the two call frames get weight 0.417 each and the clip score is 0.738; on the click clip the attention branch is unconvinced, the click gets weight 0.232 and the clip score stays at 0.201](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-4.webp)

On the call, attention behaves like max (0.738); on the click, like mean (0.201), because both branches must agree before a frame dominates. The arithmetic, as an illustrative toy (not any team's code):

```python
import numpy as np

# Illustrative toy: ten frame probabilities for one species, three situations.
call  = np.array([.05, .04, .06, .90, .85, .05, .04, .05, .06, .05])  # one short call
spike = np.array([.05, .04, .06, .05, .70, .05, .04, .05, .06, .05])  # one noise click
chorus = np.array([.60, .65, .70, .62, .68, .66, .61, .64, .69, .63])  # long frog chorus

def lse(p, r):   # log-mean-exp: r near 0 gives the mean, large r gives the max
    return np.log(np.mean(np.exp(r * p))) / r

def attention(p, a):   # a = attention logits from a second branch
    w = np.exp(a) / np.exp(a).sum()
    return (w * p).sum()

for name, p in [("call", call), ("spike", spike), ("chorus", chorus)]:
    print(f"{name:6s} mean={p.mean():.3f} max={p.max():.3f} lse5={lse(p, 5):.3f}")

print("attention, call :", round(attention(call,  np.array([0, 0, 0, 3, 3, 0, 0, 0, 0, 0.])), 3))
print("attention, spike:", round(attention(spike, np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0.])), 3))
```

```console
call   mean=0.215 max=0.900 lse5=0.567
spike  mean=0.115 max=0.700 lse5=0.299
chorus mean=0.648 max=0.700 lse5=0.651
attention, call : 0.738
attention, spike: 0.201
```

The `tanh` on the attention logits (Wong's change) stops one frame grabbing all the weight early in training. Iafoss (7th, [BirdCLEF 2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions)) sharpened both branches at inference with `softmax(3*attn) * sigmoid(3*cla)` ([writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution)). BirdCLEF 2023 has two direct comparisons: MSU+YSDA+HSE (7th) found per-class attention queries edged a plain CNN head, private 0.7471 to 0.75151 ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d)), and adsr (3rd) found attention over *frequency bands* beat attention over time, private cmAP 74.002 to 74.246 ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-)).

### 3.3 LSE and GeM: one knob from mean to max

Log-sum-exp (LSE) pooling replaces the learned dial with one global knob $r$:

$$\hat{y}_c = \frac{1}{r}\log\Big(\frac{1}{T}\sum_{t} e^{\,r\,p_{t,c}}\Big)$$

Near ${r=0}$ it is the mean; as $r$ grows it approaches the max. Generalised mean (GeM) pooling, $\big(\frac{1}{N}\sum x^{k}\big)^{1/k}$, does the same with a power $k$.

![LSE pooling as a dial: on the call clip the pooled value climbs from 0.216 at r near 0 to 0.856 at r = 50; on the click clip from 0.115 to 0.654; both stay between their mean and max](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-5.webp)

Jan Schlüter (12th, [BirdCLEF 2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions)) trained with log-mean-exp pooling and found a max read-out for 5-second windows moved him from 0.773 to 0.778 ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot)). Colibri (39th, Cornell 2020, top of the public board) used LSE over both the clip and 5-second windows ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public)). In 2026, Tucker Arrants (25th) let a softmax mix mean, max and attention, his "threepool" head ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/26th-place-solution)). As time pooling for a plain CNN, GeM split teams: SidChin took RFCx 3rd with "No SED just plain classifier models with GEM pooling" ([writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution)), while tennogh (2nd, BirdCLEF+ 2026) wrote that GeM "hurt my scores everytime" ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a)).

### 3.4 Pool pitch first, then time

The feature map has two axes, and the pooling order is a choice. Watercooled, 1st in RFCx, used a frequency-only mean to get a 24-species by time map, so every output cell had a time the box labels could address ([writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution)). From 2025 the default became GeM over frequency feeding time attention: Nikita Babych won BirdCLEF+ 2025 with it ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n)), and the 2026 4th, 8th, 9th, 18th and 19th places describe the same `GeMFreq` plus attention layout.

![The feature map is pitch by time: most heads collapse pitch with mean or GeM and attend over time; the 2023 3rd place rotated the map and attended over frequency bands instead](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-6.webp)

Lasseck's adsr team rotated the mel image 90 degrees so attention ran over frequency bands: birds occupy characteristic bands, and "which band" can be easier than "which moment" on a short crop.

## 4. Two losses: train the clip, sharpen the frames

A pure SED head learns only through the clip score, and its frames can come out smeared. The fix that spread through BirdCLEF adds a loss on the **maximum frame logit** $z_t$:

$$\mathcal{L} = \text{BCE}\big(\hat{y}^{\,\text{clip}},\, y\big) + \lambda\,\text{BCE}\big(\max_t z_{t},\, y\big)$$

The clip term spreads gradient over frames by attention weight; the max term pushes the best frame of each present species up and the loudest false alarm of each absent species down.

![Where each loss sends its gradient: the clip loss spreads over frames by attention weight, the frame-max loss lands on one frame per species; reported weightings from five teams](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-7.webp)

Deepでポン (6th, Cornell 2020) used `1.0 * loss_att + 0.5 * loss_max` and climbed from public "around 0.575 - 0.578" to "around 0.61x" over three stages that also corrected chunk labels ([writeup](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts)). In 2021, [Third time's the charm](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution) (4th) used weight 0.5 and [Kramarenko Vladislav](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution) (5th) averaged the two terms. A shared 2022 notebook packaged it as `BCEFocal2WayLoss` ([notebook](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0)), which reappears in the 2022 3rd, 2023 10th and 2023 18th writeups. The one clean ablation is small: Hyeongchan Kim (24th, 2023) measured CV 0.7693 to 0.7720 and private 0.73604 to 0.73641, that is +0.0027 and +0.00037 ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/hyeongchan-kim-24th-place-solution-pre-training-si)). The term earns more at inference than in the score.

## 5. Reading out the frames at inference

A frame head need not be read through its clip score. Three patterns recur.

![Inference read-outs on a timeline: score a 15-second input but read only the centre 5 seconds; take the max frame inside it; or require both a 5-second frame and a 30-second clip to clear 0.3](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-8.webp)

**Centre crop with context.** KDL, 1st in BirdCLEF 2022, fed 15 seconds and took the max framewise probability over the centred 5 ([writeup](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)); griffith (2nd, 2023) did the same with 10-second inputs ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-)). The backbone gets context; the metric gets only its window.

**Double threshold.** Wong's Cornell winner flagged a species in a 5-second window only if the framewise output cleared 0.3 there *and* the 30-second clipwise output cleared 0.3: public 0.616, private 0.681. Third time's the charm repeated the idea in 2021 and credited it with 0.03.

**Blend.** Volodymyr, 1st in BirdCLEF 2023, output 0.75 attention probability plus 0.25 max framewise probability ([writeup](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y)); Babych found in 2025 that averaging overlapping frames beat a centre max by +0.002 to 0.003 public.

Longer context helps only when the sound is long. Babych's 2025 sweep gave public 0.842 at 5 s, 0.864 at 10 s, 0.870 at 15 s and 0.872 at 20 and 30 s, because frogs and insects repeat. In 2026 he cut back to 5 s: "Stripping context beyond the labeled 5-second chunk tells the model where to focus" ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati)).

## 6. Secondary labels: present, but when?

A secondary label is weaker than the primary in *when* (unknown) and often in loudness. Teams tried every target from zero to one, plus a sixth option: drop it from the loss.

![Target values teams gave a secondary species, from ignored (0) through 0.3, 0.5 and 1.0 to masked out of the loss, with who used each and the reported effect](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-9.webp)

The 0.3 camp started with Niw in 2020; Kramarenko, adsr and LeonShangguan followed. The 0.5 camp includes UEMU & slime (2022 3rd) and the 2021 bronze team CSB, whose title is the finding, "secondary labels are effective" ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda)); CSB saw 0.7 or 0.995 give the "same" result. The 1.0 camp grew later: Lasseck's 2024 2nd place and BirdCLEF+ 2025's 1st and 2nd places.

Two teams beat any constant. NVBird (3rd, 2024) multiplied the secondary loss by zero because "timing is unknown", which "improves LB by about 0.01" ([writeup](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution)). The 2021 winners multiplied every label by a nocall detector's probability that the crop held any call: CV 0.833286 to 0.837063 ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution)). Both say the problem is not the secondary species but the crop that may not contain it.

Some found secondaries hurt: Hyeongchan Kim tried hard, 0.3 and 0.5 and kept none; Natalia Yurasova (2023 14th) dropped them. The pattern: secondaries help with 20 to 30-second crops, where the background bird is likely inside, and least with 5-second ones.

## 7. Label smoothing: how much doubt to bake in

Label smoothing softens hard targets, for example positives at ${1-\varepsilon_+}$ and negatives at $\varepsilon_-$. It is grading in pencil: the network stops driving a logit to infinity on a label that may be wrong.

![Label smoothing values on a number line, zoomed at both ends: teams used smoothing from 0.0025 to 0.2, most of them at or below 0.1; three teams reported it hurt](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-10.webp)

Values cluster small: 0.0025 and 0.995 for the 2021 winners, 0.01 for anonamename (2023 6th), 0.05 for Shiro (2021 3rd) "as the label was still noisy" ([writeup](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission)), 0.1 for shinmura0 (2022 6th), 0.2 for the Cornell 5th place. The largest was in [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions): Emilia_NTU (5th) drew ε from U(0.1, 0.3) for 1,424 unverified clips, and that model scored public 0.941, "higher than any other single model". kapenon (3rd, 2026) made the logic explicit: 0.005 on human labels, 0.05 once pseudo labels enter ([writeup](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution)). It is not free: birdcall revenge (RFCx 5th) listed it as a failure, Ari + Enzo (2022 17th) removed it, and Mehmet Özer (2026 127th) saw a "slight degradation" at 0.05.

## 8. Partial and noisy labels: do not punish what nobody checked

Rainforest Connection gave the sharpest version. Experts drew boxes: "true positive, species 3, 12 to 14 s" and "false positive, species 7, 30 to 33 s". For every other species and time the answer is unknown, and treating unknown as zero teaches the network that unchecked calls are absent.

![Partial labels as a species by time grid: green true-positive cells train toward 1, red false-positive cells toward 0, grey unknown cells are masked from the loss; in stage 2 the 1st place filled grey cells with pseudo labels at weight 0.5](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-11.webp)

The fix is a **masked loss** averaged over the labelled set $M$ only:

$$\mathcal{L} = \frac{1}{|M|}\sum_{(t,c)\in M} \text{BCE}\big(p_{t,c},\, y_{t,c}\big)$$

```python
import numpy as np
# Illustrative toy: RFCx-style partial labels. 1 = true positive box,
# 0 = false positive box, nan = nobody checked this species at this time.
y = np.array([[1, np.nan, np.nan],
              [np.nan, 0, np.nan],
              [np.nan, np.nan, np.nan]])
p = np.array([[.80, .30, .10],
              [.20, .40, .05],
              [.60, .10, .02]])
bce = -(np.nan_to_num(y) * np.log(p) + (1 - np.nan_to_num(y)) * np.log(1 - p))
mask = ~np.isnan(y)
print("cells with a label:", mask.sum(), "of", mask.size)
print("masked loss  :", round(bce[mask].mean(), 3))
print("naive loss   :", round(bce.mean(), 3), "(unknown cells treated as 0)")
```

```console
cells with a label: 2 of 9
masked loss  : 0.367
naive loss   : 0.279 (unknown cells treated as 0)
```

The naive number is lower, and that is the trap: it averages seven claims nobody made, including "the 0.60 bottom-left is wrong", which may be a real unboxed call. Watercooled applied BCE "only for the parts with provided labels", then filled masked cells with stage-1 predictions at weight 0.5. [Chris Deotte](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb) (9th) wrote it as 24 labels plus 24 masks; [RNA](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup) (10th) called it an "agnostic loss". Selim Seferbekov (2nd) went from "0.86 on TP/FP alone" to "0.96x" with soft pseudo-label rounds, warning that rounds without sampling labelled crops made the "score decreases after 2 or 3 rounds" ([writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution)).

Freesound 2019 had noisy labels instead: a large metadata-tagged set beside a small curated one. Ruslan Baikulov (1st) used BCE on curated and Lsoft (a loss blending the given label with the model's own prediction) at β 0.7 on noisy ([thread](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924)); Vasiliy Kotov (RFCx 21st) later measured Lsoft at 0.912 to 0.915 against BCE at 0.895 to 0.900 ([writeup](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/vasiliy-kotov-21st-place-solution-fp-co-teaching-w)). Kuaiyu (11th, Freesound 2019) compared noisy-label losses: BCE 0.669, weighted BCE 0.678, loss masking 0.666, bootstrapping 0.658 ([thread](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344)). Only gentle down-weighting beat the baseline.

## 9. Softmax on multi-label data: the 2024 surprise

BirdCLEF is scored per species, so binary cross-entropy with a sigmoid per species looks obvious. Team Kefir argued "Train data is effectively single-label among 182 classes", trained softmax cross-entropy (species compete for one unit of probability), and switched to sigmoid at inference. They called BCE "significantly worse results than CE".

![Reported scores for softmax training: BirdCLEF 2024 1st place sigmoid read-out after softmax training, private 0.544028 to 0.588338; BirdCLEF+ 2025 11th place BCE to CE, 0.83 to 0.88](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-12.webp)

The read-out switch alone moved private from 0.544028 to 0.588338 (+0.044310). Our reading: a focal recording really is one bird, so softmax gives a cleaner gradient, while sigmoid at test time lets several species score high together. In 2025 it went mainstream: Babych found CE "a bit better" than BCE or focal; [Baiph](https://www.kaggle.com/competitions/birdclef-2025/writeups/baiph-11th-solution) (11th) reported "0.83 to 0.88"; [lhwcv](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) (10th) ranked "SED + CE > SED + FocalBCE > CNN + FocalBCE > CNN + CE". The dissent: Dylan Liu (4th, 2025) saw CE win on CV but go "significantly worse" on the leaderboard, and used a pairwise soft-AUC loss instead ([writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution)).

## 10. The evidence table

The 71 rows below are every team in the series' writeup banks that reported a pooling head, a frame loss or a label treatment from this post. Abbreviations: MLSP13 and NIPS4B13 (2013 bird contests), TFS18 (TF Speech), FS18/FS19 (Freesound), CB20 (Cornell), RFCx21, BC21 to BC26 (BirdCLEF, BirdCLEF+). Ranks are private.

| Comp. | Team (rank) | What they did | Reported effect |
|---|---|---|---|
| MLSP13 | Maxim Milakov (4) | 32 frame outputs, max pooled | no delta reported; private 0.94134 |
| NIPS4B13 | les bricoleurs (2) | window copies of clip label, mean | private 0.905 to 0.91 |
| NIPS4B13 | Luca Massaron (10) | frame model, smoothed, then max | no delta reported |
| TFS18 | Thomas O'Malley (2) | max over time; softmax | no delta reported |
| TFS18 | Little Boat (3) | max plus average pooling | no delta reported |
| FS18 | Cochlear.ai (1) | softmax CE; mask high-loss noisy clips | CV accuracy about +1 point |
| FS18 | Dorfer CPJKU (2) | average over 41 class maps | beat FC head, no number |
| FS18 | Emilia_NTU (5) | smoothing ε from U(0.1, 0.3) | public 0.941, best single |
| FS19 | Ruslan Baikulov (1) | Lsoft β 0.7 on noisy | no delta reported |
| FS19 | the art of ensemble (2) | time max, mel average; smoothing | CV gain, number "forgotten" |
| FS19 | Dmytro Danevskyi (3) | max per block; LSEP loss | LSEP about +0.015 |
| FS19 | OUmed (4) | curated and noisy heads | CV 0.829 to 0.849 |
| FS19 | Eric Bouteillon (8) | average and max concatenated | no delta reported |
| FS19 | Kuaiyu (11) | noisy-label losses compared | weighted BCE 0.678 vs 0.669 |
| FS19 | VFA (13) | window probabilities into an RNN | no delta reported |
| CB20 | Ryan Wong (1) | PANNs SED; double threshold | public 0.616, private 0.681 |
| CB20 | Niw (2) | background birds 0.3 | no delta reported |
| CB20 | Hitchcock (5) | attention head; smoothing 0.2 | no delta reported |
| CB20 | Deepでポン (6) | attention plus 0.5 frame-max loss | public 0.575 to 0.61x |
| CB20 | CP-JKU (7) | SED, fore and background BCE | no delta reported |
| CB20 | TMZ (13) | attention or max SED | public 0.582 to 0.596 |
| CB20 | Birdcall of Duty (18) | secondary loss masked | no delta reported |
| CB20 | Colibri (39) | LSE pooling; secondary 0.1 | no delta reported; private 0.622 |
| RFCx21 | Watercooled (1) | frequency mean; masked BCE | no delta reported |
| RFCx21 | Selim Seferbekov (2) | masked BCE, soft PL rounds | 0.86 to 0.96x |
| RFCx21 | SidChin (3) | plain CNN, GeM | no delta reported; public 0.970 |
| RFCx21 | birdcall revenge (5) | clip train, frame predict | private 0.865 to 0.951 |
| RFCx21 | Beluga & Peter (7) | SED attention head | PL 0.950 to 0.96x |
| RFCx21 | SHINO (8) | SED, frame max | no delta reported; private 0.963 |
| RFCx21 | Chris Deotte (9) | 24 labels plus 24 masks | 0.921 to 0.958 |
| RFCx21 | RNA (10) | unknown labels excluded | better, no number |
| RFCx21 | Vasiliy Kotov (21) | Lsoft β 0.7 vs BCE | 0.912 to 0.915 vs 0.895 to 0.900 |
| RFCx21 | Victor Zaguskin (38) | FP masked; TP smoothed 0.2 | no delta reported |
| BC21 | Dr.北村 team (1) | labels times call probability | CV 0.833286 to 0.837063 |
| BC21 | new baseline (2) | GeM; mean plus attention | no delta reported |
| BC21 | Shiro (3) | segment attention; smoothing 0.05 | no delta reported |
| BC21 | Third time's the charm (4) | clip plus 0.5 frame-max | double threshold 0.03 |
| BC21 | Kramarenko (5) | clip and frame-max averaged | SED +1% |
| BC21 | Jan Schlüter (12) | log-mean-exp pooling | max read-out 0.773 to 0.778 |
| BC21 | Naoism (18) | secondary masked under mixup | no delta reported |
| BC21 | CSB (76) | secondary 0.5 | 0.7 or 0.995 "same" |
| BC22 | KDL (1) | frame max, centre 5 s of 15 s | no delta reported |
| BC22 | UEMU & slime (3) | secondary 0.5; 2-way loss | no clean delta |
| BC22 | shinmura0 (6) | clipwise only; smoothing 0.1 | no clean delta |
| BC22 | Iafoss (7) | sharpened attention read-out | no delta reported |
| BC22 | BirdsStandWithUkraine (13) | AutoPool; softmax CE, smoothing 0.1 | no delta reported |
| BC22 | Kinosuke (43) | 2-way loss; secondary added | mixed, 0.7025 to 0.7053 |
| BC23 | Volodymyr (1) | 0.75 attention, 0.25 frame max | "marginal improvements" |
| BC23 | griffith (2) | centre 5 s of 10 s; CE then BCE | no delta reported |
| BC23 | adsr (3) | attention over frequency | private 74.002 to 74.246 |
| BC23 | anonamename (6) | secondary 0.4 to 0.5; smoothing 0.01 | no delta reported |
| BC23 | MSU+YSDA+HSE (7) | per-class attention queries | private 0.7471 to 0.75151 |
| BC23 | Hyeongchan Kim (24) | plus 0.5 frame-max loss | private 0.73604 to 0.73641 |
| BC24 | Team Kefir (1) | softmax CE, sigmoid read-out | private 0.544028 to 0.588338 |
| BC24 | adsr (2) | GeM; secondary 1.0 | no delta reported |
| BC24 | NVBird (3) | secondary loss times 0 | LB about +0.01 |
| BC24 | Team Cerberus (4) | attention and SED heads | no delta reported |
| BC25 | Nikita Babych (1) | GeM freq SED; CE; secondary 1 | 5 s 0.842 to 20 s 0.872 |
| BC25 | vialactea (2) | secondary 1.0; smoothing 0.005 | no delta reported |
| BC25 | Dylan Liu (4) | SED, soft-AUC loss | 0.850 to 0.901 |
| BC25 | Takoi (6) | clip BCE plus frame-max | no clean delta |
| BC25 | lhwcv (10) | SED with CE | ranked best of four |
| BC25 | Baiph (11) | BCE to CE | 0.83 to 0.88 |
| BC26 | Nikita Babych (1) | attention SED; CE fine-tune | no delta reported |
| BC26 | tennogh (2) | average-pool SED; GeM hurt | no delta reported |
| BC26 | kapenon (3) | hard secondary; smoothing 0.005 / 0.05 | no delta reported |
| BC26 | Yannan Chen (9) | clip plus frame-max BCE | no delta reported |
| BC26 | Bobbing Redstart (12) | asymmetric loss, extra data | private 0.917 to 0.940 |
| BC26 | Tucker Arrants (25) | mean, max, attention mixed | no delta reported |
| BC26 | RB, AK, S (27) | positive-only masked PL | no delta reported |
| BC26 | Mehmet Özer (127) | clip plus frame-max; smoothing | smoothing "slight degradation" |

Recounted by competition: frame or window predictions pooled to a clip score in **12 of 13** (all but TF Speech, whose clips were one second); attention pooling in **8 of 13**, every competition from Cornell 2020 on; label smoothing in **9 of 13**; secondary labels as targets, masked losses and softmax CE in **7 of 13** each; the frame-max loss in **6 of 13**.

![Technique matrix: 7 label and head techniques by 13 competitions, filled where a team reported it, with N of 13 recounted per row](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-13.webp)

## 11. Where it won, where it failed

**Won.** SED with attention became the default the year the train/test gap appeared (Cornell 2020's 1st, 5th and 6th places), and frame read-outs gained every time they were measured against a clip score.

**Failed, and who said so.**

- *SED on short crops.* Synergy (2023 9th) listed SED under failures; Common Kestrel (2022 5th) "could not make it past 0.72"; Hiraiwa (RFCx 16th) "couldn't break 0.90"; Team Kefir won 2024 with plain backbones, rejecting SED as slower and worse.
- *Attention that overfits.* Birdcall of Duty (Cornell 18th) reported "severe overfitting" with the PANNs attention head; tezdhar (2021 9th) found "simple sum/mean" best.
- *Nocall as a class.* Niw said it "didn't help much"; Kefir saw no public gain; Birdcall of Duty called it "probably the most important single improvement".
- *Focal loss.* Lovely Bird (2022 70th): "Both CV and LB have dropped"; atfujita (2023 4th) listed it as a failure; yet UEMU & slime's focal SED ensemble beat their BCE one.
- *Removing every uncertain frame.* vialactea (2025 2nd) found skipping non-vocal windows "actually reduced LB"; finally not overfitting (2025 9th): "removing all the human voice will hurt".

## 12. How to choose

![Decision guide: if labels carry time, mask the unlabelled cells; if the target is short relative to the clip, use an SED head with attention and a frame-max loss; if clips are single-species, train softmax CE; then set secondary weight and smoothing](/imgs/blogs/kaggle-audio-weak-labels-and-sed-heads-14.webp)

1. **Do any labels say when?** Train a frame head and mask unlabelled cells; fill them later with pseudo labels at reduced weight (Watercooled used 0.5).
2. **Is the sound short relative to the input?** Bird calls in 20 to 30-second crops: SED with attention, a frame-max loss at 0.5 to 1.0, frame read-out at inference. One-second keywords or dense everyday sounds: a CNN with max, or max plus mean, pooling.
3. **Are training clips one species?** Try softmax CE in training and sigmoid at inference, validated on soundscape-like data.
4. **Secondary labels.** Long crops: start at 0.3 to 0.5. Five-second crops: mask them.
5. **Smoothing.** 0.0025 to 0.01 on human labels, 0.05 to 0.1 on noisy or pseudo labels; skip it when targets are already soft.

Next: [*Pseudo-labelling and distillation for audio*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation) fills the masks; [*The audio augmentation playbook*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook) covers mixup labels. For the six-year view, see [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes).

## References

### Competitions and series posts

- [MLSP 2013](https://www.kaggle.com/competitions/mlsp-2013-birds), [NIPS4B 2013](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013), [TF Speech](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge), [Freesound 2018](https://www.kaggle.com/competitions/freesound-audio-tagging), [Freesound 2019](https://www.kaggle.com/competitions/freesound-audio-tagging-2019), [Cornell](https://www.kaggle.com/competitions/birdsong-recognition), [RFCx](https://www.kaggle.com/competitions/rfcx-species-audio-detection), BirdCLEF [2021](https://www.kaggle.com/competitions/birdclef-2021), [2022](https://www.kaggle.com/competitions/birdclef-2022), [2023](https://www.kaggle.com/competitions/birdclef-2023), [2024](https://www.kaggle.com/competitions/birdclef-2024), [2025](https://www.kaggle.com/competitions/birdclef-2025), [2026](https://www.kaggle.com/competitions/birdclef-2026)
- Series posts: [2013 contests](/blog/machine-learning/learn-from-kaggle/kaggle-2013-whale-and-bird-challenges-solutions), [Speech Commands](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions), [Freesound 2018](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions), [Freesound 2019](/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions), [Cornell](/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions), [RFCx](/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions), BirdCLEF [2021](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions), [2022](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2022-solutions), [2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions), [2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions), [2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions), [five-year synthesis](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes), [orientation](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work), [representing sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [From waveform to picture: audio front ends on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-audio-front-ends-mel-pcen-cqt)
- [Pseudo-labelling and distillation for audio](/blog/machine-learning/learn-from-kaggle/kaggle-audio-pseudo-labeling-and-distillation)
- [The audio augmentation playbook](/blog/machine-learning/learn-from-kaggle/kaggle-audio-augmentation-playbook)

### Writeups by competition and rank

- MLSP13: [Milakov (4)](https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29092). NIPS4B13: [solutions thread](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383), [les bricoleurs (2)](https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections); Massaron (10) via the NIPS4B proceedings, linked from the 2013 post
- TFS18: [O'Malley (2)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715), [Little Boat (3)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722)
- FS18: Cochlear.ai (1), Dorfer (2) and Emilia_NTU (5) via their DCASE 2018 reports, linked from the Freesound 2018 post
- FS19: [Baikulov (1)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924), [the art of ensemble (2)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815), [Danevskyi (3)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97926), [OUmed (4)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440), [Bouteillon (8)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382), [Kuaiyu (11)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344), [VFA (13)](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95429)
- CB20: [Wong (1)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution), [Niw (2)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution), [Hitchcock (5)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution), [Deepでポン (6)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts), [CP-JKU (7)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/cp-jku-three-geese-and-a-gan-7th-place-solution-wr), [TMZ (13)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest), [Birdcall of Duty (18)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-), [Colibri (39)](https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public)
- RFCx21: [Watercooled (1)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution), [Seferbekov (2)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution), [SidChin (3)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution), [birdcall revenge (5)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat), [Beluga & Peter (7)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter), [SHINO (8)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/shino-8th-place-solution), [Deotte (9)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb), [RNA (10)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup), [Kotov (21)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/vasiliy-kotov-21st-place-solution-fp-co-teaching-w), [Zaguskin (38)](https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/victor-zaguskin-38-place-writeup-image-classificat)
- BC21: [Dr.北村 team (1)](https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution), [new baseline (2)](https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution), [Shiro (3)](https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission), [Third time's the charm (4)](https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution), [Kramarenko (5)](https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution), [tezdhar (9)](https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution), [Schlüter (12)](https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot), [Naoism (18)](https://www.kaggle.com/competitions/birdclef-2021/discussion/243671), [CSB (76)](https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda)
- BC22: [KDL (1)](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet), [UEMU & slime (3)](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution), [Common Kestrel (5)](https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution), [shinmura0 (6)](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop), [Iafoss (7)](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution), [BirdsStandWithUkraine (13)](https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s), [Ari + Enzo (17)](https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0-), [Kinosuke (43)](https://www.kaggle.com/competitions/birdclef-2022/writeups/kinosuke-44th-place-solution)
- BC23: [Volodymyr (1)](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y), [griffith (2)](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-), [adsr (3)](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-), [atfujita (4)](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation), [anonamename (6)](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c), [MSU+YSDA+HSE (7)](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d), [Synergy (9)](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble), [LeonShangguan (10)](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution), [Overfitted! (18)](https://www.kaggle.com/competitions/birdclef-2023/writeups/18th-place-solution-sed-with-attention), [Hyeongchan Kim (24)](https://www.kaggle.com/competitions/birdclef-2023/writeups/hyeongchan-kim-24th-place-solution-pre-training-si)
- BC24: [Team Kefir (1)](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution), [adsr (2)](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution), [NVBird (3)](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution); Team Cerberus (4) linked from the 2024 post
- BC25: [Babych (1)](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n), [vialactea (2)](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab), [Dylan Liu (4)](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution), [Takoi (6)](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution), [finally not overfitting (9)](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution), [lhwcv (10)](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution), [Baiph (11)](https://www.kaggle.com/competitions/birdclef-2025/writeups/baiph-11th-solution)
- BC26: [Babych (1)](https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati), [tennogh (2)](https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a), [kapenon (3)](https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution), [Yannan Chen (9)](https://www.kaggle.com/competitions/birdclef-2026/writeups/private-9th-public-2nd-solution), [Bobbing Redstart (12)](https://www.kaggle.com/competitions/birdclef-2026/writeups/12th-place-solution-mixmax-regularization), [Win or lose? (18)](https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-18th-place-solution-ensemble-is-all), [Tucker Arrants (25)](https://www.kaggle.com/competitions/birdclef-2026/writeups/26th-place-solution), [RB, AK, S (27)](https://www.kaggle.com/competitions/birdclef-2026/writeups/listen-to-the-pantanal), [Mehmet Özer (127)](https://www.kaggle.com/competitions/birdclef-2026/writeups/135th-place-solution-efficientnet-b0-sed-perch)

### Code

- [kaerunantoka, BirdCLEF 2022 notebook with `BCEFocal2WayLoss`](https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0); [PANNs code](https://github.com/qiuqiangkong/audioset_tagging_cnn)

### Papers and other sources

- Kong et al., [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](https://arxiv.org/abs/1912.10211) (2020), source of the decision-level attention SED head
- McFee, Salamon, Bello, [Adaptive pooling operators for weakly labeled sound event detection](https://arxiv.org/abs/1804.10070) (2018), the auto-pool family between mean and max
- Fonseca et al., [Audio tagging with noisy labels and minimal supervision](https://arxiv.org/abs/1906.02975) (2019), the Freesound 2019 task paper
