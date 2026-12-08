---
title: "Kaggle TensorFlow Speech Recognition Challenge: the words that were not on the list"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "All 14 published writeups from the 2018 TensorFlow Speech Recognition Challenge, explained from the sound up: why the hard part was the silence and unknown classes, how the top three taught their models the test distribution with guarded pseudo-labels, volume tricks and two semi-supervised schemes, and how a typo that counted one model twice produced the winning file."
tags: ["kaggle", "audio", "speech", "learn-from-kaggle", "competition", "keyword-spotting", "pseudo-labeling", "spectrogram", "data-augmentation", "ensembling", "domain-shift"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** The TensorFlow Speech Recognition Challenge (November 2017 to January 16, 2018, 1,313 teams, USD 25,000) asked for one label per one-second clip: ten command words, plus `silence` and `unknown`. Ten of the twelve labels were the easy part. Validation accuracy sat at 0.95 to 0.97 while the leaderboard sat near 0.86 to 0.88, because the test set had new speakers, new "unknown" words and silence that sounded nothing like the training silence. The top three answered the same way: **learn the test distribution from the test clips themselves.** Heng-Ryan-See won at 0.91060 with about 30 convnets and a pseudo-label loop that only accepted a new model if it beat the old one on both validation and leaderboard. Their winning file contained a bug: one model was listed twice. Second place finished 0.00012 behind with one carefully shaped CNN. **The lesson:** when train and test disagree, the classes you were told least about decide the ranking.

![Recipe strip for the 1st place solution](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-2.webp)

The strip above is the series' recipe frame: six slots, from how the sound enters the model to how predictions leave it, filled with the winner's choices. Every competition post in this series fills the same six slots. This one sits in 2018, when convolutional networks on spectrograms took over keyword spotting and the fight moved from "which network" to "which data".

New to spectrograms? Two primers do the groundwork: [waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals). The competition format itself is covered in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), and the series orientation, [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work), ships in this wave.

One correction first: this competition is sometimes remembered for a test-set leak, but **no writeup or forum thread documents one**. The real stories are a domain shift, test-set pseudo-labelling (allowed by the rules), synthetic padding clips in the test set, a "good bug" in the winning file, and a team removed from 4th place for breaking the merge rules.

## 1. The task by ear

Picture a smart speaker on a kitchen counter. It does not transcribe what you say; it listens for a handful of commands, and for everything else decides "not for me" or "nobody spoke". That is **keyword spotting**: classify a short clip into a small, fixed vocabulary, with a reject option.

Google Brain's Speech Commands team (Pete Warden's group) released the dataset this competition was built on: 64,727 one-second clips, recorded at 16 kHz (16,000 numbers per second, each one the air pressure at an instant), sorted into 30 folders by the word spoken. A separate `_background_noise_` folder held a few long recordings of background noise. The data is CC BY 4.0 and is described in [Warden's Speech Commands paper](https://arxiv.org/abs/1804.03209).

![Sound card: clean training clip of yes beside a noisy, late test clip from a new voice; synthetic, redrawn](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-1.webp)

A **spectrogram** is a picture of sound: time runs left to right, pitch bottom to top, and darker means louder. A spoken "yes" is a few dark horizontal bands (the vowel) and then a high hiss (the "s"). On the left, a training clip: word in the middle, quiet room. On the right, a test clip: a new voice, the word late, noise everywhere. The inset is the case that decided the competition: a word that appears in no training folder at all.

### Twelve labels from thirty folders

The submission format did not use the 30 folder names. It used twelve labels.

![Thirty word folders collapse into twelve labels, plus test-only words](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-3.webp)

Ten folders are the commands: `yes, no, up, down, left, right, on, off, stop, go`. The other twenty words collapse into one label, `unknown`. And `silence` has **no training folder**: you cut one-second slices out of the noise recordings. Two of the twelve labels are not words but *the absence of a command*, and the training set only sketches each.

Heng, from the winning team, put it plainly in his pre-deadline thread: "There are 10 class and 2 background class 'silence' and 'unknown'. Note that there are no 'silence' train samples and 'unknown' train samples is not exactly the same as that of LB set." His teammate See found the sharpest version of the problem: the test set contained words like "learn", "follow" and "backward" that were never released for training, and "'backward' is constantly classified as 'left', 'follow' as 'off'". Those are **unknown unknowns**: words you must reject without ever having heard them.

| Label group | Training data | What the test set held |
|---|---|---|
| 10 commands | one folder each, many speakers | new speakers, often off-centre and noisy |
| `unknown` | 20 released words ("known unknowns") | those 20 plus unreleased words ("unknown unknowns") |
| `silence` | none; cut from the noise recordings | real room silence and noise of unknown kinds |

### What the rules allowed

The prize pool was USD 25,000: USD 8,000, 6,000 and 3,000 for places 1 to 3, plus a USD 8,000 Special TensorFlow Prize for a model under 5,000,000 bytes running in under 200 ms on a Raspberry Pi 3. Teams had 5 submissions a day. The test set had "150,000+ files", "not all" scored. Unsupervised use of the test set was allowed (a competitor relayed the host's answer in [topic 43599](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/43599); we have not seen the host's own words). Hand-labelling test clips was not.

## 2. What made it hard: the leaderboard was a different country

![Validation accuracy 0.95 to 0.97 versus leaderboard 0.86 to 0.88, and three causes](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-5.webp)

Heng's numbers: on the standard validation split his models reached accuracy "0.95 to 0.97", while single models scored around 0.86 to 0.88 on the leaderboard. "The main challenge is dealing with data domain shift, i.e. 'train+validation data' and 'LB data' are different. Why? the gap between validation score and LB score is large (12% to 8%)." **Domain shift** means the data you test on was drawn from a different distribution than the data you trained on, so a model can be excellent at the exam it practised for and mediocre at the real one.

Three causes are visible in the writeups, drawn in the figure above:

1. **New speakers.** The Data page said "the majority of commands in the test data were from subjects not seen in train", so every test voice was a stranger.
2. **New unknowns.** The test set's `unknown` class included unreleased words, so no amount of training on the twenty known ones covered it.
3. **Padding clips.** sjv, from the 5th-place team, explained in [topic 44234](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/44234) why hand-labelling 200 test clips is "not an accurate sampling of the test distribution because they add synthetic data to prevent hand-labeling." Part of the 150,000-plus files were filler that was never scored.

High Five (4th) added: "CV score did not correlate with public LB. Usually, increasing CV score was leading to decreasing LB score." When cross-validation points the wrong way, the only honest signal left is the test distribution itself, which is why three of the top four teams trained on test clips with predicted labels.

## 3. The metric on a toy example

The score was "Multiclass Accuracy, which is simply the average number of observations with the correct label". Each scored clip counts once, whatever its class.

![Accuracy worked on ten toy clips, and the top three private scores on a number line](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-4.webp)

Work the toy above by hand (illustrative clips, not competition data). Ten clips; eight are labelled correctly. The two misses are the two unknown unknowns: "follow" predicted as `off` and "backward" predicted as `left`. Accuracy is 8 / 10 = 0.80. Every confident mistake on a word outside the list costs exactly as much as missing an easy "yes".

Now the bottom panel. The private top three were 0.91060, 0.91048 and 0.91013: gaps of 0.00012 and 0.00035. Sukjae Cho of Gold Gazua (9th) looked at the minimum gap between adjacent ranks in [topic 47632](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47632): ".00011. I guess this is one word difference." On his reading, first and second place were about one clip apart. Kaggle breaks exact ties by submission time.

## 4. The scorecard

Fourteen writeups exist for this competition (thirteen text writeups and one code-only repository, from ranks 1 to 247). We found them by reading all 186 forum topic titles and the full text of 30 threads. **14 writeups found, all covered below.** Ranks 6 (S4) and 8 (VAZ) published no writeup; ranks 21 and 64 take their places among the ten detailed sections.

| Rank | Team | Private | Public rank (score) | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | Heng-Ryan-See | 0.91060 | 4 (0.90296) | ~30 CNNs on wave, log-mel, MFCC | guarded test pseudo-labels; square-root ensemble | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728) |
| 2 | Thomas O'Malley | 0.91048 | 1 (0.90789) | one asymmetric 2D CNN, 120 log-mels | peak-window volume, VTLP, time stretch | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715) |
| 3 | Little Boat | 0.91013 | 3 (0.90515) | 10 CNNs (ResNet, SENet, DenseNet, VGG) | two semi-supervised schemes on test | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722) |
| 4 | high five | 0.90931 | 2 (0.90625) | CNN/RNN zoo on 6 front ends + stacking | silence trick, "double words" unknowns | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674) |
| 5 | 은주니(ttagu99) & sjv | 0.90896 | 10 (0.90049) | 1D CNNs on raw wave | residual 1D stages | [code only](https://github.com/ttagu99/speech_recognition) |
| 6 | S4 | 0.90825 | 7 (0.90104) | InceptionResNetV2 on mel | time dilation | no writeup |
| 7 | GREAT@SHU | 0.90790 | 5 (0.90241) | VGG11 on log-mel | waveform mixup, distillation | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730) |
| 8 | VAZ | 0.90649 | 11 (0.89994) | not published | not published | no writeup |
| 9 | Gold Gazua | 0.90637 | 8 (0.90076) | 1D conv + VGG on mel | heavy noise, listening to errors | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47618) |
| 10 | but | 0.90532 | 6 (0.90241) | CIFAR-10 networks on small mel images | mel mixup, 30-model ensemble | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/48546) |

The public leader finished 2nd, the public 4th won, and the public 10th rose to 5th: at about one clip per place, a photo finish.

One team is missing from this table by design. A team called "Eureka!" wrote in [topic 47614](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47614) that "we were 4th place and we are removed from the LB" over a merge-rule breach: their own [topic 47162](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47162) admits "we commit more than 275 submissions (308 submissions)" and help from a non-member. The final board above already excludes them.

## 5. The winner: Heng-Ryan-See, and a loop that only lets good labels in

Heng wrote: "I am not familiar with speech recognition or audio processing ... So I focus on the data instead. I used the simplest approach, create train data from the LB set." His own models were "weak in the range of 0.86"; Ryan Sun's and See's were "stronger, in the range of 0.88". Ryan's part was never published.

### Intuition: let the test set teach you its accent

Imagine learning a language from textbook recordings, then moving to a city with a strong accent. You adapt by listening to locals, guessing what they said, and keeping only the guesses you are sure of. That is **pseudo-labelling**: run the model on unlabelled test clips, treat confident predictions as true labels, and retrain on train plus those clips. Wrong guesses become wrong lessons, so Heng added a guard that refuses a round unless it measurably helps.

<figure class="blog-anim">
<svg viewBox="0 0 860 500" role="img" aria-label="One guarded pseudo-label round from the first place team: model M scores test clips, only confident clips pass the thresholds into P, model N trains on train plus P, and N is kept only if it beats M on both validation and leaderboard" style="width:100%;height:auto;max-width:860px">
<style>
.p1-t{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.p1-s{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.p1-c{font:600 13px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.p1-box{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.p1-bg{fill:var(--border,#d1d5db)}
.p1-bar{fill:var(--text-secondary,#6b7280);transform-box:fill-box;transform-origin:left center}
.p1-tick{stroke:var(--accent,#6366f1);stroke-width:2.5}
.p1-hl{fill:none;stroke:var(--accent,#6366f1);stroke-width:3}
.p1-acc{fill:var(--accent,#6366f1)}
.p1-accbox{fill:none;stroke:var(--accent,#6366f1);stroke-width:2.5}
.p1-fail{opacity:.25}
.p1-pass{transform:translateY(190px)}
@keyframes p1-grow{0%{transform:scaleX(0)}15%,100%{transform:scaleX(1)}}
@keyframes p1-tk{0%,18%{opacity:0}25%,100%{opacity:1}}
@keyframes p1-hlk{0%,28%{opacity:0}35%,100%{opacity:1}}
@keyframes p1-fade{0%,28%{opacity:1}35%,100%{opacity:.25}}
@keyframes p1-move{0%,40%{transform:translateY(0)}55%,100%{transform:translateY(190px)}}
@keyframes p1-n{0%,58%{opacity:0}66%,100%{opacity:1}}
@keyframes p1-v{0%,70%{opacity:0}77%,100%{opacity:1}}
@keyframes p1-l{0%,79%{opacity:0}86%,100%{opacity:1}}
@keyframes p1-ok{0%,88%{opacity:0}94%,100%{opacity:1}}
.p1-a-bar{animation:p1-grow 18s ease-out infinite}
.p1-a-tk{animation:p1-tk 18s ease-in-out infinite}
.p1-a-hl{animation:p1-hlk 18s ease-in-out infinite}
.p1-a-fade{animation:p1-fade 18s ease-in-out infinite}
.p1-a-move{animation:p1-move 18s ease-in-out infinite}
.p1-a-n{animation:p1-n 18s ease-in-out infinite}
.p1-a-v{animation:p1-v 18s ease-in-out infinite}
.p1-a-l{animation:p1-l 18s ease-in-out infinite}
.p1-a-ok{animation:p1-ok 18s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.p1-a-bar,.p1-a-tk,.p1-a-hl,.p1-a-fade,.p1-a-move,.p1-a-n,.p1-a-v,.p1-a-l,.p1-a-ok{animation:none}}
</style>
<text class="p1-t" x="20" y="26">One guarded pseudo-label round (Heng-Ryan-See, 1st; confidences illustrative)</text>
<rect class="p1-box" x="20" y="48" width="140" height="56" rx="8"/>
<text class="p1-t" x="32" y="72">model M</text>
<text class="p1-s" x="32" y="92">trained on T</text>
<text class="p1-s" x="180" y="44">L = leaderboard (test) clips, M's guess and confidence c</text>
<g class="p1-pass p1-a-move">
<rect class="p1-box" x="180" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="216" y="76">yes</text>
<rect class="p1-bg" x="180" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="180" y="94" width="66" height="10"/>
<line class="p1-tick p1-a-tk" x1="238" y1="90" x2="238" y2="108"/>
<text class="p1-s" x="216" y="124" text-anchor="middle">c 0.92</text>
<rect class="p1-hl p1-a-hl" x="177" y="51" width="78" height="40" rx="7"/>
</g>
<g class="p1-pass p1-a-move">
<rect class="p1-box" x="262" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="298" y="76">silence</text>
<rect class="p1-bg" x="262" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="262" y="94" width="45" height="10"/>
<line class="p1-tick p1-a-tk" x1="298" y1="90" x2="298" y2="108"/>
<text class="p1-s" x="298" y="124" text-anchor="middle">c 0.62</text>
<rect class="p1-hl p1-a-hl" x="259" y="51" width="78" height="40" rx="7"/>
</g>
<g class="p1-fail p1-a-fade">
<rect class="p1-box" x="344" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="380" y="76">left</text>
<rect class="p1-bg" x="344" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="344" y="94" width="51" height="10"/>
<line class="p1-tick p1-a-tk" x1="402" y1="90" x2="402" y2="108"/>
<text class="p1-s" x="380" y="124" text-anchor="middle">c 0.71</text>
</g>
<g class="p1-pass p1-a-move">
<rect class="p1-box" x="426" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="462" y="76">unknown</text>
<rect class="p1-bg" x="426" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="426" y="94" width="40" height="10"/>
<line class="p1-tick p1-a-tk" x1="462" y1="90" x2="462" y2="108"/>
<text class="p1-s" x="462" y="124" text-anchor="middle">c 0.55</text>
<rect class="p1-hl p1-a-hl" x="423" y="51" width="78" height="40" rx="7"/>
</g>
<g class="p1-pass p1-a-move">
<rect class="p1-box" x="508" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="544" y="76">go</text>
<rect class="p1-bg" x="508" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="508" y="94" width="62" height="10"/>
<line class="p1-tick p1-a-tk" x1="566" y1="90" x2="566" y2="108"/>
<text class="p1-s" x="544" y="124" text-anchor="middle">c 0.86</text>
<rect class="p1-hl p1-a-hl" x="505" y="51" width="78" height="40" rx="7"/>
</g>
<g class="p1-fail p1-a-fade">
<rect class="p1-box" x="590" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="626" y="76">off</text>
<rect class="p1-bg" x="590" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="590" y="94" width="35" height="10"/>
<line class="p1-tick p1-a-tk" x1="648" y1="90" x2="648" y2="108"/>
<text class="p1-s" x="626" y="124" text-anchor="middle">c 0.48</text>
</g>
<g class="p1-fail p1-a-fade">
<rect class="p1-box" x="672" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="708" y="76">unknown</text>
<rect class="p1-bg" x="672" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="672" y="94" width="30" height="10"/>
<line class="p1-tick p1-a-tk" x1="708" y1="90" x2="708" y2="108"/>
<text class="p1-s" x="708" y="124" text-anchor="middle">c 0.41</text>
</g>
<g class="p1-pass p1-a-move">
<rect class="p1-box" x="754" y="54" width="72" height="34" rx="6"/>
<text class="p1-c" x="790" y="76">stop</text>
<rect class="p1-bg" x="754" y="94" width="72" height="10"/>
<rect class="p1-bar p1-a-bar" x="754" y="94" width="68" height="10"/>
<line class="p1-tick p1-a-tk" x1="812" y1="90" x2="812" y2="108"/>
<text class="p1-s" x="790" y="124" text-anchor="middle">c 0.95</text>
<rect class="p1-hl p1-a-hl" x="751" y="51" width="78" height="40" rx="7"/>
</g>
<text class="p1-s" x="180" y="152">tick = threshold: known words need c &gt; 0.8, silence and unknown need c &gt; 0.5</text>
<rect class="p1-box" x="176" y="232" width="660" height="122" rx="10"/>
<text class="p1-t" x="190" y="343">P = clips that passed, with M's labels (target label noise under about 10%)</text>
<g class="p1-a-n">
<rect class="p1-box" x="20" y="250" width="140" height="56" rx="8"/>
<text class="p1-t" x="32" y="274">model N</text>
<text class="p1-s" x="32" y="294">trains on T + P</text>
</g>
<text class="p1-t" x="20" y="390">Acceptance test: keep N only if it beats M on both</text>
<g class="p1-a-v">
<rect class="p1-box" x="20" y="404" width="230" height="40" rx="8"/>
<text class="p1-t" x="34" y="429">V (validation): N &gt; M</text>
<circle class="p1-acc" cx="232" cy="424" r="7"/>
</g>
<g class="p1-a-l">
<rect class="p1-box" x="270" y="404" width="250" height="40" rx="8"/>
<text class="p1-t" x="284" y="429">L (leaderboard): N &gt; M</text>
<circle class="p1-acc" cx="502" cy="424" r="7"/>
</g>
<g class="p1-a-ok">
<rect class="p1-accbox" x="540" y="400" width="140" height="48" rx="10"/>
<text class="p1-t" x="560" y="430">accept N</text>
</g>
<text class="p1-s" x="700" y="420">otherwise: change</text>
<text class="p1-s" x="700" y="438">thresholds, retry</text>
<text class="p1-s" x="20" y="484">T = train set, V = validation set, L = leaderboard (test) clips, P = accepted pseudo-labels</text>
</svg>
<figcaption>One pseudo-label round: M scores the test clips, only clips above their threshold drop into P, N trains on T plus P, and N is kept only if it beats M on both V and L. With reduced motion the figure rests on the final accept frame.</figcaption>
</figure>

### Mechanism: the acceptance test

Heng wrote the loop as four lines in his [post-deadline writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728). Let T be the train set, V the validation set and L the leaderboard (test) clips:

1. M = a model trained on T.
2. P = a subset of L, labelled by M, chosen so that its label noise is under about 10%.
3. N = a model trained on T + P.
4. **Accept N only if it beats M on both V and L.** Otherwise change the thresholds ("5%, 15%, 20% etc") and try again.

The animation above plays one round. Two details make it work. First, thresholds differ by class: "for silence and unknown, they are included in pseudo-label set only if confidence c>0.5. For the known classes, we use confidence c>0.8." The background classes get the lower bar because the training set describes them worst. Second, the double check: V guards against forgetting the training distribution, L confirms movement toward the test one. Heng's earlier note explains why some noise is tolerable: "deep learning can accommodate 10 to 20% label noise if your data is large enough."

He also listened to LB clips sampled at different predicted probabilities, to learn "how does LB silence sounds like". And he fixed class balance first: with random sampling the baseline `cnn_trad_pool2_net` scored "less than 0.80 on public LB", and with **balanced class sampling** (every batch draws each class equally often) it reached 0.82.

See's side used the same idea with different selection rules: early on, keep a test clip when "my three best models agree"; later, a probability threshold, "typically pseudo_threshold=0.6", at a fixed ratio of training to pseudo data. See also trained "known unknowns" like "cat" and "bird" as their own classes and merged them into `unknown` at submission.

### The ensemble rule, and the good bug

The final file was an "ensemble of about 30 models comprise of wave, log melspectrogram, mfccs", "mostly convolution networks". Heng's averaging rule was not a plain mean: "ensemble_prob = SUM { model_prob^0.5 }". In symbols, for each class $c$ and models $m$:

$$
\text{score}(c) = \sum_{m} p_m(c)^{0.5}
$$

Why a square root? Strong models in this competition were overconfident: their probabilities were "mostly very near to 1 or zero", so "sometimes high score models does not improve when ensemble". The square root lifts small probabilities a lot (0.01 becomes 0.1) and large ones barely (0.81 becomes 0.9), so a model shouting 0.99 counts for little more than one saying 0.81, and the models that disagree get heard. Heng noted that lower powers push further toward a vote count.

![Square-root ensemble toy: counting model A twice flips the answer from unknown to left](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-6.webp)

The figure works the rule on one clip (illustrative numbers). Model A says `left` at 0.9; models B and C lean `unknown`. Under the square-root sum, `unknown` wins 2.047 to 1.944. Now list model A twice. `left` jumps to 2.892 and wins. That is exactly what happened to the winning file: "We had a bug and mistakenly used a model twice (due to typo error in code). And this model has much higher weights than the rest. This bug is our winning submission private LB 0.91060 (public LB 0.90296)." A duplicated model is just a weight of 2. It happened to be a good weight. Their best unselected file scored 0.91107 private, and Heng's reflection on choosing between them: "It is hard to make selection given only 2 decimals are revealed at the competition."

Here is the rule as a runnable toy. It is illustrative, not the team's code:

```python
# Illustrative toy, not any team's code: Heng's power-mean ensemble rule
import numpy as np

labels = ["left", "unknown"]
# one clip, three models, probabilities over two labels
probs = {
    "A": np.array([0.9, 0.1]),
    "B": np.array([0.2, 0.8]),
    "C": np.array([0.3, 0.7]),
}

def power_mean_vote(model_names, p=0.5):
    """ensemble_prob = SUM over models of prob ** p (p=1: plain sum)."""
    total = sum(probs[m] ** p for m in model_names)
    return total, labels[int(np.argmax(total))]

for p in (1.0, 0.5):
    total, winner = power_mean_vote(["A", "B", "C"], p)
    print(f"p={p}: scores={np.round(total, 3)} -> {winner}")

# the "good bug": model A listed twice by a typo
total, winner = power_mean_vote(["A", "A", "B", "C"], 0.5)
print(f"A counted twice, p=0.5: scores={np.round(total, 3)} -> {winner}")
```

```console
p=1.0: scores=[1.4 1.6] -> unknown
p=0.5: scores=[1.944 2.047] -> unknown
A counted twice, p=0.5: scores=[2.892 2.364] -> left
```

### Front ends, models and the Raspberry Pi side quest

Heng found "logmelspectrum (2d) is better than mfcc" and used the tutorial's 40x101 input. A **log-mel spectrogram** squeezes the pitch axis into 40 bands spaced the way hearing spaces them, with loudness on a log scale; **MFCC** compresses those bands again into a few coefficients for the spectrum's overall shape. Late on he found "1d wave input actually works!", and See got "similar results using log mel and raw waveform (86%-87%)". Heng also trained on reflected waves and flips; See averaged test-time augmentation (time shift, volume, time stretch).

For the special prize, See built depthwise 1D convolutions on the raw wave, about 1,250,000 weights, trained by **knowledge distillation** (a small student copies the softened outputs of the big ensemble, [Hinton et al.](https://arxiv.org/abs/1503.02531)). It "predicts the correct class for 90.8% of the private leaderboard samples and runs in roughly 80ms" on the Pi. Heng's distilled single model scored "LB 0.88 (same as the ensemble)". We found no record of who won the special prize.

### Decision log, 1st place

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| Validation 0.95 to 0.97, LB far lower: "gap ... large (12% to 8%)" | train and LB data differ (domain shift) | "create train data from the LB set" by pseudo-labelling | single models "0.87 to 0.88" once silence and unknown data are right | build the guarded pseudo-label loop |
| Random sampling scores "less than 0.80" on public LB | class mix in batches is wrong | balanced class sampling on `cnn_trad_pool2_net` | 0.82 public LB | sample classes evenly |
| "there are no 'silence' train samples"; LB unknowns differ | the test set must define the background classes | pseudo-label LB, sample at several probabilities, listen | not stated | lower thresholds for silence and unknown (c > 0.5) than for commands (c > 0.8) |
| "backward" heard as `left`, "follow" as `off` (See) | an open-set reject or extra classes could catch them | softmax thresholding; reversed words as extra classes | thresholding "didn't work"; reversed words: "neither my validation score not my leaderboard score improved" | drop both; train known unknowns as own classes, merge at submission |
| Strong models output near 0 or 1, do not help the ensemble | flatten confident votes | sum of probability^0.5 over about 30 models | not stated | ship the square-root ensemble |
| A typo listed one model twice | not stated (a bug) | not stated | private 0.91060 vs best unselected 0.91107 | selected without knowing; "hard to make selection given only 2 decimals" |

Read top to bottom: they stopped modelling speech better and started modelling the *test set* better.

## 6. Second place: Thomas O'Malley and one carefully shaped network

O'Malley led the public board and finished 0.00012 behind with essentially one architecture: "I was able to get a 90.9% private LB on a single model, but wasn't able to fully benefit from ensembling." His [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715) fits the network's shape to the data's shape.

### Time and pitch are different axes

A spectrogram is not an ordinary image: shifting a sound along time is the same word said later, while shifting it along pitch changes the sound. O'Malley: "I used 120 log-mel filterbanks for my best model. Given this, I thought it was important to create a model that treated time and frequency differently. Specifically, I didn't do any downsampling in the time domain until the very end."

![O'Malley's CNN shrinks frequency 120 to 40 to 10 to 1 while keeping time intact](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-7.webp)

The figure draws his layers on the input grid. A 7-by-3 convolution (time by pitch, 64 filters) "denoises". Pooling by 3 along frequency only gives 40 bands; a [1,7] convolution (128) and a pool of 4 leave 10; a [1,10] convolution (256, no padding) swallows frequency whole, so each time step becomes one vector of "phoneme-level features". Only then does a [7,1] convolution (512) look along time, followed by a global max pool over time, dropout and a 256-unit dense layer. The shapes 120, 40, 10, 1 follow from the pools. The final max over time asks "is the word anywhere in this second?", so a late word costs nothing.

### Peak-window volume and voice bending

His second insight was about loudness. Standardising each clip by its average volume sounds natural, "but since some keywords were longer than others, very short keywords would have a low average volume even though the part of the WAV containing the actual word could be quite loud."

![Average versus loudest-chunk volume scaling, plus time stretch and VTLP](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-8.webp)

The fix: "I took every clip, split it into 20 to 50 chunks, and then standardized the volume of the clips so that every clip had the same max chunk volume." The figure shows a short and a long word before and after. Public score: "my LB score went from 82% to 84%". Our toy version, illustrative only:

```python
# Illustrative toy, not O'Malley's code: peak-window volume standardisation
import numpy as np

def peak_window_normalise(wave, n_chunks=30, target=0.5):
    """Split the clip into chunks, find the loudest chunk (RMS), scale so it hits target."""
    chunks = np.array_split(wave, n_chunks)
    peak = max(np.sqrt(np.mean(c ** 2)) for c in chunks)
    return wave * (target / (peak + 1e-8))

def average_normalise(wave, target=0.5):
    return wave * (target / (np.sqrt(np.mean(wave ** 2)) + 1e-8))

sr = 16000
t = np.arange(sr) / sr
tone = np.sin(2 * np.pi * 220 * t)
short_word = tone * ((t > 0.45) & (t < 0.60))   # 0.15 s of speech, rest silent
long_word = tone * ((t > 0.10) & (t < 0.90))    # 0.80 s of speech

for name, w in [("short", short_word), ("long", long_word)]:
    a = average_normalise(w)
    p = peak_window_normalise(w)
    print(f"{name:5s} word peak after average-scaling: {np.abs(a).max():.2f}, "
          f"after peak-window scaling: {np.abs(p).max():.2f}")
```

```console
short word peak after average-scaling: 1.83, after peak-window scaling: 0.70
long  word peak after average-scaling: 0.79, after peak-window scaling: 0.70
```

Average scaling leaves the short word more than twice as loud as the long one; the loudest-chunk rule gives both the same peak.

Two augmentations bent the voice. **Time stretching** (playing the word faster or slower without changing pitch) "gave a boost of +1% LB". **VTLP**, vocal tract length perturbation, warps the frequency axis by a small random factor, imitating a speaker with a longer or shorter vocal tract. O'Malley applied it "when creating the weight matrix to convert a spectrogram into log mels", and it "increased my LB score +1%, and I saw the greatest benefit using the same VTLP factor within a batch" (he cited [arXiv 1707.00722](https://arxiv.org/abs/1707.00722)). His ensemble rule echoes the winner's: "vary a few parameters from the main model and average the square roots of the models' probabilities."

### Decision log, 2nd place

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| 120 log-mel bands; time and frequency mean different things | treat the axes differently | no time downsampling until a final global max pool; frequency-collapsing kernels | single model "90.9% private LB" | ship one asymmetric CNN |
| Short keywords have "a low average volume" | average-volume scaling misjudges them | scale by the loudest of 20 to 50 chunks | "LB score went from 82% to 84%" | keep peak-window scaling |
| Speakers differ in speed and voice | not stated | time stretch; VTLP with one factor per batch | +1% LB each | keep both |
| Ensembling gave little | not stated | vary parameters, average square-root probabilities | final private 0.91048 | small ensemble of variants |

Where he disagreed with the winner: no pseudo-labels, no 30-model zoo. He attacked the domain shift from the input side, making loudness, speed and voice length irrelevant. He tried the open-set paper's thresholding for unknown unknowns too: "all of my attempts actually lowered my LB score".

## 7. Third place: Little Boat and two ways to learn from the test set

Little Boat (Xiaozhou Wang) started from an honest ceiling: "My best single model was only 0.87 on public LB and ensemble of them could only barely enter 0.89." His [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722), [solution PDF and code](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution) are the most reproducible pipeline here.

The base was ten models: ResNet-9, SENet18, DenseNet121 and VGG variants on 40-band MFCC and mel (reshaped to 128 by 128), a VGG on the raw wave, and a time-only VGG on mel. Silence clips were "randomly chopping from background noise" with up to 3 noises mixed and scaled up to 200%; unknown clips were subsampled to 20%. Augmentation: volume 75% to 125%, up to 2 noises (probability 10% or 30%, up to 150% volume), random time shift.

### Two schemes, one goal

"Both techniques were used with the hope that they could learn/approximate the test distribution better (instead of 'overfitting' training data distribution). First one does it on the data level and second one does it on the model level." In both, the teacher is the "weighted average of previously trained 10 models", whose predictions become the labels of the test clips.

![Little Boat's data-level and model-level semi-supervised schemes](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-9.webp)

- **Scheme A, data level.** "100% of training data + 20%-35% of test data selected per epoch were used as the new training data." Each epoch sees a different test slice, so no single wrong pseudo-label is repeated often. ResNet, SENet and VGG were trained this way.
- **Scheme B, model level.** "100% of test data were used to train a 'pretrained' model. And then the weights of the 'pretrained' model were loaded as initial weights to train the same model with only training data ... fine tuning with only one epoch was enough to 'correct' the overfitted 'pretrained' model." The network first absorbs the *sound* of the test set (its speakers, rooms and noise), then one epoch of clean labels corrects whatever the teacher got wrong.

Result: "Each technique could boost a model that previously only scored 0.87 to above 0.90." The compute was not small: "With no bagging, the training should be finished in one week with 1 GTX 1080ti", so bagging 4 times meant about 4 GPU-weeks.

### Decision log, 3rd place

| Observation | Hypothesis | Experiment | Evidence | Decision |
|---|---|---|---|---|
| Best single 0.87 public; ensemble "barely" 0.89 | supervised training overfits the train distribution | data-level SSL: train + 20% to 35% of pseudo-labelled test per epoch | 0.87 model "to above 0.90" | use for ResNet, SENet, VGG |
| Same ceiling | learn the test distribution in the weights | model-level SSL: pretrain on 100% test labels, fine-tune 1 epoch on train | 0.87 model "to above 0.90" | use as second scheme |
| Many models, unclear weights | not stated | weights by hand from class-wise correlations and public LB, "2 - 3 times" | selected 0.91013 vs best unselected 0.91084 | hand-weighted average |

Unlike the winner, Little Boat had no acceptance test: re-sampling and the correcting epoch dilute or overwrite bad labels instead of rejecting a round.

## 8. Ranks 4 to 10, and two more to make ten

### Rank 4, high five: stacking and two targeted tricks

Pavel Ostyakov's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674) is the most engineered pipeline at the top. Six front ends: "FFT, MFCC, Mel spectogram, Chroma fft, Tempogram, Raw 16000-dimensional vector". Models: VGG-like and ResNet-like CNNs plus "several RNNs to increase diversity". Folds: "10 folds by speaker_id". Silence: "generated 6000 silence files using background noise files". Augmentation: pitch shift, time stretch, time shift, random noise.

![High Five's three-level stack](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-11.webp)

**Stacking** means training a second model whose inputs are the first models' predictions. Level 1 outputs were kept as logits, without softmax, "to keep more information about predictions". Level 2 was a zoo: "XGBoost, LGBM, Catboost, Simple neural networks, Random forest, Extra trees, Adaboost, kNN". Level 3 was a "weighted geometric mean of L2 models" with weights learned by "a simple neural network with custom regularizer (all weights >= 0 and the sum of weights is equal to 1)". Cost note: "XGBoost needs ~8 hours for training 10 folds on GPU and ~14 hours on CPU while LGBM needs only 15 minutes on CPU!"

![High Five's silence trick on a confidence versus mel-power scatter, and double words](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-10.webp)

Two tricks targeted the two weak classes. The **silence trick**: sort test clips by the model's top probability, take the 10,000 least confident, compute `np.max` of the mel spectrogram as a power level, and call every one with power below 1 `silence`. "Increase LB score on ~0.005." A semi-supervised silence model later replaced the rule for "+0.001 on private LB". The **double-words trick** from teammate feels_g00d_man: train a separate model on clips made by gluing two words together, a synthetic stand-in for words the model has never heard, and let it overrule the ensemble's `unknown` predictions. The writeup says this "gave 0.24 boost on private LB", which cannot be an accuracy gain on a 0.909 score; we read it as a typo for a much smaller number and do not use it. What failed for them: "Averaging best submissions did not work", and CV moved opposite to public LB.

### Rank 5, 은주니(ttagu99) & sjv: raw-wave residual 1D CNNs (code only)

No writeup exists; the team left [a repository](https://github.com/ttagu99/speech_recognition) whose file names (`speech_rec_1dcnn.py`, `speech_xception.py`, `speech_rec_mfcc.py`, `autoencoder_learning.py`, `ensemble_csv.py`) suggest 1D CNN, Xception, MFCC and autoencoder experiments plus CSV ensembling. We did not read the code, so treat those as unverified. The concrete detail comes from Daewoo Myoung's comment in Gold Gazua's thread: two 1D models on the raw 16,000-sample wave, each 9 stages. The better one ("Private LB 0.87571") starts each stage with a convolution and 12 residual blocks, filters `8 * 2^i`, kernel 3, and downsamples by *adding* a max-pool and an average-pool of size 2. The other ("0.87513") uses two plain convolutions per stage. Both end with a 1x1 convolution to 1,024 channels, `GlobalMaxPool1D`, a 1,024-unit dense layer, dropout 0.2 and softmax.

![A 16,000-sample waveform halved nine times by 1D pooling stages](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-12.webp)

Halving 16,000 samples nine times leaves about 31 positions (our arithmetic), each summarising about a thirtieth of a second; the global max pool then asks O'Malley's question: did the word happen anywhere?

### Rank 7, GREAT@SHU: mixup on waveforms, then distil

JihaoLiu's ["newbie" writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730) has the clearest score ladder: VGG11 on a 40x98 log-mel, "0.86 private LB"; add a log-mel plus MFCC ensemble, 0.88; add **mixup**, 0.89; final ensemble "0.909 private LB" (selected file 0.90790). Mixup ([Zhang et al.](https://arxiv.org/abs/1710.09412)) blends two training clips and their labels with the same weight: a clip that is 70% "yes" and 30% "no" with the target 0.7 yes, 0.3 no. The weight is drawn from a Beta distribution; "alpha is set to 2", after trying 2, 4 and 6. They mixed raw waveforms ("you're just adding two waves file with weight?" "Yes."). A subtle consequence: mixup models produce softer scores, so mixing them with ordinary models needs a weight, "C=0.5*B + A ... 0.5 works well for my model". A distilled small model reached "0.90 private LB, which runs very fast", using [a public model-compression repo](https://github.com/chengshengchan/model_compression).

![Mixup of two waveforms, heavy noise at twice the voice, and 2,000 heard errors](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-13.webp)

### Rank 9, Gold Gazua: listen to your errors, then drown the voice

Sukjae Cho's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47618) has the most human move: he listened to about 2,000 misclassified validation clips. "I identified 640 silences, 121 mislabels." A third of his "errors" had no word in them. His model was a 1D convnet, "10 pooling layer, used kernel size 9, filter count 256 for first layer", with folds split "by person id"; teammate Ildoo Kim brought a VGG-like network on high-resolution mel spectrograms. Time shifting meant padding each clip with random noise front and back to 20,000 samples.

The breakthrough came "2 days just before deadline": "adding heavy noise augmentation while keeping noise vs signal ratio doesn't exceed 2 (yes, noise can be twice louder than voice) ... Just with this augmentation, same model (resnet-like net) got public LB score .898." The right panel of the figure above draws that ratio. Pitch, volume and speed changes "didn't help much or even harmed". Head detail: replacing global average plus max pooling with max pooling alone and a single dense layer, with batch norm instead of dropout, worked better.

### Rank 10, but: borrow CIFAR-10 networks

tugstugi's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/48546) and [repository](https://github.com/tugstugi/pytorch-speech-commands) treat each clip as a tiny image ("40x32 mel-spectrum which is quite similar to CIFAR 10"; the README says 32x32) and run CIFAR-10 networks unchanged: ResNeXt29 8x64, DenseNet-BC 190, WideResNet 28-10 and 52-10, DPN92, VGG19 BN. Training: SGD with `ReduceLROnPlateau` for 70 epochs, learning rate 0.01, batch 96. Best single: "ResNext trained with all data and with crop: 0.89886 (same as the 43-th place in LB!)". The striking number is the ensemble gain: "The difference between our best model and the ensemble with 30 models is only 0.00646." After the competition, mixup on mel spectrograms lifted VGG19 BN to 0.89839 and WideResNet 52-10 to 0.90355.

### Rank 21, CMSoft-PratiCanto: attention over time

Douglas125's [post](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/64373) links a post-competition [paper](https://arxiv.org/abs/1808.08929): an 80-band mel spectrogram computed in-network (1,024-point FFT, hop 128), convolutions along time only, two bidirectional LSTMs, and **attention** (the middle LSTM output is a query that weights every moment). 202K parameters, 95.6% on the dataset's own 12-command split, not a Kaggle score; Adam at 0.001, batch 64, up to 40 epochs on a K80.

### Rank 64, AInstein: a recurrent ensemble with high-confidence pseudo-labels

Subhojeet Pramanik's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47687) ensembled 13 models drawn from a convolutional LSTM, LSTM-L, C-RNN, GRU-L (from the [Hello Edge keyword-spotting paper](https://arxiv.org/abs/1711.07128)) and a ResNet, on MFCCs and spectrograms, with background-noise and time-shift augmentation. Each model was "retrained on a combination of the train set and psuedo labelled test set (only predictions with 95%+ confidence were used)". Final blend: "weighted averaging worked better than stacking using linear regression on private leaderboard." No scores were reported.

One more data point without a writeup: S4 (6th) described in a comment in [topic 47660](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47660) a 295x295 mel spectrogram into a randomly initialised InceptionResNetV2, each clip "dilated in time by a random value between 60% and 100%", five dilations averaged at test time, single model "0.9005 on the private LB".

## 9. Every other writeup

Four more writeups sit lower on the board and show which ideas stall below 0.90.

**Recurrent and CTC models.** Andres Torrubia (rank 166, [post-deadline experiment](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47827)) ran an unmodified DeepSpeech model from `deepspeech.pytorch` with GRU layers, trained with **CTC loss** (the model spells the word letter by letter and CTC handles the alignment; see [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment)), `^` as the silence transcript, batch 512 for 200 epochs on 2 GPUs, and a beam decoder with a small language model he built from the greedy decoder's outputs. "One single model with almost no tuning achieves 0.86044 private LB", in a 1-day experiment. huschen (rank 247, [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/56074), [code](https://github.com/huschen/kaggle_speech_recognition)) used filter-bank spectrograms into convolutional residual layers and a backward LSTM with CTC over characters, 5 folds, "No test data is used in training". One run took about 60 minutes on a P100; the 5-fold average scored 0.89874 private, and a word-level variant (CTC sequence length 1) scored 89.416% private for one run. He reports a "High false negative rate" for the character model.

**Simple CNNs with careful silence.** Bai Li (rank 193, [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47633)) used VGG16 on LibROSA spectrograms from the GCommandPytorch codebase and gives a clean ladder: amplitude-threshold silence 0.78; add the openSMILE LSTM voice-activity detector ("every 0.05 seconds, it outputs a probability that someone is talking") 0.81; hyperparameter tuning 0.85; train on 100% of the data 0.86; majority vote of 3 seeds 0.87. "Adam didn't produce good results, and SGD with momentum worked better." Each epoch took about 10 minutes on a GPU.

**Many models, small differences.** Ross Wightman (rank 94, [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47841)) started in TensorFlow Slim with MFCC 2D and raw 1D models ("conv1d_basic3" nearly matched the 2D ones), 0.82 to 0.84 public; moved to PyTorch with a librosa augmentation pipeline, 0.85 to 0.87 "after some manual silence class boosting, and 0.89 after basic ensembling". He tried triplet loss as "the 'proper' answer to the unknown class" but "I have yet to make the Triplet Loss converge". His summary is the best one-line lesson of the lower board: "there wasn't a huge variability from model to model, augmentation, dataset handling, and training hyperparams had had bigger impact."

| Writeup (rank) | Front end | Backbone | Labels / loss | Augment | Pseudo-labels | Reported score |
|---|---|---|---|---|---|---|
| 21 CMSoft | 80-band mel in-network | time convs + 2 BiLSTM + attention | 12 classes, softmax | not stated | none | 95.6% dataset split |
| 64 AInstein | MFCC, spectrogram | ConvLSTM, LSTM-L, C-RNN, GRU-L, ResNet | not stated | noise, time shift | test, c ≥ 0.95 | not stated |
| 94 Wightman | MFCC 2D, raw 1D | TF Slim, then PyTorch CNNs | boosted silence; triplet tried | librosa pipeline | none | 0.89 LB ensemble |
| 166 Torrubia | DeepSpeech default | GRU DeepSpeech | CTC on letters | `--augment` | none | 0.86044 private |
| 193 Bai Li | LibROSA spectrogram | VGG16 | VAD for silence | not stated | none | 0.87 LB |
| 247 huschen | filter banks | conv-residual + backward LSTM | CTC on characters | not stated | none | 0.89874 private |

## 10. The technique matrix

![Technique matrix: 13 techniques by 14 writeups](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-14.webp)

Filled cells mean the writeup says so; question marks mean code-only or unclear. Counted across the 14 writeups:

- **Everyone used spectrograms; half also tried raw waves.** 2D spectrogram or MFCC input appears in 12 of 14 writeups; a 1D raw-wave model in 6 of 14, including four of the top five.
- **Ensembling is near-universal** (11 of 14), but its payoff was small for single-model-strong teams: 0.00646 for "but", "wasn't able to fully benefit" for O'Malley.
- **Test pseudo-labels: 4 of 14, but 3 of the top 4.** Ranks 1, 3 and 4 used the test set in training; rank 64 did too. This is the technique most concentrated at the top.
- **Silence got special treatment in 6 of 14 writeups**, from generated noise slices to power thresholds to a voice-activity detector.
- **Rarer ideas each in 2 of 14:** pitch shift or VTLP, mixup, distillation, speaker-grouped folds, stacking, CTC.

## 11. What did not work

| Idea | Who reported it | What they saw |
|---|---|---|
| Thresholding softmax / open-set rejection for unknown unknowns | See (1st), O'Malley (2nd) | "didn't work"; "all of my attempts actually lowered my LB score" |
| Reversed-word extra classes (bird as "drib") | See (1st) | neither validation nor LB improved |
| "Fancy" augmentation: sign flip, separate foreground/background volume | See (1st) | validation improved, leaderboard did not |
| Cyclic learning rate | See (1st) | "the results got worse" |
| Mixup (blog version) | O'Malley (2nd) | "I didn't see an improvement" |
| Averaging the best submissions | high five (4th) | "did not work" |
| Trusting CV | high five (4th) | higher CV usually meant lower public LB |
| Pitch, volume and speed augmentation | Gold Gazua (9th) | "didn't help much or even harmed" |
| Plain 2D convnets (solo) | Gold Gazua (9th) | "didn't work well" |
| PreAct-ResNets, DPN92 | but (10th) | "only 87% public LB" |
| Stacking with linear regression | AInstein (64th) | worse than weighted averaging on private |
| Triplet loss for the unknown class | Wightman (94th) | never converged |
| Adam | Bai Li (193rd) | SGD with momentum worked better |

The pattern: tricks that improved *validation* often failed on the *leaderboard*, because only validation shared the training distribution.

## 12. Lessons that transfer

1. **Measure the gap before you tune.** Heng's first move was quantifying the validation-to-LB gap ("12% to 8%"); when the gap dwarfs any model gain, model work is the wrong lever.
2. **The reject classes are the competition.** Silence and unknown were 2 of 12 labels and most of the difficulty. Ranks 1, 3 and 4 built them deliberately: generated silence (Little Boat, high five), a confidence-plus-power rule (high five), lower pseudo-label thresholds for them (Heng).
3. **Pseudo-label with a guard.** Heng's accept-only-if-better-on-both test and Little Boat's re-sampling and one-epoch correction are two cheap ways to stop wrong labels compounding. Little Boat reports each scheme lifting a 0.87 model above 0.90.
4. **Shape the network to the axes.** O'Malley's single time-preserving model came within 0.00012 of a 30-model ensemble.
5. **Fix the input, not just the model.** Peak-window loudness (+2 LB points), heavy noise up to 2x the voice (single model .898), listening to 2,000 errors (640 were silence): each of these beat an architecture change.
6. **Ensembles are weights, sometimes accidental.** A typo that counted one model twice decided first place; at a one-clip margin, ranking is partly luck.

### If you enter a competition like this

- Build `silence` and `unknown` on purpose; listen to what the test set's versions sound like.
- Split folds by speaker (high five, Gold Gazua), and still expect CV to mislead under domain shift.
- Normalise loudness by the loudest window, then augment speed, voice length and heavy background noise.
- Use a max pool over time so word position does not matter.
- If the rules allow unlabelled test data, pseudo-label with per-class thresholds and an acceptance test.
- Average square roots of probabilities, and diff your ensemble list before the final submission.

## References

**Competition**

- [TensorFlow Speech Recognition Challenge, overview](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge)
- [Data page](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/data)
- [Private leaderboard](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/leaderboard)
- [Topic 43599: unsupervised use of the test set](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/43599)
- [Topic 44234: synthetic padding clips in the test set (sjv)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/44234)
- [Topic 47614: Eureka! removed from 4th place](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47614)
- [Topic 47162: Eureka! submission count](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47162)
- [Topic 47632: score gaps between ranks (Sukjae Cho)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47632)
- [Topic 47660: solution sharing thread (S4 comment, tugstugi, Little Boat)](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47660)

**Writeups by rank**

- 1st, Heng-Ryan-See: [post-deadline writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728), [Heng, My Tricks and Solution](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46945), [See, Unknown unknowns](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/45682)
- 2nd, Thomas O'Malley: [2nd place solution](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715)
- 3rd, Little Boat: [3rd place solution](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722)
- 4th, high five: [our approach, 4th place](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674)
- 5th, 은주니(ttagu99) & sjv: code only, [ttagu99/speech_recognition](https://github.com/ttagu99/speech_recognition)
- 7th, GREAT@SHU: [newbie solution, best private 0.909](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730)
- 9th, Gold Gazua: [LB 0.90637 approach](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47618)
- 10th, but: [VGG19 BN 0.89839, others 0.90](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/48546)
- 21st, CMSoft-PratiCanto: [post with paper link](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/64373)
- 64th, AInstein: [solution](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47687)
- 94th, Ross Wightman: [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47841)
- 166th, Andres Torrubia: [DeepSpeech experiment](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47827)
- 193rd, Bai Li: [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47633)
- 247th, huschen: [an LSTM CTC solution](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/56074)

**Code**

- [xiaozhouwang/tensorflow_speech_recognition_solution](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution) (3rd)
- [heyt0ny/TensorFlow-Speech-Recognition-Challenge-Solution](https://github.com/heyt0ny/TensorFlow-Speech-Recognition-Challenge-Solution) (4th; returned 404 when checked)
- [ttagu99/speech_recognition](https://github.com/ttagu99/speech_recognition) (5th)
- [chengshengchan/model_compression](https://github.com/chengshengchan/model_compression) (7th, distillation)
- [tugstugi/pytorch-speech-commands](https://github.com/tugstugi/pytorch-speech-commands) (10th)
- [douglas125/SpeechCmdRecognition](https://github.com/douglas125/SpeechCmdRecognition) (21st)
- [subho406/TF-Speech-Recognition-Challenge-Solution](https://github.com/subho406/TF-Speech-Recognition-Challenge-Solution) (64th)
- [rwightman/pytorch-commands](https://github.com/rwightman/pytorch-commands) (94th)
- [huschen/kaggle_speech_recognition](https://github.com/huschen/kaggle_speech_recognition) (247th)

**Papers and other sources**

- [Warden, Speech Commands: a dataset for limited-vocabulary speech recognition (arXiv 1804.03209)](https://arxiv.org/abs/1804.03209)
- [Hinton, Vinyals, Dean, Distilling the knowledge in a neural network (arXiv 1503.02531)](https://arxiv.org/abs/1503.02531)
- [Zhang et al., mixup: beyond empirical risk minimization (arXiv 1710.09412)](https://arxiv.org/abs/1710.09412)
- [Improving LSTM-CTC based ASR performance in domains with limited training data (arXiv 1707.00722), cited by O'Malley for VTLP](https://arxiv.org/abs/1707.00722)
- [Zhang et al., Hello Edge: keyword spotting on microcontrollers (arXiv 1711.07128)](https://arxiv.org/abs/1711.07128)
- [de Andrade et al., a neural attention model for speech command recognition (arXiv 1808.08929)](https://arxiv.org/abs/1808.08929)

**Related posts in this series**

- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
