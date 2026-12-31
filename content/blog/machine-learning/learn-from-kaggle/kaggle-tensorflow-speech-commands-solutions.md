---
title: "Kaggle TensorFlow Speech Recognition Challenge: the words that were not on the list"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "All 14 published writeups from the 2018 TensorFlow Speech Recognition Challenge, plus the public code and papers behind them, explained from the sound up: why the hard part was the silence and unknown classes, how the top three taught their models the test distribution with guarded pseudo-labels, volume tricks and two semi-supervised schemes, and how a typo that counted one model twice produced the winning file."
tags: ["kaggle", "audio", "speech", "learn-from-kaggle", "competition", "keyword-spotting", "pseudo-labeling", "spectrogram", "data-augmentation", "ensembling", "domain-shift"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 51
---

> **TL;DR.** The TensorFlow Speech Recognition Challenge (November 2017 to January 16, 2018, 1,313 teams, USD 25,000) asked for one label per one-second clip: ten command words, plus `silence` and `unknown`. Ten of the twelve labels were the easy part. Validation accuracy sat at 0.95 to 0.97 while the leaderboard sat near 0.86 to 0.88, because the test set had new speakers, new "unknown" words and silence that sounded nothing like the training silence. The top three answered the same way: **learn the test distribution from the test clips themselves.** Heng-Ryan-See won at 0.91060 with about 30 convnets and a pseudo-label loop that only accepted a new model if it beat the old one on both validation and leaderboard. Their winning file contained a bug: one model was listed twice. Second place finished 0.00012 behind with variants of one carefully shaped CNN. **The lesson:** when train and test disagree, the classes you were told least about decide the ranking.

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

The host saw the same gap. Pete Warden wrote in the [welcome thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/43516) that his best model reached "around 88% accuracy" with the training scripts' own metric. Three weeks later he replied there that the pretrained model gave "89% on the training scripts, 78% on the leaderboard", and hoped the cause was a different class mix, not overfitting. His [dataset paper](https://arxiv.org/abs/1804.03209) quotes 88.2% top-one accuracy for the best reference model on version 2 of the data and never mentions the competition, so neither number is a leaderboard baseline.

## 3. The metric on a toy example

The score was "Multiclass Accuracy, which is simply the average number of observations with the correct label". Each scored clip counts once, whatever its class.

![Accuracy worked on ten toy clips, and the top three private scores on a number line](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-4.webp)

Work the toy above by hand (illustrative clips, not competition data). Ten clips; eight are labelled correctly. The two misses are the two unknown unknowns: "follow" predicted as `off` and "backward" predicted as `left`. Accuracy is 8 / 10 = 0.80. Every confident mistake on a word outside the list costs exactly as much as missing an easy "yes".

Now the bottom panel. The private top three were 0.91060, 0.91048 and 0.91013: gaps of 0.00012 and 0.00035. Sukjae Cho of Gold Gazua (9th) looked at the minimum gap between adjacent ranks in [topic 47632](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47632): ".00011. I guess this is one word difference." On his reading, first and second place were about one clip apart. Kaggle breaks exact ties by submission time.

## 4. The scorecard

Fourteen writeups exist for this competition (thirteen text writeups and one code-only repository, from ranks 1 to 247). Beyond them we mined public repositories, forum attachments, one team paper and the winners' ensemble spreadsheet; wherever a detail comes from code or a paper rather than a writeup, the text says so. We found them by reading all 186 forum topic titles and the full text of 30 threads. **14 writeups found, all covered below.** Ranks 6 (S4) and 8 (VAZ) posted no writeup, but VAZ later published a paper with code and S4 left a forum comment, so both get sections below; ranks 21 and 64 are covered too.

| Rank | Team | Private | Public rank (score) | Family | Key idea | Source |
|---|---|---|---|---|---|---|
| 1 | Heng-Ryan-See | 0.91060 | 4 (0.90296) | ~30 CNNs on wave, log-mel, MFCC | guarded test pseudo-labels; square-root ensemble | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728) |
| 2 | Thomas O'Malley | 0.91048 | 1 (0.90789) | one asymmetric 2D CNN, 120 log-mels | peak-window volume, VTLP, time stretch | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715) |
| 3 | Little Boat | 0.91013 | 3 (0.90515) | 10 CNNs (ResNet, SENet, DenseNet, VGG) | two semi-supervised schemes on test | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722) |
| 4 | high five | 0.90931 | 2 (0.90625) | CNN/RNN zoo on 6 front ends + stacking | silence trick, "double words" unknowns | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674) |
| 5 | 은주니(ttagu99) & sjv | 0.90896 | 10 (0.90049) | 1D CNNs on raw wave | residual 1D stages | [code only](https://github.com/ttagu99/speech_recognition) |
| 6 | S4 | 0.90825 | 7 (0.90104) | InceptionResNetV2 on mel | time dilation | forum comment |
| 7 | GREAT@SHU | 0.90790 | 5 (0.90241) | VGG11 on log-mel | waveform mixup, distillation | [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730) |
| 8 | VAZ | 0.90649 | 11 (0.89994) | 1D and 2D CNN ensemble | speaker folds, unknown override | paper and code |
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

For the special prize, See built depthwise 1D convolutions on the raw wave, about 1,250,000 weights, trained by **knowledge distillation** (a small student copies the softened outputs of the big ensemble, [Hinton et al.](https://arxiv.org/abs/1503.02531)). It "predicts the correct class for 90.8% of the private leaderboard samples and runs in roughly 80ms" on the Pi. Heng's distilled single model scored "LB 0.88 (same as the ensemble)". The organisers later announced that this team won it (details below).

### What the attachments show: a six-round cascade

The writeup gives the rule. The winners' comment thread under it gives the history, in a [pipeline diagram](https://storage.googleapis.com/kaggle-forum-message-attachments/279938/8533/overall.png), a [final blend table](https://storage.googleapis.com/kaggle-forum-message-attachments/279938/8532/final.png) and an [ensemble spreadsheet](https://storage.googleapis.com/kaggle-forum-message-attachments/279938/8534/ensemble_list.xlsx). The loop ran as a chain of ensembles, each one labelling the test set for the next.

![Chart of the winners' training sets, labelled clips plus pseudo-labelled test clips, growing from 51,088 to 203,186 across rounds](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-15.webp)

| Ensemble | Trained on | Of which pseudo-labelled test clips |
|---|---|---|
| blend01 (one MFCC VGG) | 51,088 | 0 |
| blend07 (built on blend01's labels) | 123,157 | 72,069 |
| blend10 | 129,186 | 71,300 |
| blend21 | 193,370 | 135,484 |
| blend24b | 194,743 | 136,857 |
| blend50 (selected) | 203,186 | 145,300 |

The test set has 158,538 files, so the last round trained on pseudo-labels for about 92% of them. The first teacher was a single model, not an ensemble. Teachers got bigger as the loop went on: blend50 mixes ResNet and SE-ResNet variants (a squeeze-excitation block learns one gate per channel), VGG and 1D nets on mel, MFCC and raw wave, a gated VGG, a fusion net, Ryan Sun's four 0.86 to 0.88 models and their pseudo-trained versions, and See's test-time-augmented probabilities. Read the table as a warning too: from blend10 onward, errors of earlier teachers could be inherited, and only the two-sided acceptance test stood in the way.

The thresholds also moved. In Heng's [pre-deadline thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46945) the background classes needed confidence above 0.95. In the post-deadline comment they needed only 0.5.

### Heng's training recipe, from the attached code

Heng posted full code in the [0.82 baseline thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46982) and the [0.86 models thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46988). It carries no licence, so what follows is pseudocode. The class sampler in [`audio_processing_tf.py`](https://storage.googleapis.com/kaggle-forum-message-attachments/265667/8192/audio_processing_tf.py) is the piece that moved his public score:

```python
# pseudocode of Heng's sampler, one epoch
length  = known_clips / 0.8                  # command words fill 80%
silence = sample(zero_wave + silence_files, 0.1 * length)
unknown = sample(oversampled(unknown_clips), 0.1 * length)   # new subset every epoch
epoch   = shuffle(all_command_clips + silence + unknown)
```

Lines 1 and 2 fix the ratio at 80/10/10 whatever the folder counts are. Line 3 matters most: the unknown words are redrawn every epoch, so over training the model sees many of them while never letting them swamp a batch. With plain random sampling he reported validation 0.93 against 0.73 on the leaderboard.

The rest of the recipe, from the training script, its logs and the [SE-ResNet attachment](https://storage.googleapis.com/kaggle-forum-message-attachments/265701/8204/se_resnet3.py): PyTorch 0.3, 40 mel bands by 101 frames (FFT 480, hop 160, 20 to 4000 Hz), SGD at 0.01 with momentum 0.9, weight decay 1e-4, batch 256, learning rate dropped to 0.001 by hand, time shift and added noise each with probability 0.5 and up to 0.2 in size. One model took 2 to 4 hours on a single Titan X Pascal. An SE-ResNet run went from 0.9688 validation accuracy at 20,000 iterations to 0.9716 after the learning-rate drop, on a validation split that says little about the leaderboard.

Two measurements in the threads work as ablations:

| Experiment | Result | Source |
|---|---|---|
| About 10 models of 0.85 to 0.86, averaged | 0.87 LB | writeup thread |
| About 20 weakly correlated 0.86 models, sqrt average | 0.89 LB | [ensembling thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47079) |
| Three 0.86 nets (wave, spectrogram, MFCC) frozen, fused by a second-level net, no pseudo-labels | 0.88 LB | ["0.90 and beyond" thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47194) |

The fusion result is the interesting one. Without any test data, fusing three views of the sound bought about two points. Pseudo-labelling supplied the rest of the road to 0.91.

### See's half: filenames, hard labels and a small model

[See's repository](https://github.com/see--/speech_recognition) (no licence file, so again pseudocode) holds one commit per experiment from November 2017 to January 2018. Its history shows raw 1D convolutions, pseudo-labels from 22 November, recurrent and attention tries, optimizer swaps, cyclic learning rate added and removed, label smoothing, and a 13 January commit that stops validating and trains on everything. Two mechanisms are worth seeing.

```python
# pseudocode of input_data.py, lines 85 to 95
if folder == "unknown_unknown": partition = "training"
elif "_nohash_" not in filename: partition = "pseudo"   # every test clip lacks the tag
# else: the usual hash split on the speaker id

# pseudocode of create_pseudo_with_thresh.py, lines 29 to 44
label, p = argmax_and_max(ensemble_probs[clip])
if p >= 0.7: copy clip into folder `label`              # hard label, no soft targets
```

The [routing lines](https://github.com/see--/speech_recognition/blob/724f5a8ea0f9cf8f3eb70288c87bf1d7f201bcb0/input_data.py#L85-L95) use a naming accident of the dataset (training files carry a speaker tag, test files do not) to keep pseudo data in its own pool, so a single `pseudo_frequency` knob sets its share of each batch. The [label builder](https://github.com/see--/speech_recognition/blob/724f5a8ea0f9cf8f3eb70288c87bf1d7f201bcb0/create_pseudo_with_thresh.py#L29-L44) keeps only the winning class, so what See calls distillation is training on hard pseudo-labels. Reading the released code, the pseudo-silence files appear to be written to a folder the loader never reads; we did not run it, so treat that as a possible defect of the published snapshot only.

See's part of the final blend was experiment 106: 32 classes, pseudo-labels, generated noise, and test-time augmentation (unchanged, shifted by 1,500 samples, 1.2 times volume) worth 0.88558 public and 0.88349 private on its own. In a [forum comment](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46046) he also reports that averaging in a copy slowed to 0.9 speed moved him from low to high 87%.

### The Raspberry Pi prize went to the winners

The special prize (under 5,000,000 bytes, under 200 ms on a Raspberry Pi 3) was won by this same team, per the [organiser announcement](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47703), with 0.90825. See's [README](https://github.com/see--/speech_recognition) reports depthwise 1D convolutions on the raw wave, distilled from the ensemble, a 4,870,144-byte frozen graph running in 58 ms after about 4 hours of training on a K80. The writeup says roughly 80 ms; the repository's later benchmark is lower. The head of that model family is a small [attention over the last 9 time steps](https://github.com/see--/speech_recognition/blob/724f5a8ea0f9cf8f3eb70288c87bf1d7f201bcb0/model.py#L805-L830): a softmax picks which moments to trust, the weighted features are max-pooled, and that vector is joined with a plain average.

Set the number beside the leaderboard. A 4.9 MB student at 0.90825 private equals the score of the 6th-place team.

**Assessment.** The pseudo-label cascade carries the win: single models sat at 0.86 to 0.88, a no-test-data fusion reached 0.88, and only the looped ensembles reached 0.91. It is also the most competition-specific part, because it needs the test audio in hand and a public leaderboard to act as one of the two judges, which is a slow form of tuning on that leaderboard. What transfers to real work is the sampler, the listening, and distillation into a small model. The square-root rule is cheap and worth keeping; the duplicate that won was luck. Compared with O'Malley, the team spent compute to adapt to the test set where he spent design effort to be insensitive to it, and the two landed one clip apart.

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
| 120 log-mel bands; time and frequency mean different things | treat the axes differently | no time downsampling until a final global max pool; frequency-collapsing kernels | single model "90.9% private LB" | ship variants of one asymmetric CNN |
| Short keywords have "a low average volume" | average-volume scaling misjudges them | scale by the loudest of 20 to 50 chunks | "LB score went from 82% to 84%" | keep peak-window scaling |
| Speakers differ in speed and voice | not stated | time stretch; VTLP with one factor per batch | +1% LB each | keep both |
| Ensembling gave little | not stated | vary parameters, average square-root probabilities | final private 0.91048 | small ensemble of variants |
| Test silence and unknown differ from train (from code) | not stated | chain models, reusing test clips guessed silence or unknown | not stated | kept in the chain |

### What his code shows that the writeup does not

O'Malley's [repository](https://github.com/omalleyt12/speech_commands) (TensorFlow, 360 commits, no licence, so pseudocode below) and the winner documentation inside it change one part of the story. **He did use pseudo-labels**, but only for the two background classes. An earlier version of this post said he used none.

```python
# pseudocode of train.py, lines 132 to 145, and the batch builder
pools = {g: [clip for clip in test if previous_model_guess(clip) == g]
         for g in ("silence", "unknown")}        # command-word guesses are never reused
batch = 100 command clips + 10 silence slots + 10 unknown slots
for slot in silence_slots + unknown_slots:
    if random() < 0.5: slot = draw(pools[slot.label])
```

The [loader](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/train.py#L132-L145) keeps a test clip only when the previous model called it silence or unknown. The run script then chains models: a first model, a second trained with its guesses, a third trained with the second's.

![Test clips sorted by a previous model's guess, with only the silence and unknown bins fed back into the silence and unknown batch slots](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-17.webp)

This is a narrower bet than the winner's. The command words have plentiful labelled data, so their pseudo-labels add little and their errors can hurt. Silence and unknown are the classes whose test versions differ from training, so that is where real test audio is worth its noise.

His [VTLP](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/features.py#L68-L84) draws one warp factor per batch from a normal distribution (mean 1, standard deviation 0.1, truncated) and fixes it at 1 at test time. The [warp itself](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/mel_matrix.py#L64-L73) scales frequencies below 4,800 Hz by the factor and bends the rest so that 8,000 Hz stays at 8,000 Hz.

![Frequency warp curves for factors 0.9, 1.0 and 1.1 with a knee at 4,800 Hz](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-16.webp)

One detail from reading the code: it switches segments at 4,800 Hz for every factor, so for factors above 1 the curve has a small step (at 1.1, about 5,280 Hz just below the knee and 5,184 Hz just above). The effect is tiny after mel binning, and his measured +1% stands.

The [volume equaliser](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/preprocessing.py#L151-L161) splits the second into 50 chunks of 20 ms, finds the loudest by RMS and scales the clip so that chunk is 0.1. Time stretch is drawn per clip around 1.0 with standard deviation 0.2, noise is added with probability 0.8 at a volume up to 0.1, and a window of 12,000 to 16,000 samples is kept around the loudest part. Training is Adam from 0.01 stepping down over 17,000 steps in the released schedule. The documentation gives 6 to 10 hours per model on one K80.

| Change (LB, as he reported) | Effect |
|---|---|
| Loudest-chunk volume scaling | 82% to 84% |
| Time stretching | +1% |
| VTLP, one factor per batch | +1% |
| Open-set method (OpenMax), a few thresholds | lower |
| 2-layer convolutional GRU | 87%, no ensemble gain |
| 1-layer LSTM | 86% |

The documentation puts the best single model at 0.909 private and 0.904 public (120 log-mels, 30 ms window, 10 ms step) and says it "would give almost the same accuracy" as the ensemble. The [final ensemble](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/ensemble_sqrt.py#L20-L26) is the mean of square-root probabilities over variants: 40 and 13 coefficient inputs, a 16 ms window, an energy-equalised input. One mismatch we could not resolve: the released run script copies eight models into the ensemble and leaves out the two 13-MFCC ones that the documentation says were in it. It also needed about 250 ms on a Raspberry Pi for the single model, and a reduced version reached 89% at 155 ms.

**Assessment.** The loudness fix is the best value in the competition: a few lines, two points, and it applies to any system that classifies short sounds. The asymmetric network is the reason one model nearly equals a 30-model blend; it is a design idea that transfers to keyword spotting generally. The background-only pseudo-labelling is a safer form of the winner's loop and is the one we would try first in production, with the caveat that it has no acceptance test, so a bad first model can feed its own mistakes into the two classes that matter. His open-set failure agrees with See's: confidence thresholds do not find words the model has never heard.

## 7. Third place: Little Boat and two ways to learn from the test set

Little Boat (Xiaozhou Wang) started from an honest ceiling: "My best single model was only 0.87 on public LB and ensemble of them could only barely enter 0.89." His [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722), [solution PDF and code](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution) are the most complete published pipeline here, with the caveats found below.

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

### What the repository shows

The [repository](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution) is a single commit with no licence file, so the details are paraphrased. Training is SGD at 0.01 for ten epochs and then 0.001, momentum 0.9, weight decay 1e-5: 100 epochs for base models, 125 for semi-supervised ones, 50 for test pretraining and 1 for fine-tuning, with bagging of 4, 3 and 5. The [data-level mix](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/data.py#L146-L162) draws 8.5% of the requested test clips from each of the 12 predicted classes, so the teacher's class imbalance does not leak into the batch, and the test share rotates through 20%, 25%, 30% and 35%. The [base blend](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/base_average.py#L26-L31) is hand-set, with a comment in the file saying the weights "were determined by using public LB feedback":

```python
# pseudocode of the base blend
two_d = 0.15 * sum(0.6 * mel + 0.4 * mfcc for net in (densenet, resnet, senet, vgg2d))
one_d = 0.40 * (0.75 * vgg1d_raw + 0.25 * vgg1d_mel)
blend = two_d + one_d
```

Reading the code turns up three things the documents do not say. For VGG models, [the fine-tune step](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/trainer.py#L35-L47) freezes every feature layer, so only the classifier head moves. The optimizer is rebuilt every epoch, so SGD momentum restarts each time. And the published data-level path takes a sample's label from the name of its parent folder. For a test file that folder is `audio`, which is not a known word, so the mixed-in clip would be labelled `unknown` whatever the teacher said.

![A train path yields the label yes from its folder, while a test path yields the folder audio and therefore the label unknown](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-18.webp)

We did not run the code, and the author reports large gains from this scheme, so the version he ran may differ from the version he pushed. If you reuse it, pass the pseudo-label through explicitly, as the [pretraining dataset](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/pretrain_data.py#L98-L106) in the same repository already does.

A [forum comment](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47660) adds numbers: the best single model without bagging scored 0.87 public and 0.88 private, and bagging it five times gave 0.88 to 0.89.

**Assessment.** Both schemes are reasonable and the reported lift (0.87 to above 0.90) is the largest single-technique gain any top team claims. It is measured on the public board with a ten-model teacher, so part of it is ensemble knowledge being squeezed into one model, not adaptation to test audio alone. The four GPU-weeks make it expensive next to O'Malley's chain of one-K80 runs.

## 8. Ranks 4 to 10, and two from lower down

### Rank 4, high five: stacking and two targeted tricks

Pavel Ostyakov's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674) is the most engineered pipeline at the top. Six front ends: "FFT, MFCC, Mel spectogram, Chroma fft, Tempogram, Raw 16000-dimensional vector". Models: VGG-like and ResNet-like CNNs plus "several RNNs to increase diversity". Folds: "10 folds by speaker_id". Silence: "generated 6000 silence files using background noise files". Augmentation: pitch shift, time stretch, time shift, random noise.

![High Five's three-level stack](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-11.webp)

**Stacking** means training a second model whose inputs are the first models' predictions. Level 1 outputs were kept as logits, without softmax, "to keep more information about predictions". Level 2 was a zoo: "XGBoost, LGBM, Catboost, Simple neural networks, Random forest, Extra trees, Adaboost, kNN". Level 3 was a "weighted geometric mean of L2 models" with weights learned by "a simple neural network with custom regularizer (all weights >= 0 and the sum of weights is equal to 1)". Cost note: "XGBoost needs ~8 hours for training 10 folds on GPU and ~14 hours on CPU while LGBM needs only 15 minutes on CPU!"

![High Five's silence trick on a confidence versus mel-power scatter, and double words](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-10.webp)

Two tricks targeted the two weak classes. The **silence trick**: sort test clips by the model's top probability, take the 10,000 least confident, compute `np.max` of the mel spectrogram as a power level, and call every one with power below 1 `silence`. "Increase LB score on ~0.005." A semi-supervised silence model later replaced the rule for "+0.001 on private LB". The **double-words trick** from teammate feels_g00d_man: train a separate model on clips made by gluing two words together, a synthetic stand-in for words the model has never heard, and let it overrule the ensemble's `unknown` predictions. The writeup says this "gave 0.24 boost on private LB", which cannot be an accuracy gain on a 0.909 score; we read it as a typo for a much smaller number and do not use it. What failed for them: "Averaging best submissions did not work", and CV moved opposite to public LB.

The code link in the writeup now returns 404, and we found no fork or archived copy, so nothing here can be checked against an implementation. The writeup does show the double-words idea in [one picture](https://i.imgur.com/yeh7Sh7.png): pieces of "stop" and "dog" spliced into one new pseudo-word.

**Assessment.** The silence trick is the transferable piece: model confidence and signal energy are independent evidence, and combining them is cheaper than any new network. Its 0.005 is larger than the whole gap from 1st to 4th (0.0013). The double-words model is a clever way to manufacture negatives for words never seen, the problem that thresholding failed to solve for two other teams, but without a readable gain we cannot say how much it did. The three-level stack is the least transferable part: it is heavy to maintain, and this team's CV did not track the leaderboard it was stacking against.

### Rank 5, 은주니(ttagu99) & sjv: raw-wave residual 1D CNNs (code only)

No writeup exists. The team left [a repository](https://github.com/ttagu99/speech_recognition), pushed in February 2019 with one commit and no licence, which we read and paraphrase. It covers 1D CNNs on raw audio, a two-branch net joining a 1D and a 2D ResNet, and an Xception fed STFT phase and log magnitude (despite one file being named for MFCC, its input is the same STFT). A first concrete description of the 1D nets also comes from Daewoo Myoung's comment in Gold Gazua's thread: two 1D models on the raw 16,000-sample wave, each 9 stages. The better one ("Private LB 0.87571") starts each stage with a convolution and 12 residual blocks, filters `8 * 2^i`, kernel 3, and downsamples by *adding* a max-pool and an average-pool of size 2. The other ("0.87513") uses two plain convolutions per stage. Both end with a 1x1 convolution to 1,024 channels, `GlobalMaxPool1D`, a 1,024-unit dense layer, dropout 0.2 and softmax.

![A 16,000-sample waveform halved nine times by 1D pooling stages](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-12.webp)

Halving 16,000 samples nine times leaves about 31 positions (our arithmetic), each summarising about a thirtieth of a second; the global max pool then asks O'Malley's question: did the word happen anywhere?

The repository version is bigger than the forum one (channels 8 doubling to 2,048, a global average joined to the global max, a 1,024-unit layer, SGD with Nesterov momentum from 0.01, warm-started from a narrower model). Each epoch draws 2,000 clips from every class. The augmentation adds something no writeup mentions: mixing other speech into a training clip while keeping its label.

![Four kinds of waveform mixing in the released 5th place code, each keeping the base clip's label](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-21.webp)

```python
# pseudocode of speech_rec_1dcnn.py, lines 296 to 329 (skip silence; applied half the time)
kind = choice(0, 1, 2, 3)
if kind == 0: x = x + another_clip_of_same_word
if kind == 1: x = mix(x, a_command_word,   r=uniform(0.0, 0.1))
if kind == 2: x = mix(x, an_unknown_word,  r=uniform(0.1, 0.4))
if kind == 3: x = mix(x, a_validation_clip, r=uniform(0.0, 0.1))   # leaks validation audio
```

Kinds 1 and 2 teach the net to hold on to the loud word while a quieter one talks over it. Kind 3 puts validation audio into training, which the code comments mark as temporary. The released snapshot also has a test-time cropping bug that would crash the 1D path, and its ensemble script sums only two of the four probability files it loads, so the 0.90896 submission cannot be rebuilt from it. One forum fact from sjv is useful to anyone: probing the public board with a single class put [silence at about 9%](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/44234) of public test clips.

**Assessment.** Single 1D models at 0.876 private are well short of the 2D leaders; the team's 0.90896 came from combining them with spectrogram models. The contribution that transfers is the cheap speech-over-speech augmentation. Its value is not measured anywhere in the public material.

### Rank 6, S4: a big image network on a big spectrogram

S4 posted no writeup. A teammate, bb, described one member model in a [sharing thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47660): a 295x295 mel spectrogram (computed in the graph by the kapre library) into Keras InceptionResNetV2 from random weights with three dense layers, 45 epochs over all the training data, each clip stretched in time to a random 60% to 100%, and five such dilations averaged at test. That single model scored 0.9005 private and 0.89035 public. Smaller input sizes were worse, and the final entry was a blend of many similar models.

A [code dump](https://github.com/olix20/google_keyword_detection_challenge) by GitHub user olix20 matches this competition and appears to belong to team member M. Oliya, though that link is our inference from the handle. It has no licence or README. Its notebooks try a convolution plus BiLSTM net with two outputs, the word (weight 0.9) and the speaker (weight 0.1), speed changes of 0.9 and 1.1, gain steps up to 10 dB, and pseudo-labels from an earlier ensemble. Which of these reached the final blend is unknown.

**Assessment.** A single model at 0.9005 shows that a large vision network on a fine spectrogram competes without any audio-specific design, at a far higher compute price than O'Malley's small net. The speaker-id side task is a sound idea for unseen voices; no number is published for it.

### Rank 8, VAZ: the closest thing to a benchmark table

VAZ posted no writeup but later published [a paper](https://arxiv.org/abs/1810.02364) (Solovyev and co-authors) and a [partial repository](https://github.com/mifril/kaggle_tensorflow_speech_recognition). The setup: four folds split by speaker, class-balanced batches, speed 0.7 to 1.4 times, time shift of 0.1 s, light background noise, all networks from random weights because pretraining was not allowed.

| Model (input) | Val % | Public % | Private % | ms per clip (GTX 1080 Ti) |
|---|---|---|---|---|
| VGG16, raw 1D | 93.4 | 86.2 | 86.6 | 0.66 |
| ResNet34, raw 1D | 96.4 | 87.6 | 88.0 | 0.82 |
| ResNet50, raw 1D | 96.6 | 87.9 | 88.6 | 1.72 |
| VGG16, 129x124 spectrogram | 94.4 | 87.7 | 88.1 | 1.22 |
| ResNet50, 224 px | 94.7 | 87.8 | 88.4 | 3.55 |
| ResNet50, mel 199 | 93.9 | 87.1 | 87.9 | 3.15 |
| InceptionV3, 139 px | 94.4 | 87.6 | 88.3 | 2.10 |
| InceptionResNetV2, 199 px | 93.5 | 87.7 | 88.0 | 5.97 |
| Ensemble | 98.5 | 90.0 | 90.6 | not given |

![Dot chart of VAZ's single models between 86.6 and 88.6 percent private accuracy, with the ensemble at 90.6](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-19.webp)

Three readings. Apart from the VGG16 on raw audio, every backbone lands between 87.8 and 88.6 (the paper's full table has a few more rows), so architecture choice was close to noise. The best single net is a raw-wave ResNet50, which argues against the habit of assuming spectrograms win. And the ensemble adds 2.0 points over that best single, about three times the 0.646 points that rank 10 got from 30 CIFAR networks, plausibly because VAZ mixed waveform and spectrogram inputs.

The repository holds only the 2D Keras part (Adam 1e-3, plateau schedule, early stop after 10 epochs) plus a pseudo-labelling notebook that keeps test clips above 0.9 probability. It also has one trick worth knowing, [in pseudocode](https://github.com/mifril/kaggle_tensorflow_speech_recognition/blob/master/src/merge_models.py): if the blend says `unknown` but some command word exceeds a floor probability, zero the unknown score and take the argmax again. The paper says tuning the unknown threshold "helps a little"; the submitted value is not recorded. There is no licence, and the released code does not run as published (a method is called without `self`).

**Assessment.** The table is the most honest single-model evidence in this competition and every row is well below the pseudo-label teams' blends. The unknown override is a calibration knob that fixes a class-mix mismatch after training; it is free to try and easy to overfit to a public board.

### Rank 7, GREAT@SHU: mixup on waveforms, then distil

JihaoLiu's ["newbie" writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730) has the clearest score ladder: VGG11 on a 40x98 log-mel, "0.86 private LB"; add a log-mel plus MFCC ensemble, 0.88; add **mixup**, 0.89; final ensemble "0.909 private LB" (selected file 0.90790). Mixup ([Zhang et al.](https://arxiv.org/abs/1710.09412)) blends two training clips and their labels with the same weight: a clip that is 70% "yes" and 30% "no" with the target 0.7 yes, 0.3 no. The weight is drawn from a Beta distribution; "alpha is set to 2", after trying 2, 4 and 6. They mixed raw waveforms ("you're just adding two waves file with weight?" "Yes."). A subtle consequence: mixup models produce softer scores, so mixing them with ordinary models needs a weight, "C=0.5*B + A ... 0.5 works well for my model". A distilled small model reached "0.90 private LB, which runs very fast", using [a public model-compression repo](https://github.com/chengshengchan/model_compression). That repository is a third party's CIFAR-10 project, not the team's code, and its loss is a sigmoid cross-entropy on temperature-scaled logits plus a squared logit difference, not the usual softmax divergence; whether the team changed it is unknown.

**Assessment.** This is the cleanest ablation ladder among the writeups: two points from adding a second feature, one from mixup, two from the final ensemble. The distilled 0.90 model is a strong result for a small budget. The weighted blend of mixup and non-mixup models is a detail many miss: mixup lowers peak probabilities, so a plain average lets the other model dominate.

![Mixup of two waveforms, heavy noise at twice the voice, and 2,000 heard errors](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-13.webp)

### Rank 9, Gold Gazua: listen to your errors, then drown the voice

Sukjae Cho's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47618) has the most human move: he listened to about 2,000 misclassified validation clips. "I identified 640 silences, 121 mislabels." A third of his "errors" had no word in them. His model was a 1D convnet, "10 pooling layer, used kernel size 9, filter count 256 for first layer", with folds split "by person id"; teammate Ildoo Kim brought a VGG-like network on high-resolution mel spectrograms. Time shifting meant padding each clip with random noise front and back to 20,000 samples.

The breakthrough came "2 days just before deadline": "adding heavy noise augmentation while keeping noise vs signal ratio doesn't exceed 2 (yes, noise can be twice louder than voice) ... Just with this augmentation, same model (resnet-like net) got public LB score .898." The right panel of the figure above draws that ratio. Pitch, volume and speed changes "didn't help much or even harmed". Head detail: replacing global average plus max pooling with max pooling alone and a single dense layer, with batch norm instead of dropout, worked better. No team repository turned up. Ildoo Kim's earlier threads show the two sticking points they worked through, [telling `on` from `off`](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/45515) and [predicting silence](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46497) at all.

**Assessment.** Listening to errors is the most transferable habit in the whole competition: 640 of about 2,000 "mistakes" had no speech, which no metric would have shown. The heavy noise result (0.87 to 0.898 public across changes, with noise the last step) teaches that augmentation strength should be set by how bad the real recordings are, not by what still sounds clean. It is also dataset-specific: the same range could hurt on quiet close-mic audio.

### Rank 10, but: borrow CIFAR-10 networks

tugstugi's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/48546) and [repository](https://github.com/tugstugi/pytorch-speech-commands) treat each clip as a tiny image ("40x32 mel-spectrum which is quite similar to CIFAR 10"; the README says 32x32) and run CIFAR-10 networks unchanged: ResNeXt29 8x64, DenseNet-BC 190, WideResNet 28-10 and 52-10, DPN92, VGG19 BN. Training: SGD with `ReduceLROnPlateau` for 70 epochs, learning rate 0.01, batch 96. Best single: "ResNext trained with all data and with crop: 0.89886 (same as the 43-th place in LB!)". The striking number is the ensemble gain: "The difference between our best model and the ensemble with 30 models is only 0.00646." After the competition, mixup on mel spectrograms lifted VGG19 BN to 0.89839 and WideResNet 52-10 to 0.90355.

The [README](https://github.com/tugstugi/pytorch-speech-commands) reports both scores for every network, which makes it a real ablation table (private leaderboard, with and without averaging time crops; no licence, so numbers only):

| Model | Local test % | Private | Private with crops |
|---|---|---|---|
| VGG19 BN | 97.34 | 0.87454 | 0.88030 |
| ResNet32 | 96.18 | 0.87078 | 0.87419 |
| WRN-28-10 | 97.94 | 0.88546 | 0.88699 |
| WRN-28-10, dropout | 97.70 | 0.89580 | 0.89568 |
| WRN-52-10 | 98.04 | 0.88159 | 0.88323 |
| ResNeXt29 8x64 | 97.19 | 0.89533 | 0.89733 |
| DPN92 | 97.19 | 0.89075 | 0.89286 |
| DenseNet-BC 190 | 97.12 | 0.89369 | 0.89521 |
| VGG19 BN + mixup | 97.48 | 0.89521 | 0.89839 |
| WRN-52-10 + mixup | 97.45 | 0.90273 | 0.90355 |

![Paired dots showing mixup raising VGG19 and WideResNet private scores by about two points](/imgs/blogs/kaggle-tensorflow-speech-commands-solutions-20.webp)

Mixup is worth about 1.8 to 2.1 points here and crop averaging under 0.6. Local accuracy does not rank the models: WRN-52-10 tops the local column and ranks sixth of eight on the private one before mixup. The released [mixup](https://github.com/tugstugi/pytorch-speech-commands/blob/36f3cd9e0d2b2d50cf4b023c9af1544fdfeeb886/mixup.py#L17-L52) blends log-mel inputs with a weight from Beta(2,2). The augmentation chain works on the [STFT](https://github.com/tugstugi/pytorch-speech-commands/blob/36f3cd9e0d2b2d50cf4b023c9af1544fdfeeb886/transforms/transforms_stft.py#L14-L99) (stretch, shift, noise mix up to 0.45) so it need not be recomputed, and training is SGD at 0.01, weight decay 1e-2, batch 96 for 70 epochs, from 1.5 minutes per epoch (VGG19) to 20 (DenseNet190). The released code uses 32 mel bins although the forum says 40x32.

**Assessment.** Mixup is the big lever for this team and it was found after the deadline, which is the cheapest kind of lesson to borrow. The 30-model ensemble bought only 0.00646, which says the models made the same mistakes; mixing input types, as VAZ did, is how to get more out of averaging.

### Rank 21, CMSoft-PratiCanto: attention over time

Douglas125's [post](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/64373) links a post-competition [paper](https://arxiv.org/abs/1808.08929): an 80-band mel spectrogram computed in-network (1,024-point FFT, hop 128), convolutions along time only, two bidirectional LSTMs, and **attention** (the middle LSTM output is a query that weights every moment). 202K parameters, 95.6% on the dataset's own 12-command split, not a Kaggle score; Adam at 0.001, batch 64, up to 40 epochs on a K80. The team's actual private score was 0.90308.

The paper's 12-command comparison (dataset split, version 1 unless noted):

| Model | Accuracy % | Parameters |
|---|---|---|
| res15 | 95.8 | 238K |
| res8 | 94.1 | 110K |
| DS-CNN | 95.4 | 498K |
| ConvNet on raw audio | 89.4 | 700K |
| Attention RNN | 95.6 | 202K |
| Attention RNN, version 2 data | 96.9 | 202K |

The [repository](https://github.com/douglas125/SpeechCmdRecognition) is MIT-licensed. The attention head, from [`SpeechModels.py`](https://github.com/douglas125/SpeechCmdRecognition/blob/e965a72a8d1dedf490d4eba1996b2f3bb74eacdf/SpeechModels.py#L41-L57):

```python
    xFirst = L.Lambda(lambda q: q[:, -1])(x)  # [b_s, vec_dim]
    query = L.Dense(128)(xFirst)

    # dot product attention
    attScores = L.Dot(axes=[1, 2])([query, x])
    attScores = L.Softmax(name='attSoftmax')(attScores)  # [b_s, seq_len]

    # rescale sequence
    attVector = L.Dot(axes=[1, 1])([attScores, x])  # [b_s, vec_dim]
```

`x` is the output of two bidirectional LSTMs, one vector per frame. One frame is projected to a query, each frame is scored against it, softmax turns scores into weights over time, and the last line takes the weighted sum. The paper says the query comes from the middle frame and the 2018 code did use a middle index; the current code uses the last frame. The paper also reports that the model trained on all data would have scored 92.8% on the leaderboard, using a later data release and test labels; that is not comparable with any 2018 score.

**Assessment.** For on-device use this is a strong point on the size curve. As evidence about the competition it is weak, because it was never scored there in this form.

### Rank 64, AInstein: a recurrent ensemble with high-confidence pseudo-labels

Subhojeet Pramanik's [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47687) ensembled 13 models drawn from a convolutional LSTM, LSTM-L, C-RNN, GRU-L (from the [Hello Edge keyword-spotting paper](https://arxiv.org/abs/1711.07128)) and a ResNet, on MFCCs and spectrograms, with background-noise and time-shift augmentation. Each model was "retrained on a combination of the train set and psuedo labelled test set (only predictions with 95%+ confidence were used)". Final blend: "weighted averaging worked better than stacking using linear regression on private leaderboard." The leaderboard shows 0.89639 private.

The [code](https://github.com/subho406/TF-Speech-Recognition-Challenge-Solution) is GPL-3.0 and lists per-model settings: Adam, cross-entropy, 15,000 to 54,000 steps, batch 100 or 256, one Tesla P100. The pseudo-label rule is two lines of the [labelling notebook](https://github.com/subho406/TF-Speech-Recognition-Challenge-Solution/blob/bdae14b8ee2a5c81ca4c2fee4508c3ac9d45d34f/notebooks/08%20Psuedo%20Labelling.ipynb):

```python
sure_files=list(predictions[pred_mat.max(axis=1)>0.95]['fname'])
sure_preds=list(predictions[pred_mat.max(axis=1)>0.95]['label'])
```

The first keeps the names of test clips whose top probability exceeds 0.95, the second their predicted classes; the notebook then copies those files into the training folders. A single threshold of 0.95 for every class is the opposite choice to Heng's 0.5 for background: it keeps few of exactly the clips that differ most from training.

**Assessment.** Recurrent models added variety but the score stayed under 0.90, consistent with the pattern that data handling mattered more than the family of network.

## 9. Every other writeup

Four more writeups sit lower on the board and show which ideas stall below 0.90.

**Recurrent and CTC models.** Andres Torrubia (rank 166, [post-deadline experiment](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47827)) ran an unmodified DeepSpeech model from `deepspeech.pytorch` with GRU layers, trained with **CTC loss** (the model spells the word letter by letter and CTC handles the alignment; see [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment)), `^` as the silence transcript, batch 512 for 200 epochs on 2 GPUs, and a beam decoder with a small language model he built from the greedy decoder's outputs. "One single model with almost no tuning achieves 0.86044 private LB", in a 1-day experiment. huschen (rank 247, [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/56074), [code](https://github.com/huschen/kaggle_speech_recognition)) used filter-bank spectrograms into convolutional residual layers and a backward LSTM with CTC over characters, 5 folds, "No test data is used in training". One run took about 60 minutes on a P100; the 5-fold average scored 0.89874 private, and a word-level variant (CTC sequence length 1) scored 89.416% private for one run. These are late submissions made after the deadline; his leaderboard entry is 0.86596. He reports a "High false negative rate" for the character model. His MIT-licensed [augmentation](https://github.com/huschen/kaggle_speech_recognition/blob/cddac0b195a369c3c480a075b34c9981c47e7bd8/util_data.py#L390-L421) scales noise to the clip's own peak:

```python
    fg_max = np.abs(fg_audio).max()
    if fg_max == 0:
      # the silence foreground audio
      volumn_max = 1
    else:
      volumn_max = fg_max * bg_nsr
    bg_noise = select_bg_audio(bg_audios, target_length, volumn_max)
```

The first two branches give silent clips full-scale noise, and every word gets noise in proportion to its loudness (`bg_nsr` is 0.5 here), so quiet speakers are not drowned.

**Simple CNNs with careful silence.** Bai Li (rank 193, [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47633)) used VGG16 on LibROSA spectrograms from the GCommandPytorch codebase and gives a clean ladder: amplitude-threshold silence 0.78; add the openSMILE LSTM voice-activity detector ("every 0.05 seconds, it outputs a probability that someone is talking") 0.81; hyperparameter tuning 0.85; train on 100% of the data 0.86; majority vote of 3 seeds 0.87. "Adam didn't produce good results, and SGD with momentum worked better." Each epoch took about 10 minutes on a GPU.

**Many models, small differences.** Ross Wightman (rank 94, [writeup](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47841)) started in TensorFlow Slim with MFCC 2D and raw 1D models ("conv1d_basic3" nearly matched the 2D ones), 0.82 to 0.84 public; moved to PyTorch with a librosa augmentation pipeline, 0.85 to 0.87 "after some manual silence class boosting, and 0.89 after basic ensembling". He tried triplet loss as "the 'proper' answer to the unknown class" but "I have yet to make the Triplet Loss converge". His [PyTorch code](https://github.com/rwightman/pytorch-commands) and [TensorFlow code](https://github.com/rwightman/tensorflow-speech_commands) show 64-band MFCCs with per-clip normalisation, silence and unknown at 11% each, noise on 70% of clips, DPN and ResNet backbones at 0.85 to 0.87 single, averaged in log space, and a rule that calls any clip with a top probability under 0.2 silence. His private score was 0.89228. His summary is the best one-line lesson of the lower board: "there wasn't a huge variability from model to model, augmentation, dataset handling, and training hyperparams had had bigger impact."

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
- **Test pseudo-labels: all of the top four.** The figure marks what the writeups say. Code adds O'Malley (rank 2, background classes only), so ranks 1 to 4 and 64 all used the test set in training, and the released notebooks of ranks 8 and 6 (the latter by inference) do too. This is the technique most concentrated at the top.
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
2. **The reject classes are the competition.** Silence and unknown were 2 of 12 labels and most of the difficulty. Every top-four team built them deliberately: generated silence (Little Boat, high five), a confidence-plus-power rule (high five), lower pseudo-label thresholds (Heng), pseudo-labels for those two classes only (O'Malley).
3. **Pseudo-label with a guard.** Heng's accept-only-if-better-on-both test, O'Malley's background-only reuse and Little Boat's re-sampling and one-epoch correction are two cheap ways to stop wrong labels compounding. Little Boat reports each scheme lifting a 0.87 model above 0.90.
4. **Shape the network to the axes.** O'Malley's single time-preserving model scored about 0.909, within 0.002 of a 30-model ensemble.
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

Ranks and scores come from the final Kaggle private leaderboard; technique claims come from the writeups, forum attachments, code and papers below.

**Competition**

- [Overview](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge)
- [Data page](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/data)
- [Private leaderboard](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/leaderboard)
- [Unsupervised use of the test set](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/43599)
- [Silence share and padding clips](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/44234)
- [Organiser welcome thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/43516)
- [Score gaps between ranks](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47632)
- [Eureka! removed from 4th](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47614)
- [Eureka! submission count](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47162)
- [My tricks and solution](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46945)
- [0.82 baseline with code](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46982)
- [0.86 models with code](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46988)
- [Ensembling 0.86 models](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47079)
- [0.90 and beyond](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47194)
- [Up versus off and slowed clips](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46046)
- [Special TensorFlow Prize winner](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47703)
- [Solution sharing thread](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47660)
- [On versus off](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/45515)
- [Silence generation](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/46497)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Heng-Ryan-See | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47728) | [See](https://github.com/see--/speech_recognition) | none |
| 2nd | Thomas O'Malley | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47715) | [repo](https://github.com/omalleyt12/speech_commands) | none |
| 3rd | Little Boat | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47722) | [repo](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution) | none |
| 4th | high five | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47674) | [repo, now 404](https://github.com/heyt0ny/TensorFlow-Speech-Recognition-Challenge-Solution) | none |
| 5th | ttagu99 & sjv | none | [repo](https://github.com/ttagu99/speech_recognition) | none |
| 6th | S4 | none | [likely member repo](https://github.com/olix20/google_keyword_detection_challenge) | none |
| 7th | GREAT@SHU | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47730) | none of their own | none |
| 8th | VAZ | none | [repo](https://github.com/mifril/kaggle_tensorflow_speech_recognition) | [paper](https://arxiv.org/abs/1810.02364) |
| 9th | Gold Gazua | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47618) | none found | none |
| 10th | but | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/48546) | [repo](https://github.com/tugstugi/pytorch-speech-commands) | none |
| 21st | CMSoft-PratiCanto | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/64373) | [repo](https://github.com/douglas125/SpeechCmdRecognition) | [paper](https://arxiv.org/abs/1808.08929) |
| 64th | AInstein | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47687) | [repo](https://github.com/subho406/TF-Speech-Recognition-Challenge-Solution) | none |
| 94th | Ross Wightman | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47841) | [PyTorch](https://github.com/rwightman/pytorch-commands) | none |
| 166th | Andres Torrubia | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47827) | none | none |
| 193rd | Bai Li | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/47633) | none | none |
| 247th | huschen | [discussion](https://www.kaggle.com/competitions/tensorflow-speech-recognition-challenge/discussion/56074) | [repo](https://github.com/huschen/kaggle_speech_recognition) | none |

**Code and earlier work**

- [Winners pipeline diagram](https://storage.googleapis.com/kaggle-forum-message-attachments/279938/8533/overall.png)
- [Winners final blend table](https://storage.googleapis.com/kaggle-forum-message-attachments/279938/8532/final.png)
- [Winners ensemble spreadsheet](https://storage.googleapis.com/kaggle-forum-message-attachments/279938/8534/ensemble_list.xlsx)
- [Heng class sampler](https://storage.googleapis.com/kaggle-forum-message-attachments/265667/8192/audio_processing_tf.py)
- [Heng SE-ResNet file](https://storage.googleapis.com/kaggle-forum-message-attachments/265701/8204/se_resnet3.py)
- [See pseudo routing](https://github.com/see--/speech_recognition/blob/724f5a8ea0f9cf8f3eb70288c87bf1d7f201bcb0/input_data.py#L85-L95)
- [See pseudo-label builder](https://github.com/see--/speech_recognition/blob/724f5a8ea0f9cf8f3eb70288c87bf1d7f201bcb0/create_pseudo_with_thresh.py#L29-L44)
- [See attention head](https://github.com/see--/speech_recognition/blob/724f5a8ea0f9cf8f3eb70288c87bf1d7f201bcb0/model.py#L805-L830)
- [O'Malley pseudo-label loader](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/train.py#L132-L145)
- [O'Malley VTLP layer](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/features.py#L68-L84)
- [O'Malley frequency warp](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/mel_matrix.py#L64-L73)
- [O'Malley volume equaliser](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/preprocessing.py#L151-L161)
- [O'Malley ensemble](https://github.com/omalleyt12/speech_commands/blob/e54f9de64e748524d8c21bf81d36abba91615a51/ensemble_sqrt.py#L20-L26)
- [Little Boat test mixing](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/data.py#L146-L162)
- [Little Boat base blend](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/base_average.py#L26-L31)
- [Little Boat fine-tune](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/trainer.py#L35-L47)
- [Little Boat pretraining labels](https://github.com/xiaozhouwang/tensorflow_speech_recognition_solution/blob/408c6ced2d498f6b22cfb62764c361d405611d0f/pretrain_data.py#L98-L106)
- [High five double-words picture](https://i.imgur.com/yeh7Sh7.png)
- [VAZ blend script](https://github.com/mifril/kaggle_tensorflow_speech_recognition/blob/master/src/merge_models.py)
- [Model compression repo](https://github.com/chengshengchan/model_compression)
- [but mixup](https://github.com/tugstugi/pytorch-speech-commands/blob/36f3cd9e0d2b2d50cf4b023c9af1544fdfeeb886/mixup.py#L17-L52)
- [but STFT augmentation](https://github.com/tugstugi/pytorch-speech-commands/blob/36f3cd9e0d2b2d50cf4b023c9af1544fdfeeb886/transforms/transforms_stft.py#L14-L99)
- [CMSoft model file](https://github.com/douglas125/SpeechCmdRecognition/blob/e965a72a8d1dedf490d4eba1996b2f3bb74eacdf/SpeechModels.py#L41-L57)
- [AInstein pseudo-label notebook](https://github.com/subho406/TF-Speech-Recognition-Challenge-Solution/blob/bdae14b8ee2a5c81ca4c2fee4508c3ac9d45d34f/notebooks/08%20Psuedo%20Labelling.ipynb)
- [huschen augmentation](https://github.com/huschen/kaggle_speech_recognition/blob/cddac0b195a369c3c480a075b34c9981c47e7bd8/util_data.py#L390-L421)
- [Wightman TensorFlow code](https://github.com/rwightman/tensorflow-speech_commands)

**Papers**

- [Speech Commands dataset (Warden, 2018)](https://arxiv.org/abs/1804.03209)
- [Distilling the knowledge in a neural network (Hinton et al., 2015)](https://arxiv.org/abs/1503.02531)
- [Improving LSTM-CTC based ASR with limited training data (2017)](https://arxiv.org/abs/1707.00722)
- [mixup (Zhang et al., 2017)](https://arxiv.org/abs/1710.09412)
- [Hello Edge (Zhang et al., 2017)](https://arxiv.org/abs/1711.07128)

**Related posts on this blog**

- [waveforms and spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment)
