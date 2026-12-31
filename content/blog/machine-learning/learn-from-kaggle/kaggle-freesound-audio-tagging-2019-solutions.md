---
title: "Kaggle Freesound Audio Tagging 2019: how the winners decided which noisy labels to trust"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 20 published writeups, the public code, lab journals and ablation tables from Freesound Audio Tagging 2019 (DCASE 2019 Task 2): 80 everyday sounds, a small hand-labelled set and an 80-hour set with guessed labels, and the many ways the top teams filtered, relabelled, down-weighted or quarantined those noisy labels to win a rank-based metric under a one-hour kernel budget."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "audio-tagging", "noisy-labels", "spectrogram", "mixup", "pseudo-labeling", "dcase"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 49
---

> **TL;DR.** Freesound Audio Tagging 2019 (April 4 to June 11, 2019, 880 teams, USD 5,000) asked for 80 probabilities per clip: is there a dog barking, a guitar, rain, a zipper? Training came in two piles: a **curated** pile of 4,970 clips (10.5 hours) labelled carefully by people, and a **noisy** pile of 19,815 clips (about 80 hours) cut from Flickr videos, with labels guessed from tags. The test set was labelled like the curated pile. Pretrained models were banned and inference ran in a one-hour GPU kernel. **Ruslan Baikulov won (private lwlrap 0.75980)** with a small attention CNN trained from scratch, curated clips partly relabelled by hand, a trusted slice of the noisy set and a softened loss on the rest. The top three finished within 0.00088, and a Kaggle re-run bug swapped first and second after the deadline. **The lesson:** everyone agreed that mixing clips helps; they disagreed on the noisy labels, and the winners measured, on curated folds, how much of that noise they could afford to believe.

The recipe strip below is the series' running summary, filled with the winner's choices. Five slots hold what had become 2019 defaults; the **Labels** slot decided this competition, and it gets most of this post.

![Rank 1 recipe strip: six slots from front end to inference, with the winner's choices for Freesound Audio Tagging 2019](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-2.webp)

**20 writeups found, all covered**: ten get full sections (ranks 1 to 9, plus rank 11 because rank 10 published nothing), the other ten a technique paragraph each. Kernels-only mechanics are explained in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work); the audio version is the series opener, [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work).

## 1. The task by ear

Picture a sound librarian handed 4,000 short recordings and 80 words (*bark, acoustic guitar, applause, chewing, drip, keys jangling, male speech, rain, zipper*, and so on) who must write a confidence next to every word for every recording. Several words can be true at once: a street clip can hold traffic, speech and a bicycle bell. That is **multi-label audio tagging**.

A model cannot listen, so competitors turned each clip into a picture. A **spectrogram** is a picture of sound: time runs left to right, pitch bottom to top, and darkness means loudness at that pitch at that moment. A **log-mel spectrogram** squeezes the pitch axis the way human hearing does and measures loudness in decibels. A bark is a short dark vertical smudge (brief, many pitches at once); a guitar note is a stack of thin horizontal lines, its harmonics; speech is a wavy band of those stacks. [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception) builds spectrograms from scratch, and [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals) derives the Fourier transform underneath.

![Sound card: a clean curated bark clip, a long noisy Flickr clip tagged bark where the bark is faint, and a curated-style test clip with guitar and speech](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-1.webp)

The sound card above is the key picture. Left, a **curated** training clip: a few seconds, clean, the labelled sound obvious (4,970 such clips, about 75 per class, 10.5 hours). Middle, a **noisy** training clip: fifteen seconds of a Flickr video soundtrack tagged *bark* because the uploader typed "dog", with speech and wind across most of it and a bark you may or may not hear (19,815 clips, 300 per class, about 80 hours, 1.2 labels per clip on average). Right, a **test** clip, labelled by people like the curated set. The organisers' data page warned that this source difference meant a domain mismatch between noisy training data and test data was expected.

So a competitor had eight times more noisy audio than clean audio, and every hour of it came from the wrong place.

## 2. What made it hard

Three constraints stacked up, and each one shaped the winning recipes.

**The noisy pile lies in two ways.** Its labels are sometimes wrong (a "bark" clip with no audible bark), and even right labels sit in different sound: long, compressed video soundtracks full of talking. The rank-19 writeup found *slam* clips that were basketball, *tap* clips that were tap dancing and a lot of speech inside non-speech classes. Train on the noisy pile as if it were curated and the model learns the wrong sounds; ignore it and you discard most of your data.

**Nothing pretrained was allowed.** "External data and pre-trained models are **not** allowed." Every network was trained from scratch, which is why the top of the leaderboard is full of small CNNs designed for spectrograms. 9th place measured a DenseNet121 at 0.836 local CV against 0.872 for their small CNN.

**Kernels only, with a hard clock.** Final predictions came from offline Kaggle notebooks (at most 1 hour on GPU or 4 on CPU), re-run on a hidden stage-2 test set roughly three times the public one. Eric Bouteillon (8th) predicted the public test in under 1,000 seconds so the private set would take about 3,000, inside the 3,600-second limit with a 20% margin.

| Assumption a newcomer brings | Reality in this competition |
|---|---|
| More training data always helps | Raw noisy data helped some pipelines and hurt others; what helped was the right subset, used the right way |
| Start from an ImageNet model | Banned; small CNNs designed for spectrograms won |
| Validate on a random split of all training data | Validate on curated clips only, because the test set is curated-like |
| Tune for the public leaderboard | The public board used about a quarter of the test clips; the stage-2 re-run decided the prizes |

## 3. The metric on a toy example

The score is **lwlrap**, short for *label-weighted label-ranking average precision*. The plain-English version: for every clip, sort the 80 labels by your score. For every label that is truly present, ask "what fraction of the labels I ranked at or above this one are actually present?" Average those fractions over every true label in the test set, giving each one equal weight.

![Worked lwlrap example: three clips, four labels each, ranked by score, with the precision at each true label and the final average](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-3.webp)

The toy above has three clips and four classes. Clip A is a guitar, ranked first: precision 1. Clip B holds rain and speech; rain is ranked first (precision 1), speech third behind a wrong *bark*, so at rank 3 two of the three labels are true (precision 2/3). Clip C is a bark ranked second behind *guitar*: precision 1/2. The four true labels average to (1 + 1 + 0.67 + 0.50) / 4 = 0.79. Averaging per clip instead would give 0.78, because clip B has two true labels and lwlrap counts each one. Here is the same computation as an illustrative toy, not any team's code:

```python
import numpy as np

def lwlrap(truth, scores):
    """Label-weighted label-ranking average precision (illustrative toy)."""
    hits, total = 0.0, 0
    for y, s in zip(truth, scores):
        order = np.argsort(-s)                 # labels, best score first
        rank_of = np.empty_like(order)
        rank_of[order] = np.arange(1, len(s) + 1)
        for k in np.flatnonzero(y):            # every true label of this clip
            r = rank_of[k]
            # how many true labels sit at rank r or better?
            above = sum(1 for j in np.flatnonzero(y) if rank_of[j] <= r)
            hits += above / r
            total += 1
    return hits / total

labels = ["bark", "guitar", "rain", "speech"]
truth = np.array([[0, 1, 0, 0],    # clip A: guitar
                  [0, 0, 1, 1],    # clip B: rain + speech
                  [1, 0, 0, 0]])   # clip C: bark
scores = np.array([[.1, .7, .3, .2],
                   [.4, .1, .6, .3],
                   [.3, .5, .2, .1]])
print(f"lwlrap = {lwlrap(truth, scores):.4f}")
```

```console
lwlrap = 0.7917
```

Two consequences mattered to the winners. First, only the **order** of labels within a clip counts; a model that outputs 0.3 for the right label and 0.2 for every wrong one scores perfectly. Dmytro Danevskyi (3rd) built his loss around exactly that observation. Second, because a single clip contributes once per true label, rare multi-label clips weigh a little more than single-label ones.

## 4. The scorecard

![Top 10 private lwlrap as a dot plot, with the 0.00067 gap between first and second and the post-deadline swap marked](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-4.webp)

The top ten sit inside 0.0158 lwlrap, the top three inside 0.00088. After the deadline Kaggle announced "a bug related to dataset versioning" (topic 98017) and re-ran affected kernels; the community solution index records that the eventual 1st place had been 2nd before the fix, and vice versa. The API shows a public score of 0.00000 for every team, so stage-1 public numbers survive only where a writeup quoted them.

| Rank | Team | Private lwlrap | Family | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Ruslan Baikulov | 0.75980 | attention CNN, stacked | hand relabelling, trusted noisy subset, Lsoft on noisy, SigmoidConcat mixing | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924) |
| 2 | the art of ensemble | 0.75913 | 9-layer CNN, stacked | max over time, average over pitch; global clip statistics; noisy pretraining | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815) |
| 3 | Dmytro Danevskyi | 0.75892 | shallow 2D + 1D CNNs | rank loss (LSEP), frequency channel, OR-mixup, iterative noisy pseudo-labels | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97926) |
| 4 | [kaggler-ja/AIMS] OUmed | 0.75787 | ResNet34 + EnvNet-v2 | separate heads for curated and noisy, sharpened soft pseudo-labels | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440) |
| 5 | Janek Ebbers | 0.75521 | CRNN | superposition mixup, frequency warping, masking, SWA | [repo + paper](https://github.com/fgnt/upb_audio_tagging_2019) |
| 6 | Miguel Pinto | 0.75421 | fastai xresnets | flips as new labels (320 in total), loss only on unsolved samples | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96680) |
| 7 | [kaggler-ja] Shirogane | 0.75302 | InceptionV3 + custom CNN | sox-augmented copies, Strength Adaptive Crop, noisy warm-up | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97812) |
| 8 | Eric Bouteillon | 0.75190 | simple CNN + VGG16 | four-stage warm-up pipeline, SpecMix | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382) |
| 9 | 4 people | 0.74835 | small fast CNNs | 64 mels at 4 s, curated + 5k best noisy | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409) |
| 10 | [ods.ai] Beyer Dynamic 770 Pro | 0.74399 | not published | no writeup | no writeup |
| 11 | Kuaiyu | 0.74140 | InceptionV3 + cnn-8 | weighted loss on noisy labels, geometric blend | [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344) |

Ranks 1, 8 and 9 started from mhiro2's public simple-CNN kernel, and ranks 1, 6, 8 and 9 from daisukelab's public preprocessing notebook. The leaderboard was decided by what teams did on top of a shared baseline, which makes it an unusually clean experiment in label handling.

## 5. The winning solution: Ruslan Baikulov

### The intuition: trust is a dial, not a switch

A careful editor handed a stack of tip-offs neither believes nor discards them all: they trust the ones that match what they know, check the suspicious ones by hand, and mark the rest "unconfirmed". Baikulov's pipeline does the same with three label sources: curated clips (believed, the worst re-checked by ear), noisy clips earlier models scored well on (believed, some relabelled), and the remaining noisy clips (barely used, and only with a softened loss).

His public material is unusually complete. There is the [short writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924), the [MIT-licensed repository](https://github.com/lRomul/argus-freesound) with the label correction files, and a public [lab journal spreadsheet](https://docs.google.com/spreadsheets/d/1uOp2Du3CROtpg7TuSFmSejyXQe2Dp8DGh5Dm5onBWfc/edit) with a cross-validation (CV) score and often a public leaderboard (LB) score for each experiment. Most of the numbers below come from that journal.

### The mechanism, slot by slot

**Front end.** Log-mel spectrograms (44.1 kHz, silence trimmed, 128 mel bands, FFT 2,560, hop 690, 20 Hz to 22,050 Hz), following daisukelab's preprocessing, plus two channels holding the first and second time derivatives (librosa deltas, all channels divided by 100), so the network sees loudness, its rate of change and its acceleration. Crops are 256 frames, about 4 seconds; short clips are padded either by repetition or with the minimum value, half the time each.

**Backbone and head.** He started from mhiro2's public CNN, and "after numerous experiments ... was modified with attention, skip connections, and auxiliary classifiers" (AuxSkipAttention in the README). The code shows four blocks of two 3x3 convolutions with 64, 128, 256 and 512 channels. The outputs of blocks 1 to 3 are pooled to a common size and concatenated with the last block (2,048 channels), passed through CBAM (a light channel-then-spatial attention module), pooled globally and classified by a small two-layer head. Three extra classifiers hang off the skip points with loss weights 0.4, 0.2 and 0.1 beside the main head's 1.0; only the main head is read at test time. No pretrained weights, since the rules banned them.

![Rank 1 AuxSkipAttention: three skip taps from the early blocks joined with the deep features, reweighted by attention, with faded auxiliary classifiers that are used only in training](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-17.webp)

**Why these parts.** A clap is decided by a fine onset pattern that early layers see, while "traffic" is a long texture that only deep layers summarise. Skips let the classifier use both, and auxiliary losses push the early blocks to be useful by themselves when there are only a few thousand trusted clips. The journal puts the plain attention model at CV 0.8684, concatenated skips at 0.8702, skips with dropout at 0.8726 and auxiliary losses at 0.8754. That is 0.007 across three changes: real, but small.

**Labels: the slot that won.** Four moves, each stated in the writeup:

1. "Hand relabeling of the curated dataset samples with a low score": curated clips that earlier models scored badly were listened to and corrected by hand (the author confirmed in the comments that this touched training data only, which the rules allowed).
2. "Training with BCE on noisy samples with a high lwlrap score by previous models": noisy clips whose given labels previous models already agreed with are treated as trustworthy.
3. "BCE on curated, Lsoft [3] with beta 0.7 on noisy data": the rest of the noisy set gets a softened loss.
4. "Use different probabilities for sampling curated and noisy data."

The repository's two JSON files show how much work moves 1 and 2 were. `corrections.json` lists 73 curated files: 58 relabelled and 15 removed. `noisy_corrections.json` has 8,744 entries: 6,999 marked "remove" from the plain noisy pool and 1,745 given labels. The journal keeps the reasoning per file (its score, the given labels, what the model predicted, the decision, sometimes "not sure").

![Rank 1 label cleaning drawn as two funnels: a few dozen curated clips fixed by ear and several thousand noisy clips removed or relabelled](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-18.webp)

![Rank 1: the batch mix from the released training script, and Lsoft bending two noisy labels toward the model's prediction](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-5.webp)

The left panel shows the batch mix in the released `train_folds.py`: 57% curated, 42% corrected noisy and 1% plain noisy. So noisy audio was far from discarded. What was nearly discarded was the *uncorrected* noisy pool, which made up one sample in a hundred. The right panel shows **Lsoft**, a bootstrapping loss from Fonseca et al.: before binary cross-entropy, the target moves part of the way toward the model's own prediction,

$$
t_{\text{soft}} = \beta\, y + (1 - \beta)\, \hat{p}, \qquad \beta = 0.7,
$$

where $y$ is the given label (0 or 1), $\hat{p}$ the model's current sigmoid output (no gradient flows through it), and $\beta$ how much the given label is believed. A *bark* tag the model cannot hear (prediction 0.20) becomes a target of 0.76; an untagged class it hears loudly (0.90) becomes 0.27. An illustrative toy mirroring the repo's [`l_soft`](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py):

```python
import numpy as np

def bce(p, t, eps=1e-7):
    """Binary cross-entropy for one clip, averaged over its labels."""
    p = np.clip(p, eps, 1 - eps)
    return float(np.mean(-(t * np.log(p) + (1 - t) * np.log(1 - p))))

def lsoft_target(label, pred, beta=0.7):
    """Bootstrapped target: trust the given label beta, the model 1 - beta.
    In training the prediction is detached (no gradient flows through it)."""
    return beta * label + (1 - beta) * pred

# One noisy clip, two of its 80 labels (illustrative values):
# "bark" is in the metadata tags, but the model hears no bark;
# "speech" is not tagged, but the model hears plenty of it.
label = np.array([1.0, 0.0])      # [bark, speech] as given
pred  = np.array([0.20, 0.90])    # model's sigmoid outputs

target = lsoft_target(label, pred)
print("Lsoft target :", np.round(target, 2))
print(f"BCE vs given labels  : {bce(pred, label):.3f}")
print(f"BCE vs Lsoft targets : {bce(pred, target):.3f}")
```

```console
Lsoft target : [0.76 0.27]
BCE vs given labels  : 1.956
BCE vs Lsoft targets : 1.493
```

The loss on this disputed clip drops by about a quarter: a wrong label still pulls, just less hard. The implementation detail that matters is in the released loss: the bootstrapped target is computed under `torch.no_grad()`, and it is applied per sample according to a source flag, so curated and corrected-noisy clips keep plain cross-entropy.

**Augmentation.** SpecAugment (up to two masks, up to 15% of frequency and 20% of time, half the time), random resized crop at probability 0.33 ("helps a lot, but I can't explain why"), and two **mixers** applied to 80% of samples: SigmoidConcat 60% of the time and ordinary add-mixing 40%.

![Two ways to mix clips: the add mixer overlays two spectrograms with a weight, the SigmoidConcat mixer splices them in time with a soft seam and keeps both labels at 1](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-6.webp)

The **add mixer** is ordinary mixup: overlay clip Y on X with weight alpha drawn uniformly from 0 to 0.5, and mix the labels by the same weight. The **SigmoidConcat mixer** is Baikulov's own. Here it is, from [`src/mixers.py`](https://github.com/lRomul/argus-freesound/blob/master/src/mixers.py) (MIT licence, Ruslan Baikulov):

```python
class SigmoidConcatMixer:
    def __init__(self, sigmoid_range=(3, 12)):
        self.sigmoid_range = sigmoid_range

    def sample_mask(self, size):
        x_radius = random.randint(*self.sigmoid_range)

        step = (x_radius * 2) / size[1]
        x = np.arange(-x_radius, x_radius, step=step)
        y = torch.sigmoid(torch.from_numpy(x)).numpy()
        mix_mask = np.tile(y, (size[0], 1))
        return torch.from_numpy(mix_mask.astype(np.float32))

    def __call__(self, dataset, image, target):
        rnd_image, rnd_target = get_random_sample(dataset)

        mix_mask = self.sample_mask(image.shape[-2:])
        rnd_mix_mask = 1 - mix_mask

        image = mix_mask * image + rnd_mix_mask * rnd_image
        target = target + rnd_target
        target = np.clip(target, 0.0, 1.0)
        return image, target
```

Line by line: `sample_mask` draws a radius between 3 and 12 and evaluates a sigmoid on an evenly spaced grid from minus the radius to plus the radius, one value per time frame. `np.tile` repeats that ramp for every mel band, so the mask varies only along time. The image is the base clip weighted by the mask plus the random clip weighted by its complement, so the random clip owns the start and the base clip owns the end. The target is the **sum of the two label vectors clipped at 1**, a union rather than a weighted average. A small numpy replay of the ramp shows what the radius does:

```python
def sigmoid_mask(width, radius):
    """Same ramp as the repo's SigmoidConcatMixer: a sigmoid over [-radius, radius)."""
    x = np.arange(width) * (2 * radius / width) - radius
    return 1 / (1 + np.exp(-x))

width = 256                       # frames in one training crop, about 4 s
for radius in (3, 12):            # the two ends of the released range
    m = sigmoid_mask(width, radius)
    seam = int(np.sum((m > 0.1) & (m < 0.9)))
    print(f"radius {radius:2d}: weight of the base clip at frames 0/64/192/255 = "
          f"{m[0]:.2f} {m[64]:.2f} {m[192]:.2f} {m[255]:.2f}; "
          f"seam is {seam} frames = {seam * 690 / 44100:.2f} s")

bark, speech = np.array([1.0, 0.0]), np.array([0.0, 1.0])
print("SigmoidConcat label:", np.clip(bark + speech, 0, 1))
print("Add mixer, alpha 0.3:", np.round(0.7 * bark + 0.3 * speech, 2))
```

```console
radius  3: weight of the base clip at frames 0/64/192/255 = 0.05 0.18 0.82 0.95; seam is 187 frames = 2.93 s
radius 12: weight of the base clip at frames 0/64/192/255 = 0.00 0.00 1.00 1.00; seam is 47 frames = 0.74 s
SigmoidConcat label: [1. 1.]
Add mixer, alpha 0.3: [0.7 0.3]
```

At radius 12 the crop is two clips joined by a crossfade under a second long. At radius 3 the crossfade covers most of the crop. In both cases each sound is close to full strength somewhere, so calling both labels fully present is defensible, and it matches test clips where sounds take turns.

**Inference and stacking.** Each CNN reads the whole clip as 256-frame tiles with a step of 128, averages over tiles, and takes the geometric mean over five folds. Seven experiments make up level one (35 networks). Their 7 x 80 = 560 probabilities feed three small multilayer perceptron stackers (level two), whose settings came from random search; training randomly crops the tile axis, which augments the stacker itself. "The geometric mean of 7 first-level models and 3 second-level models" is the final output, ten terms in all. The seven were "chosen by enumeration of combinations of training experiments to finding the highest CV score". One of them has a BiLSTM added, kept for diversity even though it scored lower alone. Training used mixed precision, batch 128, Adam at 0.0009, reduce-on-plateau and early stopping, on a 12 GB fp16 GPU such as a 2080 Ti.

### The ablations, from the lab journal

CV is out-of-fold lwlrap on curated clips only; LB is the stage-1 public score. A dash means the journal records none. Source: the [lab journal](https://docs.google.com/spreadsheets/d/1uOp2Du3CROtpg7TuSFmSejyXQe2Dp8DGh5Dm5onBWfc/edit).

| Change | CV | Public LB |
|---|---|---|
| First light model | - | 0.636 |
| mhiro2-style CNN with searched hyperparameters | 0.8070 | 0.649 |
| Same, predicting by crops instead of the whole image | - | 0.661 |
| Add a second clip at random weight | - | 0.678 |
| 0.33 of samples from noisy with Lsoft | - | 0.679 |
| SigmoidConcat mixer | 0.8585 | 0.692 |
| Delta channels | 0.8669 | 0.697 |
| Attention model | 0.8684 | - |
| Skip connections with dropout | 0.8726 | 0.713 |
| Auxiliary losses | 0.8754 | 0.71 |
| Dropout 0.3 | 0.8776 | 0.719 |
| + random resized crop, p 0.33 | 0.8807 | - |
| Plain noisy 0.20, dropout 0.4 | 0.8819 | 0.726 |
| Sampling 0.01 plain, 0.42 corrected noisy | 0.8848 | - |
| 7 CNNs + 3 stackers (the released pipeline) | 0.9044 | 0.742 |

![Rank 1 public leaderboard climbing from the first model to the stacked submission, with the biggest steps from early label and mixing changes and from stacking](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-16.webp)

Several isolated tests are worth reading closely:

| Test | With | Without or alternative |
|---|---|---|
| Curated label corrections (auxiliary 001 vs 004) | 0.8754 | 0.8740 |
| Own corrections vs the organisers' official ones | 0.8822 | 0.8768 |
| Lsoft beta 0.8 / 0.6 around the default | 0.8819 | 0.8808 |
| Plain noisy share 0.12 vs 0.0 | 0.8802 | 0.8743 |
| RNN added after the convolutions | 0.8743 | lower than the non-RNN models |
| Time stretch and pitch shift vs wrap padding only | 0.8638 | 0.8627 |

**How to read this.** Almost every single change is worth 0.001 to 0.006 CV, and the journal reports one run each, so several of these rows are inside seed noise. Hand relabelling, the move everyone remembers, measured +0.0014 CV on its own. Beta barely matters in the 0.6 to 0.8 range. Keeping some noisy data (+0.006 over none) matters more than which variant of the loss it gets. The two large jumps are elsewhere: the early public climb (0.649 to about 0.697 through whole-clip handling, mixing and delta features) and the ensemble, which lifts the best single model from CV 0.8848 to 0.9044, a gain of 0.0196, and LB from about 0.726 to 0.742. Ideas that were tried in separate branches (Mean Teacher, MixMatch, SE-ResNeXt50, PCEN) never reached the final pipeline; their scores are not recorded.

### The decision log

| Step | What the author did | Evidence |
|---|---|---|
| Observation | Curated clips that models score badly are often mislabelled | per-file rows in the journal |
| Experiment | Relabel or drop 73 curated clips | CV +0.0014 |
| Experiment | Lsoft on noisy, then corrected-noisy as trusted data | best single CV 0.8848 at 57 / 42 / 1 |
| Experiment | SigmoidConcat mixing and delta channels | LB 0.684 to 0.692, then 0.697 |
| Experiment | Skips, attention, auxiliary heads | CV 0.8684 to 0.8754 |
| Decision | Enumerate seven CNNs for best CV, add three MLP stackers, geometric mean | CV 0.9044, private 0.75980 |

**Assessment.** The gain is the sum of many small, honestly logged steps plus a large ensemble, not one trick. The label work is the part most worth copying to real projects, because it is cheap relative to its insurance value and does not depend on this dataset. The brute-force model selection is the fragile part: picking seven of many runs to maximise CV inflates that CV, and a 0.00067 private margin over rank 2 is far smaller than the noise in such a choice. Compared with rank 2, Baikulov spent effort on data and they spent it on pooling and on a structured stacker; compared with rank 3, he trusted some noisy labels after correction where Danevskyi replaced them with model predictions.

## 6. Second place: the art of ensemble

### The idea: time and pitch are not the same kind of axis

Shift a photo of a cat and it is still a cat. Shift a spectrogram right and the same sound happens later (harmless); shift it up and it becomes a different sound. The team (SeuTao, qrfaction, Gary, viper mdl): "the two axes of the log mel feature have different physical meanings, so the max pooling and average pooling in the model are replaced by one axis using max pooling and the other axis using average pooling." Their [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815) and [repository](https://github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019) (AGPL v3) are both public. The writeup still carries the repository name "1st-Freesound..." because they led before the stage-2 re-run.

![Pool each axis by its meaning: max over time keeps a short door slam at full strength, average over mel bands smooths across pitch](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-7.webp)

A door slam lasts a fraction of a second. Average over the time axis of a 5-second crop and the slam is diluted into silence; take the **maximum** over time and the loudest moment survives. Over pitch, averaging summarises spectral shape. The global head is "pixelshuffle + max pooling in time axes + ave pooling in mel axes"; which axis got max was settled by experiment.

### The mechanism, and what the code adds

- **Front end inside the network.** A frozen kapre `Melspectrogram` layer (FFT 1,024, hop 512, 64 mels, decibels) turns a 5-second raw waveform into the image on the GPU, so log-mel settings could be searched "end2end". Training takes a random 5-second window after trimming silence; shorter clips are zero-padded at a random offset.
- **Backbone.** "Our main model is a 9-layer CNN": a stem plus four two-convolution blocks of 96, 128, 256 and 512 channels. Variants add squeeze-and-excitation (a small per-channel gate) and a multi-scale stem (3x3, 5x5, 7x7) at width multipliers 1.0 to 2.0.
- **Global features.** The clip is split into 128 steps with 12 statistics each (mean, standard deviation, range, nine percentiles), read by two bidirectional GRUs, plus the clip length: "local cv +0.005".
- **Labels and loss.** Mean binary cross-entropy with label smoothing 0.01, Nadam at 5e-4, batch 32.
- **Noisy data.** A separate `pretrain.py` trains for 35 epochs on all noisy clips only, then `train.py` initialises from those weights and runs 10 multilabel-stratified folds on curated clips only. No pseudo-labels, no relabelling.
- **Augmentation.** Mixup on the raw waveform at a fixed 0.7 / 0.3 ratio: "local cv +0.002, lb +0.008". Gary, in the winner's thread: "SpecAugment didn't work for us."
- **Inference.** Three windows per clip (start, middle, end) averaged, over 10 folds.

The pooling itself is a few lines in [`code/models.py`](https://github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019/blob/master/code/models.py) (AGPL v3, excerpt):

```python
def AveMaxPool(x, pool_size,stride, ave_axis):
    if isinstance(pool_size,int):
        pool_size1,pool_size2 = pool_size, pool_size
    else:
        pool_size1,pool_size2 = pool_size
    if ave_axis == 2:
        x = AveragePooling2D(pool_size=(1,pool_size1), padding='same', strides=(1,stride))(x)
        x = MaxPool2D(pool_size=(pool_size2,1), padding='same', strides=(stride,1))(x)
    elif ave_axis == 1:
        x = AveragePooling2D(pool_size=(pool_size1,1), padding='same', strides=(stride,1))(x)
        x = MaxPool2D(pool_size=(1,pool_size2), padding='same', strides=(1,stride))(x)
```

The first branch unpacks the two pool sizes. The other two apply a 1-D average along one image axis and then a 1-D max along the other. After the spectrogram is permuted to (time, mel), `ave_axis == 1`, which most configs use, **averages over time and takes the max over mel** inside the network. That is the reverse of the global head, which takes the max over time and the mean over mel. A commenter asked about exactly this direction, and qrfaction answered: "I only considered the physical meaning, ave and max pooling are the results of my experiment." So the honest summary is not "max over time everywhere" but "one axis each way, chosen by CV, and flipped between the middle of the network and its end". This is our reading of the released code.

### The stacker

Single models reached CV 0.89763, the ensemble 0.9108. One caution about comparing these with other teams: the code computes scikit-learn's per-sample label ranking precision, not the label-weighted lwlrap, so the two CV numbers are probably on a slightly different scale.

The ensemble is a two-stage affair. Five weighted model types times ten folds are averaged with hand-set weights (from 1.0 to 2.1), and that average is appended as one more input channel to a tiny neural stacker:

```python
    x_in = Input((80,n))
    x = x_in
    # x = Lambda(lambda x: 1.5*x)(x)
    x = LocallyConnected1D(1,1,kernel_initializer=kinit,kernel_constraint=normNorm(1),use_bias=False)(x)
    x = Flatten()(x)
    x = Dense(80, use_bias=False, kernel_initializer=Identity(1))(x)
    x = Lambda(lambda x: (x - 1.6))(x)
    x = Activation('tanh')(x)
    x = Lambda(lambda x:(x+1)*0.5)(x)
```

`LocallyConnected1D` with kernel size 1 gives each of the 80 classes its **own** weights over the model channels, without sharing. `kinit` sets those weights to 1 on the hand-weighted average and 0 elsewhere, and `normNorm(1)` keeps them normalised. `Dense(80)` starts as the identity, so it can learn that applause and cheering move together. The last three lines squash the result into (0, 1) with a shifted tanh. The design means training *starts exactly at the hand blend* and only moves where the data pushes it, which is a good way to stack with 4,970 curated clips.

![Rank 2 stacker: a per-class weight grid that starts on the hand-weighted average, followed by an almost-identity matrix that links co-occurring classes](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-19.webp)

### Ablations, configs and the decision log

Everything the team quantified:

| Component | Reported effect |
|---|---|
| Global statistics input (128 x 12) | local CV +0.005 |
| Mixup | local CV +0.002, public LB +0.008 |
| Max on one axis, average on the other | "local cv gain a lot", exact number "forgotten" |
| Single model to stacked ensemble | CV 0.89763 to 0.9108 |

Pretraining gain, SE gain, label smoothing and pixelshuffle are not reported. Hardware was one Tesla P100 with 64 GB of RAM (TensorFlow 1.11, Keras 2.1.5); training and inference hours are not reported. The released scripts have small inconsistencies (for example, one variant's pooling mode differs between training and prediction), so treat the repository as a description of the method rather than a one-command reproduction.

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | Time and mel axes have different physical meanings | qualitative |
| Experiment | Global clip statistics as an extra input | CV +0.005 |
| Experiment | Mixup; SpecAugment | mixup CV +0.002, LB +0.008; SpecAugment "didn't work" |
| Decision | Pretrain on noisy only, then curated; per-class neural stacker | CV 0.9108; private 0.75913 |

**Assessment.** The most transferable idea is the stacker initialisation, not the pooling. Per-class weights let a strong model for "bark" and a strong model for "traffic" each dominate their own class, and starting at the hand blend means a bad stacker cannot do much harm. The axis-aware pooling is well motivated but its number was lost and its direction differs inside and at the end of the network, so we would not claim it without rerunning. Against rank 1 the team used noisy data as pretraining rather than filtered training data, a cheaper route that needs no listening, and it landed 0.00067 behind.

## 7. Third place: Dmytro Danevskyi

### The idea: optimise what the metric measures

Danevskyi worked alone, and started from the observation in our toy: "the metric (lwlrap) is not a pure classification metric. Contrary to accuracy or f-score, it is based on ranks." Binary cross-entropy asks each output to hit 0 or 1 on its own; the metric only asks true labels to outrank false ones. So he switched to **LSEP** (*log-sum-exp pairwise*, Li et al. 2017), "a soft version of pairwise rank loss":

$$
L_{\text{LSEP}} = \log\Big(1 + \sum_{v \notin Y} \sum_{u \in Y} e^{\,f_v - f_u}\Big),
$$

where $Y$ is the clip's set of true labels and $f_u$, $f_v$ the scores of a present and an absent label. Every pair where an absent label scores near or above a present one adds loss; correctly ordered pairs add almost nothing. "When I switched to LSEP from BCE, I immediately got approximately 0.015 of improvement, and, as a nice bonus, my models started to converge much faster." His [repository](https://github.com/ex4sperans/freesound-classification) (Apache 2.0) has the loss in [`networks/losses.py`](https://github.com/ex4sperans/freesound-classification/blob/master/networks/losses.py):

```python
def lsep_loss(input, target, average=True):

    differences = input.unsqueeze(1) - input.unsqueeze(2)
    where_different = (target.unsqueeze(1) < target.unsqueeze(2)).float()

    exps = differences.exp() * where_different
    lsep = torch.log(1 + exps.sum(2).sum(1))

    if average:
        return lsep.mean()
    else:
        return lsep
```

`differences[b, i, j]` is the score of class `j` minus the score of class `i`. `where_different` keeps only pairs where class `i` is a positive and class `j` a negative. Summing over both class axes and taking `log(1 + ...)` is exactly the formula above, one number per clip. The cost is an 80 x 80 matrix per clip, trivial here.

![Rank 3: a frequency-position channel stacked under the spectrogram, and OR-mixup that keeps both labels at 1](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-8.webp)

### Two more tricks that respect what a spectrogram is

**A frequency channel.** A convolution filter does not know where on the image it is, which throws away pitch. "Spectrograms are not images, Y-axis corresponds to signal frequency ... I used a linear frequency map going from -1 to 1 and concatenated it to input spectrogram as a second channel." Reported: "no less than 0.005 in terms of local CV score."

**OR-mixup and audio effects.** "I used OR rule for mixing labels ... because a mix of two sounds still allows you to hear both"; standard weighted targets made "results got worse". Reverb, pitch (plus or minus 300 cents), speed (0.9 to 1.1) and overdrive were tuned "by carefully listening". Together with mixup: "about 0.05 or so". Augmentation was switched off for the last 10% of epochs.

The released mixup function contains a slip that changes what it does. In [`ops/audio.py`](https://github.com/ex4sperans/freesound-classification/blob/master/ops/audio.py):

```python
    new_labels = np.clip(first_labels + second_labels, 0, 1)

    a = np.random.uniform(0.4, 0.6)

    shorter, longer = first_audio, second_audio

    if shorter.size == longer.size:
        return (shorter + longer) / 2, new_labels

    if first_audio.size > second_audio.size:
        shorter, longer = longer, shorter

    start = random.randint(0, longer.size - 1 - shorter.size)
    end = start + shorter.size

    longer *= a
    longer[start:end] =+ shorter * (1 - a)

    return longer, new_labels
```

The second-to-last statement reads `=+`, not `+=`. Python parses it as assignment of a positive value, so for clips of unequal length the window is **overwritten** by the scaled shorter clip instead of summed with the longer one. The result is a splice, while the labels still claim both sounds are present. Equal-length pairs are truly added. This is our reading of the public code (not run, and not acknowledged by the author), and no experiment with it fixed exists. It does not invalidate the OR-label choice, since both sounds remain audible somewhere in the clip, and it is close in spirit to the winner's SigmoidConcat splice.

![Superposition versus splice: two waveforms added sample by sample, against one clip cut into the other with both labels kept](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-20.webp)

### The noisy set, grown in rounds

<figure class="blog-anim">
<svg viewBox="0 0 800 430" role="img" aria-label="Rank 3 iterative pseudo-labelling: noisy clips whose given labels agree best with the model join the curated set in batches of best 1k up to best 5k, then the remaining noisy clips get their labels replaced by model predictions" style="width:100%;height:auto;max-width:820px">
<style>
.f1-box{fill:var(--surface,#f3f4f6);stroke:var(--text-primary,#1f2937);stroke-width:2}
.f1-cloud{fill:none;stroke:var(--border,#d1d5db);stroke-width:1.5;stroke-dasharray:6 5}
.f1-t{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.f1-s{font:400 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.f1-st{font:600 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle;opacity:0}
.f1-d{fill:var(--text-secondary,#6b7280)}
@keyframes f1-m0{0%,8.6%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}14.3%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m0{animation:f1-m0 14s ease-in-out infinite}
@keyframes f1-m1{0%,20%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}25.7%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m1{animation:f1-m1 14s ease-in-out infinite}
@keyframes f1-m2{0%,31.4%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}37.1%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m2{animation:f1-m2 14s ease-in-out infinite}
@keyframes f1-m3{0%,42.9%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}48.6%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m3{animation:f1-m3 14s ease-in-out infinite}
@keyframes f1-m4{0%,54.3%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}60%,94%{transform:translate(var(--dx),var(--dy));fill:#2f9e44}100%{transform:translate(0,0);fill:var(--text-secondary,#6b7280)}}
.f1-m4{animation:f1-m4 14s ease-in-out infinite}
@keyframes f1-rest{0%,64.3%{fill:var(--text-secondary,#6b7280)}70%,94%{fill:#1c7ed6}100%{fill:var(--text-secondary,#6b7280)}}
.f1-rest{animation:f1-rest 14s ease-in-out infinite}
@keyframes f1-s0{0%,7.1%{opacity:1}8.6%,100%{opacity:0}}
.f1-s0{animation:f1-s0 14s ease-in-out infinite}
@keyframes f1-s1{0%,8.6%{opacity:0}10%,18.6%{opacity:1}20%,100%{opacity:0}}
.f1-s1{animation:f1-s1 14s ease-in-out infinite}
@keyframes f1-s2{0%,20%{opacity:0}21.4%,30%{opacity:1}31.4%,100%{opacity:0}}
.f1-s2{animation:f1-s2 14s ease-in-out infinite}
@keyframes f1-s3{0%,31.4%{opacity:0}32.9%,41.4%{opacity:1}42.9%,100%{opacity:0}}
.f1-s3{animation:f1-s3 14s ease-in-out infinite}
@keyframes f1-s4{0%,42.9%{opacity:0}44.3%,52.9%{opacity:1}54.3%,100%{opacity:0}}
.f1-s4{animation:f1-s4 14s ease-in-out infinite}
@keyframes f1-s5{0%,54.3%{opacity:0}55.7%,64.3%{opacity:1}65.7%,100%{opacity:0}}
.f1-s5{animation:f1-s5 14s ease-in-out infinite}
@keyframes f1-s6{0%,64.3%{opacity:0}65.7%,92.9%{opacity:1}94.3%,100%{opacity:0}}
.f1-s6{animation:f1-s6 14s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.f1-rest,.f1-m0,.f1-m1,.f1-m2,.f1-m3,.f1-m4,.f1-s0,.f1-s1,.f1-s2,.f1-s3,.f1-s4,.f1-s5,.f1-s6{animation-delay:-12s;animation-play-state:paused}}
</style>
<text class="f1-t" x="30" y="40">curated set (trusted labels)</text>
<rect class="f1-box" x="30" y="60" width="270" height="300" rx="12"/>
<text class="f1-s" x="50" y="100">4,970 hand-labelled clips</text>
<text class="f1-s" x="63" y="345">1k</text>
<text class="f1-s" x="108" y="345">2k</text>
<text class="f1-s" x="153" y="345">3k</text>
<text class="f1-s" x="198" y="345">4k</text>
<text class="f1-s" x="243" y="345">5k</text>
<text class="f1-t" x="430" y="40">noisy clips (given labels)</text>
<rect class="f1-cloud" x="420" y="90" width="360" height="285" rx="40"/>
<circle class="f1-d f1-m1" cx="452" cy="128" r="11" style="--dx:-332px;--dy:62px"/>
<circle class="f1-d f1-m2" cx="505" cy="112" r="11" style="--dx:-340px;--dy:128px"/>
<circle class="f1-d f1-m3" cx="560" cy="134" r="11" style="--dx:-350px;--dy:156px"/>
<circle class="f1-d f1-rest" cx="618" cy="116" r="11"/>
<circle class="f1-d f1-rest" cx="676" cy="138" r="11"/>
<circle class="f1-d f1-rest" cx="732" cy="120" r="11"/>
<circle class="f1-d f1-m0" cx="470" cy="180" r="11" style="--dx:-395px;--dy:60px"/>
<circle class="f1-d f1-m2" cx="528" cy="168" r="11" style="--dx:-363px;--dy:22px"/>
<circle class="f1-d f1-m4" cx="590" cy="186" r="11" style="--dx:-335px;--dy:4px"/>
<circle class="f1-d f1-rest" cx="650" cy="172" r="11"/>
<circle class="f1-d f1-rest" cx="708" cy="190" r="11"/>
<circle class="f1-d f1-rest" cx="752" cy="166" r="11"/>
<circle class="f1-d f1-m0" cx="448" cy="236" r="11" style="--dx:-373px;--dy:-46px"/>
<circle class="f1-d f1-m1" cx="506" cy="224" r="11" style="--dx:-386px;--dy:16px"/>
<circle class="f1-d f1-m3" cx="566" cy="244" r="11" style="--dx:-356px;--dy:-54px"/>
<circle class="f1-d f1-m4" cx="628" cy="228" r="11" style="--dx:-373px;--dy:62px"/>
<circle class="f1-d f1-rest" cx="690" cy="246" r="11"/>
<circle class="f1-d f1-rest" cx="744" cy="222" r="11"/>
<circle class="f1-d f1-m0" cx="478" cy="292" r="11" style="--dx:-403px;--dy:-2px"/>
<circle class="f1-d f1-m1" cx="540" cy="280" r="11" style="--dx:-420px;--dy:10px"/>
<circle class="f1-d f1-m3" cx="600" cy="300" r="11" style="--dx:-390px;--dy:-60px"/>
<circle class="f1-d f1-rest" cx="662" cy="286" r="11"/>
<circle class="f1-d f1-rest" cx="722" cy="304" r="11"/>
<circle class="f1-d f1-rest" cx="512" cy="336" r="11"/>
<circle class="f1-d f1-m2" cx="640" cy="338" r="11" style="--dx:-475px;--dy:-48px"/>
<circle class="f1-d f1-m4" cx="700" cy="350" r="11" style="--dx:-445px;--dy:-110px"/>
<text class="f1-st f1-s0" x="400" y="405">model trained on curated scores every noisy clip</text>
<text class="f1-st f1-s1" x="400" y="405">best 1k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s2" x="400" y="405">best 2k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s3" x="400" y="405">best 3k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s4" x="400" y="405">best 4k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s5" x="400" y="405">best 5k: labels agree best with the model, so they join</text>
<text class="f1-st f1-s6" x="400" y="405">the rest: labels replaced by model prediction (blue)</text>
<text class="f1-s" x="780" y="425" text-anchor="end">dots illustrative, not to scale</text>
</svg>
<figcaption>3rd place grew the trusted set 1k clips at a time, then stopped believing the rest of the noisy labels at all and replaced them with the model's own predictions.</figcaption>
</figure>

The clearest pseudo-labelling story in the competition: train on curated clips, predict the noisy set, add the 1,000 noisy clips whose predicted and given labels agree best (with their original labels), retrain, take the best 2,000, and so on "until I reached 5k best noisy samples". Beyond that, "predictions generated by a model started to diverge significantly from the actual noisy labels", so he would "discard the labels of the remaining noisy samples and simply used model prediction as actual labels". The relabelling script turns those predictions into hard labels with one global threshold, chosen so that the mean number of predicted classes per clip hits a target (the target value is not reported). Contrastive predictive coding pretraining "never managed to get good results".

### Architecture, budget and results

2D CNNs on mel spectrograms (FFT 2,048, hop 1,024, 128 mels per the README) and 1D CNNs on raw STFT frames of 256 samples ("only 5 ms per frame or so"), both "10-12 convolutional layers (or 5-6 resnet blocks) with a small number of filters". Global max pooling after every block is concatenated into a two-layer classifier, so early and late features both vote (the author calls this deep supervision in a comment, though it is one prediction from collected features rather than auxiliary heads). Some variants swap the max pool for a bidirectional GRU, slightly worse alone, kept for diversity.

The README gives the configs as three recipes, all Adam at 0.003 with a one-cycle schedule, batch 20, 5 folds, 8 to 12 second crops:

| Recipe | Epochs | Conv blocks | Base width | Output dropout | Mixup / effects probability |
|---|---|---|---|---|---|
| Basic 2D | 20 | 5 | 50 | 0.0 | 0 / 0 |
| 2D with augmentation | 100 | 5 | 100 | 0.5 | 0.5 / 0.75 |
| 2D with 1k noisy | 150 | 6 | 100 | 0.7 | 0.5 / 0.75 |

GPU feature extraction plus length bucketing let any 5-fold model "predict the first stage test set in only 1 minute". No test-time augmentation; the final answer is a plain average of 11 models (1D and 2D, with and without recurrence, different noisy subsets). Hardware, parameter counts and training hours are not reported. Here is the public trajectory he gave in the comments:

| Step | Public LB |
|---|---|
| First 1D CNN | 0.65 |
| 2D CNN | about 0.70 |
| 2D with loss, noisy data and augmentation | about 0.72 |
| 1D retrained with the new regime | about 0.705 |
| Blend of the two | about 0.73 |

### The decision log

| Step | What the writeup says | Evidence |
|---|---|---|
| Observation | lwlrap is rank-based, not a classification metric | (motivates the next row) |
| Experiment | LSEP pairwise rank loss instead of BCE | about +0.015, faster convergence |
| Hypothesis | Convolutions need to know which frequency they are looking at | (motivates the next row) |
| Experiment | Linear -1 to 1 frequency map as a second input channel | local CV at least +0.005 |
| Experiment | OR-mixup plus listened-to audio effects | together about +0.05; weighted mixup worse |
| Decision | Grow trusted noisy set 1k to 5k, relabel the rest; average 11 models | private 0.75892 |

**Assessment.** The rank loss is the best-argued change in the competition and the most portable: whenever the metric only reads order, train on order. Its +0.015 is larger than most single gains on the winner's list, though it was measured without a stated split or repeats. The +0.05 from mixup and effects is larger still and depends on his ear. Where 1st softened noisy labels with Lsoft, Danevskyi replaced them with model predictions once the trusted set stopped growing; the two landed 0.00088 apart, so neither rule is proven better. He later described it as his "first and so far the only solo gold medal", after "almost 3 months" of work ([interview](https://www.analyticsvidhya.com/blog/2020/12/kaggle-grandmasters-series-exclusive-interview-with-competitions-grandmaster-and-rank-67-dmytro-danevskyi/)).

## 8. Ranks 4 to 9, and 11

### 4th: [kaggler-ja/AIMS] OUmed (OsciiArt, Jsato)

**What.** Two very different encoders, a ResNet34 on log-mel (44.2 million parameters) and an EnvNet-v2 on the raw waveform (4.1 million), each with **two output heads**: one trained on curated clips, one on noisy clips. Two Osaka University medical researchers wrote it up in a [Kaggle post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440), a [repository](https://github.com/OsciiArt/Freesound-Audio-Tagging-2019) (MIT), a [technical report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Akiyama_94_t2.pdf) and a [peer-reviewed workshop paper](https://dcase.community/documents/workshop2019/proceedings/DCASE2019Workshop_Akiyama_63.pdf).

![Rank 4: one shared encoder, a curated head and a noisy head, with the noisy head dropped at test time](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-9.webp)

**Why it worked here.** "The curated data and noisy data are labeled in a different manner, therefore treating them as the same one makes the model performance worse." Two heads let noisy labels shape the shared features without dictating the curated answer, and only the curated head is read at test time. A third answer to "which noisy labels do I trust?": all of them, in quarantine.

**How.** Log-mel with 128 bands and hop 347 (128 frames per second), augmented and then converted to decibels, normalised per sample (64 and 256 mels were worse). Each head is three fully connected layers, loss weight 1:1. Cyclic cosine annealing from 1e-3 with snapshot ensembles, all on Kaggle kernels. Then **soft pseudo-labels** on the noisy set, sharpened as in MixMatch with temperature 2 and weighted 20 against the other two losses. Full-length inference beat sliding windows, "important components for classification is concentrated on the beginning part", and zero-padding at test time helped.

**Ablations.** The technical report gives the cleanest ladder in the top four:

| Step | 5-fold CV lwlrap |
|---|---|
| ResNet34, no augmentation | 0.724 |
| + mixup, frequency masking, gain | 0.829 |
| + multitask heads | 0.849 |
| + soft pseudo-labels, extra cropping, warm start | 0.870 |
| Same, pseudo-labels from one fold only | 0.858 |

![Rank 4 ablation ladder: augmentation is the large step, multitask and pseudo-labels add smaller ones on top](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-21.webp)

The first step is +0.105 and dwarfs everything else. The multitask heads bought "+ 0.021" on the public LB. Pseudo-labels moved CV by 0.021 but public LB by only +0.001, which the team itself flagged as a possible "indirect label leak", since the labels came from models trained on all folds; the paper reports +0.009 on the private set. Averaging added far more: single model 0.868, three ResNets 0.890, and both families with weights 3:4:3:1:1:1 gave CV 0.896 and public 0.752, private 0.75787. The complementary pair alone (waveform plus mel) is worth +0.008 in the paper. Failures: resizing, warping, time masking, white noise, hard pseudo-labels, Mean Teacher and MixMatch, whose online guessing "tends to collapse".

**Code.** The second-stage loss in `train_model2.py` is three terms:

```python
        output = model(input)
        bce = criterion_bce(output, target)
        output_noisy = model.noisy(input_noisy)
        bce_noisy = criterion_bce(sigmoid(output_noisy), target_noisy)
        output_semi = model(input_semi)
        mse_semi = criterion_mse(sigmoid(output_semi), target_semi)

        loss = bce + bce_noisy + C_SEMI * mse_semi
```

Curated clips get cross-entropy on the clean head, noisy clips on the noisy head, and a third batch gets squared error against the sharpened guesses. Reading the released code, `criterion_bce` is the with-logits version, so `bce_noisy` applies a sigmoid twice. The sharpened soft labels are also normalised to sum to 1 across 80 independent outputs. We also found two other slips: the waveform mixup calls `mix(snd, snd, ...)`, so the audio is the clip with itself while the label is blended with an unrelated clip's label, and the "additional slicing" on long spectrograms zeroes rows (mel bins) rather than time frames. These readings are ours, not the authors'; the scores are what they are with the code as published, and the noisy-head design still measured +0.02.

**Assessment.** The quarantine-head idea is cheap and transferable, and the honesty about the leak is exemplary. The private result rests mostly on augmentation and on 170 snapshot predictions, which is not a budget most production systems can pay.

### 5th: Janek Ebbers

**What.** A **CRNN** (a CNN followed by a recurrent layer) of about 2.6 million parameters on whole variable-length clips: five 2D convolution stages (16 to 256 channels), three 1D convolutions, two 256-unit GRUs, the last GRU output to the classifier. No Kaggle writeup; instead a [repository](https://github.com/fgnt/upb_audio_tagging_2019) (MIT) and a [workshop paper](https://dcase.community/documents/workshop2019/proceedings/DCASE2019Workshop_Ebbers_54.pdf) with Reinhold Haeb-Umbach, plus a [technical report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Ebbers_92_t2.pdf).

![Rank 5 ablations: augmentation climbs from 0.611 to 0.721, while label-handling variants stay within 0.687 to 0.724](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-10.webp)

**Why it worked here.** This is the best-controlled ablation of the competition, and its verdict is blunt: "particular consideration of the label noise did not prove effective in our case." Augmentation, matched to audio, did the work.

**How.** 40 ms frames, 20 ms hop, 128 log-mel bands from 50 Hz to 16 kHz. Noisy clips are split in two at a random point (most are about 15 s) and both pieces keep the tags. **Mixup by superposition** with probability 2/3 adds a second waveform at a random gain and takes the union of labels. **Frequency warping** replaces SpecAugment's time warp; frequency masks reach 16 bands, time masks 70 frames. Adam at 3e-4 for 200k iterations with stochastic weight averaging over the last 50k, then batch-norm statistics recomputed on clean audio.

The paper scores each step on the **private** test set with a single model, submitted after the deadline:

| Augmentation | Private lwlrap | Label handling | Private lwlrap |
|---|---|---|---|
| none | 0.611 | curated only | 0.687 |
| + mixup | 0.665 | provided labels | 0.721 |
| + frequency warping | 0.701 | relabelled noisy | 0.722 |
| + frequency and time masks | 0.721 | two heads | 0.724 |

Augmentation is +0.110. Adding noisy data is +0.034 over curated only, but *how* you treat its labels moves only 0.003. Relabelling discarded about 30% of noisy excerpts (our count from the repository JSON files) with 15 models and per-class thresholds, and it barely mattered. What the variants did buy was diversity: ensembling three groups of nine models gave 0.765, which the paper notes is above the official winner, but it was post-competition and never ranked. The submitted 6-model ensemble scored 0.7552 private, the 3-model 0.7456. The two-head variant is a nod to rank 4:

```python
    def out(self, x, is_noisy):
        y = self._fcn(x)
        if self._fcn_noisy is not None:
            y_noisy = self._fcn_noisy(x)
            while is_noisy.dim() < y.dim():
                is_noisy = is_noisy.unsqueeze(-1)
            y = is_noisy * y_noisy + (1. - is_noisy) * y
        return nn.Sigmoid()(y)
```

One forward pass, two final layers, and a per-example flag picks which one answers; a curated-noisy mixture counts as noisy. **Assessment:** trust these tables more than any leaderboard anecdote, but read them with their own limit: one model, one split per cell, no seed spread, so 0.721 versus 0.724 is a tie.

### 6th: Miguel Pinto

**What.** fastai xresnets (18 and 34 with simple self-attention, plain 34 and 50) on mel-spectrogram images, no pretraining, plus the competition's most unusual label trick. [Writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96680), [repository](https://github.com/mnpinto/audiotagging2019) (MIT).

![Rank 6: a bark spectrogram and its three flipped copies, each with its own label, 80 classes times 4 versions equals 320 outputs](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-11.webp)

**Why it worked here.** A flipped photo of a dog is a dog; a bark played backwards is a sound no dog makes. Pinto kept flips but stopped lying about them: "Horizontal and Vertical Flip as new labels (total 320 labels)". 320 is 80 classes times 4 flip states; at inference the four flipped views are read by their own 80 outputs and averaged.

**How.** Random 128-frame crops rescaled to 256 x 256, which beat 128 x 256 crops to his surprise; `max_zoom` 1.5 ("I wonder why max_zoom=1.5 works"); a custom band cut-out; mixup with a uniform weight ("combining clips seems more natural than combining regular pictures"); a curated set plus a list of chosen noisy clips; one-cycle training, 60 to 90 epochs; inference by max over 128-frame slices. His curriculum drops solved samples from the batch loss:

```python
            loss = a*super().forward(x, y0) + (1-a)*super().forward(x, y1)

            if f2cl is not None:
                # Removing samples with F2 score equal to f2cl
                fbs = fbeta2(x, y0*a.view(-1,1)+(1-a.view(-1,1))*y1)
                loss = loss[(fbs<f2cl).byte()]
```

The first line is the usual mixup loss. The second part computes an F2 score (recall-weighted F-measure) for each mixed sample and keeps only those still below 1, so gradient goes to clips the model gets wrong.

**Ablations.** Six models averaged scored 0.75421 private, two models 0.74620 (both 0.742 public). His loss study on the private set, two runs per cell:

| Model | Focal loss | BCE |
|---|---|---|
| xresnet18 with attention | 0.74211, 0.74695 | 0.73824, 0.73956 |
| xresnet34 with attention | 0.74545, 0.74875 | 0.74378, 0.74567 |
| xresnet50 | 0.73966, 0.74062 | not reported |

Focal loss is ahead by about 0.003 to 0.006, and the run-to-run spread of a single cell is up to 0.005. Asked how much flips-as-labels helped, he answered "I'm not sure how much it did improve"; no ablation was published for it, for the curriculum or for uniform mixup.

**Assessment.** A strong result from small image models and one person on Kaggle kernels (one model was trained in two 65-epoch halves to fit the 9-hour limit). The flip-label idea is clever and unproven; the lesson is that it was harmless, which is more than the standard flip augmentation can claim here.

### 7th: [kaggler-ja] Shirogane (Hidehisa Arai, uratatsu, kaerururu)

**What.** InceptionV3 (3-channel and 1-channel) and a custom CNN with scSE attention and spatial pyramid pooling, trained on eight versions of every curated clip, with crops placed where the sound is. They published a [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97812), an [explanation kernel](https://www.kaggle.com/hidehisaarai1213/freesound-7th-place-solution) with ablation tables, training kernels and [slides](https://speakerdeck.com/uratatsu/7th-place-solution-for-freesound-audio-tagging-2019).

![Rank 7: a 15-second spectrogram with its loudness curve, a random crop landing on silence and a strength-adaptive crop landing on the loud part](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-12.webp)

**Why it worked here.** A random crop of a 15-second clip can land on silence and still carry the label. **Strength Adaptive Crop** prefers loud places. The team also found "the score drops about 0.03~0.04 when learning only the last few seconds." In words of code (our pseudocode, since the kernel states no licence): sum the decibel image over the low 84 mel rows inside every possible window, subtract the smallest sum, then sample a start position with probability proportional to what remains, by rejection sampling. The quietest window is almost never chosen.

**How.** 128 mels, hop 694, 128 x 128 crops. Seven offline sox copies per curated clip (pitch up and down, fade, reverb, treble and bass both ways, equalise), "4970 * 8 samples", each copy kept in its original's fold. Mixup, coarse dropout and horizontal flips in the batch. Pretrain on noisy, fine-tune on curated; 20-fold test-time augmentation; the final is the mean of three architectures over 5 folds, 15 models.

**Ablations** (custom CNN, from the explanation kernel):

| Augmentation set | CV without warm-up | CV with noisy warm-up | Public LB |
|---|---|---|---|
| none | 0.800 | not reported | 0.690 |
| pitch down, fade, reverb, treble and bass | 0.829 | above 0.87 | 0.720 |
| all seven | 0.825 | 0.88 | slightly above 0.720 |

Single augmentations alone each gave 0.801 to 0.809.

![Rank 7 augmentation ablation: no single sox effect does much, a combination of four adds about 0.03, and noisy warm-up adds about 0.05 more](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-22.webp)

Other reported deltas: spatial pyramid pooling CV +0.015 to +0.03; Strength Adaptive Crop CV +0.01 and LB +0.004 to 0.005; noisy warm-up LB about +0.01. Private singles: Inception 3-channel 0.73865, 1-channel 0.73917, custom CNN 0.73103, mean 0.75302. Failures: CutMix, noise, SpecAugment, multilabel stratified folds, DenseNet, Xception, ResNet family, MobileNet, capsule networks, CoordConv and OctaveConv. Their thread also records that they took random resized crop for Inception from rank 11.

**Assessment.** The cleanest evidence that *stacking* cheap waveform effects pays (+0.029) while each alone is near noise. Strength Adaptive Crop is a one-screen idea worth stealing for any clip-level audio label.

### 8th: Eric Bouteillon

**What.** A four-stage **warm-up pipeline** and **SpecMix**, on two architectures (mhiro2's 8-layer CNN and VGG16 with batch norm), 10 folds each. [Writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382), [repository](https://github.com/ebouteillon/freesound-audio-tagging-2019) (MIT, notebooks with saved outputs), [technical report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Bouteillon_27_t2.pdf).

![Rank 8 warm-up pipeline: curated CV jumps at stage 2 and peaks at stage 3, noisy CV falls then partly recovers](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-13.webp)

**Why it worked here.** Each stage uses the previous model to decide which noisy clips to believe. Stage 1: noisy only. Stage 2: curated, initialised from stage 1. Stage 3: adds noisy clips whose geometric mean of stage-1 and stage-2 per-class precision is at least 0.5 (at most 5 per fold and class, about 3,400 clips). Stage 4: only noisy clips stage 3 ranks perfectly (about 8,000). Noisy folds are held out consistently across stages, the point he insisted on in comments: "not leaking data between folds and stages". Labels are never changed, only samples filtered.

| CNN model | noisy lwlrap | curated lwlrap | public LB |
|---|---|---|---|
| stage 1 | 0.65057 | 0.41096 | not reported |
| stage 2 | 0.38142 | 0.86222 | 0.723 |
| stage 3 | 0.56716 | 0.87930 | 0.724 |
| stage 4 | 0.57590 | 0.87718 | 0.724 |
| average of 2 to 4 | not reported | not reported | 0.733 |

The VGG16 ladder, computed from the saved notebook output, has the same shape: curated 0.875, 0.887, 0.885 for stages 2 to 4.

**How.** 128 x 128 x 3 inputs, one-cycle training, up to 300 epochs in stage 3. **SpecMix** replaces a random frequency band and a random time span with the same regions from another clip, and mixes targets by the share of pixels replaced:

```python
        for i in range(batch_size):
            h_mask = int(h_percentage[i] * height)
            h = int(np.random.uniform(0.0, height - h_mask))
            new_input[i, :, h:h + h_mask, :] = x1[i, :, h:h + h_mask, :]

            w_mask = int(w_percentage[i] * width)
            w = int(np.random.uniform(0.0, width - w_mask))
            new_input[i, :, :, w:w + w_mask] = x1[i, :, :, w:w + w_mask]

        new_target = (1-alpha) * last_target + alpha*y1
```

The first three lines paste a horizontal band (frequencies), the next three a vertical band (time), from partner `x1`. `alpha` is the union area of the two bands, $h + w - hw$, so the label weight equals the pixel fraction taken; with a 25% cap on each it is at most 0.4375.

![Rank 8 SpecMix: a horizontal band and a vertical band from a second spectrogram pasted onto the first, with the label weighted by the pasted area](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-23.webp)

**What it bought and cost.** Mixup before SpecMix +0.001, zoom 1.05 +0.001. SpecMix itself has no published ablation. Version 1 (both architectures) scored public 0.738 and private 0.75190; he was 8th on the later-withdrawn private board and 12th on public. Hardware: one RTX 2080 Ti; a curated epoch took about 10 seconds. The [inference kernel](https://www.kaggle.com/code/ebouteillon/12th-public-lb-inference-kernel-using-fastai) ran 60 models in 3,109 s. **Assessment:** the stage table is the honest result: after stage 2 the curated score barely moves (+0.017), and most of the final gain is from averaging stages and architectures. The pipeline is a careful way to spend noisy data, not a large one.

### 9th: 4 people (Iafoss, Khoi Nguyen, Theo Viel, Hans Yang)

**What.** "Use of small and fast models with optimized architecture" and "Use of 64 mels instead of 128 (sometimes less gives more) with 4s duration." Their [writeup](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409), [kernel announcement](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97736), [modeling kernel](https://www.kaggle.com/theoviel/9th-place-modeling-kernel), [mirror](https://github.com/TheoViel/kaggle_freesound) and [technical report](https://storage.googleapis.com/kaggle-forum-message-attachments/563780/13697/DCASE2019_Challenge.pdf) include full architecture tables.

![How much noisy data to trust: 4 people's CV peaks with curated plus the 5k best noisy clips; Kuaiyu's down-weighted loss beats bootstrapping, masking and MixMatch](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-14.webp)

**Why it worked here.** Without pretraining, a big ImageNet architecture is just many parameters to fit from 10 hours of clean audio. Their 5-fold CV by architecture: baseline 0.855, dense concatenation inside blocks plus concatenated pooling 0.868, pyramid pooling 0.867, five blocks with skips and pyramid pooling 0.872, five blocks without them 0.865, DenseNet121 0.836.

**How.** Inputs 64 x 256, global normalisation, 4-second random crops. Noisy data study on their best model:

| Noisy strategy | 5-fold CV |
|---|---|
| curated only | 0.858 |
| + 5,000 best noisy | 0.872 |
| + 15,000 best noisy | 0.865 |
| pretrain on all noisy, then curated | 0.866 |
| pretrain, then curated + 5,000 | 0.872 |

The left panel of the figure above shows this, the competition's most useful noisy-data experiment: "best" means lowest loss under a model trained on curated clips. Less, better-chosen noisy data won. In pseudocode (the repository has no licence): score every noisy clip, sort by loss, take the lowest 5,000 single-label clips, then cap each class at 50. That cap means at most 4,000 clips can actually be added, so "5,000" is an upper bound on what trained.

**Ablations and budget.** MixUp "0.01-0.015 CV boost" (alpha 1.0 pretraining, 0.4 fine-tuning), SpecAugment about +0.005, 32 mels -0.016. Time stretch and horizontal flip hurt; delta channels and label smoothing did nothing. Training took 1 to 2 hours a fold, mostly on Kaggle; a 5-fold model predicts the public test in 60 to 90 s; the 15-model ensemble, with per-class ranges rescaled to [0, 1] before averaging, fits about 60 minutes on the private set. It scored public 0.739; the released single 5-fold model scored private 0.72171.

**Assessment.** The most production-minded entry: real speed, real ablations with error bars. The 0.014 from choosing noisy clips is about as large as anything else they did, and the 64-mel choice made the whole sweep affordable.

### 11th (taking rank 10's place): Kuaiyu

Rank 10, [ods.ai] Beyer Dynamic 770 Pro (KazAnova, Alexander Ponomarchuk, ZFTurbo, YuryBolkonsky), published no writeup we could find, so the next writeup by rank takes this slot. Kuaiyu (Yanfang Liu and Qingkai Wei) titled their [post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344) "13th place [public LB]"; the final private rank is 11. They also published a [technical report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Liu_38_t2.pdf) and [notebooks](https://github.com/sailor88128/dcase2019-task2).

**What.** Two models blended by geometric mean: InceptionV3 trained on curated clips only, and a small 8-convolution CNN trained on curated plus noisy clips with a **weighted loss**.

**Why it worked here.** The right panel of the figure above is their table for the same CNN, public LB: BCE 0.669, bootstrapping 0.658, batch-wise loss masking 0.666, MixMatch 0.602, and a weighted cross-entropy (weight 0.7) **0.678**. The simplest noise-aware loss won. Their code shows what that weight does: it multiplies the positive term of the loss (our paraphrase of an unlicensed notebook: loss equals 0.7 times `y * -log p` plus `(1 - y) * -log(1 - p)`, averaged). It down-weights positives for every sample, curated or noisy, so it is a positive-class weight rather than a noisy-label weight.

**How.** Silence removed at 60 dB, 128 mels with the hop scaled to give 128 frames, 128 x 128 x 3 inputs. Mixup with Beta(1, 1), and random resized crop plus horizontal flip applied at both train and test time, which "cannot be explained". 5-fold cross-validation, Adam with cosine annealing, 50 epochs for Inception and 100 for the small CNN.

**What it bought.** InceptionV3 curated-only: single 0.691, five-model 0.713; CNN-8 0.678; geometric blend 0.734 within the kernel limit, about 0.002 above arithmetic (another competitor found the arithmetic mean better for himself). Mixup about +0.01; test-time augmentation plus cross-validation about +0.05 on their primary single model; SpecAugment no increase; PCEN no gain; CyclicLR no different from cosine.

**Assessment.** The weakest of the eleven on noisy data (they said it was "not well used"), and still 11th, which shows how far a clean-data model plus a diverse small partner can go. Its crop-and-flip trick travelled: rank 7 adopted it.

## 9. Every other writeup

Ten more teams published methods, grouped here by approach.


**Second-stage models over window predictions.** VFA (13th) slid a DenseNet121 along each clip in 224-frame windows (about 5 seconds, step 21) and fed the sequence of per-window class probabilities to an RNN and to RAkEL-d with ExtraTrees, averaging the two ("it was the best to just feeding the temporal probability"). Noisy targets became "pseudo labels with original noisy labels by 0.75:0.25", searched over 1.0 to 0.7; training used cyclic LR, SWA and snapshots; ICT "did not work". Robert Bracco (210th by the API, 627th by his title) built the same shape: a from-scratch ResNet18 on 1-second overlapping windows, then a second model reading the 80 x N image of stacked window predictions, which won on holdout accuracy (71% vs 67%) but lost on the leaderboard (0.531 vs 0.54). His label cleaning kept windows whose prediction matched the label, at first without grouping by source clip, an admitted leak behind a local 0.90.

**Teacher and student on one backbone.** 3x6min (20th) put two heads on the CVSSP baseline CNN: a **teacher** head trained only on curated clips, and a **student** head trained on curated clips plus noisy clips relabelled by the teacher at threshold 0.5. Both use focal loss plus a multilabel ArcFace margin (s = 30, m = 0.5) to make that threshold "less sensitive". Time reversal becomes 80 extra classes, and prediction averages the original class on the clip with the reversed class on the reversed clip, Pinto's instinct again. Public 0.712 single, 0.730 ensembled. The rank-19 author (Kaggle user ryanzhang) scored windows by a "signal-noise ratio" (top-k activations over all activations), built two pseudo-label sets from the best windows and trained them in lockstep with the curated set, for 0.723 public. They also built a hand-picked tuning set "that sounds most similar to the public test set", got a 0.76 model, and did not submit it: "It is kind of cheating."

**Choosing which noisy clips to keep.** Dombra Power (21st) replaced the log with a 0.125 power, chose the hop per clip from its length (16 to 1,024), and added "well predicted by current model noisy files" in batches of 1,500 to 10,000, favouring rarely predicted classes, with class-weighted BCE and mixup at Beta(0.2, 0.2); selection and mixup "boost all of our models" (no numbers). Audio4Fun (78th by the API, 96th by title) clustered noisy clips on seven Essentia features and validated them with a curated-only VGG16, "around 0.02 score boost", with careful public-LB ablations: 2-second clips +0.01 over 1 s, 180 mels +0.02 over 128, dropout 0.2 to 0.5 +0.031, 10 folds +0.004 over 5. They admit a feature-window bug may have made the clustering "more like random pick of noisy data". daisukelab (38th), whose public preprocessing notebook fed half the leaderboard, released code with **soft relabelling by label co-occurrence** (it "behaves like when mixup is applied"), a curated-to-noisy "MixMatch like Mixup", full noisy pretraining (smaller subsets were worse "with at least 3 attempts"), TTA 10 and per-class model weights.

**Curated only, many models.** Ilya (18th) ignored the noisy set: four augmented spectrograms per clip (shift, noise), a 10-layer skip-connection CNN, and "a blend of 24 models (trained on different random subsets) with TTA30", finishing 0.0225 behind the winner without touching 80 hours of data. Maxwell is observing... (28th) trained MobileNetV2, ResNet50 and DenseNet121 on curated clips, each with and without 200 cluster-distance features built from 25 statistics per mel band; the features "pushed my score about 0.5 ~ 1% in each model" (MobileNetV2 OOF 0.82940 to 0.84519), and an OOF-fit geometric blend scored private 0.72820. They checked that BCE tracked lwlrap before validating on it.

**First-competition notes.** 03:00 AM (107th by the API, 155th by title) used vanilla PyTorch with k-fold averaging and reports that "Octave convolution doesn't seem to work well on spectrograms", that a simple mean of folds left performance on the table, and that input transformations mattered more than architecture search.

![Technique matrix: ten teams with writeups by rank against nine techniques, with N of 10 counts per row](/imgs/blogs/kaggle-freesound-audio-tagging-2019-solutions-15.webp)

**Mixup of some kind: 10 of 10.** Masking: 6 of 10. On the noisy set the teams split: pretrain on it (4 of 10), keep only trusted clips (5 of 10, plus Pinto's subset with an unstated rule), relabel it with a model (3 of 10), or give it its own loss or head (3 of 10). No noisy-set technique is shared by more than half. The consensus was augmentation; the competition was decided on labels.

## 10. What did not work

| Idea | Who reported it failing | What they said |
|---|---|---|
| SpecAugment | 2nd (Gary), 11th (Kuaiyu) | "didn't work for us"; "no increase" |
| Weighted-target mixup | 3rd | "my results got worse" (OR labels used instead) |
| Contrastive predictive coding | 3rd | "never managed to get good results from it" |
| Resizing, warping, time masking, white noise | 4th | "don't work"; resizing "sometimes makes a female voice like a male voice" |
| Online pseudo-labels, Mean Teacher, MixMatch | 4th, 11th, 13th (ICT) | "all of them are not successful"; MixMatch 0.602 vs 0.669 BCE |
| Explicit label-noise handling in ensembles | 5th | "particular consideration of the label noise did not prove effective in our case" |
| Random resized crop in the last stage | 7th | "lwlrap goes up without random resized crop" |
| Big ImageNet-style nets from scratch | 9th, 11th | DenseNet121 0.836 CV; AlexNet and VGG "all with low local lwlrap" |
| Label-noise relabelling or two heads as single-model gains | 5th | 0.721 provided, 0.722 relabelled, 0.724 two heads |
| Flip augmentations without new labels, delta channels, label smoothing | 9th | "not natural"; no improvement |
| Official relabels in place of own | 1st | CV 0.8768 vs about 0.882 (journal) |
| Time stretching, horizontal flip as augmentation | 9th | "lower model performance"; "decreased CV" |
| Second-stage model over window predictions | 210th | 0.531 LB vs 0.54 for a plain mean |

Two patterns stand out. Augmentations that change what a sound *is* (pitch-warping resize, time stretch, flips kept under the same label) mostly hurt, with one unexplained exception: 1st and 11th both found random resized crop helped. Augmentations that change only what *else* is in the clip (mixup, masking, reverb) helped. And semi-supervised methods imported from images (MixMatch, Mean Teacher, ICT) failed for everyone who tried them, while slow, offline label selection worked.

## 11. Lessons that transfer

1. **Validate on the domain you are tested on.** The top writeups that describe validation all scored on curated clips; that is how 9th could see 5k noisy clips beat 15k.
2. **Trust in noisy labels is a dial; measure where to set it.** 1st sampled uncorrected noisy clips 1% of the time (and hand-corrected ones 42%), 3rd grew a trusted set 1k at a time, 8th gated by per-clip lwlrap, 4th quarantined noisy labels in their own head.
3. **Make loss and augmentation agree with the metric and the physics.** LSEP for a rank metric (+0.015), a frequency channel because height means pitch (+0.005), union labels because mixed sounds are both audible.
4. **Small models win when pretraining is banned.** 9th and 11th watched DenseNet-class models lose to small CNNs; 3rd took bronze with 10 to 12 layers.
5. **Budget the private re-run, not the public one.** A 3x larger hidden test set under a one-hour GPU cap shaped 8th's runtime plan and 3rd's length bucketing.

**If you enter a competition like this:**

- Listen to 50 clips from each training source before training anything.
- Build a curated-only CV first and log every noisy-data experiment against it.
- Start with mixup (try union labels) and light masking; add audio effects by ear.
- Try a frequency channel and max-over-time pooling before a bigger backbone.
- Grow a trusted noisy subset by agreement with a curated-trained model; compare 1k, 5k and all.
- Time inference on the public test and multiply by the private-to-public size ratio.

## References

Ranks and private scores come from the competition's Kaggle leaderboard and the DCASE 2019 results page.

**Competition**

- [Competition overview](https://www.kaggle.com/competitions/freesound-audio-tagging-2019)
- [Stage-2 re-run and dataset-versioning bug](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/98017)
- [Index of solutions](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97834)
- [DCASE 2019 Task 2 results](https://dcase.community/challenge2019/task-audio-tagging-results)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Ruslan Baikulov | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95924) | [repo](https://github.com/lRomul/argus-freesound) | [lab journal](https://docs.google.com/spreadsheets/d/1uOp2Du3CROtpg7TuSFmSejyXQe2Dp8DGh5Dm5onBWfc/edit) |
| 2nd | the art of ensemble | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97815) | [repo](https://github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019) | none |
| 3rd | Dmytro Danevskyi | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97926) | [repo](https://github.com/ex4sperans/freesound-classification) | [interview](https://www.analyticsvidhya.com/blog/2020/12/kaggle-grandmasters-series-exclusive-interview-with-competitions-grandmaster-and-rank-67-dmytro-danevskyi/) |
| 4th | OUmed | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96440) | [repo](https://github.com/OsciiArt/Freesound-Audio-Tagging-2019) | [tech report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Akiyama_94_t2.pdf), [paper](https://dcase.community/documents/workshop2019/proceedings/DCASE2019Workshop_Akiyama_63.pdf) |
| 5th | Janek Ebbers | none | [repo](https://github.com/fgnt/upb_audio_tagging_2019) | [paper](https://dcase.community/documents/workshop2019/proceedings/DCASE2019Workshop_Ebbers_54.pdf), [tech report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Ebbers_92_t2.pdf) |
| 6th | Miguel Pinto | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96680) | [repo](https://github.com/mnpinto/audiotagging2019) | none |
| 7th | Shirogane | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97812) | [kernel](https://www.kaggle.com/hidehisaarai1213/freesound-7th-place-solution) | [slides](https://speakerdeck.com/uratatsu/7th-place-solution-for-freesound-audio-tagging-2019) |
| 8th | Eric Bouteillon | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95382) | [repo](https://github.com/ebouteillon/freesound-audio-tagging-2019), [inference kernel](https://www.kaggle.com/code/ebouteillon/12th-public-lb-inference-kernel-using-fastai) | [tech report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Bouteillon_27_t2.pdf), [follow-up](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/96446) |
| 9th | 4 people | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95409) | [kernel](https://www.kaggle.com/theoviel/9th-place-modeling-kernel), [repo](https://github.com/TheoViel/kaggle_freesound) | [tech report](https://storage.googleapis.com/kaggle-forum-message-attachments/563780/13697/DCASE2019_Challenge.pdf), [kernel post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97736) |
| 11th | Kuaiyu | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95344) | [notebooks](https://github.com/sailor88128/dcase2019-task2) | [tech report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Liu_38_t2.pdf) |
| 13th | VFA | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95429) | none | none |
| 18th | Ilya | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97756) | none | [video post](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/105826) |
| 19th | ryanzhang | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95785) | none | none |
| 20th | 3x6min | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97829) | none | [tech report](https://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Zhang_87_t2.pdf) |
| 21st | Dombra Power | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95347) | none | none |
| 28th | Maxwell is observing | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/97804) | none | none |
| 38th | daisukelab | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95323) | [repo](https://github.com/daisukelab/freesound-audio-tagging-2019) | none |
| 78th | Audio4Fun | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95890) | none | none |
| 107th | 03:00 AM | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95383) | none | none |
| 210th | Robert Bracco | [discussion](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/discussion/95202) | none | none |

**Code and earlier work**

- [Lsoft loss file](https://github.com/lRomul/argus-freesound/blob/master/src/losses.py)
- [Mixer classes](https://github.com/lRomul/argus-freesound/blob/master/src/mixers.py)
- [Rank 1 training script](https://github.com/lRomul/argus-freesound/blob/master/train_folds.py)
- [Rank 2 model file](https://github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019/blob/master/code/models.py)
- [Rank 3 loss file](https://github.com/ex4sperans/freesound-classification/blob/master/networks/losses.py)
- [Rank 3 audio mixing](https://github.com/ex4sperans/freesound-classification/blob/master/ops/audio.py)

**Papers**

- [Audio tagging with noisy labels and minimal supervision (Fonseca et al., 2019)](https://arxiv.org/abs/1906.02975)
- [Learning Sound Event Classifiers from Web Audio with Noisy Labels (Fonseca et al., 2019)](https://arxiv.org/abs/1901.01189)
- [Improving Pairwise Ranking for Multi-label Image Classification (Li et al., 2017)](https://arxiv.org/abs/1704.03135)

**Related posts on this blog**

- [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [*How Kaggle audio competitions work*](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Representing sound](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [the mathematics of audio signals](/blog/machine-learning/audio-generation/the-mathematics-of-audio-signals)
