---
title: "Kaggle Brain-to-text '25: decoding attempted speech from neurons, and a leaderboard that kept its secrets"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A synthesis of all 4 published writeups from Brain-to-text '25: 256 electrodes in the speech motor cortex of one man with ALS, 10,948 sentences over 20 months, and how phoneme decoders, CTC, n-gram language models, seed ensembles and LLM rescoring took word error rate from 6.70% to 1.537%, even though the two prize winners never published their methods."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "speech", "brain-computer-interface", "neural-decoding", "ctc", "phonemes", "kenlm", "llm-rescoring", "mamba"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 30
---

> **TL;DR.** Brain-to-text '25 (July 7 to December 31, 2025, 463 teams, USD 9,000) gave competitors the electrical activity of one man with ALS as he tried to speak 10,948 sentences, recorded by 256 electrodes in his speech motor cortex over 20 months. The task was to write down the 1,450 test sentences he attempted, scored by aggregate word error rate. The host's baseline scored 6.70% on the public board; **Infera-Neuro won at 1.537% private WER, about 4.4 times fewer word errors.** Then the leaderboard went quiet: ranks 1 and 2 described their methods only in private prize summaries, and only one top-10 team posted a writeup. What we can read says the field converged on one cascade: a neural encoder that outputs **phonemes** (speech sounds) with CTC, an **n-gram language model** that turns them into word candidates, and an **LLM** that picks or merges the best sentence, wrapped in **seed ensembles**. **The lesson:** when the signal is a brain instead of a microphone, the speech-recognition stack transplants almost whole, and most of the gains live on the language side, not in the encoder.

![Recipe strip: six slots filled with 3rd place BIT's choices, from 512 features per 20 ms bin through a pretrained transformer and phoneme CTC to 29 seed models merged by a fine-tuned GPT-4](/imgs/blogs/kaggle-brain-to-text-25-solutions-2.webp)

The strip above is the recipe of the **best documented** solution, 3rd place BIT, because the two teams above it never published theirs. It uses the same six slots as the [Bengali speech recognition post](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions), and the slots line up: features in, a sequence model, a CTC head, a language model at the end. The series starts with [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work); here the "audio" is not sound at all, which makes it a good final exam for the speech posts.

**4 writeups found, all covered.** Of the top 10, one team (7th) posted a Kaggle writeup, one (3rd) published its method as an ICLR 2026 paper, and two (4th and 5th) published a press release with no method. One more writeup comes from rank 356. Everything below about a team's method comes from those four sources; everything about how decoding works in general is labelled as our explanation.

## 1. The task by ear (the signal card)

Imagine standing outside a concert hall with 256 microphones pressed against the wall. You cannot hear the music, but each microphone tells you how busy the air is right next to it, and a trained ear could still guess the song from the rhythm of the busy spots. That is this competition: the "microphones" are electrodes in the part of the brain that drives the lips, tongue and larynx, and the "song" is the sentence a person is trying to say.

![Signal card: a training sample is a heatmap of neural activity with its phonemes and sentence aligned underneath, and a burst circled under one phoneme; a test sample is the same kind of heatmap with sentence and phonemes unknown](/imgs/blogs/kaggle-brain-to-text-25-solutions-1.webp)

Read the signal card like a spectrogram: time runs left to right, each row is one electrode feature instead of one pitch, and darker means more activity. A training sample (left) comes with its sentence and phoneme sequence; a test sample (right) has neither. The activity is synthetic, drawn to show the format.

### Who is speaking, and how

The participant is T15, a man with ALS (amyotrophic lateral sclerosis, a disease that destroys the nerves controlling muscles), from the study by [Card et al. in the New England Journal of Medicine in 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132); [IEEE Spectrum](https://spectrum.ieee.org/speech-bci-machine-learning-competition) identified him as Casey Harrell, 46. He can no longer speak intelligibly, so the recordings are of **attempted** speech: he tries to say the sentence on screen, and the motor cortex fires as if the muscles would obey. Some blocks were attempted aloud (about 30 words per minute), some silently (about 50), and the competition withheld which was which.

### What one sample is

![Where the signal comes from: four 8 by 8 electrode arrays in ventral 6v, area 4, 55b and dorsal 6v feed a 512-number column every 20 ms, split into threshold crossings and spike-band power](/imgs/blogs/kaggle-brain-to-text-25-solutions-3.webp)

Four arrays of 64 electrodes sit in four areas of speech motor cortex (ventral 6v, area 4, 55b and dorsal 6v). Every 20 milliseconds, each electrode contributes two numbers:

- **Threshold crossings.** How many times the voltage dipped below -4.5 times its usual noise level (its RMS). A dip that deep is almost always a nearby neuron firing, so this is a rough spike count.
- **Spike-band power.** How much energy the signal carried in the frequency band where spikes live, which catches neurons slightly too far away to cross the threshold cleanly.

So one sample is a matrix of 512 rows and one column per 20 ms bin. At about 30 words per minute, a ten-word sentence lasts about 20 seconds: 1,000 columns. The [baseline repository](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) documents the order: 256 threshold-crossing features, then 256 spike-band-power features for the same arrays. If you know the [primer on spectrograms](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception), the translation is direct: both are a 2-D picture of a signal changing in time, and both feed the same family of sequence models.

### What the dataset holds

10,948 sentences over **45 sessions spanning 20 months**. Training and validation sentences come with text and phonemes; the 1,450 test sentences with neither. The sentences mix corpora on purpose: a 50-word vocabulary, Switchboard (phone conversations), OpenWebText2 (web text), Harvard sentences, a custom high-frequency word set, and **sentences made of random words**. The submission is a CSV of 1,450 sentences, and there was **no inference time limit**: not a code competition, so teams decoded offline and uploaded text. That rule made billion-parameter language models legal at test time.

## 2. What made it hard

**One speaker, small data.** Speech recognizers learn from thousands of hours and thousands of voices. Here the "voice" is one brain and 10,948 sentences, which a model with millions of parameters can memorise. The 7th-place team faced "severe overfitting (0.0 training loss vs high validation loss)".

**The microphones drift.** Electrodes shift, tissue reacts, neurons near a tip die or appear. Over 20 months, the same attempted sound produces a different pattern on different days.

![Neural drift: the same phoneme's cloud of points sits in a different place on day 1 and day 300, so one shared boundary fails; after a day-specific linear layer the two days' clouds overlap](/imgs/blogs/kaggle-brain-to-text-25-solutions-8.webp)

In the figure (synthetic points), the "AA" and "IY" clouds of day 300 have slid away from day 1, so a boundary drawn on day 1 cuts the wrong cloud. A **day-specific linear layer**, a small matrix learned separately for each session and applied to the 512 features before the shared model, moves each day back into a common space. The baseline uses one 512 by 512 layer with a softsign activation per session. The 7th-place team added a "Temporal Consistency Loss" pulling adjacent days' matrices together, on the reasoning that drift is gradual.

**Random words break the language model.** Normally a language model is a free lunch: "I would like a cup of tea" beats "eye wood like a cop of tea", so it fixes mistakes. A random-word sentence has no grammar to lean on, and an LM confidently "corrects" it into a fluent wrong sentence. The rules banned telling the model which corpus a test sentence came from but allowed detecting it automatically, which is why the 7th-place team built the confidence gate of section 8.

**Nothing limits the decoder.** With no runtime cap, the documented teams used OPT, Mistral-7B and a fine-tuned GPT-4. The binding constraint became **RAM for the n-gram model**: the baseline's 5-gram needs about 300 GB.

## 3. The metric on a toy example

**Word error rate (WER)** counts the word edits needed to turn your sentence into the reference: substitutions (wrong word), deletions (missing word) and insertions (extra word). The Evaluation page specifies an **aggregate** WER: sum the edits over all 1,450 sentences, then divide by the total number of reference words.

$$
\text{WER} = \frac{\sum_{i} \left(S_i + D_i + I_i\right)}{\sum_{i} N_i}
$$

Here $S_i$, $D_i$ and $I_i$ are the substitutions, deletions and insertions in sentence $i$, and $N_i$ is the number of words in its reference. A word is correct only if **every character matches, apostrophes included**; punctuation is not scored.

![Worked WER toy: three sentence pairs with one error each; aggregate WER is 3 errors over 12 words, 25.0%, while the mean of per-sentence WER would be 46.4%](/imgs/blogs/kaggle-brain-to-text-25-solutions-5.webp)

The toy has one error per sentence: "dont" for "don't" (the apostrophe counts), "yeah" for "yes", and a dropped "busy".

```python
# Illustrative toy: the Brain-to-text '25 metric (aggregate WER).
# Words are space-separated tokens; a word is correct only if every
# character matches, so "dont" vs "don't" is a substitution.

def edit_distance(ref, hyp):
    """Word-level Levenshtein distance (substitutions, insertions, deletions)."""
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1,                            # deletion
                       d[j - 1] + 1,                        # insertion
                       prev + (ref[i - 1] != hyp[j - 1]))   # substitution
            prev = cur
    return d[-1]

pairs = [
    ("i don't want water", "i dont want water"),
    ("yes", "yeah"),
    ("the dog ran across the busy road", "the dog ran across the road"),
]

edits = words = 0
per_sentence = []
for ref, hyp in pairs:
    r, h = ref.split(), hyp.split()
    e = edit_distance(r, h)
    edits, words = edits + e, words + len(r)
    per_sentence.append(e / len(r))
    print(f"{e} edit(s) / {len(r)} words  ->  {e / len(r):6.1%}   {ref!r}")

print(f"aggregate WER (what Kaggle scored): {edits}/{words} = {edits / words:.1%}")
print(f"mean of per-sentence WER (not used): {sum(per_sentence) / len(per_sentence):.1%}")
```

```console
1 edit(s) / 4 words  ->   25.0%   "i don't want water"
1 edit(s) / 1 words  ->  100.0%   'yes'
1 edit(s) / 7 words  ->   14.3%   'the dog ran across the busy road'
aggregate WER (what Kaggle scored): 3/12 = 25.0%
mean of per-sentence WER (not used): 46.4%
```

Aggregate WER is 3 / 12 = 25.0%; a per-sentence average would be 46.4%, because the one-word sentence would weigh a full third. Our reading of the consequences: long sentences carry most of the score; text normalisation (lowercase, no punctuation, apostrophes exactly as the reference writes them) is free WER; and at the top every word is visible. The winner's 1.537% on roughly 967 private sentences of, say, ten words each is about 150 wrong words, and the 0.126-point gap between 1st and 2nd is about a dozen words (our estimate; the private word total is not published).

## 4. How a brain-to-text decoder works

Every documented team built the same machine, so we explain it once. If you know speech recognition, you know it: the classic **cascaded** ASR stack (acoustic model, lexicon, language model) with a neural encoder in place of the acoustic model. The [CTC vs RNN-T vs attention post](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment) covers the alignment theory in depth.

![The cascade: 512 neural features per 20 ms go into an encoder, which emits phoneme probabilities every 80 ms; an n-gram language model turns phonemes into word candidates, an LLM rescores them, and text comes out; the baseline GRU version scored 7.00% private WER](/imgs/blogs/kaggle-brain-to-text-25-solutions-4.webp)

The figure follows one sentence through four stages.

### Stage 1: the encoder turns neural frames into phoneme probabilities

**Phonemes** are the units of sound a language distinguishes: "cat" is K AE T, "hello" is HH AH L OW. 10,948 sentences cannot teach a model tens of thousands of words, but they can teach it 39 phonemes, each seen thousands of times. The baseline's output layer has **41 classes**: the CTC blank, 39 ARPAbet phonemes (the CMU dictionary's notation) and a word-boundary symbol.

The baseline encoder is a 5-layer GRU (a recurrent network that reads the sequence keeping a running memory) with 768 units per layer. It reads **patches of 14 bins (280 ms) with a stride of 4 bins (80 ms)**, so it emits one phoneme distribution every 80 ms.

### Stage 2: CTC aligns without timestamps

The labels say the sentence was "hello there", not *when* each phoneme was attempted. CTC (Connectionist Temporal Classification) solves this. The encoder emits one symbol per frame, including a **blank** meaning "nothing new here"; to read the answer, **merge repeated symbols, then delete blanks**.

<figure class="blog-anim">
<svg viewBox="0 0 880 330" role="img" aria-label="CTC collapse: a cursor sweeps 16 per-frame phoneme guesses; repeated symbols merge and blanks drop out, leaving HH AH L OW, word boundary, DH EH R, which reads hello there" style="width:100%;height:auto;max-width:880px">
<style>
.c1-cell{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.c1-sym{font:600 15px ui-monospace,SFMono-Regular,Menlo,monospace;fill:var(--text-primary,#1f2937);text-anchor:middle}
.c1-lbl{font:600 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.c1-tok{fill:none;stroke:var(--accent,#6366f1);stroke-width:2}
.c1-word{font:700 26px ui-sans-serif,system-ui;fill:var(--accent,#6366f1);text-anchor:middle}
.c1-cur{fill:var(--accent,#6366f1);opacity:.18}
.c1-drop{opacity:.22}
@keyframes c1-cur{0%{transform:translateX(0)}5.0%{transform:translateX(0)}70.6%{transform:translateX(780px)}96%{transform:translateX(780px)}100%{transform:translateX(0)}}
.c1-curA{animation:c1-cur 12s linear infinite}
@keyframes c1-d0{0%,6.5%{opacity:1}8.5%,96%{opacity:.22}100%{opacity:1}}
.c1-d0{animation:c1-d0 12s ease-in-out infinite}
@keyframes c1-d2{0%,15.3%{opacity:1}17.3%,96%{opacity:.22}100%{opacity:1}}
.c1-d2{animation:c1-d2 12s ease-in-out infinite}
@keyframes c1-d3{0%,19.6%{opacity:1}21.6%,96%{opacity:.22}100%{opacity:1}}
.c1-d3{animation:c1-d3 12s ease-in-out infinite}
@keyframes c1-d5{0%,28.4%{opacity:1}30.4%,96%{opacity:.22}100%{opacity:1}}
.c1-d5{animation:c1-d5 12s ease-in-out infinite}
@keyframes c1-d7{0%,37.1%{opacity:1}39.1%,96%{opacity:.22}100%{opacity:1}}
.c1-d7{animation:c1-d7 12s ease-in-out infinite}
@keyframes c1-d9{0%,45.9%{opacity:1}47.9%,96%{opacity:.22}100%{opacity:1}}
.c1-d9{animation:c1-d9 12s ease-in-out infinite}
@keyframes c1-d12{0%,59.0%{opacity:1}61.0%,96%{opacity:.22}100%{opacity:1}}
.c1-d12{animation:c1-d12 12s ease-in-out infinite}
@keyframes c1-d15{0%,72.1%{opacity:1}74.1%,96%{opacity:.22}100%{opacity:1}}
.c1-d15{animation:c1-d15 12s ease-in-out infinite}
@keyframes c1-k1{0%,10.9%{opacity:0}12.9%,96%{opacity:1}100%{opacity:0}}
.c1-k1{animation:c1-k1 12s ease-in-out infinite}
@keyframes c1-k4{0%,24.0%{opacity:0}26.0%,96%{opacity:1}100%{opacity:0}}
.c1-k4{animation:c1-k4 12s ease-in-out infinite}
@keyframes c1-k6{0%,32.8%{opacity:0}34.8%,96%{opacity:1}100%{opacity:0}}
.c1-k6{animation:c1-k6 12s ease-in-out infinite}
@keyframes c1-k8{0%,41.5%{opacity:0}43.5%,96%{opacity:1}100%{opacity:0}}
.c1-k8{animation:c1-k8 12s ease-in-out infinite}
@keyframes c1-k10{0%,50.3%{opacity:0}52.3%,96%{opacity:1}100%{opacity:0}}
.c1-k10{animation:c1-k10 12s ease-in-out infinite}
@keyframes c1-k11{0%,54.6%{opacity:0}56.6%,96%{opacity:1}100%{opacity:0}}
.c1-k11{animation:c1-k11 12s ease-in-out infinite}
@keyframes c1-k13{0%,63.4%{opacity:0}65.4%,96%{opacity:1}100%{opacity:0}}
.c1-k13{animation:c1-k13 12s ease-in-out infinite}
@keyframes c1-k14{0%,67.8%{opacity:0}69.8%,96%{opacity:1}100%{opacity:0}}
.c1-k14{animation:c1-k14 12s ease-in-out infinite}
@keyframes c1-w{0%,78%{opacity:0}83%,96%{opacity:1}100%{opacity:0}}
.c1-wA{animation:c1-w 12s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.c1-curA,.c1-d0,.c1-d2,.c1-d3,.c1-d5,.c1-d7,.c1-d9,.c1-d12,.c1-d15,.c1-k1,.c1-k4,.c1-k6,.c1-k8,.c1-k10,.c1-k11,.c1-k13,.c1-k14,.c1-wA{animation:none}}
</style>
<text class="c1-lbl" x="24" y="36">1. best symbol per output frame (one frame every 80 ms; _ = blank, | = word boundary)</text>
<rect class="c1-cur c1-curA" x="21" y="44" width="52" height="52" rx="8"/>
<g class="c1-drop c1-d0"><rect class="c1-cell" x="24" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="47" y="75">_</text></g>
<g class=""><rect class="c1-cell" x="76" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="99" y="75">HH</text></g>
<g class="c1-drop c1-d2"><rect class="c1-cell" x="128" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="151" y="75">HH</text></g>
<g class="c1-drop c1-d3"><rect class="c1-cell" x="180" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="203" y="75">_</text></g>
<g class=""><rect class="c1-cell" x="232" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="255" y="75">AH</text></g>
<g class="c1-drop c1-d5"><rect class="c1-cell" x="284" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="307" y="75">_</text></g>
<g class=""><rect class="c1-cell" x="336" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="359" y="75">L</text></g>
<g class="c1-drop c1-d7"><rect class="c1-cell" x="388" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="411" y="75">L</text></g>
<g class=""><rect class="c1-cell" x="440" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="463" y="75">OW</text></g>
<g class="c1-drop c1-d9"><rect class="c1-cell" x="492" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="515" y="75">_</text></g>
<g class=""><rect class="c1-cell" x="544" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="567" y="75">|</text></g>
<g class=""><rect class="c1-cell" x="596" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="619" y="75">DH</text></g>
<g class="c1-drop c1-d12"><rect class="c1-cell" x="648" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="671" y="75">DH</text></g>
<g class=""><rect class="c1-cell" x="700" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="723" y="75">EH</text></g>
<g class=""><rect class="c1-cell" x="752" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="775" y="75">R</text></g>
<g class="c1-drop c1-d15"><rect class="c1-cell" x="804" y="48" width="46" height="44" rx="6"/><text class="c1-sym" x="827" y="75">_</text></g>
<text class="c1-lbl" x="24" y="138">2. merge repeats, then drop blanks: the phoneme sequence</text>
<g class="c1-k1"><rect class="c1-tok" x="76" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="99" y="177">HH</text></g>
<g class="c1-k4"><rect class="c1-tok" x="232" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="255" y="177">AH</text></g>
<g class="c1-k6"><rect class="c1-tok" x="336" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="359" y="177">L</text></g>
<g class="c1-k8"><rect class="c1-tok" x="440" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="463" y="177">OW</text></g>
<g class="c1-k10"><rect class="c1-tok" x="544" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="567" y="177">|</text></g>
<g class="c1-k11"><rect class="c1-tok" x="596" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="619" y="177">DH</text></g>
<g class="c1-k13"><rect class="c1-tok" x="700" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="723" y="177">EH</text></g>
<g class="c1-k14"><rect class="c1-tok" x="752" y="150" width="46" height="44" rx="6"/><text class="c1-sym" x="775" y="177">R</text></g>
<text class="c1-lbl" x="24" y="236">3. the language model turns phonemes into words</text>
<text class="c1-word c1-wA" x="440" y="284">hello there</text>
<text class="c1-lbl" x="700" y="322">illustrative frames</text>
</svg>
<figcaption>How CTC turns per-frame guesses into a phoneme sequence: as the cursor passes, repeated symbols merge and blanks fade out, leaving HH AH L OW | DH EH R, which the language model reads as "hello there".</figcaption>
</figure>

The animation sweeps 16 frames (1.28 seconds): "HH HH" merges, blanks vanish, and the boundary splits two words. The blank also spells doubles: "L _ L" stays two L's, "L L" collapses to one.

```python
# Illustrative toy: greedy CTC decoding of per-frame phoneme guesses.
# One frame every 80 ms; "_" is the CTC blank, "|" is the word boundary.

frames = "_ HH HH _ AH _ L L OW _ | DH DH EH R _".split()

def ctc_collapse(frames, blank="_"):
    out, prev = [], None
    for sym in frames:
        if sym != prev and sym != blank:   # merge repeats, then drop blanks
            out.append(sym)
        prev = sym
    return out

phonemes = ctc_collapse(frames)
print("frames  :", len(frames), "x 80 ms =", len(frames) * 80, "ms")
print("phonemes:", " ".join(phonemes))

# A blank between two identical symbols keeps both:
print("L _ L   :", " ".join(ctc_collapse("L _ L".split())))
print("L L     :", " ".join(ctc_collapse("L L".split())))
```

```console
frames  : 16 x 80 ms = 1280 ms
phonemes: HH AH L OW | DH EH R
L _ L   : L L
L L     : L
```

In training, CTC sums the probability of **every** frame-level path that collapses to the right answer:

$$
P(y \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} p(\pi_t \mid x)
$$

where $x$ is the neural input, $y$ the phoneme sequence, $\pi$ a frame-level path, $\mathcal{B}$ the merge-then-delete-blanks function, and $p(\pi_t \mid x)$ the encoder's probability for symbol $\pi_t$ at frame $t$. The loss is $-\log P(y \mid x)$, computed by dynamic programming, so the model learns *where* each phoneme happens without anyone labelling it.

### Stage 3: the n-gram model turns phonemes into words

![Phonemes to words: the phoneme string AY S K R IY M splits into "ice cream" or "I scream", and a third split "eyes cream" is crossed out; illustrative bigram probabilities and context decide between them](/imgs/blogs/kaggle-brain-to-text-25-solutions-6.webp)

Phonemes are ambiguous: AY S K R IY M is "ice cream" or "I scream". The decoder needs a **lexicon** (which phoneme strings spell which words) and a **language model** (which word sequences are likely). An **n-gram model** estimates each word's probability from the $n-1$ words before it, counted from a large corpus; it knows "we all ate" is followed by "ice" far more often than by "I" (probabilities in the figure illustrative). A beam search scores encoder output, lexicon and n-gram together, keeping the best partial sentences alive.

The baseline exposes the knobs: keep the 100 best sentences (`--nbest 100`), acoustic scale 0.325, LM weight `--alpha 0.55`, `--blank_penalty 90`. Roughly, in log space:

$$
\text{score}(W) = \lambda_{\text{ac}} \log P_{\text{enc}}(W \mid x) + \alpha \log P_{\text{LM}}(W) + \beta \lvert W \rvert
$$

with $\lambda_{\text{ac}}$ the acoustic scale, $\alpha$ the LM weight and $\beta$ a per-word bonus that stops the search preferring short sentences. Memory is the price: the baseline's 3-gram needs about 60 GB of RAM, the 5-gram about 300 GB.

### Stage 4: an LLM rescores the shortlist

![LLM rescoring: five candidate sentences, each with an n-gram plus encoder score bar and an LLM score bar; the combined score picks "i would like a cup of tea" (scores illustrative)](/imgs/blogs/kaggle-brain-to-text-25-solutions-7.webp)

An n-gram model sees a few words back; an LLM sees the whole sentence and knows "a cup of tea" is idiomatic and "a cup of tee" is not. The baseline adds the log-probability from [OPT 6.7B](https://huggingface.co/facebook/opt-6.7b) to each of its 100 candidates and keeps the best. In the figure (illustrative), candidates close on the n-gram score spread apart on the LLM score.

The host's pipeline scored **6.70% public and 7.00% private** (leaderboard row "UCD-NPL causal RNN + 5gram"). It trains for 120,000 mini-batches, about 3.5 hours on an RTX 4090, to a 10.1% validation phoneme error rate, with white-noise (std 1.0), constant-offset (std 0.2) and random-cut (up to 3 bins) augmentation plus Gaussian smoothing. Every team started from it; the [baseline code](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) is the best hands-on introduction.

## 5. The scorecard

| Rank | Team | Private WER | Public rank (WER) | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Infera-Neuro | 1.537% | 1 (1.363%) | not public | not public | no public writeup |
| 2 | EPFL-INL | 1.663% | 2 (1.393%) | not public | not public | no public writeup |
| 3 | BIT | 1.773% | 6 (1.757%) | pretrained transformer + cascade | 367 h cross-species pretraining, 29 seeds merged by fine-tuned GPT-4 | [paper, arXiv 2511.21740](https://arxiv.org/abs/2511.21740) |
| 4 | Tether Evo Engineers | 1.867% | 4 (1.666%) | not public | not public | press release, no method |
| 5 | Tether Evo | 1.930% | 5 (1.727%) | not public | not public | press release, no method |
| 6 | meandhow | 2.244% | 7 (2.181%) | not public | not public | no public writeup |
| 7 | DataMogger | 2.997% | 3 (1.636%) | SSM + RNN ensemble + cascade | Bi-Mamba + GRU, 4-gram in 19 GB, confidence-gated Mistral-7B | [Kaggle writeup](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) |
| 8 | first-token-45 | 3.091% | 13 (3.393%) | not public | not public | no public writeup |
| 9 | sean sfn | 3.138% | 12 (3.393%) | not public | not public | no public writeup |
| 10 | Kord | 3.609% | 8 (2.575%) | not public | not public | no public writeup |
| (benchmark) | Stanford-NPTL causal RNN Ensemble + 5gram | 3.892% | (3.090%) | host benchmark | unranked | leaderboard row |
| (baseline) | UCD-NPL causal RNN + 5gram | 6.999% | (6.696%) | host baseline | unranked | [baseline repo](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) |

The public board scored one third of the test sentences (about 483), the private board the other two thirds (about 967); 576 entrants made 3,248 submissions. **Only ten teams beat the host's own causal RNN ensemble** (3.892% private), and the top-10 table is mostly "not public". The host floated a "lessons learned from Brain-to-text '25" whitepaper, as for the previous edition; none had appeared by December 8, 2026.

![Leaderboard shake-up: each top-10 team's public WER as a hollow dot and private WER as a filled dot; BIT barely moves, DataMogger jumps from 1.636% to 2.997%, and the host benchmark sits at 3.090% to 3.892%](/imgs/blogs/kaggle-brain-to-text-25-solutions-9.webp)

Most teams got worse on the private set, by 0.06 to 0.27 points for ranks 1, 2, 4, 5 and 6, which is normal: picking a submission partly by public score flatters the public number. Two rows break the pattern. **BIT barely moved** (1.757% to 1.773%) and climbed from 6th to 3rd. **DataMogger nearly doubled** its error (1.636% to 2.997%) and fell from 3rd to 7th. With about 483 public sentences, a pipeline tuned on the public board can fit those sentences; neither team stated a cause, so that is our hypothesis. first-token-45 and sean sfn entered the top 10 from public 13th and 12th, each with three submissions and the same public score of 3.393%.

## 6. The winners nobody can read: 1st Infera-Neuro and 2nd EPFL-INL

The prize rules required a one-page summary plus code, sent privately to the organizers by January 31, 2026. Neither top team posted a writeup, forum topic, paper or repository we could find. The winners were announced on March 10, 2026 on X and LinkedIn; a search-result summary of that post lists Zahra Jahanshiri, Masoud Farivar and Siavash Rezazadeh 1st, Jinhan Liu and Mahsa Shoaran 2nd, Yizi Zhang (BIT's first author) 3rd, and members of the two Tether teams as honorable mention. We could not open the post, so treat the names as unverified; they match the leaderboard usernames. Both teams held 1st and 2nd on both boards, so their lead was not a public-board artifact. Beyond that, any claim about their methods would be invented.

### Decision log, 1st place (Infera-Neuro)

We keep the series' decision-log format so the gap is visible, filling only the Evidence column, from the leaderboard.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Encoder choice: not stated | not stated | not stated | private 1.537%, 0.236 points ahead of the best documented method (BIT) | not stated |
| 2 | Language-model stage: not stated | not stated | not stated | not stated | not stated |
| 3 | Ensembling: not stated | not stated | not stated | not stated | not stated |
| 4 | Submission selection: not stated | not stated | not stated | 95 submissions; public 1.363% held up as private 1.537%, still 1st | not stated |

### Decision log, 2nd place (EPFL-INL)

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Encoder choice: not stated | not stated | not stated | private 1.663% | not stated |
| 2 | Language-model stage: not stated | not stated | not stated | not stated | not stated |
| 3 | Submission selection: not stated | not stated | not stated | 64 submissions; public 1.393% to private 1.663%, the largest drop among ranks 1 to 3 | not stated |

Where they disagreed with the winner, we cannot say. When prize paperwork is private, the public record of how to win is written by the teams just below the money. The rest of this post is that record.

## 7. 3rd place BIT: a foundation model for the motor cortex

BIT (team "braintotext", private 1.773%) is the best documented solution because it is a research paper: [*A cross-species neural foundation model for end-to-end speech decoding*](https://arxiv.org/abs/2511.21740) by Zhang, He, Fan, Liu, Yu, Le, Li, Linderman, Duncker, Willett, Mesgarani and Paninski (ICLR 2026), with [code on GitHub](https://github.com/yzhang511/bit). The paper reports "BIT Cascaded + Ensemble" at 1.76% on the '25 public board, which is the team's public 1.757%.

**The idea in one sentence:** pretrain a transformer on hundreds of hours of motor-cortex recordings so it already knows what neural activity looks like, teach it this one man's phonemes, and run 29 seed copies so a fine-tuned GPT-4 can merge their opinions.

**Why pretraining helps.** A beginner learning a song must learn both the instrument and the song; an experienced player only learns the song. The baseline GRU is the beginner, learning neural data and T15's phonemes from the same 10,948 sentences. BIT first spends 367 hours learning the instrument.

![BIT pretraining: neural activity cut into time patches, an illustrative pattern of patches masked out, a transformer reconstructing them, pretrained on 367 hours of human and monkey recordings, then fine-tuned with a CTC head to output phonemes](/imgs/blogs/kaggle-brain-to-text-25-solutions-10.webp)

### How it works

1. **Patching.** Consecutive 20 ms bins are grouped into multi-bin **time patches** (following Feghhi et al., 2025); each patch is one transformer token, as a word piece is for a text model.
2. **Read-in.** A **subject-specific linear read-in layer** maps each subject's electrodes into a shared space: the day-specific layer of section 2, applied across people and monkeys.
3. **Masked pretraining.** Random patches are hidden and the transformer reconstructs them, scored by mean squared error: BERT's fill-in-the-blank for neurons. No labels are needed, so the paper pools **367 hours of human and monkey Utah-array recordings** across speech and arm tasks, and compares BIT-All, BIT-Human and BIT-TFS (from scratch).
4. **Fine-tuning.** A linear CTC head outputs phonemes for T15. Time masking is removed here because "pretraining with extensive data augmentations has already mitigated overfitting".
5. **Decoding.** Phoneme logits go into a 5-gram LM, rescored with OPT: the baseline's cascade.

Pretrained variants beat both the from-scratch transformer and the RNN on attempted speech; on the '24 benchmark a single BIT model scored 6.35% WER against the previous best single model's 7.98%.

### The ensemble and the LLM merger

![Seed ensemble and LLM merger: rows of sentence hypotheses from different seeds mostly agree, with disagreements highlighted at different positions; a fine-tuned GPT-4 reads all 29 and writes one merged sentence](/imgs/blogs/kaggle-brain-to-text-25-solutions-11.webp)

For '25, BIT trained **29 encoders that differ only in random seed**. In the paper's words: "We fine-tune GPT-4 to merge the phoneme and sentence outputs from these 29 models." The grid shows why it works (hypotheses illustrative): different seeds make **different** mistakes, one hearing "this it" for "visit", another "his" for "is". A vote fixes positions where most agree; an LLM merger can also see that the phoneme strings agree on V IH Z IH T where a sentence decode went astray, and write what a person would say.

This was the lesson of the previous edition. The '24 winner, DConD-LIFT (University of Washington), merged a 10-RNN ensemble with a fine-tuned GPT-3.5, and the organizers' [Brain-to-Text Benchmark '24 lessons paper](https://arxiv.org/abs/2412.17227) concluded that "the largest improvements in accuracy were achieved using an ensembling approach". BIT's '24 entry (10 models, GPT-3.5) scored 5.10% against the previous best ensemble's 5.68%; for '25 they scaled to 29 models and GPT-4.

### Cascaded versus end-to-end

![Cascaded versus end-to-end: on the '25 public board BIT's cascade plus ensemble scored 1.76% and its end-to-end audio-LLM plus ensemble 7.76%; on '24, BIT single 6.35% against the previous best 7.98%, BIT ensemble 5.10% against 5.68%](/imgs/blogs/kaggle-brain-to-text-25-solutions-12.webp)

The paper's research contribution is an **end-to-end** decoder: the encoder feeds an MLP projector into an audio language model, Aero1-Audio 1.5B (an audio-extended Qwen2.5-1.5B), fine-tuned with LoRA and a contrastive loss aligning neural embeddings with text, prompted with "decode the above neural activity into an English sentence:". At comparable size, **audio-pretrained LLMs beat text-only ones**, plausibly because reading sound features is closer to reading neural features.

But on the '25 public board the end-to-end ensemble scored **7.76%** and the cascade **1.76%**, 4.4 times fewer errors. The phoneme bottleneck is not a crutch: it gives the encoder a small, well-posed problem (39 sounds) it can learn from this data, and hands the open-ended part to models trained on billions of words.

### Decision log, 3rd place (BIT)

The rows are the paper's stated reasoning mapped onto the competition entry.

| # | Observation | Hypothesis | Experiment | Evidence | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Transformers need large datasets; earlier transformer decoders had no large-scale pretraining | A pretrained transformer encoder beats RNNs and from-scratch transformers | Masked pretraining on 367 h of cross-species, cross-task data; compare BIT-All, BIT-Human, BIT-TFS, RNN | Pretrained variants beat BIT-TFS and RNN; '24 single model 6.35% vs prior best 7.98% | Use the pretrained BIT-All encoder |
| 2 | Pretraining with heavy augmentation already curbs overfitting | Time masking is no longer needed at fine-tune | Remove the time-masking module during CTC fine-tuning | not stated | Removed |
| 3 | In '24, all top entries used ensembling with LLM merging | Seed ensemble plus a fine-tuned LLM merger lowers WER | 29 seed encoders on T15, fine-tuned GPT-4 merges phoneme and sentence outputs | '25 public 1.76% (Kaggle private 1.773%); '24 ensemble 5.10% vs prior 5.68% | Submitted as the main entry |
| 4 | Cascaded decoders give the lowest WER but are not differentiable end to end | An end-to-end audio-LLM decoder narrows the gap | Aero1-Audio 1.5B (plus Qwen text LLMs and Qwen2-Audio-7B) with contrastive alignment | '25 public: end-to-end ensemble 7.76% vs cascade 1.76% | Cascade stays the leaderboard entry |
| 5 | Which LLM suits neural input | Audio-pretrained LLMs suit "audio-like" neural features | Compare text and audio LLMs of similar size | Aero1-Audio 1.5B "consistently achieving the best results" | Use Aero1-Audio 1.5B for end-to-end |

Rows 1 and 3 bought the leaderboard position: pretraining made each model better, the ensemble made the set better than any member. Hyperparameters were chosen by sampling optimizer settings for 30 models and keeping the best on validation. A pipeline whose choices were made on validation data is consistent with a private score that barely moved, though the paper does not claim that link.

## 8. Ranks 4 to 10, grouped by what we know

### 4th and 5th: Tether Evo Engineers and Tether Evo (press release, no method)

Two teams from Tether finished 4th (1.867%) and 5th (1.930%). Their [press release of February 12, 2026](https://tether.io/news/tether-evo-scores-top-5-in-global-ai-benchmark-for-brain-to-text-ai-challenge/) is the only public statement either made, which is why we count it as a writeup. It claims "a fourth-place finish" and "twice in the top five", describes the task as turning "256 channels of raw neural activity into clear, fluent text without precise time-alignment data", and lists goals of "local execution, robustness to noisy inputs, and efficient representation". No architecture, language model or WER breakdown. Tether Evo made 175 submissions, the most of any top-6 team.

### 6th meandhow, 8th first-token-45, 9th sean sfn, 10th Kord (no writeup)

Only the campaign shapes are public. meandhow stopped submitting on December 22, nine days early, with 35 submissions and a small drop (2.181% to 2.244%). first-token-45 and sean sfn made three submissions each, both last on November 14, and rose on the private board. Kord made 211 submissions, the most in the top 10, and fell from public 8th to private 10th (2.575% to 3.609%); a Kord member asked whether winning methods would be shared, and the host answered "Maybe!". Many submissions plus a large public-to-private drop is the classic signature of tuning to the public board, but no team said so.

### 7th: DataMogger (SoftWindow Bi-Mamba + GRU + KenLM, private 2.997%)

DataMogger's [writeup](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) is the only top-10 Kaggle writeup, with a [GitHub repository](https://github.com/greentree327/brain-to-text-mamba-decoder) holding the submission notebook. Everything ran on a single A100 in Google Colab, and the stated problem was "severe overfitting" under "strict compute limits", so they wanted "a model light on RAM but heavy on regularization".

![7th place DataMogger: two models make mistakes at different word positions and averaging their logits fixes both; the custom 4-gram KenLM fits in 19 GB while the baseline 3-gram needs about 60 GB and 5-gram about 300 GB](/imgs/blogs/kaggle-brain-to-text-25-solutions-13.webp)

**Two encoders that fail differently** (left panel, error positions illustrative). A **SoftWindow Bi-Mamba** paired with a **GRU**. Mamba is a state-space model (SSM): like an RNN it carries a compressed memory along the sequence, but it scans long sequences fast and decides, input by input, how much to remember. "Bi" means a forward and a backward copy, legal because decoding is offline. Theirs has "3-layer input compression with heavy dropout" and a "Soft Sliding Window" that biases the SSM "to prioritize short-term memory"; our gloss is that a phoneme is a short event, so a fast-fading memory fits. The GRU uses orthogonal initialisation (README). The team found Mamba "captured long-range semantic context while GRU stabilized short-range acoustic modeling" and that "their error patterns were highly uncorrelated". When two models err in different places, averaging their logits lets each correct the other; they averaged **within** each family, then combined families downstream.

**Handling drift.** Day-specific linear transforms plus the **Temporal Consistency Loss**, "minimizing the difference between adjacent day matrices". With 45 sessions, 45 separate 512 by 512 matrices are many parameters for little data; the loss says neighbouring days need similar corrections.

**A language model that fits** (right panel). The 5-gram's 300 GB was impossible on Colab, so they "compiled a custom flashlight decoder with `kTrieMaxLabel=14`" and fit "a robust 4-gram model into just 19GB RAM" (the README says 14 GB, trained on "Wiki + Switchboard + News"; which figure describes the final submission is not stated). `kTrieMaxLabel` is a compile-time constant of flashlight's lexicon trie (a tree of phoneme prefixes) that caps how many words can share one node, and phoneme spellings have many homophones; that is our reading, since the writeup does not explain it. The saving itself comes from the smaller 4-gram.

**The LISA gate.** Their inference router, "LLM-Integrated Scoring Aggregation", is the most transferable idea in the writeup.

![The LISA gate: a histogram of normalised n-gram scores with a big hump of coherent sentences on the right and a small hump of random-word sentences on the left; sentences at or above -3.76 go to Mistral-7B rescoring, those below keep the n-gram output](/imgs/blogs/kaggle-brain-to-text-25-solutions-14.webp)

Each sentence gets a normalised n-gram score: how plausible the decode looks to the LM. At or above **-3.76** it goes to Mistral-7B for rescoring; below, it "bypassed the LLM to avoid hallucinations on random sequences" (distribution in the histogram illustrative; threshold theirs). It answers the random-word corpus directly, and it is the "automatic corpus detection" the rules allowed.

```python
# Illustrative toy of a confidence gate in front of an LLM rescorer.
# NOT the 7th-place code: their threshold (-3.76) is on their own normalised
# n-gram score; here "normalised" means mean log10 probability per word under
# a tiny made-up bigram table, so the numbers only show the shape of the idea.
import math

BIGRAM = {  # log10 P(word | previous word), made up for the toy
    ("<s>", "i"): -1.0, ("i", "would"): -1.2, ("would", "like"): -0.8,
    ("like", "some"): -1.1, ("some", "tea"): -1.6, ("tea", "</s>"): -0.7,
}
UNSEEN = -6.0  # back-off penalty for a pair the table has never seen

def normalised_score(sentence):
    words = ["<s>"] + sentence.split() + ["</s>"]
    total = sum(BIGRAM.get(pair, UNSEEN) for pair in zip(words, words[1:]))
    return total / (len(words) - 1)

THRESHOLD = -3.76
for s in ["i would like some tea", "lamp purple seven quickly window"]:
    score = normalised_score(s)
    route = "LLM rescoring" if score >= THRESHOLD else "keep n-gram output"
    print(f"{score:6.2f}  {route:18s}  {s}")
```

```console
 -1.07  LLM rescoring       i would like some tea
 -6.00  keep n-gram output  lamp purple seven quickly window
```

Dividing by the word count is what "normalised" buys: otherwise every long sentence looks implausible because it multiplies more probabilities. The writeup does not say how -3.76 was chosen.

**Test-time adaptation.** The third LISA step is "Batched Test-Time Adaptation on high-confidence predictions": briefly updating the model on confidently decoded test sentences so it follows the test sessions' drift. No details are given.

**What it bought, and what it lost.** No ablations, validation WER or ensemble size are reported; the writeup says the pipeline decoded "both coherent speech and random patterns with high fidelity". The private 2.997% is about 2.3 times better than the 7.00% baseline, so it works. But it is the largest fall in the top 10, and the likely suspects are the parts with free parameters tuned on limited data (a hand-set threshold, test-time adaptation, submission choice by public score). The team does not explain the drop. With no 2nd-place method to contrast, **BIT versus DataMogger** is the instructive pair: one bought robustness with pretraining and 29 seeds and moved 0.02 points between boards; the other bought efficiency with model diversity and a gate and moved 1.36.

## 9. Every other writeup: rank 356, Skala Hamasaed Fatah

The fourth writeup is [the only public solution outside the top 20](https://www.kaggle.com/competitions/brain-to-text-25/writeups/transformer-based-decoding-with-1d-upsampling), and it shows what happens when one stage of the cascade is missing.

**What it did.** Z-score normalisation (each feature minus its mean, over its standard deviation), a **4-layer Transformer encoder with 8-head attention**, a **ConvTranspose1d** layer that upsamples the sequence in time, **CTC on characters**, and AdamW. The [notebook is public](https://www.kaggle.com/code/skalahamasaedfatah/brain-to-text-skala).

**Why the upsampling.** CTC needs at least as many output frames as label symbols, plus a blank between repeats. Characters are longer than phonemes ("hello there" is 7 phonemes plus a boundary, but 11 characters), so a downsampled sequence can be too short to align; a transposed convolution stretches it back. In the writeup's words, this "ensured that the output sequence length was optimal for CTC Loss decoding".

**What it scored.** Private 0.99984, public 1.00000: effectively every word wrong. The writeup's "score of 0.9" does not match the leaderboard. No language model is mentioned, and character CTC trained on one person's neural data with no lexicon or LM has nothing to stop it inventing non-words. It is the cleanest negative result in the competition: **the language side is not optional**.

Two non-entries used the benchmark: Zamora Vera and Gonzalez-Lopez (arXiv 2607.26751, read via a summary) found a phoneme GRU at 21.19% WER and Mamba hybrids "unable to surpass the recurrent baseline"; BrainWhisperer (arXiv 2603.13321) reports results on the '25 splits. Neither counts as a writeup.

## 10. The technique matrix

![Technique matrix: rows of techniques, columns for the host baseline, BIT, DataMogger, Skala and the eight top-10 teams with no public method; n-gram LM, LLM rescoring, day or session layers and ensembles are each 2 of 3 among entrants with a public method](/imgs/blogs/kaggle-brain-to-text-25-solutions-15.webp)

The denominator is the three entrants with a public method (BIT, DataMogger, Skala), with the host baseline as reference and the eight undocumented top-10 teams as unknown. Recounted from the cells: n-gram LM, LLM rescoring or merging, day or session layers, ensembles and transformer encoders are 2 of 3 each; pretraining, GRU, Mamba, character CTC, confidence gate and test-time adaptation 1 of 3 each. Phoneme CTC is 1 of 3 stated plus one unknown, because DataMogger never names its output units. The one entrant missing every language-side cell is the one at 99.98%.

### Per-writeup technique table

| Writeup | Front end | Backbone | Head / labels | Augment | Language side | Ensemble | Inference extras | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (host) | 512 features, Gaussian smoothing, day-specific 512x512 layers, 14-bin patches, stride 4 | 5-layer GRU, 768 units, dropout 0.4 | linear, CTC over 41 classes (phonemes) | white noise 1.0, offset 0.2, random cut 3 | n-gram (1/3/5-gram) + OPT-6.7B, n-best 100 | not used in baseline (benchmark ensemble row exists) | none | 6.70% public, 7.00% private |
| 3rd BIT | 20 ms bins in multi-bin time patches, subject-specific read-in | transformer, masked pretraining on 367 h | linear, CTC over phonemes | masking in pretraining; time masking removed at fine-tune | 5-gram + OPT; fine-tuned GPT-4 merger | 29 seeds | none stated | 1.757% public, 1.773% private |
| 7th DataMogger | day-specific linear transforms + Temporal Consistency Loss | SoftWindow Bi-Mamba (Mamba2) + GRU | not stated | not stated | custom 4-gram KenLM (19 GB), Mistral-7B rescoring | logit averaging within families; size not stated | LISA gate at -3.76, batched TTA | 1.636% public, 2.997% private |
| 356th Skala | Z-score normalisation | 4-layer, 8-head transformer + ConvTranspose1d upsampling | CTC over characters | not stated | none stated | none stated | none stated | 100.000% public, 99.984% private |
| 4th, 5th Tether | not stated | not stated | not stated | not stated | not stated | not stated | not stated | 1.867% / 1.930% private |

## 11. What did not work

Few writeups report failures, so every item has an owner.

- **End-to-end decoding through an LLM** (BIT): 7.76% versus 1.76% for the cascade on the '25 public board.
- **Training to zero loss** (DataMogger): fixed with heavy dropout, the consistency loss and an ensemble.
- **The full-size 5-gram** (DataMogger): about 300 GB of RAM; replaced by a 4-gram in 19 GB.
- **Running the LLM on every sentence** (DataMogger): hallucinations on random-word sequences, gated off below -3.76.
- **Time masking during fine-tuning** (BIT): removed after pretraining; no number given.
- **Character CTC with no language model** (Skala): 99.98% private WER.
- **SSMs and transformers as drop-in replacements** ('24 lessons paper; Zamora Vera and Gonzalez-Lopez): neither beat the RNN in '24; in '25 the documented transformer needed 367 hours of pretraining and the documented Mamba was paired with a GRU.

## 12. Lessons that transfer

1. **The ASR stack transplants almost whole.** Phoneme targets, CTC, a lexicon, an n-gram LM and LLM rescoring all came from speech recognition, and every documented top entry kept that shape. If you know the [ASR training playbook](/blog/machine-learning/speech-to-text/training-asr-models), you know most of a brain decoder.
2. **Put the bottleneck where the data is.** 10,948 sentences can teach 39 phonemes but not English; the language side does the rest. BIT's cascade beat its end-to-end model 4.4 times over.
3. **Ensembles plus an LLM merger are the dominant documented move:** '24's winner (10 RNNs plus GPT-3.5) and BIT's '25 entry (29 seeds plus GPT-4).
4. **Gate your priors.** When some inputs are not what people say, measure how plausible the decode looks and keep the LLM away from what it cannot judge (DataMogger).
5. **Model drift explicitly**, and regularise the per-day layers: a consistency penalty (DataMogger) or a read-in on a pretrained model (BIT).
6. **With 483 public sentences, the public board is a noisy ruler.** BIT moved 0.02 points, DataMogger 1.36.

### If you enter a competition like this

- Reproduce the host baseline and match its validation WER before changing anything.
- Normalise text exactly as the metric does: lowercase, no punctuation, apostrophes kept.
- Predict phonemes, not words, unless you have far more data.
- Budget RAM for the n-gram model before GPU for the encoder.
- Train several seeds from day one.
- Add LLM rescoring, test it on your oddest validation sentences, and gate it if it hallucinates.
- Choose final submissions on validation WER you trust, not public WER.
- Write the method up. Here, the teams who did are the only ones anyone can learn from.

Also in this series: [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions), [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions), [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions), [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions) and [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes). The other speech competitions covered so far are the [TensorFlow Speech Commands solutions](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions) and the [Text Normalization Challenge solutions](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions).

## References

### Competition

- [Brain-to-text '25 on Kaggle (overview, evaluation, data, rules)](https://www.kaggle.com/competitions/brain-to-text-25)
- [Brain-to-text '25 leaderboard](https://www.kaggle.com/competitions/brain-to-text-25/leaderboard)
- [Card et al., "An Accurate and Rapidly Calibrating Speech Neuroprosthesis", NEJM 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132)
- [Dataset on Dryad](https://doi.org/10.5061/dryad.dncjsxm85)
- [IEEE Spectrum, Elissa Welle, 2025-08-16](https://spectrum.ieee.org/speech-bci-machine-learning-competition)
- [Brain-to-Text '24 on EvalAI](https://eval.ai/web/challenges/challenge-page/2099)

### Writeups by rank

- 3rd, BIT: [Zhang et al., "A cross-species neural foundation model for end-to-end speech decoding", arXiv 2511.21740, ICLR 2026](https://arxiv.org/abs/2511.21740)
- 4th and 5th, Tether Evo Engineers and Tether Evo: [Tether press release, 2026-02-12 (no method)](https://tether.io/news/tether-evo-scores-top-5-in-global-ai-benchmark-for-brain-to-text-ai-challenge/)
- 7th, DataMogger: [7th place solution: Mamba + GRU + KenLM (with code)](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) and [Medium version](https://medium.com/@jackson3b04/7th-place-solution-mamba-gru-kenlm-with-code-brain-to-text-25-00f1c69dcd0d)
- 356th, Skala Hamasaed Fatah: [Transformer-based Decoding with 1D-Upsampling](https://www.kaggle.com/competitions/brain-to-text-25/writeups/transformer-based-decoding-with-1d-upsampling)
- 1st Infera-Neuro, 2nd EPFL-INL, 6th meandhow, 8th first-token-45, 9th sean sfn, 10th Kord: no public writeup found

### Code

- [Host baseline: Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- [BIT: yzhang511/bit](https://github.com/yzhang511/bit)
- [DataMogger: greentree327/brain-to-text-mamba-decoder](https://github.com/greentree327/brain-to-text-mamba-decoder)
- [Skala notebook: brain-to-text-skala](https://www.kaggle.com/code/skalahamasaedfatah/brain-to-text-skala)
- [OPT 6.7B on Hugging Face](https://huggingface.co/facebook/opt-6.7b)

### Papers and other sources

- [Willett et al., "Brain-to-Text Benchmark '24: Lessons Learned", arXiv 2412.17227](https://arxiv.org/abs/2412.17227)
- [Zamora Vera and Gonzalez-Lopez, "Phoneme- vs. Character-Level Targets and Selective State-Space Models for Intracortical Brain-to-Text", arXiv 2607.26751](https://arxiv.org/abs/2607.26751)
- [BrainWhisperer, arXiv 2603.13321](https://arxiv.org/abs/2603.13321)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [CTC vs RNN-T vs attention: ASR alignment](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment)
- [Training ASR models](/blog/machine-learning/speech-to-text/training-asr-models)
- [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [Kaggle Bengali.AI Speech Recognition: why cleaning the labels beat every model choice](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [Kaggle TensorFlow Speech Recognition Challenge: the words that were not on the list](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions)
- [Kaggle Text Normalization 2017: how the English and Russian winners taught a speech engine to read](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions)
