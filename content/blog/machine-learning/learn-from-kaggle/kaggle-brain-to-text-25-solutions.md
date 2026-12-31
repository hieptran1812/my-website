---
title: "Kaggle Brain-to-text '25: decoding attempted speech from neurons, and a leaderboard that kept its secrets"
date: "2026-12-08"
publishDate: "2026-12-08"
description: "A dissection of Brain-to-text '25: 256 electrodes in the speech motor cortex of one man with ALS, and what the public record says about how teams took word error rate from 7% to 1.537%: the BIT paper and code, Tether's BrainWhisperer ablations, DataMogger's gated ensemble, and silence from the two top teams."
tags: ["kaggle", "audio", "learn-from-kaggle", "competition", "speech", "brain-computer-interface", "neural-decoding", "ctc", "phonemes", "kenlm", "llm-rescoring", "mamba"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 46
---

> **TL;DR.** Brain-to-text '25 (July 7 to December 31, 2025, 463 teams, USD 9,000) gave competitors the electrical activity of one man with ALS as he tried to speak 10,948 sentences, recorded by 256 electrodes in his speech motor cortex over 20 months. The task was to write down the 1,450 test sentences he attempted, scored by aggregate word error rate. The host's baseline scored 6.70% on the public board; **Infera-Neuro won at 1.537% private WER, about 4.4 times fewer word errors.** Then the leaderboard went quiet: ranks 1 and 2 described their methods only in private prize summaries, and only one top-10 team posted a Kaggle writeup, though the teams ranked 3rd to 5th published papers about their decoders. What we can read says the field converged on one cascade: a neural encoder that outputs **phonemes** (speech sounds) with CTC, an **n-gram language model** that turns them into word candidates, and an **LLM** that picks or merges the best sentence, wrapped in **seed ensembles**. **The lesson:** when the signal is a brain instead of a microphone, the speech-recognition stack transplants almost whole, and most of the gains live on the language side, not in the encoder.

![Recipe strip: six slots filled with 3rd place BIT's choices, from 512 features per 20 ms bin through a pretrained transformer and phoneme CTC to 29 seed models merged by a fine-tuned GPT-4](/imgs/blogs/kaggle-brain-to-text-25-solutions-2.webp)

The strip above is the recipe of the **best documented** solution, 3rd place BIT, because the two teams above it never published theirs. It uses the same six slots as the [Bengali speech recognition post](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions), and the slots line up: features in, a sequence model, a CTC head, a language model at the end. The series starts with [how Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work); here the "audio" is not sound at all, which makes it a good final exam for the speech posts.

**What the public record holds.** Of the top 10, one team (7th) posted a Kaggle writeup, with code. One (3rd) published a [research paper](https://arxiv.org/abs/2511.21740) with a repository. The two Tether teams (4th and 5th) posted a [press release](https://tether.io/news/tether-evo-scores-top-5-in-global-ai-benchmark-for-brain-to-text-ai-challenge/) and also released a decoder paper, ablations, weights and code, although none of it fully describes their submission. The other six published nothing we could find, including both teams above 3rd. One more writeup comes from rank 356. Everything below about a team's method comes from these sources; general explanations of decoding are ours.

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
| 1 | Infera-Neuro | 1.537% | 1 (1.363%) | not public | not public | [team site](https://infera-neuro.com/), no method |
| 2 | EPFL-INL | 1.663% | 2 (1.393%) | not public | not public | no public writeup |
| 3 | BIT | 1.773% | 6 (1.757%) | pretrained transformer + cascade | 367 h cross-species pretraining, 29 seeds merged by fine-tuned GPT-4 | [paper, arXiv 2511.21740](https://arxiv.org/abs/2511.21740) |
| 4 | Tether Evo Engineers | 1.867% | 4 (1.666%) | Whisper-based, WFST cascade | "an extension" of the BrainWhisperer cascade | [paper](https://arxiv.org/abs/2603.13321), partial |
| 5 | Tether Evo | 1.930% | 5 (1.727%) | not stated | not stated | same lab, entry not described |
| 6 | meandhow | 2.244% | 7 (2.181%) | not public | not public | no public writeup |
| 7 | DataMogger | 2.997% | 3 (1.636%) | SSM + RNN ensemble + cascade | Bi-Mamba + GRU, 4-gram in 19 GB, confidence-gated Mistral-7B | [Kaggle writeup](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) |
| 8 | first-token-45 | 3.091% | 13 (3.393%) | not public | not public | no public writeup |
| 9 | sean sfn | 3.138% | 12 (3.393%) | not public | not public | no public writeup |
| 10 | Kord | 3.609% | 8 (2.575%) | not public | not public | no public writeup |
| (benchmark) | Stanford-NPTL causal RNN Ensemble + 5gram | 3.892% | (3.090%) | host benchmark | unranked | leaderboard row |
| (baseline) | UCD-NPL causal RNN + 5gram | 6.999% | (6.696%) | host baseline | unranked | [baseline repo](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) |

The public board scored one third of the test sentences (about 483), the private board the other two thirds (about 967); 576 entrants made 3,248 submissions. **Only ten teams beat the host's own causal RNN ensemble** (3.892% private), and the top-10 table is mostly "not public". The host floated a "lessons learned from Brain-to-text '25" whitepaper, as for the previous edition; the winners announcement of March 10, 2026 promised one "later in 2026", and we found none by December 31, 2026.

![Leaderboard shake-up: each top-10 team's public WER as a hollow dot and private WER as a filled dot; BIT barely moves, DataMogger jumps from 1.636% to 2.997%, and the host benchmark sits at 3.090% to 3.892%](/imgs/blogs/kaggle-brain-to-text-25-solutions-9.webp)

Most teams got worse on the private set, by 0.06 to 0.27 points for ranks 1, 2, 4, 5 and 6, which is normal: picking a submission partly by public score flatters the public number. Two rows break the pattern. **BIT barely moved** (1.757% to 1.773%) and climbed from 6th to 3rd. **DataMogger nearly doubled** its error (1.636% to 2.997%) and fell from 3rd to 7th. With about 483 public sentences, a pipeline tuned on the public board can fit those sentences; neither team stated a cause, so that is our hypothesis. first-token-45 and sean sfn entered the top 10 from public 13th and 12th, each with three submissions and the same public score of 3.393%.

## 6. The winners nobody can read: 1st Infera-Neuro and 2nd EPFL-INL

The prize rules required a one-page summary plus code, sent privately to the organizers by January 31, 2026. Neither top team posted a writeup, forum topic, paper or repository we could find. The organizer Nick Card [announced the official winners](https://www.linkedin.com/posts/nicholas-card_im-excited-to-announce-the-official-winners-share-7437261193381277696-0_-D) on March 10, 2026: Zahra Jahanshiri, Masoud Farivar and Siavash Rezazadeh first; Jinhan Liu and Mahsa Shoaran second; Yizi Zhang (BIT's first author) third; and Tommaso Boccato, Moein Khajehnejad, Michal Olak and Matteo Ferrante as honorable mention. The announcement calls the USD 1,000 prize third place, while the competition's Prizes page had listed it as "Most Innovative Approach". It contains no method details.

One public fact connects the top two. The [Infera-Neuro site](https://infera-neuro.com/) lists Professor Mahsa Shoaran of EPFL among its founding team, and Shoaran was also a member of the second-place EPFL-INL team. The site reports the win (1.537% WER, 1st of 463) without describing the method. The lab's earlier chip and neural-decoding papers are about other tasks, so we do not read a competition method into them. Both teams held 1st and 2nd on both boards, so their lead was not a public-board artifact. Beyond that, any claim about their methods would be invented.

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

### What each ingredient bought: the ablations

The paper's ablations let us split BIT's final number into its parts. The first table is holdout WER for attempted speech (Figure 2A of [the paper](https://arxiv.org/abs/2511.21740)); T12 is the '24 participant, T15 the '25 one, "casc" the 5-gram cascade and "E2E" the audio-LLM decoder.

| Encoder | T12 casc | T12 E2E | T15 casc | T15 E2E |
| --- | --- | --- | --- | --- |
| RNN | 9.8% | 19.9% | 6.7% | 16.0% |
| BIT from scratch | 8.0% | 16.5% | 5.2% | 12.2% |
| BIT, human data only | 7.5% | 15.8% | 4.4% | 11.4% |
| BIT, all data | 6.4% | 15.7% | 4.1% | 11.1% |

The second is '25 WER by entry (Table 2).

| Entry | '25 WER |
| --- | --- |
| RNN baseline + 5-gram | 6.67% |
| RNN + ensemble | 3.09% |
| RNN with test-time adaptation + pseudo-ensemble | 4.42% |
| BIT cascaded, one model | 4.06% |
| BIT cascaded + ensemble | 1.76% |
| BIT E2E, one model | 11.06% |
| BIT E2E + ensemble | 7.76% |

Read the chart below from the top. Swapping the RNN for a transformer trained from scratch takes 6.7% to 5.2%, a gain of 1.5 points with no extra data. Pretraining on all 367 hours takes 5.2% to 4.1%, another 1.1 points. The 29-seed merger then takes 4.06% to 1.76%, 2.3 points. So in this entry **the ensemble and merger are worth about twice the pretraining**, although pretraining is the paper's subject.

Two caveats. The ensemble row bundles two things, 29 seeds and a fine-tuned GPT-4, and the paper has no ensemble-size ablation and publishes neither the merger prompt nor its training data. And the number moved between paper versions: the '25 cascaded ensemble reads 2.21% in versions 1 and 2 and 1.76% from version 3 on, while the single-model numbers stayed put. The paper does not explain the change; our guess is that the ensemble or merger improved during the competition.

![Chart of BIT's '25 cascaded error rate: RNN 6.7%, transformer from scratch 5.2%, plus human pretraining 4.4%, plus monkey data 4.1%, then 29 seeds merged by GPT-4 1.76%](/imgs/blogs/kaggle-brain-to-text-25-solutions-16.webp)

The data itself is lopsided. Pretraining totals 366.8 hours: 97.8 human and 269.0 monkey, the monkey majority coming largely from one reaching dataset (Perich 2018, 147.0 hours). The last step in the chart, from human-only to all data, is worth 0.3 points on T15 cascaded. Dropping T15's own speech data from pretraining costs little (cascaded 4.06% to 4.36%, Table 8), so the gain does not rest on the model having seen this participant unlabelled.

On covert speech, only rehearsed in the head (a 50-word vocabulary, Figure 2B), the picture is stronger: the RNN scores 20.6% on T15, from scratch 16.6%, all data 10.2%. But a control in Table 9 shows that supervised and self-supervised pretraining on the same amount of data tie (12.53% against 12.67% for T12), so much of the covert-speech gain is data volume, not the masking objective.

The paper's other measured choices:

| Choice | Result (validation) | Source |
| --- | --- | --- |
| Input features, T12 phoneme error | threshold crossings 21.35%, spike-band power 18.64%, both 17.26% | Table 3 |
| End-to-end LLM, T15 WER | Aero1-Audio 1.5B 9.46%, Qwen2.5-7B 12.06%, Qwen2-Audio-7B 13.13% | Figure 3 |
| Projector into the LLM, T15 WER | linear 18.09%, cross-attention 17.67%, MLP 13.61% | Table 6 |

One wrinkle: the paper says the contrastive loss helps and that the neural prompt beats the audio prompt. That holds on T12; on T15 the best bar is the audio prompt **without** contrastive loss (8.79% against 9.46%). Table 6 is also captioned as covert speech with values that do not match Figure 2B, so treat it as directional.

### Configs and budget

The transformer is small: depth 7, 6 heads, embedding width 384, feed-forward width 512, about 7 million parameters, or 13 million with the per-subject read-in and read-out layers. Patches are 5 bins (100 ms), dropout 0.2 with 0.4 attention dropout, and the fine-tune augmentations are white noise 0.2, constant offset 0.05 and Gaussian smoothing 2.0. Pretraining is 400 epochs of AdamW at 5e-4 on one A100, under 2 days. Fine-tuning takes under 1 day per T15 model on one A40 or A100, after a 30-trial hyperparameter search on 4 A40s for under 2 days. The cascade decodes at about 0.24 seconds per sentence against 0.95 for end-to-end. The paper gives no total GPU-hour figure.

### How the key mechanisms look in code

The [repository](https://github.com/yzhang511/bit) is MIT licensed (copyright 2026 Yizi Zhang). The pretraining mask hides **spans** of patches, not single patches ([models/ndt.py](https://github.com/yzhang511/bit/blob/f107ae9/models/ndt.py#L258-L277)):

```python
# Compute patch span length
if torch.bernoulli(torch.tensor(self.expand_prob).float()):
    span = torch.randint(1, self.max_timespan + 1, (1,)).item()
else:
    span = 1

# Adjust mask ratio based on span length
mask_ratio_per_span = self.mask_ratio / span
num_masked_spans = int(mask_ratio_per_span * num_patches)

mask = torch.zeros((batch_size, num_patches), dtype=torch.bool, device=device)

# Generate mask for each trial in the batch
for b in range(batch_size):
    # Random starting indices for each span
    starts = torch.randperm(num_patches - span + 1, device=device)[:num_masked_spans]
    for s in starts:
        mask[b, s:s + span] = True
```

Line by line: with some probability a span length between 1 and the maximum is drawn (once per batch), otherwise it is 1. Dividing the mask ratio by the span keeps the number of hidden patches roughly constant whatever the length. Each trial then gets its own random start positions, and each start hides `span` consecutive patches. Spans can overlap, so the true hidden share is at most the nominal ratio. Why spans: neighbouring 100 ms patches are correlated, so a single hidden patch can be guessed by interpolation, while a run of them forces the model to learn how activity evolves.

The end-to-end alignment loss is a symmetric InfoNCE between pooled neural tokens and pooled text tokens ([models/bci.py](https://github.com/yzhang511/bit/blob/f107ae9/models/bci.py#L68-L78)):

```python
# Cosine similarity
logits = spike_token @ text_token.T
logit_scale = self.logit_scale.exp().clamp(max=self.max_scale)
logits = logits * logit_scale

labels = torch.arange(logits.size(0), device=logits.device)

# Symmetric InfoNCE
loss_s2t = F.cross_entropy(logits, labels, reduction="none")
loss_t2s = F.cross_entropy(logits.T, labels, reduction="none")
loss = (loss_s2t + loss_t2s) / 2
```

`logits` compares every neural summary in the batch with every text summary; the learnable scale acts as an inverse temperature; `labels` says the i-th neural trial belongs to the i-th sentence; and the two cross-entropies ask the question in both directions.

What is **not** in the repository matters as much: no pretraining config, no monkey data preparation, no 5-gram plus OPT decoder, no merger, prompt, ensemble script or weights. So the 1.76% cannot be rebuilt from the public code. Reading it (we ran nothing) also shows that the greedy CTC collapse helper updates its "last symbol" only when it emits, which merges two identical phonemes separated by a blank, the case the collapse toy above keeps apart. It affects greedy phoneme error and checkpoint choice by that metric; the size of the effect is unmeasured.

### Why an ensemble of seeds works, as a toy

The merger's gain comes from models that are wrong in different places. The toy below gives each model a 90% chance per word and takes a plain majority vote; it is not BIT's merger, only the statistics underneath it.

```python
# Illustrative toy: why more seeds help when their mistakes differ.
# Each model reads every word right with probability p. A wrong read is one of
# k confusable words. A position-wise majority vote picks the final word.
import random
from collections import Counter

def wer(n_models, p=0.9, k=3, shared=0.0, words=200_000, seed=0):
    rng = random.Random(seed)
    errors = 0
    for _ in range(words):
        if rng.random() < shared:          # a word every model gets wrong alike
            errors += 1
            continue
        votes = Counter(0 if rng.random() < p else rng.randint(1, k)
                        for _ in range(n_models))
        errors += votes.most_common(1)[0][0] != 0   # 0 is the correct word
    return errors / words

print("models  independent errors  1% of words shared")
for n in (1, 3, 5, 9, 29):
    print(f"{n:6d}  {wer(n):18.2%}  {wer(n, shared=0.01):18.2%}")
```

```console
models  independent errors  1% of words shared
     1               9.97%              10.87%
     3               2.22%               3.19%
     5               0.40%               1.36%
     9               0.01%               1.03%
    29               0.00%               1.03%
```

With independent errors the vote drives the error to zero. Give 1% of words a shared failure and it stops at about 1% however many seeds you add. Real seeds share far more than a toy does, which is why a merger that can use phoneme strings and language knowledge is worth more than a vote, and why the returns past about ten models are probably small (our inference; no team published the curve).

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

Rows 1 and 3 bought the leaderboard position: pretraining made each model better, the ensemble made the set better than any member. Hyperparameters were chosen by sampling optimizer settings for 30 models and keeping the best on validation. A pipeline whose choices were made on validation data is consistent with a private score that barely moved, though the paper does not claim that link. Note also that the paper never mentions Kaggle or a 3rd place; we match it to the team by the first author named in the winners announcement and by its 1.76% public score.

**Assessment.** The most transferable piece is the ordering of the gains: a better backbone, then more data, then an ensemble with a language-model merger. The pretraining is the hardest to copy (367 hours of curated Utah-array data, config unreleased) and the smallest of the three on attempted speech. The merger is cheap to copy in spirit but depends on a proprietary fine-tuned model and costs 29 training runs. None of it is real-time: the transformer is bidirectional. Against DataMogger, which also averaged many models, BIT's difference is a single architecture with stronger members (4.06% alone) and no hand-set thresholds.

## 8. Ranks 4 to 10, grouped by what we know

### 4th and 5th: Tether Evo Engineers and Tether Evo (BrainWhisperer)

Two teams from Tether finished 4th (1.867%, public 1.666%, 35 submissions) and 5th (1.930%, public 1.727%, 175 submissions). Their [press release](https://tether.io/news/tether-evo-scores-top-5-in-global-ai-benchmark-for-brain-to-text-ai-challenge/) of February 12, 2026 gives goals ("local execution, robustness to noisy inputs, and efficient representation") and no method. The substance is elsewhere. [BrainWhisperer](https://arxiv.org/abs/2603.13321), by Boccato, Olak and Ferrante of Tether Evo, is their decoder paper. On the competition it says one sentence: "An extension of our high-compute pipeline secured 4th place out of 466 teams". The extension is not described: no ensemble size, rescoring model or submission WER, and nothing about the 5th-place entry. So everything below describes the **base model**, not the submitted one.

**What it is.** Instead of pretraining an encoder on neural data as BIT did, BrainWhisperer starts from OpenAI's Whisper, pretrained on about 680,000 hours of speech, and teaches it to read electrodes. Spike counts and spike-band power pass through a day adaptation layer and two convolutions into a 6-layer Whisper-style encoder; a phoneme CTC head taps an intermediate layer; the pretrained Whisper decoder, tuned with LoRA (small trainable low-rank add-ons on frozen weights), writes text. That gives two outputs from one model: a cascade (phonemes into a weighted finite-state transducer and a 5-gram) or direct text.

**The two neural tricks.**

![BrainWhisperer mechanisms: a shared monthly day matrix plus a small per-day low-rank correction, drawn to area against a full per-day matrix, and a band-shaped attention matrix where each step sees only nearby steps](/imgs/blogs/kaggle-brain-to-text-25-solutions-19.webp)

First, the day layer is split: one full 512 by 512 matrix per **30-day month**, plus a low-rank product per **day**, a 512 by 16 matrix times a 16 by 512 one. That is 16,384 numbers per day against 262,144 for a full per-day matrix, which the team's [blog](https://qvac.tether.io/blog/brainwhisperer-brain-to-text) credits with about 1.5 points on the '25 data. Second, the early encoder layers use **windowed attention**: each 40 ms step sees only 28 steps either side (a window of 57, about 2.3 seconds); the same source says WER is over 10 points worse without it. Both encode a prior about this data: drift is mostly slow with a small daily wobble, and a phoneme's evidence is local.

The public repository has no licence file, so here is the windowing as pseudocode, after [encoder.py](https://github.com/tetherto/evo-brainwhisperer/blob/main/brainwhisperer/models/encoder.py):

```console
radius = attn_window_size // 2                 # 57 -> 28 steps
mask[i, j] = 0 if |i - j| <= radius else -inf
for i, layer in enumerate(layers):             # 6 Whisper encoder layers
    x = layer(x, mask if i <= last_phoneme_layer else None)   # windowed up to layer index 3
phone_logits = head(hidden_states[last_phoneme_layer + 1])     # phonemes read from the last windowed layer
```

The mask adds minus infinity to attention scores outside the band, so those weights become zero after the softmax. Only the layers up to the phoneme tap are windowed; later layers see the whole sentence, which is what a language decoder needs. The paper says three windowed layers and a head at layer 5, while the code windows four and reads the fourth.

**Configs.** The [released model](https://huggingface.co/qvac/BrainWhisperer) (Apache 2.0 weights) uses a Whisper tiny.en decoder, encoder width 384, 6 layers, 6 heads, day rank 16, LoRA rank 8, batch 64, 200 epochs, learning rate 1e-3 decayed to 1e-5. It has 59.95 million parameters, 30.39 million trained.

**Ablations.** The best ones are not in the arXiv version but in the authors' replies on [OpenReview](https://openreview.net/forum?id=93U7FTmrsL) (the work was accepted as a NeurIPS 2026 poster). On the '25 participant's data:

| Decoder variant | Phoneme error | Word error |
| --- | --- | --- |
| Pretrained Whisper decoder, LoRA-tuned (theirs) | 8.2% | 10.4% |
| Pretrained, frozen | 10.2% | 16.7% |
| Pretrained, fully fine-tuned | 8.4% | 23.3% |
| Same size, from scratch | 8.6% | 31.6% |
| T5-small | 9.0% | 34.2% |
| GPT-2 (frozen, LoRA or full) | 8.6 to 8.8% | 57.8 to 59.2% |

![Paired bars for four Whisper decoder variants: phoneme error stays between 8 and 10 percent while word error ranges from 10.4 to 31.6 percent](/imgs/blogs/kaggle-brain-to-text-25-solutions-20.webp)

The striking part is that phoneme error hardly moves while word error triples. The encoder hears about equally well in every row; what differs is the model that turns hidden states into words. A **speech** decoder with pretrained weights, lightly adapted, wins; full fine-tuning on roughly ten thousand sentences destroys what it knew, and a text-only GPT-2 cannot use speech-like states at all. BIT found the same direction with audio LLMs. The authors also report that initialising the encoder from pretrained Whisper did **not** help (14.1% and 10.5% WER for tiny and base against 10.4% from scratch), so the transfer lives in the decoder.

Pooling datasets helps the direct output: in the paper's table the single-dataset model scores 9.8% on its test split and the three-dataset one 8.9%, while the 5-gram path stays at 5.4%. The [model card](https://huggingface.co/qvac/BrainWhisperer) for the six-dataset version reports 8 seeds at 9.1 ± 0.4% private and 8.9 ± 0.4% public, and the published checkpoint (seed 6) at 8.6% and 8.4%, so quoting one seed flatters by about half a point. A test on later sessions is sobering: on '25 data, WER goes from 10.8% on seen sessions to 44.3% on sessions 2 to 3 months ahead.

**What the numbers do not say.** The paper's competition columns list its single 5-gram model at 5.2% to 5.9% WER, against a submission at 1.867%. The difference is the undescribed "extension". A sponsored article by Tether mentions an ensemble of five models per dataset type and a 1.78% WER; that figure matches no leaderboard entry, so we do not rely on it.

**Assessment.** For real use this is the most interesting work near the top: the direct path needs under 2 GB of GPU memory and about 50 ms, against about 300 GB of RAM and 750 ms for the 5-gram path (paper), and the authors report a laptop run at about 365 ms per trial. For the leaderboard, the cascade still wins by a wide margin. The Whisper prior is transferable to anyone with a small signal dataset and a pretrained decoder in a neighbouring modality; the exact day-layer ranks are tuned to this data. The rank itself came from parts nobody outside can inspect.

### 6th meandhow, 8th first-token-45, 9th sean sfn, 10th Kord (no writeup)

Only the campaign shapes are public. One public fact about Kord: Sergey Stavisky, co-director of the host lab, [posted on August 23, 2025](https://x.com/SergeyStavisky/status/1959114313714868345) that a submission from "team Kord" had just outperformed the NEJM benchmark decoder, six weeks into the competition. meandhow stopped submitting on December 22, nine days early, with 35 submissions and a small drop (2.181% to 2.244%). first-token-45 and sean sfn made three submissions each, both last on November 14, and rose on the private board. Kord made 211 submissions, the most in the top 10, and fell from public 8th to private 10th (2.575% to 3.609%); a Kord member asked whether winning methods would be shared, and the host answered "Maybe!". Many submissions plus a large public-to-private drop is the classic signature of tuning to the public board, but no team said so.

### 7th: DataMogger (SoftWindow Bi-Mamba + GRU + KenLM, private 2.997%)

DataMogger's [writeup](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) is the only top-10 Kaggle writeup, with a [GitHub repository](https://github.com/greentree327/brain-to-text-mamba-decoder) holding the submission notebook. Everything ran on a single A100 in Google Colab, and the stated problem was "severe overfitting" under "strict compute limits", so they wanted "a model light on RAM but heavy on regularization".

![7th place DataMogger: two models make mistakes at different word positions and averaging their logits fixes both; the custom 4-gram KenLM fits in 19 GB while the baseline 3-gram needs about 60 GB and 5-gram about 300 GB](/imgs/blogs/kaggle-brain-to-text-25-solutions-13.webp)

**The real size of it.** The writeup names two encoders; the [notebook](https://github.com/greentree327/brain-to-text-mamba-decoder) shows **14 models**: 10 Bi-Mamba checkpoints that differ only in random seeds, and 4 GRUs of the baseline family with patch size and stride 14/4 (two seeds), 34/4 and 22/4. Each Mamba model takes 513 inputs (the 512 features plus a normalised days-since-implant number), a per-day 512 by 512 matrix, patches of 14 bins at stride 4, two linear layers to width 768, and 5 Bi-Mamba2 blocks: 82 million parameters, of which 11.8 million are day-specific. The "soft window" is one line at construction, adding 1.0 to the bias of Mamba's step-size parameter in both directions, not an attention window. Training used 120,000 batches of 64, cosine learning rate 5e-3 to 1e-4, weight decay 0.005, drift-loss weight 0.01, about 7.3 hours per Mamba run.

The published training logs give the closest thing to an ablation. Validation **phoneme** error (1,426 sentences; no validation WER is logged):

| Model | Best validation PER |
| --- | --- |
| Bi-Mamba, 10 seeds | 8.28% to 8.62% (mean 8.43%) |
| GRU baseline, 2 seeds | 8.98%, 9.07% |
| GRU, patch 34 stride 4 | 9.35% |
| GRU, patch 22, dropout 0.25 | 9.15% |

Mamba beats the GRU by about half a point of phoneme error, and the seed spread (0.34 points) is more than half that gap. Code comments also record test WERs without naming the split: one GRU 4.45%, and three-model or single-model Mamba groups from 2.61% to 2.82%. If so, averaging several models and adding the language side took the error from about 4.5% to 3% or lower, but these are not controlled ablations.

**Two encoders that fail differently** (left panel, error positions illustrative). A **SoftWindow Bi-Mamba** paired with a **GRU**. Mamba is a state-space model (SSM): like an RNN it carries a compressed memory along the sequence, but it scans long sequences fast and decides, input by input, how much to remember. "Bi" means a forward and a backward copy, legal because decoding is offline. Theirs has "3-layer input compression with heavy dropout" and a "Soft Sliding Window" that biases the SSM "to prioritize short-term memory"; our gloss is that a phoneme is a short event, so a fast-fading memory fits. The GRU uses orthogonal initialisation (README). The team found Mamba "captured long-range semantic context while GRU stabilized short-range acoustic modeling" and that "their error patterns were highly uncorrelated". When two models err in different places, averaging their logits lets each correct the other; they averaged **within** each family, then combined families downstream.

**Handling drift.** Day-specific linear transforms plus the **Temporal Consistency Loss**, "minimizing the difference between adjacent day matrices". With 45 sessions, 45 separate 512 by 512 matrices are many parameters for little data; the loss says neighbouring days need similar corrections.

**A language model that fits** (right panel). The 5-gram's 300 GB was impossible on Colab, so they "compiled a custom flashlight decoder with `kTrieMaxLabel=14`" and fit "a robust 4-gram model into just 19GB RAM" (the README says 14 GB, trained on "Wiki + Switchboard + News"; which figure describes the final submission is not stated). `kTrieMaxLabel` is a compile-time constant of flashlight's lexicon trie (a tree of phoneme prefixes) that caps how many words can share one node, and phoneme spellings have many homophones; that is our reading, since the writeup does not explain it. The saving itself comes from the smaller 4-gram.

**Inference, end to end.** First, all models are fine-tuned for 5 epochs on the **labelled validation set** (learning rate 1.5e-5). Then each test sentence goes through the flow below.

![DataMogger inference flow: ten Mamba checkpoints in four averaged groups, a language-model gate, Mistral rescoring and GRU models for coherent sentences, a vote for random ones, and periodic test-time adaptation](/imgs/blogs/kaggle-brain-to-text-25-solutions-17.webp)

Each Mamba group's averaged logits go through a beam search (beam 1,500, 50 candidates, LM weight 4). If any candidate clears the gate, Mistral-7B rescores (decoder score minus 7.5 times the mean negative log-likelihood) and the 4 GRUs, at temperature 1.2, join. Disagreements are settled by Mistral-7B-Instruct choosing from a numbered list, or by vote count for random-word sentences. Confident transcripts (score at least -2.5) become phoneme pseudo-labels, and every 32 of them all 14 models train 3 more epochs, carrying the adaptation from session to session. The whole test set took about 8 hours 17 minutes, 20 to 27 seconds per sentence.

**The LISA gate.** Their inference router, "LLM-Integrated Scoring Aggregation", is the most transferable idea in the writeup.

![The LISA gate: a histogram of normalised n-gram scores with a big hump of coherent sentences on the right and a small hump of random-word sentences on the left; sentences at or above -3.76 go to Mistral-7B rescoring, those below keep the n-gram output](/imgs/blogs/kaggle-brain-to-text-25-solutions-14.webp)

Each sentence gets a normalised n-gram score: how plausible the decode looks to the LM. At or above **-3.76** it goes to Mistral-7B for rescoring; below, it "bypassed the LLM to avoid hallucinations on random sequences" (distribution in the histogram illustrative; threshold theirs). It answers the random-word corpus directly, and it is the "automatic corpus detection" the rules allowed. The notebook also checks the gate against the corpus labels of the copy-task sheet (used for analysis, not for routing):

![Dot grid of gate outcomes on the test sentences: almost all coherent sentences sent to the LLM, one wrongly held back, 36 of 40 random-word sentences held back and 4 leaked through](/imgs/blogs/kaggle-brain-to-text-25-solutions-18.webp)

Coherent sentences: 1,409 of 1,410 routed correctly (the miss was "they're excellent", at -3.94, a short sentence the n-gram finds odd). Random-word sentences: 36 of 40 caught; four passed, such as "mexican began cutting weight at china" at -3.29. Random word lists with common bigrams look like language. The threshold was picked by looking at test behaviour, so these figures are not held out.

In pseudocode, after the unlicensed notebook:

```console
s = max over beam candidates of ( kenlm_logprob(sentence) / n_words )
if s >= -3.76:  champion = argmax( decoder_score - 7.5 * mistral_mean_nll )
else:           champion = argmax( decoder_score )
```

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

Dividing by the word count is what "normalised" buys: otherwise every long sentence looks implausible because it multiplies more probabilities. The writeup does not say how -3.76 was chosen; the notebook's settings grid holds that single point.

**Test-time adaptation.** The third LISA step is "Batched Test-Time Adaptation on high-confidence predictions": briefly updating the models on confidently decoded test sentences so they follow the test sessions' drift, with the numbers given above. It is an offline trick: a live decoder could adapt only on the past.

**Code against writeup.** The public repository (no licence file) holds inference, fine-tuning and adaptation, not training. The writeup's "19GB RAM" matches the 19.1 GB language-model file; the README says 14 GB. In the notebook the drift loss appears only in the Mamba validation fine-tune, and an indentation slip appears to let only the last of the four GRUs nominate a candidate, although all four still vote.

**What it bought, and what it lost.** No ablations or validation WER are reported; the writeup says the pipeline decoded "both coherent speech and random patterns with high fidelity". The private 2.997% is about 2.3 times better than the 7.00% baseline, so it works. But it is the largest fall in the top 10, and the likely suspects are the parts with free parameters tuned on limited data (a hand-set threshold, test-time adaptation, submission choice by public score). The team does not explain the drop. The fine-tune on validation labels also means no clean validation score remained to choose submissions with. With no 2nd-place method to contrast, **BIT versus DataMogger** is the instructive pair: one bought robustness with pretraining and 29 seeds and moved 0.02 points between boards; the other bought efficiency with model diversity and a gate and moved 1.36.

**Assessment.** The gate is worth copying wherever some inputs are not natural language, and it costs almost nothing; learn its threshold on held-out labelled data. The soft window and the trie fix are competition engineering with no measured effect. Test-time adaptation on pseudo-labels can amplify early mistakes and has no ablation here. Compared with BIT's one architecture times 29, this is two architectures, more routing and weaker single members.

## 9. Every other writeup: rank 356, Skala Hamasaed Fatah

The last writeup is [the only public solution outside the top 20](https://www.kaggle.com/competitions/brain-to-text-25/writeups/transformer-based-decoding-with-1d-upsampling), and it shows what happens when one stage of the cascade is missing.

**What it did.** Z-score normalisation (each feature minus its mean, over its standard deviation), a **4-layer Transformer encoder with 8-head attention**, a **ConvTranspose1d** layer that upsamples the sequence in time, **CTC on characters**, and AdamW. The [notebook is public](https://www.kaggle.com/code/skalahamasaedfatah/brain-to-text-skala).

**Why the upsampling.** CTC needs at least as many output frames as label symbols, plus a blank between repeats. Characters are longer than phonemes ("hello there" is 7 phonemes plus a boundary, but 11 characters), so a downsampled sequence can be too short to align; a transposed convolution stretches it back. In the writeup's words, this "ensured that the output sequence length was optimal for CTC Loss decoding".

**What it scored.** Private 0.99984, public 1.00000: effectively every word wrong. The writeup's "score of 0.9" does not match the leaderboard. No language model is mentioned, and character CTC trained on one person's neural data with no lexicon or LM has nothing to stop it inventing non-words. It is the cleanest negative result in the competition: **the language side is not optional**.

**Assessment.** As a diagnostic it is useful: it isolates what a character CTC head with no lexicon or language model achieves here, although one failed run cannot separate that from a training bug.

**A public ablation study after the deadline.** [Clement-Wright/BTT-25-CW](https://github.com/Clement-Wright/BTT-25-CW) is not a leaderboard entry that we know of, and its numbers come from its own validation splits, so do not compare them with the table above. It is still informative: it reports that the flashlight decoder's default limit of 6 labels per trie node made 208 dictionary words unreachable (the same limit DataMogger raised to 14), and that removing spike-band power raises its WER from 12.80% to 43.01%, far larger than the gap between BIT's feature sets would suggest.

One more non-entry used the benchmark: Zamora Vera and Gonzalez-Lopez (arXiv 2607.26751, read via a summary) found a phoneme GRU at 21.19% WER and Mamba hybrids "unable to surpass the recurrent baseline". It does not count as a writeup.

## 10. The technique matrix

![Technique matrix: rows of techniques, columns for the host baseline, BIT, DataMogger, Skala and the eight top-10 teams with no public method; n-gram LM, LLM rescoring, day or session layers and ensembles are each 2 of 3 among entrants with a public method](/imgs/blogs/kaggle-brain-to-text-25-solutions-15.webp)

The denominator is the three entrants with a public method (BIT, DataMogger, Skala), with the host baseline as reference and the eight undocumented top-10 teams as unknown. Recounted from the cells: n-gram LM, LLM rescoring or merging, day or session layers, ensembles and transformer encoders are 2 of 3 each; pretraining, GRU, Mamba, character CTC, confidence gate and test-time adaptation 1 of 3 each. The figure counts phoneme CTC as 1 of 3 stated plus one unknown, because DataMogger's writeup never names its output units; its notebook settles it (a 41-class head, the baseline's phoneme set), so the count is really 2 of 3, with augmentation and ensemble size now known too. The one entrant missing every language-side cell is the one at 99.98%. The figure was drawn around complete method descriptions, so it leaves Tether's partly documented entry blank; the table below adds what the base model tells us.

### Per-writeup technique table

| Writeup | Front end | Backbone | Head / labels | Augment | Language side | Ensemble | Inference extras | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (host) | 512 features, Gaussian smoothing, day-specific 512x512 layers, 14-bin patches, stride 4 | 5-layer GRU, 768 units, dropout 0.4 | linear, CTC over 41 classes (phonemes) | white noise 1.0, offset 0.2, random cut 3 | n-gram (1/3/5-gram) + OPT-6.7B, n-best 100 | not used in baseline (benchmark ensemble row exists) | none | 6.70% public, 7.00% private |
| 3rd BIT | 20 ms bins in multi-bin time patches, subject-specific read-in | transformer, masked pretraining on 367 h | linear, CTC over phonemes | masking in pretraining; time masking removed at fine-tune | 5-gram + OPT; fine-tuned GPT-4 merger | 29 seeds | none stated | 1.757% public, 1.773% private |
| 7th DataMogger | day-specific linear transforms + Temporal Consistency Loss | SoftWindow Bi-Mamba (Mamba2) + GRU | linear, CTC over 41 classes | white noise 1.0, offset 0.2, random cut 3 | custom 4-gram KenLM (19 GB), Mistral-7B rescoring | 10 Mamba + 4 GRU, logits averaged within groups | LISA gate at -3.76, batched TTA | 1.636% public, 2.997% private |
| 356th Skala | Z-score normalisation | 4-layer, 8-head transformer + ConvTranspose1d upsampling | CTC over characters | not stated | none stated | none stated | none stated | 100.000% public, 99.984% private |
| 4th, 5th Tether (base model only) | monthly plus low-rank daily layers, sinusoidal session and time codes | 6-layer windowed Whisper encoder | phoneme CTC and Whisper decoder | noise, offset, cut, time masks | WFST 5-gram or direct decoder text | submission's not stated | not stated | 1.867% / 1.930% private |

## 11. What did not work

Few writeups report failures, so every item has an owner.

- **End-to-end decoding through an LLM** (BIT): 7.76% versus 1.76% for the cascade on the '25 public board.
- **Fully fine-tuning a pretrained decoder** (BrainWhisperer): 23.3% WER against 10.4% with LoRA; a from-scratch decoder 31.6%, GPT-2 about 58%.
- **Pretrained Whisper weights in the encoder** (BrainWhisperer): no better than from scratch.
- **Supervised pretraining across subjects** (BIT): significantly worse than single-subject, no numbers given.
- **Training to zero loss** (DataMogger): fixed with heavy dropout, the consistency loss and an ensemble.
- **The full-size 5-gram** (DataMogger): about 300 GB of RAM; replaced by a 4-gram in 19 GB.
- **Running the LLM on every sentence** (DataMogger): hallucinations on random-word sequences, gated off below -3.76.
- **Time masking during fine-tuning** (BIT): removed after pretraining; no number given.
- **Character CTC with no language model** (Skala): 99.98% private WER.
- **SSMs and transformers as drop-in replacements** ('24 lessons paper; Zamora Vera and Gonzalez-Lopez): neither beat the RNN in '24; in '25 the documented transformer needed 367 hours of pretraining and the documented Mamba was paired with a GRU.

## 12. Lessons that transfer

1. **The ASR stack transplants almost whole.** Phoneme targets, CTC, a lexicon, an n-gram LM and LLM rescoring all came from speech recognition, and every documented top entry kept that shape. If you know the [ASR training playbook](/blog/machine-learning/speech-to-text/training-asr-models), you know most of a brain decoder.
2. **Put the bottleneck where the data is.** 10,948 sentences can teach 39 phonemes but not English; the language side does the rest. BIT's cascade beat its end-to-end model 4.4 times over.
3. **Borrow a prior from the nearest rich modality.** Audio-pretrained models beat text-only ones in both BIT's and Tether's tests.
4. **Ensembles plus an LLM merger are the dominant documented move:** '24's winner (10 RNNs plus GPT-3.5) and BIT's '25 entry (29 seeds plus GPT-4).
5. **Gate your priors.** When some inputs are not what people say, measure how plausible the decode looks and keep the LLM away from what it cannot judge (DataMogger).
6. **Model drift explicitly**, and regularise the per-day layers: a consistency penalty (DataMogger) or a read-in on a pretrained model (BIT).
7. **With 483 public sentences, the public board is a noisy ruler.** BIT moved 0.02 points, DataMogger 1.36.

### If you enter a competition like this

- Reproduce the host baseline and match its validation WER before changing anything.
- Normalise text exactly as the metric does: lowercase, no punctuation, apostrophes kept.
- Predict phonemes, not words, unless you have far more data.
- Budget RAM for the n-gram model before GPU for the encoder.
- Train several seeds from day one.
- Add LLM rescoring, test it on your oddest validation sentences, and gate it if it hallucinates.
- Choose final submissions on validation WER you trust, not public WER.
- Write the method up. Here, the teams who did are the only ones anyone can learn from.


## References

Ranks and scores come from the Kaggle leaderboard; method claims come from the teams' own publications, linked below.

**Competition**

- [Brain-to-text '25 overview](https://www.kaggle.com/competitions/brain-to-text-25)
- [Leaderboard](https://www.kaggle.com/competitions/brain-to-text-25/leaderboard)
- [Official winners announcement](https://www.linkedin.com/posts/nicholas-card_im-excited-to-announce-the-official-winners-share-7437261193381277696-0_-D)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Infera-Neuro | none | none | [team site](https://infera-neuro.com/) |
| 2nd | EPFL-INL | none | none | none |
| 3rd | BIT | none | [repo](https://github.com/yzhang511/bit) | [paper](https://arxiv.org/abs/2511.21740) |
| 4th | Tether Evo Engineers | [press release](https://tether.io/news/tether-evo-scores-top-5-in-global-ai-benchmark-for-brain-to-text-ai-challenge/) | [repo](https://github.com/tetherto/evo-brainwhisperer) | [paper](https://arxiv.org/abs/2603.13321) |
| 5th | Tether Evo | same press release | same repo | same paper |
| 7th | DataMogger | [discussion](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) | [repo](https://github.com/greentree327/brain-to-text-mamba-decoder) | none |
| 356th | Skala Hamasaed Fatah | [discussion](https://www.kaggle.com/competitions/brain-to-text-25/writeups/transformer-based-decoding-with-1d-upsampling) | [notebook](https://www.kaggle.com/code/skalahamasaedfatah/brain-to-text-skala) | none |

**Code and earlier work**

- [Host baseline: Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
- [IEEE Spectrum, Elissa Welle, 2025-08-16](https://spectrum.ieee.org/speech-bci-machine-learning-competition)
- [OPT 6.7B on Hugging Face](https://huggingface.co/facebook/opt-6.7b)
- [BIT masking code](https://github.com/yzhang511/bit/blob/f107ae9/models/ndt.py#L258-L277)
- [BIT contrastive loss code](https://github.com/yzhang511/bit/blob/f107ae9/models/bci.py#L68-L78)
- [QVAC article on BrainWhisperer](https://qvac.tether.io/blog/brainwhisperer-brain-to-text)
- [BrainWhisperer encoder code](https://github.com/tetherto/evo-brainwhisperer/blob/main/brainwhisperer/models/encoder.py)
- [BrainWhisperer model card](https://huggingface.co/qvac/BrainWhisperer)
- [BrainWhisperer OpenReview discussion](https://openreview.net/forum?id=93U7FTmrsL)
- [Sergey Stavisky on team Kord](https://x.com/SergeyStavisky/status/1959114313714868345)
- [BTT-25-CW ablation repository](https://github.com/Clement-Wright/BTT-25-CW)
- [Dataset on Dryad](https://doi.org/10.5061/dryad.dncjsxm85)
- [Brain-to-Text '24 on EvalAI](https://eval.ai/web/challenges/challenge-page/2099)

**Papers**

- [Card et al., An Accurate and Rapidly Calibrating Speech Neuroprosthesis, NEJM 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132)
- [Willett et al., Brain-to-Text Benchmark '24: Lessons Learned, arXiv 2412.17227](https://arxiv.org/abs/2412.17227)
- [Zamora Vera and Gonzalez-Lopez, Phoneme- vs. Character-Level Targets and Selective State-Space Models for Intracortical Brain-to-Text, arXiv 2607.26751](https://arxiv.org/abs/2607.26751)

**Related posts on this blog**

- [Kaggle Bengali.AI Speech Recognition: why cleaning the labels beat every model choice](/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions)
- [How Kaggle audio competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-audio-competitions-how-they-work)
- [Representing sound: waveforms, spectrograms and perception](/blog/machine-learning/audio-generation/representing-sound-waveforms-spectrograms-and-perception)
- [CTC vs RNN-T vs attention: ASR alignment](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment)
- [Training ASR models](/blog/machine-learning/speech-to-text/training-asr-models)
- [BirdCLEF: five years of winning recipes](/blog/machine-learning/learn-from-kaggle/birdclef-five-years-of-winning-recipes)
- [BirdCLEF 2023](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2023-solutions)
- [BirdCLEF 2024](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2024-solutions)
- [BirdCLEF+ 2025](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2025-solutions)
- [BirdCLEF+ 2026](/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions)
- [Kaggle TensorFlow Speech Recognition Challenge: the words that were not on the list](/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions)
- [Kaggle Text Normalization 2017: how the English and Russian winners taught a speech engine to read](/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions)
