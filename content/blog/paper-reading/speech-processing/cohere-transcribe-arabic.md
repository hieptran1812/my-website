---
title: "Cohere Transcribe Arabic: A 2B ASR Model Tuned for Dialects and Code-Switching"
date: "2026-12-30"
description: "How Cohere's Arabic speech-to-text model works, from the Conformer encoder to packed vLLM serving, plus a check of its benchmark table against the source leaderboard."
tags: ["paper-reading", "cohere-transcribe", "speech-recognition", "asr", "arabic", "code-switching", "conformer", "vllm"]
category: "paper-reading"
subcategory: "Speech Processing"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Meet Cohere Transcribe Arabic"
  authors: "Shaun Cassini, Sebastian Vincent, Xiaolu Lu et al. (Cohere)"
  venue: "Hugging Face community release post, July 2026"
  url: "https://huggingface.co/blog/CohereLabs/cohere-transcribe-arabic-07-2026-release"
---

> [!tldr]
> - **What it is.** An Apache 2.0, roughly 2B-parameter speech-to-text model for Arabic and Arabic-English speech, fine-tuned from Cohere Transcribe: a large Conformer encoder and a small autoregressive decoder.
> - **Headline claim.** Average word error rate (WER) of 25.87 on the Open Universal Arabic ASR Leaderboard at release, against 28.32 for OmniASR-LLM-7B and 36.86 for Whisper large-v3, at a reported 525 times real time.
> - **Most surprising result.** On one of the six public test sets it is more than twice as bad as its own base model (19.60 against 8.66).
> - **A catch worth knowing.** Two cells in the announcement's results table do not match the leaderboard it cites. The averages are right, the cells are not.
> - **Where it fails.** No timestamps, no diarization, it hallucinates on background noise, and it needs you to declare the language up front.

This post fills the announcement's architectural gaps from the open `transformers` code and the [March 2026 base-model release](https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release), then recomputes the numbers. There is no technical report; my own inferences are labelled.

## Why Arabic is a hard target

Arabic behaves less like one language than a family. Modern Standard Arabic (MSA) is the written and broadcast register, while daily speech happens in Egyptian, Gulf, Levantine, Maghrebi and other dialects. Business speech adds **code-switching**, where English terms drop into an Arabic sentence. A recognizer can "correct" a dialect word into MSA, which reads well and is wrong, or write an English product name in Arabic script.

The yardstick is word error rate. Align the model's output with a human reference, then count:

$$
\text{WER} = \frac{S + D + I}{N}
$$

Here $S$ is the number of substituted words, $D$ deleted words, $I$ inserted words and $N$ the number of words in the reference. Take a ten-word reference. If the model swaps two words, drops one and invents none, the WER is $(2 + 1 + 0)/10 = 30\%$. Since $I$ counts against you, WER can exceed 100%.

Before scoring, Cohere normalizes both sides: it removes diacritics, collapses hamza and alef variants, folds alif maqsura into ya, unifies Persian and Urdu letters and Eastern Arabic numerals, and cleans punctuation. That is sensible, since annotators spell the same spoken word differently. It also means the WER says nothing about raw spelling quality.

## The architecture: spend the parameters on listening

### The problem it solves

Speech models pay two very different costs. The **encoder** runs once per clip, in parallel over all time steps. The **decoder** runs once per output token, one after another. So decoder parameters cost far more at inference time.

The base release says more than 90% of parameters sit in the encoder, unlike models that bolt audio onto a pretrained text LLM, which are cheaper to train and costlier to serve.

### The mechanism, one tensor at a time

The defaults in the `transformers` implementation (`CohereAsrConfig` and its feature extractor) make the pipeline concrete:

1. Audio arrives at 16 kHz and gets a pre-emphasis filter with coefficient 0.97, which boosts high frequencies.
2. It becomes a log-mel spectrogram with 128 frequency bins and a 160-sample hop, so one column every 10 ms.
3. A convolutional front end subsamples time by 8. From here on, one frame covers 80 ms.
4. A 48-layer Conformer encoder, width 1280 with 8 attention heads, processes all frames. The release calls it FastConformer.
5. A linear layer projects 1280 down to 1024.
6. An 8-layer Transformer decoder, width 1024, writes tokens from a 16,384-entry byte-fallback BPE vocabulary, looking back at the encoder through cross-attention.

![One 35 second clip shrinking from 560,000 samples to 3,500 mel frames to 438 encoder frames, then a large encoder block and a small decoder block](/imgs/blogs/cohere-transcribe-arabic-1.webp)

Worked through for a 35 second clip: $35 \times 16{,}000 = 560{,}000$ samples, then $560{,}000 / 160 = 3{,}500$ mel frames, then about $3{,}500 / 8 \approx 438$ encoder frames. A decoder step never looks at raw audio, only at those 438 vectors.

A **Conformer** layer is a Transformer layer with a convolution inside it. Attention relates distant parts of the utterance, and the convolution picks up short local patterns such as a consonant transition. Following the [FastConformer paper](https://arxiv.org/abs/2305.05084), each layer is a sandwich:

$$
\begin{aligned}
x_1 &= x + \tfrac{1}{2}\,\text{FFN}(x), & x_2 &= x_1 + \text{MHSA}(x_1), \\
x_3 &= x_2 + \text{Conv}(x_2), & y &= \text{LayerNorm}\big(x_3 + \tfrac{1}{2}\,\text{FFN}(x_3)\big)
\end{aligned}
$$

where $x \in \mathbb{R}^{T \times 1280}$ is the sequence of $T$ frames, MHSA is multi-head self-attention, FFN a feed-forward block and Conv a gated, depthwise convolution module with kernel size 9. The "Fast" part is mostly the 8x subsampling: attention cost grows with $T^2$, so halving the frame count compared with a 4x front end cuts that term by about four.

The decoder is conventional. For each new token it attends to the tokens so far, then to the encoder output:

$$
\text{CrossAttn}(q, H) = \text{softmax}\!\left(\frac{q\,(H W_K)^\top}{\sqrt{d_h}}\right) H W_V
$$

with $q$ the decoder query, $H \in \mathbb{R}^{T \times 1024}$ the projected encoder frames, $W_K, W_V$ learned projections and $d_h = 128$ the per-head width. $H W_K$ and $H W_V$ do not change between tokens, so the implementation computes them once and caches them.

### Checking the "2B" and "90%" claims

My own back-of-envelope count from those config values, ignoring small terms:

| Component | Approximate parameters |
| --- | --- |
| One encoder layer (two FFNs, attention with relative positions, convolution) | 39M |
| Encoder, 48 layers plus front-end projection | 1.89B |
| Decoder, 8 layers at about 16.8M each, plus embeddings and output head | 0.17B |
| Total | 2.06B |

The encoder comes out at about 92% of the model, which agrees with both published claims. It is an estimate from the library defaults: the Arabic checkpoint is gated, and I did not load its weights.

### How you steer it

The decoder is primed with control tokens. The processor builds, in order: start of context, start of transcript, an emotion slot set to undefined, the language tag twice, a punctuation on/off switch, then "no inverse text normalization", "no timestamps" and "no diarization". So the language is an input, never a guess the model makes for you.

## Training data: the whole difference from the base model

The architecture is unchanged from the March model. The Hugging Face metadata marks the Arabic checkpoint as a fine-tune of `cohere-transcribe-03-2026`, so the gains come from data. The release names three axes:

- **Dialect balance.** Arabic samples are resampled across dialect groups so that no single variety dominates.
- **Real code-switching.** Bilingual speech where Arabic and English mix naturally, plus Arabic-accented and native English.
- **Acoustic variety.** Different devices, rooms and noise, topped up with text-to-speech audio for underrepresented conditions.

Resampling raises the sampling probability $q_g$ of a rare dialect $g$ above its share of raw hours:

$$
\mathcal{L}(\theta) = \sum_{g} q_g \, \mathbb{E}_{(a, y) \sim \mathcal{D}_g}\big[-\log p_\theta(y \mid a)\big]
$$

where $a$ is audio, $y$ its transcript, $\mathcal{D}_g$ the data for dialect $g$ and $\theta$ the weights. Moving Maghrebi from 5% of hours to 20% of samples gives its mistakes four times the pull, at the price of repeating those hours and risking overfitting.

What the post does **not** give: hours of audio, the dialect proportions, the share of synthetic data, the learning rate schedule, or which layers were updated. The base model was trained on 0.5 million hours across 14 languages, but no equivalent figure exists for the fine-tune.

## Results, and what the table gets wrong

The public benchmark runs zero-shot on six test sets covering MSA and several dialect groups. Here is the announcement's table, with the two cells I could not reconcile marked:

| Model | Average | SADA | Common Voice | MASC clean | MASC noisy | MGB-2 | Casablanca |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohere Transcribe Arabic | 25.87 | 37.47 | 5.82 | 15.54 (leaderboard: **19.60**) | 27.07 | 15.54 | 49.71 |
| OmniASR-LLM-7B | 28.32 | 41.61 | 9.75 (leaderboard: **8.75**) | 19.69 | 29.29 | 14.13 | 56.46 |
| Cohere Transcribe (base) | 30.67 | 60.11 | 8.17 | 8.66 | 19.01 | 25.33 | 62.71 |
| Whisper large-v3 | 36.86 | 55.96 | 17.83 | 24.66 | 34.63 | 16.26 | 71.81 |

You can find this with a calculator. The headline average is the plain mean of six sets:

$$
\frac{37.47 + 5.82 + 15.54 + 27.07 + 15.54 + 49.71}{6} = 25.19 \neq 25.87
$$

The gap comes to exactly what a wrong MASC clean cell would produce. The leaderboard stores its results in the app's source file, with git history, and the version committed on July 7 lists 19.60 for that cell. The printed 15.54 is the MGB-2 value repeated. With 19.60 the mean is 25.87. The OmniASR Common Voice cell has the same problem in the other direction: only 8.75 reproduces its 28.32 average.

The text also says the model ranks first on four of the six sets. In the July 7 leaderboard data, which holds 34 models, it ranks first on three.

![Six test sets with paired bars: the Arabic model wins on SADA, Common Voice and Casablanca and loses on MASC clean, MASC noisy and MGB-2](/imgs/blogs/cohere-transcribe-arabic-2.webp)

By test set, it is second on both MASC sets (behind its base model) and fifth on MGB-2 (where Qwen3-Omni-30B leads at 13.09).

None of this overturns the headline. First place on the average is correct, and the 2.45 point lead over OmniASR is correct. But the shape is different from "better across the board". The fine-tune bought 22.6 points on SADA (60.11 to 37.47), 13 on Casablanca and about 10 on MGB-2, and paid 10.9 points on MASC clean and 8 on MASC noisy. If your audio resembles MASC, test the base model too. Why MASC moves the wrong way is not explained. A shift in transcription style between training and test references would do it, but that is a hypothesis.

One more thing has changed since July. The leaderboard row for this model now reads 24.19, with different values in all six columns, and I found no explanation for the revision. Newer entries also sit above it, including Cohere's own Transcribe 2.0 at 19.96. Treat "best open-source Arabic model" as a statement about July 2026.

### Dialects and code-switching

The second table comes from Cohere's internal grouping of open-source and private benchmarks, so it cannot be reproduced from outside.

| Model | Code-switched AR-EN | Gulf | Najdi | Hijazi | Egyptian | Levantine | North African |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohere Transcribe Arabic | 27.84 | 24.36 | 26.18 | 16.24 | 19.16 | 39.78 | 36.94 |
| OmniASR-LLM-7B | 35.37 | 36.45 | 47.74 | 16.47 | 21.38 | 74.50 | 47.17 |
| Cohere Transcribe | 40.95 | 37.89 | 42.21 | 22.86 | 24.64 | 50.98 | 74.58 |
| Whisper large-v3 | 36.90 | 46.14 | 44.97 | 30.60 | 28.25 | 58.64 | 71.54 |

Here the model does lead every column. Against its base, North African WER halves (74.58 to 36.94) and code-switched WER drops from 40.95 to 27.84. The Hijazi lead over OmniASR is only 0.23 points, which without a test-set size is a tie. And 39.78 on Levantine still means roughly two words in five are wrong.

### Human evaluation

Native speakers scored transcripts from 1 to 5 on overall quality, faithfulness to the dialect and handling of code-switching.

![Bar chart of human ratings: Cohere Transcribe Arabic scores highest on quality, dialect faithfulness and code-switching, ahead of Whisper large-v3 and the base model](/imgs/blogs/cohere-transcribe-arabic-fig1.webp)

*Figure from Cohere's release post: mean human ratings on a 1 to 5 scale.*

Dialect faithfulness reaches 4.53. Overall quality is 3.49 and code-switching 3.35: clearly ahead of the alternatives, and well short of solved. Note also that the base model rates below Whisper on all three scales despite a much better average WER. The two measurements capture different things, or sample different audio.

![Head-to-head win rates: about 96 percent preference for Arabic speech, 72 percent against the base model and 53 percent against Whisper on Arabic-accented English](/imgs/blogs/cohere-transcribe-arabic-fig2.webp)

*Figure from Cohere's release post: pairwise preference win rates.*

On Arabic, raters preferred the new model in 95.8% of comparisons against Whisper and 96.4% against the base. On Arabic-accented English the picture is modest: 72.2% against the base and 52.6% against Whisper. That last number is close to a coin flip, and the post says "broadly comparable". No sample counts or intervals are published for any of these.

## Efficiency: where 525 times real time comes from

**RTFx** is seconds of audio processed per second of compute. At 525, one hour of audio takes $3600 / 525 \approx 6.9$ seconds. The reported figures for Whisper large-v3 (146) and OmniASR-LLM-7B (66) correspond to about 25 and 55 seconds.

![Scatter plot of throughput against word error rate with Cohere Transcribe Arabic in the fast and accurate quadrant](/imgs/blogs/cohere-transcribe-arabic-fig3.webp)

*Figure from Cohere's release post: throughput against WER.*

Read this chart carefully. The post cites the English Open ASR Leaderboard for it, while the horizontal axis carries Arabic WER, so speed and accuracy were measured on different audio.

Two design choices drive the speed. The first is the small decoder. The second is serving: handling audio of uneven lengths without wasting work on padding.

### Padding versus packing

A GPU likes rectangular tensors. Clips are not rectangular. The easy fix is to pad every clip to a common length, and Whisper takes this to the limit with a fixed 30 second window. The waste is the empty part of the rectangle.

For $n$ clips with encoder lengths $\ell_i$, padded to length $L$, the useful share of the work is

$$
\eta = \frac{\sum_{i=1}^{n} \ell_i}{n \cdot L}
$$

Take four clips of 4, 3, 5 and 4 units. Padded to the longest, $\eta = 16/20 = 80\%$. Padded to a fixed 30 units, $\eta = 16/120 \approx 13\%$. **Packing** concatenates the sequences into one row of 16 and keeps the offsets [0, 4, 7, 12, 16] so attention knows where each clip starts and stops, giving $\eta = 100\%$ for the layers that support it.

![Four clips in a padded grid with wasted cells compared with one packed row of the same clips and their offsets](/imgs/blogs/cohere-transcribe-arabic-3.webp)

The base release describes what Cohere and vLLM changed. The convolutional part of the encoder still runs on minimally padded batches, since convolutions want regular layouts. Its outputs are then converted to a packed representation for the FlashAttention-based decoder, with attention metadata and KV-cache management updated to match. The scheduler also executes variable-length encoder requests concurrently instead of padding them to a fixed size. The release reports up to 2x higher throughput from these changes. The work is upstream ([PR](https://github.com/vllm-project/vllm/pull/38120); see [vLLM inference](/blog/machine-learning/inference-frameworks/vllm-inference)).

![Cohere's five step serving flow from variable-length audio through the encoder, packed sequences and the autoregressive decoder to text](/imgs/blogs/cohere-transcribe-arabic-fig4.webp)

*Figure from Cohere's Transcribe release post: the vLLM inference flow.*

### Long audio

Anything longer than the clip limit is cut before the model sees it. In the `transformers` feature extractor the limit is 35 seconds. It searches the last 5 seconds of the window for the quietest 100 ms stretch, cuts there, and repeats. Chunks do not overlap, and their texts are joined with a space.

![A long waveform cut at the quietest point inside the last five seconds of each 35 second window](/imgs/blogs/cohere-transcribe-arabic-4.webp)

The 80 second recording and its cut points in the figure are made up to illustrate the rule. This approach is cheap and usually fine. It has two consequences. A speaker who never pauses gets cut mid-word at the least loud instant. And each chunk is transcribed independently, so a name spelled one way in chunk one may be spelled differently in chunk two. A parameter called `overlap_chunk_second` sounds like overlap but sets the width of the search window.

## Critique

**What is strong.** The weights are Apache 2.0 (behind a login gate), the main benchmark is public and third-party, the normalizer is described, and the limitations section is frank.

**What is weak.**

- The results table has two transcription errors, and the "four of six" claim does not hold against the leaderboard data.
- The regression on MASC against the base model is visible in the table but never discussed, under a sentence that says the gains are broad-based.
- The dialect and code-switching table is internal, with no test-set sizes, no source mix and no intervals.
- The throughput chart pairs two different benchmarks.
- There is no ablation. We cannot tell how much came from dialect resampling, from code-switched data or from the TTS augmentation.

**What the model cannot do.** It emits no timestamps or speaker labels. It will happily transcribe noise, so put voice activity detection (VAD) in front of it. Code-switching is optimised for the tagged language being the main one; switching between whole paragraphs needs your own routing.

**What would change my mind** about the MASC regression mattering: fresh private dialect audio, scored with a published normalizer and confidence intervals, showing the fine-tune ahead of the base on MSA-heavy speech too.

**Before deploying it**, run this model and the base on an hour of your own audio with the same normalizer, score dialect words and English terms separately, and check raw spelling. If you need word timings, plan a separate alignment step ([why attention decoders do not give them for free](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment)).

## References

- Cohere, [Meet Cohere Transcribe Arabic](https://huggingface.co/blog/CohereLabs/cohere-transcribe-arabic-07-2026-release), July 2026, and the [model page](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026).
- Cohere, [Introducing Cohere-transcribe](https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release), March 2026.
- Hugging Face `transformers`, [`cohere_asr` implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/cohere_asr).
- Wang et al., [Open Universal Arabic ASR Leaderboard](https://arxiv.org/abs/2412.13788) and its [live space](https://huggingface.co/spaces/elmresearchcenter/open_universal_arabic_asr_leaderboard).
- Rekesh et al., [Fast Conformer with Linearly Scalable Attention](https://arxiv.org/abs/2305.05084).
- Also here: [Canary](/blog/machine-learning/speech-to-text/canary-parakeet-fastconformer-asr), [Whisper](/blog/machine-learning/speech-to-text/whisper-under-the-hood), [Zipformer](/blog/paper-reading/speech-processing/zipformer).
