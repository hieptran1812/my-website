---
title: "Inside tinyasr: a 30 MB, int4 speech recognizer written from scratch in Rust"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A code-level walkthrough of dkaraush/tinyasr: int4 kernels, two-pass decoding, TDT beam search, VAD endpointing and constant-memory transcription, with measurements on an Apple M4."
tags: ["speech-recognition", "asr", "quantization", "int4", "rust", "on-device-inference", "zipformer", "rnn-transducer", "simd", "edge-ai"]
category: "machine-learning"
subcategory: "Speech to Text"
author: "Hiep Tran"
featured: true
readTime: 13
---

[tinyasr](https://github.com/dkaraush/tinyasr) is a speech recognition library that ships each model as a 29 to 38 MiB gzip download, covers 75 languages and script variants, and has no dependencies at all. No ONNX Runtime, no BLAS, no tokenizer crate: the `[dependencies]` section of its `Cargo.toml` is empty. The same Rust code runs on phones, desktops and in the browser through WebAssembly.

That combination is unusual enough to be worth reading line by line. This post walks through the techniques in the source, quotes the code that implements them, and reports what I measured by building it on an Apple M4. The first thing to understand is the shape of a live session, because almost every other decision follows from it.

![Timeline of a live session: a streaming pass emits draft text while a full-context pass rewrites the open sentence](/imgs/blogs/tinyasr-int4-on-device-asr-engine-1.webp)

## What is in the box

The repository is small: about twenty Rust files under `src/`, the model files under `models/`, C headers under `include/` and a web demo. The pieces are these.

| File | Job |
| --- | --- |
| `fbank.rs` | Kaldi-style 80-bin log-mel features |
| `vad.rs`, `onnx.rs` | Silero VAD, with weights read straight out of the ONNX protobuf |
| `model.rs` | Zipformer2 encoder, decoder, joiner, beam search, model loader |
| `zapformer.rs` | A second encoder architecture |
| `kernels.rs` | Matrix kernels: NEON, i8mm, dotprod, AVX2, AVX-512, wasm SIMD |
| `session.rs`, `file.rs` | Live recognition and whole-recording transcription |
| `lid/` | Spoken language identification (`tinylid`) |
| `tinypar.rs` | Paragraph and line-break model |
| `context.rs` | Hotword biasing |

The README talks about Zipformer, but the files say something more interesting. I parsed the headers of all 38 `.tzf.gz` models. Twelve use [Zipformer2](https://arxiv.org/abs/2305.11093), the icefall encoder. The other 26, Vietnamese included, declare an architecture called `zapformer`. It shares the file format, kernels and features, but has its own normalisation, attention position basis and gating.

The same scan shows that 35 files carry a duration head (TDT, explained below), 9 add an LSTM to the decoder, and only 2 (`en-es-it-pt` and `en-ru-uk`) carry an end-of-turn head. Keep that last number in mind when you get to endpointing.

## The model file: parse, do not deserialize

A `.tzf` file is a custom format with a magic (`TZF1` to `TZF7`), integer settings, text settings, tensors and the SentencePiece pieces. The loader is about ninety lines and needs no serialization library.

```rust
let (bits, group, st) = (r.u8()?, r.u32()?, r.u8()?);
// ...
let rows = dims[0];
let row = (n / rows).div_ceil(group).checked_mul(group).ok_or(BAD)?;
let total = rows.checked_mul(row).ok_or(BAD)?;
let raw_len = match bits {
    8 => total,
    4 => total.div_ceil(2),
    _ => return Err("model file: unsupported integer width"),
};
```

Two habits stand out. Every size uses `checked_add` or `checked_mul`, so a truncated or hostile file returns an error instead of crashing a mobile app. And the magic doubles as a compatibility gate: the source comments explain that `TZF5` exists because an older library would silently ignore a new setting and decode wrongly, so it must refuse the file instead.

The language list and its writing rules (full stop, quotes, how words are split) also live in the file. The library hardcodes none of them, which is why a new language can ship as data.

## Int4 weights with one scale per 64

Int4 is where most of the size comes from. In the Vietnamese model, 59.2 million of 64.4 million parameters are 4-bit codes in groups of 64, each group sharing one fp16 scale. Another 3.7 million are int8 and 1.5 million stay f32.

![A group of 64 four-bit weights sharing a single fp16 scale, compared with 8-bit and 32-bit storage](/imgs/blogs/tinyasr-int4-on-device-asr-engine-2.webp)

The arithmetic is short: 64 weights take 32 bytes, plus 2 bytes of scale, which is 4.25 bits per weight. Reading one code back is a shift and a subtraction, because int4 is stored with an offset of 8:

```rust
let b = self.raw[i / 2];
(if i % 2 == 0 { b & 15 } else { b >> 4 }) as i8 - 8
```

The important part is that these codes are never expanded to f32 in the normal path. At load, `Quant::new` repacks them into panels of 8 output rows, laid out in exactly the order the SIMD instruction wants to read them, with two's-complement nibbles instead of offset ones.

### The nibble trick in the kernel

Unpacking int4 usually costs more than it saves. tinyasr avoids that with a neat observation: one 16-byte vector holds two different `k` steps, the low nibbles one step and the high nibbles the next. To get int8 operands, the kernel only needs a shift or a mask.

```rust
// from the module comment in kernels.rs:
//   int4: one 16-byte vector per pair for every 16 k: its low nibbles are
//   the 8 k-step at k, its high nibbles the one at k + 8.
//   The kernels unpack `v << 4` and `v & 0xf0`: the weights times 16
//   (exact int8), so int4 scales are stored / 16.
```

Both unpack operations are a single cheap instruction. The result is the weight multiplied by 16, and the factor is cancelled once, at load, by dividing the scale. The loaded weights stay at 4 bits in RAM.

### Activations are quantized per group too

For each call, `pack_act` quantizes the activations to int8 row by row and group by group: take the absolute maximum, set `inv = 127 / max`, round. Int8 activations times int8 weights is exactly the operand shape of `smmla` (Arm i8mm) and `sdot` (dotprod), so the inner loop is pure integer work, with int32 sums converted to f32 once per group.

A few layers are too sensitive for int8 activations: the joiner output and the front-end projection. Here tinyasr splits each activation into two int8 digits in base 255 and runs the same integer kernel twice.

```rust
/// The largest 16-bit activation code: 127 * 255 + 127
const W16: f32 = 32512.0;
// per value v (already scaled into +-32512):
//   hi = round(v / 255), lo = round(v - 255 * hi)
// result = 255 * (hi . w) + (lo . w)
```

That gives 16-bit activation precision with no new kernel. The source claims it stays within about 1e-4 of the f32 product and runs 3 to 7 times faster than f32. This is the most reusable idea in the repository for anyone writing their own int8 kernels.

### What the kernels buy, measured

The library accepts a `TINYASR_KERNEL` environment variable that forces a code path, which makes an ablation easy. I built a release binary with a small harness, fed it 27.1 seconds of English from the macOS `say` voice, and took the best of 5 runs on one thread with beam 4. The machine had other load, so read the ratios rather than the last digit.

![Bar chart of transcription speed by kernel path on an Apple M4: f32, NEON, i8mm and dotprod](/imgs/blogs/tinyasr-int4-on-device-asr-engine-3.webp)

| Path | What it does | Time | Realtime factor |
| --- | --- | --- | --- |
| `f32` | widen weights, float micro-kernel | 1621 ms | 17x |
| `neon` | `smull` + `sadalp` | 853 ms | 32x |
| `i8mm` | `smmla` | 454 ms | 60x |
| `dot` | `sdot` by element | 417 ms | 65x |

Integer kernels with the dot-product extensions are close to 4 times faster than the float path. The surprise is that `sdot` beat `smmla` on this chip in each of four alternating runs (65x against 57 to 63x), even though `smmla` does more multiply-accumulates per instruction. Kernel choice by CPU feature flag alone is not always optimal; measure on the target.

With 4 threads and beam 4 the same clip took 244 ms, about 111x realtime. The README reports 155x on an M5 Pro, which is consistent with a newer and larger chip. Model load took between 71 and 130 ms.

## Two passes over one set of weights

A streaming recognizer can only see the past, so it is less accurate than one that reads the whole sentence. tinyasr runs both, using the same weights.

- **Streaming pass**: 320 ms chunks with 128 frames of left context, carrying attention keys and values, convolution tails and the nonlinear-attention input between chunks. It always decodes greedily.
- **Re-decode pass**: the "open" sentence is decoded again with full context at every short pause and after every 0.32 s of new audio, with 4 s of left context. It uses beam search.

The user sees draft words immediately, then watches them improve. The interesting engineering is in how this degrades on slow hardware. A re-decode on a slow phone is followed by a gap of twice its own duration, and if streaming alone takes too long, it is dropped entirely:

```rust
if self.stream_aud >= SR
    && self.stream_secs / (self.stream_aud as f64 / SR as f64) > 0.55
{
    self.skip_stream = true;   // rely on the full-context pass only
    self.stoks.clear();
}
```

Past 55% of real time there is no room to run both, so the library keeps the accurate one. This is the kind of branch that only appears after someone has tested on a bad device.

## Silence compression

Full-context accuracy has a failure mode: long silences. The comment on `compress` says about 2 seconds of leading silence could make the model write nothing for a whole sentence. So before every full pass, silence is edited.

![Frames of audio before and after compression: leading silence trimmed and a long pause cut to 0.8 seconds on each side](/imgs/blogs/tinyasr-int4-on-device-asr-engine-4.webp)

```rust
let lead = first.is_none_or(|f| i < f);
for k in i..j {   // one run of unvoiced 40 ms frames
    let ok = if lead { j - k <= 25 }                  // keep last 1 s
             else { j - i <= 40 || k - i < 20 || j - k <= 20 };
    if ok || (j == n && k - i < 20) {
        keep.push(k);
    }
}
x.resize(x.len() + TAIL, 0.0);    // 0.8 s of zeros at the end
```

The function returns the edited audio and a map from each kept frame back to its original frame, so word timestamps stay correct. The trailing zeros exist for the opposite reason: the model writes the last word only once it has heard some silence.

## Voice activity detection without a runtime

The VAD is [Silero](https://github.com/snakers4/silero-vad), normally run through ONNX Runtime or PyTorch. tinyasr instead parses just enough protobuf in `onnx.rs` to pull every tensor out of `silero_vad.onnx` by name, then re-implements the network: an STFT written as a convolution, four convolutions, an LSTM cell and a linear layer, on 512-sample chunks.

The speech flag uses hysteresis, so it does not flicker around one threshold:

```rust
self.v_on = p > vad_on || (self.v_on && p > vad_off);
```

The defaults are 0.5 to switch on and 0.35 to switch off. A model file can override them; the source mentions Arabic using an unusually soft 0.10 and 0.06.

### When does a sentence end?

Endpointing is a schedule over silence frames of 40 ms each. It differs sharply between the two files that have an end-of-turn head and the 36 that do not.

| Silence | With end-of-turn head | Without it |
| --- | --- | --- |
| 0.24 s | second pass, ask P(finished) | nothing |
| 0.48 s | if P > 0.5, freeze; if it said no, ask again | nothing |
| 1.6 s | nothing | end the sentence |
| 3 s | end the sentence anyway | n/a |

The head pools the last 50 encoder frames with attention, adds the last frame and the decoder output, and returns one probability. A sentence can also end when the re-decode writes a terminal punctuation mark and the next sentence has begun. So for Vietnamese, expect endpoints from punctuation or a 1.6 s pause, not the fast semantic endpoint.

## The transducer and TDT

All models are transducers: an encoder turns audio into frames, a small decoder summarises the tokens emitted so far, and a joiner combines the two into a distribution over tokens plus a blank. For the background on why that differs from CTC and attention, see [CTC vs RNN-T vs attention](/blog/machine-learning/speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment).

Plain RNN-T moves one frame at a time and spends most steps emitting blank. A [token-and-duration transducer](https://arxiv.org/abs/2304.06795) (TDT) adds a second head that predicts how many frames to skip.

![Schematic comparing RNN-T, which visits every frame, with TDT, which jumps by a predicted duration](/imgs/blogs/tinyasr-int4-on-device-asr-engine-5.webp)

Skipping complicates beam search, because hypotheses are no longer at the same frame. tinyasr's answer is a bucket per frame: an extended hypothesis is pushed to the bucket where it lands, and frames are processed in order.

```rust
if d == 0 {
    push(&mut stay, nh);             // same frame, next round
} else if i + d >= t {
    push(&mut done, nh);             // past the end
} else {
    push(&mut buckets[i + d], nh);   // jump d frames
}
```

`push` merges two hypotheses with identical tokens by log-adding their scores. Zero-duration emissions are capped at 5 rounds per frame, after which the hypothesis is forced forward, so a confused model cannot loop. The decoder step is also deferred: a `pending` flag means it runs only for hypotheses that survive pruning, and it runs as one batch.

The decoder itself is stateless, a small grouped convolution over the last few token embeddings. Nine files add a "hybrid" LSTM over the whole history through a scalar gate, `y = y_stateless + gate * proj(lstm(tokens))`, buying some language-model memory back.

## Hotword biasing with exact refunds

`context.rs` takes raw text such as a chat title or a video caption and biases decoding toward its rare words. The filter is clever: a word that the model already encodes as a single BPE piece is treated as common and ignored, so no stopword lists are needed for 75 languages.

The surviving phrases, at most 32, are compiled into an Aho-Corasick automaton over token IDs. Each matched token earns a bonus of 1.3 in log space, and a partial match that fails gives it all back:

```rust
match self.nodes.get(next as usize) {
    Some(n) => (next, n.pending + n.output - prev_pending),
    None => (0, -prev_pending),
}
```

`pending` is the uncommitted bonus along the current prefix and `output` is what a complete match keeps. Without the refund, every word that merely starts like a hotword would be rewarded, and the decoder would hallucinate half names.

## Transcribing an hour in constant memory

`Transcription` accepts audio in chunks, runs VAD incrementally, decodes a sentence-sized piece of at most 20 s, then drops the audio behind it, keeping 4 s of left context. The README claims a constant 2 to 3 MiB of audio RAM. I checked the whole process by pushing one second at a time and draining results as they appeared.

![Peak process memory stays near 150 MB while the raw audio it processed grows to 76 MB](/imgs/blogs/tinyasr-int4-on-device-asr-engine-6.webp)

| Audio | Peak memory footprint | Audio if held as f32 |
| --- | --- | --- |
| 27 s | 137 MB | 1.7 MB |
| 271 s | 150 MB | 17 MB |
| 1191 s | 154 MB | 76 MB |

Audio grew 44 times and the peak grew by 17 MB, most of it between the first two runs. The measurement includes the harness and a repeated clip, so it is evidence of a bounded window, not a precise audio-RAM figure.

## The smaller models around the recognizer

**Language identification.** The recognizer takes exactly one language and refuses a list. `tinylid` picks it first: a Whisper-tiny encoder (4 layers, width 384) with attention pooling, 78 languages plus `other`, about 4 MiB with 4-bit weights and one fp16 scale per 32. It listens only to what Silero marks as speech, so music and noise do not vote. For the encoder it borrows, see [Whisper under the hood](/blog/machine-learning/speech-to-text/whisper-under-the-hood).

![Gzipped model sizes drawn to scale: the recognizer dwarfs language identification, VAD and the paragraph model](/imgs/blogs/tinyasr-int4-on-device-asr-engine-7.webp)

**Paragraphs.** `tinypar` is a 4-layer, width-160 Transformer of about 790 KB that labels each sentence boundary as space, newline or paragraph. It has no tokenizer: it hashes character trigrams (bigrams for CJK) into 8192 buckets with FNV-1a and averages their embeddings. It only acts on transcripts over 300 characters, and uses a threshold of 0.50 for paragraph breaks where the raw best-F1 threshold of 0.34 over-split by about 2 times.

## Systems details worth stealing

- **A buffer pool.** `pool.rs` recycles temporary buffers of 16 KiB to a few MiB. The author measured about 15% of a pass lost on Android to faulting fresh pages in.
- **Deterministic threading.** Steps under `MIN_WORK = 1 << 19` multiply-adds stay on one thread. Larger ones split into rows, and every output value is computed by the same code on any thread, so results do not depend on thread count.
- **Bring your own thread pool.** `set_parallel_for` lets the host supply a parallel-for, which matters inside an app that already manages its threads.
- **Vectorizable math.** `exp` and `ln` are branch-free polynomials, so LLVM can auto-vectorize loops that a libm call would block.
- **`no_std` support.** Without the `std` feature, the library provides its own allocator shim over `malloc`, so a C or C++ host can link it.

## Trying it

```bash
git clone https://github.com/dkaraush/tinyasr
cd tinyasr
cargo build --release          # edition 2024, so Rust 1.85 or newer
gunzip -k models/vi.tzf.gz models/silero_vad.onnx.gz
```

```rust
let (asr, vad) = (std::fs::read("models/vi.tzf")?,
                  std::fs::read("models/silero_vad.onnx")?);
let mut models = tinyasr::Models::load(
    tinyasr::Files { asr: &asr, vad: &vad })?;
models.set_threads(4);

let mut tr = tinyasr::Transcription::new(&models, "vi", tinyasr::DEFAULT_BEAM)?;
tr.push(&samples_16k_mono);    // &[f32], in as many chunks as you like
tr.finish();
for piece in tr {
    for w in piece {
        println!("{:.2}-{:.2} {}", w.start, w.end, w.text);
    }
}
```

The clone is large, because all 38 models live in the repository: about 1.4 GB of files.

## What to be careful about

The accuracy table in the README is the author's, and I did not reproduce it. On FLEURS it reports 6.8% word error rate for Vietnamese against 9.9% for MLKit, and 7.8% for English against 7.4% for Apple Speech. My audio was a synthetic voice. tinyasr transcribed it correctly, which shows the pipeline works and says nothing about accuracy on a noisy phone call. Run your own audio before choosing it over [Whisper](/blog/machine-learning/speech-to-text/whisper-under-the-hood) or a platform API.

Two other limits follow from the code. Each session recognizes one language, so code-switching needs a model file trained for that mix. And the end-of-turn head exists in only two files, so a voice agent in other languages has to live with punctuation and pause timing.

## When to use it, and what to borrow

tinyasr fits when you need private, offline transcription with a small download, in a browser or a native app, without dragging in an inference runtime. The license is Apache 2.0, models included. It fits less well if you need to fine-tune, since the repository ships inference code and weights, not the training pipeline, or if you need GPU batch throughput on a server.

Even if you never ship it, three ideas transfer to any inference engine: pack int4 so that unpacking is one shift, get 16-bit precision by running an int8 kernel twice, and write the fallback for the slow device before a user finds it.
