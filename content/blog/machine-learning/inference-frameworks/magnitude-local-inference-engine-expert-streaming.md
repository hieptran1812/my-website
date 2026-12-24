---
title: "Magnitude: Running Models Bigger Than Your GPU by Treating VRAM, RAM and SSD as One Cache"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A code-level reading of the Magnitude local inference engine: how it streams mixture-of-experts weights across three memory tiers, tunes kernels on your own machine, and keeps speculative decoding cheap."
tags:
  [
    "inference",
    "llm",
    "mixture-of-experts",
    "expert-streaming",
    "speculative-decoding",
    "gpu-kernels",
    "rust",
    "local-llm",
  ]
category: "machine-learning"
subcategory: "Inference Frameworks"
author: "Hiep Tran"
featured: true
readTime: 13
---

Local inference has a blunt constraint. The open models worth running are often tens or hundreds of gigabytes, and the GPU in your machine has 8, 16 or 24 GB. The usual answers are to pick a smaller model, quantize harder, or let part of the network run on the CPU and accept the speed that follows.

[Magnitude](https://github.com/magnitudedev/magnitude) takes a different position: most large open models are now sparse mixtures of experts, so only a small slice of the weights matters for any one token. If the engine can guess which slice comes next, the rest can sit on an NVMe drive.

![Bar chart, illustrative: a 100 GB sparse model next to 24 GB of VRAM, 64 GB of RAM and a 1 TB SSD](/imgs/blogs/magnitude-local-inference-engine-expert-streaming-1.webp)

The picture above is the whole problem. With these illustrative sizes the model exceeds VRAM and exceeds VRAM plus RAM. Only the drive holds all of it, and the drive is far slower than either memory.

This article reads the repository to answer three questions: how the streaming works, what "tuned to your chip" means in the code, and where the design can fail you. I read the source and its design documents at commit `981173dcd` (23 December 2026). I did not run the engine, so every performance statement below is either the project's claim, a stated design goal, or arithmetic I label as illustrative.

## 1. What is in the repository

The README describes an open-source engine under Apache 2.0 that runs GGUF models on Apple Silicon, NVIDIA, AMD, Intel or a plain CPU, and connects to coding agents such as Codex, Claude Code, Cline and OpenCode. The history in this repository starts with an `init` commit on 13 July 2026 and holds about 4,500 commits, so it moves fast.

The codebase splits into a product shell and an inference core.

| Path | Language | What it owns |
| --- | --- | --- |
| `inference/engine/` | Rust plus native kernels | Model families, generation, scheduling, state, expert streaming |
| `inference/seismic/` | Rust | Kernel language, compiler, runtime, device backends |
| `inference/solver/` | Rust | A constraint optimizer with no dependency on the rest |
| `inference/service/` | Rust | HTTP API, model catalog, worker supervision |
| `inference/evaluation/` | Python and Rust | `mrig`, the only sanctioned way to measure on hardware |
| `cli/`, `desktop/`, `web/`, `packages/` | TypeScript | Installer, app, agent connections, update machinery |

By file count there are about 1,600 Rust files and 1,300 TypeScript files, plus roughly 187 Metal, 185 CUDA and 166 Vulkan compute sources. That last group matters: the project writes and maintains its own kernels per backend. It borrows the GGUF tensor encodings from ggml (there is a small `ggml/` crate that transcribes the type tables) without using llama.cpp as the execution engine. If you want the contrast, start with [how llama.cpp and GGUF work](/blog/machine-learning/inference-frameworks/running-llms-locally-llama-cpp-and-gguf).

A request crosses the layers like this.

![Request path: agent over HTTP to service, engine, Seismic, then CPU, Metal, CUDA or Vulkan](/imgs/blogs/magnitude-local-inference-engine-expert-streaming-6.webp)

The boundary to notice is between engine and Seismic. The architecture document says the engine owns inference meaning (what a token is, which history is accepted) and Seismic owns numerical compilation and physical execution. A model program describes dataflow and precision, and never names a buffer on a particular GPU.

The server listens on port `10100` and speaks two dialects, so an existing client needs only a base URL:

```bash
# Headless install (macOS / Linux), then run the service in the foreground
curl -fsSL https://magnitude.dev/install.sh | sh
magnitude serve

# In another shell: list model ids, then call the OpenAI-compatible route
curl http://127.0.0.1:10100/inference/v1/models

curl http://127.0.0.1:10100/inference/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MODEL_ID",
    "messages": [{"role": "user", "content": "Explain a page fault."}],
    "stream": true
  }'
```

An Anthropic-compatible surface lives under `/inference/anthropic`. As with any `curl | sh` installer, read the script before piping it into a shell.

## 2. Expert streaming: a three-tier cache for weights

In a [mixture-of-experts model](/blog/machine-learning/large-language-model/optimizing-moe-training-and-inference), most layers replace one large feed-forward block with many small ones (the experts) plus a router that picks a few per token. The README puts the active share at around 5 percent. Attention, embeddings and the other shared layers are needed every time.

That gives a natural placement. Shared layers and the hottest experts live in VRAM, a larger warm set lives in system RAM, and everything is on the SSD.

![Expert grid across three tokens, showing which cells sit in the VRAM bank, the RAM host tier or only on SSD](/imgs/blogs/magnitude-local-inference-engine-expert-streaming-2.webp)

The code has precise names for these. The **bank** is the set of expert records on the device. The **host tier** is records in RAM. A **directory** records where each expert currently lives: a bank record, a host tier record, or only the model file. The host tier is inclusive of the bank, so an expert evicted from VRAM is still warm in RAM and does not need a second trip to disk.

The module behind this, `inference/engine/executor/src/experts/`, is about 41,000 lines. Its main parts are worth knowing:

| Module | Job |
| --- | --- |
| `reuse.rs` | The one ranking of expected future uses, which drives every keep or evict decision |
| `interest.rs` | A ledger of which experts are wanted, by when, and how surely |
| `source.rs` | Demand reads from the model file into checked records |
| `landing.rs` | Turns a finished read into a usable record |
| `conveyor.rs` | Reads a long prompt's cold experts once and feeds them to the device |
| `site.rs` | Computes some misses on the CPU, straight from RAM |
| `pool.rs` | Typed slot ownership so a slot is never overwritten while being read |

### Why the miss rate is everything

A back-of-envelope calculation shows why a cache policy gets this much code. Take illustrative numbers: 90 GB of expert weights, 5 percent touched per token, and a drive that delivers 7 GB/s.

- Every expert read from disk: $0.05 \times 90 = 4.5$ GB per token, or $4.5 / 7 = 0.64$ s. That caps decode near 1.6 tokens per second.
- 95 percent of those bytes already in VRAM or RAM: 0.225 GB per token, or 32 ms. The drive alone would now allow about 31 tokens per second.

That is a factor of 20 on the same hardware. Real routers are not uniform, which is what makes a high hit rate plausible at all: some experts are used far more than others, and recent use predicts near-future use.

Here is a toy version of the idea. It is my sketch, not Magnitude's code: rank experts by a decayed use count, keep the top ones in VRAM, the next ones in RAM.

```python
from collections import defaultdict

class TieredExperts:
    """Toy three-tier placement. VRAM set is a subset of the RAM set."""

    def __init__(self, vram_slots: int, ram_slots: int, decay: float = 0.9):
        assert vram_slots <= ram_slots
        self.vram_slots, self.ram_slots, self.decay = vram_slots, ram_slots, decay
        self.score = defaultdict(float)
        self.vram, self.ram = set(), set()

    def step(self, routed: list[int]) -> dict[str, int]:
        hits = {"vram": 0, "ram": 0, "ssd": 0}
        for e in routed:
            tier = "vram" if e in self.vram else "ram" if e in self.ram else "ssd"
            hits[tier] += 1
        for e in list(self.score):
            self.score[e] *= self.decay
        for e in routed:
            self.score[e] += 1.0
        ranked = sorted(self.score, key=self.score.get, reverse=True)
        self.ram = set(ranked[: self.ram_slots])      # inclusive of VRAM
        self.vram = set(ranked[: self.vram_slots])
        return hits
```

The real ranking is richer. `reuse.rs` computes each expert's expected uses within a tier's *turnover*, the number of tokens it takes to replace that tier's contents. It combines the router's current leanings for the next few steps with a calibrated long-run rate. In cache terms, it tries to approximate "evict what will be used furthest in the future", using a forecast because the future is not known.

### Prediction hides the read

Ranking decides what stays. Prefetch decides what arrives early.

![Time lanes comparing a GPU stall on a demand read with a prefetched read that overlaps earlier compute](/imgs/blogs/magnitude-local-inference-engine-expert-streaming-3.webp)

Compare the two cases. On a demand miss the device waits for the whole read. With prefetch the read runs behind earlier compute, and only what did not fit in that window shows up as delay. The interest ledger collects predictions from several producers (rows already asking, rows a few steps ahead, router hints) and derives read priority and cancellation from that one place. No producer gets a private path to the disk, so priorities cannot contradict each other.

The README also answers the obvious worry. Streaming is read-only, using direct uncached reads rather than OS swap, so it should add no flash write wear.

## 3. Seismic: owning the kernel layer

`seismic/` is a language for writing numerical kernels, a compiler that chooses how to run them, and a runtime for CPU, Metal, CUDA and Vulkan. Its README states an unusually explicit goal:

> sufficient authored structure, plus exhaustive permitted physical and numerical variations, plus optimal native emission for each fixed physical contract, plus exact evaluation and global selection, equals the best attainable implementation.

The same document immediately says that real evaluation is approximate, since analytical models have error and measurement covers only part of the space. Read it as a north star for the design rather than a property you can rely on.

The division of labour is that the author writes the mathematics (a matrix product, an attention reduction) and the compiler picks the physical form: tiling, matrix hardware, storage, scheduling. The companion `solver/` crate is a general optimizer over finite constraint models, with exact branch-and-bound and a neighborhood-search mode. It is careful about words: a result is `Optimal` only when everything better has been excluded, and running out of budget returns `Incomplete`.

The pragmatic path sits beside the ambitious one. Kernels can also carry hand-written native implementations per backend with declared tuning parameters, and those are what the first-load tuner searches.

## 4. "Tuned to your chip" means a 60-second search

One kernel binary for every GPU leaves speed on the table, because the best tile size or group shape depends on cache sizes, matrix units and driver behaviour. Magnitude's answer is to search on your machine when a model is first loaded, within a serving allowance of **60 seconds**. That budget covers compiling candidates, running them, checking numerics and saving results.

![Worked chart of a 60-second tuning allowance: baseline measurement first, then search weighted toward the costliest kernel units](/imgs/blogs/magnitude-local-inference-engine-expert-streaming-4.webp)

The split in the figure is illustrative, but the order is from the design document: measure every demanded kernel unit at its defaults first, then spend search time where the most serving time remains.

The objective is weighted by what serving actually does: prefill of 4k and 64k prompts, one decode step at 4k and 64k of history, and the speculative launches. Each term counts by its *relative* change, and a configuration's cost is:

```python
from statistics import median

def point_weights(terms, default_time, launches):
    """terms: {term: weight}; default_time: {term: s}; launches: {(term, point): n}."""
    w = {}
    for (term, point), n in launches.items():
        w[point] = w.get(point, 0.0) + terms[term] * n / default_time[term]
    return w

def service_cost(samples, weights):
    """samples: {point: [device seconds, ...]} for ONE candidate configuration."""
    missing = weights.keys() - samples.keys()
    if missing:
        # An unmeasured shape is unknown, never zero.
        raise ValueError(f"unmeasured points: {sorted(missing)}")
    return sum(w * median(samples[p]) for p, w in weights.items())

def pick(candidates, weights):
    scored = {name: service_cost(s, weights) for name, s in candidates.items()}
    return min(scored, key=scored.get)
```

Two rules from the document are worth stealing for any autotuner. First, a fast result at one shape cannot absorb the demand of an unmeasured shape, which is what the `raise` above enforces. Second, a timed pass occupies several times the device's last-level cache, so no run looks fast only because its bytes were still cached from the previous one.

Speed is not allowed to buy arbitrary error. The precision system admits a faster variant only if, at every checked output, it moves the default's result by at most $\alpha$ times the movement that storage-resolution noise causes there. The engine uses $\alpha = 8$. The document is frank that this is a local bound and **not** a ceiling on model-level quality change, which has to be measured by evaluation.

Results persist. Compiled programs go to a per-user cache directory, and tuning choices are keyed to the device and driver material, so rebuilding the engine does not repeat the search.

## 5. Speculative decoding under three guarantees

[Speculative decoding](/blog/machine-learning/speculative-decoding/draft-models-for-speculative-decoding) has a cheap drafter guess several tokens and the target model check them together. Magnitude's kernel notes state three guarantees it wants for every drafting method:

1. Prefill pays nothing for drafting: time to first token equals the run without a drafter.
2. Verification costs one decode step, however many tokens it checks.
3. A draft step costs only the bytes the drafter has to read.

The second one rests on decode being limited by memory bandwidth. A step reads all the active weights to produce a single token while arithmetic units idle. Checking four tokens reads the same bytes and uses more of the idle arithmetic.

![Bars comparing bytes and time for one batched verification of four tokens against four separate decode steps](/imgs/blogs/magnitude-local-inference-engine-expert-streaming-5.webp)

Verification is capped at eight rows, and every width up to eight must compute bit-identical results to one-row decode. So a round costs one target step plus the drafter's reads. With illustrative numbers, a 30 ms target step, 6 ms of drafting and 2.4 accepted drafts on average yield 3.4 tokens per 36 ms. That is about 94 tokens per second against 33 without drafting, a 2.8 times gain. The acceptance rate belongs to the drafter; the engine's job is to keep the 36 from growing.

One wrinkle for sparse models: verifying more rows can route to more experts, so on a streamed model "the same bytes" is weaker than it is for a dense one. The benefit then depends on how much the extra tokens' experts overlap.

The scheduler is equally opinionated. One physical batch is in flight at a time. When prefill and decode compete, decode goes first and prefill accumulates a debt that decode repays by elapsed time. There is no configured batch size or request count: admission follows measured memory and capacity prices.

## 6. Engineering culture, visible in the tree

The root `AGENTS.md` reads like a constitution for agent-assisted development. Its four principles are *widest first* (fix the class of problem), *minimal entropy* (one owner per responsibility), *correct by construction* (make invalid states unrepresentable) and *strict upgrade* (a change is equal or better on every axis it touches).

You can see them in the code. The `pool.rs` module header describes a state machine in which a slot with active read leases cannot be overwritten, and a GPU fence proof is required before a copied slot is published. Measurement goes through `mrig`, which requires a `--purpose` and a time `--estimate`, and performance differences count only from alternating A/B rounds on one host.

## 7. Case studies from the design and history

### 1. The file miss that could not wait for the host

A naive miss path reads from disk, wakes the CPU, converts the data, copies it to the GPU, then launches. Each handoff is latency on the critical path. In `landing.rs`, on unified memory, the device converts the record itself: a launch's threadgroups park on a landing list and process each expert as its read completes, while later reads are still in flight. Past the last byte read, only the last record's conversion remains. On a discrete GPU the host converts in pieces on a worker pool and publishes the mapping only once the bytes are whole. The lesson: choose who converts by where the record must end up, once, rather than per request.

### 2. The disk-spill livelock

Commit `0fcc9359f` (19 December 2026) describes streamed models on Vulkan hitting a capacity livelock when spilling to disk: uploads refused, growth repeating before the first slot, idle graph slots re-consumed. The message names four interlocking causes, one of them that the command argument memory needed to submit work was competing with the reserve meant to protect submission. The fix gave those allocations their own class. When the cache is allowed to fill all free memory, the memory needed to make progress has to be reserved explicitly, or the system can wedge with nothing technically broken.

### 3. The drafter that has to give way

A separate drafter is extra memory, and memory is also what holds experts and reusable prompt prefixes. Commit `b91af6965` changes the eviction order so that the optional drafter yields *before* the idle graph slots and the KV prefix cache under memory pressure. That is the right ranking. Losing the drafter costs speed on future tokens. Losing a prefix cache means recomputing a long agent context, which a coding agent pays for on its next turn.

### 4. Three commits, one kind of bug

Within a few days in December the log shows fixes for cache-coherency races between the expert bank and host tier on Vulkan, device-coherent atomics on Metal, and deferring lease claims until live GPU readers retire. All three are the same hazard: something reused memory that another agent still considered its own. This is the standing cost of streaming. A static load never has these bugs, because nothing moves.

## When to reach for Magnitude, and when not to

Reach for it when:

- You want a sparse MoE model that does not fit in VRAM, and you have a fast NVMe drive.
- You run coding agents locally with long, repeated prefixes and several concurrent sessions.
- You want one installer across Apple, NVIDIA, AMD and Intel with no flags to tune.

Think twice when:

| Situation | Why | Consider instead |
| --- | --- | --- |
| The model fits comfortably in VRAM | Streaming adds nothing; the win would have to come from kernels alone | llama.cpp, or MLX on Apple hardware |
| You serve many users on datacenter GPUs | The design is one machine with one batch in flight | vLLM or SGLang ([runtimes compared](/blog/machine-learning/inference-frameworks/inference-runtimes-compared)) |
| Your model is dense | Every weight is needed every token, so tiering cannot skip any | Stronger quantization or a smaller model |
| You need a mature, widely audited base | The history here begins in July 2026 and fixes land daily | A longer-lived runtime |
| You need exact numerical parity | Admission bounds local error, not model-level quality | Evaluate on your own tasks first |

The project publishes benchmarks across a Mac mini, an RTX 3090, a DGX Spark and an RTX 5090. Before you decide, reproduce the one that matches your machine, and measure with a cold cache and with your own prompts. Expert hit rates depend on the workload, so a benchmark's speed on repetitive prose may not be your speed on a large codebase.

The idea I would carry into other systems is narrower than the whole engine: when only a small, predictable part of the data is needed at a time, memory size stops being a hard wall and becomes a forecasting problem. How good the forecast is decides how large a model your machine can usefully run.
