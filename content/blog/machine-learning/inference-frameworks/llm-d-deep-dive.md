---
title: "llm-d from the source: how the router picks a pod in v1.1.0"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A plain-language, code-level tour of llm-d v1.1.0: how the endpoint picker matches prompt prefixes, when it gives up cache affinity, how prefill hands off to decode, and how flow control holds traffic."
tags:
  [
    "llm-d",
    "llm-serving",
    "inference",
    "kv-cache",
    "routing",
    "kubernetes",
    "prefill-decode-disaggregation",
    "vllm",
    "flow-control",
  ]
category: "machine-learning"
subcategory: "Inference Frameworks"
author: "Hiep Tran"
featured: true
readTime: 11
---

Picture three checkout counters at a supermarket. One cashier already has your loyalty card open and your last basket on screen, so serving you again is quick. That cashier also has the longest queue. Do you join it, or walk to an empty counter and start from zero?

An LLM service faces this question on every request. A model server such as vLLM keeps the KV cache (the intermediate attention state) of prompts it has recently processed. Send a request with the same opening text to the same pod and it skips most of the prompt work. Send it elsewhere and the work is repeated. A round-robin load balancer cannot tell the difference.

[llm-d](https://github.com/llm-d/llm-d) is a Kubernetes stack that answers the question. This post reads its code: tag [`v1.1.0`](https://github.com/llm-d/llm-d-router/tree/v1.1.0) of the router (commit `16d145f`), with the deployment guides from the same tag of the main repository. No cluster or GPU was used here, so every number below is the code's own default or arithmetic on those defaults, not a benchmark. The picture below is the whole idea: a proxy asks a picker which pod to use.

![A request flowing from client to proxy, which asks the endpoint picker and then forwards to one of three model server pods](/imgs/blogs/llm-d-deep-dive-1.webp)

## 1. What the repository actually contains

The first surprise is that the main `llm-d/llm-d` repository holds almost no serving code. It holds guides, Helm values and benchmarks-backed recipes. The logic lives in sibling repositories.

| Repository | What it is | Language |
| --- | --- | --- |
| `llm-d/llm-d` | Guides ("well-lit paths"), recipes, proposals | YAML, scripts |
| `llm-d/llm-d-router` | The endpoint picker (EPP), flow control, KV index, P/D sidecar | Go |
| `llm-d/llm-d-kv-cache` | KV cache indexing and offload libraries | Go, Python |
| `llm-d/llm-d-autoscaling` | Variant-aware autoscaling | not covered here |

The model server is not part of llm-d. vLLM or SGLang runs the model; llm-d decides who gets which request.

Four terms cover most of the rest:

- **InferencePool**: a Kubernetes object naming the set of model server pods that serve a model. It comes from the Gateway API Inference Extension.
- **EPP** (endpoint picker): the process that chooses a pod.
- **ext-proc**: Envoy's external processing protocol. The proxy pauses a request, asks the EPP, and follows its answer.
- **Plugin**: nearly everything inside the EPP is one, wired together by a YAML file.

## 2. The scheduling loop: filter, score, pick

The core is short. A *scheduling profile* is a list of plugins, run in three stages. This is the shape of `pkg/epp/scheduling/scheduler_profile.go`, trimmed:

```go
func (p *SchedulerProfile) Run(ctx context.Context, request *fwksched.InferenceRequest,
	candidateEndpoints []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	endpoints := p.runFilterPlugins(ctx, request, candidateEndpoints)
	if len(endpoints) == 0 {
		return nil, errcommon.Error{ /* 503: no endpoints available */ }
	}
	weightedScorePerEndpoint := p.runScorerPlugins(ctx, request, endpoints)
	result := p.runPickerPlugin(ctx, request, weightedScorePerEndpoint)
	return result, nil
}

// inside runScorerPlugins: every score is clamped to [0, 1], then weighted
for _, scorer := range p.scorers {
	for endpoint, score := range scores {
		weightedScorePerEndpoint[endpoint] += enforceScoreRange(score) * scorer.Weight()
	}
}
```

Filters remove pods. Scorers rank what is left. The picker chooses, and the default is `max-score-picker`, which rotates between pods on an exact tie.

The default configuration for vLLM, from the `optimized-baseline` guide, is only four plugins:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer   # who has this prompt cached?
- type: inflight-load-producer         # how much work is each pod holding?
- type: prefix-cache-affinity-filter   # keep the cached pods, unless too slow
- type: token-load-scorer              # prefer the fewest tokens to process
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-affinity-filter
  - pluginRef: token-load-scorer
```

The first two are *producers*: they attach facts to each pod. The last two consume them. The next three sections walk one request through this chain.

## 3. Knowing who has the prompt cached

The router cannot look inside GPU memory on every request, so the default producer keeps its own guess. It cuts the prompt into blocks of tokens, hashes each block, and remembers in a per-pod LRU list which hashes it has sent to which pod.

The word "prefix" matters. A KV block is only reusable if every block before it matches too, because attention state depends on all earlier tokens. So the score counts the unbroken run from the start of the prompt.

![Cell grid of a 128-block prompt matched against three pods, showing scores of 0.94, 0.00 and 0.50](/imgs/blogs/llm-d-deep-dive-2.webp)

Suppose the prompt is 8,192 tokens. At the default block size of 64 tokens, that is 128 blocks. Pod A holds the first 120, pod B holds none, pod C holds the first 64. The scores are 120/128 = 0.94, 0 and 0.50.

Three details from the code are easy to miss:

- **The block size can change at runtime.** With `autoTune` on (the default), the block size the engine reports in its metrics overrides the configured one. The floor is 64.
- **The lookup is not linear.** `runLength` in `indexer.go` gallops forward (1, 2, 4, 8 blocks) and then binary searches for the edge. That works because a cached prefix is assumed to be contiguous.
- **Memory is bounded per pod.** The default LRU holds 31,250 entries, about 2 million tokens at 64 tokens each. Prompt matching is capped at 131,072 tokens.

The guess can be wrong. A pod may have evicted a block the router still believes is there. Section 6 covers the precise alternative.

## 4. When to give up on the cache

Now the supermarket question. `prefix-cache-affinity-filter` splits pods into two groups: *sticky* ones with a score of at least 0.80, and the rest. Here only pod A is sticky.

Before keeping only the sticky group, it checks how long a new request would wait. The default estimate is crude and cheap:

$$\text{TTFT}_{ms} = \frac{\text{tokens in flight}}{\text{peakPrefillThroughput}} \times 1000$$

`peakPrefillThroughput` defaults to 15,928 tokens per second, measured for Qwen3-32B on two H100s. If the best sticky pod is more than `maxTTFTPenaltyMs` (default 18,000 ms) slower than the best other pod, the filter keeps everyone:

```go
penalty := bestStickyTTFT - bestNonStickyTTFT
if penalty > p.config.MaxTTFTPenaltyMs {
	p.decide(request, span, outcomeLoadOverride)
	return endpoints // all of them, sticky or not
}
p.decide(request, span, outcomeSticky)
return sticky
```

![Bars to scale showing estimated waits of 12,557 ms and 18,835 ms for the cached pod against a limit of 18,314 ms](/imgs/blogs/llm-d-deep-dive-3.webp)

Let pod B hold 5,000 tokens in flight (314 ms). With 200,000 tokens on pod A, A's estimate is 12,557 ms. The gap is 12,243 ms, under the limit, so the request goes to A even though A carries 40 times more work than B.

Raise pod A to 300,000 tokens. Its estimate becomes 18,835 ms, the gap is 18,521 ms, and stickiness breaks.

### The scorer that decides the rest

`token-load-scorer` then ranks the survivors by tokens they would have to process: what is already in flight plus the *uncached* part of this request.

$$\text{score} = 1 - \frac{\min(\text{in flight} + \text{uncached},\ 4{,}194{,}304)}{4{,}194{,}304}$$

In the second case all three pods survive:

| Pod | In flight | Uncached part of this request | Total | Score |
| --- | --- | --- | --- | --- |
| A | 300,000 | 512 (8 blocks) | 300,512 | 0.928 |
| B | 5,000 | 8,192 (everything) | 13,192 | 0.997 |
| C | 40,000 | 4,096 (64 blocks) | 44,096 | 0.989 |

B wins, despite having nothing cached. Note how cache warmth stays in the decision after the gate breaks: it lowers the token count of a warm pod, in the same unit as load.

Note also how narrow the scores are. A difference of 300,000 tokens moves the score by about 0.07. With one scorer only the order matters, so this is harmless. Add a second scorer with a similar weight and it will easily dominate token load. The filter's README warns specifically against adding a weighted prefix scorer after this filter, because it can cancel the load override.

## 5. Splitting prefill from decode

Prefill (reading the prompt) is compute-heavy. Decode (writing tokens one at a time) is memory-bandwidth-heavy. On one pod, a long prefill stalls everyone's decoding. Disaggregation gives each job its own pods; our post on [running vLLM distributed in production](/blog/machine-learning/inference-frameworks/running-vllm-distributed-in-production) covers the operational side.

In llm-d the EPP runs two scheduling profiles and returns two addresses. The `disagg-profile-handler` picks the decode pod first, then, if a *decider* says so, a prefill pod. The `pd-disaggregation` guide configures them differently:

| Profile | Filters | Scorer | Why |
| --- | --- | --- | --- |
| prefill | `prefill-filter`, affinity filter | token load | bound by prompt tokens |
| decode | `decode-filter` | active requests | bound by concurrent streams |

That guide uses `always-disagg-pd-decider`. The alternative, `prefix-based-pd-decider`, splits only when the uncached part of the prompt exceeds `nonCachedTokens`, since moving KV blocks is not worth it for a prompt that is almost entirely cached.

The handoff itself happens in a **sidecar**, a small proxy next to the decode server. With the NIXL connector (NVIDIA's data transfer library), it works like this:

![Timeline with three lanes showing the sidecar calling the prefill pod, then the decode pod pulling KV blocks and generating](/imgs/blogs/llm-d-deep-dive-4.webp)

1. The sidecar copies the request, caps it to a single output token and sets `do_remote_decode`.
2. The prefill pod processes the prompt and returns `kv_transfer_params`, a handle to its KV blocks.
3. The sidecar sends the original request to the decode engine with that handle attached.
4. The decode engine pulls the blocks and generates.

The code that builds the first leg is compact (`connector_nixlv2.go`):

```go
// Keeps the client's body intact for the decode request below.
prefillRequest := maps.Clone(l.body)
prefillRequest[reqcommon.FieldKVTransferParams] = prefillKV
setPromptTokenIDs(prefillKV, l.s.clientPromptTokenIDs(l.body))
reqcommon.CapSingleToken(prefillRequest, l.apiType)
```

A prefill failure with a retryable status (a full accept queue, for example) is retried with backoff. A prefill timeout returns 504 to the client. There is also a parallel "write" mode for some connectors, where both legs are sent together; the serial path above is the one to understand first.

## 6. Precise prefix caching

The approximate producer guesses. The `precise-prefix-cache-routing` guide replaces the guess with reports from the engines. vLLM publishes a **KV event** over ZeroMQ each time it stores or drops a block. The router subscribes (port 5556 in the guide, with a replay socket on 5560 for gaps after a reconnect) and maintains an index of which pod really holds which block.

| | Approximate | Precise |
| --- | --- | --- |
| Source of truth | what the router sent | what the engine reports |
| Sees evictions | no | yes |
| Knows the memory tier | no | yes (GPU, CPU and so on) |
| Extra setup | none | tokenizer, event publishing, event ports |

The index weighs blocks by tier, so a block on a slower tier can count for less than one in GPU memory. A tier with no configured weight counts for zero. The same `prefix-cache-affinity-filter` consumes the result; only the producer changes:

```yaml
- type: prefix-cache-affinity-filter
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
    peakPrefillThroughput: 15926
```

Precision has a price: block keys are computed from token IDs, so the router must tokenize the prompt the same way the engine does. The guide runs a tokenizer service for this. Its NPU override also shows the block hash (`xxh64` or the default `cbor-fnv`) must not change while a shared index is alive, or every lookup misses.

## 7. Flow control: queue in the router, not in the pods

Routing picks *where*. Flow control decides *when*. It is **off by default** and enabled with `featureGates: ["flowControl"]`.

With it on, excess requests wait inside the EPP instead of piling into each model server's local queue, where nothing can reorder them. They are organised into priority bands (set through the `InferenceObjective` resource), then picked by a fairness policy (default `global-strict`) and an ordering policy (default first come, first served). A queued request lives 60 seconds by default before it is shed.

The gate is *saturation*. The default `utilization-detector` computes, per pod:

$$\text{pod score} = \max\left(\frac{\text{queue depth}}{5},\ \frac{\text{KV usage}}{0.80}\right)$$

and averages over the pool:

![Three bars of per-pod saturation, with one overloaded pod pushing the pool average above 1.0](/imgs/blogs/llm-d-deep-dive-5.webp)

The example is worth a second look. Pod 3 is nearly idle, but pod 2's score of 2.00 lifts the average to 1.08 and new requests are held. The average is unweighted, so one hot pod in a small pool counts heavily.

The other sharp edge is stale metrics. A pod whose metrics are older than 200 ms counts as fully saturated by default. Lose the scrape path to every pod, through a network policy or a changed metrics port, and dispatch stops although the GPUs are free. `stalenessPolicy: ignore` trades that for no backpressure at all during the outage.

## Four things to check before production

These follow from the code. They are not incident reports.

### 1. The throughput constant is someone else's hardware

`peakPrefillThroughput` drives the load gate. On a slower accelerator the default makes queues look shorter than they are, so requests stay stuck to a busy pod longer. The repository ships a calibration script under `guides/recipes/router/calibration`. The P/D guide measured 33,821 tokens per second for its own fleet, more than twice the default.

### 2. An 18 second penalty is a large budget

The gate tolerates a cached pod being up to 18 seconds slower than the best alternative. That favours throughput. For interactive chat with a tight first-token target, start much lower and watch the `load_override` count in `llm_d_epp_prefix_cache_affinity_filter_decisions_total`.

### 3. Load accounting is local to one EPP

In-flight tokens are counted by the EPP that routed the request. The P/D guide pins one replica and says why: several replicas would each see a fraction of each pod's load. Cross-replica state sync exists, so configure it before adding replicas.

### 4. The default failure mode is to route anyway

The pool is deployed with `failureMode: FailOpen`. If the EPP cannot answer, the proxy still forwards requests, without cache or load awareness. Latency can degrade while requests still appear to succeed, so alert on the EPP itself.

## When to reach for llm-d, and when not to

llm-d earns its complexity when several replicas serve the same model and prompts share long openings: agent loops, multi-turn chat, a big system prompt, repeated documents. It also fits when you need P/D disaggregation or priority between tenants, and you already run Kubernetes.

It is the wrong tool for one replica, where there is nothing to choose between. It adds little for short, unrelated prompts, where no pod ever has a useful prefix and a least-loaded balancer does nearly as well.

If you are comparing options, see our overview of [LLM control planes](/blog/machine-learning/inference-frameworks/llm-control-planes-aibrix-kserve) and the matching source tour of [NVIDIA Dynamo](/blog/machine-learning/inference-frameworks/nvidia-dynamo-deep-dive). To start reading llm-d itself, open the `optimized-baseline` values file, then follow each plugin name into `pkg/epp/framework/plugins`. Each one has its own README, and the whole default path is four of them.
