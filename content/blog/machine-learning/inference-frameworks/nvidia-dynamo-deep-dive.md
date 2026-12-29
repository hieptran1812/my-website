---
title: "NVIDIA Dynamo from the source: routing, disaggregation, migration and planning in v1.8.0"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A code-level tour of ai-dynamo/dynamo v1.8.0: how the router prices a worker, how the KV index is kept, how prefill hands off to decode, when a request migrates, and how the Planner counts replicas."
tags:
  [
    "nvidia-dynamo",
    "llm-serving",
    "inference",
    "kv-cache",
    "routing",
    "prefill-decode-disaggregation",
    "fault-tolerance",
    "autoscaling",
    "rust",
  ]
category: "machine-learning"
subcategory: "Inference Frameworks"
author: "Hiep Tran"
featured: true
readTime: 12
---

Run two copies of an inference engine behind a plain load balancer and you pay for the same system prompt twice. Run twenty and a multi-turn agent session bounces between workers, each of which recomputes a prefix that another one already holds in GPU memory. The engine cannot fix this, because the engine only sees its own requests.

[NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) is the layer that sees all of them. It sits above vLLM, SGLang and TensorRT-LLM, decides which worker runs each request, can split prefill from decode, retries requests when workers die, and resizes pools against latency targets. The core is Rust, with Python for the engine adapters and the Planner.

Most write-ups stop at the box diagram. This one reads the code. Every excerpt is from tag [`v1.8.0`](https://github.com/ai-dynamo/dynamo/tree/v1.8.0) (commit `96860cc`, Apache-2.0), trimmed with `// ...` where lines are omitted. No GPU was used: the worked numbers come from applying the code's rules by hand, not from a benchmark.

## 1. Where each piece lives

A request enters the **Frontend**, which serves the OpenAI-compatible API and tokenizes the prompt. The **router** picks a worker. In a disaggregated deployment the router picks twice, once for prefill and once for decode. Workers publish **KV events** describing which cache blocks they stored or dropped, and an **index** folds those events into something the router can query. The **Planner** watches traffic and changes replica counts.

| Concern | Where to read | Language |
| --- | --- | --- |
| Cost function and worker pick | `lib/router/scheduler`, `lib/router/worker-selection` | Rust |
| KV block index | `lib/router/kv-indexer` | Rust |
| Prefill to decode handoff | `lib/router/host/src/prefill_router` | Rust |
| Request migration | `lib/router/host/src/migration.rs` | Rust |
| Engine adapters | `components/src/dynamo/{vllm,sglang,trtllm}` | Python |
| Planner | `components/src/dynamo/planner` | Python |

One detail to settle before anything else: the Frontend does **not** route by cache unless you ask. With `--router-mode` omitted it uses round-robin, or `kv` when `--router-policy-config` is given. Everything in sections 2 and 3 assumes KV mode.

## 2. The KV index: a chain of hashes per worker

![Prompt blocks matched against three workers, showing that only the unbroken prefix counts](/imgs/blogs/nvidia-dynamo-deep-dive-1.webp)

The router cannot compare token strings across a fleet, so it compares hashes of fixed-size blocks. A block hash is XXH3 over the block's bytes, seeded by a salt:

```rust
// lib/tokens/src/lib.rs
#[inline]
pub fn compute_block_hash(block_bytes: &[u8], salt: SaltHash) -> BlockHash {
    compute_hash_v2(block_bytes, salt)
}
```

The salt is what keeps two LoRA adapters, or two tenants with different `cache_salt` values, from matching each other's blocks. For multimodal prompts, the placeholder token IDs are replaced by the identity of the image or audio they stand for before hashing, so two different pictures do not look like the same prefix.

Those hashes go into a radix tree. Each node holds a run of blocks and the set of workers that have them:

```rust
// lib/router/kv-indexer/src/radix_tree.rs
pub(crate) struct RadixBlock {
    state: NodeState,
    children: FxHashMap<LocalBlockHash, SharedRadixBlock>,
    parent: Weak<RefCell<RadixBlock>>,
    /// Once a node has children it is never eligible for leaf extension again.
    internal: bool,
}
```

The tree is updated from three kinds of event:

```rust
// lib/router/kv-indexer/src/radix_tree.rs
let result = match event.event.data {
    KvCacheEventData::Stored(store) => self.apply_stored(worker, store, event_id, counters),
    KvCacheEventData::Removed(remove) => self.apply_removed(worker, remove, event_id),
    KvCacheEventData::Cleared => {
        self.drop_rank(worker);
        Ok(())
    }
};
```

A `Stored` event names a parent hash. If the index never saw that parent for this worker, the event is rejected with `ParentBlockNotFound`. That is the right choice: attaching an orphan chain somewhere would credit a worker with a prefix it may not have. The cost is that a lost event makes the index **under-estimate** a cache until state is recovered, and an under-estimate shows up only as a slightly worse routing decision. Watch the indexer's warning counters, because nothing else will complain.

The key is per worker **and** data-parallel rank (`WorkerWithDpRank`), since each rank of an engine has its own cache. This file is the simple single-threaded tree. The crate also ships concurrent, compressed and branch-sharded variants for fleets where one tree becomes the bottleneck.

For the general idea behind prefix trees inside one engine, see [prefix caching and RadixAttention](/blog/machine-learning/model-serving/prefix-caching-and-radixattention). The difference here is scope: this tree spans the fleet and holds no tensors, only claims about who has what.

## 3. One cost per worker, measured in blocks

![Stacked bars of prefill and decode cost for three workers, where the worker with no cache has the lowest total](/imgs/blogs/nvidia-dynamo-deep-dive-2.webp)

The default scorer reduces each worker to one number and takes the smallest. The heart of it is in `worker_logit`:

```rust
// lib/router/scheduler/src/selector/reference.rs
let overlap_credit_blocks = effective_overlap_score_credit * device_overlap_blocks
    + kv_router_config.host_cache_hit_weight() * cache.host_overlap_blocks
    + kv_router_config.disk_cache_hit_weight() * cache.disk_overlap_blocks
    + shared_overlap_blocks;
let decode_cost_blocks = load.decode_cost_blocks();
let active_request_cost_blocks =
    kv_router_config.decode_active_request_weight() * load.active_requests() as f64;
// ...
let adjusted_prefill_blocks = (raw_prefill_blocks - overlap_credit_blocks).max(0.0);
let prefill_cost_blocks = weights.prefill_load_scale * adjusted_prefill_blocks;
let logit = prefill_cost_blocks + decode_cost_blocks + active_request_cost_blocks;
```

Written as a formula:

$$
\text{cost} = s \cdot \max\left(0,\; P_{\text{active}} + P_{\text{new}} - C\right) + D + w \cdot N
$$

Here $P_{\text{active}}$ is prompt work already assigned to the worker and still waiting to be prefilled, $P_{\text{new}}$ is this prompt, $C$ is the cache credit, $D$ is the projected number of KV blocks the worker's active requests will hold including this one, and $N$ is the active request count. $P$, $C$ and $D$ are in blocks. By default $D$ counts prompt blocks only, not the blocks that generation adds. The prefill router in a disaggregated deployment does not track held blocks at all, so there $D$ is zero.

The shipped defaults:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `overlap_score_credit` | 1.0 | a GPU-cached block cancels one block of prefill |
| `host_cache_hit_weight` | 0.75 | a block in host memory is worth three quarters |
| `disk_cache_hit_weight` | 0.25 | a block on disk is worth one quarter |
| `prefill_load_scale` | 1.0 | $s$ above |
| `decode_active_request_weight` | 0.0 | $w$: request count ignored |
| `overlap_score_credit_decay` | 0.0 | no backoff of cache credit under load |
| `router_temperature` | 0.0 | take the minimum, break ties at random |

### A worked case

Take a 128-block prompt (8,192 tokens at 64 tokens per block), no queued prefill anywhere, and three workers. A has 112 of the blocks on GPU and holds 600 live blocks. B has the same 112 in host memory and holds 500. C has nothing cached and holds 400. The cached prefix is idle, so $D$ adds all 128 new blocks to each worker.

```python
def cost(cached, weight, held, prompt=128, queued=0):
    prefill = max(0, queued + prompt - weight * cached)
    return prefill + held + prompt

assert cost(112, 1.00, 600) == 744   # A: warm GPU cache, busy
assert cost(112, 0.75, 500) == 672   # B: warm host cache
assert cost(0,   1.00, 400) == 656   # C: cold, but emptiest
assert cost(112, 1.00, 512) == 656   # A ties C at 512 held blocks
```

C wins. A cache hit is worth exactly its own size, so A's 112-block hit is cancelled once A holds more than 112 blocks above C. That exchange rate is a policy choice, not physics: a block of occupied memory does not cost a new request the same time as a block of prefill. If your long prompts keep landing on cold workers, raise `prefill_load_scale`, which makes uncached prefill more expensive relative to held memory.

Two refinements sit in the same function. With `overlap_score_credit_decay` above zero, a worker with more queued prefill than the least loaded one gets a smaller credit, $1/(1 + \text{decay} \cdot \text{excess})$, where excess is measured in multiples of this prompt's size. This breaks the pile-up where one popular prefix drags all traffic to one worker. And a decode worker in a disaggregated pool takes a separate branch, `max(0, decode_blocks - overlap_credit_blocks)`, with no prefill term.

The temperature switch is short:

```rust
// lib/router/worker-selection/src/reference_picker.rs
mode: if temperature == 0.0 {
    PickMode::Lowest {
        best_worker: None,
        best_cost: f64::INFINITY,
        tie_count: 0,
    }
} else {
    // ...
    PickMode::Softmax { temperature, scratch }
},
```

Non-zero temperature samples a softmax over the costs, normalized by their range, so the value means the same thing whether costs are in the tens or the tens of thousands.

If this scorer is wrong for you, `worker-selection` exposes `WorkerScorer` and `WorkerPicker` traits: scorers add contributions to each candidate's cost, and one picker chooses the row.

## 4. Disaggregation: two handoffs, not one

![Time lanes comparing the bootstrap handoff, where decode runs alongside prefill, with the completed-result handoff, where decode waits](/imgs/blogs/nvidia-dynamo-deep-dive-3.webp)

[Prefill/decode disaggregation](/blog/machine-learning/model-serving/prefill-decode-disaggregation) splits the two phases into separate pools. The part the box diagrams skip is **when decode learns where the KV is**. Dynamo's prefill router handles two cases:

```rust
// lib/router/host/src/prefill_router/mod.rs
let (outcome, completion) = if let Some(bootstrap_info) = prepared.bootstrap_info {
    let completion = self.spawn_prefill_task(stream, tracker, prefill_phase_barrier);
    (
        PrefillOutcome::Bootstrap { bootstrap_info, /* ... */ },
        Some(completion),
    )
} else {
    drop(prefill_phase_barrier);
    match Self::consume_prefill_stream(stream, tracker, self.task_guard.clone()).await? {
        PrefillCompletion::Handoff { result, worker_link, completion } => {
            // ... bootstrap info may still arrive in the prefill result
        }
        PrefillCompletion::Terminal { output } => {
            (PrefillOutcome::Terminal { output }, None)
        }
    }
};
```

**Bootstrap.** The prefill worker advertises a host and port up front, and the router mints a `bootstrap_room` number. Both sides get it, so decode can start connecting while prefill is still computing. Prefill runs as a spawned background task.

**Completed.** Without that information, the router waits for prefill to return, then forwards the returned transfer parameters to the decode worker. Simpler, and the two phases are strictly sequential.

The room number has a small trick in it. With data parallelism, the engine derives the target rank from `room % dp_size`, so the router builds a random number that lands on the rank it already chose:

```rust
// lib/router/host/src/prefill_router/mod.rs
(Some(rank), Some(size)) if size > 0 => {
    // ...
    let max_quotient = (max_room - rank) / size;
    let quotient = random_room % (max_quotient + 1);
    quotient * size + rank
}
_ => random_room,
```

The most instructive comment in this module concerns what happens when the client hangs up:

```rust
// lib/router/host/src/prefill_router/handoff.rs
/// Dropping the observer detaches the task: client disconnects must not abort a
/// prefill whose KV transfer may still be needed by the decode worker.
pub(super) struct PrefillTask(JoinHandle<Result<PrefillOutput, PrefillError>>);
```

Blocks staged on a prefill worker are freed only when the decode side completes the transfer. Cancel the wrong half of that pair and GPU memory leaks. This is why `into_decode_request` sets `staged_kv_cleanup = true`: the decode leg is still delivered after the client is gone, purely to release memory.

The bytes themselves move over [NIXL](https://github.com/ai-dynamo/nixl), NVIDIA's transfer library, through each engine's own connector. Dynamo's job is the addressing and the lifecycle, not the copy.

There is also a bypass. **Conditional disaggregation** skips the remote prefill when it is not worth it. The default policy, `isl_bounding`, runs prefill locally on the decode worker only if the uncached part of the prompt is under 2,048 tokens **and** under 0.7 of the whole prompt. It is off by default.

## 5. KV offload: what happened to KVBM

If you learned Dynamo from 2025 material, you learned the **KV Block Manager (KVBM)**: a tiered cache spanning GPU, host, disk and object storage. It is gone. KVBM was deprecated in v1.5.0, and v1.7.0 stopped building its wheel and crates. In v1.8.0 the adapters refuse to start with it:

```python
# components/src/dynamo/vllm/args.py
if "DynamoConnector" in names:
    raise ValueError(
        "vLLM KVBM integration has been removed. Remove DynamoConnector "
        "(kvbm.vllm_integration.connector) from --kv-transfer-config."
    )
```

The TensorRT-LLM adapter does the same for `--connector kvbm`, on the reasoning that an explicit setting "must fail rather than silently disabling it". For vLLM, the adapter now wires up `lmcache`, `flexkv` and `nixl` connectors instead (our [LMCache deep dive](/blog/machine-learning/inference-frameworks/lmcache-kv-cache-layer-deep-dive) covers the first). SGLang brings HiCache.

The routing side of tiering stayed: the cost function still credits host and disk blocks separately, fed by whatever the engine reports.

## 6. Request migration: replaying what the client already saw

![Three frames showing delivered tokens replayed as part of the prompt on a second worker](/imgs/blogs/nvidia-dynamo-deep-dive-4.webp)

A worker dies 400 tokens into a 600-token answer. The naive retry re-sends the original prompt, and the client receives the first 400 tokens again, possibly different ones. Dynamo instead records every delivered token, appends them to the request's token IDs, and sends that longer prompt to another worker.

Not every failure qualifies. The list is explicit:

```rust
// lib/router/host/src/migration.rs
fn is_migration_eligible(reason: &ErrorReason) -> bool {
    matches!(
        reason.as_str(),
        "transport.cannot_connect"
            | "transport.disconnected"
            | "transport.connection_timeout"
            | "backend.cannot_connect"
            | "backend.disconnected"
            | "backend.connection_timeout"
            | "backend.response_timeout"
            | "backend.engine_shutdown"
            | "backend.stream_incomplete"
            | "backend.worker_unavailable"
            | "capacity.worker_overloaded"
    )
}
```

A companion list blocks migration for cancellations and pool-wide exhaustion, where retrying only adds load. The attempt budget counts the first dispatch too:

```rust
// lib/router/host/src/migration.rs
// Includes the initial dispatch; a migration limit of zero still permits one worker.
impl AttemptBudget {
    fn new(migration_limit: u32) -> Self {
        Self {
            remaining: u64::from(migration_limit) + 1,
            next: 0,
        }
    }
    // ...
}
```

The important number is the default of `--migration-limit`: **0**. Migration is off until you turn it on.

Even when on, some requests are excluded, because replaying tokens does not rebuild the engine's internal state:

```rust
// lib/router/host/src/migration.rs
if preprocessed_request.sampling_options.guided_decoding.is_some() {
    // ... warn
    retries_left = 0;
}
if preprocessed_request.sampling_options.n.unwrap_or(1) > 1 {
    // ... warn
    retries_left = 0;
}
```

The reason for the first is worth understanding. A structured-output backend advances its finite state machine only on newly generated tokens. Replayed tokens arrive as prompt, so the new worker's machine starts at the schema root and emits a second JSON object inside the first. A clean error is better than corrupt output.

The code also leaves a `TODO`: generated-token penalties and thinking-token budgets are not carried across. A migrated request with a repetition penalty may sample slightly differently after the switch.

Migration reacts to failures. To find a hung engine before a user does, there are canary health checks, which send a small real request after a period of inactivity. They are also opt-in, through `DYN_HEALTH_CHECK_ENABLED`.

## 7. The Planner: demand divided by capacity

![Replica count against demand as two step lines, for target utilization 1.0 and 0.7](/imgs/blogs/nvidia-dynamo-deep-dive-5.webp)

The Planner has a throughput path, which sizes pools from forecast demand, and a load path, which reacts to live queue state. The throughput arithmetic is one line:

```python
# components/src/dynamo/planner/core/throughput_scaling.py
def _replicas_for(self, demand_rps: float, engine_rps: float) -> int:
    return math.ceil(
        demand_rps / (engine_rps * self._config.throughput_target_utilization)
    )
```

The work is in `engine_rps`. A performance model, built from profiling data, answers: at this input length, output length and cache hit rate, how many requests per second can one worker take while staying under the TTFT target? Prefill and decode are sized separately, the first against TTFT and the second against inter-token latency.

At 18.2 requests per second per worker and a demand of 27, a target utilization of 1.0 gives 2 replicas and 0.7 gives 3. The default of 1.0 leaves no headroom for a burst while a new pod loads weights.

Read this branch before trusting the output:

```python
# components/src/dynamo/planner/core/throughput_scaling.py
if not sla_met:
    if self._config.throughput_require_eligible_capacity:
        # ... log and refuse to size from this estimate
        return None
    logger.warning(
        f"Prefill TTFT SLA not met: {ttft_ms:.1f}ms > {self._config.ttft_ms:.1f}ms"
    )
```

With the flag off, an unreachable latency target produces a warning **and a replica count anyway**. Adding replicas lowers queueing, but it cannot make one prefill faster. If your TTFT target is below what a single idle worker can do, the Planner will scale and you will still miss it.

## 8. The rest of the repository, briefly

- **Grove** is a separate Kubernetes operator for gang scheduling and startup order across multi-pod groups; Dynamo's operator drives it. A replica spread over four nodes is useless with three.
- **AISimulate** (formerly AIConfigurator) searches serving configurations offline, and a mocker engine lets the router and Planner run without GPUs.
- **Agent hints** travel in the `nvext` request field: `priority`, `strict_priority`, `osl` (expected output length) and `speculative_prefill`. An agent framework knows things about its next request that no router can infer.
- **ModelExpress**, a companion project, shortens cold starts by distributing weights between nodes. Its performance claims are NVIDIA's; we did not measure them.

## Four lessons from the source

**1. The feature that vanished.** KVBM appears in 2025 architecture diagrams and in the older release notes. A team copying a `DynamoConnector` config into v1.8.0 gets a startup error. That is the good outcome: the maintainers chose to fail loudly. Check the release table before upgrading across several minors.

**2. The retry that would corrupt JSON.** It is easy to assume that "replay the tokens" is a complete definition of state. Guided decoding shows it is not. Any state the engine builds only from generated tokens (grammar position, penalties, budgets) is lost on replay. If your product is mostly tool calls with strict schemas, migration protects less of your traffic than you think.

**3. The disconnect that must not cancel.** Cancelling everything when the client leaves is the obvious design, and in a disaggregated pipeline it strands memory on the prefill worker. The ownership rule is that the decode side releases the blocks, so the decode leg has to be delivered.

**4. The defaults that are off.** Cache-aware routing, request migration, health checks and conditional disaggregation all need to be switched on. A deployment that installs Dynamo and changes nothing gets round-robin with no retries. Audit the effective configuration, not the feature list.

## When to reach for Dynamo, and when not to

| Situation | Verdict |
| --- | --- |
| One GPU server, one model | Skip it. The engine alone is enough. |
| Several replicas, shared prompts or multi-turn sessions | Use KV routing. This is the cheapest win. |
| Long prompts that stall token streaming | Evaluate disaggregation, after measuring transfer cost. |
| Short prompts, long outputs | Cache routing buys little. Try a non-zero `decode_active_request_weight`. |
| Strict JSON everywhere | Do not count on migration. Retry at the client. |
| Traffic with daily swings and a TTFT target | Use the Planner, after profiling your own hardware. |

For how Dynamo compares with AIBrix, KServe and llm-d, see [LLM control planes](/blog/machine-learning/inference-frameworks/llm-control-planes-aibrix-kserve). To go further in the code, start at `worker_logit`: once you know what the router counts as load, most of its behavior follows.
