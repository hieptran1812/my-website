---
title: "Radix and hierarchical caching for multi-turn agents"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "What a coding agent's 80,000-token conversation asks of SGLang's prefix cache: when a hit really counts on a sliding-window model, where the memory goes, and who should prefill first at 32 users."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "sglang", "prefix-caching", "radix-cache", "hierarchical-cache", "chunked-prefill", "scheduling", "sliding-window-attention", "h200", "llm-inference"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

A coding agent reads a file, thinks, runs a test, and sends you the output. That message is short: in the workload we care about here, 753 tokens. But the model answering it needs to have read everything that came before, and by then the conversation is 80,000 tokens long. If the server forgot the conversation between turns, it would reread all 80,000 tokens to use 753 new ones.

Those are the numbers of the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), whose serving track closed on 2026-11-19. Teams patched SGLang to serve Muse Spark Open on eight H200s, at 1, 4, 16 and 32 conversations at once. Most of the attention went to kernels. This post is about the part that decides how much work the kernels are given at all.

![Two strips on one token scale: 80,753 tokens computed without a cache, against a thin sliver of 753 new tokens when the earlier conversation is reused](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-1.webp)

The diagram above is the mental model. Think of a long phone call with a friend. Without memory, they'd ask you to repeat the whole call before every reply. With memory, you just say the next sentence. The cache is that memory, and the sliver on the right is the next sentence.

## 1. The conversation is the workload

When a transformer reads a token, each attention layer saves two vectors for it, a key and a value. Later tokens look back at them. This store is the KV cache. A token's key and value depend only on the tokens before it, so two requests that start with the same tokens get the same entries. Compute them once, and the second request can start where the first left off.

How much does that save? The challenge published a floor for each prefill shape: the least time one GPU needs to move the bytes or do the math. I scaled those floors to the whole conversation. A 16,384-token chunk costs 5,663.4 µs on each of the 46 sliding-window layers. On each of the 16 full-attention layers it costs between 5,518.4 µs with nothing cached and 9,847.7 µs with 65,536 tokens cached. An 80,000-token first turn takes five chunks, the last one partial:

$$348.8 + 366.1 + 383.4 + 400.8 + 369.1 = 1{,}868 \text{ ms}$$

A later turn has 753 new tokens on top of 80,000 cached ones: $46 \times 257.0 + 16 \times 496.7 = 19{,}769$ µs, or 19.8 ms. So a hit is worth about 94 times less prefill work.

Two warnings about these numbers. They are floors, not measurements. Across the scored loads, SGLang's own kernels took about 3.2 times the floor (387,404 µs against 121,862 µs). And I interpolated between published shapes, so read them as scale, not prediction.

SGLang finds the shared prefix with a radix tree. Each edge holds a run of tokens, each path from the root spells a prefix, and nodes point at the saved cache slots. I won't rebuild that here, because [prefix sharing, radix trees and copy-on-write](/blog/machine-learning/inference-engineering/prefix-sharing-radix-trees-and-copy-on-write) does it from scratch. For a multi-turn agent the tree is mostly one long branch per conversation, and each turn extends its tip.

A cache is less forgiving than it sounds, though. It matches tokens, not meaning. If your agent framework writes a fresh timestamp near the top of the system prompt, everything after that timestamp is new. The conversation looks the same to you and is a stranger to the tree.

## 2. A hit needs two things on this model

This part surprised me. On most models, "the tokens match" is the whole test. On Muse Spark Open it's only half.

The model mixes two layer types. Full layers look back at the whole conversation. **Sliding** layers look back at only the last 2,048 tokens. Keeping old sliding-layer entries is a waste if you only ever move forward, so a server may drop them. But suppose you want to resume from the middle. The next token on a sliding layer needs the 2,048 tokens before *that point*, and they may be gone.

![A token axis with two rows of cache: full layers filled everywhere, sliding layers filled only near the end, so resuming at the end works and resuming at token 60,000 fails unless a tail was kept there](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-2.webp)

SGLang handles this by giving each tree node more than one part. At `a55ab7d5`, the originally announced base, the unified radix cache holds a "full" part and a "sliding window" part, and each has its own test for a usable match. [The sliding-window test](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/mem_cache/unified_cache/components/swa.py) walks down the path and counts unbroken sliding cache. Whenever it meets a gap, the count drops to zero. A node is a valid place to resume only when the count is back up to the window size.

Here's the rule as a toy. It's illustrative code, not SGLang's, and it runs as is:

```python
# Illustrative toy, not SGLang's code: one token path, a full-KV row and a window row.
WINDOW = 2048

def usable_prefix(cached, prompt, window_live):
    """cached, prompt: token lists. window_live[i]: sliding KV still held for token i."""
    match = 0
    for a, b in zip(cached, prompt):
        if a != b:
            break
        match += 1
    # Resume point r needs sliding KV for the last WINDOW tokens before it.
    for r in range(match, 0, -1):
        if all(window_live[max(0, r - WINDOW):r]):
            return match, r
    return match, 0

history = list(range(80_000))                       # first turn, now cached
turn = history + [-1] * 753                         # append a tool result
stamped = history[:500] + [-2] + history[501:] + [-1] * 753   # one early token edited
branch = history[:60_000] + [-3] * 753              # retry from token 60,000

tail_only = [i >= 80_000 - WINDOW for i in range(80_000)]
with_mark = [live or 60_000 - WINDOW <= i < 60_000
             for i, live in enumerate(tail_only)]

for name, prompt, live in [("append", turn, tail_only),
                           ("early edit", stamped, tail_only),
                           ("branch, tail only", branch, tail_only),
                           ("branch, extra tail", branch, with_mark)]:
    match, resume = usable_prefix(history, prompt, live)
    print(f"{name:19s} match={match:6d} resume={resume:6d} "
          f"prefill={len(prompt) - resume:6d}")
```

```
append              match= 80000 resume= 80000 prefill=   753
early edit          match=   500 resume=     0 prefill= 80753
branch, tail only   match= 60000 resume=     0 prefill= 60753
branch, extra tail  match= 60000 resume= 60000 prefill=   753
```

Look at the third line. 60,000 tokens match, the full layers still hold every one of them, and the server recomputes all 60,753 anyway. The fourth line fixes it by keeping one extra window of sliding cache at the branch point.

What does that extra window cost? On one GPU each layer stores 2 key-value heads of 64 numbers, for keys and values, at one byte each: 256 bytes per token per layer. So a kept window is $2{,}048 \times 46 \times 256 = 24.1$ MB per GPU. That's cheap insurance against 60,000 tokens of prefill, if you know where the branch will be.

A plain append-only conversation never needs it. Agents that retry a step, or fan out several attempts from one shared history, do.

## 3. What a cached conversation weighs

Now fill the GPU. One 80,000-token conversation needs:

- **Full layers:** $80{,}000 \times 16 \times 256 = 327.7$ MB per GPU.
- **Sliding layers, one live window:** 24.1 MB per GPU.

That's about 352 MB. At 32 conversations it comes to 11.3 GB per GPU, for the target model alone. The drafter keeps a cache too, which I leave out here.

11.3 GB sounds easy on a 141 GB card, even after weights. But the server doesn't know your conversations in advance. It splits its cache memory into two pools at startup, one for full layers and one for sliding layers. In SGLang the split is set by `swa_full_tokens_ratio`, and [its fallback is 0.8](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/arg_groups/fields/schedule.py): for every 100 tokens of room in the full pool, make room for 80 in the sliding pool. The challenge's launch command didn't set it.

![Two stacked bars of cache memory per GPU for 32 conversations: with the default ratio, sliding layers take 24.1 GB beside 10.5 GB of full-layer cache, while one live window each needs only 0.8 GB](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-3.webp)

Let's price one token of full-pool capacity at that ratio:

$$16 \times 256 + 0.8 \times 46 \times 256 = 4{,}096 + 9{,}421 = 13{,}517 \text{ bytes}$$

About 70% of the cache memory goes to the sliding pool. For 32 conversations of 80,000 tokens, or 2.56 million tokens, that's 34.6 GB. The live windows need 0.77 GB of the 24.1 GB set aside for them.

The default isn't silly. A ratio near one is safe when prompts are short, because then most of the prompt sits inside the window anyway. It also leaves room for the extra resume points from the last section. But at 80,000 tokens the window is 2.6% of the conversation, and the same 34.6 GB at a ratio of 0.1 would hold 6.56 million tokens instead of 2.56 million.

You can't push the ratio to the bare minimum either. A prefill chunk writes sliding cache for all its new tokens before the old ones can go, so the pool needs a chunk plus a window of slack, 18,432 tokens here, on top of the live windows. SGLang's scheduler checks this before admitting a request, and will cut a chunk short when the sliding pool is tight.

[The winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) used a small sliding-window pool for the contest. In a later test with a 1M-token context limit and 48 users, its full pool held 6.10 million tokens, where stock held 1.92 million. The cache-hit gauge followed: 0.822 against 0.529. Those settings differ from the contest's, so don't carry the numbers over. The direction does carry: past some context length, capacity turns directly into skipped work.

## 4. The second shelf: host memory

Sooner or later the GPU pool fills up. With a plain radix cache, the least recently used conversation is thrown away. For an agent that's an unlucky rule. The conversation that has been quiet longest may just be waiting for a slow test suite, and it's about to come back.

The launch command includes `--enable-hierarchical-cache`, which SGLang calls HiCache. It adds a second shelf in the server's ordinary memory. The defaults at that commit are a host pool up to twice the size of the device pool, shrunk if the machine lacks memory, and a "write-through" policy that copies new entries to the host as they're created. (The final spec set `--hicache-size 160` explicitly.) When the GPU copy is evicted, the tree keeps the node and remembers the host copy.

![Two shelves of conversation blocks: the GPU pool on top, a host pool twice as wide below; an evicted conversation is copied back up in about 8 ms instead of being recomputed in at least 1,868 ms](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-4.webp)

Is fetching really cheaper than recomputing? One conversation is 352 MB per GPU. SGLang's own test of the opposite direction, GPU to host, reached 43.3 GB/s on an H200. If the return trip runs at about that speed, which is my assumption, copying back takes 8.1 ms. Recomputing takes at least 1,868 ms. The gap is more than 200 times, so even a much slower link would win easily.

This also means the sliding-window rule reaches down to the second shelf. The match test accepts a node whose window lives only on the host, because the copy will be restored before use. A resume point can survive eviction.

## 5. One copy per token

Copying to the host is cheap per byte. It can still be expensive per *copy*, and that gap was one of the clearest serving wins to come out of the contest.

The cache on this model uses a page size of one: every token gets its own slot, wherever there's space. That's good for matching, since a hit can end at any token. The host write-back, though, worked page by page. At page size one, it issued a separate copy for every token.

![Nine token cells with host slots 100 to 103, 250 to 251 and 7 to 9: one copy per token gives nine copies, merging adjacent slots gives three](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-5.webp)

It's like moving house by carrying one book per trip. The distance is the same, and you spend the day on the stairs. The fix, merged into SGLang as [#52465](https://github.com/sgl-project/sglang/pull/52465) on 2026-12-03, looks at the destination slots and merges neighbors into one copy. It also moves up to 4,096 tokens per round, where the old code moved 64.

The pull request reports 32K tokens on an H200, on a synthetic cache with page size one: 267 ms before, 92 ms after. With 64-token pages the old code needed only 96 ms. So the bytes were never the problem.

Here's a check on the scale. The author reports that stock stalled for about 0.65 s per 79K-token prefix on Muse Spark. That's $0.65 / 79{,}000 = 8.2$ µs per token. The synthetic test gives $0.267 / 32{,}768 = 8.1$ µs per token, with very different bytes per token. When the cost follows the token count and ignores the byte count, you're paying for trips.

The stall hurt because the scheduler's own thread launched these copies. While it was busy, it couldn't pick the next batch for anyone.

![Throughput gain of the write-back fix at 1, 4, 16 and 32 conversations: from roughly 6 percent at one conversation to about 14 percent at sixteen and thirty-two](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-7.webp)

On eight H200s with agent conversations of about 79K tokens, throughput per GPU rose by 5.5% to 7.0% with one conversation and by 13.6% to 14.2% with 32, in two runs each. The 90th-percentile wait on a first turn dropped 14% to 16%. A patch that touches no model kernel at all did that.

## 6. Who goes first when 32 conversations share a node

The cache decides how much prefill is left. The scheduler decides when it happens, and prefill competes with everyone who is already receiving tokens.

Two settings shape this. `--chunked-prefill-size 16384` caps the new tokens in one forward pass, so an 80,000-token first turn becomes five passes. And in the stock scheduler, [prefill goes first](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/managers/scheduler.py): if any prefill work can run, it runs, and decoding waits. Mixing the two in one batch is available but off by default.

So chunking alone doesn't protect running conversations. An unfinished prompt still counts as prefill work, and its next chunk is picked before decoding gets a turn. Five chunks run back to back, and by the floors above everyone else is frozen for at least 1.9 s.

![Two schedules on one time axis: first come first served finishes the short turn at 1,888 ms along with the long one, while shortest prefill first finishes it at 353 ms and leaves the long turn unchanged; running decodes wait throughout](/imgs/blogs/radix-and-hierarchical-cache-for-multi-turn-agents-6.webp)

Now add a third party: a 753-token turn that arrives just behind the big one. The default policy is first come, first served. The long prompt fills each 16,384-token chunk completely, so the short turn only fits in the last, partial one. Here's that situation as a small simulator, again illustrative, built only on the published floors:

```python
CHUNK = 16_384

def chunk_ms(ctx, tokens):
    """Floor for 62 layers, scaled from the challenge's 16,384-token shapes."""
    full = 5.5184 + (9.8477 - 5.5184) * ctx / 65_536     # ms, 16 full layers
    return (46 * 5.6634 + 16 * full) * tokens / CHUNK

def run(short_first, long=80_000, short=753):
    t, done, waiting = 0.0, 0, True
    while done < long:
        room = CHUNK - short if (waiting and short_first) else CHUNK
        n = min(room, long - done)
        rides = waiting and n + short <= CHUNK
        t += chunk_ms(done, n) + (19.77 if rides else 0.0)
        done += n
        if rides:
            waiting, short_done = False, t
    return short_done, t

for name, flag in [("fcfs", False), ("shortest first", True)]:
    s, l = run(flag)
    print(f"{name:15s} short turn {s:6.0f} ms   first turn {l:6.0f} ms")
```

```
fcfs            short turn   1888 ms   first turn   1888 ms
shortest first  short turn    353 ms   first turn   1888 ms
```

The short turn finishes five times sooner and the long one loses nothing, because the total work is the same and the last chunk had room to spare. SGLang ships this idea at that same commit as `shortest-prefill-first`, marked experimental. It sorts by *uncached* tokens, which is why it needs the prefix cache: without a match, a 753-token turn looks like an 80,753-token one.

It isn't free of danger. If short turns keep arriving, a long prompt keeps giving up part of its chunk. And neither policy helps running decodes. For that there's `prefill_decode_interval`, which forces a number of decode passes after each prefill. It is off by default.

Now scale it up. If 32 first turns arrive together, that's $32 \times 1.868 = 59.8$ s of prefill at the floor, and somebody is last in line. Later turns are gentle by comparison: 32 of them add up to 24,096 tokens, or two chunks. Most of the scheduling pain in this workload sits at the start of conversations.

The scoring made this delicate. Throughput was read at [a fixed interactivity](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score), and time to first token could be at most twice stock's at each load. Holding prefills back to protect decoding improves one number and spends the other.

## 7. Two ways this goes wrong

### 1. The chunk shorter than the window

The winning build's notes describe a prefill cut into pieces, where one middle piece was shorter than 2,048 tokens. The sliding-layer cache that later chunks read came out wrong. Nothing crashed, and the answers were just a bit worse. Their fix was a floor: never cut a continuing chunk shorter than the window. It's an easy bug to create if you write a scheduler that trims chunks to fit short turns in, like the one above.

### 2. The quiet server that lost its memory

In a 48-user agent run described in the same notes, reserved GPU memory crept up by about 19 GiB over 50 minutes, leaving about 1 GiB free. The cause was varied tensor shapes leaving unused blocks behind. The author's guard checks free memory every 64 steps. For cache planning, the lesson is that you can't hand every free byte at startup to the KV pool.

## 8. When this matters, and when it doesn't

- **Tune it** when conversations are long and turns are short. At 80,000 tokens and 753 new ones, a miss costs about 94 hits.
- **Check your prompts first.** No cache setting helps if the client rewrites something near the top of each request. Log the matched length per turn, and look for conversations where it suddenly drops.
- **Lower the sliding ratio** when context is many times the window, but keep a chunk plus a window of slack.
- **Skip the host shelf** when everything fits on the GPU. Write-through still pays for the copies, and you'd never read them.
- **Leave scheduling alone** at one conversation at a time. There's nobody to be unfair to.

> **On the board**
>
> **Moves:** the serving track, mostly at 16 and 32 conversations, where cache space and prefill order are contested. The kernel boards never see any of this, though `muse_prefill_layer` times the exact shape a cache hit leaves behind.
>
> **Lever:** keep more of each conversation, bring it back cheaply, and stop short turns queueing behind first turns. The one part with a public before-and-after, the write-back fix, gave about 14% at 32 conversations.
>
> **Rule fence:** you may reuse the KV cache of a shared prefix, but replaying cached *outputs* gets a run removed. Patches must be lossless: the cache stays FP8, sliding layers keep all 2,048 tokens, and full layers attend to the whole context. They touch only `python/sglang/`, use at most 2 GB more memory per GPU than stock, and keep time to first token within 2× stock's.

## Further reading

- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104), the paper that introduced RadixAttention.
- [Prefix caching and RadixAttention](/blog/machine-learning/model-serving/prefix-caching-and-radixattention), for hit-rate math and production monitoring.
- [SGLang at the pinned commit, from scheduler to kernel](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel), for where these pieces sit in a request's life.
- [GQA head packing and a paged FP8 cache with page size one](/blog/machine-learning/gpu-kernel-engineering/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one), for what page size one costs the attention kernel.
