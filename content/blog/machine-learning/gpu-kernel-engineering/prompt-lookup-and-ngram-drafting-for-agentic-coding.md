---
title: "Prompt Lookup and N-gram Drafting for Agentic Coding"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A coding agent spends much of its output repeating text it has just read. This post shows how to turn that repetition into free draft tokens, why SGLang's stock n-gram mode misses most of it, and how to combine copies with the fixed DFlash drafter without changing a single output probability."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "speculative-decoding", "prompt-lookup", "n-gram", "dflash", "sglang", "agentic-coding", "llm-inference", "h200"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

Watch a coding agent fix a bug. It reads a file. Then it writes an edit, and the edit begins by quoting the lines it wants to replace. Then it writes them again with one word changed. An 816-billion-parameter model has just worked hard, token by token, to produce text that was already sitting in its own prompt.

**Prompt lookup** is the obvious response. Look at the last few tokens the model wrote. If the same tokens appeared earlier in the conversation, guess that what followed then will follow now. The guess needs no neural network. It is a string search.

![A history strip and an output strip share four highlighted tokens, and the tokens that followed them in the history are copied into the draft slots](/imgs/blogs/prompt-lookup-and-ngram-drafting-for-agentic-coding-1.webp)

The diagram above is the mental model. The model has written `def load(path`, and that phrase already exists in a file it read. We copy the next seven tokens as a draft. The target model checks them all in one pass, keeps the first three, and supplies its own `5` where the file said `3`. Four tokens came out of one step instead of one.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) made this idea matter. Its serving track, which closed on November 19, fixed the learned drafter: DFlash with its released weights. One door was left open. As first announced, other drafting could use "only the requests themselves: prompt lookup and n-grams from the conversation." The final rules asked only that patches be lossless. This post looks back at what was behind that door.

## Why coding agents repeat themselves

**Rule of thumb: count how much of the output already exists in the input. That fraction is your budget.**

The challenge described its traffic as agentic coding turns: 753 new tokens arriving on an 80K-token conversation, with exactly 220 tokens to generate. So every turn has about 364 tokens of context for each token of output. Much of that context is tool output, and tool output is what the next message tends to quote.

| What the agent writes | Where the text already is | Copyable? |
| --- | --- | --- |
| The "old text" half of an edit | The file it just read | Almost all of it |
| The "new text" half | The same file, a few tokens changed | Long runs between the changes |
| A repeated shell command or path | Its own earlier tool call | Often whole lines |
| A quoted error message | The test log | Yes, once it starts |
| A new plan or explanation | Nowhere | No |

If speculation itself is new to you, start with [draft and verify](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify). The copying method comes from Apoorv Saxena's [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding) (November 2023). He reported 2x to 4x speedups on input-grounded tasks, measured on Mistral-7B on one A100 with greedy decoding and no other drafter. In the multi-turn chat test, he noted a very high gain for coding in the second turn, "because there is lots of code copying."

Do not carry those numbers over. His baseline produced one token per step. Here, stock SGLang already ran DFlash, so copying had to beat a good drafter on the steps where it was used.

## The stock n-gram mode forgets the prompt

**Rule of thumb: before you tune a cache, check what gets written into it.**

SGLang already ships an n-gram mode, `--speculative-algorithm NGRAM`. It sounds like the answer. Reading [the worker at `a55ab7d5`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/speculative/ngram_worker.py), the originally announced base, shows it is a different tool.

The mode keeps a **trie**, a tree of token sequences, on the CPU. After each verify step, `_update_ngram_corpus` inserts the last 18 tokens of each request (18 is the default `max_trie_depth`). Nothing is inserted when a prompt is first processed. A comment in the code says the authors tried it, saw "not much difference", and left it out.

![A long conversation with two coverage lanes: the stock corpus covers only generated text, while prompt lookup covers the whole request](/imgs/blogs/prompt-lookup-and-ngram-drafting-for-agentic-coding-2.webp)

Compare the two lanes. The stock corpus knows what the model *wrote*, plus the final few tokens before it began. The 2,000-line file that arrived as a tool result is invisible. For the workload in this challenge, that is the wrong half of the conversation.

There are three more mismatches:

- **It is an alternative, not an add-on.** One flag selects one algorithm, so `NGRAM` runs instead of `DFLASH`. Using both takes a patch.
- **The trie is shared by all requests.** One user's output can become another user's draft. The output stays correct, but the challenge limited extra drafting to n-grams "from the conversation". The safe reading was one history per request.
- **It waits on the CPU.** Under overlapped scheduling, the worker copies the previous step's accepted tokens to the host before it can match. It also turns off mixed prefill and decode batches.

## How long should the match be?

**Rule of thumb: a short match finds more copies, a longer match usually finds better ones, and a bad copy costs you a good draft.**

Match on a single token and you will always find something. The last token was a comma? There are thousands of commas. Match on 32 tokens and you are nearly certain, but you had to write 32 tokens the slow way first, and each edit restarts that wait.

The toy below makes the trade visible. It builds a fake tool result with four similar functions, then an edit turn that quotes one and rewrites it. It is a constructed example with a greedy target and simple regex "tokens", so read the shape and not the values.

```python
# Illustrative toy on a CPU: exact-match copy drafting on a constructed edit turn.
# "Tokens" are regex pieces, not the model's tokenizer; the target is assumed greedy.
import re

tok = lambda s: re.findall(r"\w+|\s+|[^\w\s]", s)

tool_output = "".join(f'''
def load_{n}(path, retries=3):
    for attempt in range(retries):
        try:
            with open(path) as handle:
                return parse_{n}(handle.read())
        except OSError:
            log.warning("retry %s", path)
    return None
''' for n in ("users", "orders", "prices", "events"))
start = tool_output.index("\ndef load_prices")
old = tool_output[start:tool_output.index("\ndef load_events")]
new = old.replace("retries=3", "retries=5").replace("return None", "raise LoadError(path)")
turn = ("The price loader hides failures, so I will raise instead of returning nothing.\n"
        "<old>" + old + "</old>\n<new>" + new + "</new>\n")

def copy_draft(seq, n, k=7):
    """The k tokens after the latest earlier occurrence of the last n tokens."""
    end = len(seq)
    for e in range(end - 1, n - 1, -1):          # e = one past the earlier match
        if seq[e - n:e] == seq[end - n:]:
            period = end - e                      # overlap: continue the pattern
            return [seq[e + j % period] for j in range(k)]
    return []

def replay(n, fallback):
    seq, target = tok(tool_output), tok(turn)
    done = steps = hits = drafted = accepted = 0
    while done < len(target):
        draft = copy_draft(seq, n)
        if draft:
            good = 0
            while good < 7 and done + good < len(target) and draft[good] == target[done + good]:
                good += 1
            hits, drafted, accepted = hits + 1, drafted + 7, accepted + good
            commit = good + 1
        else:
            commit = fallback                     # tokens a non-copy step commits
        seq += target[done:done + commit]
        done, steps = done + commit, steps + 1
    return steps, hits, accepted / max(drafted, 1)

print("target tokens:", len(tok(turn)))
for fallback in (1, 3):
    base = -(-len(tok(turn)) // fallback)
    print(f"fallback commits {fallback}: {base} steps without copies")
    for n in (1, 2, 4, 8, 16, 32):
        s, h, a = replay(n, fallback)
        print(f"  match {n:2d}: {s:3d} steps, {h:2d} copies, {a:.0%} of copied drafts accepted")
```

Running it with Python 3 prints:

```console
target tokens: 199
fallback commits 1: 199 steps without copies
  match  1:  91 steps, 71 copies, 22% of copied drafts accepted
  match  2:  75 steps, 32 copies, 56% of copied drafts accepted
  match  4:  80 steps, 19 copies, 89% of copied drafts accepted
  match  8:  91 steps, 18 copies, 86% of copied drafts accepted
  match 16: 108 steps, 15 copies, 87% of copied drafts accepted
  match 32: 136 steps, 11 copies, 82% of copied drafts accepted
fallback commits 3: 67 steps without copies
  match  1:  71 steps, 59 copies, 25% of copied drafts accepted
  match  2:  42 steps, 24 copies, 73% of copied drafts accepted
  match  4:  40 steps, 18 copies, 92% of copied drafts accepted
  match  8:  44 steps, 18 copies, 83% of copied drafts accepted
  match 16:  47 steps, 15 copies, 85% of copied drafts accepted
  match 32:  54 steps, 11 copies, 78% of copied drafts accepted
```

The `fallback` number stands for whatever happens on a step with no copy. A value of 1 means no other drafter. A value of 3 imitates a learned drafter that commits three tokens per step.

![Verify steps against match length: matching on one token is worse than not copying, two to four tokens is the low region, and longer matches slowly give the gain back](/imgs/blogs/prompt-lookup-and-ngram-drafting-for-agentic-coding-3.webp)

Look at the first point. With a drafter behind it, matching on one token takes **71 steps, against 67 with no copying at all**. The copies pushed out better drafts. The same setting without a drafter looks like a clear win: 91 steps against 199. A lookup tuned alone will be tuned wrong for a system that already has DFlash, so log accepted tokens for copied rows and drafted rows separately.

The toy bottoms out at four tokens, where acceptance also peaks. The published [winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) requires 16. Its code gives the reason: in offline trace simulation, "shorter matches add hits that are rarely accepted." Two things push a real system longer than the toy. Four functions make a small haystack, and 80,000 tokens hold many more false friends. The second reason is subtler, and it is about randomness.

## Copies and sampling do not mix evenly

**Rule of thumb: a copy bets everything on one token, so it can never be accepted more often than the target's own confidence in that token.**

A greedy target either agrees with a draft or does not. A sampled target rolls dice. Standard speculative sampling accepts a proposed token $x$ with probability $\min(1, p(x)/q(x))$, where $p$ is the target's distribution and $q$ is the drafter's. The [acceptance and rejection post](/blog/machine-learning/speculative-decoding/speculative-decoding-token-acceptance-rejection-sampling) derives why this leaves the output distribution exactly equal to $p$.

A copy has no distribution. It names one token and is certain. That makes it a **point mass**: $q(x) = 1$, and zero everywhere else. So a copied token is accepted with probability $p(x)$. On rejection, we sample from $p$ with $x$ removed. The output is still exactly $p$. A wrong copy costs speed, never correctness.

The chance that a drafted position is accepted, averaged over the draft, is the overlap between the two distributions:

$$
A = \sum_v \min\big(p(v),\, q(v)\big).
$$

![Three panels of target and proposal bars with their overlap shaded: a certain copy reaches 60 percent, a matching drafter 100 percent, a mediocre drafter 70 percent](/imgs/blogs/prompt-lookup-and-ngram-drafting-for-agentic-coding-5.webp)

Take a target that puts 0.6, 0.3 and 0.1 on three tokens. The copy names the best one and is accepted 60% of the time. A drafter with the same three probabilities is accepted **every** time, because sampling from $q$ is sampling from $p$. Even a drafter that is visibly wrong, with 0.3, 0.5 and 0.2, overlaps by ${0.3 + 0.3 + 0.1 = 0.7}$ and still beats the copy.

So under sampling, a copy is only a good idea where the target itself is nearly certain. In the middle of a long verbatim quote, it usually is. The first tokens of a real edit are precisely where the model is choosing between old and new. A long match is a cheap test for "we are inside a quote", and that is worth more than extra hits.

This also gives a simple break-even point. If each copied token survives with the same probability $c$, a block of 7 drafts commits on average

$$
E(c) = \sum_{i=0}^{7} c^i = \frac{1 - c^8}{1 - c}.
$$

| Per-token acceptance $c$ | Tokens committed per step |
| --- | --- |
| 0.50 | 1.99 |
| 0.70 | 3.14 |
| 0.74 | 3.50 |
| 0.90 | 5.70 |
| 0.95 | 6.73 |
| 1.00 | 8.00 |

The winning build reported 3.48 tokens per step at 48 users. Against a drafter at that level, copies must survive at about 74% per token just to break even. Below that, hits are losses.

## Putting the copy inside the DFlash step

**Rule of thumb: replace the draft, not the machinery around it.**

DFlash proposes a [block of 7 tokens at once](/blog/machine-learning/large-language-model/dflash-block-diffusion-speculative-decoding), and the target verifies 8 rows: the last committed token plus those 7. The least invasive way to add copies is to let DFlash run, then overwrite its rows for the requests that have a match.

![DFlash drafts for two requests, a match test overwrites the first request's cells with a copy and leaves the second alone, then one verify pass checks both](/imgs/blogs/prompt-lookup-and-ngram-drafting-for-agentic-coding-4.webp)

The published winning build does this, crediting pjmullin3's follow-up build and notnitsuj's earlier sampled prompt lookup. The shape of the block never changes. That matters, because the verify pass is a recorded CUDA graph, and graphs need fixed shapes. A batch can mix copied rows and DFlash rows freely.

Three details decide whether it works.

**Where the history lives.** Each request's tokens could be kept in a list on the CPU, but then every step would pay a round trip. The build keeps one integer per KV cache slot on the GPU, holding the token that filled the slot. A request already knows its slots, so it already knows its history. A prefix found in the [radix cache](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents) brings its tokens along for free. At four bytes per slot, the 6.10 million cached tokens that build reported cost 24.4 MB, which is nothing on a 141 GB GPU.

**What the search costs.** Checking every position of an 80,000-token request reads a slot number and a token, 8 bytes in total, for each position. That is 640 KB per request and 20.5 MB for 32 requests. At the [H200's 4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/), the floor is ${20.5\,\text{MB} / 4.8\,\text{TB/s} \approx 4.3}$ µs per step. The real cost is higher, because scattered reads never reach full bandwidth. It is still tiny beside a pass through the whole model, so brute force on the GPU needs no suffix tree.

**What the proposal says.** The verify code reads DFlash's $q$ to decide acceptance. If you overwrite the tokens and leave the old $q$ in place, the acceptance test uses the wrong odds, and the output distribution drifts. Nothing crashes. The point mass has to be written in the same operation as the tokens.

One more small thing makes logs and tables cheap. When the match overlaps the text being matched, as in `=====` or a column of `0, 0, 0,`, the copy runs off the end of the known tokens. Taking the index modulo the distance between the match and the end continues the pattern. The toy's `% period` does exactly that.

## What a copy is worth over a whole turn

**Rule of thumb: speedup follows the slow part of the turn, not the exciting part.**

Suppose a fraction $f$ of the tokens in a turn are committed by perfect copy steps, 8 at a time, and the rest go through a drafter at 3.48. Steps add up, so the average is a harmonic one:

$$
\text{tokens per step} = \frac{1}{(1-f)/3.48 + f/8}.
$$

| Share of tokens copied | Tokens per step | Steps for 220 tokens | Gain |
| --- | --- | --- | --- |
| 0% | 3.48 | 63.2 | none |
| 10% | 3.69 | 59.6 | 6% |
| 25% | 4.05 | 54.3 | 16% |
| 50% | 4.85 | 45.4 | 39% |
| 75% | 6.04 | 36.4 | 74% |

This is a ceiling, for three reasons. Copies are not always perfect. The 3.48 is an outside anchor: it comes from the separate AgentX sweep, on a build that already had copies. And the copied quarter was probably the *easy* quarter for DFlash too. A drafter that can see the prompt also finds a verbatim quote easy, so removing those steps leaves it the hard ones.

The drafter has already run by the time the copy lands, so a copy raises tokens per step but does not shorten the step. Skipping would only help when every row in the batch hits, because the drafter runs the batch together. Making the drafter cheaper is a [separate job](/blog/machine-learning/gpu-kernel-engineering/dflash-in-sglang-making-the-drafter-faster-without-changing-it).

## Should a copy be longer than seven tokens?

**Rule of thumb: extra draft rows are free only if their experts are already being read.**

A learned drafter is stuck with its block size. A copy is not. If a quote runs for 60 tokens, why stop at 7? For attention, longer blocks are nearly free, as the [verify-block post](/blog/machine-learning/gpu-kernel-engineering/speculative-verify-blocks-8-token-causal-decode-attention) shows. In a mixture-of-experts model, attention is not the whole bill.

Each token picks 8 of 256 experts. If routing were uniform, $m$ tokens would touch ${256\,(1 - (31/32)^m)}$ distinct experts, and each distinct expert's weights must be read from memory.

![Four grids of 256 experts: one user lights 57 at block 8, 102 at block 16 and 163 at block 32, while 32 users light nearly all 256 at block 8](/imgs/blogs/prompt-lookup-and-ngram-drafting-for-agentic-coding-6.webp)

At one user, going from 8 rows to 32 raises the experts read from 57 to 163. That is almost three times the weight traffic, paid even when the copy dies at token three. At 32 users, 8-row blocks already touch essentially all 256, so longer blocks read no new weights. They cost arithmetic instead.

So long copies look cheapest when the server is busy. But they need new graph shapes, more memory for each captured graph, and a mixed batch where one row wants 32 slots and its neighbours want 8. The published build stayed at 8.

Real routing is skewed, so true counts are lower.

## Two ways to get this wrong

### 1. The stale proposal

You overwrite the draft tokens but forget the proposal probabilities. A greedy test passes, because greedy checks only compare tokens. Under sampling, a copied token that DFlash rated at 0.1 gets accepted as if it had been a rare lucky draw, at up to ten times the honest rate. Test with a distribution check on many samples from a fixed prompt, not with a string comparison. The winning build reports passing a chi-square test on its copied output.

### 2. The helpful neighbour

You share one history across all users because the hit rate goes up. It does, and the outputs are still exact. But timing now depends on what other people wrote: a fast answer tells you that someone else's text matched. Keep the history per request. A shared system prompt still works, because each request sees it as its own prefix.

## When to reach for this, and when not to

Reach for copy drafting when:

- outputs quote their inputs: code edits, extraction, summaries with citations, repeated tool calls;
- decoding is greedy or low temperature, or the quotes are long and verbatim;
- you have no trained drafter;
- your drafter is fixed and you can still reach the step between draft and verify.

Leave it out when:

- outputs are mostly new prose, where matches are rare and wrong;
- temperature is high and matches are short, so the point mass throws away overlap;
- the real bottleneck is prefill. A copy does nothing for time to first token, which the serving track capped at twice stock.

## On the board

> **On the board.** *Moves:* the serving track only, through tokens committed per verify step. It helps the [throughput-at-interactivity score](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score) because fewer steps per turn means both faster streams and more turns per second. *Lever:* a per-request token history on the GPU, a long exact match (16 in the published winning build), seven copied tokens written over DFlash's, and a point-mass proposal in the same write. *Rule fence:* patches had to be lossless, so every draft still faces the exact accept test. The draft model path and any external n-gram corpus were fixed or refused as launch flags.

## Further reading

- [Saxena, Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding), the original short function and its measurements.
- [SSSD: Simply-Scalable Speculative Decoding](https://arxiv.org/abs/2411.05894), n-gram matching combined with hardware-aware draft lengths.
- [SGLang at the pinned commit](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel), for where the draft and verify calls sit in the scheduler loop.
