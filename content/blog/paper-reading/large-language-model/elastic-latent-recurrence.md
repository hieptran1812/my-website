---
title: "Elastic Latent Recurrence: one checkpoint, four depths, and what the one-loop tax really costs"
date: "2026-12-28"
description: "How NVIDIA trains a looped language model that matches a non-recurrent baseline at one loop and improves with more: the gated update, rank overrides, loop conditioning, and where the evidence is thin."
tags: ["paper-reading", "elastic-latent-recurrence", "looped-transformers", "recurrent-depth", "test-time-compute", "mixture-of-experts", "kv-cache", "nemotron", "large-language-model"]
category: "paper-reading"
subcategory: "Large Language Model"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "One Model to Loop Them All: Elastic Latent Recurrence for Language Models"
  authors: "Faisal Ladhak, Shantanu Acharya, et al. (NVIDIA)"
  venue: "arXiv 2026"
  url: "https://arxiv.org/abs/2610.12582"
---

> [!tldr]
> - **The goal.** One set of weights that can run its middle layers 1, 2, 3 or 4 times, so compute becomes a serving-time knob.
> - **The obstacle.** Looped models usually lose to a normal model of the same size when run once. The authors call this the **one-loop tax**.
> - **The recipe.** A gated state update, loop counts mixed inside each optimizer step, and per-loop conditioning.
> - **The headline.** At one loop, a 4B model lands 0.52 points under its baseline and a 30B-A3B model 1.04 points over it. Four loops add 7.25 and 4.75 points.
> - **The catch.** On their own 0.5B ablation, mixed-depth training still costs about 0.023 in one-loop loss against the *same architecture* trained at one loop. The gate pays that bill.

## 1. The one-loop tax

A **looped** (or latent recurrent) language model applies one shared block of layers several times. More loops means more compute per token and, hopefully, better answers, with no extra parameters and no extra generated tokens. That is attractive for deployment: it works like a reasoning-effort setting that never writes a chain of thought.

The problem is the cheapest setting. If a model at one loop is worse than a plain model of equal size, then every latency-sensitive request should go to the plain model, and you are back to maintaining two checkpoints. The paper cites Huginn scoring 34.9 on ARC-Easy against 46.4 for its fixed-depth baseline, even after 800B training tokens.

Picture a hybrid car that is only efficient when both motors run. Around town, where one motor would do, it burns more than an ordinary car. You would not buy it as your only vehicle. Elastic Latent Recurrence (ELR) asks what it takes to build the looped model you *can* use as your only one.

## 2. Three blocks, one of which repeats

![Figure 1 of Ladhak et al. (2026): Elastic Latent Recurrence, with input, shared recurrent and output blocks](/imgs/blogs/elastic-latent-recurrence-fig1.webp)

*Figure 1 from Ladhak et al. (2026). Only the middle block repeats. The input state is added back before every pass.*

The network is cut into an input block $\mathcal{I}$, a shared recurrent block $\mathcal{R}_\theta$ and an output block $\mathcal{O}$. Running $k$ loops traverses

$$
D_{\text{eff}}(k) = L_{\text{in}} + k\,L_{\text{rec}} + L_{\text{out}}
$$

layers, where $L_{\text{in}}$, $L_{\text{rec}}$ and $L_{\text{out}}$ are the layer counts of the three blocks. The big models use 52 layers split 14 / 24 / 14, so one loop is 52 layers and four loops are 124.

The important property is at $k = 1$: every layer runs exactly once. Parameters, time to first token and decode latency match an ordinary 52-layer model. Whether accuracy also matches depends entirely on training.

The input block produces a fixed vector $h_{\text{in}}$ per token. The state starts at $s_0 = h_{\text{in}}$, and each loop $i$ does three things:

$$
\tilde{s}_i = s_{i-1} + h_{\text{in}}, \qquad r_i = \mathcal{R}_\theta(\tilde{s}_i), \qquad s_i = \text{Update}(s_{i-1}, r_i, \tilde{s}_i).
$$

Re-adding $h_{\text{in}}$ keeps the original token information in view. The interesting choice is $\text{Update}$.

## 3. Adaptive delta: take a partial step

**The problem.** The obvious rules are *replace* ($s_i = r_i$) and *residual* ($s_i = s_{i-1} + r_i$). Replace throws away what you had. Residual adds a full-sized update every pass, so the state grows with depth. Either way, the same weights must behave well at whatever scale the previous loop left behind.

**The intuition.** Think of editing a draft after getting comments. You neither discard your draft for the reviewer's version nor staple their version to yours. You move part of the way toward their suggestion, further where you trust it and less where you do not.

**The math.** ELR moves from the old state toward the block's proposal by a learned step size:

$$
s_i = s_{i-1} + \beta_i \odot (r_i - s_{i-1}), \qquad \beta_i = \sigma(W_\beta \tilde{s}_i + b_\beta) \odot \text{softplus}(\gamma).
$$

Here $s_i, r_i, \beta_i \in \mathbb{R}^d$ for each token, $\odot$ is elementwise multiplication, $\sigma$ is the sigmoid, $W_\beta \in \mathbb{R}^{d\times d}$ and $b_\beta \in \mathbb{R}^d$ form a gate that looks at the current input, and $\gamma \in \mathbb{R}^d$ is a learned base rate per channel. The gate adds only $d^2 + 2d$ parameters, shared across loops, about 0.2% of the small models.

**A worked example.** All of $W_\beta$, $b_\beta$ and $\gamma$ start at zero, so initially $\beta = 0.5 \times 0.693 \approx 0.35$ on every channel.

![One adaptive-delta update on a four-channel state: each channel moves about 35% of the way from the old value to the proposal](/imgs/blogs/elastic-latent-recurrence-1.webp)

With $s_{i-1} = [1.0, -2.0, 0.5, 0.0]$ and $r_i = [3.0, -1.0, -1.5, 2.0]$, the new state is about $[1.69, -1.65, -0.19, 0.69]$. Training then makes the step differ by token and by channel.

In PyTorch-shaped code, the whole forward loop is short:

```python
import torch
import torch.nn.functional as F

def elr_forward(x, embed, input_block, rec_block, output_block,
                gate, gamma, k: int):
    """x: (batch, seq) token ids. gate: nn.Linear(d, d). gamma: (d,)."""
    h_in = input_block(embed(x))            # (batch, seq, d), fixed
    s = h_in                                # s_0
    base_rate = F.softplus(gamma)           # (d,)
    for _ in range(k):
        s_tilde = s + h_in                  # re-inject the input
        r = rec_block(s_tilde)              # proposed new state
        beta = torch.sigmoid(gate(s_tilde)) * base_rate
        s = s + beta * (r - s)              # partial step
    return output_block(s)
```

**Why it works, and when it might not.** The state is pulled toward the proposal and does not pile up, so it stays in a familiar range at any depth. Note that this is not a stability guarantee: $\text{softplus}(\gamma)$ can grow above one, and the paper imposes no explicit constraint. Related work such as [DeepLoop](/blog/paper-reading/large-language-model/deeploop-depth-scaling-looped-transformers) attacks looped-model stability through residual scaling instead.

On GPT-0.5B, adaptive delta is the only rule that matches the baseline at one loop, and it wins at every depth. The second-best rule, a fixed per-channel rate, trails by 0.006 to 0.007 in validation loss.

![Figure 4 of Ladhak et al. (2026): state update rules, and fixed-depth versus mixed-depth validation loss](/imgs/blogs/elastic-latent-recurrence-fig2.webp)

*Figure 4 from Ladhak et al. (2026). Left: update rules. Right: each row is a training depth, each column an evaluation depth.*

## 4. Mixing loop counts inside each step

**The problem.** A model trained at one fixed depth is good at that depth and poor elsewhere. In the heatmap above, the model trained with five loops scores 1.603 at five loops and 4.107 at one. To be elastic, a model has to see several depths. The simple way is to draw $k$ uniformly for each step. It improves $k > 1$ but leaves one loop 0.0225 worse in loss than the baseline.

**The intuition.** An athlete who trains sprints on Monday and marathons on Tuesday gets two alternating signals, and each day partly undoes the other. Mixing both in every session forces one technique that serves both.

**The mechanism.** For each microbatch a majority loop count is drawn and shared across data-parallel ranks. A small rotating group of ranks ignores it and runs one loop. Gradients are averaged before the optimizer step, so one-loop and deep-loop signals land in the *same* update.

![One-loop rank override: ten data-parallel ranks over five microbatches, with one rotating rank forced to a single loop](/imgs/blogs/elastic-latent-recurrence-2.webp)

**The math.** With maximum loop count $K$ and override fraction $f$, the probability that an example runs one loop, and the mean loop count, are

$$
p_1 = \frac{1}{K} + \left(1 - \frac{1}{K}\right) f, \qquad \bar{k} = f + (1-f)\,\frac{K+1}{2}.
$$

The big models use $K = 4$ and $f = 0.10$, so $p_1 = 0.25 + 0.75 \times 0.10 = 0.325$ and $\bar{k} = 0.1 + 0.9 \times 2.5 = 2.35$.

**Is it just more weight on one loop?** No, and the paper checks this. With $p_1 = 0.32$ fixed, three sampling schemes give the same marginal distribution over $k$ and differ only in grouping:

| Sampling at $p_1 = 0.32$ (GPT-0.5B) | Step time | Loss at $k=1$ | Loss at $k=5$ |
| --- | --- | --- | --- |
| Synchronized, weighted | 1.00× | 1.6871 | 1.6316 |
| Synchronized, 15% override | 1.00× | 1.6830 | 1.6273 |
| Independent per rank | 1.36× | 1.6774 | 1.6194 |
| Non-recurrent baseline | n/a | 1.6852 | n/a |

The more depths share an update, the lower the loss at *every* $k$. Independent sampling is best but the step waits for the slowest rank. The override gets part of that benefit for free.

The visible limitation is diminishing returns. An example reaches loop $j$ only if $k \ge j$, so loops two, three and four appear in 67.5%, 45% and 22.5% of mixed-depth examples.

## 5. Loop conditioning and the late schedule

**Telling the block where it is.** Without a signal, the shared block applies the same function on every pass and cannot know whether this is the first of four or the last of two. ELR gives it progress $\tau_i = i/k$ and budget $\kappa = k/K$:

$$
c_i = \text{MLP}\big([\varphi(\tau_i);\, \varphi(\kappa)]\big),
$$

where $\varphi$ is a sinusoidal embedding. The vector $c_i$ modulates each recurrent and output layer, in the style of AdaLN and FiLM: it scales and shifts the normalized input, adds a gated low-rank correction, and rescales the output. From the second loop on it also rescales the adaptive-delta step. All of it can be precomputed at inference, since it depends only on $(i, k)$.

**Paying for loops late.** Mixed-depth training is expensive. If a fraction $\rho$ of the training tokens uses it, total compute relative to the baseline is about

$$
(1-\rho) + \rho\,\frac{D_{\text{eff}}(\bar{k})}{D_{\text{eff}}(1)}.
$$

For the 4B layout, $D_{\text{eff}}(2.35) = 28 + 2.35 \times 24 = 84.4$ layers, a ratio of 1.62. Mixing for the last quarter only ($\rho = 0.25$) gives $0.75 + 0.25 \times 1.62 = 1.16$. So the looped model costs about 16% more to train instead of 62% more.

The neat trick is at the switch. All conditioning heads are added with **zero initialization**, so modulation starts as the identity, the first loop reproduces the one-loop checkpoint exactly, and later loops initially leave the state unchanged. The model starts from a function it already knows at every $k$.

On GPT-0.5B, delaying to the 75% mark keeps 84% of the five-loop improvement. Adding conditioning leaves one-loop loss unchanged (1.6748 to 1.6739) and lowers five-loop loss by 0.022, at the price of 6.34% more parameters.

## 6. Two ways to make loops cheaper

**Route replay (MoE only).** In a mixture of experts, each layer has a router that picks which experts process each token. Looping re-runs those routers on every pass. Replay computes the choice on loop one and reuses it, like keeping your seat assignment for the whole conference.

The assumption is only partly true. By loop four, tokens keep just 53% of their first-loop experts, although aggregate expert usage barely moves (cosine 0.978). Still, the routed output with stale routes has cosine 0.767 to the fresh one, against 0.227 for a control that hands each token another token's routes.

In practice the ten-task average at four loops is unchanged (70.90 versus 70.83), and mixed-depth update time drops 11.7%. Inference forward time drops only 1.2%, because expert dispatch and computation remain.

**Last-loop KV caching.** A looped model normally keeps a separate attention cache per loop. In the 4B model, three of six attention layers sit in the recurrent block, so four loops need 3 + 3 × 4 = 15 layer caches instead of 6.

![Attention KV cache at four loops: per-loop caching stores 15 layer caches, last-loop caching stores 6](/imgs/blogs/elastic-latent-recurrence-3.webp)

That is 7.5 GiB against 3.0 GiB per 128K-token request. Keeping one cache that each loop overwrites means a loop-$i$ query reads earlier tokens' *final-loop* keys and values. It needs no retraining. On Koi-4B at four loops it costs up to 3.0 points on the accuracy benchmarks, with AA-Omniscience non-hallucination going up instead.

## 7. Results

The matched experiments compare two hybrid models (Gated DeltaProduct, attention and feed-forward layers) with non-recurrent baselines trained on the same data and token budget. These runs use the late schedule and **no** loop conditioning. Scores are ten-task averages from MMLU to HumanEval.

| Model | Tokens | Baseline | $k=1$ | $k=2$ | $k=3$ | $k=4$ |
| --- | --- | --- | --- | --- | --- | --- |
| GDP-Hybrid-4B | 1T | 65.65 | 65.13 | 70.85 | 72.08 | 72.38 |
| GDP-Hybrid-30B-A3B | 300B | 65.04 | 66.08 | 70.22 | 70.40 | 70.83 |

Two loops capture 79% of the total gain at 4B and 87% at 30B-A3B. At one loop, individual tasks move in both directions: the 4B model trails by 5.3 points on GSM8K and leads by 5.2 on MATH-500.

**Koi-4B** is the full recipe: 7T pretraining tokens (the second half mixed-depth), context extension to 256K, supervised fine-tuning, then 200 RL steps.

![Figure 3 of Ladhak et al. (2026): Koi-4B index estimate and relative output tokens by loop count](/imgs/blogs/elastic-latent-recurrence-fig3.webp)

*Figure 3 from Ladhak et al. (2026). Scores are from the authors' harness, not official Artificial Analysis results.*

Its estimated Artificial Analysis Intelligence Index goes 18, 26, 28, 29 across one to four loops. One loop is level with Qwen3.5-4B.

The surprising part is the right panel. With more loops the model writes **less**: output tokens fall by 21.8%, 29.5% and 32.7%. Latent depth seems to substitute for some explicit reasoning. That also softens the latency bill. At two loops each token costs about 1.36× but rollouts are 0.78× as long, so decode time per rollout rises about 6%. At four loops it is 2.06× and 0.67×, about 1.4×.

For the 4B matched model measured with vLLM on one H100, four loops cost 2.33× the time to first token and 2.06× the per-token latency. Three loops get 96% of the accuracy gain at 1.87× TTFT.

## 8. Critique

**What is strong.** The baselines are matched in parameters, data and horizon, which most looped-model papers do not manage. The ablations isolate one choice at a time and include the failures. Every ELR model trains with its baseline's optimizer settings. Route replay and last-loop KV are cheap, concrete and measured.

**"No one-loop tax" depends on the reference point.** The ablation numbers, read together, say something the abstract does not.

![One-loop validation loss on GPT-0.5B: baseline, the ELR architecture trained only at one loop, and mixed-depth ELR](/imgs/blogs/elastic-latent-recurrence-4.webp)

The ELR architecture trained only at $k=1$ reaches 1.660, well below the 1.685 baseline, although both run each layer once. The mixed-depth model reaches 1.683. So the gate buys about 0.025, and elasticity gives back about 0.023. The authors do note that the gate helps even without recurrence. The practical claim still holds: you lose nothing against the model you would otherwise ship. But a gated model trained at one loop appears to be better than both, and no downstream result tells us by how much at 4B.

There is a second detail. These ablations omit input re-injection. With it, the same default configuration scores 1.6858 at one loop, a hair *above* the 1.6852 baseline. That is parity, not a win.

**The late-schedule comparison is confounded.** The paper says delayed mixed-depth training with conditioning beats mixed-depth training from scratch (1.6147 versus 1.6273 at five loops). But the from-scratch model has no conditioning and therefore 6.34% fewer parameters. The missing arm is conditioning from scratch. Without it, we cannot separate "late is better" from "conditioning is better".

**Smaller gaps.**

- No benchmark result comes with multiple training seeds, so a 0.5 or 1.0 point difference at one loop is hard to interpret.
- Koi-4B has no matched non-recurrent baseline. Its one-loop parity is against other people's models, on the authors' harness.
- Latency was measured on the unconditioned 4B model, then used to reason about Koi-4B, which carries 155.6M extra conditioning parameters.
- Returns flatten after two loops. The authors suggest this follows from deep loops being rarely sampled, and say they have not tested reweighting.

**What would change my mind.** Two runs. First, the gated architecture trained only at $k=1$ at 4B scale, evaluated on the ten tasks: if it matches ELR at $k=1$, the tax is really gone, and not just hidden behind the gate. Second, conditioned mixed-depth training from scratch: if it still loses to the late schedule, the scheduling claim stands.

## 9. When to reach for this

ELR makes sense when one deployment must serve both cheap and careful requests and memory is the constraint, such as an on-device 4B model that cannot be swapped for a 30B one. It is less compelling if you only ever serve one depth: then a fixed-depth model is better at that depth, as the diagonal of the heatmap shows. And if you already have a one-loop checkpoint, the late schedule is the cheapest experiment to try first, because zero-initialized conditioning means you start from exactly what you had.

## References

- Faisal Ladhak, Shantanu Acharya, et al., [One Model to Loop Them All: Elastic Latent Recurrence for Language Models](https://arxiv.org/abs/2610.12582), arXiv:2610.12582, 2026.
- [Looped Transformers: depth without parameters](/blog/machine-learning/large-language-model/looped-transformers-depth-without-parameters)
- [DeepLoop: why looped Transformers need their own residual scaling rule](/blog/paper-reading/large-language-model/deeploop-depth-scaling-looped-transformers)
- [The Nemotron model family timeline](/blog/machine-learning/frontier-models/nemotron-model-family-timeline)
