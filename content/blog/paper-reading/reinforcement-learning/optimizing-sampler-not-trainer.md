---
title: "Optimizing the Sampler, Not the Trainer: Why Training-Inference Mismatch Lives in the Gradient"
date: "2026-12-18"
description: "A close reading of Tufa Labs' argument that a quantized rollout sampler is the real policy in LLM RL, why Score Centering only fixes the last layer, and how trainer-side quantization plus Residual Resets restore on-policy gradients."
tags: ["paper-reading", "reinforcement-learning", "rl-for-llms", "training-inference-mismatch", "score-centering", "residual-resets", "quantization-aware-training", "grpo", "kv-cache-quantization", "policy-gradient"]
category: "paper-reading"
subcategory: "Reinforcement Learning"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Optimizing the Sampler, Not the Trainer"
  authors: "Juan Garcia Giraldo, Matteo Santelmo, Gregory Leleytner, Oscar Alessandro Tazza"
  venue: "Tufa Labs Research, December 2026"
  url: "https://tufalabs.ai/research/optimizing-the-sampler/"
---

> [!tldr]
> - **The claim.** In LLM reinforcement learning, the fast quantized engine that samples rollouts is the policy you actually deploy. The bf16 trainer is only a differentiable stand-in for it, so training-inference mismatch is a *biased surrogate gradient*, not an off-policy problem.
> - **The mechanism.** Score Centering, the current best loss-level fix, is exactly a straight-through swap of the trainer's logits for the sampler's. It corrects the output distribution but still backpropagates through the trainer's drifted hidden states. Residual Resets push the same swap into the middle of the network.
> - **Why it matters.** On Qwen2.5-0.5B with an NVFP4 sampler, plain policy gradient collapses GSM8K accuracy to 4.3%, Score Centering caps out about 10 points low, and resets match the exact quantized on-policy run (56.2% vs 54.9%).
> - **The surprising part.** Low output KL is not the target. Runs that recover full reward keep a *higher* KL than collapsed ones; what they share is a gradient cosine near 1.
> - **The practical recipe.** On Qwen3-8B with an INT4 KV-cache sampler, emulating INT4 KV in the trainer cuts the needed resets from about 12 (48 GiB per step) to 1 (4 GiB per step).
> - **Where it stops.** Everything is synchronous RL at identical weights. Asynchronous staleness, multi-node replay and automatic layer selection are left open.

The source is a research blog post that reads like a tight workshop paper. Every number below comes from it; where I extrapolate, I say so.

## The problem: two stacks, one set of weights

Modern RL post-training for language models runs two engines. A high-throughput inference engine (vLLM, SGLang) generates rollouts. A training framework (Megatron, FSDP) recomputes log-probabilities on those rollouts and takes gradient steps. The authors call the sampler $\mu_\theta$ and the trainer $\pi_\theta$. Both hold the same weights $\theta$, yet they assign different probabilities to the same tokens, because the sampler runs quantized weights, a 4-bit KV cache, split-KV attention and batch-dependent reduction orders, while the trainer runs a clean bf16 forward pass.

If you have read our [on-policy vs off-policy guide](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide), the reflex is to call this off-policy data and reach for importance weights. The post's first move is to split that diagnosis in two:

- **Weight staleness** ($\theta_{\text{old}} \neq \theta$): asynchronous RL samples from an older checkpoint. This really is off-policy.
- **Execution mismatch** ($\pi_\theta \neq \mu_\theta$ at the same $\theta$): the rollouts are perfectly on-policy *for the sampler*, which is the model you evaluate, deploy, and sample the next batch from.

Existing recipes either make the sampler compute like the trainer (batch-invariant kernels), paying in throughput, or patch the loss with truncated importance sampling or Score Centering. Nobody had asked whether the patched loss still yields a gradient pointing where the *sampler* would improve.

## Contributions

1. **A reframing**: the sampler is the policy; the trainer is a surrogate for its gradient.
2. **A derivation** that Score Centering is a straight-through swap of the final logits, leaving a Jacobian mismatch $J^\pi_t - J^\mu_t$.
3. **Residual Resets**, the same swap applied to the residual stream at chosen depths.
4. **Evidence** on a toy with an observable sampler gradient, on Qwen2.5-0.5B (NVFP4), and on Qwen3-8B (INT4 KV, SGLang to Megatron).
5. **A cost trade-off**: with trainer-side quantization, one reset is nearly enough.

## Method

![Figure 1 from Garcia Giraldo et al. (2026), Tufa Labs: Score Centering swaps only the final logits straight-through, while Residual Resets apply the same replacement to the residual stream after intermediate blocks](/imgs/blogs/optimizing-sampler-not-trainer-fig1.webp)

The diagram above is the whole method at a glance: on the left the trainer borrows only the sampler's output distribution; on the right it also borrows the sampler's hidden states, so the layers above are differentiated where the sampler actually was.

### Score Centering is a logit swap

**The problem.** Write $s_v = \nabla_\theta \log \pi_\theta(v)$ for the trainer's score of token $v$ at one decoding step, with $v$ ranging over the vocabulary $V$. Rollouts come from the sampler, so the natural baseline is the score averaged under the sampler, $\bar{s} = \sum_v \mu_\theta(v)\, s_v$. When $\pi_\theta = \mu_\theta$, the classic score-function identity makes $\bar{s} = 0$. Under mismatch it is not zero, and the plain policy gradient picks up a drift term $\mathbb{E}_{\mu}[A]\,\bar{s}$ that is independent of reward: the model gets pushed in a fixed direction whenever the average advantage $A$ is nonzero.

**The intuition.** Think of a compass that is slightly magnetized. Every reading includes a fixed pull toward the magnet, regardless of where north is. Score Centering subtracts the average pull.

**The math.** Using the centered score $s_{y_t} - \bar{s}$ for the sampled token $y_t$ splits the expected update cleanly:

$$
\mathbb{E}_{\mu_\theta}\!\left[A\,(s_{y_t} - \bar{s})\right] = \underbrace{\mathbb{E}_{\mu_\theta}[A]\;\mathbb{E}_{\mu_\theta}[s_{y_t} - \bar{s}]}_{\text{drift} \,=\, 0} + \underbrace{\mathrm{Cov}_{\mu_\theta}(A,\, s_{y_t})}_{\text{signal}}
$$

The post then shows what this does mechanically. Write the trainer's log-probability through its logits $z^\pi_{t,v}$ as $\log \pi_\theta(v) = z^\pi_{t,v} - \log \sum_w e^{z^\pi_{t,w}}$. The log-normalizer's gradient is identical for every $v$, and the sampler probabilities sum to one, so it cancels in $s_{y_t} - \bar{s}$:

$$
A\,(s_{y_t} - \bar{s}) = \sum_{v \in V} \underbrace{A\left(\mathbf{1}[v = y_t] - \mu_\theta(v)\right)}_{\text{sampler logit gradient}} \; \underbrace{\nabla_\theta z^\pi_{t,v}}_{\text{trainer backward pass}}
$$

The first factor is exactly what an ordinary policy gradient on the sampler would put on its logits. The second factor is the trainer's backward pass. So Score Centering is equivalent to the straight-through replacement

$$
\tilde{z}_{t,v} = z^\pi_{t,v} + \mathrm{sg}\!\left(z^\mu_{t,v} - z^\pi_{t,v}\right),
$$

where $\mathrm{sg}(\cdot)$ is stop-gradient: identity forward, zero backward. The forward pass sees the sampler's logits $z^\mu_{t,v}$; the backward pass is the trainer's untouched.

**A worked example.** Take a three-token vocabulary. The sampler gives probabilities 0.60, 0.30, 0.10; the trainer gives 0.50, 0.35, 0.15. Token *a* is sampled with advantage $A = +1$.

![Worked example: Score Centering on a 3-token vocabulary, comparing the plain trainer logit gradient with the score-centered one](/imgs/blogs/optimizing-sampler-not-trainer-1.webp)

Plain policy gradient on the trainer puts $(+0.50, -0.35, -0.15)$ on the logits. Score Centering puts $(+0.40, -0.30, -0.10)$, which is precisely the sampler's own gradient. The difference $(+0.10, -0.05, -0.05)$ is the drift it removes. But notice what has not changed: both vectors are then multiplied by $\nabla_\theta z^\pi$, the trainer's Jacobian.

**Where it breaks.** The trainer's logit Jacobian $J^\pi_t = \partial z^\pi_t / \partial \theta$ is evaluated on the trainer's own hidden activations, which have drifted away from the sampler's. Compared with an ideal differentiable sampler with Jacobian $J^\mu_t$, the only error left after Score Centering is $J^\pi_t - J^\mu_t$. And because that Jacobian is a product of $L$ per-block derivatives, each linearized at its input hidden state $h_{\ell-1}$, a small per-layer discrepancy compounds with depth.

### Two kinds of alignment

The post names what a faithful surrogate needs:

- **Numerical alignment**: the trainer runs the same arithmetic constraints as the sampler, for example the same KV-cache quantization, so each block computes the same function.
- **Hidden-activation alignment**: the trainer's activations equal the sampler's, so each block's Jacobian is evaluated at the exact state the sampler visited.

Identical kernels collide with hardware reality. Training is compute-bound; decoding is memory-bandwidth-bound, and continuous batching plus split-KV attention change reduction order with batch composition. Batch invariance means switching off exactly the optimizations that make rollouts, the wall-clock bottleneck, fast. The cheap middle ground is quantization-aware training (QAT): emulate the sampler's *intentional* quantization format in the trainer with straight-through rounding. That aligns the largest source of per-layer error without touching inference kernels. It does not align kernel-level noise.

### Residual Resets

**The problem.** Even with QAT, tiny per-block differences accumulate across 36 layers, and Score Centering fixes only the top.

**The intuition.** A surveyor on a long traverse accumulates small angular errors and periodically re-anchors to a known benchmark. Residual Resets are benchmarks for the residual stream.

**The mechanism and math.** During rollout generation the sampler records its residual stream $h^\mu_\ell$ after selected blocks $\ell$. In the training forward pass, the trainer overwrites its own state straight-through:

$$
h_\ell \leftarrow h_\ell + \mathrm{sg}\!\left(h^\mu_\ell - h_\ell\right)
$$

Block $\ell + 1$ now runs forward, and is differentiated, at exactly $h^\mu_\ell$. Gradients still flow through all earlier blocks via the identity path, so every parameter gets updated. Score Centering is the special case of a reset applied only at the logits, and MoE Rollout Routing Replay (R3) is the discrete special case that replays only router choices. The concurrent Sampler Replay paper by Aghajohari et al. arrives at the same mechanism independently.

![Schematic: relative activation error between trainer and sampler grows with depth; a reset after layer 15 zeroes it, and resetting every layer keeps it flat](/imgs/blogs/optimizing-sampler-not-trainer-2.webp)

Without resets, error climbs with depth; one reset zeroes it and the climb restarts; resetting every layer pins it flat. In code it is a few lines:

```python
def forward(self, x, sampler_resid=None, reset_layers=()):
    h = self.embed(x)
    for i, block in enumerate(self.blocks):
        h = block(h)
        if sampler_resid is not None and i in reset_layers:
            # forward sees the sampler's state; backward is the identity
            h = h + (sampler_resid[i] - h).detach()
    return self.lm_head(self.norm(h))
```

**Where it breaks.** Resets correct the *point* of linearization, not the *function*. If the trainer's block computes something different (bf16 weights where the sampler used NVFP4), its Jacobian is still the wrong one even at the right input. And every reset layer costs one hidden vector per token, shipped from the sampler to the trainer.

## Experiments and results

### A toy where the true gradient is visible

On a production engine the sampler is not differentiable, so you cannot measure how wrong a trainer update is. The authors build a setting where you can: a 4-layer, width-32 Transformer trained with GRPO on 5-digit addition, where the sampler injects multiplicative noise $\tilde{x} = x + s\,U \cdot \mathrm{sg}(x)$ into activations. Because the noise is the only difference, running the trainer with the same noise gives the exact sampler gradient, and so does replaying the sampler's residuals. In this toy, numerical and activation alignment are an exact either-or.

![Figure from Garcia Giraldo et al. (2026), Tufa Labs: toy runs at noise 0.1, showing sampler and trainer reward, per-token KL, and the cosine between each method's update and the sampler's own gradient](/imgs/blogs/optimizing-sampler-not-trainer-fig2.webp)

The cosine panel carries the story. Score Centering lifts the step-0 cosine from 0.70 to 0.88, but it decays over training and the run settles in a worse basin. Score Centering plus resets holds the cosine near 1 for all 4,000 steps and reaches the same 0.99 ceiling reward as the on-policy runs. KL and MSE penalties that pull the trainer toward the sampler close roughly half the reward gap at best, and strong penalties shrink KL only by collapsing the policy. A noise sweep in the appendix shows the mismatch self-correcting up to $s = 0.05$; from $s = 0.1$ up, only resets hold.

### Qwen2.5-0.5B with an NVFP4 sampler

Next, real quantization: GRPO on GSM8K, sampler linear weights rounded to NVFP4, both models in one PyTorch process so precision is the only difference. 700 steps, 64 prompts by 8 rollouts, learning rate ${10^{-6}}$, resets after all 24 blocks, 4 seeds.

![Figure from Garcia Giraldo et al. (2026), Tufa Labs: GSM8K test accuracy, trainer vs sampler residual-stream difference, and gradient cosine for each method on Qwen2.5-0.5B with an NVFP4 sampler](/imgs/blogs/optimizing-sampler-not-trainer-fig3.webp)

| Sampler / trainer, method | Gradient cosine | GSM8K test accuracy |
| --- | --- | --- |
| Initial model, before RL | n/a | 29.4% |
| NVFP4 / bf16, plain PG | collapses | 4.3% |
| NVFP4 / bf16, Score Centering | 0.81 falling to 0.49 | about 10 points below the rest |
| NVFP4 / NVFP4 (QAT, exact on-policy) | 1.00 | 54.9% |
| NVFP4 / bf16, Residual Resets | 0.90 to 0.94 | 56.2% |
| NVFP4 / bf16, SC + resets | 0.90 to 0.94 | 55.3% |

Under Score Centering the activation mismatch grows from 18% to 22%, driving the cosine decay. Resets stop short of cosine 1 because each block still differentiates through bf16 weights, yet about 0.9 is enough to land within seed variance of the exact on-policy run.

### Qwen3-8B across SGLang and Megatron

The realistic test: Qwen3-8B-Base on Big-Math, SGLang sampler with an INT4 KV cache, Megatron trainer, Score Centering on in every run, 400 steps, 5 seeds.

| Sampler / trainer | Step-0 grad cosine | Train reward | MATH-500 |
| --- | --- | --- | --- |
| bf16 KV / bf16 KV (reference) | 0.997 | 0.785 | 0.816 |
| INT4 KV / bf16 KV | 0.664 | 0.653 | 0.668 |
| INT4 KV / INT4 KV (QAT) | 0.783 | 0.720 | 0.731 |
| INT4 KV / bf16 KV + all-layer resets | 0.912 | 0.740 | 0.750 |
| INT4 KV / INT4 KV + all-layer resets | 1.000 | 0.741 | 0.745 |

QAT alone adds 6.7 points of train reward and 6.3 of MATH-500 over plain Score Centering. All-layer resets add more, and once they are on, the bf16 and INT4 trainers are indistinguishable. The remaining gap to the bf16 KV reference is information lost to 4-bit KV, not trainer misalignment.

![Figure from Garcia Giraldo et al. (2026), Tufa Labs: relative MSE between trainer and INT4 KV sampler residual streams after each layer of Qwen3-8B, for a bf16 KV trainer and an INT4 KV trainer](/imgs/blogs/optimizing-sampler-not-trainer-fig5.webp)

The per-layer profile explains the next result. A bf16 KV trainer is already off by 0.27 after layer 0, and an INT4 KV trainer closes most of that. There is also a spike at layer 16 driven by a handful of tokens, spaces after `=`, `<` or `==` in math, about 5 in 10,000 tokens, which account for over 90% of that layer's mismatch. Resetting after layer 15 removes them, which is why L15 is the single most valuable reset.

### How many resets do you need?

![Cost of Residual Resets on Qwen3-8B: replay data per step and KV pool left for 1, 4, 12 and 35 reset layers](/imgs/blogs/optimizing-sampler-not-trainer-3.webp)

Each reset layer stores one 4096-dimensional bf16 vector per token, 8 KiB. All 35 layers is 280 KiB per token, about 140 GiB per step, and in the authors' simple implementation it leaves only 34% of SGLang's KV pool for active sequences.

![Figure from Garcia Giraldo et al. (2026), Tufa Labs: training dynamics of Qwen3-8B against the number of reset layers, for bf16 KV and INT4 KV trainers](/imgs/blogs/optimizing-sampler-not-trainer-fig4.webp)

With a bf16 KV trainer, every extra reset helps up to about 12, which together add 0.225 to the step-0 cosine and 0.083 to MATH-500, at 48 GiB per step. A single reset recovers roughly half. With an INT4 KV trainer, one reset at L15 moves the cosine from 0.783 to 0.887, train reward from 0.720 to 0.734, and MATH-500 from 0.731 to 0.742, and more resets barely move reward. That is 4 GiB per step, 12 times less than the bf16 trainer needs.

**What is load-bearing and might not transfer.** The L15 choice is specific to INT4 KV on Qwen3-8B; NVFP4 weights spread error evenly across depth, so one reset likely would not suffice there. All runs drop std normalization and the KL term. And the 8B sampler-gradient reference is itself Megatron with all-layer resets and straight-through INT4 rounding (SGLang cannot backpropagate), so the INT4 trainer's 1.000 cosine is partly true by construction.

## Critique

**What is strong.** The reframing is right: importance weights cannot, even in principle, fix a gradient computed at the wrong activations. The logit-swap derivation is short, exact, and points straight at the generalization. The toy makes the true sampler gradient observable instead of arguing about it. And "cosine near 1, not low KL" is a diagnostic teams can adopt today.

**What is weak.** The LLM runs are small: 4 to 5 seeds, at most 700 steps, one model family, math rewards only. Step-0 cosine intervals at 8B are wide (0.664 ± 0.248), so the reward and MATH-500 columns carry more weight. Reset overhead is measured in a naive KV-pool implementation. And the economic baseline is missing: how much rollout throughput does INT4 KV buy here? Without it, we cannot tell whether "fast sampler plus QAT plus one reset" beats "slower bf16 sampler" in reward per GPU-hour.

**What ablation is missing.** Reset placement is chosen by inspecting the error profile; a learned or automatic choice, and a random-layer control at equal budget, would show how much the L15 insight matters. Truncated importance sampling is mentioned but never run as a baseline at 8B.

**What would change my mind:** if an asynchronous pipeline with weight staleness showed that resets interact badly with stale activations (replaying $h^\mu$ computed under $\theta_{\text{old}}$ into a trainer at $\theta$), or if a throughput-matched comparison showed the bf16-sampler baseline reaching the same reward faster, the practical case would weaken even though the gradient argument would stand.

## What I'd build with this

These are my extrapolations, not claims from the post.

- **Gradient-cosine monitoring**: periodically compare the applied update with an all-layer-reset reference on a small batch, to catch silent drift before reward plateaus.
- **Error-profile-driven reset placement.** Measure per-layer relative MSE at step 0, as the authors do, and place a budget of $k$ resets greedily at the largest jumps.
- **Compressed replay**: ship an int8 or low-rank delta $h^\mu_\ell - h^\pi_\ell$ instead of the full bf16 vector.
- **Pairing with [batch-invariant sampling](/blog/machine-learning/inference-engineering/sampling-numerics-determinism-and-batch-invariance) only where it is cheap**, for example at prefill, while leaving decode kernels fast.

## References

- Garcia Giraldo, J., Santelmo, M., Leleytner, G., and Tazza, O. A. *Optimizing the Sampler, Not the Trainer.* Tufa Labs Research, December 4, 2026. https://tufalabs.ai/research/optimizing-the-sampler/
- Marek, M. and Ryabinin, M. *Score Centering Stabilizes Off-policy Reinforcement Learning.* arXiv:2609.20807 (2026). https://arxiv.org/abs/2609.20807
- Aghajohari et al. *Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards.* arXiv:2611.41862 (2026). https://arxiv.org/abs/2611.41862
- Ma, W. et al. *Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers* (R3). arXiv:2510.11370 (2025). https://arxiv.org/abs/2510.11370
- He, H. and Thinking Machines Lab. *Defeating Nondeterminism in LLM Inference* (2025). https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- On this blog: [On-Policy vs Off-Policy RL: A Practical Decision Guide](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide), [Group Sequence Policy Optimization](/blog/paper-reading/reinforcement-learning/group-sequence-policy-optimization), [Sampling numerics, determinism and batch invariance](/blog/machine-learning/inference-engineering/sampling-numerics-determinism-and-batch-invariance), [Inkling FP4 inference on NVIDIA and AMD](/blog/paper-reading/large-language-model/inkling-fp4-inference-nvidia-amd)
