---
title: "DeepLoop: why looped Transformers need their own residual scaling rule"
date: "2026-12-25"
description: "A walk through DeepLoop: how weight sharing turns one parameter update into R writes and R reads, why that moves the DeepNorm exponent from 1/4 to 1/2, and how far the experiments support it."
tags: ["paper-reading", "deeploop", "looped-transformers", "deepnorm", "residual-scaling", "weight-sharing", "recurrent-depth", "initialization", "large-language-model"]
category: "paper-reading"
subcategory: "Large Language Model"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "DeepLoop: Depth Scaling for Looped Transformers"
  authors: "Shuzhen Li, Yifan Zhang, Jiacheng Guo, Quanquan Gu, Mengdi Wang"
  venue: "arXiv 2026 (v2)"
  url: "https://arxiv.org/abs/2607.13491"
---

> [!tldr]
> - **The problem.** A looped Transformer runs the same $K$ blocks for $R$ rounds. DeepNorm, the standard recipe for training very deep Post-LN Transformers, assumes every layer owns its weights. A loop breaks that assumption.
> - **The claim.** One shared update is *written* by $R$ visits and *read back* by the same $R$ visits. If the visits agree with each other, the first-order stability bound grows by a factor of $R$.
> - **The fix.** Change one exponent: $\alpha=(2N)^{1/2}$ and $\beta=(8N)^{-1/2}$, where $N=KR$ is the unrolled depth. DeepNorm uses ${1/4}$.
> - **The evidence.** Neutral at $R=1$, lower validation loss at every $R \ge 3$, and ARC-AGI-1 two-vote accuracy up from 36.50% to 39.75% on a Hierarchical Reasoning Model.
> - **The catch.** The language-model comparison changes normalization placement and scaling at the same time, so it does not isolate the exponent.

## 1. Looped Transformers and the assumption they break

A standard Transformer of depth $N$ applies $N$ different blocks once each. More depth means more parameters. A **looped Transformer** splits those two quantities: it stores $K$ physical blocks and runs the whole stack $R$ times. The unrolled depth is

$$
N = KR,
$$

while the parameter count only depends on $K$. Think of a factory with two machines and a conveyor belt that sends each part through both machines three times. The part receives six operations, but we only bought two machines.

![Figure 1 of Li et al. (2026): the DeepLoop framework, showing shared physical blocks, the unrolled execution, the residual sublayer and the scaling rule](/imgs/blogs/deeploop-depth-scaling-looped-transformers-fig1.webp)

*Figure 1 from Li et al. (2026). Panel (b) is the one to keep in mind: the labels $\phi_1$ and $\phi_2$ repeat across rounds.*

The idea is old. Universal Transformers and ALBERT tied weights across depth years ago, and the [Universal Reasoning Model](/blog/paper-reading/large-language-model/universal-reasoning-model) is a recent relative.

Each block has two residual sublayers, attention and MLP, so a depth of $N$ blocks means $M = 2N$ **sublayer visits**. $M$ is the number that matters for stability.

### What DeepNorm does

Deep residual networks have a scaling problem. Every layer adds something to a running stream, and during training every layer's weights move. If the combined effect of all those moves on the output grows with depth, a very deep model diverges.

[DeepNorm](https://arxiv.org/abs/2203.00555) (from the DeepNet paper) handles this in Post-LN Transformers, where normalization sits *after* the residual addition:

$$
x_{\ell+1} = \mathrm{Norm}\big(\alpha\, x_\ell + g_\ell(x_\ell; \theta_\ell)\big).
$$

Here $x_\ell \in \mathbb{R}^d$ is the hidden state entering sublayer $\ell$, $g_\ell$ is the attention or MLP branch with weights $\theta_\ell$, and $\alpha \gt 1$ makes the skip connection louder than the branch. A second constant $\beta \lt 1$ shrinks the branch weights **at initialization only**: selected matrices start as $W^{(0)} = \beta\,\widetilde{W}^{(0)}$, where $\widetilde{W}^{(0)}$ is the usual initializer. $\beta$ is not a runtime multiplier.

Why does the ratio $\beta/\alpha$ control everything? Because normalization throws away the overall length of the vector. If the skip term is $\alpha x$ with $x$ at unit RMS (root mean square), a branch output $z$ only matters relative to $\alpha$. The paper states this as Lemma A.1:

$$
\mathrm{Norm}(\alpha x + z) = x + \frac{z - \langle x, z\rangle_d\, x}{\alpha} + O\!\left(\frac{\mathrm{RMS}(z)^2}{\alpha^2}\right),
\qquad \langle x, z\rangle_d = \tfrac{1}{d}x^\top z.
$$

The branch moves the direction of the stream, and it does so divided by $\alpha$. A two-dimensional check with my own numbers: take $x=(1,1)$, $z=(2,0)$, $\alpha=10$. The exact output is $(12,10)/11.05 = (1.086, 0.905)$. The first-order formula gives $(1,1) + (1,-1)/10 = (1.1, 0.9)$. Close enough.

DeepNorm sets $\alpha=(2N)^{1/4}$ and $\beta=(8N)^{-1/4}$. Each visit then contributes an output sensitivity of order $\beta/\alpha$ and receives an effective update of order $\beta/\alpha$. With $M$ visits, each owning its own weights, the first-order output change obeys

$$
\|\Delta F\| \le C'\, M \left(\frac{\beta}{\alpha}\right)^{2},
$$

where $\Delta F$ is the change in network output after one update and $C'$ does not depend on depth. Plugging in, $M(\beta/\alpha)^2 = 2N \cdot \frac{1}{4N} = \tfrac12$ at any depth. That is the whole trick.

## 2. One shared update: written R times, read R times

The DeepNorm sum has $M$ independent terms, one per layer. In a loop, weights are not independent per layer.

Picture a shared document that three people edit. In the untied case each person has a private page: three edits, each affecting one page. In the tied case all three edit the same page, and all three then re-read it. Every edit reaches every reader. If the three editors pull in the same direction, the page moves three times as far, and it is felt three times.

In the model, the gradient for a shared weight $\phi_j$ is the sum of the gradients from all $R$ visits. That summed update then changes the output through all $R$ visits. The paper writes the first-order change as a double sum:

$$
\Delta F_{\text{tied}} = -\eta \sum_{j=1}^{J} \left(\sum_{r=1}^{R} U_{r,j}\right)\left(\sum_{t=1}^{R} G_{t,j}\right) + O(\eta^2).
$$

The symbols:

- $J = 2K$ is the number of physical sublayers, and $j$ indexes them.
- $G_{t,j}$ is the update that visit $t$ would apply if it had private weights (the "write").
- $U_{r,j}$ is the linear map from a weight change at visit $r$ to the output (the "read").
- $\eta$ is the learning rate.

Expand the product and there are $R^2$ cross terms per sublayer, where an untied network has $R$ diagonal ones.

![A three by three grid of read visits against write visits, comparing nine aligned terms with the much smaller total when visits decorrelate](/imgs/blogs/deeploop-depth-scaling-looped-transformers-1.webp)

Whether those $R^2$ terms matter depends on whether they point the same way. Three unit vectors in the same direction add to length 3. Three mutually orthogonal unit vectors add to length $\sqrt{3}$.

![Vector addition: aligned unit arrows reach length three while orthogonal ones reach only the square root of three](/imgs/blogs/deeploop-depth-scaling-looped-transformers-2.webp)

The paper packs this into a **visit-alignment coefficient**:

$$
\kappa_R := \max_{j} \frac{\big\|\sum_{r} U_{r,j}\big\| \; \big\|\sum_{r} G_{r,j}\big\|}{R\, C_U C_G\, (\beta/\alpha)^2},
$$

where $C_U$ and $C_G$ are the constants in the per-visit bounds $\|U_{r,j}\| \le C_U\,\beta/\alpha$ and $\|G_{r,j}\| \le C_G\,\beta/\alpha$. The triangle inequality gives $0 \le \kappa_R \le R$.

Work it for $R=3$ with unit-size terms. Fully aligned: each sum has norm 3, the product is 9, and $\kappa_3 = 9/3 = 3$. Orthogonal: each norm is $\sqrt{3}$, the product is 3, and $\kappa_3 = 1$.

The looped version of the DeepNorm condition is then

$$
M \,\kappa_R \left(\frac{\beta}{\alpha}\right)^{2} = O(1).
$$

One extra factor, and it is either harmless ($\kappa_R = O(1)$) or as large as the loop count ($\kappa_R = \Theta(R)$).

## 3. Why the exponent becomes one half

Now let the exponent be a free variable: $\alpha = (cN)^p$ and $\beta = (dN)^{-p}$, with constants $c, d$. Then $\beta/\alpha = (cd)^{-p} N^{-2p}$. Suppose alignment grows as $\kappa_R = \Theta(R^\gamma)$ for some $\gamma \in [0,1]$. Keep $K$ fixed and grow $R$, so $R = N/K$. The stability quantity scales as

$$
M \kappa_R \left(\frac{\beta}{\alpha}\right)^{2} = \Theta\big(N^{\,1+\gamma-4p}\big),
$$

which stays bounded exactly when

$$
p \ge \frac{1+\gamma}{4}.
$$

This is Proposition 3.2. Decorrelated visits ($\gamma=0$) give back DeepNorm's ${1/4}$. Perfectly aligned visits ($\gamma=1$) require ${1/2}$. DeepLoop takes the conservative end, keeps DeepNorm's constants $c=2$, $d=8$, and sets

$$
\alpha_{\mathrm{DL}} = (2N)^{1/2}, \qquad \beta_{\mathrm{DL}} = (8N)^{-1/2}, \qquad \frac{\beta_{\mathrm{DL}}}{\alpha_{\mathrm{DL}}} = \frac{1}{4N}.
$$

### What that means in numbers

The paper's small backbone is GPT-2 small sized. I read it as $K=12$ physical blocks (12 layers, 124M parameters at every $R$). At $R=7$ the unrolled depth is $N=84$:

| Quantity at $K=12$, $R=7$ | DeepNorm | DeepLoop |
| --- | --- | --- |
| Skip scale $\alpha$ | 3.60 | 12.96 |
| Init gain $\beta$ | 0.196 | 0.0386 |
| Ratio $\beta/\alpha$ | 0.0546 | 0.0030 |
| Aligned bound $MR(\beta/\alpha)^2$ | 3.5 | 0.0104 |

Under full alignment the DeepNorm quantity is exactly $R/2$, and the DeepLoop quantity is $1/(8K)$, which does not depend on $R$ at all.

![Bar chart of the aligned stability bound: DeepNorm rises linearly with loop count while DeepLoop stays flat near zero](/imgs/blogs/deeploop-depth-scaling-looped-transformers-3.webp)

The ratio is about 18 times smaller under DeepLoop, which is a strong brake. And DeepNorm's worst case at $R=7$ is only 3.5. A bound of 3.5 is not automatically a divergence, because the hidden constants decide where trouble starts. The theorem is about how the quantity grows as $R \to \infty$, and it says little about a particular $R$ on its own.

## 4. The DeepLoop block

The block adds one more normalization, on the branch input:

$$
x_{i+1} = \mathrm{Norm}\big(\alpha\, x_i + f_j(\mathrm{Norm}(x_i); \phi_j)\big), \qquad i = 1,\dots,M,
$$

where $i$ counts unrolled visits and $j$ says which physical sublayer visit $i$ reuses. Both normalizations are RMSNorm. This "sandwich" placement already appears in recurrent-depth models such as Geiping et al. (2025).

The inner norm does not change the analysis. At initialization the stream entering each visit already has unit RMS, so the inner norm is the identity, and its Jacobian is a projection with operator norm 1 (Lemma A.2). Its job is practical: every visit sees a branch input of the same size, whatever the residual stream does during training.

Here is a minimal PyTorch sketch of the rule. It is mine, not the authors' code, and uses a plain MLP for both branches to keep it short:

```python
import torch
from torch import nn  # nn.RMSNorm needs torch 2.4 or newer

class LoopSublayer(nn.Module):
    def __init__(self, d: int, alpha: float, beta: float):
        super().__init__()
        self.alpha = alpha
        self.pre = nn.RMSNorm(d)
        self.post = nn.RMSNorm(d)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)
        with torch.no_grad():  # beta is applied once, at init
            for layer in (self.up, self.down):
                nn.init.normal_(layer.weight, std=0.02)
                layer.weight.mul_(beta)

    def forward(self, x):
        z = self.down(nn.functional.gelu(self.up(self.pre(x))))
        return self.post(self.alpha * x + z)

K, R, d = 12, 7, 768
N = K * R                                   # unrolled depth, not K
alpha, beta = (2 * N) ** 0.5, (8 * N) ** -0.5
layers = nn.ModuleList(LoopSublayer(d, alpha, beta) for _ in range(2 * K))

x = nn.functional.rms_norm(torch.randn(2, 16, d), (d,))
for _ in range(R):
    for layer in layers:
        x = layer(x)
```

The line to get right is `N = K * R`. Using the physical depth $K$ is the natural mistake, and it gives a skip scale that is too small by $\sqrt{R}$.

In attention, only the value and output projections are scaled.

## 5. Extending to hierarchical reasoners

The [Hierarchical Reasoning Model](https://arxiv.org/abs/2506.21734) (HRM) has two recurrent modules. A fast module $L$ runs $C_L$ times for every single step of a slow module $H$, and that pattern repeats for $C$ outer cycles. It is trained with a one-step gradient approximation: the forward pass runs all cycles, but gradients flow only through the last one.

So the visit count in the bound should be the **gradient-visible** count

$$
M_g = 2\,(K_H + C_L K_L),
$$

where $K_H$ and $K_L$ are the physical block counts of the two modules. For the published configuration, $K_H = K_L = 4$ and $C_L = 2$, which gives $M_g = 24$ and $N_g = M_g/2 = 12$.

The argument then splits by module. $H$ is visited once on the gradient path, so it behaves like an untied layer and only needs $p \ge 1/4$. $L$ is where depth grows by revisiting, so in the aligned case it needs $p \ge 1/2$. A single shared exponent has to satisfy the stricter one.

## 6. Results

### Validation loss

Both backbones were trained on FineWeb-Edu for 50B tokens. The baseline is a looped **Pre-LN** Transformer with standard initialization and no residual scaling.

![Figure 2 of Li et al. (2026): final validation loss against loop count for the small and medium backbones](/imgs/blogs/deeploop-depth-scaling-looped-transformers-fig2.webp)

*Figure 2 from Li et al. (2026). The curves overlap at $R=1$ and separate afterwards. Each point is a single seed.*

| Validation loss, DeepLoop minus baseline | $R=1$ | $R=3$ | $R=5$ | $R=7$ |
| --- | --- | --- | --- | --- |
| Small (124M) | +0.0004 | −0.0160 | −0.0231 | −0.0186 |
| Medium (350M) | +0.0011 | −0.0153 | −0.0196 | −0.0278 |

The $R=1$ column is a useful control: nothing is revisited, and nothing changes. On the medium model the gap widens steadily with $R$. On the small one it peaks at $R=5$. Note also that looping itself helps both methods: medium baseline loss falls from 2.6253 at $R=1$ to 2.5558 at $R=7$.

### Downstream tasks

The authors score eight tasks with lm-evaluation-harness (ARC-Challenge, ARC-Easy, HellaSwag, OpenBookQA, PIQA, SciQ, SocialIQA, WinoGrande). Average accuracy for the medium backbone:

| Average accuracy (%), medium | $R=1$ | $R=3$ | $R=5$ | $R=7$ |
| --- | --- | --- | --- | --- |
| Baseline, 0-shot | 50.86 | 52.50 | 52.61 | 52.95 |
| DeepLoop, 0-shot | 50.85 | 52.93 | 53.67 | 53.88 |
| Baseline, 1-shot | 51.69 | 53.10 | 54.42 | 54.62 |
| DeepLoop, 1-shot | 51.53 | 53.42 | 54.19 | 55.20 |

The baseline wins the 1-shot average at $R=5$ by 0.23 points. At $R=7$, DeepLoop wins seven of the eight tasks in both shot settings, losing only PIQA.

### ARC-AGI-1

Only the residual parameterization of HRM changes. Voted accuracy over 400 evaluation puzzles, where the voting budget is the number of votes allowed:

| Voting budget | 1 | 2 (headline) | 10 | 100 | 1000 |
| --- | --- | --- | --- | --- | --- |
| Vanilla HRM | 31.50 | 36.50 | 41.50 | 47.50 | 50.75 |
| DeepLoop, $p=1/2$ | 35.50 | 39.75 | 44.25 | 49.75 | 51.50 |

The gain is largest with few votes and shrinks to 0.75 points at a budget of 1000.

### The p-sweep

The most direct test of the theory fixes $R=3$ on the small backbone and sweeps $p$ from 0.30 to 0.60, with up to five seeds per value and short 90-minute runs.

![Figure 6 of Li et al. (2026): validation loss at step 2000 across the residual-scaling exponent, with diverged and trained seeds marked](/imgs/blogs/deeploop-depth-scaling-looped-transformers-fig3.webp)

*Figure 6 from Li et al. (2026). Red crosses never escape the loss floor of about 7.67 nats that unigram frequencies give. The plot shows only the latest attempt for each seed, so it can disagree with the pooled counts below, which treat a seed as trained if any of its attempts escaped.*

![Seed counts per exponent: the number of seeds that train rises from none at 0.30 to all five at 0.55](/imgs/blogs/deeploop-depth-scaling-looped-transformers-4.webp)

A larger exponent means more seeds train. The shape is gradual, with 0, 1, 2, 2, 3, 5 and 5 seeds out of five. Among runs that do train, loss at step 2000 rises with $p$ (3.70 at 0.45, 3.80 at 0.60), so extra caution costs some learning speed.

## 7. Critique

**What is strong.** The mechanism is real and simple to state, and I have not seen the write-then-read structure of tied updates put this cleanly. The fix costs nothing at runtime and adds no hyperparameter. The $R=1$ tie is a good sanity check, and reporting a p-sweep that does not look tidy is to the authors' credit.

**The main comparison is confounded.** DeepLoop differs from the language-model baseline in three ways at once: Post-LN instead of Pre-LN, an inner normalization, and the $\alpha, \beta$ scaling. There is no DeepNorm ($p=1/4$) arm in Table 1 or Table 2. So the loss gap shows that the full package beats a plain Pre-LN loop. It does not show that ${1/2}$ beats ${1/4}$.

**The p-sweep complicates the default.** At the proposed $p=0.50$, only three of five seeds escaped the floor. All five escaped at 0.55. The authors say the transition "brackets" the prediction, which is fair, but it is not evidence that ${1/2}$ is a safe setting. The sweep also stops above 0.25, so DeepNorm's own exponent is never run. And the headline runs, which did train at $p=0.5$, are single-seed.

**The HRM argument is asymptotic, the model is not.** The $p \ge 1/2$ threshold for module $L$ comes from letting $C_L \to \infty$. The experiment uses $C_L = 2$, where alignment can only contribute a factor of at most 2. Vanilla HRM versus DeepLoop again has no $p=1/4$ arm, so the 3.25-point gain cannot be credited to the loop-aware exponent in particular.

**The significance claim is generous.** The paper calls the gain roughly 6σ, based on a four-seed standard deviation of about 0.5 points. If that noise applies to each arm independently, the difference has a deviation near 0.7, which gives about 4.6σ. It also ignores which puzzles were sampled: 3.25 points is 13 puzzles out of 400. I still find the gain plausible, since it is consistent across voting budgets, but I would not quote 6σ.

**The central quantity is never measured.** Everything hinges on $\kappa_R$ growing with $R$. The paper does not report it, or even the cosine similarity between per-visit gradients, and lists this as future work. It is cheap to probe at small scale.

**What would change my mind.** A run at $R=7$ with the same sandwich block and only $p$ switched between ${1/4}$ and ${1/2}$, over at least three seeds, plus a plot of measured $\kappa_R$ against $R$. If $p=1/4$ trains as well and $\kappa_R$ stays flat, the theory is correct as a worst case and irrelevant in practice. If $p=1/4$ diverges and $\kappa_R$ grows roughly linearly, I would adopt the rule without reservation.

## 8. When to use it

| Situation | What I would do |
| --- | --- |
| Post-LN looped model that diverges or is seed-sensitive | Try $p=1/2$ first, and also run 0.55 |
| Stable Pre-LN looped model | Run an A/B test; expect gains of the order of 0.02 nats, if the result transfers |
| No weight sharing ($R=1$) | Nothing to gain: DeepNorm's exponent already covers it |
| Few inner iterations, as in HRM | Treat the exponent as a hyperparameter |

When parameters are reused, count how often each one is visited, not only how many layers the graph has. Related posts look at the residual stream from other angles: [attention residuals](/blog/paper-reading/large-language-model/attention-residuals) and [normalization-free Transformers](/blog/paper-reading/large-language-model/stronger-normalization-free-transformers).

## References

1. Shuzhen Li, Yifan Zhang, Jiacheng Guo, Quanquan Gu, Mengdi Wang. *DeepLoop: Depth Scaling for Looped Transformers*. [arXiv:2607.13491](https://arxiv.org/abs/2607.13491). Code: [github.com/lszshu/DeepLoop](https://github.com/lszshu/DeepLoop).
2. Hongyu Wang et al. *DeepNet: Scaling Transformers to 1,000 Layers*. [arXiv:2203.00555](https://arxiv.org/abs/2203.00555).
3. Guan Wang et al. *Hierarchical Reasoning Model*. [arXiv:2506.21734](https://arxiv.org/abs/2506.21734).
4. Jonas Geiping et al. *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171).
5. Related posts: [Universal Reasoning Model](/blog/paper-reading/large-language-model/universal-reasoning-model), [Attention residuals](/blog/paper-reading/large-language-model/attention-residuals), [Layer normalization inside out](/blog/machine-learning/deep-learning/layer-normalization-inside-out).
