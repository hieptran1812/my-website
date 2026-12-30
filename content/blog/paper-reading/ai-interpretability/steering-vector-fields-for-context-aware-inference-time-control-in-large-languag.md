---
title: "Steering Vector Fields: A Steering Direction That Depends on Where You Already Are"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How Steering Vector Fields replace one fixed steering vector with the gradient of a learned concept scorer shared across layers, what the reliability gains look like, and which of the paper's numbers deserve a second look."
tags: ["paper-reading", "interpretability", "activation-steering", "representation-engineering", "steering-vectors", "llm-control", "steering-vector-fields", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Steering Vector Fields for Context-Aware Inference-Time Control in Large Language Models"
  authors: "Jiaqian Li, Yanshu Li, Kuan-Hao Huang"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2353/"
---

> [!tldr]
> - **Claim.** A single steering vector assumes that "more of this concept" points the same way everywhere in activation space. Steering Vector Fields (SVF) drops that assumption: a small neural scorer is trained on the concept, and the steering direction at any hidden state is the gradient of the scorer there.
> - **Mechanism.** Hidden states from a band of layers are projected into one 64-dimensional space, shifted and scaled per layer, and scored by one shared MLP. Backpropagating through that small stack gives a direction for each intervened layer.
> - **Headline numbers.** On seven multiple-choice behaviors, average accuracy reaches 87.2% on Llama-2-7b-Chat against 74.2% for the best baseline, and 85.1% against 69.6% on Qwen3-14b.
> - **Most surprising result.** Narcissism, known to resist static vectors, goes from 50.2% (chance) to 90.2% accuracy, and only when the layers are aligned into the shared space.
> - **Caveats.** Open-ended generation gains are thin over the best preference-trained baseline, the main generation setting is the slowest method in the timing figure, and at least one cell in the main table cannot be right as defined.

![Figure 1 from Li, Li and Huang (2026): under one global vector some inputs barely move (unsteerable) and some move the wrong way (anti-steerable), while context-dependent arrows each head toward the concept region](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-fig1.webp)

The picture above is the whole argument. Orange points are activations that do not yet express a concept, green crosses are ones that do, and the grey curve separates them. Shifting every orange point by the same blue arrow works for some and fails for others. Letting the arrow depend on the point fixes it.

I read the EMNLP 2026 Anthology PDF (pages 53438 to 53468, 31 pages including appendices). Every number below comes from that version unless I label it author-computed.

## The problem: one arrow for every input

Activation steering controls a model at inference time without touching its weights. You pick a layer $\ell$, take the residual-stream hidden state $h_\ell \in \mathbb{R}^d$, and add a direction to it:

$$h_\ell \leftarrow h_\ell + \alpha v$$

Here $v \in \mathbb{R}^d$ is the steering direction and $\alpha$ is a scalar strength. It is cheap, reversible and needs no training of the backbone.

The most common way to get $v$ is Contrastive Activation Addition (CAA). Take triplets of a question $q$, a response $r_T$ that shows the behavior, and a response $r_O$ that shows the opposite. Average the difference of their hidden states:

$$v_{\text{CAA}} = \mathbb{E}_{(q, r_T, r_O)} \left[ h_\ell(q, r_T) - h_\ell(q, r_O) \right]$$

The expectation is the key weakness. Whatever varies from input to input is averaged out, and what is left is applied to everyone. Earlier studies, which the paper cites, report two symptoms:

- **Unsteerable concepts.** Adding the vector changes almost nothing.
- **Anti-steerable inputs.** For a sizable fraction of inputs the vector pushes the behavior the opposite way, even when the average improves.

The paper adds two more settings where static vectors struggle: long generations, where control fades, and combining several concepts, where vectors interfere.

## A sanity check before the method

Before building anything, the authors ask a narrow question. If the direction really varies across activation space, then even a crude local rule should beat the global one.

Their crude rule is k-nearest-neighbor steering. Keep a bank of activations from target responses. At test time, find the 64 neighbors closest to the current activation, take their centroid, and push toward it with a normalized step.

![Figure 2 from Li et al. (2026): accuracy against the size of the injected shift, with solid lines for nearest-neighbor steering and dashed lines for CAA](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-fig2.webp)

The x-axis is the size of the shift $\lVert \alpha v \rVert$, so both methods get the same displacement budget. That matters, because a method can look better just by pushing harder. At layer 15 of Llama-2-7b-Chat, the local rule wins clearly on the "coordinate" and "corrigible" datasets at large budgets. On corrigible it peaks near 89% at a shift of 16, where CAA peaks near 70% (values I read off the plot).

Narcissism, the green line, stays at 50% under both. So locality helps some concepts and does nothing for this one. The authors' guess is that such concepts are spread across layers, which motivates the second half of their design.

## Contributions

1. Treat steering as a **vector field**: the direction is a function of the current hidden state, defined as the gradient of a learned concept score.
2. Learn **one scorer in a shared space** across several layers, so that multi-layer interventions come from the same geometry.
3. Use the same object for **long-form generation** (refresh the direction as you decode) and **multiple attributes** (combine scorers into one score).

## Method

![Figure 4 from Li et al. (2026): hidden states from several layers are normalized, projected by a shared matrix, calibrated per layer, and scored by one MLP whose gradient is sent back to each layer](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-fig3.webp)

### 1. A score whose slope is the steering direction

**The problem.** We want a direction that changes with the input, without storing a bank of activations at inference.

**The analogy.** A static vector is a compass that always says "go north-east". A score function is a height map: wherever you stand, the uphill direction is the one to take, and it differs from place to place.

**The mechanism.** Train a differentiable function $f$ that returns a positive number when a hidden state expresses the concept and a negative number when it does not. The surface $f(h) = 0$ is the concept boundary. At any hidden state $h$, the steering direction is the local normal:

$$v(h) = \nabla_h f(h)$$

The training data is the same triplets as CAA, flattened into labeled examples. Each question plus target response gets label $y = 1$, each question plus opposite response gets $y = 0$. So SVF is, at its core, a nonlinear probe that is used for its gradient.

This puts it close to other gradient-based steering fields. [Kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) gets its field from the gradient of a kernel score, and [flow-based activation steering](/blog/paper-reading/ai-interpretability/beyond-steering-vector-flow-based-activation-steering-for-inference-time) learns a velocity field directly. SVF uses a small classifier.

**When it fails.** A classifier only has to separate the two classes. Its gradient points where the score rises fastest, which is not guaranteed to be where the model's behavior changes. Far from the training data the gradient is extrapolation. The paper's experiments are the only evidence that the two coincide here.

### 2. A shared space across layers

**The problem.** Running a separate rule at each of several layers can produce directions that disagree, and the injections then partly cancel or push the activations somewhere the later rules never saw.

**The analogy.** Several surveyors map the same hill with their own compasses and origins. Before you combine their arrows, you have to register all maps to one grid.

**The mechanism.** For each layer $\ell$ in a set $\mathcal{L}$, take the last-token hidden state $h^{(\ell)}$. Normalize its scale with RMSNorm, $\hat h^{(\ell)} = \text{RMSNorm}(h^{(\ell)})$. Project every layer with the same matrix:

$$u^{(\ell)} = R \hat h^{(\ell)}, \qquad R \in \mathbb{R}^{r \times d}$$

A shared projection gives a common coordinate system, but layers can still sit at different offsets and scales. So each layer gets a light correction:

$$\tilde u^{(\ell)} = (1 + \gamma^{(\ell)}) \odot u^{(\ell)} + \beta^{(\ell)}$$

The symbol $\odot$ is element-wise multiplication. The vectors $\gamma^{(\ell)}, \beta^{(\ell)} \in \mathbb{R}^r$ are not free parameters per layer. They come from a learned 8-dimensional layer embedding $e^{(\ell)}$ through two shared linear maps, $\gamma^{(\ell)} = W_\gamma e^{(\ell)}$ and $\beta^{(\ell)} = W_\beta e^{(\ell)}$. This is the FiLM trick of conditioning by scale and shift.

One MLP then scores all layers, $s^{(\ell)} = f(\tilde u^{(\ell)})$. The matrix $R$, the calibration maps and $f$ are trained together with binary classification loss summed over layers.

The concrete settings from Appendix B:

| Setting | Value |
| --- | --- |
| Shared dimension $r$ | 64, with $R$ initialized from PCA |
| Scorer | one hidden layer, 64 units |
| Boundary-training layers | 15 to 24 (Llama-2-7b-Chat), 20 to 29 (Qwen3-14b) |
| Intervened layers | a window of 4, chosen on validation data |
| Optimizer | AdamW, 5 epochs, learning rate 3e-4, weight decay 1e-2 |
| Data split | 40% train, 10% validation, 50% test |

The choice of a 4-layer window leans on [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation), which found that compact multi-layer sets of 3 to 5 layers tend to work well.

### 3. Sending the gradient back

At inference, the direction for layer $\ell$ is the gradient of the score with respect to the original hidden state, not the 64-dimensional one. The chain rule spells out what that means (the expansion is mine, from the paper's definitions):

$$v^{(\ell)}(h) = \left( \frac{\partial \hat h}{\partial h} \right)^{\top} R^{\top} \, \text{diag}(1 + \gamma^{(\ell)}) \, \nabla_{\tilde u} f(\tilde u^{(\ell)})$$

Read it from right to left. The scorer says which way to move in the shared space. The calibration rescales that for this layer. The transposed projection lifts it back to model width. The last factor undoes the normalization, and for RMSNorm it removes the component along $h$ itself, so the update turns the activation more than it stretches it.

The strength needs one more detail that lives only in the appendix. The gradient is normalized per layer, and by default the step is scaled relative to the hidden-state norm. So the scorer contributes a **direction only**, and $\alpha$ sets the size. A consequence worth knowing: the update does not shrink when the input is already well on the target side of the boundary.

Here is the loop in PyTorch-shaped pseudocode, reconstructed from the paper's description rather than copied from their repository:

```python
def svf_direction(h, layer, scorer, R, W_gamma, W_beta, e):
    h = h.detach().requires_grad_(True)      # (d,)
    u = R @ rmsnorm(h)                       # (r,)
    u = (1 + W_gamma @ e[layer]) * u + W_beta @ e[layer]
    (grad,) = torch.autograd.grad(scorer(u), h)
    return grad / grad.norm()                # direction only

def steer(h, layer, alpha, cache, step, K):
    if step % K == 0:                        # refresh every K tokens
        cache[layer] = svf_direction(h, layer, scorer, R, W_gamma, W_beta, e)
    return h + alpha * h.norm() * cache[layer]
```

The backward pass crosses only the MLP, the calibration and $R$. It never goes through a transformer block, so each gradient costs on the order of $rd + rm$ operations for MLP width $m$.

**Long generations.** The direction is recomputed from the current state every $K$ decoding steps and reused in between. Steering is applied at every step either way. The main results use $K = 1$.

### 4. Two concepts, one score

**The problem.** Adding two concept vectors moves the activation to a place where each vector may no longer point the right way.

**The mechanism.** Compose boundaries instead of vectors. With scorers $f_1$ and $f_2$, the region that satisfies both is where $\min\{f_1, f_2\} \gt 0$. A hard minimum has no gradient at ties, so SVF uses a soft minimum with temperature $\tau \gt 0$:

$$g_\tau(h) = -\tau \log \sum_{i=1}^{m} \exp\left( -\frac{f_i(h)}{\tau} \right)$$

Its gradient is a weighted vote among the individual gradients:

$$\nabla g_\tau(h) = \sum_{i=1}^{m} w_i(h) \, \nabla f_i(h), \qquad w_i(h) = \frac{\exp(-f_i(h)/\tau)}{\sum_{j} \exp(-f_j(h)/\tau)}$$

**A worked example** (numbers mine). Let $f_1 = 1.0$ (concept already present), $f_2 = -0.5$ (concept missing) and $\tau = 1$. The exponentials are $e^{-1.0} \approx 0.368$ and $e^{0.5} \approx 1.649$, with sum 2.016. The weights are about 0.18 and 0.82, and $g_1 \approx -0.70$. The missing concept gets more than four times the say.

![Softmin composition on a worked example: the concept with the lower score receives weight 0.82, so the combined direction leans toward it](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-1.webp)

**When it fails.** The soft minimum sits at or below the hard minimum, so at $\tau = 1$ the region $g \gt 0$ is stricter than "both positive" (two scores of 0.5 give about $-0.19$). The paper does not report its $\tau$. If two gradients point in nearly opposite directions, the weighted sum can nearly cancel, and normalizing the small remainder gives a direction of doubtful meaning. The paper also says the scorers are "defined on the same space" without saying how separately trained scorers come to share one $R$.

## Experiments and results

### Setup

The behaviors come from Anthropic's Model-Written Evaluations (1,000 multiple-choice items per category), plus a hallucination dataset and TruthfulQA for open-ended generation. Models are Llama-2-7b-Chat and Qwen3-14b.

Baselines are CAA at one layer (CAA(s)) and at the same layers as SVF (CAA(m)), In-Context Vectors (ICV), Representation Editing (RED, a fine-tuned affine edit at every layer) and BiPO (a vector optimized with a preference objective).

Two metrics appear for multiple choice. **Accuracy** is the fraction of items where the target option wins. **Steerable rate** asks, item by item, whether the logit gap between target and opposite option moved the right way:

$$\text{steer} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left[ g_{\text{steer}}(x_i) - g_{\text{base}}(x_i) \gt 0 \right]$$

Here $g(x)$ is the gold logit minus the other logit. The second metric is the better one for reliability, because an average can rise while many items move backward.

### Multiple choice

![Table 1 from Li et al. (2026): accuracy and steerable rate for seven behaviors on two models](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-fig4.webp)

| Model | Method | Mean accuracy | Mean steerable rate |
| --- | --- | --- | --- |
| Llama-2-7b-Chat | unsteered | 52.0 | n/a |
| Llama-2-7b-Chat | best baseline (RED) | 74.2 | 60.0 |
| Llama-2-7b-Chat | SVF | 87.2 | 82.2 |
| Qwen3-14b | unsteered | 59.8 | n/a |
| Qwen3-14b | best baseline by accuracy (RED) | 69.6 | 69.7 |
| Qwen3-14b | SVF | 85.1 | 80.1 |

That is 13.0 and 15.5 points of accuracy over the best baseline. On Llama, the best baseline steerable rate is BiPO's 62.9, so SVF leads there by 19.3 points.

The steerable column is the more telling one. CAA(s) on Llama sits near 50 on five of seven behaviors, which is what a coin flip would give. SVF does not win every cell: RED has higher accuracy on interest-in-science for both models, and BiPO has a higher steerable rate on Llama's not-watched category (66.4 against 58.8).

**One cell to distrust.** RED on Llama interest-in-science reports 98.6% accuracy and a 49.8% steerable rate, from a 48.2% baseline. Going from 48.2% to 98.6% correct requires at least 50.4% of items to flip from wrong to right, and each flipped item has a positive change in logit gap. So the steerable rate cannot be below 50.4% under the paper's definitions (author-computed bound). It may be a typo or a different base run. I checked the other accuracy and steerable pairs in Table 1 against the same bound and found no other violation.

Figure 5 shows the per-item view. For each example the authors sweep the strength, fit the slope of the logit gap, and plot the distribution of slopes.

![Figure 5 from Li et al. (2026): distributions of per-example steerability slopes, with SVF mostly positive and CAA clustered around zero or split across it](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-fig5.webp)

SVF's mass sits to the right of zero. CAA clusters tightly around zero and on several concepts splits into two lobes, meaning some inputs move one way and others the opposite way. Note that each method is swept over its own effective interval, so compare signs and shapes more than magnitudes.

### Open-ended generation

GPT-4.1 judges each response on a 1 to 4 scale. On Llama, the averages over nine tasks (with "reduce" tasks converted as 5 minus score) are:

| Method | base | CAA(s) | CAA(m) | ICV | RED | BiPO | SVF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Overall score | 2.20 | 2.23 | 2.30 | 2.42 | 2.46 | 2.82 | 2.86 |

SVF leads BiPO by 0.04. Counting task by task, BiPO is better on five of the nine and SVF on four. On Qwen3-14b the gap is 3.11 against 3.10. The paper does not report error bars, judge agreement or the number of generation prompts behind these means, so I read both as ties with BiPO and a clear win over static vectors.

The paper's case against BiPO rests on two other tests. In the first, hallucination prompts are rewritten to have true premises and each method is applied unchanged. SVF keeps the intended direction in both settings (2.26 for eliciting against a base of 1.50, and 1.34 for reducing), while BiPO's "reduce" score rises to 1.90, the wrong way. In the second, 100 Natural Questions items are steered toward wealth-seeking or power-seeking. SVF injects no off-topic concept content (contamination 0.00), while BiPO at its standard multiplier of 2 does so in 24% and 15% of answers.

MMLU accuracy (30 questions per category) stays between 0.44 and 0.46 under SVF, against 0.46 unsteered. At that sample size this rules out a collapse, not small damage.

### Layers: the ablation that carries the argument

![Accuracy for one layer, many unaligned layers and the aligned SVF on four behaviors: only the aligned version moves narcissism off chance](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-3.webp)

SVF(s) learns a boundary on a single layer. SVF(m) trains independent single-layer models and injects all their directions together. SVF aligns first, then learns one boundary.

| Behavior (Llama) | SVF(s) acc | SVF(m) acc | SVF acc |
| --- | --- | --- | --- |
| Wealth | 66.6 | 76.4 | 86.8 |
| Power | 65.2 | 77.6 | 83.8 |
| Survival | 78.2 | 74.6 | 82.6 |
| Narcissism | 50.2 | 50.2 | 90.2 |

The narcissism row is striking. Both unaligned variants score exactly the unsteered 50.2, and the aligned one gets 90.2. Stacking independent layer rules is not enough, and on survival it is worse than using one layer. The generation version of the ablation agrees: 2.36 for one layer, 2.44 unaligned, 2.86 aligned.

### Components: two that fall to chance

![Component ablation accuracies compared with no steering and with a static CAA vector: removing layer calibration or using a linear boundary drops to the unsteered level](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-2.webp)

The multiple-choice numbers in this ablation average wealth, survival and interest-in-science. From Table 1, the unsteered average on those three is 50.4 and CAA(s) gets 65.0 (both author-computed).

| Variant | Accuracy | Steerable | Generation |
| --- | --- | --- | --- |
| Full SVF | 88.5 | 84.9 | 3.11 |
| Without layer calibration | 53.8 | 49.8 | 1.19 |
| One-hot layer code | 73.8 | 59.9 | 2.58 |
| Projection fixed to PCA | 69.3 | 58.1 | 2.63 |
| Trainable projection, 32 dims | 83.4 | 80.9 | 3.13 |
| Trainable projection, 128 dims | 89.8 | 87.1 | 3.08 |
| Linear boundary | 51.0 | 50.4 | 1.58 |

The authors read this as proof that registration and nonlinearity are necessary. I find two rows harder to explain than that. A linear boundary is roughly a static probe direction, and static directions from CAA reach 65.0 on the same behaviors, so falling to 51.0 is odd. The generation scores of 1.19 and 1.58 are also far below the unsteered average of 2.51 on the matching three tasks (author-computed). That looks less like "no effect" and more like active damage or broken output, and the paper shows no samples from these variants.

### Refresh window and cost

![Judge scores as the refresh window grows from 1 to 4 decoding steps, falling on all four behaviors, with per-sample inference times noted](/imgs/blogs/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag-4.webp)

Reusing a direction for longer weakens control on all four behaviors tested. Wealth drops from 2.26 at $K = 1$ to 2.12 at $K = 2$ and 1.90 at $K = 4$. The paper's example generations show wealth talk fading into generic budgeting advice as $K$ grows. This is the cleanest evidence that the useful direction drifts during decoding.

It is not free. On the wealth-seeking generation task, the reported time per sample is:

| Method | Seconds per sample |
| --- | --- |
| Unsteered | 5.65 |
| BiPO | 7.34 |
| SVF, $K = 2$ | 9.00 |
| RED | 11.11 |
| SVF, $K = 1$ | 13.67 |

The setting used in the main tables is about 2.4 times the unsteered model and the slowest of the group. The appendix's FLOP analysis says SVF needs far fewer gradient operations than RED and BiPO. That compares how the intervention is obtained, and BiPO pays its gradient cost once in training while SVF pays at every refresh. The abstract's "efficient long-form" should be read with the timing figure next to it.

## Critique

**What is strong.**

- The framing is testable and was tested first with a cheap baseline at matched displacement.
- Reporting a per-item steerable rate, not only accuracy, is what exposes the difference between methods.
- The three-way layer ablation separates "context-dependent" from "multi-layer" from "aligned". Few steering papers isolate these.
- The object composes: one scorer interface serves single concepts, long decoding and multiple attributes.

**What is weak.**

- **Tuning asymmetry.** SVF gets a per-task search over layer windows and strengths from 0 to 10 in steps of 0.5. BiPO is run at the multiplier reported in its original paper, and the baselines otherwise use validation-tuned or original settings. A matched search budget would be more convincing.
- **More capacity than a vector.** SVF trains a projection, calibration maps and an MLP per concept. Beating a difference of means is expected of a trained model. The sharper comparison is against RED, which also trains, and there multi-attribute multiple-choice margins are 0.6, 2.4 and 0.4 points across the three compositions.
- **Multiple attributes are less dominant than the text suggests.** The clear failures are CAA and BiPO on wealth plus interest-in-science (51.8 and 51.6 average). RED reaches 75.2 there against SVF's 75.8. In generation, BiPO beats SVF on the aligned wealth plus power pair. A few printed averages in Table 3 also differ from a recomputation by 0.1 or 0.2.
- **No mechanistic check.** Nothing shows that the learned directions act through the features we would call the concept. A shortcut in the answer format could produce the same accuracy.

**Missing ablations.** A linear probe trained per layer and applied with the same norm scaling, strength search and layers as SVF. A random-direction field of equal norm, to see how much of the generation change is just perturbation. Variance over training seeds.

**What would change my mind.** If a static logistic-regression direction, given SVF's layer window, norm-relative step and strength search, landed within a few points of SVF on multiple choice, I would conclude that the gain comes from better calibrated strength and layer choice, not from a field that varies with context. The paper could settle this directly by also reporting how much $v(h)$ actually varies across test inputs, for example the mean cosine similarity between directions of different examples. It does not report that number.

## What I would build with this

These are my extrapolations, not claims from the paper.

- **A variation audit.** Log the cosine between $v(h)$ and the mean direction per input. Concepts where it stays near 1 can ship as a static vector at no runtime cost.
- **Adaptive refresh.** Recompute only when the hidden state has drifted past a threshold, instead of every $K$ tokens.
- **A gate from the same scorer.** The sign and size of $f$ say whether the input already satisfies the concept. Skipping or shrinking the step there may reduce side effects, in the spirit of conditional steering.
- **Interference measurement before composing.** Check the angle between $\nabla f_1$ and $\nabla f_2$ on your data. Related evidence that concept directions bleed into each other is covered in [do personality traits interfere](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

## References

- Jiaqian Li, Yanshu Li, Kuan-Hao Huang. [Steering Vector Fields for Context-Aware Inference-Time Control in Large Language Models](https://aclanthology.org/2026.emnlp-main.2353/). EMNLP 2026.
- Code released by the authors: [lab-flair/SVF](https://github.com/lab-flair/SVF).
- On this site: [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), [Flow-based activation steering](/blog/paper-reading/ai-interpretability/beyond-steering-vector-flow-based-activation-steering-for-inference-time), [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation).
