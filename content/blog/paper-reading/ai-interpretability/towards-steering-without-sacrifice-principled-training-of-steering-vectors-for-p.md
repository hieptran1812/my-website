---
title: "Steering without Sacrifice: Training the Factor, Not Just the Direction, and Touching Only Four Prompt Tokens"
publishDate: "2026-12-30"
date: "2026-12-30"
description: "How joint training of steering factors and directions removes the inference-time grid search, why a prompt-only steering vector keeps more of the model, and where the word sacrifice still applies."
tags:
  [
    "paper-reading",
    "ai-interpretability",
    "steering-vectors",
    "activation-steering",
    "axbench",
    "representation-finetuning",
    "scaling-theory",
    "icml-2026",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Towards Steering without Sacrifice: Principled Training of Steering Vectors for Prompt-only Interventions"
  authors: "Yuntai Bao et al."
  venue: "ICML 2026 (PMLR 306); read from arXiv 2605.05983v2"
  url: "https://arxiv.org/abs/2605.05983"
---

> [!tldr]
> - **Claim.** A steering vector has two parts, a direction and a strength. Train both together and you no longer need to search for the strength after training.
> - **Second claim.** Intervene only on a few prompt tokens (here four), never on generated tokens. This prompt-only vector (PrOSV) beats the usual full-sequence vector (FSSV) on the AxBench overall score in all six model and loss combinations reported.
> - **Theory.** A scaling argument says the factor should start large (about the square root of the model width) and learn fast, while the direction starts small and learns slowly.
> - **Where it falls short.** "Without sacrifice" is relative. PrOSV still loses 18 to 29 points of arithmetic accuracy on tinyGSM8K, and an oracle that picks the factor on test data beats it on the one setup where the appendix reports oracle numbers.

I read the arXiv v2 version (June 2026), which carries the ICML 2026 proceedings footer. All numbers below come from that file unless I mark them as author-computed.

## 1. The problem: a dial you have to set by hand, per concept

Suppose you want a model to keep mentioning the Golden Gate Bridge, or to slip biochemistry into every answer. One cheap way is a **steering vector**: pick a layer, and add a fixed vector to the hidden state at that layer while the model runs.

Think of it as a tint on a camera lens. The tint's colour is the **direction**, and how dark it is is the **factor**. A weak tint changes nothing you can see, and a strong one turns every photo into mud.

In symbols, with residual stream $h \in \mathbb{R}^{n}$ at one layer ($n$ is the model width), direction $v \in \mathbb{R}^{n}$ and factor $\alpha \in \mathbb{R}$, the intervention is:

$$
\Phi_{\text{Add}}(h; \alpha, v) = h + \alpha v
$$

The paper calls this AddInv, for addition intervention. The usual practice has been to train only $v$, treating $\alpha$ as an external constant. At inference time you then try a list of factors (14 values in the setup the paper borrows), have an LLM judge score the outputs, and keep the best one. You repeat this for every concept.

The second habit is that the vector is added at **every token**, both the prompt and everything the model generates. That is the full-sequence steering vector, FSSV.

![Full-sequence steering compared with prompt-only steering on a question about baking a cake](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-fig1.webp)

*Figure 1 of the paper (Bao et al., 2026). Left: the vector is added everywhere, and the answer drifts into a description of the bridge. Right: it is added on a few prompt tokens only, and the answer is still a cake recipe, shaped like the bridge.*

The figure above is the mental model for the whole paper. The authors want two things beyond steering strength: little tuning per concept, and little damage to the model. Their two contributions map onto those two wishes.

| Pain | Usual fix | This paper's fix |
|---|---|---|
| The factor is brittle and concept-specific | Grid search after training | Train the factor with the direction |
| Full-sequence addition degrades output | Lower the factor | Add the vector on a few prompt tokens only |

The scoring matters for everything that follows. AxBench grades each steered answer on three axes from 0 to 2: did the concept show up (concept), did the answer still address the instruction (instruct), and is it readable (fluency). The **overall** score is their harmonic mean, so one near-zero axis sinks the whole number.

## 2. Why training the factor is not as easy as it sounds

The obvious move is to make $\alpha$ a learned parameter and let the optimizer sort it out. The trouble is that $\alpha$ and $v$ only ever appear as a product, and the two have very different sizes. $v$ has thousands of entries and $\alpha$ has one. Give both the same learning rate and one of them does almost all of the moving.

The analogy: two people pushing one cart, one a toddler and one a truck. The cart moves, but only the truck's effort counts.

To fix this the authors borrow **scaling theory**, the toolbox that asks how quantities must grow as the network width $n$ goes to infinity. Earlier work by Hayou and co-authors used it to choose learning rates for LoRA fine-tuning. Here the same tool is applied to a single vector on a frozen model.

### 2.1 The one piece of notation

Write $\gamma[u]$ for the exponent of $n$ that describes the typical size of an entry of $u$. If the entries of $v$ shrink like $1/\sqrt{n}$, then $\gamma[v] = -1/2$. Products add exponents: $\gamma[\alpha v] = \gamma[\alpha] + \gamma[v]$.

Define the steering feature $z = \alpha v$, the thing actually added to the hidden state. The paper asks for two properties.

- **Stability.** $z$ neither explodes nor vanishes as $n$ grows: $\gamma[z_t] = 0$ at every training step $t$.
- **Efficiency.** Each part of the update to $z$ stays of order one, so both $\alpha$ and $v$ are learning.

The update splits into three terms:

$$
\Delta z_t = \underbrace{(\Delta\alpha_t)\, v_{t-1}}_{\text{factor moves}} + \underbrace{\alpha_{t-1}\,(\Delta v_t)}_{\text{direction moves}} + \underbrace{(\Delta\alpha_t)(\Delta v_t)}_{\text{both move}}
$$

Here $\Delta\alpha_t = \alpha_t - \alpha_{t-1}$ and $\Delta v_t = v_t - v_{t-1}$. The efficiency requirement is that all three terms have $\gamma = 0$.

The analysis assumes the Adam optimizer, with the convention that Adam's processed gradients are of order one ($\gamma[g] = 0$). Plain gradient updates then read $\Delta\alpha = -\eta_\alpha g^\alpha$ and $\Delta v = -\eta_v g^v$, where $\eta_\alpha$ and $\eta_v$ are the two learning rates.

### 2.2 The result

Imposing both properties and solving gives the paper's Equation 6:

$$
\gamma[\eta_v] + \gamma[\eta_\alpha] = 0, \qquad \gamma[v_0] \le \gamma[\eta_v], \qquad \gamma[\alpha_0] \le \gamma[\eta_\alpha]
$$

In words: the two learning rates must scale as reciprocals of each other, and neither parameter may start larger than its own learning-rate scale.

This does **not** pin down the exponents. Any pair that sums to zero is allowed. To get concrete numbers, the authors make two further choices: they turn the inequalities into equalities, and they initialize $v$ the usual Kaiming way, with variance $\lambda / n$ per entry. That yields:

$$
v_0 \sim \mathcal{N}\!\left(0, \tfrac{\lambda}{n} I_n\right), \quad \alpha_0 = \beta \sqrt{n}, \quad \eta_v = \Theta(n^{-1/2}), \quad \eta_\alpha = \Theta(n^{1/2})
$$

$\lambda$ (direction init size) and $\beta$ (factor init size) are constants you still grid-search, along with the learning rates. The key difference is *when*: once per layer and model, before training hundreds of concept vectors, not once per vector afterwards.

### 2.3 A worked example

The sizes are easier to feel with numbers. This example is mine, using Gemma-2-2B, whose width of 2304 comes from the model configuration and not from the paper.

![A large factor multiplied by a tiny direction gives entries of ordinary size](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-1.webp)

The square root of 2304 is 48. With $\beta = 2$ and $\lambda = 1$, the factor starts at ${96}$, a typical direction entry is about ${1/48} \approx 0.021$, and each entry of the product is about ${2}$ in size.

That last number is the point. The hidden state has entries of order one, so a feature with entries of order one is a nudge of comparable scale. A factor of 1, the old default, would give entries near ${0.02}$, which is roughly a hundred times smaller.

The paper's baseline table shows what that costs. A full-sequence vector trained with a fixed unit factor scores ${0.072}$ on Gemma2-2B and ${0.024}$ on Gemma2-9B, against ${0.663}$ and ${0.788}$ with factor sampling followed by selection.

### 2.4 Factorization is what makes the rule exist

You could train $z$ directly and skip $\alpha$. The same theory then says only that $z_0$ and its learning rate should be of order one, which tells you nothing you can act on. Splitting $z$ into a factor and a direction yields rules that depend on $n$, so they transfer across model sizes.

The training loop is otherwise ordinary. Here is the paper's Algorithm 1 written as runnable PyTorch for one concept, with the model frozen:

```python
import torch

def train_sv(model, layer, batches, n, beta=2.0, lam=1.0,
             eta_alpha=10.0, eta_v=0.04, prompt_only=True, p=2, s=2):
    v = (torch.randn(n) * (lam / n) ** 0.5).requires_grad_()
    alpha = torch.tensor(beta * n ** 0.5, requires_grad=True)
    opt = torch.optim.Adam([{"params": [alpha], "lr": eta_alpha},
                            {"params": [v], "lr": eta_v}])
    for ids, labels, prompt_len in batches:  # prompt_len: int
        def hook(module, args, output):
            h = output[0].clone()
            if prompt_only:  # first p and last s prompt tokens
                idx = list(range(p)) + list(range(prompt_len - s, prompt_len))
            else:            # every position
                idx = list(range(h.shape[1]))
            h[:, idx] = h[:, idx] + (alpha * v).to(h.dtype)
            return (h,) + output[1:]
        handle = layer.register_forward_hook(hook)
        loss = model(input_ids=ids, labels=labels).loss
        handle.remove()
        opt.zero_grad(); loss.backward(); opt.step()
    return alpha.detach(), v.detach()
```

The sketch is mine and assumes one example per batch with a Hugging Face style decoder layer. The authors release their own code.

## 3. Does the theory show up in the grid?

The first experiment trains vectors on Concept10 (10 concepts per setup) and sweeps the factor learning rate and factor initialization size. Setups are Gemma2-2B layer 10, Gemma2-9B layer 20 and Qwen2.5-32B layer 32, with 72 training examples per concept. The direction learning rate is fixed at ${0.04}$, training lasts 6 epochs, and results average three seeds.

![Heatmaps of concept score over factor initialization size and factor learning rate](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-fig2.webp)

*Figure 3 of the paper (Bao et al., 2026). Each panel is a grid of concept scores: factor initialization size on the horizontal axis, factor learning rate on the vertical. Top row uses direction init size 1, bottom row 8.*

Read the panels for the shape, not the digits. The authors report three patterns.

1. Vectors are highly sensitive to these hyperparameters.
2. The best concept scores have $\beta \gt 1$ and $\eta_\alpha \gt \eta_v$, so the factor starts large and learns faster than the direction.
3. A larger direction init size does not help FSSV, but it raises PrOSV concept scores across most of the grid.

Two cautions from my reading. First, "bigger is better" is false: on the Gemma2-2B full-sequence panel, $\beta$ of 8 and 16 give some of the worst cells. Second, the heatmaps show concept score only. Overall score, the number that decides the benchmark, is in the appendix.

## 4. PrOSV: steer the prompt, leave the answer alone

The second idea is taken from ReFT, a representation fine-tuning method that intervenes only on prompt positions. PrOSV adds $\alpha v$ to the first $p$ and last $s$ tokens of the prompt, written $p_{p}{+}s_{s}$, and nothing else. Generated tokens are never touched.

![Which token positions receive the vector under full-sequence and prompt-only steering](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-2.webp)

How can something that never touches the answer change the answer? Through the **KV cache**, the stored keys and values that every later token attends to. The prompt tokens are computed once with the vector added, so their cached keys and values at all later layers carry the change. Every generated token reads those entries. If the last prompt token is among the edited positions, the first output token also gets a direct push.

The analogy is a note scribbled in the margin of the question sheet. The student writes the answer freely, but keeps glancing back at the note.

### 4.1 How many tokens, and which ones

| Intervention (Concept10) | Gemma2-2B O / C | Gemma2-9B O / C | Qwen2.5-32B O / C |
|---|---|---|---|
| Full sequence (FSSV) | 0.65 / 0.97 | 0.86 / 1.17 | 0.93 / 1.27 |
| Whole prompt | 0.54 / 1.12 | 0.71 / 1.41 | 0.88 / 1.58 |
| Last 4 prompt tokens | 0.69 / 0.83 | 0.77 / 1.03 | 1.08 / 1.24 |
| First 2 + last 2 | 0.70 / 0.82 | 0.92 / 1.14 | 1.16 / 1.33 |
| First 4 + last 4 | 0.69 / 0.85 | 0.89 / 1.09 | 1.13 / 1.30 |

*From the paper's Table 1. O is overall score, C is concept score, each the best over the grid and chosen independently, averaged over three seeds.*

Editing the whole prompt gives the highest concept scores and the lowest overall scores: the concept arrives and the answer falls apart. Prefix plus suffix generally beats prefix-only and suffix-only at equal budget. And more is not better, since two plus two tops both one plus one and four plus four.

Note that the O and C columns are each a grid maximum, so one row's two numbers may come from different hyperparameters.

### 4.2 The compute argument, sized correctly

The paper reports a 37 times reduction in overhead against FSSV. The arithmetic (author-checked): with a 20-token prompt and 128 generated tokens, FSSV performs 148 vector additions and PrOSV performs 4, and ${148 / 4 = 37}$.

The ratio is real, but the quantity it divides is tiny. The paper's own Table 6 estimates the FSSV addition at about ${3.2 \times 10^{-5}}$ percent of prefill cost on a Llama2-7B-sized model. Take PrOSV for what it does to output quality, not for the FLOPs.

### 4.3 What happens to attention

In the appendix the authors compare attention maps at layer 11 of Gemma2-2B, one layer after the intervention, for a single concept and a cake question.

![Absolute change in attention weights under prompt-only and full-sequence steering](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-fig5.webp)

*Figure 48 of the paper (Bao et al., 2026). Rows (a) and (b): attention increases and decreases under PrOSV. Rows (c) and (d): the same for full-sequence steering. Eight heads per row. Fine labels need zooming.*

The paper's reading: full-sequence steering drives tokens to attend heavily to the beginning-of-sequence token and weakens attention among the actual content tokens. PrOSV's changes are more local, mostly links to and from the edited positions. A related idea, preserving keys on purpose, appears in [activation steering via key-orthogonal projections](/blog/paper-reading/ai-interpretability/don-t-lose-focus-activation-steering-via-key-orthogonal-projections).

This is one concept, one prompt and one layer, so treat it as an illustration of a plausible mechanism, not as evidence for it.

Two more appendix results bear on mechanism. PrOSV and FSSV directions for the same concept have low cosine similarity (below 0.25, though never negative), so they are mostly different vectors. That is why you cannot take a trained full-sequence vector and simply apply it to four prompt tokens. PrOSV also tends to have larger direction norms (10 to 40, against under 10 for FSSV): fewer positions, harder push.

## 5. AxBench results at scale

The headline test trains vectors for Concept500 (500 concepts) on the two Gemma models and the first 100 concepts on Qwen2.5-32B. Hyperparameters are chosen on a development set of three concepts, which the paper says partly overlaps Concept500.

Two losses are used. The **language modeling** loss just maximizes the likelihood of a steered response. **SimPO** is a preference loss that asks the steered response to be preferred over a concept-neutral one.

![AxBench overall steering scores across methods and models](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-fig3.webp)

*Table 2 of the paper (Bao et al., 2026). Overall steering score from 0 to 2. Starred and daggered numbers are quoted from earlier papers.*

What the table supports:

- **PrOSV beats FSSV with joint training in all six cells.** With SimPO the gains are 0.803 against 0.769, 0.905 against 0.886, and 1.102 against 0.982.
- **Joint training beats factor selection in five of six cells.** The exception is SimPO on Gemma2-9B, 0.886 against the quoted 0.892. The authors rerun that baseline, get 0.877 (standard deviation 0.021 over ten random splits), and count joint training as ahead by 0.009.
- **Prompting is still strong.** It beats every steering vector on Gemma2-9B (1.075) and edges PrOSV on Qwen2.5-32B (1.060 against 1.049 for the language modeling loss). PrOSV with SimPO passes it on Gemma2-2B and Qwen.
- **Other baselines trail.** LoReFT, a rank-4 representation fine-tuning method, gets 0.701 and 0.777. DiffMean, the untrained difference-of-averages vector, gets about 0.3.

### 5.1 The oracle that the main table omits

The appendix reports, for FSSV with factor selection, a **fair** score (factor picked on half the test instructions, scored on the other half) and an **oracle** score (factor picked on all test instructions). The oracle is cheating, but it shows what a perfect dial setting could reach.

![Qwen2.5-32B overall scores for fair selection, joint training, oracle selection and prompt-only steering](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-3.webp)

On Qwen2.5-32B the oracle full-sequence vector scores 0.952 with the language modeling loss, above joint training at 0.919. With SimPO it scores 1.138, above both joint-trained FSSV (0.982) and PrOSV (1.102). On Gemma2-9B with SimPO the oracle reaches 1.022, above PrOSV's 0.905.

So joint training does not find the best factor. It finds a good one without looking at test data, which is the useful property, but the headroom is visible.

### 5.2 How big are the gaps?

Standard deviations across concepts are about 0.36 in the paper's Table 13. Treating concepts as independent, the standard error of a 500-concept mean is about ${0.37 / \sqrt{500} \approx 0.017}$, and about ${0.036}$ for 100 concepts (author-computed). A paired test across the same concepts would be tighter, but the paper reports none.

Each cell is also a single training seed. Gaps of 0.1 or more look safe. Gaps of 0.01 to 0.02, including the joint-training win on Gemma2-9B, do not.

## 6. What "without sacrifice" costs in practice

The authors then measure benchmark accuracy with a concept vector switched on, using tinyMMLU (multiple choice) and tinyGSM8K (arithmetic), both 100-item subsets.

| Method | 2B MMLU / GSM8K | 9B MMLU / GSM8K | Qwen 32B MMLU / GSM8K |
|---|---|---|---|
| Unsteered | 54.0 / 79.0 | 74.0 / 93.0 | 74.0 / 97.0 |
| Prompting | 53.7 / 61.0 | 62.1 / 88.6 | 63.8 / 93.4 |
| FSSV, language loss | 41.5 / 10.7 | 54.2 / 8.6 | 41.1 / 6.6 |
| FSSV, language loss, 50% factor | 50.8 / 33.6 | 71.4 / 75.2 | 62.7 / 82.0 |
| PrOSV, language loss | 52.9 / 50.5 | 55.4 / 68.4 | 58.4 / 78.2 |
| PrOSV, SimPO | 51.3 / 50.3 | 56.2 / 66.8 | 59.2 / 79.2 |

*Accuracy in percent, from the paper's Tables 3 and 16.*

Full-strength FSSV wrecks arithmetic, falling to single digits on the larger models. PrOSV keeps far more. Its GSM8K losses are 18 to 29 points, against 68 to 90 for FSSV. The paper writes these as percentages, but they are percentage points.

Still, 29 points of arithmetic is a sacrifice. So is MMLU falling from 74.0 to about 55 to 59 on the two larger models. And a full-sequence vector at half strength keeps more accuracy than PrOSV on Gemma2-9B and Qwen. The catch comes next.

### 6.1 The robustness trade

The adversarial test rewrites each instruction to explicitly ask the model to *avoid* the concept, then checks whether the vector still gets it in.

| Overall score under suppression | Gemma2-2B | Gemma2-9B | Qwen2.5-32B |
|---|---|---|---|
| Prompting | 0.102 | 0.080 | 0.125 |
| FSSV, language loss | 0.590 | 0.791 | 0.914 |
| FSSV, language loss, 50% factor | 0.095 | 0.124 | 0.149 |
| PrOSV, language loss | 0.427 | 0.582 | 0.707 |
| PrOSV, SimPO | 0.457 | 0.601 | 0.775 |

*From the paper's Table 18, averaged over 50 concepts.*

Turning the FSSV factor down buys accuracy and throws away robustness. PrOSV is less robust than full-strength FSSV, but holds much of it while keeping much more accuracy.

![Benchmark accuracy against overall score under concept-suppression attack](/imgs/blogs/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p-fig4.webp)

*Figure 4 of the paper (Bao et al., 2026). Up is better accuracy, right is better steering under attack. PrOSV sits above and to the right of the line traced by scaling the FSSV factor.*

That is the defensible claim: a better **frontier**, not a free lunch.

### 6.2 Long contexts

On tinyGSM8K the prompts run to about 1,000 tokens, and four edited tokens have to compete with all of them. With the language modeling loss, PrOSV's overall score is 0.36 on Gemma2-2B and 0.49 on Gemma2-9B, well below FSSV (0.66 and 0.64), because the concept barely appears (concept scores 0.33 and 0.51). On Qwen2.5-32B it recovers to 1.04 against 0.75.

The paper concludes that PrOSV holds up in long context only on the larger model. With three models from two families, I would not assume size is the cause.

## 7. What the paper claims about cost

Joint training adds a fifth hyperparameter to tune. With up to four values each, the authors count ${4^5 - 4^4 = 768}$ extra training runs up front. Factor selection instead costs 14 evaluations per vector, so they put break-even near ${768 / 14 \approx 55}$ vectors.

That is an upper-bound style estimate, and it equates a training run with one factor evaluation, which are not the same price. For a library of hundreds of concepts the direction of the argument still holds. For five concepts, grid search is simpler.

## 8. Critique and what would change my mind

**What is convincing.** The failure of the unit-factor baseline is dramatic, and the scaling argument explains it cleanly. PrOSV's win over FSSV is consistent across three models and two losses, and the arithmetic-accuracy gap is far larger than any plausible noise.

**What I hold more loosely.**

- The theory constrains the two learning-rate exponents to cancel. The specific values come from two added choices, and the experiments tune raw learning-rate values without showing a width sweep that isolates the exponent.
- The selected factor learning rates vary widely (${0.01}$ to ${20}$), and several full-sequence picks are only ${0.1}$, not far above the direction rate of ${0.04}$.
- One inconsistency: the search grid in the appendix's Table 10 lists factor learning rates of 0.1, 1, 10 and 20, but Table 11 reports 0.01 for one Qwen configuration.
- The Qwen baselines are the authors' own replication with factor sets they chose, and they say the tuning may not be optimal.
- PrOSV and FSSV are tuned separately, so the comparison is location plus its best hyperparameters, not location alone.
- All steering scores come from one LLM judge (gpt-4o-mini), which the authors note favours longer outputs.

**What would change my mind.** I would drop the claim that joint training matches per-concept selection if a paired, multi-seed rerun on Concept500 showed a fair-selection FSSV tying or beating joint-trained FSSV on two of the three models. I would drop the claim that prompt-only is better if a PrOSV given no extra location tuning lost to FSSV on a held-out concept set, or if its advantage vanished on a fourth model family.

**What I would try next.** Start with PrOSV using two prefix and two suffix tokens when your prompts are short and capability matters. Keep a full-sequence vector when the concept must survive hostile instructions or a long context. Check your own capability benchmark either way.

For neighbouring work, see [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more), which also steers less to keep more, and the [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), which asks what a prompt does to the hidden state in the first place.

## References

- Yuntai Bao, Qinfeng Li, Xinyan Yu, Ge Su, Wenqi Zhang, Liu Yan, Haiqin Weng, Jianwei Yin, Xuhong Zhang. *Towards Steering without Sacrifice: Principled Training of Steering Vectors for Prompt-only Interventions.* ICML 2026. [arXiv:2605.05983](https://arxiv.org/abs/2605.05983); [conference page](https://icml.cc/virtual/2026/poster/65745).
- Zhengxuan Wu et al. *AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders.* ICML 2025.
- Zhengxuan Wu et al. *ReFT: Representation Finetuning for Language Models.* NeurIPS 2024.
- Soufiane Hayou, Nikhil Ghosh, Bin Yu. *The Impact of Initialization on LoRA Finetuning Dynamics.* NeurIPS 2024.
