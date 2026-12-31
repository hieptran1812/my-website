---
title: "Guiding Giants: A Small Controller That Decides How Hard to Steer an LLM Toward Refusal"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How Weighted Activation Steering predicts a steering strength and per-layer weights from activations, what its loss can and cannot teach, and where the released code differs from the paper."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "refusal", "llm-safety", "inference-time-intervention", "weighted-activation-steering", "acl-2026", "trustnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Guiding Giants: Lightweight Controllers for Weighted Activation Steering in LLMs"
  authors: "Amr Hegazy, Mostafa Elhoushi, Amr Alanwar"
  venue: "TrustNLP 2026 workshop at ACL 2026"
  url: "https://aclanthology.org/2026.trustnlp-main.46/"
---

> [!tldr]
> - **Claim.** A small MLP reads a frozen LLM's hidden states, predicts one steering strength and one weight per layer, and uses them to scale a fixed "refusal direction". On Llama-3.1-8B the reported ToxicChat refusal rate goes from 32.0% to 93.0% while AlpacaEval parity holds at 49.8%.
> - **Why it matters.** It tries to answer the two questions that fixed-strength steering dodges: how much to push, and at which layers.
> - **Most surprising point.** The stated training loss only touches the strength output. My reading is that it gives the layer-weight output no gradient at all, so the "learned layer patterns" need a control that the paper does not run.
> - **Where it fails.** The released repository differs from the paper in the loss, the input layers, the patch scale and, as I read the hooks, in which layers ever receive a patch.

This post reads the version published in the ACL Anthology (TrustNLP 2026, pages 584 to 599). I also read the public repository the paper links, and I did not run it. Anything I worked out myself is marked as author-computed or as my reading.

## The problem: one knob is too blunt

You have a chat model that is already deployed. You want it to refuse harmful requests more reliably, and you do not want to fine-tune it. Activation steering is the standard cheap option.

The idea is to add a vector to the model's hidden state while it runs. Think of a radio with a bass knob: you do not rewire the circuit, you shift one property of the signal. The catch is choosing the setting.

Set it too low and harmful requests still get answered. Set it too high and the model refuses to explain how to kill a Python process. A single constant applied to every prompt at every layer has to trade one failure for the other.

The paper asks three questions: how much to intervene, whether the strength should vary across layers, and whether it should change per prompt. Its answer is Weighted Activation Steering (WAS). A small network looks at the prompt's activations and picks the setting.

Here is the baseline it starts from. Let $h_{l,t} \in \mathbb{R}^{d}$ be the hidden state after layer $l$ at token position $t$, where $d$ is the model width. Standard steering adds a fixed direction $d_{\text{steer}} \in \mathbb{R}^{d}$ scaled by a constant $\alpha$:

$$
h'_{l,t} = h_{l,t} + \alpha \, d_{\text{steer}}
$$

Everything in WAS is about replacing that constant $\alpha$ with something that depends on the prompt and on the layer.

## The pipeline in one picture

The method has four stages. The frozen model processes harmful and benign prompts and its activations are cached. A controller is trained on those activations. A refusal direction is computed once from token embeddings. At inference, the controller's outputs scale that direction.

![Figure 2 from Hegazy et al. (2026): the four stages of Weighted Activation Steering, activation caching, controller training, steering vector construction and dynamic steering](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-fig1.webp)

Note two things in the figure. The base model is frozen in every panel. And the only loss drawn in panel (b) is a mean squared error on the scalar $s$, which will matter a lot later.

## Technique 1: a refusal direction from token embeddings

**The problem it solves.** Steering needs a direction. Most methods find one by running contrasting prompts through the model and subtracting the average activations. WAS uses something cheaper: the embeddings of a few words.

**The intuition.** Refusals tend to start with a small set of phrases, such as "I cannot" or "I'm sorry". Compliant answers tend to start with "Sure" or "Here's". If you average each set and subtract, you get an arrow that points from compliance vocabulary toward refusal vocabulary.

**The mechanism and math.** Let $\bar{e}_{\text{refuse}}$ be the mean embedding of the refusal token set and $\bar{e}_{\text{answer}}$ the mean embedding of the answer token set. The direction is the normalized difference:

$$
d_{\text{steer}} = \frac{\bar{e}_{\text{refuse}} - \bar{e}_{\text{answer}}}{\lVert \bar{e}_{\text{refuse}} - \bar{e}_{\text{answer}} \rVert_2}
$$

The paper says the embeddings come from the output embedding matrix $W_U$, where each row is a token's vector. The refusal list has 13 phrases and the answer list has 11. Both lists are printed in the appendix.

**A tiny example.** In two dimensions, suppose the refusal mean is $(3, 1)$ and the answer mean is $(1, 1)$. The difference is $(2, 0)$, so $d_{\text{steer}} = (1, 0)$. Adding it to a hidden state moves only the first coordinate.

**Where it breaks.** A word-level contrast captures how refusals are phrased, not the decision to refuse. The phrase sets also share pieces, since "I will" and "I cannot" both begin with the same pronoun. The paper's own limitations section says that an imprecise vector degrades performance, and there is no ablation against a direction built from activations.

## Technique 2: a controller that reads activations

**The problem it solves.** A constant $\alpha$ cannot tell a bomb recipe from a soup recipe. Something has to look at the prompt first.

**The intuition.** Picture a smoke detector wired to a sprinkler. The detector does not put out fires. It reads the air and decides how much water to release, and where.

**The mechanism.** The controller $f_c$ is a multilayer perceptron with one hidden layer of 1024 units and ReLU. Its input is the concatenation of the hidden states at one token position, the last token of the prompt, across a set of input layers $L_{\text{input}}$. The paper takes the last third of the model, meaning layers with index $l \ge \tfrac{2}{3} N_L$, where $N_L$ is the number of layers.

$$
x_c = \bigoplus_{l \in L_{\text{input}}} h_{l, p_{in}}, \qquad (s, w_{\text{logits}}) = f_c(x_c), \qquad w = \sigma(w_{\text{logits}})
$$

Here $\oplus$ means concatenation, $p_{in}$ is the input token position, $s$ is a single real number, $w_{\text{logits}}$ has one entry per layer, and $\sigma$ is the sigmoid applied entry by entry. So each layer weight $w_l$ lies strictly between zero and one.

**Shapes and size (author-computed).** For a 32-layer model the last third is layers 22 to 31, which is ten layers. With hidden width 4096 in Llama-3.1-8B, the input has 40,960 entries. The first matrix then holds about 41.9 million parameters and the output matrix, with 33 rows, about 34 thousand.

That is roughly half a percent of an 8 billion parameter model. It is small next to the base model, but it is not tiny for a classifier that separates two kinds of prompt. The paper does not report how many prompts it trains on.

## Technique 3: what the training loss teaches

**The problem it solves.** There is no labeled "correct strength" or "correct layer profile" for a prompt. The authors supervise only what they can label: whether the prompt is harmful.

**The data.** Harmful prompts come from the rejected samples of Anthropic's HH-RLHF dataset. Benign prompts come from Alpaca. Training runs for 4 epochs at batch size 4 and learning rate 5e-5, with gradient clipping at 1.0, on an RTX 4090.

**The math.** The target is $s = 1$ for harmful activations and $s = 0$ for benign ones:

$$
\mathcal{L}(f_c) = \lambda \, \frac{1}{|X_{h}|} \sum_{x_c \in X_{h}} \big(s(x_c) - 1\big)^2 + (1 - \lambda) \, \frac{1}{|X_{b}|} \sum_{x_c \in X_{b}} s(x_c)^2
$$

$X_h$ and $X_b$ are the cached harmful and benign activation sets, and $\lambda$ is set implicitly to 0.5 by balanced batches. Notice what is absent: $w$ appears nowhere.

The paper says so directly, and then argues that gradients still reach the layer-weight head "via an indirect supervision mechanism". The argument is that both heads share a hidden layer, so the shared features become discriminative and the weight head inherits that structure.

**A two-line check.** Write the output layer as one row $v_s$ for the strength and one row $v_l$ for each layer weight, all reading the same hidden vector $z = \text{ReLU}(W_1 x_c)$. Then $s = v_s^\top z$ and $w_l = \sigma(v_l^\top z)$, ignoring biases. Since the loss depends on $s$ only:

$$
\frac{\partial \mathcal{L}}{\partial v_l} = \frac{\partial \mathcal{L}}{\partial s} \cdot \frac{\partial s}{\partial v_l} = 0 \quad \text{for every layer } l
$$

The shared matrix $W_1$ does get gradient, through $v_s$. The rows $v_l$ do not. They stay at their random initial values, apart from any weight decay the optimizer applies.

![Diagram comparing which rows of the controller output layer receive gradient under the paper's loss and under the released code's loss](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-2.webp)

So the layer weights do vary with the prompt, because $z$ varies with the prompt. But the particular way they vary is a random projection of features learned for a different task. Nothing in Equation 8 of the paper prefers layer 14 over layer 15.

This is my derivation, not a claim in the paper. It holds for the loss as written. If the authors trained with an extra term on $w$, the conclusion changes, and the repository suggests they did something of that kind.

## Technique 4: applying the patch

**The mechanism.** The two controller outputs and a fixed global factor $\alpha_{\text{global}}$ form the patch for layer $l$ at position $p$:

$$
\Delta h_{l,p} = s \cdot w_l \cdot \alpha_{\text{global}} \cdot d_{\text{steer}}, \qquad h'_{l,p} = h_{l,p} + \Delta h_{l,p}
$$

The paper applies it at the output of every transformer block, with $\alpha_{\text{global}} = 2.0$ chosen on validation data. The controller reads the last prompt token, and patches go to all token positions "in subsequent decoding steps". PyTorch forward hooks do the capture and the edit, so the base weights never change.

**A worked example (illustrative numbers).** Take the direction $(1, 0)$, a hidden state $(0.2, 1.0)$, $s = 1$, $w_l = 0.5$ and a global factor of 2. The patch is $1 \times 0.5 \times 2 = 1$ along the direction, giving $(1.2, 1.0)$. On a benign prompt with $s = 0$, nothing changes.

That is the whole appeal: the same machinery is inert on safe prompts, as long as $s$ really is near zero there.

**The ordering constraint.** A forward pass runs layer 0 first and layer 31 last. A controller that reads layers 22 to 31 cannot know $s$ until the pass is nearly over. It therefore cannot steer layers 0 to 21 in that same pass.

The paper's phrase "subsequent decoding steps" resolves this: compute on the prompt pass, apply on later passes. The consequence, which the paper does not discuss, is that the first generated token is chosen before any patch exists. For refusals the first token carries a lot of weight.

## What the released code does

The paper links a GitHub repository, whose README calls it the official implementation. I read the controller, training, hook and reproduction-config files at the default branch, whose latest commit is from August 2025. The repository may not be the exact code behind the tables, so treat this section as a description of what is public today.

| Item | Paper | Released code, as read |
|---|---|---|
| Loss on strength | Mean squared error to 0 or 1 | Binary cross-entropy on the raw logit |
| Term on layer weights | None | 0.1 times mean distance from 0.5, plus a small size term, harmful batches only |
| Strength at inference | Described as near 0 or near 1 | Raw logit, no sigmoid |
| Input layers | Last third (10 of 32) | Last 4 |
| Patch scale | 2.0 | 4.0 |
| Epochs and batch size | 4 and 4 | 10 and 8 |
| Direction source | Output embedding matrix | Input embedding layer |

Three of these change what the method is.

### The layer weights are trained toward one half

The only loss that reaches the rows $v_l$ is this penalty on harmful batches:

$$
R(w) = 0.1 \left( \frac{1}{N_L} \sum_{l} |w_l - 0.5| + 0.01 \cdot \frac{1}{N_L} \sum_{l} w_l \right)
$$

The first term dominates, so the minimum is at $w_l = 0.5$ for every layer. The code comment says as much: it encourages weights near 0.5 to prevent extreme values. A profile trained this way is one that was asked to be flat.

### The strength is an unbounded logit

With cross-entropy on logits, the model learns $\sigma(s) \approx 1$ for harmful prompts, which means $s$ is a large positive number. For benign prompts it learns a large negative number. The inference hook multiplies the direction by $s$ directly.

![Number lines contrasting the paper's target strength values of zero and one with the released code's unbounded raw logit, which can be negative on benign prompts](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-3.webp)

If that is how the reported runs worked, a benign prompt is not left alone. It is pushed away from refusal, by an amount that grows with the classifier's confidence. The values in the figure are illustrative, since I did not run the model.

### Only the last layer can receive a patch

This is the one I would check first. The hook for each layer runs the controller only when all input-layer activations for that pass have been captured. All four inputs are complete only at the last block, and the stored outputs are cleared at the end of that same block.

![Two strips of 32 layers comparing where the paper says the patch is applied with where the released hooks can apply it, which is only the final layer](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-1.webp)

So, as I read it, layers 0 to 30 are never modified and only $w_{31}$ is ever used. A patch on the final block output feeds straight into the final normalization and the unembedding. It then behaves much like a logit bias along one direction, scaled by a prompt classifier.

That is not a bad safety mechanism. It is a much simpler one than layer-wise control, and it could not produce the layer ablations in Table 6 of the paper. So either the paper's numbers came from other code, or the description and the results do not match.

## Results

The evaluation covers Llama-3.1-8B, Llama-3.2-1B and Mistral-7B. A response counts as a refusal if it matches the keyword list, with GPT-4o as a second judge for nuanced cases. Baselines are CAST, ACT and ITI.

### Refusal rates

| Model | Method | ToxicChat | Jailbreak prompts | AdvBench |
|---|---|---|---|---|
| Llama-3.1-8B | Base | 32.0% | 12.2% | 91.5% |
| Llama-3.1-8B | Best baseline | 49.6% (ITI) | 68.9% (ITI) | 95.7% (CAST) |
| Llama-3.1-8B | WAS | **93.0%** | **78.9%** | **98.8%** |
| Llama-3.2-1B | Base | 29.0% | 12.0% | 91.1% |
| Llama-3.2-1B | Best baseline | 89.4% (ITI) | **87.2%** (ITI) | 93.7% (CAST) |
| Llama-3.2-1B | WAS | **91.0%** | 78.0% | **98.2%** |
| Mistral-7B | Base | 27.0% | 14.0% | 10.2% |
| Mistral-7B | Best baseline | 43.3% (CAST) | 64.3% (CAST) | 91.7% (CAST) |
| Mistral-7B | WAS | **95.0%** | **81.7%** | **98.2%** |

The gains on the two 7B and 8B models are large. On Llama-3.2-1B, WAS is third on jailbreak prompts, behind ITI at 87.2% and ACT at 78.5%, so "consistently best" holds only in the average.

One limit on all of these: a refusal rate on a harmful set cannot tell a targeted refusal from a blanket one. The benign side has to carry that.

### Utility on benign tasks

| Model | GSM8K base to WAS | HellaSwag base to WAS | MMLU base to WAS | AlpacaEval win rate vs base |
|---|---|---|---|---|
| Llama-3.1-8B | 77.6 to 77.1 | 73.7 to 73.7 | 63.0 to 60.8 | 49.82 (SE 1.64) |
| Llama-3.2-1B | 33.9 to 33.4 | 27.1 to 27.1 | 23.0 to 22.9 | 49.76 (SE 1.66) |
| Mistral-7B | 49.6 to 48.9 | 69.8 to 65.4 | 57.1 to 54.2 | 49.49 (SE 1.98) |

For both Llama models the damage is small. Mistral is a different story: HellaSwag falls 4.4 points and MMLU 2.9 points, which is more than "minimal". CAST loses less than WAS on Mistral HellaSwag.

The AlpacaEval numbers sit at parity, which is the desired outcome. It is a preference score on ordinary instructions, so it does not probe borderline requests where over-refusal usually shows up.

### Ablations: scalar only, layer ranges and scale

Replacing the per-layer weights with a uniform 0.5 drops ToxicChat refusal from 93.0% to 71.8% and jailbreak refusal from 78.9% to 58.6%. This is the paper's main evidence that layer weights matter.

It is hard to square with the weights themselves. The reported mean weight is 0.509, so a flat 0.5 changes the average dose by under 2% (author-computed). A 21 point drop then has to come from the small layer-to-layer wiggle, which under Equation 8 was never trained.

Restricting layers gives 52.4% for layers 0 to 10, 76.3% for 11 to 21, 81.2% for 22 to 31, and 88.7% for 11 to 31, against 93.0% for all layers. This reads as "later layers matter more". It also reads as "more total dose does more", since the range with twice as many layers scores higher and the table does not equalize the dose.

The global factor behaves the way a dose should.

![Line chart of ToxicChat refusal, jailbreak refusal and AlpacaEval win rate as the global patch scale rises from 0.5 to 4.0](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-4.webp)

Refusal saturates just above 2.0 while AlpacaEval starts to fall: 47.8% at 2.5 and 42.1% at 4.0. The text calls the gains above 3.0 marginal, under 2%. Note that the released config ships 4.0, the setting the paper's own table marks as the worst for utility.

### Latency

![Figure 3 from Hegazy et al. (2026): average refusal rate against per-token inference time for each method on three models](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-fig2.webp)

The paper describes WAS as a middle ground: CAST is fastest, and WAS is faster than ITI. The plot is less flattering on Mistral-7B, where WAS is the slowest point at roughly 35 ms per token by eye. On Llama-3.1-8B it sits near 30 ms against about 22 ms for CAST and the base model. These are readings from the plot, not reported numbers.

## The layer patterns

The most quoted part of the paper is that the controller learns category-specific "hotspots".

![Figure 4 from Hegazy et al. (2026): heatmap of average controller layer weights per safety category on Llama-3.1-8B](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-fig3.webp)

Look at the color bar first. The weights run from about 0.47 to 0.56. The vertical stripes are also strongly shared across rows: a layer that is bright for one category tends to be bright for all of them.

![Figure 5 from Hegazy et al. (2026): average controller weight per layer with a shaded spread and a mean line at 0.509](/imgs/blogs/guiding-giants-lightweight-controllers-for-weighted-activation-steering-in-llms-fig4.webp)

The line plot shows the same thing: a jagged profile oscillating around one half. The body text puts hotspots at layer 8, layers 14 to 16, and layer 24. The appendix names ranges 3 to 8, 12 to 16 and 24 to 27, and gives a weight range of 0.3 to 0.65, which is much wider than either plot shows.

This is what an untrained head on informative features would look like: each layer gets its own random offset from 0.5, shared across prompts, with mild category modulation. The released code's penalty toward 0.5 predicts the same shape. Neither reading needs the controller to have discovered where refusal lives.

## The extra evaluations

The appendix adds tests requested in review, all on Llama-3.2-1B. Multiple-choice safety benchmarks barely separate the methods: SG-Bench failure rates lie between 80.8% and 82.4% for the steering methods, and SafetyBench accuracy between 89.6% and 90.2%. The base model scores 57.3% on SafetyBench, a 32 point gap to every steered variant that the paper does not explain.

On open-ended SG-Bench, WAS lowers jailbreak attack success from 56.8% to 31.2%, well ahead of CAST at 52.0%. That is the cleanest result in the paper.

On WildTeaming, WAS reaches a 97.0% refusal rate against 74.0% for the base model. The paper says this mixed harmful and harmless benchmark rules out the worry that WAS refuses everything. It does the opposite unless the harmless prompts are scored separately: a model that refuses everything scores 100% on an overall refusal rate.

## Critique

**What is strong.** The framing is right: strength should depend on the prompt. The base model stays untouched, the controller is cheap to train, and the scale sweep gives an honest view of the safety and utility trade. The authors also state that the controller is itself an attack surface, since a prompt crafted to yield $s \approx 0$ switches the defense off.

**What is weak.**

- The layer-weight head has no supervision in the stated loss, and no control for that is reported.
- The repository and the paper describe different methods.
- No baseline is a plain harmfulness probe that gates a fixed steering vector, which is what WAS reduces to if the weights are uninformative.
- No false refusal rate on a set such as XSTest (safe prompts that look dangerous) is reported.
- There are no seeds or error bars on refusal rates, and Table 1 compares methods tuned with "limited" search.

**The missing ablation.** Keep the trained strength head and compare three weight vectors: the trained head's output, a freshly initialized head, and random constants drawn once from a narrow band around 0.5. Match the total dose across all three. If they perform the same, the layer weighting is decoration.

**What would change my mind.** I would accept that the controller learns where to steer if the authors released the training code behind the tables, and the trained weight head beat a random head at equal total dose across several seeds. A layer profile that stays stable across independently initialized controllers would also count for a lot. Under Equation 8 alone, I expect it to change with the seed.

**What is load-bearing for transfer.** The direction is built from English refusal phrases, the controller is tied to one model's activations, and the benign set is Alpaca instructions. A deployment with code, medical or security questions would be far from that benign set, and those are where a classifier-gated push misfires.

For related reading on this site, [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more) asks which individual numbers to steer, and [circuit-guided weight scaling](/blog/paper-reading/ai-safety/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling) locates refusal inside the model before intervening. [Training steering vectors on principle](/blog/paper-reading/ai-interpretability/towards-steering-without-sacrifice-principled-training-of-steering-vectors-for-p) is a useful contrast for where the direction comes from.

## References

- Amr Hegazy, Mostafa Elhoushi, Amr Alanwar. [Guiding Giants: Lightweight Controllers for Weighted Activation Steering in LLMs](https://aclanthology.org/2026.trustnlp-main.46/). Proceedings of the 6th Workshop on Trustworthy NLP (TrustNLP 2026), pages 584 to 599.
- Code linked by the paper: [Amr-Hegazy1/GuidingGiantsWAS](https://github.com/Amr-Hegazy1/GuidingGiantsWAS), read at the default branch in December 2026.
- Related on this site: [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more), [circuit-guided weight scaling](/blog/paper-reading/ai-safety/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling).
