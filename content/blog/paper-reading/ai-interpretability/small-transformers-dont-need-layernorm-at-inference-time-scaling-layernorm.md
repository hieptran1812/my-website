---
title: "Small Transformers Don't Need LayerNorm at Inference Time: what removal buys interpretability"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How fine-tuning swaps every LayerNorm in GPT-2 for a fixed linear map, what it costs, and which interpretability tools actually get better as a result."
tags: ["paper-reading", "mechanistic-interpretability", "layernorm", "direct-logit-attribution", "attribution-patching", "confidence-neurons", "attention-sinks", "gpt-2", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Small Transformers Don't Need LayerNorm at Inference Time: Scaling LayerNorm Removal to GPT-2 XL and Implications for Mechanistic Interpretability"
  authors: "Luca Baroni, Galvin Khara, Joachim Schaeffer, Marat Subkhankulov, Stefan Heimersheim"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2507.02559"
---

> [!tldr]
> Every LayerNorm in GPT-2 Small, Medium, Large and XL can be replaced by a fixed linear map, using a short fine-tune that removes one normalization at a time. On OpenWebText the LayerNorm-free XL model loses about ${0}$.025 nats of cross-entropy to a fine-tuned control. Direct logit attribution becomes exact and GPT-2's confidence neurons stop working, but attribution patching does not improve. The surprising part is that negative result. The weak spot is robustness: the XL variant blows up on a few sequences from The Pile that contain characters rare in its fine-tuning data.

A note on the source before we start. The ICLR 2026 listing titles the paper "Small Transformers Don't Need LayerNorm at Inference Time". I read arXiv version 1, which is titled "Transformers Don't Need LayerNorm at Inference Time", because the OpenReview PDF refused automated access. Numbers below come from that version, and the camera-ready may differ.

## The problem: one division that couples everything

LayerNorm (LN) sits in front of every attention block, every MLP and the output layer of a transformer. It takes the residual stream vector $x$ at one token position and rescales it:

$$
\mathrm{LN}(x) = \frac{x - \mu}{\sigma} \odot \gamma + \beta, \qquad \mu = \frac{1}{H}\sum_{h=1}^{H} x_h, \qquad \sigma = \sqrt{\frac{1}{H}\sum_{h=1}^{H} (x_h - \mu)^2 + \epsilon}
$$

Here $H$ is the model width, $\mu$ is the mean of the vector's entries, $\sigma$ is their standard deviation, $\gamma$ and $\beta$ are a learned gain and bias, $\odot$ is element-wise multiplication, and $\epsilon$ prevents division by zero.

Three of the four operations are harmless for analysis. Subtracting the mean is linear, and so are the gain and bias. The division by $\sigma$ is not. It depends on the whole vector, so the contribution of any one component is rescaled by everything else that was written to the stream.

That is why interpretability researchers usually "freeze" the LN scale, meaning they pretend $\sigma$ is a constant, which is an approximation with a real error.

![Two panels contrasting LayerNorm, which puts every token vector on one circle and erases length, with a constant divisor that keeps directions and relative lengths](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-1.webp)

The sketch above shows the geometric difference. LN maps every token vector onto the same sphere, so "how long was this vector" is thrown away. A constant divisor shrinks all vectors equally, so long ones stay long. The question of the paper is whether a trained model needs that erasure, or whether it can learn to live without it.

## Technique 1: FakeLN, a divisor that never moves

**The problem it solves.** You want the model to behave as before, but with no per-token division at inference time.

**Intuition.** A thermostat that measures each room separately is replaced by one fixed setting chosen to suit the average room. Most rooms are fine. Unusual rooms are the risk.

**Mechanism.** FakeLN keeps the mean subtraction, gain and bias, and replaces the per-token $\sigma$ with one frozen scalar:

$$
\mathrm{FakeLN}(x) = \frac{x - \mu}{\sigma^{\mathrm{avg}}} \odot \gamma + \beta, \qquad \sigma^{\mathrm{avg}} = \frac{1}{BS}\sum_{b=1}^{B}\sum_{s=1}^{S} \sigma_{b,s}
$$

Here $B$ is the batch size, $S$ is the sequence length, and $\sigma_{b,s}$ is the standard deviation at batch row $b$ and position $s$. The average is measured at the moment a given LN is removed, then frozen. For GPT-2 Small and Medium a single large batch is enough to estimate it. For Large and XL the authors track it with an exponential moving average over new batches before freezing.

The whole map is now affine: a matrix times $x$ plus a vector. It can be folded into the neighbouring weights, so the deployed model has no normalization step at all.

**Worked example.** Take two token vectors that are already mean-zero, with standard deviations ${2}$ and ${6}$. LN divides the first by ${2}$ and the second by ${6}$, so both come out with standard deviation ${1}$. FakeLN with $\sigma^{\mathrm{avg}} = 3$ sends them to ${0}$.67 and ${2}$. The second is still three times the first, which downstream layers have never seen before. (These numbers are mine, chosen to make the arithmetic visible.)

**When it fails.** Inputs with unusually large residual vectors are no longer pulled back into range, as XL shows below.

## Technique 2: wean the model off one LayerNorm at a time

**The problem it solves.** Swapping all LNs at once breaks the model beyond repair. The authors say plainly that removing them simultaneously "irreparably breaks the model's performance".

**Intuition.** It is like removing scaffolding one plank at a time and letting the building settle after each one.

**Mechanism.** Every LN gets a type and a layer index. There are four types: the norm before the MLP, the norm feeding the query and key path, the norm feeding the value path, and the final norm before the unembedding. Splitting the attention norm into a query/key copy and a value copy is unusual, and they report it improves stability.

The order is fixed. After an ordinary warm-up fine-tune, they remove the MLP norms layer by layer, then the query/key norms, then the value norms, then the final one. Between removals the model is fine-tuned on OpenWebText for a fixed gap of steps so the loss spike can settle.

![Timeline of GPT-2 XL fine-tuning from step 0 to 800 showing the MLP, query and key, value and final normalization removals in sequence](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-4.webp)

The timeline above is drawn from the XL schedule in Appendix B. MLP norms come out every ${4}$ steps from step ${50}$ to ${238}$. Query/key norms follow from step ${242}$ to ${430}$, value norms from ${434}$ to ${716}$ with a wider gap of ${6}$, the final norm at ${722}$, and training stops at ${800}$. The value path gets the widest gap for a reason: exploding gradients happen most often during its removal.

The schedule differs by size:

| Setting | Small | Medium | Large | XL |
| --- | --- | --- | --- | --- |
| Fine-tuning steps | 300 | 500 | 600 | 800 |
| Learning rate | 6e-4 | 6e-4 | 3e-4 | 1e-4 |
| Auxiliary loss weight | 0.1 | 0.1 | 0.03 | 0.01 |
| Gap for MLP and query/key norms | 2 | 2 | 4 | 4 |
| Gap for value norms | 3 | 3 | 6 | 6 |
| GPU hours, LN-free run | 1.5 | 3.5 | 8 | 26 |

## Technique 3: an auxiliary loss that keeps token norms similar

**The problem it solves.** Once per-token normalization is gone, a position with a very large residual vector produces large gradients. That can blow up training.

**Intuition.** If you take away the automatic volume control, ask the speakers to talk at similar volumes themselves.

**Mechanism and math.** They add a penalty at the final norm on how much the per-position standard deviation varies:

$$
L_{\mathrm{aux}} = \lambda \cdot \mathbb{E}_{b,s}\left[(\sigma_{b,s} - \hat\sigma)^2\right], \qquad \hat\sigma = \frac{1}{|M|}\sum_{(b,s)\in M} \sigma_{b,s}
$$

Here $\lambda$ is the weight from the table, $\hat\sigma$ is the target, and $M$ is the set of positions used to compute the target. $M$ excludes position ${0}$ and end-of-text tokens, because those have persistently higher variance in GPT-2. The penalty itself is still applied to every position. It is placed only at the final norm because every residual stream passes through it.

**Worked example.** Suppose four positions have standard deviations ${12}$, ${3}$, ${3}$ and ${3}$, where the ${12}$ is position ${0}$. The target excludes it, so $\hat\sigma = 3$. The squared deviations are ${81}$, ${0}$, ${0}$ and ${0}$, their mean is ${20}$.25, and with $\lambda = 0.1$ the penalty is ${2}$.025. All of it comes from position ${0}$ (my numbers).

**Why it matters later.** The target excludes the first token, but the penalty pushes the first token toward everyone else. Keep this in mind when we reach attention sinks.

## Results: the cost is small, mostly

![Figure 1 from Baroni et al.: main training loss during LayerNorm removal for all four GPT-2 sizes, with the original OpenWebText loss as a grey line](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-fig1.webp)

In the paper's Figure 1, the largest spikes come when the MLP norms are removed, which is also the first type removed. The query/key and value removals barely register in the main loss.

The control is a "vanilla" fine-tune: the same steps and learning rate schedule, no auxiliary loss, no LN removal. It separates the effect of fine-tuning from the effect of removing LN. Losses below are mean cross-entropy (lower is better), over ${10}$.2M tokens for The Pile and The Pile-filtered and ${4}$.5M tokens for OpenWebText.

| Model | OpenWebText | The Pile | Pile-filtered |
| --- | --- | --- | --- |
| Small original | 3.1006 | 2.8450 | 2.7899 |
| Small vanilla | 3.0126 | 2.8511 | 2.8112 |
| Small LN-free | 3.0797 | 2.8852 | 2.8757 |
| Medium original | 2.8145 | 2.5163 | 2.5390 |
| Medium vanilla | 2.7390 | 2.5752 | 2.5724 |
| Medium LN-free | 2.7642 | 2.6579 | 2.6352 |
| Large original | 2.6623 | 2.5320 | 2.4347 |
| Large vanilla | 2.6240 | 2.6233 | 2.5074 |
| Large LN-free | 2.6384 | 2.7504 | 2.5159 |
| XL original | 2.5567 | 2.4436 | 2.3739 |
| XL vanilla | 2.4799 | 2.4673 | 2.3821 |
| XL LN-free | 2.5052 | 130.2197 | 2.3992 |

"Pile-filtered" drops sequences containing tokens that appear in The Pile but never in OpenWebText, mostly control characters from formatting differences.

Here are some differences I computed from that table. On OpenWebText, every LN-free model beats the original checkpoint, by ${0}$.02 to ${0}$.05. That is a fine-tuning effect, so the fair comparison is against vanilla, where LN-free is worse by ${0}$.014 to ${0}$.067. On Pile-filtered, the gap to the original is ${0}$.025 to ${0}$.096. A gap of ${0}$.025 nats raises perplexity by about ${2.6}$ percent; ${0}$.086 (Small) raises it by about ${9}$ percent.

The authors also report that training longer does not close the gap to vanilla. It stays roughly constant, which suggests LN buys a small persistent benefit that fine-tuning cannot recover.

### The XL failure on The Pile

The ${130}$.22 in the last row is not a typo. The median per-token loss is ${1}$.09 for XL LN-free against ${1}$.01 for the original, and the ${99.9}$ percent range tops out near ${48.6}$ against ${43.0}$. The mean is destroyed by three sequences out of the ${10{,}000}$ in the set.

In those sequences, per-token losses climb into the hundreds of thousands and beyond (the paper says up to ${5}$ million). The trigger is a token that is absent from OpenWebText, such as a tab or form-feed character, after which the following tokens are scored as nearly impossible.

A rough sanity check of mine: three sequences of about ${1{,}000}$ tokens at ${400{,}000}$ nats each, spread over ${10}$.2M tokens, adds about ${120}$ to the mean. That matches the reported value. My reading of the mechanism is that an out-of-distribution token inflates the residual stream, and with a fixed divisor nothing pulls it back, so logits grow without bound. The paper describes the overconfidence but does not test this cause.

The lesson for deployment is direct. An LN-free model is fine on data like its fine-tuning data, and it has lost a safety rail for data that is not.

## Technique 4: direct logit attribution becomes exact

**The problem it solves.** You want to know how much one attention head pushed up the correct next token.

**Intuition.** The "direct effect" (DE) is what you lose if you erase that head's output from the final residual stream and change nothing else. Direct logit attribution (DLA) is the shortcut: push the head's output alone through the final layers.

**Math.** With $r$ the final residual stream, $c$ the output of one component and $W_U$ the unembedding matrix:

$$
\mathrm{DE}(c) = \mathrm{LN}(r)\,W_U - \mathrm{LN}(r - c)\,W_U, \qquad \mathrm{DLA}(c) = \mathrm{LN}_{\mathrm{cached}}(c)\,W_U
$$

$\mathrm{LN}_{\mathrm{cached}}$ reuses the standard deviation measured on the full $r$. DE uses two different standard deviations, one for $r$ and one for $r - c$. DLA uses only one. With FakeLN both use $\sigma^{\mathrm{avg}}$, the bias cancels in the difference, mean subtraction is linear, and the two expressions are identical.

**Worked example.** Take a tiny width of ${4}$, gain ${1}$, bias ${0}$. Let $c = (2,-2,0,0)$ and the rest of the stream be $(1,1,-1,-1)$, so $r = (3,-1,-1,-1)$. All three are mean-zero. The logit we care about reads the first entry.

![Worked example comparing the true direct effect with the frozen-scale shortcut under LayerNorm, and showing they coincide under a constant divisor](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-2.webp)

The standard deviation of $r$ is $\sqrt{3} \approx 1.732$, and of $r - c$ is exactly ${1}$. So DE is $3/1.732 - 1/1 = 0.73$, while DLA is $2/1.732 = 1.15$. The shortcut overstates the effect by ${0}$.42, more than half of the truth. With a constant divisor of ${1}$.5, both give ${1}$.33. (The vectors are invented for illustration.)

**Results.** The authors measure the normalized mean absolute error (NMAE) between the two over all attention heads of GPT-2 Small, on ${1{,}000}$ sequences of ${512}$ tokens:

$$
\mathrm{NMAE} = \frac{\frac{1}{N}\sum_{i=1}^{N} |\mathrm{DLA}_i - \mathrm{DE}_i|}{\frac{1}{N}\sum_{i=1}^{N} |\mathrm{DE}_i|} \times 100\%
$$

| Model | NMAE (95% confidence interval) |
| --- | --- |
| GPT-2 Small original | 49.07% (29.92 to 66.10) |
| GPT-2 Small vanilla | 57.85% (38.52 to 74.52) |
| GPT-2 Small LN-free | 0.00% (0.00 to 0.00) |

The first two rows are the informative ones: the frozen-scale shortcut is off by about half on a model that many circuit studies use. The third row is guaranteed by algebra. It is a good unit test that the removal worked, not an independent discovery. It also says nothing about indirect effects, which still run through attention softmaxes and MLP nonlinearities.

## Technique 5: attribution patching, the negative result

**The problem it solves.** Activation patching asks which activation matters for a behaviour: copy it from a "clean" run into a "corrupted" run and measure the change. It needs one forward pass per site.

$$
\Delta = f\big(x_{\mathrm{corr}};\, a_l \leftarrow a_l(x_{\mathrm{clean}})\big) - f(x_{\mathrm{corr}})
$$

Attribution patching estimates every $\Delta$ from two forward passes and one backward pass with a first-order Taylor expansion:

$$
\Delta \approx \nabla_{a_l} f(x_{\mathrm{corr}}) \cdot \big(a_l(x_{\mathrm{clean}}) - a_l(x_{\mathrm{corr}})\big) = \Delta_{\mathrm{attr}}
$$

Here $f$ is a metric such as the logit difference between two names, $a_l$ is the activation at layer $l$, and $x_{\mathrm{clean}}$ and $x_{\mathrm{corr}}$ are the two prompts.

**Why LN was the suspect.** After mean removal, LN projects vectors onto a sphere. A straight-line gradient at one point of a sphere is a poor predictor of where a large step lands. LN had been called "a particularly thorny nonlinearity" for attribution patching. If that were the main problem, removing LN should fix it.

**Setup.** They used ${480}$ indirect object identification (IOI) prompts, the "Sara gave a computer to ..." task, with names, places and objects varied. They patched the residual stream before each block, where attribution patching is known to do badly.

![Figure 2 from Baroni et al.: activation patching on the top row and attribution patching on the bottom row, for original, vanilla and LN-free GPT-2 Small](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-fig2.webp)

In the paper's Figure 2, compare the top row with the bottom row in the third column. The top row shows a strong bar at the second "Sara" position through the early layers. The bottom row, attribution patching, is pale there in all three models, the LN-free one included.

**The number.** For each layer they sum the absolute attribution error over positions for vanilla and subtract the same sum for LN-free, so positive means LN-free is better. Averaged over layers the improvement is $\mu = -0.026$ with standard deviation $\sigma = 0.082$. With ${12}$ layers, my back-of-envelope standard error is ${0}$.024, so the mean is about one standard error from zero.

**What it means.** LN is not what limits attribution patching here. The remaining suspects are the attention softmax and the MLP activations, which every patched residual stream still passes through. Treat that as the authors' inference, since they did not isolate either one. If you rely on fast circuit discovery, this is a useful warning; [optimal ablation](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability) and [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) deal with related questions about what to trust in an attribution.

## First tokens stop being special

In ordinary transformers, the first position has a residual norm far larger than other positions, and many heads dump attention on it (an "attention sink"). See [StreamingLLM and attention sinks](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks) for the background.

![Figure 3 from Baroni et al.: residual stream L2 norm by sublayer for the first position on the left and other positions on the right in GPT-2 Medium](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-fig3.webp)

Figure 3 is the most striking plot in the paper. In the original and vanilla models, the first token's norm jumps from about ${500}$ to ${3{,}600}$ at the layer 3 attention block and stays near ${4{,}000}$. In the LN-free model it sits around ${300}$ to ${500}$ throughout, much like every other position. That is roughly a factor of ten.

The sink behaviour shrinks far less. A head counts as a sink if the first token gets at least ${30}$ percent of its attention. The rate is ${55.3}$ percent (interval ${53.1}$ to ${58.1}$) in the original and ${45.3}$ percent (${42.0}$ to ${48.5}$) in the LN-free model. So a tenfold norm change removes only ten percentage points of sinks. Huge first-token norms are not necessary for most of the sink behaviour in this model.

Two cautions. The sink rate for the vanilla model is not reported, so part of the ten points could come from fine-tuning. And the auxiliary loss directly pushes position ${0}$ toward the others. The authors say they saw the flattening in experiments without that loss, but give no numbers for those runs.

## Technique 6: confidence neurons lose their lever

**The problem it solves.** GPT-2 has a few neurons in its last MLP that change how confident the model is without changing which token ranks first. How?

**Mechanism.** They write large vectors in directions the unembedding barely reads (its effective null space). Those vectors do not add to any logit. But they make the residual stream longer, so the final LN divides everything by a bigger number. All logits shrink together and the distribution flattens. LN is the only route from the neuron to the output.

They are identified by a high output weight norm combined with a low variance of the neuron's effect across the vocabulary:

$$
\mathrm{LogitVar}(w_{\mathrm{out},i}) = \mathrm{Var}\left(\frac{W_U\, w_{\mathrm{out},i}}{\|W_U\|_{\mathrm{dim}=1}\, \|w_{\mathrm{out},i}\|}\right), \qquad \mathrm{CN}(i) = \frac{\|w_{\mathrm{out},i}\|}{\mathrm{LogitVar}(w_{\mathrm{out},i})}
$$

Here $w_{\mathrm{out},i}$ is neuron $i$'s output weight vector and $\mathrm{CN}(i)$ is the score used to rank candidates.

**Worked example.** Three tokens have logits (2, 1, 0), giving probabilities ${0}$.67, ${0}$.24, ${0}$.09 and entropy ${0}$.83 nats. A confidence neuron adds a readout-invisible vector that doubles the residual standard deviation. With LN the logits become (1, 0.5, 0), probabilities ${0}$.51, ${0}$.31, ${0}$.19, entropy ${1}$.02 nats. Same ranking, less confidence. With a constant divisor nothing changes.

![Three bar panels of token probabilities without the confidence neuron, with it under LayerNorm, and with it after LayerNorm is removed](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-3.webp)

**Results.** The same top three neurons (${1083}$, ${1108}$, ${3144}$) appear in GPT-2 Medium original, vanilla and LN-free. Their weights kept the same signature, but mean-ablating them (replacing each activation by its dataset average) has no effect in the LN-free model.

![Figure 8 from Baroni et al.: relative change in cross-entropy loss and in entropy as the top three confidence neurons of GPT-2 Medium are ablated](/imgs/blogs/small-transformers-dont-need-layernorm-at-inference-time-scaling-layernorm-fig4.webp)

In the original Medium model, ablating all three lowers entropy by about ${3.3}$ percent while changing loss by about ${0.1}$ percent. The vanilla model shows a weaker version of the same effect, which the authors attribute to their fine-tuning settings. The LN-free line is flat.

**The twist.** You might expect that disabling confidence neurons explains why LN-free models are overconfident. In GPT-2 Medium, average output entropy drops from ${2.86}$ to ${2.53}$ and expected calibration error (ECE, the average gap between stated confidence and accuracy) rises to ${0}$.034. But in a check on GPT-2 Small, ablating the three neurons in the vanilla model matched the LN-free entropy (about ${2}$.785) while the loss still differed by about ${0}$.06. So the neurons explain only part of the difference.

## Critique

**What is strong.** The claim is concrete and testable, and the authors release the code and the fine-tuned models. The vanilla control is the right one. Reporting that attribution patching did not improve, against their own expectation, is the most useful result for practitioners. The XL failure is printed in the main table, not hidden.

**What is weaker.**

- The abstract says the fine-tuning data needed grows sublinearly with parameters, but I found no section in the arXiv version that analyses it. From the appendix, I compute batch tokens times steps as about ${157}$M, ${259}$M, ${310}$M and ${413}$M. From Small to XL that is ${2.6}$ times the data for about ${12.5}$ times the parameters. Those step counts are chosen schedules, not measured minimums. Meanwhile GPU hours rise from ${1.5}$ to ${26}$, about ${17}$ times, though the hardware settings also differ.
- The Medium ECE of the original model is printed as ${0}$.0019 with an interval of ${0}$.018 to ${0}$.020. The interval shows the value should be ${0}$.019.
- On XL (Appendix E, ${1{,}000}$ sequences) entropies are ${2.396}$ original, ${2.358}$ vanilla and ${2.381}$ LN-free. LN-free is more confident than the original but less confident than vanilla. That sits awkwardly with the statement that all LN-free models are markedly overconfident next to their LN counterparts.
- The main text says ablating the confidence neurons increases cross-entropy, citing absolute changes. Figure 8 shows the signed cumulative change is slightly negative in the original Medium model.
- Also on XL, ablating the top three neurons raised confidence instead of lowering it, the opposite direction from smaller models. It is reported in one sentence and not investigated.
- DLA was checked on Small only, and attribution patching on Small with one task, one kind of activation and no per-layer error bars.
- Every model is GPT-2. Nothing here tests modern architectures with RMSNorm, gated MLPs or instruction tuning. The title's word "Small" is honest.

**What would change my mind.** On the claim that LN plays no substantial role in language modeling: I would be persuaded otherwise by an LN-free model whose loss on out-of-distribution text (code with tabs, other languages, random control characters) is consistently far worse than vanilla, beyond three unlucky sequences. A sweep over such inputs is the missing experiment. On attribution patching: an ablation that linearizes the attention softmax in the LN-free model and measures the error again would tell us whether the softmax is the real culprit.

The authors advise treating LN-free models as proxies with caution. A circuit found in one is a hypothesis about GPT-2 until you check it there.

## References

- Baroni, Khara, Schaeffer, Subkhankulov, Heimersheim. [Transformers Don't Need LayerNorm at Inference Time](https://arxiv.org/abs/2507.02559), arXiv 2507.02559v1. Listed at [ICLR 2026](https://iclr.cc/virtual/2026/poster/10009141) as "Small Transformers Don't Need LayerNorm at Inference Time".
- Code: [submarat/removing-layer-norm](https://github.com/submarat/removing-layer-norm), with model links in the paper's Appendix A.
- Related reading here: [Layer normalization inside out](/blog/machine-learning/deep-learning/layer-normalization-inside-out), [StreamingLLM and attention sinks](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks), [Optimal ablation for interpretability](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability).
