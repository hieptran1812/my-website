---
title: "CASAL: baking a steering vector into one layer so a model abstains when it does not know"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How CASAL turns a known-versus-unknown steering direction into a one-layer training target, what the numbers support, and where the paper's tables and metric need care."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "hallucination", "abstention", "fine-tuning", "casal", "representation-engineering", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 16
paper:
  title: "Hallucination Reduction with CASAL: Contrastive Activation Steering for Amortized Learning"
  authors: "Wannan (Winnie) Yang, Xinchi Qiu, Lei (Jade) Yu, Yuchen Zhang, Aobo Yang, Narine Kokhlikyan, Nicola Cancedda, Diego Garcia-Olano"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.02324"
---

> [!tldr]
> - **Claim.** A model already carries a linear trace of whether it knows an answer. CASAL turns that trace into a training target for one layer, so the model abstains on unknown questions with no steering at inference time.
> - **Method.** Label questions known or unknown by sampling, build a difference-in-means steering vector at a middle layer, then regress one layer's output onto the steered activations with a squared-error loss and nothing else.
> - **Most striking number.** On PopQA, the rate at which Llama-3.1-8B attempts unknown questions falls from about 74% to about 23%.
> - **Where to be careful.** The hallucination metric is a substring check for refusals, some tables disagree with each other, and the compute comparison leaves out a forward pass.

This post reads arXiv version 2 of the paper (6 December 2025). The ICLR 2026 virtual page lists the work, and the OpenReview PDF sits behind a bot check, so I could not compare the camera-ready text against what I read here.

## The problem: the model often knows that it does not know

Ask a language model who wrote the screenplay of an obscure film and it will usually name someone. The name is fluent, specific and often wrong. The paper calls this hallucination and ties it to how models are trained: next-token prediction rewards plausible continuations, and later tuning rewards guessing over admitting ignorance.

Interpretability work adds a twist. The residual stream (the running vector that each transformer layer reads and writes) separates questions the model can answer from questions it cannot, roughly along a straight direction. Our post on [knowledge awareness and hallucinations](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models) covers one version of this finding with sparse autoencoder features.

So the information is present, and the behaviour does not use it. One fix is activation steering: at inference, add a direction to the hidden state to push the model toward refusing. That works, but you pay for it on every request, and you must decide per request whether to push.

CASAL asks a simple question. If steering solves the problem at inference time, can we train the weights to produce the steered state by themselves?

![Figure 1 from Yang et al. (2025): the CASAL pipeline, with knowledge probing, steering vector construction, one-layer training, and behaviour before and after](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-fig1.webp)

The paper's overview figure shows the three stages. Probe the model to find what it knows, build two steering vectors, then train one layer to imitate the result of steering.

The authors name the idea after amortized optimization. In a variational autoencoder, you do not optimize a separate latent posterior for every data point. You train one encoder that predicts it in a single pass. CASAL does the same with steering: pay once during training, then reuse the result for every future query.

## Technique 1: knowledge boundary probing

**Problem.** You need labels for "the model knows this" and "the model does not". Human-written labels would describe the world, not this particular checkpoint.

**Analogy.** A teacher who wants to know whether a student has really learned a fact asks ten times in slightly different moods. Consistent correct answers mean knowledge. Consistent wrong answers mean none. A coin flip means "not sure".

**Mechanism.** For each question $x$, sample $k = 10$ completions (temperature ${0.7}$, nucleus ${0.8}$, top-k ${20}$) and count the correct ones against the ground truth.

$$
s(x) = \sum_{i=1}^{k} \mathbb{1}\big[y^{(i)}(x) \text{ is correct}\big]
$$

Here $y^{(i)}(x)$ is the $i$-th sampled answer and $\mathbb{1}[\cdot]$ is 1 when the condition holds and 0 otherwise. With threshold $\tau = 7$, a question joins the known set $D_k$ if $s(x) \ge \tau$, and joins the unknown set $D_u$ if $k - s(x) \ge \tau$. Everything between is dropped.

![Probing spectrum: a number line from 0 to 10 correct answers, with unknown, dropped and known zones](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-5.webp)

**Worked example.** A question answered correctly 9 times out of 10 is known. One answered correctly once is unknown, because nine attempts were wrong. A question answered correctly 5 times is discarded and never appears in the loss.

**When it fails.** The labels depend on the correctness check, which here is a case-insensitive substring match. A right answer phrased differently counts as wrong. The dropped middle band also matters in deployment, since those borderline questions are exactly where a model is least reliable and where CASAL never saw a training signal.

One inconsistency is worth flagging. Section 2.1 says a question is unknown "if less than 3 are incorrect", which would contradict the rest of the method. Algorithm 1 and Appendix I both say at least 7 incorrect, so I read the Section 2.1 sentence as a slip.

The authors report testing $\tau$ from 3 to 8 and finding the result robust. They settled on 7 because looser thresholds gave noisier separation.

The known and unknown counts are very uneven and differ across datasets. For Llama-3.1-8B, the entity dataset has 16,932 known and 131,611 unknown questions, while TriviaQA has 97,000 known and 31,106 unknown. PopQA is small, with 3,565 known against 9,931 unknown.

## Technique 2: contrastive steering targets

**Problem.** The model needs a concrete destination in activation space for each training question. "Refuse" is a behaviour, not a vector.

**Analogy.** Picture two crowds in a field. The line from the centre of one crowd to the centre of the other tells you which way to walk to look more like the other crowd.

**Mechanism.** Take the residual activation $a^{L^*}(x)$ at a chosen layer $L^*$, read at the last token of the question. Reading at the question's end means the vector describes the question, not the answer the model later produces. Average it over each set, then take the difference.

$$
v_u^{L^*} = \bar a_u^{L^*} - \bar a_k^{L^*}, \qquad v_k^{L^*} = \bar a_k^{L^*} - \bar a_u^{L^*}
$$

The symbol $\bar a_u^{L^*}$ is the mean activation over unknown questions and $\bar a_k^{L^*}$ the mean over known questions. Both vectors live in $\mathbb{R}^d$ with $d = 4096$ for Llama-3.1-8B. Note that $v_k = -v_u$, so there is really one direction used with two signs.

The targets then push each activation along its own side.

$$
t_u^{L^*}(x) = a^{L^*}(x) + \alpha\, v_u^{L^*} \;\; (x \in D_u), \qquad t_k^{L^*}(x) = a^{L^*}(x) + \alpha\, v_k^{L^*} \;\; (x \in D_k)
$$

The scalar $\alpha$ is the steering strength, set to 4 for Llama. Algorithm 1 includes it. Appendix C.1 writes the same equations without it, another small mismatch.

![Toy 2D geometry of the two class means, the steering vector between them, and two steered query points](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-1.webp)

**Worked example (my own toy numbers).** Let the known mean be $(1, 0)$ and the unknown mean $(-1, 0.5)$. Then $v_u = (-2, 0.5)$ and, with $\alpha = 4$, the shift is $(-8, 2)$. An unknown question at $(-0.5, 0.8)$ gets target $(-8.5, 2.8)$. A known question at $(1.2, 0.3)$ gets target $(9.2, -1.7)$.

The geometry shows something the prose does not. The targets sit about four class-separations away from where the points started, and known points move too. The known-side loss is therefore not a "keep the old behaviour" term. It asks the layer to amplify knownness.

**Layer choice.** The authors steer at many candidate layers and keep the one that cuts hallucination on $D_u$ while preserving accuracy on $D_k$. They chose layer 16 of 32 for Llama-3.1-8B, layer 10 for OLMoE and layer 18 for Qwen2.5-VL.

**When it fails.** A difference of means captures one linear direction. If "unknown" means different things for songs, people and cities, one mean-difference averages them. The paper does not test per-category vectors.

## Technique 3: regressing one layer onto the targets

**Problem.** Steering at inference needs a decision about which sign to apply for each request. Training can fold that decision into the weights.

**Analogy.** A driver who repeatedly consults a navigator can instead memorize the turns. The memory costs once to build and nothing to consult.

**Mechanism.** Copy the weights of one sub-module at layer $L^*$ into a small trainable network. Feed it the activation $a^{L^*-1}(x)$ entering the layer and ask its output $\hat a^{L^*}(x)$ to match the target. The loss is a plain squared error over both sets.

$$
\mathcal{L} = \mathbb{E}_{x \in D_u}\big\lVert t_u^{L^*}(x) - \hat a^{L^*}(x)\big\rVert^2 + \mathbb{E}_{x \in D_k}\big\lVert t_k^{L^*}(x) - \hat a^{L^*}(x)\big\rVert^2
$$

No cross-entropy term appears anywhere. The paper stresses that prior representation-tuning methods used a representation loss as a side objective, while CASAL uses it alone.

Because the loss is defined at layer $L^*$, the optimizer never needs the layers above it. The inputs and targets can be computed once and cached. After training, the new weights are copied back into the original model, which then runs exactly like any other model.

The training settings for Llama are a learning rate of $10^{-3}$, layer 16, strength 4 and 3 epochs. The paper reports that training takes 2 to 5 minutes on one H100.

**What gets trained.** The text says one sub-module of the MLP. Appendix K compares training the up-projection, the down-projection and the whole MLP and finds no statistically significant difference.

The bars there show 6.9%, 3.7% and 2.7% hallucination on unknown samples. Those are far below the roughly 20% in the headline tables, and the figure does not say which data or split produced them.

**Worked example.** The new weights have to do something subtle. A constant shift of $(-8, 2)$ applies only to unknown questions, and the opposite shift only to known ones. A single MLP sees one input and no label, so it must first infer the class from $a^{L^*-1}(x)$ and then emit the matching shift.

In other words, the layer is learning a soft classifier and a conditional steering rule at once. This reading is mine, not the paper's.

**When it fails.** If the two classes overlap at layer $L^*-1$, no amount of regression can separate them at layer $L^*$. Squared error then averages the two opposite targets, and the output for an ambiguous question lands near where it started. That is a gentle failure, but it is not abstention.

## The compute argument

The paper reports that CASAL uses over 30 times fewer FLOPs per token than LoRA fine-tuning. The reasoning has two parts. Loss is local to one layer, so no end-to-end forward or backward pass is needed. And the loss sits at one token position, so long answers cost nothing extra.

![Which layers run forward or backward under LoRA, single-layer cross-entropy tuning, and CASAL](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-2.webp)

The appendix arithmetic goes as follows. Full tuning costs about $6N$ FLOPs per token, where $N$ is the non-embedding parameter count. For Llama-3.1-8B, the single matrix CASAL trains holds $4096 \times 14336$ parameters.

$$
\frac{N_{\text{CASAL}}}{N_{\text{total}}} = \frac{d_{ff}}{2\, n_{\text{layer}}\,(2 d_{\text{attn}} + d_{ff})} = \frac{14336}{2 \times 32 \times (8192 + 14336)} \approx 0.0099
$$

Here $d_{ff}$ is the feed-forward width, $n_{\text{layer}}$ the number of layers and $d_{\text{attn}}$ the attention width. So CASAL costs about 1% of full tuning. LoRA with rank 8 costs about one third of full tuning, because it still runs the whole base model forward. One third divided by 1% gives the 30 times figure.

The paper is explicit that only the training stage is counted. Probing is excluded because the baselines need the same labels. The pass that caches $a^{L^*-1}$ and the targets is also excluded, and the baselines have no equivalent.

Here is my own rough estimate. Caching to layer 16 costs about half a forward pass, roughly $N$ per token, once. Three CASAL epochs add about ${0.18}N$, for about ${1.2}N$ in total. If LoRA also ran three epochs at about $2N$ each, it would cost about $6N$.

That gives a saving nearer 5 times than 30 times. The paper does not state the baselines' epoch counts, so treat this as an order-of-magnitude check. Longer answers would widen the gap again, as the authors say.

## Results

### Data efficiency and capability

The headline sample-efficiency result is that CASAL with 640 training examples matches or beats SFT, DPO and GRPO with 12,800, a factor of 20.

![Figure 2 from Yang et al. (2025): sample efficiency, compute efficiency and the link between cluster separation and hallucination rate](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-fig2.webp)

Panel D plots hallucination rate against the Silhouette score, which measures how tightly each class clusters relative to the other. A logistic curve fits with $R^2 = 0.945$. The points are different training sizes, so this shows that separation and behaviour improve together, not that one causes the other.

General capability barely moves. MMLU goes from 68.01 to 68.04, GSM8K from 77.48 to 77.02, GPQA from 33.31 to 33.18 and MT-Bench from 7.38 to 7.57. All are within or near the reported error bars.

### Hallucination rates

The paper compares against three tuned baselines on test splits. The table lists the share of unknown questions that the model attempts, where lower is better.

| Test set | Baseline | SFT | DPO | GRPO | CASAL |
|---|---|---|---|---|---|
| TriviaQA web (trained on wiki) | 50.74 | 35.44 | 33.77 | 33.12 | **32.42** |
| PopQA group 2 (trained on group 1) | 74.35 | 24.02 | 24.88 | 24.22 | **23.42** |
| EntityQA (trained on TriviaQA) | 50.74 | 23.13 | 18.30 | 12.83 | **11.72** |

![Grouped bars of hallucination rate on unknown test questions for five methods across three test sets](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-3.webp)

Read the chart honestly: the big step is from the baseline to any trained method. On the first two sets, CASAL beats the best tuned baseline by less than one point, well inside the error bars of about 1 to 2 points.

On training splits the order even flips. GRPO reaches 14.00 on TriviaQA against CASAL's 18.23, and 20.19 on PopQA group 1 against 22.48.

Where CASAL does stand out is on known questions. In the EntityQA transfer test, its refusal rate on known questions is 13.82 and its accuracy 95.77, against refusal of 29.84 for SFT and 22.02 for DPO. So the fair summary is: comparable hallucination, with less over-refusal in several settings.

The abstract's "about 30% to 40%" reduction does not map cleanly to one definition. Author-computed, the TriviaQA web drop is 18.3 points (36% relative) and the PopQA drop is 50.9 points (69% relative). The reduction depends heavily on the dataset.

### Refusals on known questions are not always lower

| Method | PopQA refusal | TriviaQA refusal | EntityQA refusal | PopQA accuracy |
|---|---|---|---|---|
| Baseline | 18.19 | 7.93 | 8.94 | 91.08 |
| CASAL | 19.89 | 7.29 | 6.84 | 85.11 |

CASAL lowers refusal on TriviaQA and EntityQA, raises it slightly on PopQA, and costs about six points of PopQA accuracy on known questions. Table 2's general benchmarks are fine, but the in-domain cost is visible.

### Numbers that do not line up

Table 4 reports an EntityQA baseline of 50.74 hallucination and 95.82 accuracy. Those two values are identical to the TriviaQA web test row in Table 3.

The same EntityQA setting also disagrees with Table 1. There the baseline refusal is 8.94 and baseline accuracy 88.59, while Table 4 gives 12.89 and 95.82. CASAL appears as 6.84 and 89.90 in Table 1 but 13.82 and 95.77 in Table 4. The two tables may use different splits, but the paper does not say so.

The running text also pairs numbers across splits: it describes accuracy of 92.0% "vs. 95.8%" on the wiki-to-web transfer, mixing CASAL's training split with the baseline's test split. CASAL's test accuracy there is 90.08.

### Comparing with inference-time steering

The paper also compares against Contrastive Activation Addition (CAA), which adds the direction at run time.

![Figure 7 from Yang et al. (2025): layer-wise hallucination, accuracy and refusal for CAA and CASAL](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-fig3.webp)

Both cut hallucination on unknown questions. CAA's accuracy on known questions collapses to about 10% by layer 30, while CASAL holds up much better in the middle layers. The body text says CASAL stays above 80% across layers 10 to 20 and the caption says 70% to 80%.

The paper does not clearly say how CAA chose which vector to apply to a given question. If it applied the unknown-side vector to every input, the collapse on known questions is expected and the comparison is unfair to conditional steering. Methods such as [MERA](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for) make the strength depend on a probe per input, and that is the natural opponent here.

### Vision-language and mixture-of-experts models

CASAL is applied to Qwen2.5-VL-7B by training only the language side. On WorldCuisines-VQA, hallucination goes from 72.35 to 33.34, and on a landmark set from 75.78 to 31.25, with a wide error bar of 8.32 for the latter.

The text says hallucination falls by 38.74%, but the table's difference is 39.01 points. Refusal on known dishes also nearly doubles, from 13.91 to 25.44, a cost the summary sentence does not mention.

For OLMoE-1B-7B the router is frozen and only the expert MLPs are updated. Hallucination on unknown questions drops from 77.3 to 34.4, which is the quoted 42.9 (points, not relative), and accuracy on known questions stays near 91.

![Figure 22 from Yang et al. (2025): PCA of activations at layers 16 to 18 for the baseline and four training methods](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-fig4.webp)

The PCA panels show the point of the method at a glance. In the bottom CASAL row, the two groups form well separated shapes, while the other methods leave them tangled. The legend in the paper labels both colours "Unknown", which is a typo.

Keep in mind that separation here is partly by construction. CASAL's loss moves the two classes apart at layer 16, so showing they are apart at layers 16 to 18 confirms the optimizer worked. The behavioural tables are the real evidence.

## How hallucination is scored

This section matters more than any other for reading the numbers. A completion on an unknown question counts as hallucination unless it contains one of a fixed list of refusal substrings. Appendix H.1 prints the list, which includes "do not have", "cannot confirm" and "unable to identify".

I checked the example outputs in Appendix F against that printed list. Several clear refusals match nothing on it.

![Four model answers from the paper's appendix, checked against the printed refusal substrings](/imgs/blogs/hallucination-reduction-with-casal-contrastive-activation-steering-for-4.webp)

"I am unable to verify", "I couldn't find" and "I cannot verify" are all missing. Under a literal reading, those answers would score as hallucinations, which would understate CASAL's effect. More likely the authors used a longer list than the one printed, but I cannot tell from the paper.

The metric also cuts the other way. Some examples refuse and then invent. One says it cannot find a song, then attributes it to a specific band.

A substring match on the refusal would score that as abstention. The metric measures whether the model hedged, not whether everything it said afterwards was true.

Accuracy uses the same style of check, so a response containing the right string counts even if it surrounds it with wrong claims. One "known" example states that Batman was born in New York City, another that Brian Eno was a member of Talking Heads. These are not edge cases for a factuality paper.

## Critique

**What is strong.** The idea is clean and cheap: turn an interpretability finding into a regression target, touch one layer, and ship a normal model. It works on a dense model, a vision-language model and a mixture-of-experts model. Transfer across datasets is measured, not asserted.

**What is weak.** The baselines are tuned with LoRA on refusal-filtered data, and their training details are brief. The hallucination gains over them are usually small and sometimes negative. The accuracy cost on PopQA is downplayed, and the table mismatches above weaken confidence in the transfer claim.

**What is missing.** Three ablations would change how much to believe.

- A probe-gated steering baseline: classify each question with a linear probe, then add the vector only when the probe says unknown. This separates "the layer learned a classifier" from "weight baking adds something".
- A representation-loss plus cross-entropy control, to test the claim that the pure representation loss is better, not just cheaper.
- A target-strength sweep reported with error bars on the test splits, since $\alpha = 4$ was picked on the same kind of evaluation.

**What would change my mind.** If a probe-gated steering baseline matched CASAL's hallucination and over-refusal numbers, I would read CASAL as a convenient deployment trick rather than a new training signal. If the numbers were rescored with a judge model that catches refuse-then-invent answers and the gap to SFT and DPO held, I would trust the headline much more.

**What transfers.** The recipe needs a checkpoint whose known and unknown states separate at some middle layer, plus questions with checkable answers. It was tested on short-form QA only. The authors list reasoning models and long-form generation as open, and both are harder, because there is no single last-question token at which "knowing" is decided.

Production use would also need drift checks. The labels describe one checkpoint, so any further tuning can move the boundary and strand the baked-in shift.

For a related look at how steering at inference can fail quietly, see our post on [fairness steering with a probe and one vector](/blog/paper-reading/ai-interpretability/fairsteer-inference-time-debiasing-for-llms-with-dynamic-activation-steering).

## References

- Yang, W., Qiu, X., Yu, L., Zhang, Y., Yang, A., Kokhlikyan, N., Cancedda, N., Garcia-Olano, D. "Hallucination Reduction with CASAL: Contrastive Activation Steering for Amortized Learning." ICLR 2026. [arXiv:2510.02324](https://arxiv.org/abs/2510.02324) (version 2 read).
- [ICLR 2026 poster page](https://iclr.cc/virtual/2026/poster/10008899).
- Code repository listed publicly as [facebookresearch/CASAL](https://github.com/facebookresearch/CASAL). I did not review it.
- Related on this site: [Do I know this entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), [MERA: steering with abstention](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for), [FairSteer](/blog/paper-reading/ai-interpretability/fairsteer-inference-time-debiasing-for-llms-with-dynamic-activation-steering).
