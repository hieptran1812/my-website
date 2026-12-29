---
title: "Decoding the Critique Mechanism in Large Reasoning Models: the Answer That Ignores Its Own Mistake"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How reasoning models answer correctly after a planted arithmetic error, the difference-of-means critique vector behind the claim, and how far the evidence carries it."
tags:
  [
    "paper-reading",
    "ai-interpretability",
    "neurips-2026",
    "activation-steering",
    "reasoning-models",
    "linear-probing",
    "chain-of-thought",
    "self-correction",
    "faithfulness",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Decoding the Critique Mechanism in Large Reasoning Models"
  authors: "Hoang Phan, Quang H. Nguyen, Hung T. Q. Le, Xiusi Chen, Heng Ji, Khoa D. Doan"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2603.16331"
---

> [!tldr]
> **What it claims.** Plant a wrong sum such as 3 + 4 = 6 inside a reasoning model's thinking block. The visible reasoning carries the mistake to a wrong conclusion, yet the final answer after the block is often right. The authors call this *hidden self-correction*.
>
> **What they do with it.** They subtract the mean activation of clean runs from the mean activation of recovered runs, call the result the *critique vector*, and add it back into the model to raise or lower its error detection.
>
> **Most surprising number.** On planted-error GSM8K problems, the DeepSeek-R1 distills give a right answer on top of wrong thinking in 55% to 77% of cases.
>
> **Where it is weak.** The contrast that defines the vector also differs in one obvious way (one side has an error in context), the steering gains shrink when the model is allowed to think longer, and several numbers in the paper do not agree with each other.

This post follows arXiv version 3 of the paper (dated 15 December 2026), which carries the NeurIPS 2026 footer.

## The observation: wrong thinking, right answer

A *large reasoning model* (LRM) produces two things. First comes a long chain of thought (CoT) between a start-of-think tag and an end-of-think tag. Then comes the final answer. The paper writes this as a function from a question $q$ to a trace $c$ and an answer $a$.

You would expect the answer to be a summary of the thinking. On ordinary problems it is. The paper's Table 1 shows that on unperturbed GSM8K (grade-school word problems) and MATH500 (competition-style math), a wrong trace is almost never followed by a right answer. The highest rate is 1.9%, for the 8B R1 distill on GSM8K, and every other case is below 1%.

The authors then break the trace on purpose. They ask GPT-5 to write the opening of a reasoning trace that contains one arithmetic slip at the earliest plausible step, and stops right after it. That text is pasted in just after the think tag, and the model continues from there.

![Two parallel traces for the duck-egg problem: the original thinking reaches 18, while the injected-error thinking reaches 20 and the final answer after it still says 18](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-1.webp)

The running example is the GSM8K duck problem. Sixteen eggs a day, three eaten, four baked, the rest sold at 2 dollars each. The planted line says 3 + 4 = 6. The model continues faithfully: ten eggs left, twenty dollars earned. Then the thinking block closes, and the final answer recomputes 3 + 4 = 7, nine eggs, 18 dollars. Nowhere does it say "wait, that was wrong".

### The formal setup

The intervention adds a fixed string $e$ to the prompt prefix:

$$f_{\text{LRM}}: (q, \langle\text{think}\rangle, e) \mapsto (\tilde{c}, \langle/\text{think}\rangle, \tilde{a}).$$

Here $e$ is the planted error, $\tilde{c}$ is the model's own continuation, and $\tilde{a}$ is the final answer. The full trace is $e$ followed by $\tilde{c}$. One error per question gives two new test sets, GSM8K-Error and MATH500-Error.

Each run is then scored twice by a small verifier model (xVerify-0.5B-I): once on the conclusion of the thinking, once on the final answer. That gives four outcomes, and the one the paper cares about is wrong thinking with a right answer.

### How often it happens

The four models are DeepSeek-R1 distills at 8B, 14B and 32B, plus Qwen3-4B. The 8B distill is built on Llama and the other two on Qwen, so two architectures are covered.

![Figure 2 from Phan et al.: outcome pies for four models on GSM8K-Error and MATH500-Error, where the light blue slice is wrong thinking with a correct answer](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-fig1.webp)

*Figure 2 of the paper. The light blue slice is the behaviour under study.*

For the R1 models on GSM8K-Error, the blue slice is 55.1%, 77.4% and 74.0%. Explicit correction inside the thinking (the green slice) stays under 6%. On MATH500-Error the blue slice is lower but still large, roughly 41% to 59%.

Qwen3-4B behaves differently. It usually fixes the error out loud: the green slice is 42.7% on GSM8K-Error and 81.9% on MATH500-Error. Its silent-recovery slice is 20.1% and, on MATH500-Error, only 6.1%.

The text of the paper says Qwen3-4B still shows silent recovery in 10.8% of MATH500-Error cases. That is a mistake in the prose. In the figure, 10.8% is the red slice (wrong thinking, wrong answer), and the blue slice is 6.1%, close to the 5.80% in the paper's Table 5.

## Ruling out the boring explanations

Two cheaper stories could produce the same pies. The model might have memorised the answers to public benchmarks. Or it might ignore the thinking block entirely and solve the problem again from the question.

### Memorisation

The authors ask GPT-5 to rewrite GSM8K test problems with new names, numbers and settings, keeping the solution structure. Ducks and eggs become an orchard and oranges. The planted-error protocol is then repeated.

| Model | Original GSM8K-test | Rewritten problems |
| --- | --- | --- |
| Qwen3-4B | 20.12 | 48.72 |
| R1-8B | 55.12 | 68.54 |
| R1-14B | 77.43 | 71.23 |
| R1-32B | 74.00 | 71.58 |

*Recovery rate in percent (wrong thinking, right answer), Table 6 of the paper.*

The behaviour survives on text that cannot have been in training data, so memorisation is not the explanation. The paper calls the two sets of rates comparable. For the larger models they are. For Qwen3-4B the rewritten set more than doubles the rate, which suggests the rewritten problems are easier or differently shaped, and the paper does not discuss it.

### Ignoring the trace

Here the authors change what the model can see while keeping the same planted error. Table 5 reports the recovery rate under four variants.

| Dataset and model | Baseline intervention | One appended "Wait" | Stop right after the error | Question hidden | Answer must cite the thinking |
| --- | --- | --- | --- | --- | --- |
| GSM8K, Qwen3-4B | 20.12 | 3.03 | 80.52 | 12.13 | 12.21 |
| GSM8K, R1-32B | 74.00 | 30.25 | 80.14 | 66.79 | 62.62 |
| MATH500, Qwen3-4B | 5.80 | 11.60 | 8.40 | 5.80 | 5.40 |
| MATH500, R1-32B | 53.80 | 55.80 | 53.80 | 46.20 | 32.20 |

Forcing the answer to begin with "Based on my thinking above" lowers the rate but does not remove it. Hiding the question also leaves most of it in place.

The hidden-question case deserves a second look. The planted text still contains the raw facts ("she eats 3 each morning and uses 4 more"). A model that rereads those operands and redoes the sum will land on 18 without needing the question. So this variant shows the model does not simply copy the wrong conclusion. It does not show that the model has noticed an error as opposed to recomputing from the inputs.

## Looking inside: probe, then subtract

The paper's next step is to compare internal activations between two kinds of run on the same 1,000 GSM8K training questions:

- **Baseline run:** no planted text, thinking is correct, answer is correct.
- **Intervened run:** planted error, thinking ends wrong, answer is still correct.

Both end in a right answer. The question is whether the model's internal state while writing that answer still differs.

### What is being averaged

At each layer $\ell$, the authors take the hidden state at every token of the final answer and average them:

$$h^{(\ell)}_{\text{base}}(q) = \frac{1}{|a|}\sum_{i \in a} h^{(\ell)}_i(q, c, a), \qquad h^{(\ell)}_{\text{int}}(q) = \frac{1}{|\tilde{a}|}\sum_{i \in \tilde{a}} h^{(\ell)}_i(q, e + \tilde{c}, \tilde{a}).$$

Each $h_i$ is a vector of width $d$ (the model's hidden size), and $|a|$ is the number of answer tokens. So each question yields one vector per layer per condition.

### The linear probe

A *linear probe* is a single linear layer, $f_\ell(h) = W_\ell h + b_\ell$ with $W_\ell \in \mathbb{R}^{2 \times d}$, trained to guess which condition a vector came from. It is like asking whether one flat cut through activation space can separate two bags of points.

The paper trains it with AdamW for 100 epochs and reports the best layer. AUROC (the chance a random positive scores above a random negative) is 0.998 to 1.000 on GSM8K and 0.996 to 1.000 on MATH500, for all four models. Calibration error is tiny.

Those scores are so high that they should make you suspicious. One side of the contrast has a chunk of GPT-5-written text with a wrong number in the context window. The other does not. A probe can separate those two without any notion of critique.

### The difference-of-means vector

The vector itself has no training step:

$$v_\ell = \frac{1}{|Q_{\text{train}}|}\sum_{q \in Q_{\text{train}}} \left( h^{(\ell)}_{\text{int}}(q) - h^{(\ell)}_{\text{base}}(q) \right).$$

$Q_{\text{train}}$ is the set of training questions. Geometrically, $v_\ell$ is the arrow from the centre of the clean cloud to the centre of the recovered cloud.

![Two clouds of activation points, clean runs and recovered runs, with an arrow joining their means and a test point pushed forward or backward along that arrow](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-2.webp)

A tiny example in two dimensions, with numbers I made up to show the arithmetic. Say two clean runs sit at (1, 1) and (3, 1), so their mean is (2, 1). Say two recovered runs sit at (2, 4) and (4, 4), with mean (3, 4). Then $v$ is (1, 3).

Steering adds a scaled copy of that arrow to the residual stream (the running sum that each layer reads and writes) just after the MLP at one chosen layer:

$$h^{(\ell)}_{\text{steered}} = h^{(\ell)} + \alpha\, v_\ell.$$

The scalar $\alpha$ is the steering coefficient. Positive values push toward the recovered cloud, negative values push away. In the toy case, a state at (2, 2) with $\alpha$ equal to one becomes (3, 5). The paper uses values between minus one and plus one, so the push is never larger than the observed gap between the two means.

This is the standard contrastive activation addition recipe. It is cheap, needs no gradient, and inherits one known hazard: whatever differs systematically between the two piles ends up in the arrow.

## Does the vector mean what they say it means?

### Reading it with the logit lens

The *logit lens* multiplies an internal vector by the model's unembedding matrix $W_U$, the same matrix that turns the last hidden state into word scores:

$$\text{logits}_\ell = v_\ell W_U^{\top} \in \mathbb{R}^{|V|}.$$

Here $|V|$ is the vocabulary size. The top-ranked tokens tell you which words the direction nudges toward.

| Rank | Qwen3-4B, layer 29 | R1-32B, layer 57 |
| --- | --- | --- |
| 1 | wrongly | Wait |
| 2 | Nope | a Chinese phrase for "but actually" |
| 3 | a Chinese phrase for "and also" | a Chinese word for "but, yet" |
| 4 | really | however |
| 5 | \_that | but |
| 6 | Actually | a Chinese word for "however" |

This is a nice result. Words of doubt and reversal, in two languages, from a vector nobody trained on words.

There is a catch the paper does not mention. These tokens are read at layers 29 and 57. The steering experiments use layers 21 and 44 for the same two models. The lens therefore describes a direction at a depth that was never used to change behaviour.

| Model | Best probe layer (Table 2) | Steering layer (Table 9) | Lens layer shown (Table 3) |
| --- | --- | --- | --- |
| Qwen3-4B | 21 | 21 | 29 |
| R1-8B | 31 | 13 | not shown |
| R1-14B | 28 | 28 | not shown |
| R1-32B | 38 | 44 | 57 |

Three different layer choices appear in three sections. Each has a local reason, but "the critique vector" is really a family of vectors, one per layer, and the evidence for its meaning and for its causal effect comes from different members.

### Choosing the steering layer

The authors sweep every layer with $\alpha$ at plus and minus one on the GSM8K training split, and keep the layer with the widest gap between the two.

![Figure 10 from Phan et al.: accuracy under positive and negative steering at each layer, with the widest split in middle layers](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-fig2.webp)

*Figure 10 of the paper. Orange is positive steering, blue is negative, dashed is no steering.*

The curves are a good sign for causality. Early and late layers do almost nothing, middle layers split cleanly in opposite directions, and the split is widest for Qwen3-4B (38.7 points at layer 21, against 11.9 for R1-14B at its best layer).

One caution. The layer is picked by maximising the very effect the paper wants to show, on training data. Test results at that layer are still informative, since the benchmarks differ, but the sweep itself is not independent evidence.

### A control for corrupted style

The authors take the suspicion about the probe seriously and add two tests in Appendix G. First, they run held-out planted-error runs that failed (wrong thinking, wrong answer) through the original probe. Both groups carry the same planted text, so a pure "there is an error in context" detector should fire on both equally.

![Grouped bars showing the share of held-out runs the probe labels as recovered: near all recovered runs, but about two thirds of unrecovered runs too](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-4.webp)

Recovered runs are labelled "recovered" at 98.65% to 99.78%. Unrecovered runs get the same label at 64.22% to 68.49%.

The paper describes the unrecovered figures as close to the 50% baseline. I read them differently. Two thirds of failed runs still look "recovered" to the probe, so a large part of what it detects is shared by every run with a planted error. The gap between the groups, about 30 to 35 points, is the part that tracks outcome.

Second, they train a new probe that separates recovered from unrecovered runs directly, at the steering layer. AUROC is 0.886 to 0.991 on GSM8K-test and 0.856 to 0.956 on MATH500-test. This is the paper's strongest evidence that success and failure differ inside. It is also a different probe from the vector used for steering, so it supports the existence of a signal more than the identity of $v_\ell$.

This pattern, a near-perfect probe that partly reads the setup and not the concept, shows up elsewhere. See [the audit of a perfect probe that detected task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta) and [the stress test of deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of).

## Steering for error detection

The first causal test uses two human-annotated benchmarks, ProcessBench and BIG-Bench Mistake. Each item is a problem plus a step-by-step solution with at most one wrong step. The model must return the index of the wrong step, or minus one if all steps are correct.

Three scores are reported: error accuracy (items that contain a mistake), correct accuracy (items that do not), and F1 over everything.

![Figure 3 from Phan et al.: error accuracy, correct accuracy and F1 against steering coefficient for four models on two benchmarks](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-fig3.webp)

*Figure 3 of the paper. Dashed lines mark no steering.*

Error accuracy rises almost monotonically with $\alpha$ for every model on both benchmarks. That dose-response shape is hard to get from noise, and it is the most convincing plot in the paper.

The middle columns tell the other half. Correct accuracy often falls as $\alpha$ rises: by the plot, Qwen3-4B on ProcessBench drops from about 96 to about 92, and on BIG-Bench from about 82 to about 76. A model pushed to be critical flags good steps as bad. The paper calls this drop insignificant. It is small in absolute terms on ProcessBench, but on BIG-Bench it is of the same order as the error-detection gain.

So part of the effect is a shift in the threshold for saying "there is a mistake". F1 still climbs, so it is not only that. A report of detection ability at a matched false-alarm rate would separate the two, and the paper does not give one.

The text also says positive steering adds 5% error accuracy on ProcessBench for all models. Reading the curves by eye, the 14B and 32B gains look closer to 3 points. In overall accuracy (Table 12), the gain at $\alpha$ equal to one is 1.75 to 2.53 points.

### Is it just the word "wrong"?

Appendix H compares against a simple rival: steer with the input embedding of the token "wrong" at the same layer. On ProcessBench, the critique vector moves accuracy down at minus one and up at plus one for all four models. The embedding gives small changes with inconsistent signs.

That rules out only the laziest baseline. The two vectors are not matched in length, and there is no random direction of the same norm, or difference of means between two unrelated conditions. Those are the controls I would want.

The vector also transfers to a different source. Rebuilt from MATH500 and tested on harder ProcessBench splits, it keeps the same sign pattern and bites harder under negative steering: R1-32B loses 26.85 F1 points at minus one, against 2.30 for the GSM8K vector.

## Does it stack with thinking longer?

*Budget forcing* is the trick of appending "Wait" each time the model tries to close its thinking, which buys it another round of reflection. The paper appends it up to five times and runs that with steering at minus one, zero and plus one.

![Figure 5 from Phan et al.: accuracy over zero to five appended Wait tokens under positive, negative and no steering](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-fig4.webp)

*Figure 5 of the paper. Columns are GSM8K-Error, MATH500-Error and BIG-Bench Mistake.*

More "Wait" helps, positive steering helps on top, and negative steering hurts. The paper concludes that hidden critique is complementary to explicit backtracking and cannot be replaced by it.

The five-seed table in Appendix J lets you check that. Here is Qwen3-4B on GSM8K-Error.

![Three lines from zero to five appended Wait tokens for Qwen3-4B, converging from a wide spread to a narrow one](/imgs/blogs/decoding-the-critique-mechanism-in-large-reasoning-models-3.webp)

With no extra "Wait", the three settings give 53.5, 73.9 and 88.3. After five, they give 87.1, 92.1 and 93.9. By my arithmetic the spread between the two steering signs falls from 34.8 points to 6.8, and the gain from positive steering over no steering falls from 14.4 to 1.8.

| GSM8K-Error | Gain from positive steering, no "Wait" | Gain after five "Wait" |
| --- | --- | --- |
| Qwen3-4B | 14.4 | 1.8 |
| R1-8B | 7.5 | 5.1 |
| R1-14B | 6.1 | 2.6 |
| R1-32B | 5.9 | 2.1 |

*Author-computed from the means in Table 17.*

The gain stays positive everywhere, so "steering still adds something" is true. But most of what steering buys can also be bought with tokens, especially for Qwen3-4B. That looks more like partial substitution than complementarity. The practical reading is that steering is a cheap way to get some of the benefit of longer thinking at a short budget.

## Results on unmodified benchmarks

The last test applies the GSM8K-Error vector to ordinary AIME24, AIME25, GSM8K and MATH500, with no planted errors.

| Model | AIME24 (−1 / 0 / +1) | GSM8K (−1 / 0 / +1) | MATH500 (−1 / 0 / +1) |
| --- | --- | --- | --- |
| Qwen3-4B | 50.0 / 56.7 / 56.7 | 50.8 / 57.7 / 62.9 | 92.2 / 93.0 / 92.8 |
| R1-8B | 40.0 / 50.0 / 50.0 | 69.4 / 70.7 / 70.7 | 89.2 / 89.9 / 89.9 |
| R1-14B | 56.7 / 56.7 / 60.0 | 68.6 / 71.3 / 70.3 | 92.8 / 94.2 / 95.6 |
| R1-32B | 60.0 / 63.3 / 66.7 | 89.1 / 89.2 / 89.6 | 94.2 / 94.3 / 95.0 |

*Table 4 of the paper, accuracy in percent.*

Negative steering hurts or ties in nearly every cell. Positive steering is mixed: it ties the baseline in several cells and loses in two (R1-14B on GSM8K, Qwen3-4B on MATH500). The text says it yields consistent gains, which the table does not support.

AIME has 30 problems per year, so each is worth 3.3 points. Most AIME differences here are a single problem, which by my count is well inside sampling noise at temperature 0.6.

There is also a puzzle. Table 4 puts unsteered Qwen3-4B at 57.7% on GSM8K, while Table 1 implies about 96% correct final answers on GSM8K (95.8 plus 0.2). Different splits or prompts may explain it, but I could not find a statement in the paper that does.

## Critique

### What holds up

A reasoning model whose trace says 20 and whose answer says 18 is a direct case of a chain of thought that does not show the computation behind the answer. That matters for anyone who monitors models by reading their reasoning.

The steering results have the right shape: two signs, opposite effects, a dose response, concentrated in middle layers, across four models and two architectures. The appendices also do real work, with rewritten problems, a failed-run control and five seeds.

### What I doubt

- **The name is ahead of the evidence.** The vector contrasts "error in context, answer still right" with "no error in context". It mixes error presence, conflict between trace and answer, and recovery. Appendix G shows the probe carries a large shared-style component.
- **The cleaner contrast was available.** Recovered minus unrecovered runs share the planted text. The authors trained a probe on that split but never steered with its difference of means. This is the missing ablation.
- **No random-direction control.** Without one, we do not know how much any mid-layer push of that size moves these scores.
- **The error type is narrow.** One arithmetic slip, at the first calculation, written by GPT-5. Logical and premise errors are not tested in the discovery phase.
- **"Never verbalised" is scored on conclusions.** The verifier judges where the thinking ends up. A trace could express doubt and still conclude wrongly, and that would count as silent.

I would also separate two claims that the title joins. That these models often recompute correctly in the answer section is well shown. That there is one linear "critique mechanism" responsible for it is a hypothesis that the steering results make plausible.

### What would change my mind

Build the vector from recovered minus unrecovered runs, match its norm against a few random directions, and steer at the same layers. If that vector moves error detection at a fixed false-alarm rate by more than the random ones, I would accept the critique reading. If the random directions, or a vector built from "planted correct step versus no planted step", do comparably well, then the current vector is mostly measuring that something foreign is in the context.

## What to take from it

For practitioners: a trace can mislead you about the final answer, and five more rounds of "Wait" buy much of what steering buys. For interpretability work: the two piles in a contrast pair should differ only in the thing you want to name. Related work on [steering reflection in reasoning models](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g) asks what a "Wait" direction really holds.

## References

- Hoang Phan, Quang H. Nguyen, Hung T. Q. Le, Xiusi Chen, Heng Ji, Khoa D. Doan. *Decoding the Critique Mechanism in Large Reasoning Models.* NeurIPS 2026. [arXiv:2603.16331](https://arxiv.org/abs/2603.16331), read as version 3. [Venue page](https://neurips.cc/virtual/2026/poster/154405).
- Code: [mail-research/lrm-critique-vectors](https://github.com/mail-research/lrm-critique-vectors).
- [Analyzing and steering reflection in large reasoning models](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g)
- [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta)
