---
title: "Probing for Arithmetic Errors: Reading a Model's Mistakes Before It Makes Them"
publishDate: "2026-12-29"
date: "2026-12-29"
description: "How small probes on Gemma 2 2B read both the model's answer and the true answer from one hidden state, use the disagreement to flag errors, and what the self-correction numbers really show."
tags: ["paper-reading", "ai-interpretability", "probing", "arithmetic", "error-detection", "chain-of-thought", "self-correction", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Probing for Arithmetic Errors in Language Models"
  authors: "Yucheng Sun, Alessandro Stolfo, Mrinmaya Sachan"
  venue: "EMNLP 2025"
  url: "https://aclanthology.org/2025.emnlp-main.411/"
---

> [!tldr]
> - **The question.** When a language model adds two numbers and gets it wrong, is there a signal inside it, before the answer is written, that says so?
> - **The method.** At the `=` token, train small probes to read two digits from the same hidden state: the digit the model is about to write, and the digit that is actually correct. If they disagree, flag the step.
> - **The headline.** On 3-digit addition with Gemma 2 2B IT, both digits are readable with about 90% or better accuracy in late layers, and error detectors pass 90% on a balanced set where chance is 50%.
> - **It transfers.** Detectors trained only on bare sums reach about 85% on chain-of-thought steps from addition-only GSM8K, with no retraining.
> - **The catch.** Re-prompting the flagged steps fixes only 11.8% of the true errors. Detection works much better than repair.

A model writes `327+471=898`. The right answer is 798. You would like to know this before the wrong digit leaves the model, and you would like to know it without a calculator, a second model, or a sampled chain of self-checks.

Sun, Stolfo and Sachan at ETH Zürich ask whether the model's own activations already carry that warning. Their answer is yes for addition, with a tool that is about as simple as interpretability tools get: a probe.

![Overview: a sum goes into the model, two circular probes read hidden states, and a disagreement between them signals a likely error](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-fig1.webp)
*Figure 1 from the paper. One probe decodes the model's own prediction (here 8xx), another decodes the ground truth (7xx). The mismatch is the alarm. Source: Sun et al., EMNLP 2025.*

I read the EMNLP 2025 proceedings version (18 pages, ACL Anthology). Every number below comes from it, except where I say I computed it myself.

## Why this is not the usual confidence score

The standard cheap error signal is the model's own output probability. Low probability on the answer token suggests trouble. That signal is weak exactly when you need it, because a model can be confidently wrong.

A second option is to ask the model to check itself, which costs extra generation and often fails (Huang et al., 2024).

A probe is a third route. It is a tiny classifier trained on the hidden states of a frozen model. It costs one matrix multiplication at inference, and it can use information that the model holds but does not write out.

That last point is the heart of the paper. Other work (Orgad et al., 2025; Gekhman et al., 2025) has found that models can encode a correct answer internally while outputting a wrong one. If that holds for arithmetic, then the model's state at the `=` sign contains two different digits: the one it believes and the one that is true.

## The setup: one token, one digit

The base task is two-operand addition. Operands are integers from 100 to 999, restricted so the sum stays below 1000. The model is Gemma 2 2B IT, a 26-layer instruction-tuned model, prompted with two worked examples in a `«x+y=z»` format.

Three design choices shape everything that follows.

**Where to read.** The probe reads the residual stream (the running per-token state that every layer adds into) at the `=` token. This is the last position before the answer begins, so whatever the model has computed about the sum should be available there.

**What to read.** Gemma's tokenizer splits numbers into single digits, so the first thing the model writes is the hundreds digit. The probes predict only that digit. The authors justify this with error statistics from 319,972 sums: 3,329 were wrong (1.04%), and 3,328 of those had a wrong hundreds digit.

**How to balance.** A model that is right 99% of the time gives a lazy detector 99% accuracy for saying "correct" every time. So the authors sample 800 examples balanced across hundreds digits and across right and wrong outputs, split 70/30 into train and test. Each probe trains for 10,000 epochs, separately at each layer.

I computed two consequences of these choices. The test split has 240 examples, so a 90% accuracy figure carries a 95% confidence interval of roughly plus or minus 4 points. And since both operands are at least 100 and the sum is below 1000, the hundreds digit runs from 2 to 9, which makes chance for the digit probes about 1 in 8, not 1 in 10.

## Step one: where the number lives

Before training anything, the authors run PCA on the `=` activations and color each point by the true hundreds digit.

![PCA of residual stream activations at layer 15 shows overlapping digits, while layer 25 shows separated clusters arranged in a circle](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-fig2.webp)
*Figure 2 from the paper. At layer 15 the digit classes are mixed. At layer 25 they separate and arrange themselves around a ring. Source: Sun et al., EMNLP 2025.*

The layer 25 picture has digits laid out around a loop, in order. This matches a line of work on circular and helical number representations in language models (Levy and Geva, 2025; Kantamneni and Tegmark, 2025), and on circular features for days of the week (Engels et al., 2025). The [analysis of multi-dimensional features](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear) covers that last result.

A PCA plot is a hint, not evidence. The probes are the real test.

## Step two: four probes, from simple to flexible

### The circular probe

**The problem.** If digits sit on a ring, a probe that outputs one number on a straight line is fighting the geometry. Going from 9 to 0 is a small step on a ring and a large jump on a line.

**The analogy.** Think of a clock face. To read the hour you do not measure a length. You look at the angle of the hand.

**The mechanism.** The probe learns two directions in activation space. Projecting the hidden state onto them gives a point in a plane. The angle of that point, measured from the origin, is converted into a digit.

![Sketch of a circular probe: a long hidden-state vector is projected onto two learned directions, and the angle of the resulting point is read off a dial of digits](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-1.webp)
*The circular probe reads a direction on a dial, so only two weight vectors are needed.*

**The math.** Let $x_l \in \mathbb{R}^{d}$ be the residual state at layer $l$, where $d$ is the model width. Let $w_1, w_2 \in \mathbb{R}^{d}$ be the learned probe directions.

$$\theta = \mathrm{atan2}\left(w_1^\top x_l,\; w_2^\top x_l\right) \in [0, 2\pi), \qquad \hat{y} = \theta \cdot \frac{10}{2\pi}$$

Here $\mathrm{atan2}$ returns the angle of a point from its two coordinates, and $\hat{y}$ is the continuous digit estimate. Training uses a smooth $\ell_1$ loss between $\hat{y}$ and the true digit $y$, with the AdamW optimizer.

**A worked example (mine, illustrative).** Each digit owns 36 degrees of the dial. If the two projections give a point at 248 degrees, then $\hat{y}$ is 248 times 10 divided by 360, about 6.9, which reads as digit 7.

**When it fails.** The loss as written compares $\hat{y}$ and $y$ on a line, so a prediction of 9.9 for a true 0 is punished heavily even though the two are neighbors on the dial. The labels here run only from 2 to 9, which limits the damage. For ones or tens digits, where 9 and 0 are both common, I would want a wrap-aware loss.

### The linear, logistic and MLP probes

The other three probes set the scale of comparison.

| Probe | Output rule | Free parameters (my count, width 2,304) |
| --- | --- | --- |
| Circular | angle of two projections | about 4,600 |
| Linear regression | one scalar, rounded | about 2,300 |
| Multi-class logistic | largest of 10 class scores | about 23,000 |
| MLP, one hidden layer of 512 | largest of 10 class scores | about 1.2 million |

The width of 2,304 is from the public Gemma 2 2B configuration, not from the paper.

The linear regression probe is $\hat{y} = w^\top x_l + b$, rounded to the nearest integer and trained with an $\ell_2$ penalty. The logistic probe instead learns one weight vector $w_i$ per digit and picks the winner:

$$\hat{y} = \arg\max_{i} \; w_i^\top x_l$$

The MLP adds a ReLU layer between the state and the ten scores:

$$\hat{y} = \arg\max_{i} \left[ W_2^\top \, \mathrm{ReLU}\left(W_1^\top x_l + b_1\right) + b_2 \right]_i$$

with $W_1 \in \mathbb{R}^{d \times 512}$, $W_2 \in \mathbb{R}^{512 \times 10}$ and bias vectors $b_1, b_2$.

Note what the logistic probe is. It is a linear function of the activations followed by a maximum. So "the linear probe fails" in this paper means "scalar regression fails", which is a narrower claim than "digits are not linearly decodable". I return to this below.

## Result: the model's answer and the true answer are both there

![Three panels of accuracy against layer index for output-digit probes, ground-truth probes and error detectors on 3-digit addition](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-fig3.webp)
*Figure 3 from the paper. (a) Decoding the model's output digit. (b) Decoding the true digit. (c) Error detectors, with the dashed line at the majority baseline. Source: Sun et al., EMNLP 2025.*

**Predicting the model's output.** Circular, logistic and MLP probes all climb with depth and plateau around 92% in the last four or five layers. The linear regression probe stays low everywhere. The late rise fits earlier circuit work showing that late MLP blocks compute arithmetic results.

The circular probe matching an MLP with hundreds of times more parameters is the most informative part. It suggests the digit really does sit on a ring, since a two-direction readout suffices. It agrees with the picture in [Arithmetic Without Algorithms](https://arxiv.org/abs/2410.21272) that late-layer MLP neurons assemble the answer, though that work studies a different mechanism question.

**Predicting the truth.** Retrain the same probes with the correct digit as the label, and accuracy again passes 90% in late layers. The model writes a wrong digit, yet a readout from the same state often recovers the right one.

Think about what more than 90% means on this half-wrong set. A truth probe that merely copied the model's output would score 50%, because it would be right on every correct example and wrong on every error. I computed the floor: if overall accuracy is 90% and it could be at most 100% on the correct half, then accuracy on the error half is at least 80%. The paper does not report that conditional number directly, and I wish it did.

**Is the probe just doing the sum?** A flexible probe could, in principle, read the two operands and add them itself. The authors test this with a control. At layer 5, an MLP probe recovers every operand digit well:

| Operand digit | Accuracy at layer 5 |
| --- | --- |
| First operand: hundreds, tens, ones | 95.0%, 88.3%, 95.0% |
| Second operand: hundreds, tens, ones | 98.3%, 99.6%, 100% |

Yet the truth digit is only decodable in deep layers. If the probe could do the arithmetic from operands, it would succeed at layer 5 too. It does not, so the deep-layer accuracy reflects work the model did.

The authors are careful about what this shows. They write that the probes likely refine partial, noisy information about the result that is already in the residual stream, not that there is a clean stored copy of the right answer. I think that is the right reading. The control rules out the probe computing from raw operand encodings. It does not rule out the probe finishing a computation the model has mostly done.

## Step three: turning two readings into an alarm

The paper tries five detectors. They fall into two families.

**Separate probes.** Train an output probe and a truth probe independently, then compare:

$$\hat{y}_c = \mathbb{1}\left[\hat{y}_{\text{model}} = \hat{y}_{\text{GT}}\right]$$

The indicator $\mathbb{1}[\cdot]$ is 1 when the two digits agree, meaning "predicted correct". This needs no new training. It applies to the circular, logistic or MLP probes.

![Two side by side panels for the sum 327 plus 471: when the output probe and the truth probe point to different digits the step is flagged, and when they match it passes](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-2.webp)
*Illustrative example. The detector never needs the true answer at run time, only the two probe readings.*

The main text describes the separate circular detector as returning 1 when the probes disagree, while equation 8 in the appendix returns 1 when they agree. The two differ only in which class is called positive, but a reimplementer should pick one and say so.

**Joint and direct probes.** Alternatively, train for correctness itself. One option is a single MLP with two output classes, correct or incorrect. Another trains two circular probes together:

$$\hat{y}_c = \sigma\left(\theta_1 - \theta_2\right)$$

where $\theta_1$ and $\theta_2$ are the two probe angles and $\sigma$ is the sigmoid function.

This formula deserves a second look. A sigmoid of a signed difference gives 0.5 when the two angles agree, and it treats a gap in one direction as the opposite of a gap in the other. As written it cannot express "close means correct, far means wrong", which would need the absolute or cosine distance. The joint training can still find some useful pair of projections, but I would not read the two angles as "model digit" and "true digit" in this variant.

**Result.** All detectors sit near chance in early layers and improve sharply late, with most above 90% and some approaching 95%, against a 50% baseline. The appendix reports best detectors at 94.6%, 95.8% and 95.4% under 0-shot, 1-shot and 2-shot prompts, so the result does not hinge on the prompt format.

## Does it survive chain-of-thought?

Bare sums are a lab setting. The authors next build a structured reasoning set from GSM8K.

They keep only problems that need addition, use Claude 3.7 Sonnet to turn each into a template with symbolic numbers (20 manually checked, all accurate), and resample the values from 100 to 999. Gemma is asked to write each intermediate step as `<a+b=c>`. They take at most one step per response: the first wrong one if any, otherwise the first one. The result is 685 steps, roughly balanced, split 80/20.

For context on how hard this is for the model: 83% of its intermediate steps follow the format, 94.1% of those are arithmetically right, and whole-problem accuracy is only 29.6%.

![Three panels of accuracy against layer index for probes on chain-of-thought steps](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-fig4.webp)
*Figure 4 from the paper. The same three experiments at the `=` of each reasoning step. Source: Sun et al., EMNLP 2025.*

The shape repeats with some loss. Output-digit probes reach about 92% for MLP and logistic, with a sharp rise between layers 15 and 20. The circular probe lags at about 85%. Truth probes land between 80% and 90%, and so do the error detectors. The authors attribute the drop to the surrounding word-problem text adding noise. I computed that this test split is about 137 steps, so the interval around these figures is wider than in the arithmetic setting, about plus or minus 6 points.

The circular probe falling behind here is worth noting. The ring explains the clean setting well. In context, more flexible readouts recover more.

### The transfer test

Then comes the strongest experiment in the paper. Take the detectors trained on bare 3-digit sums, and apply them to the reasoning steps without any further training.

![Accuracy against layer index for error detectors trained on pure arithmetic and evaluated on GSM8K steps](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-fig5.webp)
*Figure 5 from the paper. Detectors trained on isolated sums, evaluated on reasoning steps. Source: Sun et al., EMNLP 2025.*

They reach about 85%, close to probes trained on the reasoning data itself. So the directions that encode "the sum being written" and "the true sum" are largely shared between a bare prompt and a step buried in a word problem.

So you can train on free synthetic sums and monitor a setting where labels are costly. It also weakens the worry that probes only picked up the prompt template, a live concern shown by the [study of probes detecting task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).

## Using the alarm: selective re-prompting

A detector is useful if something happens after it fires. The authors use the best one, a single MLP on layer 25, trained only on pure arithmetic. When it flags a step, they append a short message, repeat the equation up to `=`, and let the model redo only that step.

Over 685 GSM8K steps the detector produced 178 true positives and 22 false positives (counted against full-number correctness).

![Proportional bars showing 685 steps, the 200 flagged ones split into 178 real errors and 22 false alarms, and the small number of errors that get fixed](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-3.webp)
*The funnel from the paper's counts: flagging is strong, repairing is the bottleneck.*

Five wordings of the message were tried:

| Message style | Errors fixed (of 178) | Correct steps preserved (of 22) |
| --- | --- | --- |
| suspicious ("That step looks suspicious...") | 11.80% | 100% |
| neutral ("That step looks incorrect...") | 11.80% | 100% |
| specific ("The calculation in this step is incorrect...") | 10.11% | 100% |
| stronger ("That's definitely wrong...") | 8.99% | 95.45% |
| detailed ("I made an error in adding these numbers...") | 6.18% | 100% |

Working backwards from the percentages (my arithmetic): the best messages fix 21 of 178 errors. The stronger message fixes 16 and breaks 1 of the 22 correct steps. The detailed one fixes 11.

Two more numbers I derived. Precision of the flag is 178 out of 200, or 89%. If the 685 steps are close to half wrong, as the dataset description says, then the detector catches roughly half of all errors, around 52%, at this threshold. Treat that recall as an estimate, since the paper does not state the class counts for this run.

So the net effect under the best message is 21 fixed and none broken, about 3 points of step accuracy on a half-wrong sample. That is a real gain with little risk. It is also small, and it is measured per step, not as final-answer accuracy.

The introduction says the method corrects "up to 11%" of wrong steps without compromising any correct ones. The table supports 11.8% with full preservation for two messages. The pattern across wordings is the interesting part: more assertive or more elaborate feedback does worse, not better.

## Robustness checks in the appendix

The appendix stretches the setup in four directions.

- **Subtraction.** Mixing 800 addition and 800 subtraction queries gives probe and detector accuracy comparable to addition alone.
- **Wider numbers.** Operands from 100 to 99,999 (900 examples, balanced on the first digit) still decode well.
- **Another model.** Phi-3-mini (3.8B), with a different architecture and tokenizer, shows the same trends, with detectors above 90% in deep layers.
- **Free-form reasoning.** A "let's think step by step" prompt with no enforced format. GPT-4.1-mini extracts operands and predicted results (20 spot-checked). The probes here are the ones trained on the wider pure-addition set.

The free-form result is the honest stress test, and performance drops a lot.

![Bar chart of five detector types on free-form reasoning, between about 61 and 72 percent, compared with 80 to 90 percent on structured steps and a 50 percent baseline](/imgs/blogs/probing-for-arithmetic-errors-in-language-models-4.webp)
*Free-form reasoning costs 10 to 20 points or more, though every detector stays above chance.*

The best detector reaches 72.1% (MLP), then 70.3% (two separate MLPs), 69.0% (joint circular), 67.5% (separate logistic) and 61.3% (separate circular). These are the maximum over all layers, which is an optimistic way to report.

The digit probes show the same stress. Output-digit accuracy stays high for logistic (86.95%) and MLP (85.47%) but truth-digit accuracy falls to 64.13% and 69.01%. Circular drops to 66.29% and 49.26%. Linear regression scores 3.06% and 4.54%, which is below chance. A probe scoring below chance is not finding nothing. It is producing values that round outside the right range, which again points at the regression head rather than the absence of linear information.

## Critique

### What is solid

The operand-probe control, the transfer test, and the plain reporting of a weak self-correction result (including the harm check) are all good practice.

### What I would want to see

**A difficulty baseline.** The model's errors are unlikely to be random. They probably cluster on particular operand pairs, such as sums near a hundreds boundary where a carry from the tens column decides the leading digit. A classifier that sees only the two operands could learn which pairs are risky, without reading anything about what the model did. If such a baseline reached detector-level accuracy, the hidden-state story would be much weaker. The operand probes show that operand information is present at layer 5, so this is an easy control to run.

**Accuracy on the error half.** Truth-probe accuracy split by whether the model was right is the direct evidence for "the model knows better than it says". The paper gives only the pooled number.

**A fair linear comparison.** The logistic probe is linear and works. The linear regression probe uses a different loss and a rounding step, with one regularization strength (0.1) taken from earlier work. The conclusion should be that regression to a scalar is the wrong head for this geometry, not that arithmetic is nonlinearly encoded.

**Controls on re-prompting.** Re-prompting randomly chosen steps, or all steps, would show how much of the 11.8% comes from the detector and how much from giving the model a second try at all. Without it, preservation on only 22 false positives is also a thin sample: one failure is 4.5 points.

**Probes against cheaper signals.** There is no comparison with output-token probability or entropy.

### Scope

The claims cover addition (subtraction in the appendix) on two small models, with leading-digit correctness as the target. Errors in later digits would need one probe per position. Multiplication and division are untested, as the authors state.

### What would change my mind

I currently believe the probes read something the model computed about the sum, and that the disagreement between two readings is a usable warning. I would drop that belief if an operand-only classifier, trained on the same 560 examples, matched the detectors on the same test split. I would strengthen it if truth-digit accuracy on the model's errors alone stayed well far above zero.

## What I would take away

If you run a small model on tool-free numeric reasoning, this is a cheap monitor to try. Label sums with a script, fit a two-class MLP on a late layer, and check it on your own traces before trusting it. Budget for the drop from structured to free-form text.

Do not expect the warning to repair the answer. The paper's numbers say the model, told it may be wrong, usually repeats the mistake. A better use of the flag is to route that step to a calculator or code tool, where the fix is reliable. That routing is my suggestion, not something the paper tested.

The [sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) is a useful companion on when probes beat other tools.

## References

- Yucheng Sun, Alessandro Stolfo, Mrinmaya Sachan. [Probing for Arithmetic Errors in Language Models](https://aclanthology.org/2025.emnlp-main.411/). EMNLP 2025, pages 8111 to 8128. Code: [github.com/yuchen9-5un/arithmetic-error-probing](https://github.com/yuchen9-5un/arithmetic-error-probing).
- Orgad et al. LLMs Know More Than They Show. ICLR 2025.
- Kantamneni and Tegmark. Language Models Use Trigonometry to Do Addition. 2025.
- Levy and Geva. Language Models Encode Numbers Using Digit Representations in Base 10. NAACL 2025.
- Nikankin et al. [Arithmetic Without Algorithms](https://arxiv.org/abs/2410.21272). ICLR 2025.
- Huang et al. Large Language Models Cannot Self-Correct Reasoning Yet. ICLR 2024.
