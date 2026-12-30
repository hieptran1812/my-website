---
title: "AdaRAS: Steering Reasoning-Critical Neurons at Test Time, and What a 13 Point Gain Means"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How Dong and coauthors pick a few dozen MLP neurons from correct and wrong reasoning traces, nudge them during inference behind a failure predictor, and how much evidence the headline numbers carry."
tags: ["paper-reading", "activation-steering", "reasoning", "neurons", "mechanistic-interpretability", "test-time", "adaras", "qwen3", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Identifying and Transferring Reasoning-Critical Neurons: Improving LLM Inference Reliability via Activation Steering"
  authors: "Fangan Dong, Zuming Yan, Xuri Ge, Zhiwei Xu, Mengqi Zhang, Xuanang Chen, Ben He, Xin Xin, Zhumin Chen, Ying Zhou"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1453/"
---

> [!tldr]
> - **Claim.** A small set of MLP neurons behaves differently in correct and wrong reasoning. Adding a fixed vector built from them during inference fixes some wrong answers. The method is called AdaRAS (Adaptive Reasoning Activation Steering).
> - **Recipe.** Compare mean activations over correct and wrong traces, keep neurons whose sign flips, take the top K, and add the resulting vector only when a small predictor expects the model to fail.
> - **Headline.** On Qwen3-1.7B, AIME-24 rises from 47.83% to 60.87% and AIME-25 from 40.91% to 54.55%. Across ten benchmarks the mean gain is about 5 points.
> - **The catch.** Each of those AIME gains is three questions. The steering strength and K appear to be chosen on the evaluation sets, and several statements in the text disagree with the tables.

This post reads the EMNLP 2026 proceedings version from the ACL Anthology, including the appendices. Numbers I computed myself are labelled as such.

## The problem: reasoning fails late, and fixing it is expensive

A reasoning model writes a long chain of steps and then commits to an answer. When it is wrong, the usual remedies cost something. You can post-train it (more data, more GPU time), sample many answers and vote (more inference), or rewrite the prompt and hope.

Activation steering is a cheaper idea. You leave the weights alone and, while the model runs, you add a vector to some internal activation. Think of a mixing desk: the song is already recorded, and you push a few faders to change how it sounds.

Steering has worked for single attributes such as refusal, truthfulness or tone. The authors argue that reasoning correctness is harder, because it is a property of a whole trajectory and not of one output token. A vector that nudges style at the last token may say nothing about whether step 14 followed from step 13.

So their question is narrow and practical. Can an activation-level edit, computed once from a handful of examples, improve answers on new questions?

![Figure 3 from Dong et al. (2026): overview of AdaRAS with neuron identification, activation selection and adaptive intervention](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-fig1.webp)

The overview figure shows the three stages. Panel (a) contrasts traces, panel (b) filters neurons, and panel (c) gates the intervention at test time. The rest of this post walks them in order.

## First, is correctness even visible in the activations?

Before building a steering method, the authors check that there is a signal to steer. They probe Qwen3-1.7B and Qwen3-4B on AIME and AMC-12 problems.

A **probe** is a small classifier trained on a model's internal numbers. If it can predict some property well above chance, that property is readable from the activations. Readable does not mean the model uses it, a distinction that matters later.

The setup, from Appendix A, is this:

- Qwen3-32B samples 8 traces per question at temperature 1.0.
- Only questions with exactly 4 correct and 4 wrong traces are kept, which leaves 15 AIME questions out of 60 and 13 AMC-12 questions out of 104.
- Activations at the last token before the final answer are extracted from the 1.7B and 4B models.
- An L1-regularised logistic regression is trained on the 131,072 features with the highest ANOVA F-statistic.

The reported AUROC (the chance that a random correct trace scores above a random wrong one) is 0.76 for Qwen3-1.7B on AIME, 0.72 for the 4B model, and 0.71 and 0.67 on AMC-12.

Those are modest but real values. Two cautions apply. There are 120 AIME samples and over a hundred thousand features, so this is a very wide regression. The paper also describes a random 4:1 split over samples, with traces from one question able to land on both sides, and it does not say whether feature selection happened inside the training folds. The balanced 4 and 4 design limits one kind of leak (question identity alone predicts nothing), but selection leakage would still inflate the score.

A third point is easy to miss. The traces come from the 32B model while the activations come from a smaller model reading them. So this preliminary result says the small model's state reflects whether someone else's solution was right.

![Figure 2 from Dong et al. (2026): mean neuron activations in successful versus failed reasoning on AIME](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-fig2.webp)

The paper's scatter plot makes the neuron-level version of the claim. Each point is a neuron, plotted by its mean activation in failed traces (horizontal) against successful ones (vertical). Most sit near the diagonal. A few stand well off it, such as neuron 3028 in layer 27, which is much higher in successful reasoning, and neurons 246 and 1908 in layer 26, which go the other way.

## Technique 1: score each neuron by a mean difference

**The problem.** A Transformer layer has thousands of MLP neurons. You want the ones that differ between good and bad reasoning, without training anything that might overfit.

**The intuition.** Record a factory's sensors on good production runs and on bad ones, then average each sensor over each run. The sensors with the biggest gap between good and bad are your suspects.

**The mechanism.** For each question you need a pair of traces with the same input and opposite outcomes, one correct ($p^+$) and one wrong ($p^-$). The paper samples several traces per question at high temperature, splits them by correctness, and pairs them. Section 4.1 says 4 pairs per probing question.

**The math.** Let $a^l_i(t)$ be the activation of neuron $i$ in layer $l$ at token $t$. The average over a whole trace $p$ of length $\lvert p \rvert$ is

$$\mu(a^l_i, p) = \frac{1}{\lvert p \rvert} \sum_{t \in p} a^l_i(t)$$

The reasoning-critical score is the expected gap over the $N$ pairs:

$$S(l,i) = \mathbb{E}_{k \sim [N]} \Big[ \mu(a^l_i, p^+_k) - \mu(a^l_i, p^-_k) \Big]$$

Averaging over every token is the main departure from standard contrastive activation addition, which reads the difference at the answer token. A trace-wide mean is meant to capture patterns that persist through the reasoning.

**Why not use the probe weights?** The authors found probe-based importance unreliable, because it depends on which features were preselected and on whether the probe generalises. A difference of means has no fitted parameters.

**Where it breaks.** A mean over thousands of tokens blurs timing. A neuron that fires hard at one decisive step and is quiet elsewhere will score near zero. Correct and wrong traces also differ in length and content, so a gap can reflect what the trace talks about as much as whether it is right.

## Technique 2: keep only the neurons that flip sign

**The problem.** A large difference can come from a neuron that is strongly active in both cases, only a bit more in one.

**The intuition.** Prefer a switch that points up when things go well and down when they go badly. A dial that reads high in both cases, slightly higher in one, is a weaker clue.

**The mechanism.** Qwen models use SwiGLU activations, whose output can be negative. The authors keep a neuron only if its mean has opposite signs in the two groups:

$$\mathbb{E}_k\big[\mu(a^l_i, p^+_k)\big] \cdot \mathbb{E}_k\big[\mu(a^l_i, p^-_k)\big] < 0$$

Survivors are ranked by $\lvert S(l,i) \rvert$ and the top $K$ are kept. Every other entry of the steering vector is zero.

**Worked example.** The grid below uses six invented neurons. Neuron E has a sizeable gap of 1.6 but stays negative in both groups, so it is dropped. Neuron D does flip, but its gap is too small to make the top three.

![Toy worked example of selecting neurons by sign flip and then by size of mean difference](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-1.webp)

Note what the word "critical" means here. A neuron that is higher in wrong traces gets a negative entry, so steering suppresses it. The paper's definition of RCNs as neurons that positively contribute to correct reasoning is narrower than what the filter actually selects.

**Where it breaks.** The sign test is all or nothing. A neuron with means of 0.01 and -0.01 passes while one with means of 5.0 and 0.5 fails. The final ranking by gap size rescues the first case, but not the second.

A related idea appears in [AUSteer's sign-count selection of single activations](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more), which also chooses individual numbers instead of whole layers.

## Technique 3: add the vector during generation

**The mechanism.** The sparse vector $S'_l$ for each layer is added at every decoding step with one scalar strength $\alpha$. The paper writes it as

$$h^l = h^{l-1} + W^l_{\text{down}}\, \phi\big(W^l_{\text{up}} h^{l-1}\big) + \alpha S'_l$$

Here $h^l$ is the hidden state after layer $l$, $W^l_{\text{up}}$ and $W^l_{\text{down}}$ are the two MLP projections, $\phi$ is the nonlinearity, and $\alpha \ge 0$ sets the strength.

This equation does not type-check as printed, in my reading. The selected units are MLP post-activation neurons (Appendix A.2 says so), so $S'_l$ has the width of the expanded MLP layer. The residual state $h^l$ is narrower. The sentence above the equation says steering is applied within the MLP block, which would mean

$$h^l = h^{l-1} + W^l_{\text{down}} \Big( \phi\big(W^l_{\text{up}} h^{l-1}\big) + \alpha S'_l \Big)$$

That second form is my reconstruction, not the paper's. The released code would settle it, and I have not inspected it.

**Picture it.** In activation space, the vector points from the average wrong-trace state toward the average correct one, restricted to a few coordinates. A small multiple of it shifts the current state at each token.

![Sketch of a hidden state pushed along the steering vector only when failure is predicted](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-2.webp)

**Where it breaks.** The vector is the same at every token and for every question. It cannot know that a particular geometry problem needs a domain check while another needs careful algebra. The magnitude is also inherited from raw activation gaps, so $\alpha$ has to absorb whatever scale those happen to have.

## Technique 4: only steer when failure is predicted

**The problem.** A steering vector that repairs some wrong answers can break some right ones.

**The intuition.** A clinic triages before it treats. Patients who look healthy are left alone.

**The mechanism.** A small classifier reads activations induced by the question and predicts whether the base model will fail. Its features are 256 activations chosen by F-statistic. Table 9 describes a two-layer network of width 256, trained with Adam and early stopping. Appendix C.1 adds that it pools over all tokens with attention, which the table does not show.

If the predictor says "fail", the vector is applied. Otherwise the model decodes as usual. The predictor reaches AUROC 0.8347 on AIME.

In symbols of my own, with $g(x)$ the predictor's failure probability for input $x$ and $\tau$ a threshold:

$$\alpha(x) = \begin{cases} \alpha & \text{if } g(x) \gt \tau \\ 0 & \text{otherwise} \end{cases}$$

**Where it breaks.** An AUROC of 0.83 still misroutes many inputs. Missed failures get no help, and false alarms steer questions that were already fine. The paper does not report the threshold, how often the gate fires on each benchmark, or how many right answers steering destroys.

This gate-then-steer shape is the same one studied in [MERA, which steers only when a probe predicts an error](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for), where per-input abstention gets a more formal treatment.

## Experimental setup

The base model is Qwen3-1.7B with greedy decoding. There are ten benchmarks, six in mathematics and four in coding (two of which are stricter-test variants of HumanEval and MBPP). Neurons are identified on a few held-out "probe" questions per dataset: 7 from AIME-24 and 8 from AIME-25, and 13 to 15 elsewhere. The main runs use $K = 50$.

Three kinds of baseline are compared. Plain chain-of-thought prompting is the unsteered model. Three post-trained 1.5B reasoning models stand in for the training route. A "Probing" baseline steers the same number of neurons but ranks them by probe weight.

## Results

Here are the Table 2 numbers for plain prompting, probing-based steering and AdaRAS. The last column is my conversion of each gain into a count of extra correct questions, using the test-set sizes in Table 8.

| Benchmark | Test size | CoT | Probing | AdaRAS | Extra correct (author-computed) |
| --- | --- | --- | --- | --- | --- |
| AIME-24 | 23 | 47.83 | 43.48 | 60.87 | 3 |
| AIME-25 | 22 | 40.91 | 50.00 | 54.55 | 3 |
| AIME-Extend | 150 | 47.33 | 48.00 | 52.67 | 8 |
| MATH-500 | 500 | 84.80 | 85.40 | 86.40 | 8 |
| GSM8K | 1,319 | 88.32 | 88.32 | 89.08 | 10 |
| AMC-12 | 91 | 65.93 | 73.63 | 70.33 | 4 |
| HumanEval | 149 | 77.18 | 77.85 | 79.19 | 3 |
| HumanEval+ | 149 | 69.80 | 72.48 | 73.15 | 5 |
| MBPP | 378 | 68.78 | 70.37 | 72.22 | 13 |
| MBPP+ | 378 | 58.20 | 59.52 | 60.58 | 9 |

The direction is consistent: AdaRAS beats plain prompting on all ten. That is the strongest thing in the paper. The mean gain is 5.00 points, with 9.11 points on the AIME and AMC sets against 2.26 on the rest (I recomputed all three and they match).

The one benchmark where AdaRAS loses to a baseline is AMC-12, where probing-based steering reaches 73.63 against 70.33. The post-trained models trail by wide margins on several sets, and they are not the same base model as the one being steered, so that comparison says little about steering versus training.

![Counting squares showing that the AIME-24 and AIME-25 gains are three questions each](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-3.webp)

The counting picture is the point I would hold on to. With 23 questions, one question is 4.35 points. A binomial standard error for an accuracy near 50% on that many items is about 10 points (author-computed). Even in the best case, where AdaRAS fixes three questions and breaks none, an exact paired test on one AIME set gives a two-sided p of 0.25. The paper reports no uncertainty for greedy results and no count of answers flipped in each direction.

The larger sets are more informative and show smaller effects. On GSM8K the gain is 10 questions out of 1,319.

### Transfer across datasets and models

This is the "transferring" in the title. Neurons identified on AIME are applied to other benchmarks, including coding.

| Benchmark | Own-dataset neurons | AIME neurons |
| --- | --- | --- |
| MATH-500 | 86.40 | 87.40 |
| GSM8K | 89.08 | 89.39 |
| AMC-12 | 70.33 | 71.43 |
| HumanEval | 79.19 | 80.54 |
| HumanEval+ | 73.15 | 73.15 |
| MBPP | 72.22 | 72.75 |
| MBPP+ | 60.58 | 61.11 |

AIME-derived neurons do better on six sets and tie on one. The text says they consistently do better and by less than 1 point; the HumanEval gap is 1.35 and HumanEval+ is a tie. The underlying result still stands: the vector does not seem to be tied to its source dataset.

That cuts two ways. It may mean the neurons encode a general reasoning habit. It may also mean the vector has a generic effect, such as a shift in verbosity or confidence, that helps a little almost everywhere. The paper's Table 13 argues against a length effect, since steered responses are not consistently longer.

On Qwen3-4B with the same AIME-identified approach, AIME-25 rises from 59.09 to 72.73 (three questions), AIME-Extend from 68.67 to 76.67 (twelve), and AIME-24 from 56.52 to 60.87 (one). Gains on the remaining seven sets run from about 0.5 to 3 points. On Qwen3-14B, AIME-24 does not move at all.

## Ablations: which parts carry the weight

![Bar chart of the ablation results on AIME-24 and AIME-25](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-4.webp)

Table 5 removes one component at a time. Random neurons are clearly harmful, falling to 34.78 and 27.27, so the choice of neurons matters. Removing the sign-flip filter costs about 9 points on each AIME set, which is two questions.

Removing the gate gives 56.52 and 45.45. Steering everything still beats plain prompting, and the gate adds one question on AIME-24 and two on AIME-25.

Two rows deserve a second look. The "without mean difference" row reads 43.48 and 50.00, which are exactly the plain Probing numbers from Table 2. Appendix E.5.1 reports that probing with the gate scores 52.17 and 40.91. So the ablation row seems to swap the score and also drop the gate (and possibly the sign filter), which makes it hard to credit the mean difference alone.

Second, Table 18 reports a "magnitude only" variant, meaning top 50 by gap with no sign filter, at 56.52 and 45.45. Table 5's "without activation selection" row, which sounds like the same variant, reports 52.17 and 45.45. One of the two AIME-24 numbers is off, or the two rows differ in a way the text does not explain.

## Hyperparameters and where the edits land

![Figure 4 from Dong et al. (2026): accuracy on AIME as intervention strength and top-K vary](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-fig3.webp)

Figure 4 sweeps the strength $\alpha$ and the neuron count $K$, and both sweeps are plotted as accuracy on AIME-24 and AIME-25. The text reports peaks at $\alpha = 0.3$ and $0.4$, and a peak near 50 neurons. Going to 2,000 neurons loses about 6 points on AIME-24.

The shape supports sparsity. The problem is where the curves were measured. No separate validation split is described for choosing $\alpha$ or $K$, and those same AIME sets give the headline numbers. Appendix C says $\alpha$ is searched in the range 0.1 to 0.3, yet Section 5.1 puts the AIME-25 peak at 0.4. With one question worth 4 to 5 points, picking the best of ten settings on the test set can easily manufacture a gain of the size reported.

There is also a unit question about $K$. Section 3.2 describes keeping the top $K$ neurons for each layer. Section 5.1 says 50 neurons is about 0.03% of all neurons, which implies a pool of roughly 170,000 and therefore 50 in total, not 50 per layer. The two readings differ by the number of layers.

![Figure 5 from Dong et al. (2026): activation shifts by layer for probing-based steering and AdaRAS](/imgs/blogs/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference-fig4.webp)

Figure 5 compares where the two methods change activations. Probing-based steering touches early layers widely, while AdaRAS concentrates on later layers with smaller shifts. The text says "later layers" and Appendix C says "middle-to-late", a small difference.

The authors also compute two geometric features of the layer-by-layer path of each hidden state. "Magnitude" is the summed step length divided by the start-to-end distance, so lower means a straighter path. "Angle" is the analogous ratio for turning angles. Steered samples show lower, tighter magnitude and similar angle. That shows the edit changes internal geometry in a particular way, not that straighter paths cause correct answers. For a fuller look at how correct and wrong chains separate in activation space, see [the step-by-step trajectory study on Llama 3.1](/blog/paper-reading/ai-interpretability/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn).

## Cost, prompts and stronger baselines

The appendix adds checks that strengthen parts of the story:

- **Latency.** The reported inference overhead is about 88 to 109 ms per sample. Training the gate takes minutes. The cost of sampling the contrastive traces is not included.
- **Versus voting.** Greedy AdaRAS (60.87 on AIME-24) beats majority-of-4 sampling (47.83) and a best-of-4 verifier (30.43).
- **Sampling mode.** With Qwen3-4B-Thinking-2507 over four seeds, steering adds about 1 point under sampling, with standard deviations near 2.

One check cuts the other way. Without the "Let's think step by step" trigger, plain prompting on AIME-25 scores 50.00 and AdaRAS also scores 50.00. The text says AdaRAS consistently outperforms under both prompt settings, but Table 16 shows a tie there. It also shows that the AIME-25 baseline moves by two questions from one phrase, which is nearly the size of the headline gain.

## Critique

**What is strong.** The method is simple, has no trained steering parameters, and needs only a few labelled questions. It improves all ten benchmarks over the unsteered model, random neurons do the opposite, and vectors carry across datasets. The sign-flip filter is a cheap, testable idea that others can reuse.

**What is weak.**

- The hardest benchmarks are tiny, so the large percentage gains rest on a few questions.
- Tuning of $\alpha$ and $K$ appears to use test accuracy.
- The dataset linked for AIME-Extend is named as covering 1983 to 2024, so it likely overlaps AIME-24; the paper does not discuss duplicates.
- Several text claims are stronger than the tables, and the steering equation is dimensionally inconsistent.
- Causal language outruns the evidence. The neurons are selected because they correlate with correctness, and no analysis shows what any single one computes. The case studies are three hand-presented examples, although the text calls them randomly selected.

**The missing ablation.** A random vector restricted to sign-flipping neurons with the same norm as $S'_l$. Random Steering as described samples random neurons, and the paper does not say their values or norm are matched. Without that control, we cannot separate "these neurons in this direction" from "a push of this size in a sensible subset".

**What would change my mind.** A run where $\alpha$, $K$ and the gate threshold are fixed on a validation set, then evaluated once on a few hundred fresh competition problems, reporting how many answers flip from wrong to right and from right to wrong. A net gain that survives a paired test would turn a promising pattern into a result I would build on.

## Takeaways for practitioners

1. If you try contrastive steering on reasoning, average activations over the whole trace and test a sign-flip filter against plain magnitude ranking.
2. Gate the intervention, and measure the gate on its own: firing rate, misses, and right answers it breaks.
3. Convert every percentage into a question count before believing it. On a 22-question benchmark, three flips look like a breakthrough.
4. Tune on data you will not report.

## References

- Fangan Dong, Zuming Yan, Xuri Ge, Zhiwei Xu, Mengqi Zhang, Xuanang Chen, Ben He, Xin Xin, Zhumin Chen, Ying Zhou. [Identifying and Transferring Reasoning-Critical Neurons: Improving LLM Inference Reliability via Activation Steering](https://aclanthology.org/2026.emnlp-main.1453/). EMNLP 2026, pages 33179 to 33198.
- Code and data as listed in the paper: [github.com/cat-sk/AdaRAS](https://github.com/cat-sk/AdaRAS).
