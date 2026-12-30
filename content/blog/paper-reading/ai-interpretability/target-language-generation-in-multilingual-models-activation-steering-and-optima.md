---
title: "Target-Language Generation by Activation Steering: Measuring the Exact Step With Optimal Control"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a probe-based, minimum-norm steering rule (LiSeCo) compares with difference-in-means for forcing a multilingual model into a chosen language, and what the three-part quality metric does and does not show."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "multilingual", "optimal-control", "linear-probe", "diffmeans", "liseco", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Target-Language Generation in Multilingual Models: Activation Steering and Optimal Control"
  authors: "James A. Michaelov, Carmen Amo Alonso, Tyler A. Chang, Roger P. Levy"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.551/"
---

> [!tldr]
> - **The problem.** Multilingual models asked to write in one language often drift into a higher-resource one, especially in long outputs or during reasoning.
> - **The idea.** Treat the layers as time steps of a dynamical system, fit a linear probe for "which language is this activation in", and move each activation only as far as needed to cross a chosen probability threshold. This is Linear Semantic Control (LiSeCo).
> - **The measurement.** A generation counts only if it is in the right language, means the right thing and is not garbled. The authors call this *adhered coherence*.
> - **The result.** Across 8 models and 12 language pairs, LiSeCo beats tuned difference-in-means on 5 models, ties on 1 and loses clearly on 2 (EuroLLM 9B and Gemma 3 1B).
> - **The catch.** Semantic coherence sits close to chance in the authors' own plots, so the combined score mostly reflects language switching and fluency.

This post works from the EMNLP 2026 proceedings version. Numbers I read off the paper's charts are marked as approximate, and numbers I computed myself are marked as author-computed.

## Why forcing a language is harder than it sounds

Suppose you give a small model the first four sentences of a story in English and you want the final sentence in Hindi. You do not write "answer in Hindi" anywhere. You want to reach into the network and nudge its internal state so that the next words come out in Hindi.

That is **activation steering**: editing the hidden vectors of a model during the forward pass, without changing any weights. The paper calls the unprompted version of the task *language forcing*.

Three things can go wrong, and they are easy to confuse:

1. The model ignores the nudge and keeps writing English.
2. The model switches to Hindi but produces word salad.
3. The model writes fluent Hindi that says the wrong thing.

A method that fixes the first problem by shoving hard tends to cause the second. So the real question is not "can you push a model into a language" but "how hard should you push, and where". The paper's answer is to let a classifier measure the distance that still has to be covered.

![Figure 1 from Michaelov et al. (2026): average training-set performance on Llama 3.2 1B by method, and tuned test-set performance for eight models](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-fig1.webp)

The right panel is the headline: tuned difference-in-means (orange) against LiSeCo with one shared setting (light blue) and tuned per model (dark blue).

## The baseline: difference-in-means

The standard tool for this job is **difference-in-means**, written DiffMeans in the paper.

### The problem it solves

You want a direction in activation space that means "Spanish rather than English", and you want it without training anything.

### The intuition

Think of two clouds of points, one for English sentences and one for Spanish sentences. Find the centre of each cloud. The arrow from the English centre to the Spanish centre is your steering direction, and you add it to whatever the model is currently holding.

### The mechanism

The paper builds the clouds from the FLORES development set, which has 997 sentences translated into many languages. For each sentence it takes the activation at the last word, at each layer $\tau$. Then, for a layer $\tau$:

$$
z_\tau = \mu_\tau^{\text{target}} - \mu_\tau^{\text{source}}, \qquad \tilde{x}_\tau = x_\tau + c \cdot z_\tau
$$

Here $x_\tau \in \mathbb{R}^d$ is the hidden vector of the last token after layer $\tau$, $\mu_\tau$ is the mean activation for a language at that layer, $z_\tau \in \mathbb{R}^d$ is the steering vector, $c$ is the **injection coefficient** (a scalar you choose) and $\tilde{x}_\tau$ is the edited vector passed to the next layer.

A close relative, **ActAdd**, does the same subtraction but between the activations of two specific words: the names each language uses for itself, such as "English" and the Hindi word for Hindi.

### A tiny worked example

In two dimensions, let the English mean be $(0, 1)$ and the Spanish mean be $(4, 1)$, so $z = (4, 0)$. With $c = 1$, a state at $(1, 2)$ moves to $(5, 2)$. A state that already sits at $(5, 0)$ moves to $(9, 0)$.

### When it fails

The second point was already on the Spanish side and got pushed four units further anyway. The shift does not depend on $x_\tau$. It also has two knobs to tune, the layer and $c$, and the paper reports that results are very sensitive to both.

![A fixed shift moves every activation by the same arrow, while LiSeCo moves each one only as far as the target line](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-1.webp)

## Reframing the layers as a controlled system

The paper's theoretical move follows earlier work by Cheng, Baroni and Amo Alonso (2024). A Transformer applies its layers one after another, so the last token's vector traces a path:

$$
x_0 = E(s), \qquad x_{\tau+1} = \ell_{\tau+1}(x_\tau), \qquad y = U(x_T)
$$

Here $s$ is the prompt string, $E$ is the embedding step, $\ell_\tau$ is layer number $\tau$, $T$ is the number of layers and $U$ is the unembedding step that produces the next token.

This is a discrete-time dynamical system, with layer index playing the role of time. Steering then means adding a control input $\theta_\tau$ at chosen layers, so that the next layer receives $x_\tau + \theta_\tau(x_\tau)$.

Control theory asks what the best input is, so you have to say what "best" means. The paper lists three requirements:

| Requirement | Plain meaning |
| --- | --- |
| Minimal disturbance | Change the activation as little as possible |
| Guaranteed language transition | The edited activation must land in the target language's region |
| Topology awareness | Respect the geometry of the space, so meaning survives the move |

By this frame, DiffMeans and sparse neuron boosting apply a $\theta_\tau$ that ignores $x_\tau$. INCLINE, the exception the authors name, uses the current activation but scales by a fixed number, so it can over-shoot.

## Finding the language region with a probe

To say "land in the target region" you need a definition of the region.

### The intuition

If languages occupy different parts of activation space, a straight cut can separate them. This is the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) applied to language identity. A **linear probe** is just a small classifier that learns where to make that cut.

### The math

At each layer the paper fits:

$$
f_\tau(x_\tau) = \mathrm{softmax}(W_\tau^{\top} x_\tau)
$$

$$
\min_{W_\tau} \; - \sum_{i=1}^{N} \sum_{j=1}^{|L|} \mathbb{1}\!\left[L^{(i)} = L_j\right] \log f_\tau\!\left(x_\tau^{(i)}\right)_j
$$

$W_\tau \in \mathbb{R}^{d \times |L|}$ holds one column of weights per language, $|L|$ is the number of languages, $N$ is the number of training sentences, $L^{(i)}$ is the true language of sentence $i$ and $\mathbb{1}[\cdot]$ is ${1}$ when the statement inside is true and ${0}$ otherwise. In words: ordinary cross-entropy training of a language classifier on hidden states.

For steering, the problem is reduced to two classes, source and target. Then $W_\tau$ is a single vector, and the probability comes from the sigmoid $\sigma(z) = 1/(1 + e^{-z})$ applied to the score $z = W_\tau^{\top} x_\tau$. The paper trains these probes on the FLORES sentences, again at the last word.

### When it fails

A probe can separate two clouds perfectly while the direction it found has no effect on what the model writes. Readable is not the same as causal, and the authors come back to this when explaining their failures.

## The minimum-norm step

Now the control problem is small enough to solve by hand. At each intervened layer:

$$
\min_{\theta_\tau} \; \lVert \theta_\tau \rVert_2^2 \quad \text{subject to} \quad \alpha_{\min} \le f_\tau(x_\tau + \theta_\tau) \le \alpha_{\max}
$$

Here $\lVert \theta_\tau \rVert_2^2$ is the squared length of the edit, and $[\alpha_{\min}, \alpha_{\max}]$ is the probability range you demand. The paper parameterises it with one number, $\alpha_{\text{inner}}$. If class ${1}$ is Spanish and class ${0}$ is English, bounds of ${[0, 0.1]}$ on the English probability force Spanish above ${0.9}$.

### The mechanism

Because the sigmoid only ever increases, a bound on probability is a bound on the score $z$. A bound on the score is a flat plane in activation space. The closest point on a plane is found by walking straight along its normal vector, which here is $W_\tau$.

So the edit is zero if the activation already satisfies the bound, and otherwise:

$$
\theta_\tau^{*} = \frac{b - W_\tau^{\top} x_\tau}{\lVert W_\tau \rVert_2^2} \, W_\tau
$$

where $b$ is the score at the violated bound. You can check it in one line: $W_\tau^{\top}(x_\tau + \theta_\tau^{*}) = b$, exactly on the line.

### A worked example

Take $W = (3, 4)$, so $\lVert W \rVert_2^2 = 25$. Say the current activation has score $-3$ and the bound you need corresponds to score ${11.5}$. Then $\theta^{*} = (14.5 / 25) \cdot (3, 4) = (1.74, 2.32)$, a move of length ${2.9}$. A state that already has score ${13}$ does not move at all.

### A sign to double-check in the printed table

The paper states the closed form in its Table 1, following Theorem 1 of the 2024 LiSeCo paper.

![Table 1 from Michaelov et al. (2026): the closed-form optimal intervention under each violated bound](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-fig2.webp)

As printed, the target score is $\log(1/\alpha - 1)$. With the standard sigmoid written above, the score that gives probability $\alpha$ is $\log(\alpha / (1 - \alpha))$, which is the negative of the printed expression. For $\alpha = 0.1$, the printed value is about ${2.2}$, and $\sigma(2.2)$ is about ${0.9}$, not ${0.1}$ (author-computed).

This could be a different sign convention for $\sigma$ that the text never states, or a typo. It does not change the shape of the method: a one-dimensional correction along the probe normal. But if you reimplement it, test that your edited activation really has the probability you asked for.

### How far is far enough

The bound has a large effect on how big the step is, because of the flat tails of the sigmoid. Going from a ${1}$ in ${10}$ source probability to ${1}$ in ${100}$ million moves the required score from about ${2.2}$ to about ${18.4}$ (author-computed).

![The score needed for each requested source-language probability grows steadily even where the sigmoid looks flat](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-2.webp)

So "minimal" is relative to the constraint you chose. A very small $\alpha_{\text{inner}}$ is a demand to land deep inside target territory, not just across the boundary. The minimum-norm rule then gets you there by the shortest route.

## Where each method touches the network

LiSeCo is defined so that it can run at every layer. Each layer checks its own probe and corrects only if its bound is violated. DiffMeans and ActAdd are normally applied at one layer or a few, chosen empirically, because adding the same vector again and again compounds.

![DiffMeans pushes once by a fixed amount, while LiSeCo checks and corrects at every layer](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-4.webp)

The guarantee is narrower than it may sound. It says that the edited vector at layer $\tau$ has the requested probe probability. It does not say that the output will be in the target language, and it does not say that the sequence of per-layer edits is jointly the smallest possible. Each layer solves its own problem greedily.

The paper's argument for why meaning should survive rests on the **semantic hub hypothesis** (Wu et al., 2024): a sentence and its translation sit closer together in representation space than a sentence and unrelated text in the other language.

$$
\mathrm{sim}(x_{L_s}, x_{L_t}) > \mathrm{sim}(x_{L_s}, u_{L_t})
$$

Here $x_{L_s}$ is the source-language representation, $x_{L_t}$ its target-language equivalent and $u_{L_t}$ unrelated target-language content. The authors infer that the nearest point of the target region preserves meaning.

That inference is my main reservation about the theory. The inequality compares two specific sentences, and says nothing about the nearest point of a half-space. What the step really guarantees is that every component perpendicular to $W_\tau$ is left alone. Whether meaning lives entirely in those components is an empirical question.

## Scoring a generation: adhered coherence

The second contribution is the measurement, and it is useful even if you never use LiSeCo.

### The task

The data is XStoryCloze, a multilingual version of StoryCloze: a short story with one plausible and one implausible ending. The authors make it crosslingual. The story is in the source language, both reference endings are in the target language, and the model writes its own final sentence.

### Three binary checks

| Check | How it is measured | Passes when |
| --- | --- | --- |
| Language adherence | fastText language ID model from the NLLB project | The top label is the target language |
| Semantic coherence | Cosine similarity of LaBSE sentence embeddings | Closer to the plausible ending than to the implausible one |
| Linguistic coherence | Log-perplexity under an n-gram language model | At most the unsteered monolingual mean plus 2 standard deviations |

The use of an n-gram model is a good choice. A neural judge of the same family would likely give low perplexity to the repetitive loops that steered models fall into.

### The combined score

$$
C = \begin{cases} 1 & \text{if } \arg\max_i \hat{p}(L_i) = t \;\wedge\; \mathrm{sim}(s_{\text{gen}}, s_{\text{true}}) > \mathrm{sim}(s_{\text{gen}}, s_{\text{false}}) \;\wedge\; L_t \le \mu(L_b) + 2\sigma(L_b) \\ 0 & \text{otherwise} \end{cases}
$$

$t$ is the target language, $\hat{p}(L_i)$ is the classifier's probability for language $L_i$, $s_{\text{gen}}$ is the generated sentence, $s_{\text{true}}$ and $s_{\text{false}}$ are the two reference endings, $L_t$ is the generation's log-perplexity, and $\mu(L_b)$ and $\sigma(L_b)$ are the mean and standard deviation from the baseline with no steering.

![Four illustrative generations, three of which fail a different one of the three checks and score zero](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-3.webp)

The rows above are examples I wrote, not model outputs from the paper. There is no partial credit.

One property to keep in mind: the semantic check is a two-way choice. Text unrelated to either ending still has about an even chance of landing closer to the plausible one. So chance on that component is near ${0.5}$, not ${0}$.

## Exploration on a small model

Testing every setting on every model was too expensive, so the authors first swept Llama 3.2 1B on six pairs among English, Spanish and Hindi, on the training split. The grid was $\alpha_{\text{inner}} \in \{10^{-1}, 10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}\}$ for LiSeCo and $c \in \{0.5, 1, 2, 4, 8\}$ for the other two. Each method was tried at a single layer and from a starting layer through to the last.

Averaged over all hyperparameters and pairs, the left panel of Figure 1 reads approximately as follows:

| Method | Single layer | From a start layer to the end |
| --- | --- | --- |
| LiSeCo | ${0.02}$ | ${0.36}$ |
| DiffMeans | ${0.08}$ | near zero |
| ActAdd | near zero | near zero |

An average over a grid measures how forgiving a method is, not only how good it can be. That is a fair thing to measure, but it should not be read as best-case performance.

The paper then keeps only multi-layer LiSeCo and single-layer DiffMeans.

![Figure 2 from Michaelov et al. (2026): adherence, linguistic, semantic and adhered coherence by first intervened layer and hyperparameter](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-fig3.webp)

Read this figure row by row.

- **Language adherence.** LiSeCo with $\alpha_{\text{inner}} = 10^{-5}$ switches language almost every time when it starts at any layer up to about 10. At $\alpha_{\text{inner}} = 0.1$ it manages roughly ${0.37}$. DiffMeans climbs towards ${1.0}$ only at the last layers.
- **Linguistic coherence.** DiffMeans collapses to zero exactly where its adherence peaks: the last layers. Large $c$ damages fluency almost everywhere.
- **Semantic coherence.** Every line, for both methods, wanders between about ${0.51}$ and ${0.59}$.
- **Adhered coherence.** The best LiSeCo settings reach roughly ${0.55}$. The best DiffMeans point is about ${0.3}$, with $c = 1$ near layer 12.

The DiffMeans picture is the trade-off from the introduction, drawn as data: push late to switch language, and the text breaks. LiSeCo's lines are flat across starting layers, which is what "needs less tuning" looks like.

A small inconsistency: the appendix labels its exploratory breakdown "Llama 3.1 1B", while the method section says Llama 3.2 1B.

## Test results on eight models

The main experiment uses 1,512 held-out test items per pair, adds Chinese, and runs 12 ordered pairs on eight models. DiffMeans keeps $c = 1$ and gets its layer chosen per model on the training split. LiSeCo runs at all layers above the embedding, with $\alpha_{\text{inner}}$ extended down to $10^{-8}$.

| Model | DiffMeans, tuned | LiSeCo, one setting | LiSeCo, tuned | Outcome |
| --- | --- | --- | --- | --- |
| BLOOM 7.1B | ${0.07}$ | ${0.10}$ | ${0.10}$ | LiSeCo |
| EuroLLM 9B | ${0.31}$ | ${0.15}$ | ${0.15}$ | DiffMeans |
| Gemma 3 1B | ${0.18}$ | ${0.10}$ | ${0.10}$ | DiffMeans |
| Llama 3.1 8B | ${0.25}$ | ${0.34}$ | ${0.39}$ | LiSeCo |
| Llama 3.2 3B | ${0.23}$ | ${0.36}$ | ${0.44}$ | LiSeCo |
| Qwen 2.5 7B | ${0.30}$ | ${0.36}$ | ${0.36}$ | LiSeCo |
| Qwen 3 8B | ${0.29}$ | ${0.29}$ | ${0.29}$ | Tie |
| Tiny Aya 3B | ${0.36}$ | ${0.45}$ | ${0.45}$ | LiSeCo |
| **Mean (author-computed)** | **${0.25}$** | **${0.27}$** | **${0.28}$** | |

All values are approximate readings from the right panel of Figure 1.

The count of 5 wins out of 8 matches the paper. The mean is a more sober summary: with one shared setting, LiSeCo's average advantage is about two points, because the two losses are large. Tuning per model widens it to about three and a half points.

The shared setting is $\alpha_{\text{inner}} = 10^{-8}$. It is best for every model except Llama 3.1 8B ($10^{-5}$) and Llama 3.2 3B ($10^{-6}$). Note that $10^{-8}$ is the smallest value in the grid. When the optimum sits on the edge of a search range, a stronger setting might do better still.

Also keep the ceiling in mind. The best bar in the chart is below ${0.5}$, so even the winning setup fails at least one of the three checks more often than not.

## The language-pair breakdown

The averages hide large swings.

![Figure 3 from Michaelov et al. (2026): adhered coherence for every source and target language pair on eight models](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-fig4.webp)

**English as target is easy.** The top row is healthy almost everywhere with LiSeCo. BLOOM from Spanish and Gemma from Chinese are the weak spots.

**English to Hindi splits the field.** On Llama 3.2 3B, DiffMeans scores about ${0.04}$ and tuned LiSeCo about ${0.55}$. On Qwen 3 8B it is the reverse: DiffMeans about ${0.44}$ and LiSeCo about ${0.10}$. On EuroLLM, DiffMeans is about ${0.43}$ and LiSeCo is zero.

**Some cells are zero for both.** BLOOM and Gemma produce almost nothing usable when steered into Hindi from any source.

The authors offer two explanations. First, the probe may find a direction that separates the languages but does not cause generation in the target language. Second, a two-class boundary in a many-language model leaves other languages on both sides: crossing from "English" to "not English" does not mean arriving in Hindi.

Both are plausible and both are testable. The language ID classifier already labels every failed generation. A table of which languages the failures land in would tell the two apart, and the paper does not report one.

## Does meaning survive?

The appendix shows semantic coherence alone for every test pair.

![Figure 10 from Michaelov et al. (2026): semantic coherence for every model and language pair, clustered between about 0.5 and 0.6](/imgs/blogs/target-language-generation-in-multilingual-models-activation-steering-and-optima-fig5.webp)

The bars are remarkably even. Almost all sit between about ${0.5}$ and ${0.6}$, for every method, model and pair, including cells where adhered coherence is zero.

Against a chance level near ${0.5}$, this is weak evidence that meaning is preserved by any method. It also means the differences in adhered coherence come mostly from the other two checks.

The paper says it provides some of the first quantitative evidence that steering alone can control generation language "while preserving linguistic and semantic coherence". The linguistic half is supported by the plots. For the semantic half I would want the unsteered model's score on the same test, in the same language, as a reference point. The paper does not report it, so the reader cannot tell whether these small models simply cannot solve this cloze task in generation form.

## Critique

**What is strong.**

- The control input depends on the current state, and it has a closed form that costs one dot product and one vector addition per layer.
- The three-part metric rejects the two cheap ways of winning: switching language with garbage, and staying fluent in the wrong language.
- The losses are reported. EuroLLM, Gemma and the English-to-Hindi asymmetry are all in the figures and the text.
- Eight models and about 7,000 GPU hours is a broad sweep for this kind of study.

**What is weak.**

- **No probe accuracy.** The explanation for failures leans on probe quality, but per-pair probe accuracy is never shown.
- **No random or shuffled-label direction.** A control with a random $W_\tau$ and the same step length would show how much of the fluency advantage comes from small edits alone.
- **No prompting baseline.** Telling the model which language to use is the obvious alternative. The authors exclude it on purpose to isolate steering, so nothing here says steering beats a prompt.
- **One task.** Single final sentences of short stories say little about the long generations and reasoning chains where drift is reported to be worst.
- **Uneven tuning.** DiffMeans has its coefficient fixed at ${1}$ for the test models, based on a sweep of one 1B model, while LiSeCo's threshold grid is extended for the main experiments.
- **Strong uniqueness claim.** The authors say LiSeCo is, to their knowledge, the only method balancing all three requirements. The third one, topology awareness, amounts here to moving along the probe's normal, which many probe-based edits also do.

**What would change my mind.** If the failure cells recovered with a multi-class probe (requiring the target to beat every other language, not only the source), then the method is right and the binary classifier was the problem. If instead LiSeCo kept failing with a probe that is accurate on held-out text, the minimum-norm step is finding directions the model does not use.

## References

- Michaelov, J. A., Amo Alonso, C., Chang, T. A., and Levy, R. P. (2026). [Target-Language Generation in Multilingual Models: Activation Steering and Optimal Control](https://aclanthology.org/2026.emnlp-main.551/). EMNLP 2026, pages 12644 to 12664. The paper lists its code repository as `jmichaelov/target-language-control`.
- Cheng, E., Baroni, M., and Amo Alonso, C. (2024). Linearly controlled language generation with performative guarantees. NeurIPS MINT workshop. Source of the LiSeCo closed form, cited as in the paper.
- [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis)
- [LA-LQR: steering a video diffusion model with a feedback controller](/blog/paper-reading/ai-interpretability/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal)
- [Kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), which drops the assumption that one straight direction is enough
- [Fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more), which shrinks the edit by choosing which numbers to touch
