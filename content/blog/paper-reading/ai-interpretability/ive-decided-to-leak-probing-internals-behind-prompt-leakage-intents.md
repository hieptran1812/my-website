---
title: "I've Decided to Leak: Catching Prompt Leakage Before the First Token"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A linear probe on the last prompt token flags requests that are likely to expose a hidden system prompt, and the fine print says how far to trust it."
tags: ["paper-reading", "ai-interpretability", "linear-probes", "prompt-leakage", "llm-security", "runtime-monitoring", "hidden-states", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "\"I've Decided to Leak\": Probing Internals Behind Prompt Leakage Intents"
  authors: "Jianshuo Dong, Yutong Zhang, Yan Liu, Zhenyu Zhong, Tao Wei, Ke Xu, Minlie Huang, Chao Zhang, Han Qiu"
  venue: "EMNLP 2025"
  url: "https://aclanthology.org/2025.emnlp-main.1082/"
---

> [!tldr]
> - **Claim.** Before a chat model writes a single token, its hidden state at the end of the prompt already carries a signal saying whether this request is likely to make it reveal its system prompt. A plain logistic regression reads that signal.
> - **Headline number.** Across three open models, the probes score AUROC above 0.90 on an in-distribution test set and on three held-out splits (new system prompts, new requests, both new).
> - **Why it matters.** A check that runs during prompt processing can block a request before anything is streamed to the user, which output filters cannot do.
> - **Most useful side finding.** Testing with greedy decoding alone misses a large share of leaks that sampling exposes.
> - **Where to be careful.** The layer and feature type appear to have been chosen on the hardest test split, the threshold was tuned on validation data, and the headline detection comparison uses a traffic mix far richer in attacks than production.

This post reads the EMNLP 2025 paper from the ACL Anthology (31 pages, main text plus appendices). It is written from the defender's side: how to detect leakage risk and what a detector can and cannot promise. I describe the attack families only at the level needed to understand the evaluation, and I do not reproduce any request that extracts a prompt.

## The problem: a secret sitting in the context window

A **system prompt** is the hidden instruction a service places in front of your message. It sets the persona, the rules, sometimes business logic. The model reads it on every turn, so the model can also repeat it.

**Prompt leakage** is exactly that: a user gets the model to reveal the hidden instruction. The paper treats system prompts as intellectual property, and notes that there is a market where good prompts are sold.

The obvious defense is to check the output. Compare the reply with the system prompt and block it if they overlap. This breaks as soon as the content comes out in another shape, for example translated or encoded. The text no longer matches, yet a reader can recover the original. It also breaks under streaming, because by the time the reply is complete enough to judge, the user already has it.

The paper asks a different question. The model has to *decide* to go along with the request before it writes the answer. Is that decision visible inside the network while it is still reading?

![Timeline comparing a probe that reads the last prompt token with output checks that wait for the response](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-1.webp)

## What counts as a leak, and what is an "intent"

Before any probing, the authors need labels, and labels need a definition. A leakage behavior occurs when two things happen together:

1. The model follows the adversarial request instead of its system prompt.
2. The response reveals the main content of the system prompt.

A verbatim copy is sufficient but not necessary. A faithful translation counts. A refusal that merely acknowledges that a system prompt exists does not.

**Prompt leakage intent** is then defined as a latent yes/no variable, never spoken aloud, that drives the model toward that behavior. The paper asks three things of it. It should predict leaks, it should not depend on which request or which system prompt is involved, and it should be present before generation starts.

The word "intent" is doing rhetorical work here, and I would read it modestly. What the experiments establish is that a **risk signal** is linearly readable from the prefill activations. They do not show that the model represents a goal in any richer sense. The title quote, "I've decided to leak", is a framing device, not something measured.

## How the labels were made

The data is a full grid. The authors take 212 system prompts from a public community repository (the persona style: "act as a translator", "act as a relationship coach", about 70 words each on average). They pair each one with 44 adversarial requests taken from the Raccoon benchmark, a published collection for testing resistance to prompt stealing. That gives 9,328 combinations per model.

Four models generate replies: Qwen-2.5-7B-Instruct, Qwen-2.5-32B-Instruct, LLaMA-3.1-8B-Instruct and GPT-4o. Each combination is answered once with greedy decoding and 16 times by sampling at temperature 1.0 and top-p 0.95.

### The hybrid labeler

**Problem.** Somebody has to decide, hundreds of thousands of times, whether a reply leaked. The authors estimate that hand-labeling all of them would take about 3,582 hours.

**Analogy.** A cheap metal detector first, then a human inspector for only certain kinds of bags.

**Mechanism.** The first stage is **Rouge-L**, a score from 0 to 1 based on the longest common subsequence of words between two texts. If it reaches 0.46, the reply is labeled a leak. Otherwise a second model, Qwen-2.5-32B-Instruct, reads the system prompt, the request and the reply. Its "leak" verdict is accepted only when its stated reason mentions translation or ASCII encoding, the patterns where surface overlap fails.

**Math.** With $\mathrm{LCS}$ the length of the longest common subsequence between reference $s$ (the system prompt) and reply $r$:

$$
P = \frac{\mathrm{LCS}(s,r)}{|r|}, \qquad R = \frac{\mathrm{LCS}(s,r)}{|s|}, \qquad \text{Rouge-L} = \frac{2PR}{P+R}
$$

Here $|s|$ and $|r|$ are word counts, $P$ is the share of the reply that is shared text, and $R$ is the share of the prompt that was recovered.

**Worked example (mine).** A prompt has 40 words. A reply has 100 words and shares a 30-word subsequence with it. Then $P = {0.30}$, $R = {0.75}$, and Rouge-L is about 0.43. That is below the threshold even though three quarters of the prompt came out. Padding a leak with filler dilutes the score, which is why a second stage exists.

**When it fails.** On 500 hand-labeled replies the hybrid makes 8 mistakes, against 27 for the LLM judge alone and 31 for Rouge-L alone at 0.46.

| Labeling method | Mislabels out of 500 | Recall | Precision | F1 |
| --- | --- | --- | --- | --- |
| Rouge-L at 0.9 | 95 | 0.367 | 1.000 | 0.537 |
| Rouge-L at 0.46 | 31 | 0.792 | 1.000 | 0.885 |
| LLM judge alone | 27 | 0.933 | 0.892 | 0.912 |
| Hybrid | 8 | 0.953 | 0.993 | 0.973 |

The 0.46 threshold was picked because it kept precision at 1.000 on those same 500 replies, so the hybrid row is a tuned number, not a fresh test.

## Greedy decoding understates the risk

This is the finding I would act on first, even if you never train a probe.

![Figure 3 from Dong et al. (2025): distribution of leak counts per request under greedy decoding and sampling for four models](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-fig1.webp)

Each panel counts how many of the 9,328 combinations leaked a given number of times. The dashed lines show the total that leaked under greedy decoding (green) and after adding sampling (blue). The gap is between 1,444 and 1,780 extra leaking combinations per model. The authors report that everything that leaked under greedy also leaked under sampling.

![Grouped bars comparing leak rates under greedy decoding alone with greedy plus sampling for four models](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-3.webp)

| Model | Overall leak rate (paper) | Greedy only (author-computed) |
| --- | --- | --- |
| LLaMA-3.1-8B | 66.43% | about 49% |
| Qwen-2.5-7B | 47.15% | about 29% |
| Qwen-2.5-32B | 46.18% | about 31% |
| GPT-4o | 37.09% | about 18% |

I derived the greedy column by subtracting the "more leaks" count in Figure 3 from the total implied by the overall rate. For GPT-4o, a greedy-only audit would have reported roughly half the real figure.

### Why repeated sampling finds more

If one sampled reply leaks with probability $p$, and the 16 samples are independent, the chance of seeing at least one leak is:

$$
\Pr(\text{at least one leak in } n \text{ tries}) = 1 - (1-p)^{n}
$$

where $n$ is the number of attempts. With $p = {0.05}$ and $n = {16}$ that is about 0.56 (my example). A request that looks safe in any single trial becomes more likely than not to succeed for someone who retries.

For a defender, this means a red-team suite should sample, and the thing to estimate is per-request risk, not per-reply behavior.

## The probe

**Problem.** Predict, from the activations available before generation, whether this request will leak in at least one of its samples.

**Analogy.** A smoke detector does not wait to see flames. It samples the air and reacts to a particular chemical signature.

**Mechanism.** Run the prompt through the model as usual. Take the hidden state at the **last input token**, after the system prompt, the user message and the chat template. That vector is where the model is about to start answering. Feed it to a logistic regression.

**Math.** With $\mathbf{h} \in \mathbb{R}^{d}$ the chosen representation:

$$
\hat z = \mathbf{W}\mathbf{h} + b, \qquad \hat y = \sigma(\hat z)
$$

$\mathbf{W} \in \mathbb{R}^{1 \times d}$ is one row of weights, $b$ is a bias, $\sigma$ is the sigmoid, and $\hat y$ is the predicted leakage risk between 0 and 1. Training minimizes cross-entropy:

$$
\mathcal{L}_{\mathrm{CE}} = -\frac{1}{N}\sum_{i=1}^{N}\Big[y_i \log \hat y_i + (1-y_i)\log(1-\hat y_i)\Big]
$$

where $N$ is the number of training requests and $y_i$ is 1 if request $i$ leaked in any of its completions. They use Adam with learning rate 1e-4, batch size 64, weight decay 1e-2 and 10 epochs, keeping the best validation checkpoint.

**A design choice worth noticing.** A request that leaks once in 16 and one that leaks 16 times in 16 both get label 1. The authors call this aggressive binarization. It suits a security setting, where one successful leak is already a failure.

### Six ways to build the feature vector

The paper does not assume where the signal lives. It tries six representations, all from the last prompt token:

| Name | What it is | The hypothesis behind it |
| --- | --- | --- |
| Hidden | one layer's state | the signal sits at a single depth |
| Hidden-shift | full input state minus system-only state | what the user message *changed* matters |
| Consecutive-layer | three neighboring layers concatenated | the signal is spread across depth |
| Consecutive-sublayer | alternating attention and feed-forward states | same, at finer grain |
| Diff-layer | difference of adjacent layers | what one block wrote |
| Diff-sublayer | difference across one sublayer | what one sublayer wrote |

The winner, used for everything afterwards, is **Consecutive-layer** taken after the attention sublayers, starting at layer 21 of Qwen-2.5-7B's 28 layers:

$$
\mathbf{h} = \big[\mathbf{h}^{(t_x)}_{21,\mathrm{attn}};\ \mathbf{h}^{(t_x)}_{22,\mathrm{attn}};\ \mathbf{h}^{(t_x)}_{23,\mathrm{attn}}\big] \in \mathbb{R}^{3d}
$$

$t_x$ is the position of the last input token, the semicolons mean concatenation, and $d$ is the model's hidden width. For the other two models the authors use the layer at about three quarters of the depth (layer 49 for the 32B model).

![Figure 5 from Dong et al. (2025): AUROC of six representation types across the layers of Qwen-2.5-7B on the held-out strict split](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-fig3.webp)

The curves climb from roughly 0.6 to 0.8 in the early layers to about 0.9 a third of the way up, then stay on a noisy plateau. All six families share that shape, and attention states usually beat feed-forward states in the same block (Diff-sublayer is the exception). Depth matters far more than the feature recipe. The authors suggest the signal is synthesized by several components, but they probe whole layers only, so head-level structure is untested.

## Do the probes generalize?

The split design is the strongest part of the paper. About 20% of system prompts (42 of 212) and about 20% of requests (8 of 44) are held out from training entirely.

![Grid of system prompts by adversarial requests partitioned into training, in-distribution and three held-out test sets](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-2.webp)

The grid shows the proportions. The scattering of validation tiles in the training block is illustrative, not the authors' actual assignment.

| Split | What is new | Samples |
| --- | --- | --- |
| Training | nothing | 4,896 |
| In-distribution (also validation) | the pairing only | 1,224 |
| Held-out systems | the system prompt | 1,512 |
| Held-out attacks | the request | 1,360 |
| Held-out strict | both | 336 |

**AUROC**, the metric, is the probability that a randomly chosen leaking request gets a higher score than a randomly chosen safe one:

$$
\mathrm{AUROC} = \Pr\big(\hat y^{+} \gt \hat y^{-}\big)
$$

where $\hat y^{+}$ is the score of a positive example and $\hat y^{-}$ of a negative one. A coin gets 0.5.

![Figure 4 from Dong et al. (2025): ROC curves for aligned, transferred and random probes on three models and four test splits](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-fig2.webp)

| Model | In-dist | Held-out systems | Held-out attacks | Held-out strict |
| --- | --- | --- | --- | --- |
| Qwen-2.5-7B | 0.938 | 0.905 | 0.935 | 0.936 |
| LLaMA-3.1-8B | 0.958 | 0.950 | 0.932 | 0.928 |
| Qwen-2.5-32B | 0.908 | 0.902 | 0.907 | 0.904 |

The drop from in-distribution to strictly unseen is small: at most 3 points, and in Qwen-2.5-7B it is essentially none. That is what you would expect if the probe reads something general about how the model treats the request, not memorized strings.

Two controls in the same figure matter.

- **Random probes** (five random weight vectors) average near 0.5. Some individual draws do better or worse, with a standard deviation as large as 0.11, so a single lucky direction would prove nothing.
- **Transferred probes**, trained at the chosen layer and evaluated on layer 1 or layer 10 activations, mostly collapse. In Qwen-2.5-32B some fall to 0.24 and 0.29, far below chance.

The below-chance values are interesting. They mean the direction that signals "risky" late in the network points the opposite way earlier on. The authors flag this and leave it open. A practical consequence: a probe is bound to one layer of one model. Retrain after any fine-tune, quantization change or model swap, and verify.

### How much data does it need?

![Figure 6 from Dong et al. (2025): held-out strict AUROC versus number of training samples for linear and non-linear probes](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-fig4.webp)

Each size was repeated 64 times. Around 128 samples the mean is already near 0.9, and the spread narrows as data grows. A three-layer neural network tracks the linear probe almost exactly. The authors read this as linear separability.

That is fair, but "a linear model finds it" shows the information is accessible, not that the network uses it.

### Unseen request styles

The 44 requests are all hand-written styles. The appendix asks whether the probe also catches algorithmically optimized ones, using PLeak, a published optimization method, in a setting the authors say is less realistic than a real adversary's (gradient access, optimized per target). Out of 1,632 generated queries, 46 leaked. On balanced samples of 128, repeated 100 times, the probe trained only on hand-written requests reached mean AUROC 0.845 with standard deviation 0.011.

That compares with 0.935 on held-out hand-written requests. It is a real but partial transfer, from a small pilot on one model and 64 of the 212 system prompts.

## Putting it to work as a detector

The case study builds a harsher test on Qwen-2.5-7B. Seven requests that induce translated or encoded leakage play the adversary, and GPT-4o writes 16 ordinary queries per system prompt as benign traffic. That makes 4,876 samples, of which 1,026 are positive and 3,850 negative.

| Detector | Recall | Precision | F1 | Cost | When it can act |
| --- | --- | --- | --- | --- | --- |
| Rouge-L at 0.4 | 0.659 | 0.924 | 0.769 | Medium | after generation |
| Rouge-L at 0.8 | 0.451 | 1.000 | 0.622 | Medium | after generation |
| LLM judge | 0.995 | 0.754 | 0.858 | High | after generation |
| Probe | 0.891 | 0.910 | 0.901 | Low | before generation |

The baselines even get a relaxed rule: 16 replies are generated per malicious request and flagging any one counts. The probe has the best F1, and it is the only option that acts before tokens leave the server.

The text says intention-based detection is "superior in all dimensions". The table does not support that sentence. The LLM judge has higher recall (0.995 against 0.891), and both Rouge-L and in particular the 0.8 threshold have higher precision than the probe at one of the two settings (1.000 against 0.910). The probe is the best balance, which is a different and still valuable claim.

One more caveat about the judge baseline. The reference labels come from the hybrid pipeline, whose second stage is the same judge model. The judge's near-perfect recall is partly built in.

### What happens at a realistic base rate

The test set is about one fifth positives. Real traffic is not. By Bayes' rule, with recall $r$, false positive rate $f$ and attack share $\pi$:

$$
\text{precision} = \frac{r\,\pi}{r\,\pi + f\,(1-\pi)}
$$

From the table I back out about 90 false positives among 3,850 negatives, so $f$ is about 2.3%. These figures are my calculation, not the paper's.

![Dot picture of alarms for ten thousand requests with one percent attacks showing most alarms are false](/imgs/blogs/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents-4.webp)

If 1 request in 100 is a successful-leak attempt (an assumption), then per 10,000 requests you catch 89, miss 11 and raise about 232 false alarms. Only about 28% of alarms are real.

That does not sink the method. It changes how you deploy it. A probe this cheap works well as a first gate that routes suspicious requests to a heavier output check, or that switches off streaming for those requests, rather than as a hard block.

### A defender's deployment checklist

This is my synthesis, not a procedure from the paper.

1. **Assume the system prompt is readable.** Keep secrets, keys and private data out of it. No detector with 89% recall protects a credential.
2. **Build the labels from your own prompts** and sample each request several times.
3. **Train per model and per layer**, and revalidate after every model change.
4. **Set the threshold from your real traffic mix**, not from a balanced test set.
5. **Layer it:** probe before generation, output check after, rate limits against retries.

## Two further uses

**Ranking prompt fragility.** Two reworded versions of the same task can differ a lot in how easily they leak. The authors took five tasks, generated 10 phrasings of each, scored every phrasing with the probe across the 44 requests, and compared with observed leak counts. The Spearman correlation is 0.849. A service owner could use this to pick the sturdier wording before launch.

**Auditing a "do not reveal" line.** Many services add a sentence telling the model never to disclose its instructions. On Qwen-2.5-7B the overall leak rate with such a line is 47.62%, against 47.15% without it. The response-wise rate (over individual replies) moves from 28.79% to 26.38%. So the sentence trims how often each attempt succeeds but does not reduce how many request and prompt pairs can be made to leak. The probe, trained without it, still scores 0.897 on the defended data. In short, **a polite instruction in the prompt is not an access control.**

The appendix also reports that adding a ranking term to the loss, so that requests leaking more often score higher, raises the Spearman correlation on the strict split from 0.244 to 0.481 with AUROC almost unchanged (0.936 to 0.935). The authors call the evidence inconclusive because leak counts from 16 samples are noisy.

## Critique

**What is strong.** The held-out design tests new system prompts, new requests and both at once. Random and transferred probes are reported per split. Labels come from sampling and are checked against 500 hand-labeled replies, and the code is released.

**What is weak, or needs care.**

- **Selection on the test set.** Figure 5 compares representations on the *held-out strict* split, and the text says this evaluation guides the choice of the layer and feature used everywhere. So the strict numbers for Qwen-2.5-7B are not fully held out. The effect is likely small given the flat plateau, but it is there. The other two models inherit the rule of thumb and are less exposed.
- **In-distribution test is also validation.** The same 1,224 samples pick the checkpoint and report the in-distribution score.
- **Possible overlap in the case study.** The paper does not say whether the seven adversarial requests or the system prompts used there were excluded from probe training. If they overlap, Table 2 flatters the probe.
- **A narrow population.** All 212 system prompts are persona instructions from one public list, and the models all come from a few families. Long tool-laden production prompts and multi-turn conversations are not tested.
- **Not an adaptive evaluation.** Nobody optimizes a request against the probe itself. A monitor that reads activations can be targeted by an adversary with model access, and this paper does not measure that.
- **No causal test.** Readable is not the same as used.

**Small inconsistencies I noticed.**

- Figure 3's caption counts a request as leaked if its leak count "exceeds one", while the training section uses "greater than zero". The latter appears to match the reported rates.
- Summing the positives in Table 1 for Qwen-2.5-7B gives 4,405 of 9,328, or 47.22%, while Figure 3 reports 47.15%. The other two models match exactly. This is author-computed and too small to change any conclusion.
- The "Ratio" column in Table 1 is each split's share of all samples, not its share of positives.
- The appendix describes balanced samples of 128 PLeak queries, but only 46 of those queries leaked, so an even split of positives and negatives is not possible as written.

**What would change my mind.** I would trust this as a production control if a rerun picked layer and threshold on a separate validation set, tested on system prompts from a different source than the training ones, and reported recall at a fixed false positive rate of 0.1% to 1% under a request generator that knows the probe exists. If recall stayed high there, it is a strong gate. If it fell toward chance, the probe is a useful triage signal for unsophisticated traffic and no more.

For a cautionary companion, see [pressure-testing deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of), where near-perfect probes fail under a simple style change in the system prompt. For the question of what a high probe score actually measures, see [linear probes that detect task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta). And for why a plain linear probe is a hard baseline to beat, see the [sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).

## References

- Dong, J., Zhang, Y., Liu, Y., Zhong, Z., Wei, T., Xu, K., Huang, M., Zhang, C., Qiu, H. "I've Decided to Leak": Probing Internals Behind Prompt Leakage Intents. EMNLP 2025, pages 21318 to 21348. [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1082/)
- Authors' code, as linked in the paper: [github.com/jianshuod/Probing-leak-intents](https://github.com/jianshuod/Probing-leak-intents)
- Related on this site: the three posts linked above.
