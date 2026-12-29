---
title: "Personalized Text Generation with Contrastive Activation Steering: One Vector per Writer"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How StyleVector turns a user's writing history into one activation direction, what the gains over retrieval and LoRA really amount to, and which parts of the evidence are thin."
tags: ["paper-reading", "activation-steering", "personalization", "stylevector", "representation-engineering", "large-language-model", "linear-probing", "ai-interpretability", "acl-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Personalized Text Generation with Contrastive Activation Steering"
  authors: "Jinghao Zhang et al."
  venue: "ACL 2025"
  url: "https://aclanthology.org/2025.acl-long.353/"
---

> [!tldr]
> - **Claim.** A user's writing style can be stored as a single direction in an LLM's hidden space. Add it to the activations while generating and the output drifts toward that user's style, with no training and no retrieval.
> - **Trick.** Contrast what the user actually wrote with what a neutral model writes for the same input. The content cancels, and what remains is (mostly) style.
> - **Result.** On LaMP and LongLaMP with LLaMA-2-7B-chat, the method has the highest score in all twelve task and metric cells. The abstract reports an 8% relative improvement and about 1,700 times less storage than per-user LoRA.
> - **Surprise.** The simplest extractor, a mean of differences, is the default and holds up against logistic regression and PCA on most tasks.
> - **Where it is thin.** Gains range from 0.2% to 24% over the best baseline, there are no error bars or human ratings, and the neutral side of every contrast is written by another model, so "style" may partly mean "not written by a chatbot".

I read the ACL Anthology version (Long Papers, pages 7128 to 7141). Every number below comes from it unless I mark it as author-computed, meaning I did the arithmetic myself.

## The problem: style hides inside content

Say you are building a headline assistant. A writer has hundreds of past headlines, and you want the next one to sound like them, with their habits: a colon and a subtitle, a fondness for "Tips for", a number up front.

Formally, the paper defines a history $P_u = \{(x_i, y_i)\}_{i=1}^{|P_u|}$ for user $u$, where each $x_i$ is an input (an article) and each $y_i$ is what the user wrote for it (the headline). Given a new input $x$, the model should produce $\hat y$ that reads like $u$.

Two families of methods dominate, and both treat each history pair as one lump:

- **Retrieval augmentation (RAG).** Fetch the $k$ past examples most similar to $x$ and paste them into the prompt: $\hat y = M(x, R(x, P_u, k))$, where $R$ is a retriever and $M$ the language model.
- **Parameter-efficient fine-tuning (PEFT).** Train a small [LoRA](/blog/machine-learning/model-serving/multi-lora-and-adapter-serving) adapter $\theta_u$ for each user by minimizing cross entropy on their pairs, then generate with $\hat y = M(x; \theta_u)$.

The authors name two problems. First, a history entry mixes *what it is about* with *how it is written*. A semantic retriever picks examples by topic, so it can return five headlines about the same subject and none that show the writer's habits.

Second, cost. RAG must search the history on every request, and PEFT must train, store and load one adapter per person. With millions of users, per-user weights are a serious bill.

## The idea in one picture

StyleVector treats style as a direction. That rests on the linear representation hypothesis from representation engineering: many concepts appear in a transformer's hidden states as directions, and you can push behavior along them by adding a vector. [Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) applies the same move to character traits.

![Figure 1 from Zhang et al. (2025): a general LLM writes neutral responses to the user's past inputs, hidden states of authentic and neutral pairs are contrasted into a style vector, and the vector is added at one layer during generation](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-fig1.webp)

The figure shows three stages. (a) A general model rewrites every past input without knowing anything about the user. (b) The target model reads both versions and their hidden states are compared. (c) The difference is added back during generation.

One small typo to skip over: the bracket in panel (b) lists the positive activation twice, where the second entry should be the negative one.

## Technique 1: a neutral response as the control

**The problem it solves.** If you average the hidden states of a user's headlines, you get a vector full of topic. A parenting writer's average would point toward "parenting", not toward "likes colons".

**Intuition.** A food scientist who wants to know what a secret spice does will cook the dish twice, with and without it, and compare. Here the recipe is the input $x_i$, and the spice is the user's voice.

**Mechanism.** For every history item, a general model $M_g$ answers the same input cold:

$$\hat y_i = M_g(x_i)$$

The model $M_g$ does not have to be the model you steer. The default is GPT-3.5-turbo, while the steered model $M$ is LLaMA-2-7B-chat. Then $M$ reads two strings for each item, and we keep the hidden state of the **last token** at layer $\ell$:

$$a^{\ell}_{p,i} = h_\ell(x_i \oplus y_i), \qquad a^{\ell}_{n,i} = h_\ell(x_i \oplus \hat y_i)$$

Here $h_\ell(r) \in \mathbb{R}^d$ is the layer-$\ell$ hidden state at the last token of string $r$, $d$ is the hidden width, $\oplus$ is string concatenation, $p$ marks the positive (user-written) side and $n$ the negative (neutral) side.

**A micro-example.** Take an article about online safety for teenagers. The user wrote a headline in their usual two-part shape, "Social Media Gone Awry: Tips for Teens to Stay Safe". A generic assistant would more likely write a flat imperative such as "Set boundaries and rules for internet use". Same article, same facts, different habits. The gap between the two hidden states is what we want.

**When it fails.** The subtraction removes content only as far as both sides say the same things. If the neutral model focuses on a different aspect of the article, that topical gap goes into the "style" vector too. The paper's limitations section admits that the disentanglement may not be optimal.

## Technique 2: collapsing many pairs into one vector

Now there are $|P_u|$ pairs of points and we need a single arrow $s^\ell_u$. The paper writes this as $s^\ell_u = f([a^\ell_{p,i}, a^\ell_{n,i}]_i)$ for some extraction function $f$, and tries three.

### Mean difference (the default)

**Intuition.** Each pair is a small arrow from "neutral" to "user". Average the arrows and the random jitter cancels while the shared habit survives.

$$s^\ell_u = \frac{1}{|P_u|}\sum_{i=1}^{|P_u|}\left(a^\ell_{p,i} - a^\ell_{n,i}\right)$$

**A worked example** in two dimensions, with numbers I made up for illustration. Let three user activations be $(4,3)$, $(5,2)$ and $(6,4)$, paired with neutral activations $(2,2)$, $(2,1)$ and $(2,3)$. The differences are $(2,1)$, $(3,1)$ and $(4,1)$, so the style vector is their mean, $(3,1)$.

![Toy two-dimensional example: three user-written points and three paired neutral points, the three differences average to the style vector, which then moves a hidden state](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-1.webp)

The first coordinate varies across pairs while the second is a steady 1. The mean keeps both, which is fine here. In a real model with thousands of coordinates, anything that differs systematically between the two sides gets kept, whether you call it style or not.

### Logistic regression

**Intuition.** Instead of averaging, ask for the plane that best separates user points from neutral points, and take the direction perpendicular to it. With $X_i$ the activation rows and $y_i \in \{+1, -1\}$ the labels:

$$w = \arg\min_w \sum_i \log\left(1 + e^{-y_i X_i w}\right), \qquad s^\ell_u = \frac{w}{\lVert w\rVert_2}$$

Note the label $y_i$ here is a class sign, not the user's text. The paper reuses the letter. Moving along $w$ raises the probe's probability that a point is user-written.

**When it fails.** A classifier wants any feature that separates the classes, including a small but perfectly reliable one that has nothing to do with what you want to control. It can also wobble when a user has few examples.

### Principal component analysis

**Intuition.** Take the difference vectors $\Delta_i = a^\ell_{p,i} - a^\ell_{n,i}$ and find the axis along which they are largest. The paper mirrors the set, using $\{\Delta_i\} \cup \{-\Delta_i\}$, so the cloud is centred at the origin:

$$s^\ell_u = \arg\max_{\lVert v\rVert = 1} \sum_{i=1}^{|P_u|} \left(\Delta_i^{\top} v\right)^2$$

On the toy differences, the sum of outer products is the matrix with rows $(29, 9)$ and $(9, 3)$. Its top eigenvalue is about 31.8 and the unit eigenvector is about $(0.955, 0.298)$, close to the mean-difference direction $(0.949, 0.316)$ (author-computed).

![Toy PCA view: the three differences and their mirror images lie on both sides of the origin, and the principal axis scores the same whichever way the arrow points](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-3.webp)

**When it fails.** This is a detail worth pausing on. The squared projection is identical for $v$ and $-v$, and the paper presents that invariance as a feature. For steering it is a hazard, because one sign pushes toward the user and the other pushes away.

The strength $\alpha$ is chosen per task, but the vectors are per user. A random sign per user therefore cannot be repaired by a single $\alpha$. The text does not say how the sign is fixed. An obvious rule is to flip $v$ so it agrees with the mean difference, but I cannot tell whether the authors did that.

## Technique 3: steering during generation

**Intuition.** Think of a nudge applied to the model's train of thought at one station. It reads the same words, but its internal state is tilted toward "how this person writes" before the later layers choose the next token.

$$h'_\ell(x)_t = h_\ell(x)_t + \alpha\, s^\ell_u$$

Here $t$ is a token position and $\alpha$ is a scalar that sets the strength. Only one layer $\ell$ is modified, and both $\ell$ and $\alpha$ are picked per task on a validation set. Following contrastive activation addition, the vector is added at every generated position after the prompt, $t \ge |x|$.

Continuing the toy example, a hidden state at $(1,1)$ with $\alpha = 0.5$ becomes $(1,1) + 0.5 \cdot (3,1) = (2.5, 1.5)$.

At the next token the model reads the shifted state, predicts, and the same push is applied again. Nothing about the weights changes, so switching users means swapping one vector. This is the same family as [rank-one steering](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), here with one vector per person instead of one per behavior.

**When it fails.** A large $\alpha$ drags activations outside the range the later layers were trained on, and generation degrades. The multiplier plots below show exactly that.

## What it costs

Extracting a vector needs $2|P_u|$ forward passes and no backpropagation. Generating adds $d$ element-wise additions per token, which is negligible next to a transformer layer.

The measured costs are in the paper's Table 3. Here are two tasks, with training or preprocessing time per user, latency per query and storage per user:

| Task | Metric | SFT (LoRA) | RAG | StyleVector |
| --- | --- | --- | --- | --- |
| Abstract generation | Time per user (s) | 131.98 | 0.64 | 27.23 |
| Abstract generation | Latency per query (s) | 22.59 | 18.90 | 15.59 |
| Abstract generation | Storage per user (MB) | 17.00 | 0.35 | 0.01 |
| Review generation | Time per user (s) | 62.45 | 0.44 | 11.65 |
| Review generation | Latency per query (s) | 18.88 | 8.23 | 11.75 |
| Review generation | Storage per user (MB) | 17.00 | 0.10 | 0.01 |

Three readings of this table:

- **Preprocessing** is about one fifth of fine-tuning, but far slower than RAG, which only embeds the history with a small retriever.
- **Latency** beats SFT on all four tasks reported. Against RAG it is mixed: faster on abstract and headline generation, slower on review and scholarly title generation.
- **Storage** is the clean win. The 1,700 times figure is 17.00 MB divided by 0.01 MB.

That last ratio is sensitive to rounding. LLaMA-2-7B has a hidden width of 4,096 (a fact about the model, not from this paper), so one vector is about 16 KB at 32-bit precision, or 8 KB at 16-bit. That gives a ratio somewhere near 1,000 to 2,000 (author-computed). The conclusion survives; the second digit should not be quoted.

Two things are not spelled out. I cannot find whether the preprocessing time includes generating the neutral responses, which means one extra model call per history item. And latencies of 10 seconds or more for a headline of about ten tokens suggest a fixed overhead that the paper does not break down.

## Results

The benchmarks are LongLaMP (abstract, topic and review generation) and LaMP (news headline, scholarly title and tweet paraphrasing). Email tasks are excluded because the data is private. Metrics are ROUGE-L and METEOR, both word-overlap scores against what the user actually wrote. Runs use 8-bit quantization and greedy decoding.

Baselines are the non-personalized LLaMA-2-7B-chat, RAG with BM25 or Contriever (two retrieved documents), and per-user LoRA (rank 8) trained either with supervised loss (SFT) or with DPO, using the neutral responses as the rejected side.

| Task and metric | Base | Best RAG | Best LoRA | StyleVector | Gain over best |
| --- | --- | --- | --- | --- | --- |
| Abstract, ROUGE-L | 0.2056 | 0.2035 | 0.2038 | **0.2060** | 0.2% |
| Topic, ROUGE-L | 0.1299 | 0.1256 | 0.1303 | **0.1361** | 4.5% |
| Review, METEOR | 0.1614 | 0.1663 | 0.1574 | **0.1804** | 8.5% |
| Headline, ROUGE-L | 0.0398 | 0.0403 | 0.0407 | **0.0411** | 1.0% |
| Scholarly title, ROUGE-L | 0.1086 | 0.0919 | 0.1100 | **0.1366** | 24.2% |
| Tweet, METEOR | 0.2588 | 0.2634 | 0.2503 | **0.3042** | 15.5% |

The gain column is author-computed. It differs from the paper's "Improv." column, which matches the gain over the **non-personalized** model, not over the second-best method. For example, the paper shows 17.5% for tweet METEOR, which is the step from 0.2588 to 0.3042.

Across all twelve cells, my average gain over the best baseline is about 7% for ROUGE-L and 6% for METEOR, with a median near 4%. Against the non-personalized model it is about 9% and 8%. The headline "8%" is fair as a mean, but the mean is carried by two tasks.

![Bar chart of the per-task gain of StyleVector over the non-personalized model and over the best baseline, showing large gains on scholarly titles and tweets and almost none on abstracts and headlines](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-2.webp)

Two other observations hold up in the numbers. Neither RAG nor LoRA consistently beats the plain base model, which says a lot about how hard personalization is on these benchmarks. And RAG does relatively better on the two tasks with the shortest histories (review and tweet), while LoRA benefits from longer ones.

The LoRA DPO headline METEOR is printed as 0.7910, roughly ten times its neighbors. It is almost certainly a typo for 0.0791, and I used that value in my averages.

## Which layer, and how hard to push

![Figure 2 from Zhang et al. (2025): METEOR and ROUGE-L against intervention layer for four tasks, with the non-personalized scores as dashed lines](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-fig2.webp)

The layer sweep is noisy but has a shape. Early layers mostly sit at or below the dashed base line, so steering there does nothing or hurts. From around layer 15 onward, scores climb above the base, with the exact best layer depending on the task.

![Figure 3 from Zhang et al. (2025): METEOR and ROUGE-L against the steering multiplier for four tasks, including negative multipliers](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-fig3.webp)

The multiplier sweep is the most persuasive evidence in the paper. At $\alpha = 0$ the curves sit on the base line. Negative values push scores **below** base, which is what you expect if the direction carries something about this user and its opposite carries the reverse.

The best strength varies a lot. Reading off the plot, topic writing peaks at a small positive value, around 0.2 to 0.3, while review generation keeps improving past 1. So $\alpha$ is not a constant you can ship; it needs a validation set per task.

A causal dose-response curve like this is stronger than a single benchmark number. It still cannot tell you *what* the direction encodes, only that moving along it changes overlap with the user's text.

## Is the style really in there? The probing study

The authors train a logistic regression probe at each layer to tell user-written texts from GPT-written ones for the same inputs, and report the area under the ROC curve (AUC). An AUC of 0.5 is a coin flip and 1.0 is perfect separation.

![Figure 4 from Zhang et al. (2025): probing AUC against layer for tweet paraphrasing and scholarly title generation](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-fig4.webp)

All layers score above 0.85. The paper reads this as style being robustly encoded, rising with depth toward later layers.

Look at the axes before accepting that. On tweets, AUC starts near 0.89, **drops** to about 0.85 around layer 9, then climbs to about 0.95. On scholarly titles, the whole curve spans roughly 0.9785 to 0.9796, a range of about one thousandth. The visible "jump" around layer 10 is an artifact of the zoom.

The larger issue is what the labels measure. Separating a human from GPT-3.5 is often easy from surface cues: length, capitalization, punctuation, a polite register. A probe that is already at 0.89 or higher at layer 0 is consistent with that. [Linear probes that track task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta) shows how easily a high probe score can reflect the wrong variable.

The missing control is simple: train the probe to separate **user A from user B**, not a user from a machine. That would isolate what is personal.

## The extractor and position ablation

![Figure 6 from Zhang et al. (2025): average improvement for mean difference, logistic regression and PCA, each at three intervention positions, on four tasks](/imgs/blogs/personalized-text-generation-with-contrastive-activation-steering-fig5.webp)

This appendix figure compares the three extractors, each with the vector added to all input tokens, only the last input token, or each generated token.

- Adding only at the last input token is usually the weakest option.
- Mean difference is clearly ahead on tweets and scholarly titles.
- Logistic regression is well ahead on topic writing (about 14% against about 6%, read off the bars).
- PCA is the weakest of the three on most bars.

The accompanying text says mean difference is "highly superior" and that intervening on more tokens helps more. The bars support the first only on some tasks. The second is shaky too: on scholarly titles, mean difference on all input tokens (above 30%) beats generation-time steering.

There is also a confound. Logistic regression and PCA vectors have unit length, while the mean difference keeps its natural length. The same $\alpha$ therefore means a different push for each. The paper does not say whether $\alpha$ was re-tuned per extractor.

The bar heights also differ from Table 2. Scholarly titles read about 25% for the default setting here, against about 18% when I average the two Table 2 gains. A second appendix figure on the choice of $M_g$ shows about 6.5% for topic writing with GPT-3.5, against 4.4% from Table 2. A validation split would explain it, but the paper does not say.

That second figure does show something useful: GPT-3.5 gives the largest gains, ahead of DeepSeek-Chat and Qwen2.5-72B, with LLaMA-2-7B as its own neutral writer last. So the method still works when the steered model writes its own contrast, only less well.

## The case study

The paper shows one headline writer, user 310. The tokens that best match the vector in the history are ":", "ips", "for", "What" and "Need", pointing to two-part headlines with "Tips for" and "What Parents Need to Know".

For the teenager safety article, the base model writes "Set boundaries and rules for internet use". StyleVector writes "Keeping Your Teen Safe Online: Tips and Strategies for Parents", which matches the colon-plus-tips habit. RAG writes a colon headline too ("Talking to Your Teen About Online Safety: It's Time to Get Real"), so the contrast with retrieval is softer than the text suggests.

A nice side experiment: they rewrite the history to end in exclamation marks, or to drop colons, recompute the vector, and the output follows. That shows the pipeline can carry a clear surface habit. It is shown on one example, with no measured success rate.

## Critique

**What is strong**

- The control is clever and cheap. Pairing each user text with a neutral answer to the same input removes much of the topic for free.
- The dose-response curve, including the drop for negative $\alpha$, is real causal evidence that the direction matters.
- The deployment story is honest in shape: one small vector per user, no per-user training, no retrieval at query time.

**What is weak**

- **No uncertainty.** There are no error bars, significance tests or multiple splits. Gains of 0.2% or 1% on ROUGE-L cannot be told apart from noise with what is reported.
- **Overlap metrics only.** ROUGE-L and METEOR reward sharing words with the reference. A model that learns to be shorter, or to use colons, can score higher without sounding more like the person. No human or style-classifier evaluation is given.
- **A missing control.** There is no vector built from a *different* user's history. If a random other user's vector helps almost as much, the method is learning "write like a human on this platform", not "write like you".
- **Weak baselines in one respect.** RAG uses two documents. A longer profile prompt, or retrieval by style instead of topic, would be a fairer test of the entanglement argument.
- **One base model.** Everything is LLaMA-2-7B-chat in 8-bit, so nothing says how this behaves on larger or newer models.
- **One vector per person.** Word choice, syntax and discourse habits are folded into one direction, and styles that differ by setting (work email against social posts) cannot be separated. The authors list both as limitations and suggest sparse combinations of concept vectors.

**What would change my mind**

I would accept that these vectors encode *individual* style if a swapped-user experiment showed a clear drop: steer user A with user B's vector, on the same inputs, across several seeds or splits, and report the gap with confidence intervals. If own-user and other-user vectors score about the same, the right story is "a generic de-assistant direction", which is still useful but is not personalization.

## What to take away if you build with this

- Use the neutral-rewrite contrast. It is the part most likely to transfer, and it works with any cheap rewrite model, including the one you are steering.
- Start with the mean difference. It needs no fitting and has no sign ambiguity.
- Budget a validation sweep over layer and $\alpha$ for each task.
- Before claiming personalization, run the swapped-user control yourself.
- Think about privacy. A per-user vector is small, but it is still derived from a person's writing and deserves the same handling as their data.

For a related failure mode of stacking several directions, see [whether personality traits interfere under steering](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

## References

- Jinghao Zhang, Yuting Liu, Wenjie Wang, Qiang Liu, Shu Wu, Liang Wang, Tat-Seng Chua. [Personalized Text Generation with Contrastive Activation Steering](https://aclanthology.org/2025.acl-long.353/). ACL 2025, Long Papers, pages 7128 to 7141.
- [Persona vectors: monitoring and controlling character traits](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
- [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search)
- [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta)
