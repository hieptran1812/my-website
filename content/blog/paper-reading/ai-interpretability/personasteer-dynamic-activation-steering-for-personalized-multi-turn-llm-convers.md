---
title: "PersonaSteer: A Side Network That Writes a New Steering Vector Every Turn"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How PersonaSteer turns each user message into a fresh activation steering vector, carries it across turns, and what its ablations, layer sweep and turn-by-turn curves do and do not show."
tags: ["paper-reading", "personasteer", "activation-steering", "personalization", "interpretability", "multi-turn-dialogue", "large-language-model", "contrastive-learning", "residual-stream", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-fig2.webp"
excerpt: "A frozen chat model, a small trainable network beside it, and one vector added to one layer. The vector changes every turn and remembers the last one."
paper:
  title: "PersonaSteer: Multi-Turn Personalized Conversation in LLMs via Dynamic Activation Steering"
  authors: "Sijian Ren, Qingbin Zeng, Bingqiao Gu, Fengli Xu, Yong Li"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1270/"
---

> [!tldr]
> **Claim.** A small side network can personalize a frozen chat model by adding one vector to one layer. The vector is recomputed from each user message and from the previous turn's vector, so it can track a user across a conversation.
>
> **Headline numbers.** On the ALOE benchmark (a 1 to 5 score given by GPT-4o), PersonaSteer reaches 3.18 on Qwen2.5-7B and 2.95 on Qwen2.5-3B. Earlier steering baselines sit at about 2.0, the same as the untouched model.
>
> **What the paper supports well.** A learned, per-turn steering vector does far better than the fixed personality directions tested here, at lower training cost than reinforcement learning.
>
> **Where to be careful.** The injection layer looks sharply tuned, the untouched base model also improves by 0.21 points from turn 1 to turn 10, and nothing tests whether the vector is actually specific to the user.

Ask a chat assistant for music advice and it will answer politely, at length, in the voice of a help desk. Tell it over several messages that you are terse, that you only like 1990s rock, and that you hate being flattered, and it may remember for two turns before sliding back. That slide is the problem this paper attacks.

The usual fixes each cost something. You can put the user's history into the prompt, which grows without limit and gets noisy. You can finetune the model, which is expensive and freezes whatever you learned. PersonaSteer, by Ren, Zeng, Gu, Xu and Li of Tsinghua University and Zhongguancun Academy, takes a third route: leave the model alone and nudge its activations while it generates.

![Figure 1 from Ren et al. (2026): four ways to personalize, from prompt engineering and post-training to static steering and the proposed dynamic steering loop](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-fig1.webp)

Panels (a) to (c) in the figure are the alternatives. Panel (d) is the proposal: a small network reads the current query, emits a vector, feeds that vector back to itself, and adds it into a frozen model. The rest of this post takes panel (d) apart.

One note on sourcing. This analysis uses the ACL Anthology version of the paper, including its appendices. Numbers I computed myself are marked as author-computed.

## 1. The background idea: steering the residual stream

**The problem.** A transformer's behavior is stored in billions of weights. Changing behavior by changing weights needs gradients on a large model, which is slow and permanent.

**The analogy.** Think of a mixing desk. You do not re-record the band to make the vocals warmer. You leave the recording alone and add a little of something on one channel.

**The mechanism.** Between layers, a transformer passes along a running vector per token called the residual stream. Each layer reads it and adds to it. Activation steering adds one extra vector to that stream at a chosen layer, and every later layer sees the shifted state.

**The math.** PersonaSteer writes the intervention as

$$
\hat z^{(l)} = z^{(l)} + v_t
$$

where $z^{(l)}$ is the original hidden activation at layer $l$, $v_t$ is the steering vector for turn $t$, $d_{model}$ is the width both live in, and $\hat z^{(l)}$ is what the remaining layers receive.

**A tiny example.** Suppose the state at some token is $(2, -1, 0.5)$ and the steering vector is $(0, 0.4, 0.2)$. The next layer sees $(2, -0.6, 0.7)$. Nothing else changes.

**When it fails.** Push too hard and you leave the region of activations the later layers were trained on, and fluency suffers. The paper's own strength sweep shows this, and we will get to it.

The usual way to find such a vector is to collect contrasting examples and take a difference of averages, which is the approach behind [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models). That gives a fixed direction per trait, such as extraversion. PersonaSteer argues that a fixed set of trait directions is too coarse for a real person, and that the direction should be produced fresh, by a learned function, at each turn.

## 2. The side network: from a sentence to a vector

![Figure 2 from Ren et al. (2026): the frozen backbone on top, the steering persona engine below, and the two training losses on the right](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-fig2.webp)

The top strip of the figure is the frozen language model. The orange box is the only thing that gets trained. It takes two inputs, the current user message and the previous steering vector, and produces one output, the new steering vector.

**The problem.** Text has to become a vector in the backbone's activation space, and that space is large and unrelated to ordinary sentence embeddings.

**The analogy.** An interpreter does not translate word for word. They listen, grasp the point, and restate it in the listener's language.

**The mechanism.** A frozen sentence encoder, `bge-base-en-v1.5`, turns the user message $u_t$ into an embedding $e_t$. A linear layer with normalization shrinks it into a working space of width $d_s$. The network mixes it with a memory of the previous turn, passes the mix through two residual MLP blocks and a two-layer head, and projects out to width $d_{model}$.

**The math.** The first projection is

$$
x_t = \mathrm{LN}(W_p e_t + b_p) \in \mathbb{R}^{d_s}
$$

where $W_p$ and $b_p$ are learned, and LN is layer normalization. The appendix sets $d_s$ to a quarter of the backbone width and the hidden width $d_h$ of the MLPs to half of it.

The main text also writes $v_t = P(e_t)$, with no history at all. The paper says this is only an illustration of the projection, and the full version in Appendix B is the one to trust.

### How big is "lightweight"?

The paper says the trainable parameter count is "orders of magnitude smaller" than the backbone's but never prints it. We can reconstruct it. Taking hidden widths of 3,584 for Qwen2.5-7B and 2,048 for Qwen2.5-3B from the public model configurations, and 768 for the encoder, the layers in Appendix B add up to about 18.4 million parameters on the 7B model and 6.2 million on the 3B model (author-computed). That is roughly 0.2% of either backbone, so the claim holds.

Note what the side network never sees. Its inputs are the user's messages and its own previous output. It does not read the assistant's replies, and it is not handed the user profile. Everything it knows about the person has to come from what the person typed.

## 3. The memory: a gate and a feedback loop

This is the part the authors call Recursive State Internalization, and it is what makes the method "dynamic".

**The problem.** A vector computed from the current message alone forgets everything. A terse "ok sure" would produce a vector with no trace of the music tastes revealed five turns earlier.

**The analogy.** A good waiter does not reread your whole history each visit. They keep a short mental note, and each new order revises it.

**The mechanism.** Take the previous steering vector, compress it into a state $h_{t-1}$, then let a learned gate decide, coordinate by coordinate, how much of the new message and how much of the old state to keep.

**The math.** Three equations do the work:

$$
h_{t-1} = \mathrm{SiLU}(\mathrm{LN}(W_h v_{t-1} + b_h))
$$

$$
g_t = \sigma(W_g [x_t ; h_{t-1}] + b_g), \qquad \tilde h_t = g_t \odot x_t + (1 - g_t) \odot h_{t-1}
$$

Here $v_{t-1}$ is last turn's steering vector, $W_h$ and $W_g$ are learned matrices with biases $b_h$ and $b_g$, SiLU is a smooth activation function, $\sigma$ is the logistic sigmoid so every gate value lies between zero and one, the semicolon means concatenation, and $\odot$ means element by element multiplication. At the first turn $v_0$ is zero, so the state is zero too.

![A worked gate example with illustrative numbers: each column of the fused result is a blend of new message features and carried state, weighted by the gate](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-1.webp)

**A tiny example.** With the illustrative numbers in the figure, the first coordinate has a gate of 0.8, so it takes mostly the new message: $0.8 \cdot 1.0 + 0.2 \cdot 0.2 = 0.84$. The second has a gate of 0.2, so it mostly holds the old state: $0.2 \cdot 0.0 + 0.8 \cdot 0.8 = 0.64$. One network can therefore overwrite a topic while preserving a tone.

**When it fails.** The memory is a single vector of width $d_s$, rewritten every turn. There is no store of facts and no way to look anything up. The authors say as much in their limitations: this is not a persistent long-term memory, and drift may still build up in much longer conversations. The evaluation stops at 10 turns.

### Why they cut the gradient

Training a loop usually means backpropagating through every turn. PersonaSteer instead detaches the previous vector before feeding it back:

$$
v_t = \phi(u_t, \mathrm{detach}(h_{t-1}))
$$

where $\phi$ is the whole side network and detach means "use the value, ignore its history when computing gradients".

This has a clear cost and a clear benefit. The network cannot learn that something it wrote at turn 2 caused a bad reply at turn 9. In exchange, training on the 3B model takes 69 minutes instead of 117 for 10-turn dialogues, a saving of about 40%. The appendix also reports that full backpropagation through time scored *worse*, 2.88 against 2.95, which the authors read as noisy gradients accumulating across turns.

## 4. The training loss: match the reply, separate the people

**The problem.** A loss that only rewards good replies might teach the side network one useful vector, something like "talk casually", and apply it to everyone.

**The analogy.** A librarian shelving books wants two copies of the same series side by side and unrelated books far apart, not merely every book somewhere on a shelf.

**The mechanism.** The first term is ordinary supervised finetuning: generate the target reply through the steered model. The second is a supervised contrastive loss that pulls vectors from the same persona together and pushes different personas apart.

**The math.** The reply term is the negative log-likelihood

$$
L_{SFT} = -\sum_{t=1}^{T} \log P(y_t \mid y_{\lt t}, u, \hat z^{(l)})
$$

where $y_t$ is the $t$-th target token, $y_{\lt t}$ the tokens before it, and $u$ the input. The contrastive term is

$$
L_{SCL} = \sum_{i \in I} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{e^{\mathrm{sim}(v_i, v_p)/\tau}}{\sum_{a \neq i} e^{\mathrm{sim}(v_i, v_a)/\tau}}
$$

where $I$ indexes the steering vectors in a batch, $P(i)$ is the set of other samples with the same persona label as sample $i$, sim is cosine similarity and $\tau$ a temperature. The total is $L_{SFT} + \alpha L_{SCL}$ with $\alpha$ set to 0.2.

**A tiny example.** Take three vectors with two from the same user. If the same-user cosine is 0.9, the other is 0.1 and $\tau$ is 0.5, the fraction is $e^{1.8} / (e^{1.8} + e^{0.2})$, about 0.83, so the loss for that anchor is about 0.18. If both cosines were 0.5, the fraction would be 0.5 and the loss about 0.69 (author-computed). The gradient pushes toward the first case.

**When it fails.** Training uses batch size 4, one epoch, AdamW at a learning rate of ${10^{-4}}$, on a single A100. A contrastive loss needs at least two samples of the same persona in a batch, or the set $P(i)$ is empty. The paper does not say how batches are built to guarantee that, or how persona labels are assigned across turns. Without that detail the loss is hard to reproduce.

## 5. How the method is scored

Before the results, it pays to know what the two columns mean, because one of them is unusual.

The test is ALOE, a benchmark for alignment through interaction. GPT-4o plays a user who reveals a profile gradually over 10 rounds. The method under test replies. A second GPT-4o call scores each reply from 1 to 5. **Align.Score** is the mean of that score over all turns and sessions. The in-domain split uses unseen profiles with personality traits, and "Extended ALOE" uses PersonaChat profiles without them.

The judge rubric matters. Its critical rule says that a reply that sounds like an AI assistant, a customer service agent or an encyclopedia **must not score above 2**. Keep that in mind.

The second metric is the normalized improvement rate, N-IR. Take the 10 per-turn mean scores, rescale each method's curve so its own minimum is 0 and maximum is 1, and fit a line:

$$
\widetilde{AL}(t) = \frac{AL(t) - \min_k AL(k)}{\max_k AL(k) - \min_k AL(k)}, \qquad (b^{\star}, a^{\star}) = \arg\min_{b,a} \sum_{t=1}^{K} \left(b t + a - \widetilde{AL}(t)\right)^2
$$

N-IR is the slope $b^{\star}$, with $K$ equal to 10. The rescaling throws away size. A method that climbs steadily from 2.00 to 2.09 and one that climbs steadily from 2.0 to 4.7 both get an N-IR of one ninth, about 0.111 (author-computed). Read N-IR as the shape of a curve, never as how much a method improved.

## 6. Results

![Table 1 from Ren et al. (2026): Align.Score, N-IR and training compute on both backbones for every baseline](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-fig4.webp)

The table above is the main result. Here are the rows that carry the argument:

| Method (ALOE, in-domain) | 7B score | 3B score | Training compute, 7B |
| --- | --- | --- | --- |
| Base instruct model | 2.02 | 1.97 | none |
| CHAMELEON (static steering) | 2.07 | 2.00 | none |
| PAS (static steering) | 2.05 | 2.01 | none |
| Few-shot prompt ("CoT") | 3.00 | 2.59 | none |
| AIPI supervised finetuning | 3.16 | 2.78 | 5.57 |
| RLPA (reinforcement learning) | 3.08 | 2.59 | 27.5 |
| **PersonaSteer** | **3.18** | **2.95** | **3.69** |

Compute is in units of ${10^{17}}$ FLOPs. Three readings follow.

**Against static steering the gap is large.** The abstract's 46.8% is 2.95 against PAS's 2.01 on the 3B model. But PAS and CHAMELEON score about the same as doing nothing, so this is better read as "these baselines did not work on this task" than as a fine comparison between two working steering methods.

**Against cheap prompting the gap is smaller.** The headline 13.9% over agentic workflows is the 3B comparison with the few-shot prompt, 2.95 against 2.59. On the 7B model the same comparison is 3.18 against 3.00, about 6% (author-computed). The few-shot prompt needs no training at all.

**Against training methods it is close to a tie on 7B.** The appendix gives three-run standard deviations and confidence intervals. The 7B difference from supervised finetuning is 0.02 with a 95% interval of -0.012 to +0.052, which includes zero. On Extended ALOE it ties RLPA at 3.02. On the 3B model the lead is clearer: 0.17 over finetuning, and 0.07 over preference optimization (DPO), the closest competitor there.

The compute advantage is real but uneven. PersonaSteer uses about 7.5 times less than RLPA and about 1.5 times less than plain finetuning. The paper also compares against large reasoning models and reports 3.26 for Qwen3-235B, 0.08 above the steered 7B model, at many more output tokens per turn.

### Turn by turn

![Figure 3 from Ren et al. (2026): per-turn judge scores over 10 turns for eight methods on Qwen2.5-7B, each with a quadratic trend](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-fig3.webp)

Each panel prints its turn 1 score, turn 10 score and difference. Plotted together they tell a more careful story than the text does.

![Turn 1 versus turn 10 judge scores per method, showing that the untouched base model rises nearly as much as PersonaSteer](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-4.webp)

PersonaSteer rises from 3.04 to 3.28, a gain of 0.24. The untouched base model rises from 1.85 to 2.06, a gain of 0.21. CHAMELEON gains 0.19 and PAS gains 0.36. Neither the base model nor PAS has any learned memory, yet both improve.

The base model does see the dialogue history, so more context is one explanation. Another sits in the simulator prompt: the simulated user starts distant and terse and is told to warm up as the conversation goes on, revealing more of the profile. Later replies may simply be easier to score well. That is my reading, not the paper's. Either way, the upward slope on its own is weak evidence that the feedback loop accumulates anything.

Two sentences in the text also disagree with the figure. The text says the retrieval (RAG) baseline "suffers rapid decay", but its panel moves from 2.77 to 2.73. It says optimization-based methods have "lower starting scores", but supervised finetuning starts at 3.07, above PersonaSteer's 3.04.

The better evidence for the loop is the ablation, so let us look there.

## 7. Ablations: what the two ideas buy

Removing either component hurts, by a lot more than the run-to-run noise.

| Variant (ALOE) | 7B score | 3B score | 7B Extended | 3B Extended |
| --- | --- | --- | --- | --- |
| Full method | 3.18 | 2.95 | 3.02 | 2.74 |
| No contrastive loss | 2.83 | 2.77 | 2.64 | 2.67 |
| No feedback loop | 2.72 | 2.60 | 2.58 | 2.48 |

Cutting the feedback loop costs 0.46 on the 7B model in-domain, and it is the larger loss in every column. That is the strongest support for the paper's central idea: a vector built with memory of the last one scores higher than a vector built from the current message alone.

A further appendix table helps isolate what kind of memory matters. Replacing the recurrent state with a text summary of past turns, written by the backbone, gives 2.90 on the 3B model against 2.95. That is a small gap. Much of the value seems to be in having *some* history, with the latent loop a modest improvement over a summary. Swapping the sentence encoder for RoBERTa or SBERT barely moves the score (2.94 and 2.95).

The contrastive result is harder to interpret. The loss lifts the score, but the paper shows no plot of the vectors, no measure of how far personas separate, and no probe. "Contrastive learning structures the latent steering space" is a plausible explanation that was not directly measured.

## 8. The two sweeps, and why the first one worries me

The method has two knobs that were swept: which layer receives the vector, and how strongly it is applied.

![Alignment score against injection layer for both backbones, with a sharp peak at layer 21 on the 7B model and layer 27 on the 3B model](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-2.webp)

On the 7B model the scores at layers 3, 7, 10, 14 and 17 sit between 2.75 and 2.83. Layer 21 jumps to 3.18. Layer 24 drops to 2.39. The reported headline depends on that one layer.

The paper says layers were chosen "based on our experimental validation" and does not mention a separate development split. If the sweep was run on the same data as Table 1, then the headline is a best-of-seven pick. The second-best 7B layer scores 2.83, below the few-shot prompt (3.00), RLPA (3.08) and finetuning (3.16) (author-computed comparison). On the 3B model the picture is friendlier: the second-best layer scores 2.81, still ahead of finetuning's 2.78 by a hair.

A smooth hill would be reassuring. A spike between two much lower neighbours calls for a finer sweep and a held-out split. There are also small bookkeeping slips here: the main text gives the 3B layer as 27, matching the sweep table, while the appendix prose says 28. The 7B backbone is described as having 27 layers in one place and 28 in another.

![Alignment score against steering strength, where strength zero matches the base model and strength one is best](/imgs/blogs/personasteer-dynamic-activation-steering-for-personalized-multi-turn-llm-convers-3.webp)

The strength sweep is cleaner. At strength 0 the scores are 2.02 and 1.97, identical to the base model, a good sanity check. They peak at 1.0, the strength the network was trained at, and fall on both sides of it. At 2.5 the 7B model is down to 2.22, the over-steering failure from section 1.

## 9. Critique

**What holds up.** Training a function that emits steering vectors, instead of picking directions by hand, is a sensible design, and it keeps the backbone untouched. The ablations are consistent across two model sizes and two splits. Publishing the layer sweep at all is to the authors' credit, since it is what lets a reader spot the sensitivity.

**What is not shown: that the vector is personal.** The base model scores about 2 and the judge caps assistant-sounding replies at 2. So part of the jump to 3 may come from learning a casual register, which any user would reward. The test is simple and missing: feed user A's steering vector into user B's conversation, or replace it with the average vector over all users. If the score barely drops, the method has learned a style rather than a person.

**What the baselines leave open.** A side network with a learned residual vector is close kin to a small adapter. The appendix compares one state-conditioned adapter (HRM, 2.83 on 7B), but not a LoRA with the same parameter budget of a few million. The finetuning baseline is described with its own batch and learning settings, so the comparison is not budget-matched.

**The judge.** GPT-4o plays the user and grades the replies. The authors checked it against 10 student raters on 20 dialogues and report a Spearman correlation of 0.928. That supports the judge's ranking on a small sample, not its freedom from style preferences.

**What would change my mind.** I would treat this as strong evidence for per-turn, user-specific steering if three things held: the layer is chosen on a development split and layers on either side of it score close to it; swapping vectors between users clearly lowers the score; and a parameter-matched adapter still trails on the 7B model.

## 10. When to use this, and when not to

| Situation | Fit |
| --- | --- |
| You serve one frozen model to many users and want a per-user nudge | Good: one small vector per conversation to store |
| You need to recall specific facts ("my flight is on Tuesday") | Poor: use retrieval or a memory store, since the state is one vector |
| Conversations run to hundreds of turns | Unknown: only 10 turns were tested |
| You already finetune a 7B model and can afford it | Little gain expected from these numbers |
| You run a 3B model and need more alignment cheaply | Worth a try: the clearest lead is here |

The broader lesson for steering is that "the direction" need not be a fixed object you discover. It can be the output of a function you train. That buys flexibility and costs interpretability: nobody can tell you what $v_t$ means for a given user, and the paper does not try. If you want directions you can name and inspect, [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) remain the better tool. For related work on building vectors from user profiles, see [from profiles to steering vectors](/blog/paper-reading/ai-interpretability/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr), and for choosing where to inject, [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation). The geometric limits of stacking personality directions are covered in [Do Personality Traits Interfere?](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

## References

- Sijian Ren, Qingbin Zeng, Bingqiao Gu, Fengli Xu, Yong Li. [PersonaSteer: Multi-Turn Personalized Conversation in LLMs via Dynamic Activation Steering](https://aclanthology.org/2026.findings-emnlp.1270/). Findings of the Association for Computational Linguistics: EMNLP 2026, pages 26856 to 26876.
- Code, as linked in the paper: [tsinghua-fib-lab/PersonaSteer](https://github.com/tsinghua-fib-lab/PersonaSteer).
