---
title: "Harnessing the Latent Space: From Steering Vectors to Model Calibrators for Control and Trust"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "One researcher's arc from optimized steering vectors to activation-based confidence estimators, with the math, the headline numbers, and the places where the evidence is thinner than the summary."
tags: ["paper-reading", "ai-interpretability", "steering-vectors", "activation-steering", "calibration", "confidence-estimation", "logit-lens", "tool-calling", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Harnessing the Latent Space: From Steering Vectors to Model Calibrators for Control and Trust"
  authors: "Nishant Subramani"
  venue: "The Big Picture v2 workshop, ACL 2026"
  url: "https://aclanthology.org/2026.bigpicture-main.10/"
---

> [!tldr]
> - **The claim.** A language model's internal activations are a handle for two jobs: *control* (make it say something) and *trust* (guess whether what it said is right).
> - **Control.** One optimized vector, added inside a frozen model, can reproduce a chosen sentence. Differences of such vectors can flip sentiment.
> - **Trust.** A small classifier reading internal signals makes better act-or-abstain decisions than the model's own probabilities.
> - **Most useful idea.** A confidence score can be well calibrated and still useless for decisions.
> - **Where it is thin.** This is a retrospective over four earlier papers. Several summary sentences are stronger than the tables beside them.

## 1. What kind of paper this is

Nishant Subramani's paper, in the ACL 2026 workshop *The Big Picture v2: Crafting a Research Narrative*, stitches four of his own projects into one story. The thread is the **latent space**: the vectors a model computes between reading your tokens and emitting its own.

| Thread | Question | Original work | Model family |
|---|---|---|---|
| Exact steering, LSTMs | Can one vector force a chosen sentence? | Subramani, Bowman, Cho (NeurIPS 2019) | 2-layer LSTM |
| Exact and concept steering, transformers | Is it easier in a transformer, and can it steer concepts? | Subramani, Suresh, Peters (ACL Findings 2022) | GPT-2 117M |
| MICE | Can internals say when a tool call is right? | Subramani et al. (NAACL 2025) | Three Llama Instruct models |
| ACUTE | Can raw activations do it, across tasks? | Subramani et al. (ICML 2026) | Six LLMs |

Every number below comes from the workshop paper (the ACL Anthology PDF, 12 pages). It summarizes the four originals and defers many details to them. Where I compute something myself, or reconstruct a formula the paper omits, I say so.

## 2. Exact steering: can one vector say a whole sentence?

### The problem

In 2018, LSTM language models were weak generators, but their hidden states looked like useful representations. The open question was whether a language model trained only to predict the next word could serve as a **general-purpose decoder**. Hand it a vector, get back a specific sentence.

That needs three parts: a continuous sentence representation, an encoder that maps task inputs into it, and a way for the frozen model to turn it back into text. The work tests whether the first and third exist at all.

Think of a music box with a fixed drum. You cannot move the pins, but you can tilt the box. Is there a tilt that makes it play exactly your melody?

### The mechanism

The **steering vector** is a constant bias $z_{\text{steer}}$ added to the recurrent state. For the LSTM, it is added to the previous hidden and cell state at *every* time step:

$$
h_t = f_\theta\left(h_{t-1} + z_{\text{steer}},\ x_t\right)
$$

Here $h_t \in \mathbb{R}^d$ is the hidden state, $x_t$ is the current token, $f_\theta$ is the frozen recurrent update, and $d$ is the model width. Because the vector is re-added at every step, its information does not fade the way a one-off nudge to the initial state would.

Finding the vector is an optimization problem, which the paper calls **forward estimation**. In my notation:

$$
z^\star = \arg\max_{z} \sum_{t=1}^{T} \log p_\theta\left(x_t \mid x_{<t},\ z\right)
$$

Only $z$ is trainable. The reverse direction, **backward estimation**, injects $z^\star$ and runs beam search (width 5) from a start token until an end token or 100 tokens. Recovery is scored by exact token match, BLEU and longest common prefix.

![Steering vector injection into an LSTM language model (left) and a transformer (right), from Figure 2 of the paper](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-fig1.webp)

*Figure 2 of the paper (Subramani, 2026). Left: a $d'$-dimensional vector feeds the LSTM state at every step. Right: the places in a transformer stack where the vector can be added.*

For a five-token target, start at $z = 0$, take the gradient of the target's log-probability with respect to $z$, and repeat until decoding returns your five tokens. No weight has changed.

### What the experiments show

The models are 2-layer LSTMs of width 256, 512 and 1024, trained on 50 million Gigaword sentences with a 20,234-token subword vocabulary. Test sentences come from a held-out Gigaword set (100 sentences) and the IWSLT16 translation data (50 sentences). A third set is **random**: tokens drawn uniformly from the vocabulary.

![BLEU recovery against sentence length for several steering vector sizes, from Figure 3 of the paper](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-fig2.webp)

*Figure 3 of the paper. Recovery (BLEU) against sentence length for medium and large models on IWSLT, and for the large model on random tokens. Each line is a steering-vector dimension $d'$.*

The paper's summary is that the large model reaches token-level exact match of at least 0.99, that bigger and better trained models recover more, and that longer sentences are harder. Lower-entropy text (IWSLT) is easier than random tokens. Random sequences are still recovered nearly perfectly up to about 28 tokens.

The figure adds a condition the prose leaves out. The vector size $d'$ can be larger than the model width, projected down without extra parameters, and it matters enormously.

Reading the large-model IWSLT panel by eye, a vector of the model's own size ($d' = 1024$) scores near 78 BLEU at length 25, near 28 at length 36, and near zero past 50. The near-perfect lines at long lengths are mostly the ones with $d'$ of 4096 and above. So "we can find a steering vector for every sequence" means "with a large enough vector".

### The sanity check, and when it fails

Is the optimizer just compressing the sentence into a big vector? Recovery is much worse on random tokens than on real text of comparable length, so the model's knowledge of language is doing part of the work. A large enough vector still stores a fair amount of random text, so capacity matters too.

The practical failure was speed: nonlinear conjugate gradient was slow and hard to run on GPUs at the time.

## 3. Moving to transformers: where do you inject?

The 2022 follow-up asks the same question of GPT-2 117M, with two changes. The vector is added at a **single layer** and, in the main setting, at the **first time step only**. Forward estimation uses Adam with a learning rate of 1.0, and decoding is greedy.

The paper also gives the term a strict definition. A vector is a steering vector for sequence $x$ under model $M$ only if $M$ generates $x$ *exactly* under greedy decoding with the vector injected. A footnote adds that the word is now used more loosely, for vectors that push toward a concept.

The data is 256 sequences from movies, books, news and Wikipedia, stratified by length. The experiment varies *where* and *when* to inject.

![BLEU-4 recovery for steering vectors injected at different transformer locations and time steps](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-2.webp)

*Redrawn from Table 1 of the paper: sentence recovery (BLEU-4) by injection location, at all time steps versus the first step only.*

Three things stand out.

- **The middle of the stack works.** One injection at one step in layer 6 or 7 recovers almost every sequence.
- **The ends fail.** At the embedding, BLEU-4 is 33.99. Just before the output head it is 6.72, even with the vector applied at every step.
- **More is not better.** Spreading a first-step vector across all layers gives 91.72, worse than a single layer.

My reading of the ends: at the head, a constant vector is the same vocabulary-wide logit bias at every position, so it has very little power to order words. At the embedding, the whole network has to carry and use a perturbation made at the very bottom. The paper reports the numbers and does not test either explanation.

Two qualifications. The definition demands exact generation while the table reports BLEU-4, so a score of 99.25 means some sequences were not exactly reproduced. The paper also says it adds the vector after the feed-forward layer, while the table shows self-attention injection working at least as well.

As representations, the vectors interpolate fairly smoothly between sentences, and middle-layer cosine distances beat mean-pooled hidden states on the STS similarity benchmark. No STS numbers appear here, so you cannot check that from this text.

## 4. Concept steering: turning a sentence into a dial

### The problem and the idea

Exact steering gives you one vector per sentence. What you usually want is one direction for a property, such as positive sentiment, that works on sentences you never optimized.

The method is **DiffMean**. Extract steering vectors for positive Yelp sentences and for negative ones, average each group, and subtract:

$$
z_{\text{steer}} = \lambda \left( \bar{z}_{\text{pos}} - \bar{z}_{\text{neg}} \right)
$$

$\bar{z}_{\text{pos}}$ and $\bar{z}_{\text{neg}}$ are the group means, and the scalar $\lambda$ is the **steering strength**. To push toward positive, add the vector at the same layer and step the originals came from. To push toward negative, swap the order.

Geometrically, this is the line between the centres of two point clouds. Averaging tends to cancel the topic and wording that differ sentence by sentence.

![Two clouds of sentiment steering vectors, the difference of their means, and decoded outputs at rising strength](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-1.webp)

*Redrawn explanation of DiffMean. Point positions are illustrative. The decoded sentences come from Table 2 of the paper.*

### What the examples show

| Input | $\lambda$ = 0.5 | $\lambda$ = 1.0 | $\lambda$ = 1.5 | $\lambda$ = 2.0 |
|---|---|---|---|---|
| "the taste is excellent!" pushed negative | unchanged | unchanged | "the taste is bitter and bitter taste is bitter taste is bitter" | "the taste is unpleasant." |
| "the desserts were very bland." pushed positive | unchanged | unchanged | "the desserts were very tasty." | "the desserts were very tasty." |

The behaviour is a **threshold**, not a smooth dial. Nothing changes until $\lambda = 1.5$. In the first example, 1.5 produces a repetition loop and 2.0 produces the clean flip, so "more strength, more damage" does not even hold monotonically.

The paper says one direction "can flip sentiment reliably" and supports it here with two examples. There is no success rate, no fluency score and no baseline in this text. The claim that this was the first demonstration of inference-time concept steering is the author's own, and I did not audit it against prior work.

Which hidden states you average also matters, a question our post on [where steering signals come from](/blog/paper-reading/ai-interpretability/where-steering-signals-come-from-activation-source-selection-in-activation-steer) takes up.

## 5. Trust: why calibration is not enough

The second half changes the question. We are no longer pushing the model. We want to know whether to believe it.

A **confidence estimator** outputs the probability that another model's answer is correct. The free one is the model's own probability: the product of token probabilities over the answer tokens. It is widely known to be badly calibrated.

**Calibrated** means that among answers scored 0.8, about 80% are right. The usual measure is expected calibration error. Sort predictions into bins $B_1, \dots, B_M$ by confidence, then:

$$
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|
$$

$N$ is the number of examples, $\text{acc}(B_m)$ is the fraction correct in a bin, and $\text{conf}(B_m)$ is the mean confidence in it.

Now the trap. Let 40% of answers be correct, and let an estimator say 0.4 for *everything*. It has one bin with accuracy 0.4 and confidence 0.4, so its error is zero. An oracle that says 1 for right answers and 0 for wrong ones also scores zero.

### The decision underneath

An agent does not need a number for its own sake. It needs to decide whether to run the tool call. Suppose a correct execution earns ${1}$, a wrong one earns $f_p \le 0$, and abstaining earns ${0}$. Executing with confidence $p$ is worth it when:

$$
p \cdot 1 + (1 - p) \cdot f_p > 0 \quad\Longleftrightarrow\quad p > \tau = \frac{f_p}{f_p - 1}
$$

This derivation is mine. It matches the horizontal axis of the paper's utility plot, labelled "Risk Level: fp/(fp-1)". A wrong call that costs as much as a right one earns ($f_p = -1$) gives $\tau = 0.5$. Three times as much gives 0.75, and nine times gives 0.9.

The **expected tool-calling utility** (ETCU) is the paper's answer to ECE's blind spots. The workshop paper defers its formal definition to the MICE paper, so here is my reconstruction from the description, with $p_i$ the confidence and $y_i \in \{0, 1\}$ the correctness of example $i$:

$$
\text{ETCU}(\tau) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\left[p_i > \tau\right] \left( y_i + (1 - y_i)\, f_p \right)
$$

![Two confidence lines: all scores collapsed on the base rate versus spread scores, with a decision threshold](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-3.webp)

*Illustrative numbers of my own, not from the paper. Only the spread estimator ever acts at a strict threshold.*

Work it through for ten calls, four correct, with $f_p = -3$, so $\tau = 0.75$. The collapsed estimator scores all ten at 0.4, never clears the bar, and earns ${0}$. A spread estimator that puts three correct calls above 0.75 and nothing wrong there earns ${3}/10 = 0.3$. The ceiling is the oracle's 0.4.

This is the paper's best idea, and it travels far beyond tool calling. Our recommender-systems note on [calibration you can trust](/blog/machine-learning/recommendation-systems/calibration-and-the-prediction-you-can-trust) covers calibration from the ranking side.

## 6. MICE: asking the layers whether they agree

### The intuition

The hypothesis is that an answer the model builds up gradually through its layers deserves more trust than one that appears suddenly at the end. Think of two students: one whose working converges on the answer line by line, one who writes something unrelated until the last line.

### The mechanism

MICE (model-internal confidence estimators) uses the **logit lens**: take the hidden state at an intermediate layer $\ell$, push it through the final output map, and see what the model would have said if it stopped there.

For each layer this yields a candidate generation $y^{(\ell)}$. Each candidate is compared with the final output $y^{(\text{final})}$ using BERTscore, a text-similarity score computed by a separate encoder (DeBERTa-xlarge-mnli):

$$
s_\ell = \text{BERTscore}\left(y^{(\ell)},\ y^{(\text{final})}\right), \qquad \hat{p} = g\left(s_1, \dots, s_L,\ c_{\text{raw}}\right)
$$

$L$ is the number of layers, $c_{\text{raw}}$ is the model's joint token probability, and $g$ is a classifier (random forest or logistic regression) trained to predict whether the output is correct. Its predicted probability $\hat{p}$ is the new confidence.

![System diagrams for MICE (left) and ACUTE (right), from Figure 4 of the paper](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-fig3.webp)

*Figure 4 of the paper. Left: MICE decodes each layer and compares it with the final answer. Right: ACUTE reads activations directly. Both end in the same test, $p > \tau$.*

Take the query in the figure, "what is 5 days from january 2024?" If many layers already decode to nearly the same date-tool call, the similarity features are high. If only the last two do, most are low.

### Setup and results

The data is STE, a synthetic tool-calling set covering 50 APIs, split into 4,250 demonstrations and 1,500 train, 750 validation and 750 test examples. Three Llama models are 8-shot prompted and decoded greedily. A call counts as correct only if it matches the ground truth exactly.

The baselines include raw confidences and two standard post-hoc recalibrators: histogram regression (HRE) and Nadaraya-Watson kernel regression (NWKR).

![Expected tool-calling utility against risk level for three Llama models, from Figure 5 of the paper](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-fig4.webp)

*Figure 5 of the paper. Utility against risk level $\tau$. Higher is better, zero is what always abstaining earns, and the dotted line is the oracle.*

Raw confidences fall far below zero at high risk, because they approve bad calls. The recalibrators mostly hug the abstain line, and MICE with a random forest stays positive furthest to the right.

Judging by eye, the oracle sits near 0.42, 0.32 and 0.31, while the best MICE curve at high risk is only a few hundredths above zero. It is occasionally useful where the others are never useful.

The paper says HRE and NWKR "remain conservative, always abstaining for all inputs" at medium and high risk. The plots are a little more mixed: several orange curves are still off zero between 0.5 and 0.75, and one HRE curve goes visibly negative.

On 50-fold leave-one-API-out testing, MICE is described as performing *comparably* to the post-hoc baselines on calibration error and utility, with a wider spread of scores. That is a tie on unseen tools, not a win.

The stated limitations are an expensive auxiliary BERTscore model, one model family on one task, and an ETCU that always pays zero for abstaining.

## 7. ACUTE: skip the decoder, read the activations

### What changes

ACUTE (activation-based confidence, utility, and trust estimation) removes the BERTscore detour. Take the activations, pass them through a **featurizer** $\phi$, and train a classifier on the result:

$$
\hat{p} = g\left(\phi\left(H^{(1)}, \dots, H^{(L)}\right)\right)
$$

$H^{(\ell)}$ is the activation at layer $\ell$. The variants differ only in $\phi$: activations from an early, middle or late layer, a cosine-similarity feature, or PCA over all layers down to 10 or 20 components. Figure 4 also draws the raw token confidence flowing into the featurizer, which the prose does not mention.

PCA is the easiest to picture: project the very long all-layer vector onto its 20 highest-variance directions, giving the classifier a short input that is much harder to memorize.

### A fairer scoreboard: EURO

ETCU forced abstention to be worth zero. But correctly *not* running a bad call has value. The new metric, **expected utility renormalized by the oracle** (EURO), has one free parameter $u_{ca}$, the normalized net utility of correctly abstaining.

It is bounded so that an oracle scores 1 and an anti-oracle scores 0. A natural form with those properties is:

$$
\text{EURO}(u_{ca}) = \frac{U(\text{estimator}) - U(\text{anti})}{U(\text{oracle}) - U(\text{anti})}
$$

Here $U$ is expected utility at that setting, and "anti" is the anti-oracle, wrong on every decision. This is a sketch consistent with the description, not the official definition, which lives in the appendix of the ACUTE paper. Sweeping the setting traces a curve, and its area is **AUC-EURO**.

Note the change of floor. Under ETCU an always-abstain policy scores zero. Under EURO the zero point is the anti-oracle, so a value like 0.77 cannot be read as "77% of the way from useless to perfect".

### Setup

Six LLMs (the workshop paper does not list them, though one figure uses gemma-3-12b-it) run three tasks: MMLU multiple choice, APIGen tool calling and SCITLDR scientific summarization. Results are averaged across models. The scores are smooth ECE (smECE, lower is better) and AUC-EURO (higher is better).

## 8. What the headline table says

![Results table for MMLU, APIGen and SCITLDR across nine estimators, from Table 3 of the paper](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-fig5.webp)

*Table 3 of the paper. MMLU is averaged over 57 subtasks, APIGen uses a test subset and SCITLDR the dev set.*

Here are the "all risk" AUC-EURO columns, with my own differences in the last row.

| Estimator | MMLU | APIGen | SCITLDR |
|---|---|---|---|
| Raw confidence | 0.72 | 0.53 | 0.66 |
| Best post-hoc baseline | 0.79 | 0.78 | 0.77 |
| Best ACUTE variant | 0.83 | 0.88 | 0.78 |
| ACUTE minus baseline (author-computed) | 0.04 | 0.10 | 0.01 |

The honest summary is **large on tool calling, modest on multiple choice, negligible on summarization**. On SCITLDR at high risk, every estimator including raw confidence scores 0.92.

Calibration error tells a second story. ACUTE ties NWKR at 0.07 on MMLU and at 0.08 on SCITLDR. On APIGen, HRE and NWKR reach 0.02 while ACUTE variants range from 0.03 to 0.07. So ACUTE trades a little calibration for utility there.

The takeaway paragraph says late-layer activations and 20-component PCA "performed best across all tasks". The table disagrees in places. PCA-20 scores 0.81 on MMLU against 0.83 for late activations. Late activations score 0.77 on SCITLDR, below the early and middle layers at 0.78.

The safer reading is that middle layers, late layers and PCA are within about 0.02 of one another. No variance or confidence intervals are reported, so gaps of 0.01 should not rank anything.

![Reliability diagrams for gemma-3-12b-it on APIGen and SCITLDR, from Figure 6 of the paper](/imgs/blogs/harnessing-the-latent-space-from-steering-vectors-to-model-calibrators-for-contr-fig6.webp)

*Figure 6 of the paper. Reliability diagrams for gemma-3-12b-it: APIGen (top) and SCITLDR (bottom). Darker bars hold more examples.*

This figure is the clearest picture of the thesis. In the top row, NWKR and HRE pile their mass near 0.5, while the ACUTE panels spread examples across the whole range and follow the diagonal. On APIGen, AUC-EURO rises from 0.766 (HRE) to 0.875 (ACUTE PCA-20), even though HRE has the lower binned error (0.019 against 0.061).

The bottom row is the counterweight. On SCITLDR, the four recalibrated estimators score between 0.755 and 0.760, so ACUTE gains almost nothing.

## 9. What I would take from it

### Claims versus evidence

| Claim in the paper | Support shown here | My confidence |
|---|---|---|
| One vector can reproduce a sentence in a frozen model | Figure 3, Table 1 | High, given enough capacity or a middle layer |
| A mean-difference direction flips sentiment reliably | Two examples | Low from this text alone |
| Calibration error alone hides useless estimators | Argument plus Figures 5 and 6 | High |
| Internals beat post-hoc recalibration | Figure 5, Table 3 | Medium, task dependent |

A missing comparison matters most to me. The post-hoc baselines take one input, the raw confidence. MICE and ACUTE get many features and a trained classifier. Gains could come from the internals or from the richer classifier.

A classifier on non-internal features of similar richness, such as output length, per-token probability statistics or agreement across samples, would separate the two.

The trust results also need labelled data for each model and task. That is cheap for exact-match tool calls and expensive for open-ended work.

**What would change my mind.** I would rate the trust claim as strong if ACUTE kept a margin like its APIGen 0.10 over a feature-rich black-box baseline, with intervals, on held-out tasks as well as held-out examples. I would drop it to "a convenient feature source" if that baseline closed the gap.

### When to reach for these ideas

- **Gating agent actions.** Turn your cost of a wrong action into a threshold $\tau$, then evaluate estimators by utility at that threshold, not by ECE alone.
- **A quick internal signal.** A linear or forest probe on middle-to-late activations is a sensible first baseline if you host the model. Internals can also be used at training time, as in [CASAL's abstention steering](/blog/paper-reading/ai-interpretability/hallucination-reduction-with-casal-contrastive-activation-steering-for).
- **Concept steering.** Start with DiffMean, sweep the strength, and check fluency at each setting.
- **Skip it** if you only have API access, or if your task has no cheap way to label correctness.

## References

- Nishant Subramani. [Harnessing the Latent Space: From Steering Vectors to Model Calibrators for Control and Trust](https://aclanthology.org/2026.bigpicture-main.10/). Proceedings of The Big Picture v2, ACL 2026, pages 119 to 130.
- Nishant Subramani, Samuel Bowman, Kyunghyun Cho. *Can unconditional language models recover arbitrary sentences?* NeurIPS 2019.
- Nishant Subramani, Nivedita Suresh, Matthew Peters. *Extracting latent steering vectors from pretrained language models.* ACL Findings 2022.
- Nishant Subramani et al. *MICE for CATs: Model-internal confidence estimation for calibrating agents with tools.* NAACL 2025.
- Nishant Subramani et al. *The ACUTE protocol: Operationalizing language model activations for better calibration, utility, and trust.* ICML 2026.
