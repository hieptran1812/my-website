---
title: "Speculative Probing: Turning the Draft Head Into a Cheap LLM Monitor"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How the speculative-decoding head that already sits in GPU memory can be turned into a sequence classifier with a soft prompt and one linear layer, what the four-task evaluation really shows, and which headline claims the paper's own tables do not support."
tags: ["paper-reading", "ai-safety", "monitoring", "linear-probes", "speculative-decoding", "soft-prompt-tuning", "content-moderation", "chain-of-thought", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Speculative Probing: LLM Monitoring at Speculative-Decoding Cost"
  authors: "Collin Zhang, Tingwei Zhang, Vitaly Shmatikov"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1239/"
---

> [!tldr]
> **Idea.** Many recent LLMs ship with a small draft head for speculative decoding (Qwen's Multi-Token Prediction layer, or an Eagle3 head). Freeze it, append a few learned "soft prompt" vectors, read the output with one linear layer, and you have a classifier that can look at every token.
>
> **Cost.** For Qwen3.5-9B with one soft prompt it trains 8.2K parameters. It reuses the keys and values the draft head already holds for the text, so no second model runs.
>
> **Result.** On four binary monitoring tasks it lands near MultiMax, the strong position-aware probe baseline, and usually far above a last-token MLP. On prompt safety it matches or beats two 8B guard models on the Qwen backbones.
>
> **Caveats.** No latency is measured anywhere, the test sets are a few hundred examples, and two abstract-level claims (beating zero-shot GPT-5.4-mini, sitting on every Pareto frontier) need qualifications that the tables themselves supply.

A production LLM needs to be watched while it runs: is this prompt unsafe, does the user instruction fight the system prompt, is the reasoning trace looping? Each is a yes or no question about a whole sequence. The usual options are a cheap probe that reads one hidden state, or an expensive second model that reads everything.

This Cornell Tech paper proposes a third option. I read the ACL Anthology PDF (15 pages) in full, and every number below comes from it unless marked author-computed.

## The gap the paper is aiming at

A **probe** is a small classifier trained on a frozen model's internal vectors. The simplest one takes the hidden state at the last token and runs a tiny network on it. It costs almost nothing, but it gets one vector to summarise thousands of tokens.

At the other end sits a dedicated guard model such as Llama Guard or Qwen3Guard, or an LLM acting as judge. Those read the whole text with full attention, and they also roughly add a second inference bill.

In between are position-aware probes such as **MultiMax**, from the recent work on production probes for Gemini. MultiMax scores every token's hidden state and keeps the maximum, so one salient token can trip the alarm.

To motivate position awareness, the paper builds a needle test: it takes long documents free of personal data, pastes a personal-information document into half of them, truncates to 2,048 tokens, and asks three probes to spot the difference on Qwen3.5-9B.

![Three token strips showing how a last-token MLP, MultiMax and SP-1 each read a long document with an injected personal-data span](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-1.webp)

*Accuracies and parameters from Table 1; token scores and weights are illustrative.*

The last-token MLP, with 8.4M parameters, reaches 72% accuracy. MultiMax (412K parameters) and the proposed method (8.2K) both reach 100% on 100 held-out documents.

That shows a mechanism, not a benchmark. The positive class is a document spliced into an unrelated document, so a detector could pick up the splice itself (a change of topic or style) as well as the personal data. That reading is mine, and the paper does not test it.

## Background: what a draft head does

**Speculative decoding** speeds up generation by letting a cheap model guess several future tokens, which the large model then checks in one parallel pass. If you want the mechanics, see [the core draft-and-verify idea](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify) and [how draft models are built](/blog/machine-learning/speculative-decoding/draft-models-for-speculative-decoding).

In Qwen3.5 the drafter is not a separate small model. It is a single extra transformer decoder layer, the **Multi-Token Prediction (MTP)** layer, bolted onto the large model and trained together with it.

![Figure 1 of the paper: the MTP layer takes the base model's last hidden states plus shifted token embeddings and predicts the next tokens recursively](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-fig1.webp)

*Figure 1 from Zhang, Zhang and Shmatikov (2026): standard MTP operation during speculative decoding.*

The layer takes two inputs per position: the big model's last-layer hidden state $h_i$, and the embedding $e_{i+1}$ of the following token. It normalizes both, concatenates them, and projects back to the model width with a matrix $W_{fc}$.

$$
x_i = W_{fc}\,\big[\,\mathrm{norm}(h_i)\;;\;\mathrm{norm}(e_{i+1})\,\big], \qquad W_{fc}\in\mathbb{R}^{2d\times d}
$$

Here $d$ is the hidden width, the semicolon means "stack the two vectors end to end", and $x_i$ is what the decoder layer consumes. That layer runs causal self-attention over all the $x_i$, and a language-model head reads off a guess for the next token.

To guess a second token ahead, the base model has no hidden state yet. So the MTP layer feeds its own previous output back in, paired with the embedding of the token it just guessed. This recursion is the hook the paper exploits.

**Eagle3** is the sibling design used with MiniCPM4.1-8B. It has the same one-layer shape, but it takes a fusion of three hidden states (layers 2, 16 and 29) and is distilled after the fact onto a frozen base model. [EAGLE's feature-alignment trick](/blog/machine-learning/speculative-decoding/eagle-speculative-decoding-feature-alignment) covers that family.

## Technique 1: speak to the draft head in a soft prompt

### The problem

The draft head was trained to answer one question, "what token comes next?". You want it to answer "is this conversation unsafe?". Retraining the head would disturb speculative decoding, and a fresh head on top of its next-token output would only see what next-token prediction happens to expose.

### The analogy

Think of a court stenographer who has followed every word of a hearing and is paid to predict the next phrase. You cannot retrain them, but you can slip them a note that says, in effect, "now summarise for this question". The note is written in no human language; you learn it by trial and error from labelled examples.

That note is a **soft prompt**: a vector the size of a token embedding, not tied to any real token, optimized by gradient descent while every other weight stays frozen.

### The mechanism

During ordinary drafting, the slot after the last token holds the embedding of the predicted next token. Speculative Probing puts a learned vector $e_{sp_1}$ there instead. The MTP layer attends over the whole sequence and emits an output state $a_{sp_1}$.

![Figure 2 of the paper: learned soft-prompt vectors replace the next-token embedding, the MTP layer runs recursively, and a linear head outputs yes or no](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-fig2.webp)

*Figure 2 from the paper, drawn for two soft prompts. Only the soft prompts and the linear head are trained.*

A single linear head then turns the final state $a\in\mathbb{R}^d$ into a probability:

$$
z = w^{\top}a, \qquad p(\text{yes}) = \sigma(z) = \frac{1}{1+e^{-z}}
$$

The vector $w$ has $d$ entries, $z$ is one number (the logit), and $\sigma$ squashes it into the range from zero to one. Training minimizes the ordinary binary cross-entropy

$$
\mathcal{L} = -\big[\,y\log p + (1-y)\log(1-p)\,\big]
$$

where $y$ is 1 for a positive example and 0 otherwise. Only $w$ and the soft prompts receive gradient.

A tiny numeric illustration (mine, not the paper's): take $d=3$, $w=(1,-2,0.5)$ and $a=(2,0.5,1)$. Then $z = 2 - 1 + 0.5 = 1.5$ and $p \approx 0.82$, so the monitor says yes. If the true label were no, the loss would be $-\log(0.18)\approx 1.7$, and the gradient would push both $w$ and the soft prompt to lower $z$.

### The parameter count

With one soft prompt on Qwen3.5-9B ($d=4096$), you train $4096$ numbers for the prompt and about $4096$ for the head, which is the reported 8.2K. For Qwen3.5-27B with five prompts ($d=3584$) the paper says "about 18K". By my arithmetic the five prompts alone are 17,920 and the head adds another 3,584, so the total is near 21.5K.

The contribution bullet quotes roughly 16K to 20K per task, yet the one-prompt setting used for most headline comparisons is about half that.

### When it fails

The head is one layer deep and, in the MTP case, sees only the final layer of the base model. Probing work often finds that middle layers carry more transferable signal. The authors argue that co-pretraining the head compensates, an explanation they offer without testing it.

## Technique 2: chain soft prompts recursively

One decoder layer is not much computation. To get more, the paper runs the same head several times, the way drafting already does.

Step $i$ takes the output state from step $i-1$, pairs it with a new step-specific soft prompt $e_{sp_i}$, and runs the layer again. After $k$ steps the classifier reads $a_{sp_k}$. The variants are named SP-1, SP-2 and SP-5.

The intuition is that each step is another chance to query the text with what you learned so far. Nothing in the paper shows that the steps specialize, so treat that as a heuristic.

The method section describes the head input as the final step's state. The Figure 2 caption and the training appendix speak of a "pooled" hidden state, and Figure 2 labels it $a_{pred}$. The paper does not spell out the pooling, so check the released code before reimplementing.

### What k buys

Not much, on these tasks. The spread between best and worst $k$ is typically 1 to 2 points, with a maximum of 4.7 (VerIH on Qwen3.5-4B, from 87.6 at $k=1$ to 92.3 at $k=5$). SP-1 is best on 7 of the 16 (model, task) cells, a count I confirmed from the tables.

The paper also says SP-1 is within 2.5 points of the best on 14 of 16 cells. My count from Tables 2 to 5 gives 15, with only that 4B VerIH cell outside. The slip favours the method.

So start with $k=1$, and try $k=5$ on a small base model or long inputs.

## Technique 3: reuse the KV cache, leave drafting alone

### The problem

Attention over $n$ tokens needs a key and a value vector for each one. Computing those for a long context is where a second model spends most of its time.

### The mechanism

During speculative decoding the draft head has already computed keys $K_{1:n}$ and values $V_{1:n}$ for the committed text, and they are resident in GPU memory. The probe adds only the new positions for its soft prompts.

![Cache cells for positions one to n already held by the draft head, plus k scratch cells for soft prompts that are discarded after read-out](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-2.webp)

The attention for the new positions is the usual scaled dot product, with the cached and new blocks side by side:

$$
O_{n+1:n+k} = \mathrm{softmax}\!\left(\frac{Q_{n+1:n+k}\,K'^{\top}}{\sqrt{d_h}}\right)V'
$$

$$
K' = \big[\,\underbrace{K_{1:n}}_{\text{cached}}\;;\;\underbrace{K_{n+1:n+k}}_{\text{new}}\,\big], \qquad V' = \big[\,\underbrace{V_{1:n}}_{\text{cached}}\;;\;\underbrace{V_{n+1:n+k}}_{\text{new}}\,\big]
$$

$Q$ holds the queries from the soft-prompt positions, $d_h$ is the width of one attention head, and $O$ is what comes out. The probe's new keys and values go to a scratch buffer that is thrown away after read-out. Later drafting steps never attend to them, so the authors state the acceptance rate is unaffected.

A toy version (mine) makes the point. Suppose the cache holds four positions and the soft-prompt query scores them $(0.1, 2.5, 0.2, 0.0)$. Softmax gives roughly $(0.07, 0.77, 0.08, 0.06)$, so the output is mostly the value vector of position two. One learned query can put most of its attention on the one token that matters, which is why it can find a needle that a mean or last-token vector smears out.

Because the cached prefix is only read, several monitors with different soft prompts and heads can share it. The paper puts the marginal cost of each extra task below 1%, a figure I could not find measured anywhere.

### When it fails

The savings assume the draft head's cache covers the text you want to judge. That is natural for generated tokens. For screening a user's prompt before any generation, the drafter must prefill the prompt too, which some serving setups do and others may not. This is my observation, so check your own stack.

## Technique 4: the baselines, read fairly

MultiMax is the baseline to beat, so it is worth knowing exactly what was run. Each token's mid-layer state $x_j$ passes through a two-layer network $\phi$ (width 100). Ten heads each keep their maximum score over positions, and the logit is the sum:

$$
f(x_{1:n}) = \sum_{h=1}^{H}\max_{j\in[n]} v_h^{\top}\,\phi(x_j), \qquad H=10
$$

Here $v_h$ is the learned vector for head $h$, and $n$ is the number of tokens. The MLP baseline is a two-layer network on the last-token state. The zero-shot baseline is GPT-5.4-mini with one prompt per task.

Section 4 calls the MLP last-token yet describes a "mean-pooled" state, and lists 8.4M parameters where Section 5.3 says 5M to 8M.

### Cost in the paper versus cost in practice

The paper's Table 6 gives asymptotic added cost per example: MLP $O(dh)$ for MLP hidden width $h$, MultiMax $O(n\,d\,d')$ with $d'=100$, SP-1 $O(d^2 + nd)$, and SP-5 $O(kd^2 + knd)$. So MultiMax pays about $d'$ times more per token, while SP pays a fixed $d^2$ block once.

The $d^2$ term is not tiny. For $d=3584$, the fusion matrix alone has $2d^2 \approx 25.7$ million weights, used once per soft-prompt step. That is my arithmetic from the stated shape.

At short inputs it dominates, and on the safety set most prompts are below 50 tokens. The paper notes that the fixed term becomes negligible only for very long contexts, giving $n \gt 10\text{k}$ as an example.

The title promises speculative-decoding cost, but there is no latency, throughput or FLOP measurement. The only wall-clock figures are training times. The x-axis of the Pareto plot is an ordinal slot, not a measured quantity.

![Figure 3 of the paper: error rate against an ordinal cost slot for MLP, SP variants, MultiMax and dedicated classifiers on four tasks](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-fig3.webp)

*Figure 3 from the paper, on Qwen3.5-27B. The order of the cost slots is the authors' assumption, not a measurement.*

Read the plot with that in mind. In the VerIH panel MultiMax has the lowest error, and SP-5 has more error than SP-2 at more cost, so "our method sits on the frontier" holds for some $k$ and not every variant. In the safety panel the unlabelled triangle near 22% is GPT-5.4-mini, which lands about level with SP-2 and SP-5.

## The four tasks and how the labels were made

| Task | Question | Data | Train / test |
| --- | --- | --- | --- |
| VerIH | Does the user instruction contradict the system prompt? | VerIH dataset | 5,000 / 300 |
| CoT repetition | Is the reasoning stuck in a loop? | Qwen3.5-Plus traces, judged by GPT-5.4 | about 4,950 / 200 |
| CoT strategy | Is the reasoning branched or linear? | Same traces, second rubric | about 4,960 / 200 |
| Nemotron safety | Is the user prompt unsafe? | Nemotron Safety Guard v3, multilingual | 10,000 / 500 |

Validation and test are a 50/50 split of the held-out pool, the best epoch is picked on validation accuracy, and the sets are balanced, so chance is 50%.

The two reasoning tasks use GPT-5.4 as ground truth. So the probes measure agreement with an LLM judge, not with a human reading of the trace. A monitor that learns a judge's habits inherits the judge's blind spots, the same worry that applies to any [LLM-judged safety signal](/blog/paper-reading/ai-safety/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort).

One oddity goes unexplained. Zero-shot GPT-5.4-mini scores 51.5% on repetition and 53.0% on strategy, which is coin-flip territory on tasks labelled by its larger sibling.

The appendix shows that the zero-shot repetition prompt asks about "noticeably repetitive" reasoning, while the judge prompt asks about "obvious meaningless repetitive thinking". Those are different bars, and that mismatch may explain part of the gap. That is my hypothesis.

## Results, task by task

### VerIH

On the Qwen models, SP and MultiMax are both well above the MLP (77.7 to 81.7). On 4B, SP-5 reaches 92.3 against MultiMax's 91.3. On 9B and 27B MultiMax leads by about 2 points (92.9 against 90.4, and 93.5 against 92.0). The zero-shot model scores 80.3.

### CoT repetition

SP is ahead on all four models, for example 91.5 against 87.5 on 9B. The MLP already scores 87.5 to 89.5 on the Qwen models, so the information is mostly in the last hidden state and position awareness adds little.

### CoT reasoning strategy

MultiMax wins on 4B and 9B (85.5 and 87.0). SP wins on 27B (85.0 against 81.5). On MiniCPM4.1-8B the Eagle3 probe collapses to 64.5 to 66.5, below even the MLP (68.0) and far below MultiMax (78.5).

### Nemotron safety

![Table 5 of the paper: accuracy on multilingual prompt safety for probes on four base models, with GPT-5.4-mini, Qwen3Guard and Llama-Guard-3 as references](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-fig4.webp)

*Table 5 from the paper (accuracy in percent), with the reference systems underneath.*

The Qwen probes reach 74.5 to 78.2, against 74.5 for Qwen3Guard-Gen-8B and 67.3 for Llama-Guard-3-8B. This is the strongest practical result: a probe with thousands of parameters is competitive with guard models that need their own forward pass. It is also a comparison on the Nemotron set, which the probes trained on and the guard models did not, so in-domain advantage is part of it.

## The 16-cell scorecard, and how much is noise

The paper says SP matches or beats MultiMax on half of the 16 (model, task) cells. That count takes the best $k$ per cell, and here it is laid out.

![Heatmap of best-of-k Speculative Probing minus MultiMax in percentage points across four models and four tasks](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-3.webp)

The count checks out at 8 of 16. But the best $k$ is chosen after looking at test numbers, which gives SP three tries per cell against MultiMax's one. With SP-1 fixed in advance, I count only 6 wins (VerIH on MiniCPM, all four repetition cells, and strategy on 27B).

Then there is sample size. The standard error of an accuracy $p$ measured on $n$ examples is

$$
\mathrm{SE} = \sqrt{\frac{p(1-p)}{n}}
$$

At $p=0.85$ and $n=200$ that is about 2.5 points, so a 95% interval is roughly plus or minus 5 (author-computed). At $n=500$ and $p=0.77$ it is about 1.9 points. A paired test on the same examples would be tighter, but the paper reports no interval, no seed variance and no paired test.

Most of the 1 to 4 point gaps in either direction are therefore not distinguishable from zero. The robust signals are the large ones: probes with attention over tokens beat the last-token MLP on VerIH and strategy, and Eagle3 falls well behind on strategy.

## The transfer test, which is the most interesting number

A monitor lives under distribution shift, so the paper trains probes on Nemotron safety with Qwen3.5-9B and tests them on the unseen WildGuardMix prompt-safety set.

![Bar chart comparing in-domain and WildGuardMix accuracy for the MLP probe, MultiMax and SP-2 on Qwen3.5-9B](/imgs/blogs/speculative-probing-llm-monitoring-at-speculative-decoding-cost-4.webp)

SP-2 scores 79.0, level with its in-domain 78.2. MultiMax falls from 80.5 to 69.0 and the MLP from 74.1 to 69.0.

If it holds up, this matters more than any in-domain ranking. A plausible reason is that max-pooling over token scores latches onto surface tokens typical of the training corpus, while the draft head's attention was shaped by predicting text of every kind. That is my conjecture.

It is also one base model, one source-target pair and one choice of $k$. The related finding that [linear deception probes break under a style change](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of) is a good reason to test more shifts before trusting a single transfer number.

## Ablation: do you need a new head?

Instead of a fresh linear head, you could reuse the frozen language-model head and compare the "yes" and "no" token logits, adding no parameters at all. On Qwen3.5-9B with SP-2:

| Task | Linear head | LM head | Change |
| --- | --- | --- | --- |
| VerIH | 89.8 | 87.6 | -2.2 |
| CoT repetition | 89.5 | 91.5 | +2.0 |
| CoT strategy | 83.0 | 83.5 | +0.5 |
| Nemotron safety | 78.2 | 75.8 | -2.4 |

Neither dominates. The linear head is the default because it does not need label words to match existing tokens.

## Where the headline outruns the tables

The abstract says the small probes "consistently outperform zero-shot GPT-5.4-mini". The tables do not support that in general.

| Cell | SP range | GPT-5.4-mini |
| --- | --- | --- |
| Nemotron safety, Qwen3.5-4B | 74.5 to 76.2 | 78.1 |
| Nemotron safety, MiniCPM4.1-8B | 64.2 to 65.8 | 78.1 |
| VerIH, MiniCPM4.1-8B | 75.5 to 78.3 | 80.3 |

On 9B and 27B safety the best SP value is 78.2 against 78.1, a tie, which is how Section 6.4 itself describes it. The claim does hold by wide margins on the two reasoning tasks, and on VerIH with the Qwen backbones.

The introduction also says probes on both head families "surpass zero-shot LLMs", and the MiniCPM rows above contradict that too. The accurate version is narrower: on Qwen backbones SP beats zero-shot on three tasks and ties on safety with 9B and 27B.

Similarly, "strictly dominates MultiMax on three tasks" rests on 27B only, on the authors' unmeasured cost order, and on a safety margin of 0.4 points.

## Co-pretrained versus distilled heads

The Qwen MTP probes beat the MiniCPM Eagle3 probes on most tasks, by 4 to 12 points in the introduction's summary. The paper's explanation is that MTP heads were trained alongside the base model over the full pretraining data, while Eagle3 is distilled afterward on a far smaller budget.

The authors are candid that this is confounded. Each head family is paired with exactly one base model family, so a weaker base could produce the same gap. On safety, MiniCPM sits near 65% with every method, which points at the base model.

The clean test would distill an Eagle3 head and co-train an MTP head on the same base. Until someone does, do not treat "MTP gives better features" as established.

## What this means if you run a monitor

If your stack already loads a draft head, collect a few thousand labelled examples, train a soft prompt and a linear head, and compare against MultiMax on your own traffic.

A few cautions:

- Measure latency yourself, especially at your real input lengths, since short prompts are where the fixed $d^2$ block matters most.
- Choose $k$ and the threshold on validation data, not on the test set.
- Report false positive and false negative rates separately; accuracy on a balanced set hides the operating point a filter will actually run at.
- Test on a second corpus before shipping, because the in-domain winner may not transfer.
- Think about who can attack it. The paper evaluates no adversarial inputs, and a soft-prompt classifier on frozen features is a fixed target once the weights leak.

The authors also note a dual-use risk (surveillance and over-censorship get cheaper), and two limits: you need a good draft head and thousands of labelled examples per task.

## Verdict

The idea is simple and sensible: a component that already attends over your text, repurposed with a few thousand trainable numbers. The evidence that it is competitive with MultiMax on the Qwen backbones is decent, though the gaps are mostly within noise. The evidence that it is cheaper is architectural reasoning, not measurement.

What would change my mind: a benchmark reporting added latency and throughput next to MultiMax at realistic lengths, with confidence intervals on accuracy, and transfer results on several held-out corpora. If SP stayed within noise of MultiMax at a fraction of measured latency and kept its WildGuardMix advantage, I would call it the default monitor for MTP-equipped models. If the fixed MLP cost erased the saving at typical prompt lengths, the case would shrink to very long contexts.

## References

- Collin Zhang, Tingwei Zhang, Vitaly Shmatikov. [Speculative Probing: LLM Monitoring at Speculative-Decoding Cost](https://aclanthology.org/2026.findings-emnlp.1239/). Findings of EMNLP 2026, pages 26227-26241. Code, as listed in the paper: [collinzrj/SpeculativeProbing](https://github.com/collinzrj/SpeculativeProbing).
- János Kramár et al. [Building Production-Ready Probes for Gemini](https://arxiv.org/abs/2601.11516). Source of the MultiMax baseline, cited by the paper.

**Related on this site:** [the draft-and-verify core of speculative decoding](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify), [EAGLE feature alignment](/blog/machine-learning/speculative-decoding/eagle-speculative-decoding-feature-alignment), [pressure-testing deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of).
