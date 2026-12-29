---
title: "Sink vs. Diagonal Attention: Two Ways for a Head to Stop Talking, and Why Transformers Pick the Sink"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why many attention heads send every token to the first token, when dense attention actually oversmooths, why a fully silent head must be a sink, and why the diagonal alternative costs more weight norm."
tags: ["paper-reading", "attention-sinks", "diagonal-attention", "oversmoothing", "attention-switch", "mechanistic-interpretability", "weight-decay", "transformers", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-fig4.webp"
excerpt: "A head that wants to do nothing can send all attention to the first token or to itself. This paper proves when only the first option gives an exactly zero output, and why it is usually the cheaper one."
paper:
  title: "Sink vs. diagonal patterns as mechanisms for attention switch and oversmoothing prevention"
  authors: "Peter Súkeník, Cristina López Amado, Christoph H. Lampert, Marco Mondelli"
  venue: "NeurIPS 2026 (poster); read from arXiv 2605.08453v2"
  url: "https://arxiv.org/abs/2605.08453"
---

> [!tldr]
> **Claim.** An attention head can stop moving information between tokens in two ways. A **sink** sends every query to the first token (BOS), and a **diagonal** pattern sends every token to itself. Under stated geometric conditions, a sink is the *only* way to produce an exactly zero update, and it is usually the cheaper pattern in weight norm.
>
> **Why it matters.** It gives one account of three things that are usually discussed apart: attention sinks, oversmoothing, and heads that behave like a plain MLP on some tokens.
>
> **Most surprising result.** Dense attention does not have to oversmooth. The value and output matrix can push token similarity down even under uniform attention, but in trained models this turns out to be rare.
>
> **Where it fails.** The cost comparison is proved for hand-specified tasks and a single block, and it compares optimal weight norms, not what gradient descent finds. The causal story for real models remains supported by observation rather than intervention.

This post reads arXiv version 2 of the paper (2605.08453v2, 49 pages), which I used in place of a venue PDF; the NeurIPS 2026 poster page lists the same title and authors. Every number comes from that PDF unless it is marked **author-computed**, meaning I derived it myself.

## 1. The puzzle: heads that talk to nobody

Self-attention exists so that tokens can exchange information. That makes it strange that many attention heads in trained models show every row of the attention matrix pointing at one column, the first token. Xiao and colleagues named this an **attention sink**, and it has since been reported in language, vision, vision-language and diffusion models.

Think of a mailbox holding an empty envelope. Softmax forces every row to sum to one, so a token with nothing to say drops its attention there.

Is the sink the only way to say nothing, does saying nothing matter, and why not simply talk to yourself?

![Three lower-triangular attention matrices side by side: a sink, a diagonal, and uniform causal attention](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-2.webp)

The figure above is the mental model: rows that read BOS, rows that read themselves, and rows that average everything they can see, which is the dense extreme oversmoothing worries about.

## 2. The setup: what a head is, and four words to keep straight

The model is a causal, single-head transformer. Each block adds an attention update to the residual stream and then adds an MLP update, with RMSNorm in front of both. For one layer the attention update is

$$
\mathrm{ATTN}(Z) = W_{VO}\, Z\, A^{\top}, \qquad A_{ij} = \frac{\exp(S_{ij})}{\sum_{k \le i} \exp(S_{ik})}, \qquad S = \frac{(W_Q Z)^{\top}(W_K Z)}{\sqrt{d}} .
$$

Here $Z \in \mathbb{R}^{d \times (T+1)}$ holds the normalised token vectors, with BOS at position zero and $T$ context tokens. $W_Q$ and $W_K$ are the query and key matrices, $S_{ij}$ is the score of query $i$ against key $j$, and $A$ is the lower-triangular attention matrix. $W_{VO}$ is the value matrix multiplied by the output matrix, so it says what each read token contributes to the residual stream.

The training objective is the usual next-token loss plus a weight-decay penalty $\lambda \lVert \Theta \rVert_2^2$ on all parameters, and that penalty becomes important in section 6.

Four definitions carry the paper. Each one applies to individual tokens, so a head can be a sink for some tokens and busy for others.

| Term | What the token does | What it receives from the head |
| --- | --- | --- |
| Attention sink | Attends only to BOS | Whatever BOS's value vector is |
| Diagonal attention | Attends only to itself | Its own value vector |
| Hard attention switch | Any mechanism | Exactly zero |
| Soft attention switch | Any mechanism | Zero, or its own update only |

Token similarity is measured by average cosine similarity over all pairs of token vectors. **Oversmoothing** means this number drifting toward one as depth grows, so that tokens become hard to tell apart.

## 3. How a sink is represented: put BOS alone on one side

A head cannot make a sink out of any geometry. If two token vectors point in opposite directions, they cannot both be positively aligned with the BOS key. The paper asks exactly when a matrix $W$ exists that makes every token in a chosen set $J$ prefer BOS over every other key.

**Proposition 4.1.** There is a $W \in \mathbb{R}^{d\times d}$ with $z_j^{\top} W z_0 \gt z_j^{\top} W z_i$ for all $j \in J$ and $i \in \{1,\dots,T\}$ if and only if the vectors $\{z_0 - z_i\}$ lie in an open half-space and the query vectors $\{z_j : j \in J\}$ also lie in an open half-space.

Here $z_0$ is the BOS vector. The first condition says BOS can be linearly separated from the other keys. The second says the tokens that want the sink fit inside one cone, so a single query transformation can serve them all.

A simple sufficient picture is that all context tokens point away from BOS, $z_0^{\top} z_i \lt 0$. The paper states this condition with $\le 0$. My own check says the boundary case is not enough: two exactly opposite tokens that are both orthogonal to BOS satisfy $\le 0$, yet no $W$ works, so the inequality should be strict (**author observation**).

![A two-dimensional sketch with BOS pointing one way and context tokens pointing into the opposite half-plane](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-1.webp)

### A tiny worked example

Take two dimensions, BOS $z_0 = (1,0)$, and two tokens $z_1 = (-0.6, 0.8)$ and $z_2 = (-0.6, -0.8)$. Both have cosine similarity minus 0.6 with BOS. Choose the query-key matrix $W = -c I$, which means "look for keys pointing opposite to you".

For token 1, the score against BOS is $0.6c$, against token 2 it is $0.28c$, and against itself it is $-c$. With $c = 10$ the softmax gives BOS about 0.96 of the mass, the other token about 0.04, and itself essentially nothing (**author-computed**). Raising $c$ drives the BOS weight toward one, at the price of a larger weight matrix.

### What real models do

The authors measure cosine similarity between the BOS vector and 256 other token vectors at the attention input, pooled across heads and 50 sequences over four datasets (TinyStories, tinyshakespeare, WikiText and CodeSearchNet-Python). The models in this figure are gpt2-small, Llama 3.1-8B and Gemma 7B.

![Figure 1 from Súkeník et al.: cosine similarity between BOS and other token embeddings per layer](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-fig1.webp)

In the middle layers the whole box, including the maximum whisker, sits below zero. That satisfies the sufficient condition, so those layers can represent any sink pattern. The extremes of the network are different: layer zero and GPT-2's layer one have positive maxima, and Gemma's last layers reach clearly positive values, so the claim is about inner layers only.

## 4. Does dense attention always oversmooth?

The usual argument: uniform attention averages tokens, averaging makes them similar, so a model needs sparse attention to survive depth. The paper shows the argument is incomplete, because it ignores the skip connection and $W_{VO}$.

### The model

Write each normalised token as $Z_i = \bar z + \epsilon_i$, where $\bar z$ is the shared mean and $\epsilon_i$ is a zero-mean individual part. The unnormalised residual is $X_i = \beta Z_i$, so $\beta$ is how strong the skip connection is relative to the attention branch. Then interpolate the attention matrix between two extremes:

$$
Y(\lambda) = \beta Z + W Z \big( (1-\lambda) I + \lambda A_u \big)^{\top}, \qquad \lambda \in [0,1] .
$$

$W$ is $W_{VO}$ for this layer, $I$ is pure diagonal attention, $A_u$ is uniform causal attention with $(A_u)_{ij} = 1/i$ for $j \le i$, and $\lambda$ slides from no mixing to full mixing. The diagonal is chosen as the sparse end on purpose. With a zero BOS value, sliding from a sink to uniform would only rescale the uniform term, while the diagonal keeps a non-zero update.

The measured quantity is a surrogate: the ratio of $\mathbb{E}[Y_i^{\top} Y_j]$ to the square root of the product of $\mathbb{E}\lVert Y_i \rVert^2$ and $\mathbb{E}\lVert Y_j \rVert^2$. It replaces the expectation of a cosine by a cosine of expectations, which is accurate when the quantities concentrate in high dimension.

### The theorem

Let $\Sigma_V = \mathbb{E}[\epsilon_i \epsilon_i^{\top}]$ and $\Sigma_C = \mathbb{E}[\epsilon_j \epsilon_i^{\top}]$ for $i \ne j$, and set $B = \Sigma_V - \Sigma_C$ and $C = \bar z \bar z^{\top} + \Sigma_C$. So $B$ describes how tokens differ from each other, and $C$ describes what they share. The paper computes, for $i \lt j$,

$$
\mathbb{E}[Y_i^{\top} Y_j] = \beta^2 \mathrm{tr}(C) + 2\beta\, \mathrm{tr}(CW) + \mathrm{tr}(CW^{\top}W) + \frac{\lambda}{j}\Big[ \beta\, \mathrm{tr}(BW) + \mathrm{tr}(BW^{\top}W) \Big],
$$

with a matching expression for the squared norms. Assuming the pairwise dot products are positive, two sufficient conditions follow. If $\beta\,\mathrm{tr}(BW) \gt 0$, similarity rises as attention gets denser. If $\beta\,\mathrm{tr}(BW) + \mathrm{tr}(BW^{\top}W) \lt 0$, similarity *falls* as attention gets denser.

The quantity $\mathrm{tr}(BW)$ has a clean reading: it equals half of $\mathbb{E}[(Z_i - Z_j)^{\top} W (Z_i - Z_j)]$. It asks whether $W$ maps token differences to something aligned with those differences or opposed to them. Aligned means mixing erases distinctions. Strongly opposed means the diagonal update was cancelling the differences in the residual stream, and averaging weakens the cancellation.

Without a skip connection ($\beta = 0$) the second condition can never hold, because $\mathrm{tr}(BW^{\top}W)$ is non-negative. So the skip connection is what makes the protective case possible.

A middle regime, where $W$ opposes the differences only weakly, gives no monotonicity.

### Worked example: flip one sign

Take two tokens ($T = 2$), $\beta = 1$, a shared part with $\lVert \bar z \rVert^2 = 1$, independent individual parts with total variance one, and $W = wI$. Plugging into the theorem gives these values (**author-computed**).

| $\lambda$ | ${0}$ | ${0.25}$ | ${0.5}$ | ${0.75}$ | ${1}$ |
| --- | --- | --- | --- | --- | --- |
| $w = +0.5$ | ${0.50}$ | ${0.53}$ | ${0.56}$ | ${0.60}$ | ${0.63}$ |
| $w = -0.5$ | ${0.50}$ | ${0.41}$ | ${0.33}$ | ${0.25}$ | ${0.19}$ |

![A line chart where token similarity rises with attention density when the value map is aligned, and falls when it is opposed](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-3.webp)

The sign of $w$ alone decides whether averaging hurts or helps.

### What happens in trained models

The experiments use LLaMA3-8B, Gemma-7B, GPT2-XL and Mistral-7B with the C4 dataset, and repeat on WikiText-103 and code. Here $W$ is the composition of the normalisation scaling, value and output matrices of each head.

![Figure 2 from Súkeník et al.: empirical versus approximated cosine similarity, and similarity under learned versus uniform attention](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-fig2.webp)

The two left panels show the surrogate (dashed) sitting almost on top of the measured similarity (solid). The appendix reports a per-head gap of at most 0.1 at context length 512. The two right panels show LLaMA3-8B: adding $W Z A^{\top}$ raises similarity a little over $X$, the effect is larger when only heads with a uniformity score above 0.6 are averaged, and swapping in uniform attention raises it much more.

Here **uniformity coefficient** is the average row entropy of $A$, divided by the maximum possible entropy of that row. Zero means one-hot rows and one means uniform rows.

About half of the heads satisfy the first condition and very few satisfy the second, with GPT2-XL the partial exception. The authors conclude that denser attention usually does mix tokens more, so sparse patterns are doing real work. This covers one attention step, without the MLP.

## 5. A fully silent head has to be a sink

Now suppose a token should receive *nothing* from a head. Guo and colleagues called this the dormant state and suggested the sink implements it. The paper asks whether there is any other way.

In principle there are two other ways. A token could mix several past tokens whose value vectors happen to sum to zero, or attend to itself while its own value vector is zero.

**Proposition 6.1.** Each context position sees either *dormant* tokens (correct output zero) or *copy-paste* tokens (correct output equals some earlier context token, not BOS), with $W_{VO}\, x_0 = 0$. Assume every input sequence is either full column rank or lies in a strict half-space, and that the outputs span as many dimensions as the inputs. Then a globally optimal head must send every dormant token fully to BOS.

The proof is short. The outputs are linear combinations of value vectors of the inputs, so if the output span has the same rank as the input span, $W_{VO}$ is injective on that span. Nothing non-zero in the span can map to zero.

Now try the two alternatives. Attending to yourself gives $W_{VO}\, x_t$, which is non-zero. A convex mixture $\sum_j \alpha_j x_j$ of inputs that lie in a strict half-space can never be zero, and the same holds if the inputs are linearly independent. So the only remaining option is to put all the weight on BOS, whose value is zero.

In words: **a token cannot make its own value vector zero, because some later token will need to copy it.** The only vector the head may safely zero out is BOS, which nobody needs.

Both conditions have empirical support: Figure 1 for the half-space, and an appendix plot showing very high value-vector rank in middle layers.

Related heads are common in practice. The appendix reports that 16%, 13% and 21% of heads in gpt2, Llama 3.1-8B and Gemma 7B put at least 60% of their mass on the BOS column plus the previous-token diagonal, with at least 10% on each.

This theorem is about global optima of an idealised task. It does not say gradient descent reaches them, and it says nothing about heads where BOS has a non-zero value.

## 6. Soft switches, and why the sink usually wins

Zero output is not the only way to stop inter-token communication. Diagonal attention also stops it: the token keeps only its own update, so the head behaves like a small per-token MLP. The paper finds it in real models: 6% of heads in gpt2-medium, 0.6% in Llama 3.1-8B and 9.5% in Gemma 7B have at least 40% of their mass on the main diagonal.

One sentence there deserves a flag. The paper says the Llama figure is more than 10% of all non-sink heads. For 0.6% of all heads to exceed 10% of non-sink heads, non-sink heads would have to be under 6% of the total (**author-computed**), meaning over 94% of Llama heads are sinks. Either that is right and remarkable, or one of the two numbers is off.

### The first cost: rank

To see why the two patterns cost different amounts, imagine the sequence is a set of orthonormal vectors. Only the product $W_{QK} = W_Q^{\top} W_K$ matters for the attention pattern. Weight decay on $W_Q$ and $W_K$ then behaves like a nuclear norm penalty on $W_{QK}$, that is, the sum of its singular values.

A sink needs $W_{QK} = \kappa\, \mathbf{1}_{T+1} e_1^{\top}$, where $\kappa$ sets how sharp the softmax is, $\mathbf{1}$ is the all-ones vector and $e_1$ picks out BOS. That matrix has rank one and a single singular value $\kappa \sqrt{T+1}$. A diagonal needs $W_{QK} = \kappa I_{T+1}$, with $T+1$ singular values each equal to $\kappa$:

$$
\lVert \kappa\, \mathbf{1} e_1^{\top} \rVert_{*} = \kappa\sqrt{T+1} \quad \lt \quad \lVert \kappa I_{T+1} \rVert_{*} = \kappa\,(T+1).
$$

![Two eight-by-eight query-key matrices, one with a single filled column and one with a filled diagonal, with bars for their singular values](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-4.webp)

With $\kappa = 10$ and eight tokens, the sink costs about 28.3 and the diagonal costs 80. At 1,024 tokens the gap is about 320 against 10,240 (**author-computed**).

### The second cost: what the residual stream does

The attention pattern is not the whole bill. A diagonal head adds a non-trivial update to the dormant token. If that update is useful downstream, a sink must rebuild it in the MLP and pays extra, so the trade-off is real. If the update is useless or inconsistent with what the token sends to later tokens, diagonal attention hurts next-token prediction, and the sink wins outright. The paper focuses on the first case.

### Theorem 7.1: the backcopy task with positions

The task keeps the copy part of the bigram-backcopy distribution. Each context token is dormant or copy-paste, and a copy-paste token must add the previous token to itself. Inputs mix a token direction with a positional unit vector from a space of dimension $r$, and a single linear map $R$ can pick out the predecessor with margin $\gamma$. With $C$ copy-paste and $D$ dormant token types, $m = \min\{C, D\}$ and a frame constant $B$, the theorem gives

$$
U_{\text{sink}} = \frac{2\kappa}{\sqrt d}\left[\frac{2Lr}{\gamma} + \sqrt{2D}\left(1+\frac1\gamma\right)\right] + (5+25C)(r+D) + 27C,
$$

$$
L_{\text{diag}} = 2\sqrt{\tfrac23}\;\kappa\,\sqrt{\frac{m\,r\,(T-1)(T-2)}{dB}} .
$$

$U_{\text{sink}}$ is an *upper* bound achieved by one explicit sink construction. $L_{\text{diag}}$ is a *lower* bound over every diagonal solution. $L$ bounds the nuclear norm of $R$ by $Lr$. Whenever the first is smaller than the second, the sink is strictly cheaper. The second grows linearly in $T$, while the first has no explicit $T$ at all.

For RoPE-like harmonic embeddings, the appendix takes $r$ and $d$ both of order $\log T$ and gets sink cost of order $\log T$ against diagonal cost of order $T$.

For a feel for the constants, set $C = D = 5$, $r = 100$, $d = 128$, $\kappa = 10$, $\gamma = 0.5$, $L = B = 1$. Then $U_{\text{sink}}$ is about 14,500, dominated by the term $(5+25C)(r+D)$, and $L_{\text{diag}}$ is about ${32}\,T$, so the guarantee kicks in around $T \approx 450$ (**author-computed**, and it assumes the margin $\gamma$ does not shrink with $T$). The bound's constants are loose, so do not read 450 as a measured crossover.

![Figure 3 from Súkeník et al.: trained single-block weight cost for sink versus diagonal solutions](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-fig3.webp)

The left panel trains a single block at context lengths from 26 to 800 and compares costs. The sink curve flattens once the positional rank stops growing at $d = 100$, while the diagonal curve keeps climbing. The reported growth exponents are 0.85 then 0.09 for the sink, and 1.87 then 0.94 for the diagonal, below and above $T = 100$.

The left axis needs care. It reads "param cost squared" and runs from about 6 to 11. Taken as raw values, those points do not give the reported exponents, but they do if the axis is the natural log of the cost (for example, the diagonal gap of about 2.5 over $\ln(100/26)$ gives about 1.85). That is my reading, not something the paper says (**author-computed**).

### Theorem 7.2: a more generic task

The second theorem replaces single-token copying with groups. Dormant tokens in group $c$ are a shared direction plus a small individual part of relative size $\delta$, and copy-paste tokens of that group collect all earlier dormant tokens of the same group. Think of the last piece of a word querying "is this part of my word?" and then copying the specifics.

The sink is cheaper if

$$
12\,\frac{\kappa C}{\sqrt d} + 5\,(r_{\eta} + C) \;\lt\; \frac{\kappa}{\delta^2 \sqrt d}\; r_{\text{eff}}(\Sigma_D).
$$

Here $r_{\eta}$ is the rank of the individual noise vectors and $\Sigma_D$ collects the differences between same-group dormant tokens. Its effective rank, $r_{\text{eff}} = \mathrm{tr}(\Sigma_D) / \lVert \Sigma_D \rVert_2$, counts how many directions carry those differences.

A diagonal head must make each dormant token prefer *itself* over its near-identical group members, and telling them apart needs a query-key matrix that amplifies exactly the tiny differences. The smaller $\delta$ is, the more expensive that gets, by $1/\delta^2$.

A sample plug-in: $C = 3$, $r_{\eta} = 10$, $\kappa = 10$, $d = 100$. The left side is 101. At $\delta = 0.1$ the right side is $100\, r_{\text{eff}}$, so the sink wins with any effective rank of 2 or more. At $\delta = 0.5$ the right side is $4\, r_{\text{eff}}$, so the guarantee needs an effective rank above 25 (**author-computed**). The condition is only sufficient: failing it does not show the diagonal is cheaper.

In the trained version (right panel of Figure 3), sink cost stays flat while diagonal cost climbs with $r_{\text{eff}}(\Sigma_D)/\delta^2$.

The reverse direction is only partly proved: the appendix conjectures the sink lower bound needed to say when the diagonal wins.

## 7. Do real heads look like the theory?

The appendix pulls attention maps from a public attention-pattern browser and arranges them by the four distributions the theory uses.

![Figure 13 from Súkeník et al.: eight attention maps showing sink and diagonal variants of both task types](/imgs/blogs/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing-fig4.webp)

Its rows show, from top: backcopy with a BOS column, backcopy with a diagonal band, the clustered task with a sink, and the clustered task with a diagonal. These are hand-selected illustrations, though, so they show that such heads exist, not how common they are or what they compute. RoPE is also only sketched: the theory assumes absolute positions, and a shared-parameter sink construction under rotations is not proved.

## 8. What the numbers rest on

| Quantity | Value | Setting |
| --- | --- | --- |
| Heads with first oversmoothing condition | About half | LLaMA3-8B, Gemma-7B, GPT2-XL, Mistral-7B |
| Sink plus previous-token heads | 16%, 13%, 21% | gpt2, Llama 3.1-8B, Gemma 7B |
| Heads with at least 40% diagonal mass | 6%, 0.6%, 9.5% | gpt2-medium, Llama 3.1-8B, Gemma 7B |
| Sink versus diagonal growth exponent | 0.09 versus 0.94 | Single block, $T$ above 100 |

The theorems use one head, one block, absolute positions, near-one-hot attention and near-orthogonal token directions. Real models have many heads that share work and one MLP, so none of these transfers automatically.

## 9. Critique

**Strong.** The hard-switch result turns "sinks implement the off state" into a theorem with checkable conditions, and the oversmoothing analysis keeps the skip connection and $W_{VO}$ that earlier arguments often dropped.

**Weaker.** Cost compares optimal weight norms on hand-designed tasks, not what training selects. The evidence is observational, with no sink ablation, and the model set shifts between sections (gpt2-small, gpt2-medium, GPT2-XL, gpt2).

**Missing experiment.** Sweep weight decay to zero and count how the sink-to-diagonal ratio changes, since the whole cost argument runs through weight decay.

**What would change my mind.** If models trained with no weight decay, or with penalties that do not favour low rank, showed the same sink-to-diagonal ratio, then the cost explanation for sink prevalence would not be the right one. Conversely, if the ratio moved as the theorem predicts when $T$, $d$ or weight decay change, I would treat it as much more than a plausibility argument.

## 10. When to reach for this

Check that BOS contributes near zero before reading a sink as an off switch. Do not assume dense attention oversmooths; estimate the sign of $\mathrm{tr}(BW)$ for the head you care about. Treat diagonal heads as a different off-like state with a non-zero update. My untested prediction: if you remove sinks by changing softmax normalisation, watch for diagonal patterns as the substitute.

For the serving side of the same phenomenon, where keeping the first tokens matters for long contexts, see [long-context inference, RoPE scaling and sinks](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve). For how position and content combine inside attention logits, see [computation mechanism behind LLM position generalization](/blog/paper-reading/ai-interpretability/computation-mechanism-behind-llm-position-generalization), and for heads that retrieve by position or by content, see [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l).

## References

- Súkeník, P., López Amado, C., Lampert, C. H., and Mondelli, M. *Sink vs. diagonal patterns as mechanisms for attention switch and oversmoothing prevention.* NeurIPS 2026. arXiv: [https://arxiv.org/abs/2605.08453](https://arxiv.org/abs/2605.08453). Venue page: [https://neurips.cc/virtual/2026/poster/153161](https://neurips.cc/virtual/2026/poster/153161).
- Xiao, G. et al. *Efficient streaming language models with attention sinks.* ICLR 2024.
- Guo, T. et al. *Active-dormant attention heads: mechanistically demystifying extreme-token phenomena in LLMs.* 2025.
- Related on this site: [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l).
