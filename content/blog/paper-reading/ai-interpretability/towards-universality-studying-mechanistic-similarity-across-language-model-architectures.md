---
title: "Towards Universality: Do Mamba and Transformers Learn the Same Features and Circuits?"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How Wang et al. use sparse autoencoders to match features between Pythia and Mamba, why a correlation of 0.74 needs a seed-variant ceiling to mean anything, and how Mamba runs the induction algorithm one token late."
tags:
  - paper-reading
  - universality
  - mechanistic-similarity
  - model-architectures
  - mechanistic-interpretability
  - sparse-autoencoders
  - mamba
  - induction-heads
  - path-patching
  - iclr-2025-poster
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-fig1.webp"
excerpt: "Swap the Transformer for a Mamba and the average best-match correlation between SAE features drops from 0.76 to 0.74. The circuits match too, except that Mamba files each fact one token late."
paper:
  title: "Towards Universality: Studying Mechanistic Similarity Across Language Model Architectures"
  authors: "Junxuan Wang, Xuyang Ge, Wentao Shu, Qiong Tang, Yunhua Zhou, Zhengfu He, Xipeng Qiu"
  venue: "ICLR 2025"
  url: "https://arxiv.org/abs/2410.06672"
---

> [!tldr]
> - **The claim.** A Transformer (Pythia-160M) and a Mamba of similar size, trained on the same data, learn mostly the same interpretable features and run the same induction algorithm.
> - **The evidence.** Match every Pythia feature to its best Mamba partner and the average correlation is 0.74. Match it to a second Pythia trained from another seed and you get 0.76. Raw neurons manage 0.30.
> - **The surprise.** Mamba stores "A was followed by B" one token late, at the position *after* B. The authors call this the off-by-one motif and say plainly that they do not know why it happens.
> - **Where it is thin.** The RWKV replication drops to 0.65, the Mamba comparison searches twice as many candidate partners as the seed baseline, and "same circuit" is a qualitative judgment on one small model.

Most of what we know about the inside of language models was learned by opening up Transformers. If the next popular architecture has no attention heads, how much of that knowledge survives?

The paper asks this of Mamba, a state space model that replaces attention with a running memory. It compares the two at two levels: the *features* they represent, and the *circuit* they use to copy a repeated pattern.

![Two token strips comparing a Transformer and Mamba: the Transformer stores the pair at token B, Mamba stores it one token later](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-1.webp)

The figure above is the mental model for the second half. Both models see "Ms Lee said that Ms" and must predict "Lee". Both file the pair (Ms, Lee) and look it up when "Ms" returns. They differ in which slot holds the file.

## The question: what would "the same" even mean?

The **universality hypothesis** says that different networks trained on similar tasks converge to similar features and circuits. The authors list several versions of it: across training runs, model sizes, architectures, and languages or modalities. They study the architectural one.

Their stated expectation is a middle answer. Models are probably not isomorphic, and probably not totally distinct either. So the useful output is a *measurement* of how much is shared, which requires a unit of comparison and a yardstick.

The setup keeps other differences small:

| | Pythia | Mamba |
| --- | --- | --- |
| Checkpoint | Pythia-160M | Mamba-130M |
| Token mixing | attention heads | short convolution plus SSM state |
| Layers | 12 | 24 |
| Residual width $D$ | 768 | 768 |
| Training data | the Pile | the Pile |
| Tokenizer | shared | shared |

The parameter gap looks bigger than it is. Pythia unties its embedding and unembedding matrices, which accounts for about 30 million of the difference. Mamba has twice the layers because one Mamba block does the job of both attention and MLP.

## Mamba in five lines

You need two facts about Mamba to follow the circuit result. If you want the full derivation, see the [Mamba paper walkthrough](/blog/paper-reading/large-language-model/mamba-selective-state-spaces).

**The problem it solves.** Attention lets each token look back at all earlier tokens, and the cost grows with the square of the length. Mamba keeps a fixed-size state and updates it token by token.

**The analogy.** A Transformer keeps every page of its notes and flips back through them. Mamba keeps one whiteboard, and at each token decides what to erase and what to write.

**The mechanism.** Inside layer $l$ at token $i$, the residual stream $r_i$ is projected to a block input $x_i$. Then two mixing steps happen in sequence:

$$
c_i = \mathrm{SiLU}\big(\mathrm{Conv1D}(x_i, x_{i-1}, \dots, x_{i-d_{\text{conv}}+1})\big)
$$

$$
h_i = F_a(c_i) \circ h_{i-1} + F_b(c_i)
$$

- $x_i$ is the block input, a linear projection of the residual stream for one token.
- $c_i$ is the **SSM input**: a blend of the last $d_{\text{conv}}$ block inputs. In the paper's circuit analysis that window covers four tokens.
- $h_i$ is the **SSM state**, the whiteboard after token $i$.
- $F_a(c_i)$ controls how much of the old state survives, $F_b(c_i)$ what gets written, and $\circ$ is elementwise multiplication.

So Mamba has two ways to move information between tokens. The convolution reaches a few tokens back. The state reaches arbitrarily far. Keep both in mind, because the off-by-one result comes from how they divide the work.

**When it fails.** A fixed-size state can overwrite things that a Transformer would still have on file. This paper does not test that limit.

## Technique 1: a shared unit of comparison

### Neurons do not line up

The classic way to compare two networks is to compare neurons. Record each neuron's activation on the same text and look for pairs that fire together.

That fails here for a structural reason: Mamba has no direct counterpart to an MLP neuron. There is a second problem even between two Transformers. Neurons are often polysemantic, meaning one neuron responds to several unrelated things.

The authors run the neuron comparison anyway, matching Pythia's MLP neurons against Mamba's post-SiLU activations. The average best match is 0.30.

### Sparse autoencoders give both models a vocabulary

**The analogy.** Two chefs describe a soup in private shorthand. Comparing the shorthand symbol by symbol is hopeless. Ask each to write out the ingredient list, and the lists can be compared.

**The mechanism.** A **sparse autoencoder** (SAE) rewrites an activation vector as a short list of ingredients from a large dictionary. It only needs a vector as input, so it does not care which architecture produced it:

$$
f_i(\mathbf{x}) = \mathrm{ReLU}\big(\mathbf{W}^{enc}_{i,\cdot} \cdot \mathbf{x} + b^{enc}_i\big), \qquad
\hat{\mathbf{x}} = \sum_{i=1}^{F} f_i(\mathbf{x})\, \mathbf{W}^{dec}_{\cdot,i}
$$

- $\mathbf{x} \in \mathbb{R}^D$ is the residual stream activation at one token.
- $f_i(\mathbf{x}) \ge 0$ is how strongly feature $i$ is present.
- $\mathbf{W}^{dec}_{\cdot,i}$ is the direction that feature $i$ writes, one column of the decoder.
- $F$ is the dictionary size, here ${32}D = {24{,}576}$.

Training minimizes reconstruction error plus an L1 penalty on $f$, which pushes most features to zero on any given token. The authors train one SAE after every block: 12 for Pythia and 24 for Mamba.

**When it fails.** An SAE's dictionary is not a neutral readout. Change its size and the features split or merge, a problem covered in [Sparse Autoencoders Do Not Find Canonical Units of Analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis). The authors concede that SAEs may capture only a subset of the true features, or combinations of them.

## Technique 2: MPPC, a best-partner score

Now each model has a list of features. The score is simple: for each Pythia feature, find the Mamba feature that fires most similarly on the same text.

The authors run both models over 1 million tokens of OpenWebText and record every feature's activation at every token. For Pythia feature $i$, the **Max Pairwise Pearson Correlation** (MPPC) is:

$$
\rho_i^{p \to m} = \max_j \frac{\mathbb{E}\big[(\mathbf{v}_i^p - \mu_i^p)(\mathbf{v}_j^m - \mu_j^m)\big]}{\sigma_i^p\, \sigma_j^m}
$$

- $\mathbf{v}_i^p$ is the activation record of Pythia feature $i$, one number per token.
- $\mathbf{v}_j^m$ is the same record for Mamba feature $j$, on the same tokens.
- $\mu$ and $\sigma$ are each record's mean and standard deviation.
- $\max_j$ runs over all features in Mamba, in every layer.

![Worked grid of one Pythia feature and three Mamba candidates over eight tokens, with the best correlation highlighted](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-2.webp)

**A tiny worked example.** The numbers are mine. A Pythia feature fires on eight tokens as $p = (0,0,4,0,0,2,0,1)$.

- Candidate $m_1 = (0,0,2,0,0,4,0,1)$ fires on exactly the same tokens but ranks them differently. Its correlation is 0.73.
- Candidate $m_2 = (0,0,5,0,0,1,0,0)$ misses the last token but gets the strong one right. Its correlation is 0.94.
- Candidate $m_3 = (3,0,0,0,2,0,0,0)$ fires elsewhere. Its correlation is $-0.36$.

So MPPC is 0.94 and $m_2$ is the partner. Notice that $m_1$ had perfect agreement about *when* to fire and still lost. Pearson correlation cares about magnitude as well as timing, and that matters later.

**When it fails.** The score is one-way. "The best Mamba match for this Pythia feature" and "the best Pythia match for this Mamba feature" are different questions, so the authors report the reverse in an appendix. Taking a maximum also rewards a larger pool of candidates, which I return to in the critique.

## Technique 3: skylines, or how good could 0.74 be?

A correlation of 0.74 means nothing alone. Even two dictionaries trained on the *same* model will not agree perfectly, because SAE training is itself random.

**The analogy.** You want to know if two translators agree. First check how much one translator agrees with themselves on a second attempt. That sets the ceiling.

The authors separate three nested sources of variation and build a reference point for each:

| Comparison | What changes | Average MPPC |
| --- | --- | --- |
| Skyline 2: SAE seed variant | SAE training only | 0.81 |
| Skyline 1: model seed variant | plus Pythia's initialization and data order | 0.76 |
| Main experiment: Pythia to Mamba | plus the architecture | 0.74 |
| Baseline: neurons, Pythia to Mamba | architecture, no SAE | 0.30 |

![Number line from zero to one with markers for neurons, RWKV, Mamba, model seed and SAE seed](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-3.webp)

Read the table from the top. Retraining the SAE alone already costs 0.19 from a perfect score. Retraining the model costs another 0.05. Changing the architecture on top costs only 0.02 more.

They also compute this per feature. With $p'$ as the second Pythia, define the architecture penalty for feature $i$:

$$
\Delta_i = \rho_i^{p \to m} - \rho_i^{p \to p'}
$$

A feature that scores 0.70 against the seed variant and 0.65 against Mamba has $\Delta_i = -0.05$. It was always hard to match, and the architecture made it slightly harder. A feature with 0.95 and 0.40 would be a real architectural casualty.

## What the feature comparison found

![Figure 3 from Wang et al. (2024): MPPC distributions, the per-feature difference from the seed skyline, and the layer-by-layer match map](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-fig1.webp)

**Most features have a partner.** More than 30% of Pythia features match a Mamba feature with correlation above 0.95. The neuron histogram in panel (a) sits far to the left.

**The architecture penalty is usually small.** In panel (b), 90% of features have $\Delta_i$ between $-0.22$ and $0.14$, and more than 60% are described as near zero. The spread matters as much as the center: a feature at $-0.22$ lost a lot.

**Depth stretches.** Panel (c) shows where the partners live. A feature in Pythia layer $l$ of 12 tends to match one near Mamba layer ${2}l$ of 24. The two models seem to process text in a similar order, with Mamba spreading it over twice as many layers.

The stretch is not perfectly even. In the reverse direction, Mamba's first seven layers map mostly onto Pythia's first three. The authors read this as Mamba spending a larger share of its depth on simple features.

That also explains why the reverse average is higher, at 0.78. Simple features are easier to match, and Mamba has more of them.

If you want a complementary view of the same question from geometry instead of features, [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor) compares state space models and Transformers by the shape of their residual streams.

## What makes a feature hard to match?

The authors looked at matched pairs by hand and found that the score tracks something other than meaning.

![Figure 4 from Wang et al. (2024): four matched feature pairs with their top activating examples, at correlations 0.830, 0.682, 0.355 and 0.295](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-fig2.webp)

- **Near 1:** simple features that fire on single tokens, such as punctuation, digits or prefixes.
- **Roughly 0.3 to 0.8:** more complex features. Both members of a pair share a theme, but they prefer different examples of it.
- **Very low:** mostly uninterpretable features, possibly noise from SAE or model training.

The middle band is the $m_1$ case from the worked example. Two features can agree on a topic and disagree about which instance deserves the strongest response. Pearson correlation charges them for that.

### Checking the pattern with GPT-4o

To test this beyond hand-picked cases, the authors asked GPT-4o to rate each feature's complexity from 1 (a single token) to 5 (diverse contexts with one theme). It saw ten top-activating snippets of 17 tokens each. Few features scored 5, so that group is left out of the plot.

![Figure 5 from Wang et al. (2024): MPPC by auto-labeled complexity for three levels of variation, and MPPC by monosemanticity score](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-fig3.webp)

Higher complexity goes with lower MPPC, for both the seed variant and Mamba. The trend is weaker when only the SAE seed changes.

This gives $\Delta_i$ a second reading. Complexity drags down the Mamba score and the seed score alike, so subtracting one from the other should cancel much of it. What remains is closer to the pure effect of architecture.

Panel (b) splits features by whether GPT-4o found one consistent meaning. The two groups divide at around 0.2, and features below that are very likely uninterpretable. The separation is good but not clean: the consistent group's box starts right around that line, and the inconsistent group has high outliers.

## Zooming out: the induction circuit

Shared features do not guarantee shared algorithms. So the paper picks one well-understood behavior and traces it.

**Induction** is the copying trick behind much of in-context learning. Given `[A][B] ... [A]`, predict `[B]`. We write the positions as $A_1$, $B_1$ and $A_2$.

In a Transformer, two attention heads do this:

1. A **previous token head** at $B_1$ looks one step back and copies "A came before me" into that slot.
2. An **induction head** at $A_2$ searches for the slot marked with A, finds $B_1$, and copies out B.

Mamba has no heads. Which parts do the same job?

### Path patching: swap one wire, watch the output

**The problem.** Many components light up during induction. We want the ones that *cause* the right answer.

**The analogy.** To find which cable carries the sound, unplug one and connect it to a different song. If the speaker changes, that was the cable.

**The mechanism.** Path patching uses three forward passes:

1. A **clean run** on `[A][B] ... [A]`.
2. A **corrupted run** on `[A][B'] ... [A]`, where B is replaced.
3. A **patched run**: clean everywhere, except that one chosen activation comes from the corrupted run. Its effect may travel only along allowed paths.

The score is the change in the logit of the correct token:

$$
\text{effect}(a) = \mathbb{E}\big[\,\text{logit}_B(\text{patched at } a) - \text{logit}_B(\text{clean})\,\big]
$$

Here $a$ is the patched activation and the average is over 128 random induction sequences. That is my compact notation for what the paper's tables call the mean logit diff of token B. A large negative value means $a$ carried information the model needed.

**When it fails.** It finds what matters for this contrast. A component that behaves the same with B and B' is invisible, even if induction depends on it.

### Step 1: which layer holds the memory?

First, patch the SSM state just before $A_2$, one layer at a time.

![Table 1 from Wang et al. (2024): mean change in the logit of B after patching the SSM state at each layer, for five distances between the two A tokens](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-fig5.webp)

Layer 17 dominates. Its effect ranges from $-8.09$ to $-10.16$ across distances of 8 to 128 tokens, averaging about $-9.0$. Layer 20 is a weak second, averaging about $-1.4$ and fading as distance grows.

The authors call the other layers mostly irrelevant. The table has one exception they do not discuss: layer 12 shows $-2.18$ at distance 64 and $-1.94$ at distance 128, with nothing consistent at shorter distances. At long range, that is larger than layer 20.

### Step 2: when is it written?

Next, stay in layer 17 and patch by *position*. This is where the off-by-one appears.

![Three heatmaps of layer 17 patching effects at positions A1, B1 and B1+1, before and after the convolution](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-4.webp)

**Before the convolution**, information sits where you would expect. Corrupting B matters only at $B_1$, with an average effect near $-12.3$. Corrupting A matters mainly at $A_1$, with an average near $-9.4$.

**After the convolution**, B has moved. Patching the SSM input $c$ at $B_1$ does nothing: every value is between $-0.01$ and $0.0$. Patching it at $B_1 + 1$ costs between $9.13$ and $16.84$ logits.

So B reaches the long-term state one token late. The paper concludes that the convolution merges A and B into that same slot. That is a sensible reading, but the after-convolution test only corrupts B, so A's arrival at $B_1 + 1$ is inferred rather than measured.

### The same algorithm, assembled from different parts

![Figure 7 from Wang et al. (2024): the induction circuit in Mamba beside the induction circuit in a Transformer](/imgs/blogs/towards-universality-studying-mechanistic-similarity-across-language-model-architectures-fig4.webp)

| Job | Transformer | Mamba |
| --- | --- | --- |
| Join B with the token before it | previous token head | short convolution, layer 17 |
| Where the pair is stored | position $B_1$ | SSM state, written at $B_1 + 1$ |
| Retrieve B when A returns | induction head | SSM state, read at $A_2$ |

At this level of description the two circuits are the same. Join two neighbors, store them as key and value, look the value up by key.

## The off-by-one motif is a real puzzle

The late write is not forced by the architecture. The convolution window at $B_1$ already includes both $x_{B_1}$ and $x_{A_1}$. Mamba *could* write the pair immediately.

Here is my reading of the tables, which goes a step beyond the text. The window at $B_1 + 1$ covers $B_1 + 1$, $B_1$, $A_1$ and $A_1 - 1$. For this circuit, the learned filter seems to use B at a lag of one and A at a lag of two, and ignore B at a lag of zero.

The next position supports that. At $B_1 + 2$, B is still inside the window, yet patching there changes the logit by at most about half a point. The write happens at one specific offset, not across the whole window.

The authors also see it in a second task. In **indirect object identification** (IOI), a model reads "Then, Brandon and Mark went to the hospital. Mark gave a computer to" and should answer "Brandon". Patching Mamba's SSM inputs there again shows effects at the token right *after* each name. They describe this as an early investigation.

Why would a model prefer this? The paper says it is unclear. One guess of mine: many words span several tokens, so waiting one step lets the model see whether the word has finished before filing it. Nothing in the paper tests that.

The practical lesson is firmer. **If you port a Transformer tool to Mamba and patch or probe at "the token itself", you may see nothing at the SSM input.** The information is there. It is one position to the right.

## Does it hold for a third architecture?

The authors repeat the feature comparison on RWKV-169M, another recurrent-style model. The average MPPC is 0.65, against 0.74 for Mamba, with the skylines unchanged at 0.76 and 0.81.

The per-feature penalty is also larger. The 90% interval for $\Delta_i$ moves from $[-0.22, 0.14]$ to $[-0.45, 0.06]$. The authors describe the results as nearly applicable to RWKV and suggest SAE training or unknown factors behind the drop.

I read this more cautiously. The gap to the model-seed skyline is 0.02 for Mamba and 0.11 for RWKV. That is more than five times larger, so "changing the architecture barely matters" is a finding about one pair of models, not yet a general rule.

## Critique

**What is strong.** The skylines are the best idea here. Many similarity papers report one number and let the reader decide if it is high. This one asks how similar two runs of the *same* thing are, then measures against that. The path patching tables are also decisive: effects near 10 logits against noise near zero, stable over a 16-fold range of distances.

**What is weak:**

- **The candidate pools differ.** Matching into Mamba searches 24 dictionaries of 24,576 features, or 589,824 candidates. Matching into the second Pythia searches 294,912. A maximum over twice as many options can only help Mamba, so some of that small 0.02 gap may be flattered. RWKV, whose match map in the paper spans roughly the same depth as Pythia's, scores lower. I cannot tell how much of the difference this explains.
- **Partners are not exclusive.** Many Pythia features may claim the same Mamba feature. MPPC measures whether a partner exists, not whether the two dictionaries line up one to one.
- **One example pair is used both ways.** Pythia L10.880 and Mamba L19.4876 appear in Figure 4 as an interpretable pair with correlation 0.295. The same two indices appear in Figure 12 as an *uninterpretable* pair at 0.159. One of these labels must be a mistake.
- **Same data, same tokenizer.** This is good control, but it also means similarity could come from the Pile as much as from language itself.
- **Circuit similarity is judged by eye.** The authors say so in their limitations. There is one circuit, in one Mamba checkpoint, on random token sequences.
- **Correlation is not function.** Two features can fire together and still be used differently downstream. No experiment swaps a Mamba feature into Pythia's role.

**The missing ablation.** I would match Pythia against only 12 of Mamba's layers, evenly spaced, so the pools are equal. If 0.74 holds, the headline gets much stronger for very little compute.

**What would change my mind.** I currently believe the claim for simple, token-level features and treat it as open for complex ones. Two results would move me to full belief: a one-to-one matching with equal pools that still lands within 0.02 of the seed skyline, and a causal test where steering matched features produces matched effects in both models. A repeat of the RWKV-sized gap at larger scale would push me the other way.

## When to rely on this, and when not to

**Rely on it** when you need a starting hypothesis. If a simple feature exists in a small Transformer, it is reasonable to look for it in a similar Mamba, at about the same *relative* depth.

**Borrow the method** whenever you compare two models. Train a second seed first. Without that ceiling, a similarity score has no scale.

**Do not rely on it** for safety-relevant, high-level features in large models. Those are the complex features that match worst here, and the paper tests nothing above 169M parameters. Do not assume token positions carry over either: the algorithm transferred, and the address did not.

## References

- Junxuan Wang, Xuyang Ge, Wentao Shu, Qiong Tang, Yunhua Zhou, Zhengfu He, Xipeng Qiu. *Towards Universality: Studying Mechanistic Similarity Across Language Model Architectures.* [arXiv:2410.06672](https://arxiv.org/abs/2410.06672). All numbers here come from version 2 of the preprint.
- Related on this site: [Mamba: selective state spaces](/blog/paper-reading/large-language-model/mamba-selective-state-spaces)
- Related on this site: [Global Divergence, Local Convergence in SSMs and Transformers](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor)
- Related on this site: [Sparse Autoencoders Do Not Find Canonical Units of Analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis)
