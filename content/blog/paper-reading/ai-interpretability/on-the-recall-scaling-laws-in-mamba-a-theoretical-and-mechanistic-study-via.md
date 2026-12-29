---
title: "Mamba Recalls Facts With a Hash Table: Recall Scaling Laws From a Reverse-Engineered Circuit"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a single Mamba layer stores key-value facts as hashed outer products in its state, why that circuit predicts exactly how recall accuracy scales with state size, embedding size, vocabulary and number of facts, and what depth and multi-head patterns add."
tags: ["paper-reading", "mamba", "state-space-models", "associative-recall", "mqar", "johnson-lindenstrauss", "mechanistic-interpretability", "scaling-laws", "interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "On the Recall Scaling Laws in Mamba: A Theoretical and Mechanistic Study via Hashing"
  authors: "Yuval Koren, Assaf Ben-Kish, Raja Giryes, Lior Wolf, Itamar Zimerman"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2609.07681"
---

> [!tldr]
> - **Claim.** A Mamba layer does associative recall the way a hash table does. A short convolution pairs each token with the one before it. The state accumulates value-times-key outer products of randomly projected codes. A query reads the state with an inner product that lights up the matching key.
> - **Why it matters.** Once you know the circuit, you can compute its noise. That gives a closed-form *recall scaling law*: accuracy is a normal CDF of $\sqrt{ND/(aN_f+N)} - \sqrt{2\log V}$, where $N$ is state size, $D$ embedding size, $N_f$ the number of facts and $V$ the vocabulary.
> - **Most surprising result.** Accuracy grids from hundreds of trained models collapse onto that single curve. Depth enters only through the product of layers and state size, and of the four Mamba-2 head patterns only full multi-head (MHA) beats a single head.
> - **Where it breaks.** The theory is for a linear, gate-free Mamba. The full model fits only after a hand-fitted constant, the large-vocabulary slopes come out 18 to 56 percent steeper than predicted, and every accuracy is best-of-seeds.

Recurrent architectures like Mamba trade the transformer's growing key-value cache for a fixed-size state. That is the whole appeal: constant memory per generated token. It is also the whole worry. If a context holds a hundred facts and the state holds a few thousand numbers, something has to give, and the question is exactly how much.

This NeurIPS 2026 paper answers that question twice. Mechanistically, it reverse-engineers what a trained Mamba layer computes when it recalls a fact: a hash table built from random projections. Quantitatively, because that hash table is noisy in a calculable way, it derives how recall accuracy scales with every dimension of the model and the task. I read the arXiv v2 (2609.07681v2, 23 November 2026), which carries the NeurIPS 2026 header. Every number below is from that version unless I label it author-computed.

For background, see the posts on [Mamba](/blog/paper-reading/large-language-model/mamba-selective-state-spaces) and [Mamba-2](/blog/paper-reading/large-language-model/mamba-2-state-space-duality).

## The task: multi-query associative recall

**The problem.** Associative recall (AR) is the cleanest test of in-context memory. The model sees a list of key-value pairs, then a key, and must output that key's value. Multi-query associative recall (MQAR) asks many such questions in one sequence, and it correlates strongly with language modeling quality.

**The setup.** The vocabulary of size $V$ splits into $V/2$ key tokens and $V/2$ value tokens. A context holds $N_f$ distinct key-value facts, so ${2N_f}$ tokens. The rest of the length-$L$ sequence holds $N_f$ queries, each repeating a context key, padded with random tokens. The paper's own example:

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| input | A | 6 | B | 3 | C | 7 | B | 2 | 5 | 0 | 9 | C | 4 | A | 8 | 1 |
| target | * | * | * | * | * | * | 3 | * | * | * | * | 7 | * | 6 | * | * |

Stars are ignored positions. When the model reads query B at position 7, it must emit 3, because the context said "B then 3". The plain AR task is the special case with one query, so $L = 2N_f + 1$.

**Why it is hard for a recurrent model.** When the query arrives, everything the model knows about "B then 3" must sit in a state of fixed size. So "how big must the state be?" is a well-posed question in $V$ and $N_f$.

## The minimal Mamba the theory is about

The paper strips Mamba down until only what recall needs survives. Gating, discretization, nonlinearities, biases, normalization and residual connections all go, and the state-transition matrix is set to the identity. What remains is a linear attention layer preceded by a short convolution:

$$
h_t = h_{t-1} + \hat{x}_t B_t^{\top}, \qquad \hat{y}_t = h_t C_t
$$

Here $\hat{x}_t$ is the convolved input at step $t$ (a vector of $D_{in}$ channels, with $D_{in} = 2D$ in all the paper's constructions), $B_t = S_B \hat{x}_t$ and $C_t = S_C \hat{x}_t$ are vectors of length $N$ made by two learned projections, and $h_t$ is the hidden state, a $D_{in} \times N$ matrix. Every step adds one rank-one matrix to the state. Reading multiplies the state by $C_t$.

Around this sit an embedding $E$ (a $D \times V$ matrix), an input projection that doubles the width, a Conv1D, an output projection, and $E^{\top}$ as the unembedding.

![Figure 2 from Koren et al. (2026): the minimal recall circuit. Tokens are embedded, duplicated and shifted into pairs, compressed into keys and queries, written into the SSM state as outer products, matched by inner product, and decompressed back to a value.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-fig2.webp)

## Step one: the ideal circuit with no compression

**Analogy.** Think of a filing cabinet with one drawer per possible key. Writing a fact puts the value's card in the key's drawer. Reading opens the query's drawer. This is perfect but needs a drawer for every key in the vocabulary.

**Mechanism.** Theorem 3.1 builds exactly that cabinet with $D = N = V$. The embedding is the identity, so tokens stay one-hot. The input projection duplicates each token into two copies. The Conv1D, with width 2, keeps the current token in one copy and the *previous* token in the other. So at step $t$ the state sees the pair $(x_{t-1}, x_t)$. The key projection reads the previous token, the query projection reads the current one:

$$
B_t = x_{t-1}, \qquad C_t = x_t, \qquad y_t = \sum_{\tau=0}^{t} x_\tau \,\langle x_{\tau-1}, q_t \rangle
$$

When a query $q_t$ arrives, the inner product $\langle x_{\tau-1}, q_t\rangle$ is 1 only at the position right after the matching key, and 0 everywhere else, because one-hot vectors are orthonormal and keys are unique. The sum collapses to the stored value.

![How the Conv1D shift turns a token stream into key-value pairs the state can store. Each position sees its predecessor and itself; key-then-value pairs are written as facts, value-then-key pairs are off-fact noise, and queries read the stored value back.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-1.webp)

**Worked example.** At position 2 the pair is (A, 6), so the state gains $e_6 e_A^{\top}$: a 1 in row 6, column A. At position 4 it gains $e_3 e_B^{\top}$. When query B arrives at position 7, multiplying by $e_B$ picks column B, which holds $e_3$. Output: 3. The off-fact pair (6, B) at position 3 also gets written, but in a *value* column, which a key-valued query never selects.

**When it fails.** On size, not correctness. The state is a ${2V \times V}$ matrix: billions of entries for a 50,000-token vocabulary.

## Step two: compress the cabinet with random projections

**The problem.** We need the same behavior with $D$ and $N$ far smaller than $V$.

**Analogy.** Replace drawers with fingerprints. Give every token a random code of length $D$, then a shorter code of length $N$ for keys. Random high-dimensional codes are almost orthogonal, so a query's fingerprint matches its own key strongly and every other key weakly. Matching becomes approximate, which is exactly how a hash table trades space for a small collision rate. The same near-orthogonality trick is what lets networks pack many features into few dimensions, the idea behind [superposition](/blog/machine-learning/ai-interpretability/what-is-superposition).

**Mechanism.** Theorem 3.2 keeps the circuit wiring and replaces the identities with two matrices: a random embedding $E \in \mathbb{R}^{D \times V}$ and a further compression $F \in \mathbb{R}^{N \times D}$. Keys and queries are compressed twice, through $\tilde{E} \equiv FE \in \mathbb{R}^{N \times V}$. Values are compressed once, through $E$. The output becomes

$$
y_t = E^{\top} \sum_{\tau=0}^{t} (E x_\tau)\,(\tilde{E} x_{\tau-1})^{\top} (\tilde{E} x_t)
$$

Read it right to left. $\tilde{E}x_t$ hashes the query. Its inner product with each stored key hash $\tilde{E}x_{\tau-1}$ is near 1 for the match and near 0 otherwise. That weight multiplies the stored value code $Ex_\tau$, and $E^{\top}$ decodes the code back to vocabulary space.

**The math behind "near".** The Johnson-Lindenstrauss (JL) lemma says random projections to dimension $O(\log V / \varepsilon^2)$ preserve inner products among $V$ vectors up to error $\varepsilon$. Applied twice, with $D = O(\log V/\varepsilon_v^2)$ and $N = O(\log V/\varepsilon_k^2)$:

$$
(\tilde{E}x_{\tau-1})^{\top}(\tilde{E}x_t) \approx \delta_{x_{\tau-1},x_t} + O(\varepsilon_k), \qquad E^{\top}E x_\tau \approx x_\tau + O(\varepsilon_v)
$$

The matching fact contributes the right value plus $O(\varepsilon_v + \varepsilon_k)$. Each of the other $N_f - 1$ facts leaks a residue of size $O(\varepsilon_v \varepsilon_k)$. If those residues all pointed the same way, they would add to $O(N_f\varepsilon_v\varepsilon_k)$ and you would need $\sqrt{ND} = O(N_f \log V)$, which is quadratic in the number of facts. They point randomly, so they cancel down to $O(\sqrt{N_f}\varepsilon_v\varepsilon_k)$, and $ND = O(N_f \log V)$ suffices with high probability.

Lemma 4.1 makes the worst-case version concrete: with $D = 4\log V/\varepsilon_v^2$ and $N = 4\log V/\varepsilon_k^2$, AR is solved perfectly whenever $\varepsilon_v + \varepsilon_k + 2N_f\varepsilon_v\varepsilon_k \lt 1/2$.

**When it fails.** When there are too many facts for the code length: every fact adds a residue to every readout, until a wrong entry outscores the right one.

## Opening the trained model: is this really what Mamba learned?

A construction that *can* solve the task proves nothing about what gradient descent finds, so the paper checks.

**The symmetry problem.** Weights are not unique. If $E$ and the input projection $P_{in}$ implement some map, then $P_{in}Q$ and $Q^{\top}E$ implement the same map for any orthogonal $Q$. So you cannot look for the designed matrices inside a trained model. You need quantities that survive every such rotation.

**The invariant operators.** The authors multiply through all the linear pieces to get two net operators that any equivalent circuit must share. With $\xi_t = (x_{t-1}, x_t)$ the token pair at step $t$, the model output is exactly

$$
y_t = \sum_{\tau=0}^{t} G_{vv}\, \xi_\tau\, \xi_\tau^{\top} G_{kq}\, \xi_t
$$

$G_{kq}$ is the key-query matcher and $G_{vv}$ the value reader. The theory predicts a specific block structure: $G_{kq}$ should be nonzero only in the block that compares the *current* token at the query step with the *previous* token at the stored step, and $G_{vv}$ only in the block that reads the stored step's current token. In trained linear models, that is what the paper's appendix Figure 15 shows: every other block is near zero. The nonzero blocks are not plain identities: they carry structure that suppresses off-fact pairs, which matters for the scaling constants below.

**The hash table, decompressed.** The cleanest picture is the state itself. The ideal circuit's state, projected to its value half, is a $V \times V$ table $H_t = \sum_n v_n k_n^{\top}$: a 1 wherever a fact exists. The trained model's state $H'_t$ is a $D \times N$ matrix of compressed codes that looks like noise. Projecting it back through the invariant operators gives $H''_t$, and $H''_t \approx H_t$.

![Figure 3 from Koren et al. (2026): the ideal key-value table (left), the trained model's compressed hidden state (middle), and that state decompressed back to vocabulary space (right), which recovers the facts.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-fig3.webp)

This is the evidence I find most persuasive. A competing construction (Huang et al., 2025) stores each value in one dedicated key column, so decoding the value side alone would recover the table. It does not: both sides must be decompressed, meaning keys are spread across all $N$ state columns, the signature of the double-JL circuit.

**The convolution is load-bearing.** The theory says the Conv1D does copy-and-shift. The authors confirm it in the invariant operators (values copied on the main diagonal, keys shifted to the second diagonal) and then by ablation. They remove one component at a time from a one-layer Mamba on MQAR with $V = 128$, 16 facts, $D = 64$, $N = 16$, five seeds each:

![Circuit minimality ablation from the paper's Table 8: removing state decay, the gate and the post-convolution activation leaves recall perfect, while removing the convolution drops accuracy to the chance level of guessing among 16 stored values.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-4.webp)

Accuracy stays at 1.00 through every removal until the convolution width goes from 2 to 1. Then it falls to 0.06, and the paper explains why that number and not zero: without the shift the state still holds the bag of values, so the model guesses among $N_f = 16$ of them, and ${1/16} \approx 0.06$. A failure with a predictable floor is a failure you understand.

## From circuit to scaling law

**The problem.** The JL argument gives orders of magnitude, but adding error terms worst-case is too pessimistic. Some noise terms have opposite signs. To predict an actual accuracy, you need the distribution of the readout.

**Analogy.** Recall is a race. The correct vocabulary entry's score lands near 1. The other $V - 1$ entries land near 0. Each score carries Gaussian noise of the same width $\sigma$. You win if the correct score beats the *loudest* of the wrong ones, and with a thousand wrong entries, the loudest one is not near zero.

**Mechanism.** Write the readout for vocabulary entry $i$ as signal plus a sum of many small cross terms. By the central limit theorem each coordinate is roughly normal. For a trained model that ignores non-key-value pairs (the selectivity found in $G_{kq}$), the paper derives a noise variance per readout coordinate of

$$
\sigma^2 = \frac{N_{kv}}{ND}
$$

where $N_{kv}$ is the number of key-value pairs written before the query. For AR that is $N_f$. The maximum of $V-1$ standard Gaussians concentrates near $\sqrt{2\log V}$ (natural log). Success means the correct score, about ${1}$, beats about $\sigma\sqrt{2\log V}$. Dividing by $\sigma$ gives the law. With a first-order correction for finite $N_f$ (Remark 4.3), the unified form is

$$
p_{\text{recall}} \approx \Phi\!\left(\sqrt{\frac{ND}{aN_f + N}} - \sqrt{2\log V}\right)
$$

$\Phi$ is the standard normal CDF. The constant $a$ is 1 for AR. For MQAR it is about ${5/4}$, because later queries also see the padding pairs in the query section, which add on average one key-value pair per four tokens. The appendix gives $a$ for a hand-designed model too: 2 for AR and 3 for MQAR, worse than what training finds, because the designed model does not suppress off-fact pairs.

![The readout race behind the scaling law: the correct entry's score is a bell centered at 1, the wrong entries' scores are a bell centered at 0, and recall succeeds when the correct entry clears the typical loudest wrong entry.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-2.webp)

**Worked example (author-computed).** Take AR with $N = 16$, $D = 64$, $N_f = 16$, $V = 1024$. Using the finite-$N_f$ form, $\sigma^2 = (N_f + N)/(ND) = 32/1024$, so $\sigma \approx 0.18$. The noise ceiling is $\sqrt{2\ln 1024} \approx 3.72$ noise widths, which is ${0.66}$ in score units. The correct score sits ${1/\sigma \approx 5.66}$ widths above zero, a margin of ${5.66 - 3.72 = 1.94}$ widths. So $p \approx \Phi(1.94) \approx 0.97$. Halve $D$ to 32 and the margin shrinks to about ${0.28}$, giving $p \approx 0.61$.

**In words.** Recall depends roughly on the product $ND$. Double the facts and you need double the state; double the vocabulary and you pay little, through $\sqrt{\log V}$. The transition is sharp because $\Phi$ is steep.

![Predicted recall versus embedding size at a fixed state size of 16, for a single query and for many queries, computed by the author from the paper's formula: accuracy swings from failure to near-perfect over a narrow band of D.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-3.webp)

## The lower bound: this is close to optimal

An upper bound alone would leave room for a cleverer circuit. Lemma 4.5 closes the gap with an argument that does not care about Mamba at all. A context of $N_f$ facts carries $N_f\log_2(V/2)$ bits about the values. A state of $S$ numbers at $b$ bits each can hold at most $bS$ bits. Since any query might be asked, all values must be recoverable from the state, and Fano's inequality turns that into

$$
bS \;\ge\; (1-\delta)\,N_f\log_2\frac{V}{2} - 1
$$

for success probability above ${1-\delta}$. For a one-layer Mamba, $S = 2ND$, so at fixed precision $ND = \Omega(N_f\log V)$. The hash circuit achieves $O(N_f\log V)$. Up to constants and precision, the learned algorithm is as memory-efficient as any fixed-state recurrent model can be on this task.

The paper lays out the full ladder of guarantees:

| level | requirement | case |
| --- | --- | --- |
| Ideal non-compressive circuit | $N = D = V$ | worst case, exact |
| Hash circuit, all errors aligned | $\sqrt{ND} = O(N_f\log V)$ | worst case, exact |
| Hash circuit, errors cancel | $ND = O(N_f\log V)$ | high probability |
| Any fixed-state recurrent model | $ND = \Omega(N_f\log V)$ | high probability, lower bound |

## Does the law match trained models?

The authors train hundreds of small single-layer models over grids of $D$ and $N$ and plot accuracy as color. Then they replot every grid point against the single variable $x = \sqrt{ND/(aN_f + N)}$.

![Figure 1 from Koren et al. (2026): top, recall accuracy of trained Mamba over embedding size and state size; bottom, the same accuracies collapsed onto the theoretical curve, for a linear model on AR, a linear model on MQAR, and the full model on MQAR (V = 1024, 16 facts).](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-fig1.webp)

The collapse is the headline: very different $(D, N)$ pairs land on the predicted S-curve, and the raw grids show the inverse $D$-$N$ tradeoff as hyperbola-like contours. The appendix repeats this across three regimes ($V$ of 1024 or 512, $N_f$ of 16 or 32) with the same constants.

Three further checks:

| experiment | setting | result |
| --- | --- | --- |
| Full nonlinear Mamba | MQAR, same grids | same curve with $a_{\text{full}} \approx \tfrac{1}{2}a_{\text{linear}}$, fitted heuristically |
| Large vocabulary, long context | $D = 150$, $N = 75$, $V$ from 1,000 to 50,000, $L$ from 1,000 to 4,000 | trend matches; fitted slopes 1.18 to 1.56 against a theoretical 1 |
| Pretrained Mamba-2, zero-shot | 370M to 2.7B, natural-language key=value lists | accuracy decays with number of facts at every size; largest model best |

Gating and nonlinearities roughly halve the noise constant in the full model without changing the law's shape. The authors read this, carefully labeled a hypothesis, as $N$ and $D$ remaining the binding constraint.

## Depth multiplies the state; only some heads help

**Depth.** Stack $\Lambda$ layers with residual connections and each layer runs its own recall, adding its estimate to the residual stream. The noise averages out across layers in exactly the way a bigger state would. Theorem 4.6 says the law holds with $N$ replaced by an effective state size $N_{\text{eff}} = \Lambda N$:

$$
p_{\text{recall}} \approx \Phi\!\left(\sqrt{\frac{\Lambda N D}{aN_f + \Lambda N}} - \sqrt{2\log V}\right)
$$

The experiment is striking in its specificity. MQAR accuracy is about 0.38 at $(N, \Lambda)$ of $(12, 1)$, $(6, 2)$, $(4, 3)$ and $(3, 4)$, all with $N_{\text{eff}} = 12$.

![Figure 4 from Koren et al. (2026): multi-layer recall. Left, accuracy over state size and number of layers shows the inverse relation; right, all points collapse onto one curve in the effective state size.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-fig4.webp)

The appendix adds a nice twist on why depth is not *only* more state. When a key repeats with a new value and the model must return the latest one, a single layer scores about ${1/N_k}$ for $N_k$ repetitions: it blends every value written for that key. Two layers fix it. The first layer reads the stale value, and the second writes in the difference, overwriting instead of blending.

**Heads.** Mamba-2 splits the SSM into $M$ heads and can share the value stream $\hat{x}$, the key projection $B$ or the query projection $C$ across heads, mirroring multi-query and multi-key attention. Holding $D$ fixed, Theorem 4.7 predicts the ordering

$$
p_{\text{MQA}} = p_{\text{MKA}} \;\le\; p_{\text{single}} = p_{\text{MVA}} \;\le\; p_{\text{MHA}}
$$

MVA, which shares $B$ and $C$, is just a single head reorganized. MQA and MKA force heads to share compressed values, which hurts. Only MHA, with separate keys and queries per head, grows the effective state, at the cost of more parameters.

![Figure 5 from Koren et al. (2026): MQAR accuracy over per-head state size and number of heads for the four multi-head patterns. MVA matches a single head, MQA and MKA are weaker, and only MHA improves.](/imgs/blogs/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via-fig5.webp)

This matches Mamba-2's own perplexity ablations, where MQA and MKA were worse than MVA, the pattern that shipped. One matching ordering is a good sign, though a small sample.

## What is strong, what is shaky

**Strong.**

- **Mechanism and theory constrain each other.** The law is derived from the reverse-engineered circuit, not fitted afterwards, and the double-decompression test discriminates between rival circuits.
- **Symmetry handled properly.** Rotation-invariant operators avoid finding "the weights we expected" in a basis the model never had reason to use.
- **Bounds that meet.** An achievable rate plus a matching information-theoretic lower bound is rare in interpretability work.
- **Cheap to reproduce.** About 10 GPU-days total, code released.

**Shaky.**

- **Best-of-seeds.** Every grid point reports the best of 3 to 5 seeds. The authors justify it (they measure whether a solution exists) and show per-seed grids, but near the capacity boundary it inflates accuracy relative to a typical run.
- **The full model needs a fudge factor.** $a_{\text{full}} \approx \tfrac{1}{2}a_{\text{linear}}$ is fitted by hand. The law's shape transfers; its constant does not, yet.
- **Slopes off at scale.** On the large-vocabulary experiment, the inverse-normal collapse has slopes of 1.18 to 1.56 against a predicted 1. The paper attributes this to approximation, but a 56 percent slope error is not a rounding detail, and this is the regime real vocabularies live in.
- **Regime of the main theorem.** Theorem 4.2 assumes many facts relative to $N$ and $D$, yet the experiments solve 16 facts with configurations like $N = 32$, $D = 64$. What fits is the corrected Remark 4.3, which rests on a linearization.
- **Synthetic to language is open.** The pretrained Mamba-2 test shows only the qualitative trend, and the smaller models are not even ordered by size.

**What is missing.** A study of how state decay shortens the fact horizon at longer contexts (the ablation shows decay is unnecessary at this length, not harmless at longer ones), and a comparison with delta-rule models that overwrite rather than accumulate.

**What would change my mind.** If a full Mamba at realistic vocabulary sizes needed a different functional form, not just a different $a$, I would read the hash circuit as a toy-model phenomenon. The same goes if double decompression failed on a full gated model.

## Where this fits

Mechanistic work usually stops at the circuit; scaling-law work usually fits curves without one. Here the circuit *is* the derivation of the curve. For anyone sizing a recurrent or hybrid model, the message is blunt: state memory grows linearly with the facts you expect it to hold, and depth or full multi-head SSMs are just cheaper ways to buy that state. For a geometric comparison of Mamba and transformers, see the [representation geometry post](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor).

## References

- Koren, Ben-Kish, Giryes, Wolf, Zimerman. "On the Recall Scaling Laws in Mamba: A Theoretical and Mechanistic Study via Hashing." NeurIPS 2026. arXiv v2: [https://arxiv.org/abs/2609.07681](https://arxiv.org/abs/2609.07681). NeurIPS page: [https://neurips.cc/virtual/2026/poster/155580](https://neurips.cc/virtual/2026/poster/155580)
- Code: [https://github.com/yuvalko1/mamba-recall-scaling-laws](https://github.com/yuvalko1/mamba-recall-scaling-laws)
- Arora et al. "Zoology: Measuring and Improving Recall in Efficient Language Models." ICLR 2024 (the MQAR benchmark).
- Huang et al. "Understanding Input Selectivity in Mamba: Impact on Approximation Power, Memorization, and Associative Recall Capacity." arXiv 2506.11891, 2025.
- Related on this site: [Mamba: selective state spaces](/blog/paper-reading/large-language-model/mamba-selective-state-spaces), [Mamba-2 and state space duality](/blog/paper-reading/large-language-model/mamba-2-state-space-duality), [What is superposition](/blog/machine-learning/ai-interpretability/what-is-superposition), [Representation geometry in SSMs and transformers](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor)
