---
title: "Deep Sequence Models Memorize Geometrically: Why a List of Edges Turns Into a Map"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A close reading of the ICML 2026 paper showing that Transformers and Mamba, trained only to memorize the edges of a graph, build embeddings that encode multi-hop distance, and that the usual explanations for why this happens all fail."
tags: ["paper-reading", "interpretability", "model-interpretation", "geometric-memory", "associative-memory", "node2vec", "spectral-bias", "implicit-reasoning", "representation-geometry", "grokking", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Deep sequence models tend to memorize geometrically; it is unclear why"
  authors: "Shahriar Noroozizadeh, Vaishnavh Nagarajan, Elan Rosenfeld, Sanjiv Kumar"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2510.26745"
---

> [!tldr]
> - **Claim.** When a sequence model memorizes atomic facts ("node 4 is next to node 127"), it does not only build a lookup table. It also arranges its embeddings so that nodes many hops apart, which never appeared together in training, sit at meaningful distances.
> - **Why it matters.** A chain of lookups that should be very hard to learn becomes one nearest-neighbor step. A 12-layer Transformer predicts the right branch among 10,000 for unseen leaves with 100% accuracy.
> - **Most surprising result.** The geometry appears even when the lookup table is expressible, faster to find and about as compact. The authors call this the memorization puzzle.
> - **Partial answer.** In a two-layer Node2Vec-style model, cross-entropy training filters out all but the top eigenvectors of the graph, with no bottleneck and no regularizer.
> - **Where it is thin.** Everything is symbolic graphs and small models trained from scratch. The two-layer analysis says nothing about why geometry *beats* the lookup in deeper models, and the authors say so.

![Figure 1 from Noroozizadeh et al. (2026): embeddings for four small graphs under associative memory with frozen embeddings (left), a Transformer with learned embeddings (middle) and a Node2Vec-style model (right)](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-fig1.webp)

Each row is a graph, and every model saw only its list of edges. On the left, embeddings are frozen, so the edges must live in the weights and the picture is a tangle. In the middle, the embeddings can train, and the Transformer draws the graph. On the right, a model with no room for a lookup table draws it more cleanly still.

I read the arXiv v3 PDF (18 May 2026), which carries the ICML 2026 header.

## The problem: what does "memorized" mean?

Ask an engineer how a network stores "the capital of France is Paris" and you usually hear a version of the key-value story. "France" is a key, "Paris" is a value, and some weight matrix maps one to the other. The keys themselves mean nothing.

That story, called **associative memory**, works well for disjoint facts. For facts that chain together it makes a sharp prediction. If the model stores only "A next to B" and "B next to C", then relating A to C takes two lookups, and relating A to something ten hops away takes ten.

The paper builds a task where chaining is required, where every known training aid is removed, and where the model succeeds anyway. Something other than a lookup must be stored.

The contributions are:

1. A clean reasoning task over memorized knowledge that succeeds without step-by-step supervision.
2. A definition of **geometric memory** as a competitor to associative memory.
3. Four refuted explanations for why geometry appears.
4. A partial account in a two-layer model, where a spectral bias arises from the cross-entropy loss alone.

## The path-star task: one hard token, no help

**Why this graph.** A path-star graph $G_{d,\ell}$ has a root with $d$ separate branches, each a path of length $\ell$. Bachmann and Nagarajan designed it in 2024 to break next-token learners. Given a leaf, output the path from root to leaf.

**Intuition.** Picture a metro hub with 10,000 lines leaving it. You are told the name of a terminus and asked which platform to go to first. Once you are on the right line, every later stop is trivial, because each station has one successor. All the difficulty sits in the first choice.

**Mechanism.** The model sees two kinds of examples from one fixed graph:

- **Edge memorization:** a node in, an adjacent node out. These cover every edge, in both directions.
- **Path finding:** a leaf in, the root-to-leaf path out. These cover 75% of the leaves. The rest are held out for testing.

The graph is never shown in the prompt. The model has to recall it from its weights.

![Worked example of the path-star task: edges seen in training, the leaf prompt 59, the target path 4, 1, 270, 8, 90, 59, and the loss mask that keeps only the first token after the root](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-1.webp)

**Worked example.** Take the paper's own test path, 4 → 1 → 270 → 8 → 90 → 59. The prompt is 59. Token 4 is the root, so it is always the same. Tokens 270 onward follow from the token just before them.

Only the token "1" is hard. A lookup-based model must walk backwards from 59 to 90, to 8, to 270, to 1, silently, before it emits anything.

Formally, the first hop is a composed function of the leaf:

$$
v_1 = \text{Pred}\big(\text{Pred}(\cdots \text{Pred}(v_{\text{leaf}}))\big) = \text{Pred}^{\ell}(v_{\text{leaf}})
$$

Here $v_{\text{leaf}}$ is the prompt node, $v_1$ is the first node after the root, and $\text{Pred}$ returns a node's predecessor on its path. The paper writes the exponent loosely as $\ell$. In the example above it is four.

**Why it should fail.** If only the final answer is graded, a search over compositions is a needle in a haystack. Every wrong chain scores equally badly, so the gradient carries no hint. The authors argue this should take time exponential in $\ell$.

They then strip out every aid that could soften it:

| Possible aid | How it is removed |
| --- | --- |
| Short paths first (a curriculum) | All paths have the same length |
| Supervision from later tokens | Loss applied to the first token only |
| Train and test sharing sub-paths | Paths are disjoint |
| Only two hops to compose | Up to 10-hop paths |

### It works anyway

| Graph | Chance | Transformer, first token only | Transformer, full path | Mamba, first token only | Mamba, full path |
| --- | --- | --- | --- | --- | --- |
| $G$ with $d = 5{,}000$, $\ell = 5$ | 0.02% | 100% | 100% | 100% | 100% |
| $G$ with $d = 10{,}000$, $\ell = 6$ | 0.01% | 100% | 100% | 100% | 100% |
| $G$ with $d = 10{,}000$, $\ell = 10$ | 0.01% | 57.16% | 40% | 64% | 80% |

These are held-out leaves, from Figures 3, 12 and 14. First-token-only and full-path figures come from separate training runs, so the second can exceed the first.

Compare the version where the graph is given in the prompt. There, the same kind of model stays at chance on tiny graphs: 50% with 2 branches, 10% with 10, and 0% with 20.

One more check matters. When later tokens do get a loss, perhaps their gradients teach the first one. If so, tokens should be learned from the leaf backwards. They are not: the order shows no such cascade, and the first-token-only run succeeds regardless.

## Two data structures for the same facts

**The problem.** We have a success that a lookup table cannot easily explain. So what else could the weights contain?

**Intuition.** Compare two ways of storing which towns are connected by road. One is a table listing every pair. The other is a map. Both answer "is A next to B?", but only the map lets you see that A and Z are on opposite coasts.

**The math.** Let $f(u)[v]$ be the logit, the raw score, that the model gives to next token $v$ after input $u$. In the associative form:

$$
f(u)[v] = \Phi(u)^\top W_{\text{assoc}}\, \Phi(v), \qquad W_{\text{assoc}} \approx \sum_{(u,v)\in E} \Phi(u)\,\Phi(v)^\top
$$

$\Phi(u) \in \mathbb{R}^m$ is the embedding of node $u$, $m$ is the model width, $E$ is the set of edges, and $W_{\text{assoc}}$ is an $m \times m$ matrix. The embeddings are random, so they are nearly orthogonal, and each one works as a unique key. The matrix is the adjacency matrix in rotated coordinates.

In the geometric form, the middle matrix disappears:

$$
f(u)[v] = \Phi_{\text{geom}}(u)^\top \Phi_{\text{geom}}(v)
$$

Now the embeddings must carry the information themselves. Two nodes score high because their vectors point the same way. The paper also counts looser versions, where a probe is needed to read the multi-hop information out.

![Two schematic panels: with random keys the leaf and first hop of a path are nearly orthogonal, while in the geometric layout each path's nodes share one direction and the answer is the closest first-hop vector](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-2.webp)

**Why this solves the task.** Suppose all nodes of path $i$ cluster around one direction $z_i$. Then the first hop is just the root's neighbor whose vector best matches the leaf's vector. A chain of $\ell$ hidden lookups has become a single comparison.

**Does the model do this?** Figure 4 of the paper checks it directly on a large graph.

![Figure 4 from Noroozizadeh et al. (2026): heatmap of cosine distance between the leaf embedding of path i and the first-hop embedding of path j, with a clear dark diagonal](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-fig2.webp)

Rows are leaves and columns are first hops. The dark diagonal says that each leaf is closest to the first hop of its *own* path. No training example ever pairs an unseen leaf with its first hop.

**When it fails.** Freeze the token embeddings at random values, so no map can form there, and train the same Transformer. After 50,000 epochs it does not learn the task. The authors call this preliminary evidence, which is fair, since a failed training run is not a proof.

### A tiny case you can check by hand

Take a cycle of 8 nodes. The adjacency table says 1 for neighbors and 0 for everyone else. Nodes 2 hops apart and 4 hops apart look identical.

Now place the nodes on a unit circle, 45 degrees apart. The dot product between two nodes $h$ hops apart is $\cos(45^\circ h)$:

![Two 8 by 8 grids for an 8-node cycle: the adjacency lookup with only zeros and ones, and the two-dimensional embedding whose dot products grade every pair by hop distance](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-3.webp)

- 1 hop: 0.71
- 2 hops: 0.00
- 3 hops: -0.71
- 4 hops: -1.00

Neighbors still score highest among the *other* nodes, so the edges are recoverable. As a free extra, every other pair is graded by distance. This is the "novel information" the paper means: a global fact that no single training example states.

## The memorization puzzle: four explanations that fail

Something must be *forcing* the map, surely. The authors test the usual suspects one at a time.

| Suspected cause | The test | Outcome |
| --- | --- | --- |
| The path-finding objective needs global structure | Train on edges only | Geometry still appears |
| The model cannot fit a lookup table | Freeze embeddings, train one middle layer | Lookup fits the data |
| The lookup is harder to find | Count gradient steps | Lookup is far faster |
| The lookup is less compact | Count bits and $\ell_2$ norm | About equal on these graphs |

### Supervision is not the cause

With edge examples alone, the leaf-to-first-hop diagonal survives. For the Transformer it is visibly fainter than before, and for Mamba it is stronger.

A second check starts from an edge-only model, then finetunes it on first tokens. Peak accuracy on unseen paths reaches 100%, 100% and 55% on the three graphs. There is a catch: the peak is momentary, and accuracy typically deteriorates quickly afterwards.

### Capacity and speed are not the cause

![Figure 6 from Noroozizadeh et al. (2026): on a tiny path-star graph, associative memorization reaches 100% within about two steps, while the geometric layout forms over hundreds of steps](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-fig3.webp)

The left plot freezes the embeddings and trains one wide matrix. It fits every edge in two gradient steps. The right plot lets the embeddings move, and the layout takes far longer to settle.

There is a simple reason for the gap. One gradient step on nearly orthogonal keys adds $\Phi(u)\Phi(v)^\top$ for each edge, which *is* the lookup table. The adjacency matrix is sitting on the surface of the data. A map has to be computed from it.

This is why the authors propose graph memorization as a minimal case of **grokking**: the data is fit early by a lookup, and the structured solution comes later.

### Compactness is not the cause

This is the most counterintuitive refutation. We expect a learned representation to be shorter than a table, because in most tasks the data has redundancy. A list of arbitrary edges has none.

$$
\text{bits}_{\text{assoc}} = |E| \log |V|, \qquad \text{bits}_{\text{geom}} = |V|\, m \log \Delta
$$

$|E|$ and $|V|$ count edges and nodes, $m$ is the embedding dimension, and $\Delta$ is how many distinct positions each dimension must resolve. The table scales with edges and the map scales with nodes. In a path-star or a cycle, those two counts are nearly equal.

**Worked numbers (my arithmetic, their formulas).** Take $d = 10{,}000$ branches and $\ell = 6$, with logs in base 2.

- Lookup: about $\log d + \log \ell = 13.3 + 2.6 = 15.9$ bits per node.
- Map squeezed into $\log d$ dimensions: about $\log d \times \log \ell = 13.3 \times 2.6 \approx 34$ bits per node.

Storing both edge directions doubles the lookup to about 32. So the map is not the shorter description here. By this count it is slightly longer.

**When this argument is weak.** It covers bits and $\ell_2$ norm on sparse graphs. A dense graph with many more edges than nodes would favor the map. The authors also leave open that a subtler measure, such as flatness of the loss, could break the tie.

## Where the map comes from: a spectral bias

To isolate the geometry, the authors remove the layer that could hold a lookup. What remains is an embedding matrix used at both input and output, trained with cross-entropy on edges. This is a one-hop Node2Vec model.

**Intuition.** Think of the graph as a drum. Its eigenvectors are its vibration patterns. The slow patterns vary gently from node to node, so nearby nodes move together. The fast ones flip sign between neighbors. A picture built from only the slowest patterns is a smooth map.

The most interesting slow patterns are the **Fiedler vectors**, the first non-constant ones. For a cycle they are a sine and a cosine, so plotting one against the other draws a circle.

### Why top eigenvectors mean "global"

Let $A$ be the adjacency matrix. The entries of $A^\ell$ count walks of length $\ell$. If $A$ has eigenvectors $e_k$ and eigenvalues $\lambda_k$, then:

$$
A^\ell = \sum_k \lambda_k^{\ell}\, e_k e_k^\top
$$

Raising eigenvalues to a power widens the gaps between their absolute sizes. After a few hops, the small ones fade. Among the smooth patterns, the slowest outlast the rest, so the top eigenvectors of the one-hop matrix carry most of the smooth part of a multi-hop matrix.

![Line chart for a 15-node cycle: the eigenvalue ratio raised to the number of hops stays at 1 for the Fiedler pair, falls to 0.21 by five hops for the second pair, and falls to 0.004 for the third](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-4.webp)

On a 15-node cycle, I computed decay relative to the Fiedler pair. At five hops the second pair is down to 0.21 and the third to 0.004. So the slowest smooth pair outlasts the next two.

Two other parts do not fade. The constant vector has 1.09 times the Fiedler eigenvalue, but it is the same at every node and says nothing about position. The most jagged pair has -1.07 times, so it grows while flipping sign at every hop. Taking powers does not remove that pair. The training rule below does.

### Why training keeps only those directions

Earlier theory gets this filtering from an outside pressure: a narrow bottleneck, a regularizer, or a multi-hop objective. Here the width is 100, far more than the number of nodes, and none of those pressures exists. The filtering happens anyway.

![Figure 7 from Noroozizadeh et al. (2026): for four tiny graphs, the graph's own eigenvalue spectrum in green against the learned embedding's projection onto each eigenvector in orange, which is concentrated on the first few](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-fig4.webp)

Green bars show the graph's own spectrum. Orange bars show what the embeddings use. On the cycle and the grid, the model keeps two directions and drops the rest, which is *more* selective than the spectrum itself.

The update rule explains how. Let $V \in \mathbb{R}^{n \times m}$ hold one embedding per node, for $n$ nodes. With learning rate $\eta$, one step is:

$$
\Delta V = \eta\, C V, \qquad C = (D^{-1}A - P) + (D^{-1}A - P)^\top
$$

$D$ is the diagonal matrix of node degrees, so $D^{-1}A$ is the true next-node distribution. $P = \text{softmax}(VV^\top)$, taken row by row, is the model's prediction. $C$ is the error between them, made symmetric.

Now follow it over time:

1. **Start.** Large random embeddings are nearly orthogonal, so each node predicts itself and $P \approx I$. That makes $C$ roughly the negative graph Laplacian, whose eigenvalues are zero or below.
2. **Shrink.** A negative eigenvalue multiplies that direction by a factor below 1 at each step. The most negative directions, the jagged ones, vanish first.
3. **Settle.** As embeddings overlap, $P$ spreads out and the eigenvalues of $C$ rise toward zero. The smooth directions reach zero first and freeze in place.

What survives is a set of smooth directions with zero gradient. Training longer removes *more* detail, so no early stopping is needed to get the low rank.

**When it fails.** The steps above are an "empirically informed intuition" with a partial, informal proof. It assumes that the eigenvectors stay fixed throughout training, an observation the authors call inexplicable. The exact solution and its convergence rate are left as an open question.

### Reproducing it in 20 lines

The two-layer claim is small enough to test, so I did. This is my own script and run, not the authors' code:

```python
import numpy as np
rng = np.random.default_rng(0)
n, m, eta = 15, 100, 0.05                   # 15-cycle, width far above n
A = np.zeros((n, n))
for i in range(n):
    A[i, (i + 1) % n] = A[i, (i - 1) % n] = 1
T = A / A.sum(1, keepdims=True)             # D^-1 A: target next-node distribution

def softmax(Z):
    Z = np.exp(Z - Z.max(1, keepdims=True))
    return Z / Z.sum(1, keepdims=True)

V = rng.normal(0, 0.1, (n, m))              # node embeddings, tied in and out
for step in range(2000):
    P = softmax(V @ V.T)
    C = (T - P) + (T - P).T                 # the coefficient matrix
    V += eta * C @ V

U = V / np.linalg.norm(V, axis=1, keepdims=True)
S = U @ U.T                                 # mean cosine by hop distance 0..7
print([round(float(np.mean([S[i, (i + h) % n] for i in range(n)])), 2) for h in range(8)])
# [1.0, 0.91, 0.67, 0.32, -0.09, -0.48, -0.79, -0.95]
```

The model saw only one-hop pairs. Its cosine similarity still falls smoothly all the way to the opposite side of the cycle. A perfect circle would give 0.91, 0.67, 0.31, -0.10, -0.50, -0.81, -0.98, so this is a circle plus a small constant offset.

The matrix is 100 columns wide, yet its effective rank came out as 3: the Fiedler pair and the constant vector. A larger initial scale (0.3 or 1.0) kept the Fiedler pair and only grew the constant part.

## What pushes the memory one way or the other

Deeper models hold both kinds of memory at once. The Transformer's maps in Figure 1 are rougher than Node2Vec's, and the authors conjecture that this is lookup-style storage mixed in.

To measure the mix, they use a **geometric margin**. Keep the embeddings, strip the middle layer down to a rescaling of each embedding direction, and ask whether true neighbors still outscore non-neighbors. A positive margin means the edges are readable from the embeddings.

![Bar chart of geometric margin on the cycle graph under seven training settings, one of them with self-edges added to the data, from -0.75 for unit-normal initialization with a small learning rate up to 11.99 with a large learning rate](/imgs/blogs/deep-sequence-models-tend-to-memorize-geometrically-it-is-unclear-why-5.webp)

Three lessons, all on a wide three-layer network and one cycle graph:

- **Initialization matters most.** With small GPT-style embeddings, the margin is positive with no regularizer at all (7.87). With large unit-normal embeddings and a small learning rate, the model settles on a pure lookup (-0.75).
- **Learning rate can rescue it.** Raising that same setup from 0.0001 to 0.1 moves the margin to 11.99.
- **Weight decay and dropout help but are not required.** They turn the lookup setting positive, to 2.97 and 9.03. The dropout run also used a ten times higher learning rate, so it is not a clean comparison.

### Zigzags and self-edges

Some models produce a jagged layout, where neighbors land far apart and two-hop nodes land close. This looks like failure, but it is still structure.

The cause is simple. In a tied dot-product model, a node's best match tends to be itself, because $\Phi(u)\cdot\Phi(u)$ is large. The data never says "4 follows 4", so that self-score is an error.

Models with enough freedom cancel it using the graph's *negative* eigenvectors, which alternate sign along a path. Add self-edges to the training set and the zigzag mostly goes away. The authors suggest this may explain why adding identity statements was found to help two-hop reasoning elsewhere.

## Critique

**What is strong.** The task design is excellent. Each escape route is closed on purpose, so the success carries information. The title states exactly how much is known. The results also repeat across Transformers, Mamba and plain networks.

**What is weak.**

- **The speed comparison mixes settings.** The two-step lookup uses learning rate 0.1. At that rate, the appendix says, the geometry does not form at all. The main text puts geometry at 100 steps, while the appendix says about 200. The conclusion likely holds, but the ratio is soft.
- **Edge-only evidence on the large graphs is thinner than the headline.** The Transformer heatmap is faint, and the finetuning success is a momentary peak. The clean edge-only maps come from tiny graphs.
- **The large task depends on reverse edges.** Train on forward edges only and full-path accuracy is 0% on all three graphs. The paper links this to the reversal curse and leaves the cause open.
- **"Headroom" is judged mostly by eye.** The claim that Node2Vec is *more* geometric than a Transformer rests on plots. A margin or spectrum score for both, on the same large graph, is the comparison I miss most.

**What does not transfer.** Real facts are not single-token nodes with uniformly sampled edges. Entities span several tokens, relations have types, and popularity is skewed. The authors list natural language as a highly non-trivial open question, and I would not cite this paper as evidence about pretrained LLMs.

**What would change my mind.** I would drop the "geometry explains the reasoning" reading if someone erased the path directions from a trained model's embeddings, kept the edge recall intact, and saw first-token accuracy hold. The heatmap and the frozen-embedding run point the right way, but that intervention is missing. In the other direction, one pretrained LLM finetuned on edge statements in plain English, showing the same diagonal, would make me believe the effect is general.

## Where it sits among related work

Two papers I covered earlier reach the same mechanism from text statistics. One shows that [months form a circle because co-occurrence depends only on distance](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations). The other shows that [taxonomies fall out of the co-occurrence spectrum](/blog/paper-reading/ai-interpretability/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o).

Both start from data with rich statistics. This paper removes the statistics, leaves bare edges, and finds that the top eigenvectors still win. That makes the bias look like a property of the learner as well as the data.

For the reverse-edge result, the closest companion is the work on [bilinear representations and the reversal curse](/blog/paper-reading/ai-interpretability/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed).

## What I would build with this

These are my extrapolations, not claims from the paper.

1. **A memory-type probe for finetuning.** Before injecting new facts into a model, compute the margin or the spectrum of the affected entity embeddings. A geometric store suggests that editing one fact will move its neighbors too.
2. **A self-edge ablation for knowledge finetuning.** Adding "X is X" statements is nearly free. The zigzag analysis predicts cleaner embeddings and better two-hop recall.
3. **An unlearning stress test.** If distance encodes facts that were never stated, deleting an edge from the data may leave it inferable from the map. Measure whether a "forgotten" edge can be recovered from its endpoints' other neighbors.

## References

1. Shahriar Noroozizadeh, Vaishnavh Nagarajan, Elan Rosenfeld, Sanjiv Kumar. [Deep sequence models tend to memorize geometrically; it is unclear why](https://arxiv.org/abs/2510.26745). ICML 2026 (arXiv:2510.26745v3).
2. Code: [github.com/shahriarnz14/geometric_memory](https://github.com/shahriarnz14/geometric_memory).
3. On this site: [Symmetry in language statistics shapes representation geometry](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations).
4. On this site: [Hierarchical concept geometry emerges from word co-occurrence](/blog/paper-reading/ai-interpretability/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o).
5. On this site: [Bilinear representation mitigates the reversal curse](/blog/paper-reading/ai-interpretability/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed).
