---
title: "Emergence of Superposition: how a transformer learns to hold several reasoning paths at once"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why training on a single demonstrated path can still teach a continuous chain of thought to keep many paths alive: one attention strength, a gradient that switches itself off, and the gaps the theorem leaves open."
tags: ["paper-reading", "chain-of-thought", "latent-reasoning", "coconut", "superposition", "training-dynamics", "transformers", "mechanistic-interpretability", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Emergence of Superposition: Unveiling the Training Dynamics of Chain of Continuous Thought"
  authors: "Hanlin Zhu, Shibo Hao, Zhiting Hu, Jiantao Jiao, Stuart Russell, Yuandong Tian"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2509.23365"
---

> [!tldr]
> - A continuous chain of thought feeds a hidden vector back into the model instead of a sampled token, so the vector can encode several candidate reasoning paths at once.
> - The paper asks why gradient descent would ever learn that, when each training example shows only one path. Its answer, for a two-layer linear-attention model on graph reachability, is that the key attention strength stops growing at a finite value.
> - A loss that rewards every reachable node drives the same strength to infinity. A loss that rewards one demonstrated node usually does not.
> - Experiments on a GPT-2-style two-layer model (96.2% test accuracy) show the saturation. They also show the divergent variant scoring higher, which the paper does not discuss.
> - I read arXiv version 3 (1 March 2026), which carries the ICLR 2026 conference header.

A chain of thought written in tokens has to commit. At every step the model samples one word, and the other options are gone. If the problem is a search through a graph and the first branch is wrong, the model needs either foresight or backtracking.

Chain of continuous thought (the Coconut method of Hao et al.) removes that bottleneck. The model's last hidden vector is appended back to its own input, with no projection to the vocabulary in between. A vector can be a weighted mixture of several node embeddings, so one "thought" can mean "I might be at A, or B, or C".

That mixture is what the authors call **superposition**. It is a different use of the word from [feature superposition](/blog/machine-learning/ai-interpretability/what-is-superposition), where a network packs more features than it has dimensions. Here the question is about a single reasoning step holding several hypotheses.

An earlier paper (Zhu et al., 2025) hand-built transformer weights that do this. This one asks whether training finds them.

## The task: can the root reach one of two nodes?

The setting is directed graph reachability. The prompt lists the edges of a graph, then two candidate destination nodes, then a root node. Exactly one candidate is reachable from the root, and the model must say which.

Each edge is written as three tokens: source node, target node, and an edge marker. The demonstration used in training is one shortest path from the root to the correct candidate. Training is staged: at stage $c+1$ the model generates $c$ thoughts with no loss on them, and is then supervised on the next one.

Two skills could solve the task. **Global planning** reads the whole graph and picks the right path. **Local search** only answers "what is one edge away from where I am?".

A discrete chain needs the first. A continuous one can get by with the second, by running breadth-first search inside a vector.

![Three panels from the paper: a graph whose first continuous thought encodes the nodes one step from the root, a one-step expansion by local search, and the second thought encoding everything within two steps](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-fig1.webp)

*Figure 2a of Zhu et al. (2026): the thought at step one holds the nodes one hop from the root, and a single strength parameter controls the next hop.*

The strength of local search is one number, $\mu$, called the **index-matching logit**. Too small and the model cannot tell neighbours from strangers; too large and, under softmax attention, it bets everything on the best-connected node.

## Building the model down to one number

### Layer one: copying edges

**The problem.** To follow an edge, the model needs source and target in one place. In the prompt they sit at two different positions.

**The idea.** Think of each edge marker as an index card. The first layer writes the source on the left half of the card and the target on the right half.

**The mathematics.** The paper takes this copy step as already learned, citing earlier work on how copying forms. After layer one, the hidden state of the $i$-th edge marker and of the current thought are

$$h_i = E_s(s_i) + E_t(t_i), \qquad h_{[t_c]} = \frac{1}{\sqrt{K}} \sum_{v \in N_c} E(v).$$

Here $s_i$ and $t_i$ are the source and target of edge $i$. $E(v)$ is the embedding of node $v$, $E_s$ and $E_t$ map a node into a "source" slot and a "target" slot, and $N_c$ is the set of nodes reachable from the root within $c$ steps. $K$ is the size of $N_c$, so the $1/\sqrt{K}$ factor gives the thought unit length.

All these embeddings are assumed orthonormal, with $E_t$ equal to $E$ and $E_s$ living in a separate subspace. The same paragraph also assumes, by induction, that earlier stages already produce a uniform mixture over $N_c$. Keep that assumption in mind, because it returns later.

### Layer two: one linear attention head

**The problem.** A full two-layer transformer is too tangled to track through training.

**The mechanism.** The second layer is attention only, with no MLP. The attention is **linear**: each edge card gets a score, and the score multiplies the card directly, with no softmax across cards. The new thought is the old one plus the weighted sum of cards.

$$h_{[t_{c+1}]} = h_{[t_c]} + \sum_{i=1}^{m} \left(h_{[t_c]}^\top W h_i\right) h_i, \qquad W = \sum_{v} \mu_v \, E(v) E_s(v)^\top.$$

Here $m$ is the number of edges and $W$ is the attention weight matrix. The special form of $W$ says: compare the node IDs inside my thought with the node IDs in the source slot of each card, with strength $\mu_v$ for node $v$. Because of orthonormality, the score of edge $i$ is $\mu_{s_i}/\sqrt{K}$ if its source is in the thought, and zero otherwise.

![The paper's two-layer mechanism: edge markers hold copied source and target nodes, and the current thought attends to the edges whose source it has already explored](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-fig2.webp)

*Figure 2b of Zhu et al. (2026): the thought matches node IDs against the source slot of each edge and pulls in the target slot with strength $\mu$.*

The output logit of a node is its overlap with the new thought, $\xi_v = E(v)^\top h_{[t_{c+1}]}$. Working through the orthogonality gives a very small formula,

$$\xi_v = \frac{1}{\sqrt{K}} \Big( \mathbb{1}\{v \in N_c\} + \mu \, d_v \Big),$$

where $d_v$ counts the edges into $v$ whose source lies in $N_c$, and $\mathbb{1}$ is one when the condition holds and zero otherwise. This version already uses a single shared $\mu$, which the next step justifies.

### The symmetry trick: many parameters become one

**The problem.** There is one $\mu_v$ per node, and in the general form one for every pair of nodes. That is a large coupled system of differential equations.

**The idea.** Node names are arbitrary. If you shuffle the labels of a graph, the puzzle is unchanged, so training on all shufflings cannot prefer one label over another.

**The mechanism.** The loss is averaged over every permutation of the node labels, and all parameters start at zero. Symmetry then forces every diagonal weight to be the same value $\mu_1$ and every off-diagonal weight to be another, $\mu_2$. The authors set $\mu_2$ to zero to focus on the difference, leaving a single scalar $\mu$.

**Where it can fail.** Setting $\mu_2$ to zero is a simplification. In experiments the model does put some attention on non-matching edges.

## Two losses, two fates for the same number

With one scalar left, the question becomes: which training objective makes it stop growing? The paper compares two.

**Coconut-BFS** rewards the whole next frontier. The loss is minus the log of the total probability on all nodes in $N_{c+1}$. **Coconut** rewards only the next node $p_{c+1}$ on the one demonstrated path:

$$\ell^{\text{BFS}} = -\log \frac{\sum_{v \in N_{c+1}} e^{\xi_v}}{\sum_{v \in V} e^{\xi_v}}, \qquad \ell^{\text{coco}} = -\log \frac{e^{\xi_{p_{c+1}}}}{\sum_{v \in V} e^{\xi_v}}.$$

Here $V$ is the full node set. The first loss asks "put your mass anywhere legal". The second asks "put your mass on this particular legal node".

### Why the all-answers loss runs away

Under Coconut-BFS, every node outside $N_{c+1}$ has logit zero forever, while the new frontier nodes have logits that rise with $\mu$. Raising $\mu$ therefore always moves probability from illegal nodes to legal ones. There is never a reason to stop.

The paper's Lemma 5 turns this into a lower bound: $\mu(t)$ is at least a constant times $\ln(1 + \alpha n^{-3} e^{-2} t)$, where $t$ is training time, $\alpha$ the learning rate and $n$ the number of nodes. It grows slowly, but it has no ceiling.

### Why the one-answer loss stops

**The intuition.** A single demonstrated node is a noisy teacher in a useful way. Raising $\mu$ helps if the demonstrated node is well connected. It hurts if other frontier nodes are better connected, because their logits rise faster and take probability away from it.

**The mathematics.** Under gradient flow (gradient descent with an infinitesimal step), the paper derives

$$\dot{\mu}(t) = \frac{\alpha}{n\sqrt{K}} \Big( d^\star - F(\mu) \Big), \qquad F(\mu) = \frac{\sum_{u \in N_{c+1}} d_u \, e^{\xi_u}}{\sum_{u \in N_{c+1}} e^{\xi_u} + c_0}.$$

The symbol $\dot{\mu}$ is the rate of change of $\mu$. The target $d^\star$ is the in-degree of the demonstrated node, and $c_0 = n - |N_{c+1}|$ counts the nodes that are not yet reachable.

Read $F(\mu)$ as a question: "if I sample a node from my current prediction, how many incoming frontier edges will it have on average?". Training pushes $\mu$ until that average equals the in-degree of the node the teacher chose. It is the familiar moment-matching condition of softmax regression, applied to a one-parameter family.

**The guarantee.** $F$ is strictly increasing (a Cauchy-Schwarz argument on its derivative), starts at zero when $\mu$ is very negative, and approaches the largest in-degree $d_{\max}$ when $\mu$ is very large. So there are two cases:

| Demonstrated node | Fate of $\mu$ | What the paper states |
| --- | --- | --- |
| In-degree below the maximum, $d^\star \lt d_{\max}$ | Converges to the unique root of $F(\mu) = d^\star$ | Monotone, locally exponential convergence |
| In-degree equal to the maximum, $d^\star = d_{\max}$ | Diverges | At least logarithmic growth |

The sign matters too: the value $\mu$ settles at is positive only when $d^\star$ exceeds $F(0)$. If the teacher picks a node that is unusually poorly connected, the fixed point is negative, and the positivity needed by the next theorem is lost.

### A six-node instance, computed

The paper gives no numerical example, so here is one of mine. Take a root $r$ with edges to $a$ and $b$. Node $a$ points to $x$, node $b$ points to both $x$ and $y$, and a sixth node $z$ is isolated.

At the second step, $N_1 = \{r, a, b\}$, so $K = 3$, $c_0 = 1$, and the in-degrees are $a = 1$, $b = 1$, $x = 2$, $y = 1$, $r = 0$. Suppose the demonstrated path goes to $y$, so $d^\star = 1$ while $d_{\max} = 2$.

![A six-node toy graph showing each node's weight in the next continuous thought, with the node having two incoming edges weighted twice as heavily as the node with one](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-1.webp)

*Author-computed toy instance: weights of the next thought at the fixed point of the one-path loss.*

At initialisation $F(0) = 0.787$, which is below the target of one, so $\mu$ rises. I solved $F(\mu) = 1$ numerically and got $\mu^\star \approx 0.886$. Integrating the flow with $\alpha = 1$ gives $\mu$ of about 0.18 at time 10, 0.80 at time 100, and 0.886 by time 300.

If the demonstration goes to $x$ instead, the target equals the maximum of two. The same integration gives $\mu$ of about 1.04, 4.96, 9.47 and 13.56 at times 10, 100, 1000 and 10000. That is the logarithmic crawl in the second row of the table.

![A curve of the model's expected in-degree against attention strength: it crosses the target of one near 0.886 and only approaches the target of two](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-2.webp)

*Author-computed: training stops where the curve meets the teacher's in-degree, and never stops if the target sits on the ceiling.*

### What this means for the whole dataset

The theorem is stated for one graph, averaged over its relabellings. Real training mixes thousands of graphs. The following extension is mine, not the paper's.

If one shared $\mu$ serves every instance $i$, the gradients add:

$$\dot{\mu} \propto \sum_i w_i \Big( d^\star_i - F_i(\mu) \Big), \qquad w_i = \frac{1}{n_i \sqrt{K_i}}.$$

The sum of increasing functions is increasing, so there is a finite stopping point whenever the weighted average of $d^\star_i$ is below the weighted average of $d_{\max,i}$. A single instance whose teacher skips the best-connected node is enough to bound $\mu$. This suggests boundedness is the generic outcome on a mixed dataset, which makes the paper's claim stronger than its single-instance statement.

## From a bounded logit to superposition

Theorem 2 closes the loop for the thought-generation stage. Start from any positive mixture over $N_c$ with weights $\lambda_u$, on any graph, including graphs never seen in training. If $\mu$ is positive, the next thought projects onto node embeddings with coefficients

$$\beta_v = \underbrace{\lambda_v \, \mathbb{1}\{v \in N_c\}}_{\text{carryover}} + \underbrace{\mu \sum_{u \in N_c} \lambda_u \, \mathbb{1}\{(u \to v) \in E\}}_{\text{one-hop expansion}},$$

where $E$ is the edge set. Every node within $c+1$ steps gets strictly positive weight, and every other node gets exactly zero. That is one step of breadth-first search, performed by vector addition.

At the fixed point of the toy instance, the weights are 0.58 for the root, 1.09 for $a$ and $b$, 1.02 for $x$, 0.51 for $y$, and zero for $z$. Turn them into a probability distribution and you can see what boundedness buys at the output.

![Bar charts of decoding probability over six nodes at three attention strengths: lowest at zero strength, spread at the fixed point, and collapsed onto one node at strength five](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-3.webp)

*Author-computed: at the fixed point the mass stays spread; at strength five the demonstrated node $y$ is nearly erased.*

At $\mu = 0$ the new nodes $x$ and $y$ are no more likely than the unreachable $z$, at 0.120 each. At 0.886 the unreachable node drops to 0.076 while $x$ rises to 0.211. At $\mu = 5$, node $x$ takes 0.792 of the mass and $y$ falls to 0.044.

### What the strength does not control

Look again at $\beta_v$. Both $x$ and $y$ are new, so both get only the second term, and the ratio between them is two to one whatever positive value $\mu$ has. Under the linear attention actually analysed, $\mu$ sets the balance between new nodes and already-visited ones. It cannot change the ranking among new nodes.

The over-commitment story therefore lives in the softmax: in the output distribution used by the loss, and in a softmax-attention model that exponentiates scores. The paper's introduction of $\mu$ does mention softmax attention. The theorems do not analyse it, so I read "exploration versus exploitation" as a claim about the decoded probabilities rather than about the thought vector itself.

## The answer stage: two signals and a margin

Once the thoughts hold the reachable set, the model appends an answer token and must pick a candidate. The paper isolates two signals.

The **residual carryover**, with strength $\mu_A$, brings the final thought into the answer token. The **candidate lift**, with strength $\mu_R$, boosts both candidate nodes through the reasoning marker that copied them. A node's logit is then

$$\xi_v = \mu_A \, \lambda_v + \mu_R \, \mathbb{1}\{v \in \{c_1, c_2\}\},$$

with $c_1, c_2$ the candidates and $\lambda_v$ the weight of $v$ in the last thought. The correct candidate $c_\star$ is the only node that collects both terms.

The loss is cross-entropy on $c_\star$, and the data are linearly separable in the two features. Known results on the implicit bias of gradient flow (Soudry et al., 2018) then apply: the weights grow without bound while their direction converges to the maximum-margin one. The paper finds that direction in closed form,

$$\frac{\mu_R}{\mu_A} \to \lambda_\star + \Delta_{\text{train}},$$

where $\lambda_\star$ is the smallest weight any correct candidate had in training, and $\Delta_{\text{train}}$ is the largest amount by which some other reachable node outweighed it.

![A two-feature plot of node weight against candidate status, showing the correct candidate scoring 1.2 while both strongest competitors score 0.7](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-4.webp)

*Author-computed example with a correct-candidate weight of 0.5 and an overshoot of 0.2: the learned direction equalises the two hardest margins.*

The wrong candidate has lift but no weight, and another reachable node has weight but no lift. The ratio of 0.7 makes both lose by 0.5, the maximum-margin choice.

Unlike in the first stage, divergence here is harmless: there is one right answer.

### A gap between the theorem and its own forward pass

This observation is my reading of the printed equations. The loss and the proofs take the softmax over graph nodes only. The model's prediction rule, though, is an argmax over the whole vocabulary.

The forward pass also adds the answer token's own embedding, scaled by $\mu_A$, so the answer token has logit $\mu_A$. The correct candidate beats it only if $\mu_A \lambda_{c_\star} + \mu_R$ exceeds $\mu_A$, that is, if the limiting ratio exceeds $1 - \lambda_{c_\star}$. With sixteen equally weighted nodes, each weight is 0.25 and the overshoot is zero, so the candidate scores $0.5 \mu_A$ against $\mu_A$.

The repair is to restrict the argmax to graph nodes, as the loss does. A trained network would likely learn to suppress that token. It is still worth knowing that Theorem 3 holds over nodes, not over the vocabulary as written.

## What the experiments show

The model is a two-layer GPT-2-style decoder with width 768 and eight heads, trained from scratch with AdamW. Data: a subset of ProsQA with node indices randomly permuted: 14785 training and 419 test problems, about 23 nodes and 36 edges per graph, and solutions of 3.5 steps on average.

Training is staged, with 150 epochs for the first stage and 25 for each later one, 350 in total. Because $\mu$ is not a literal parameter in this network, the authors track a proxy: the second-layer attention logit on frontier edges minus the logit on other edges.

![Attention logit gap across training stages for the standard Coconut loss: it rises through stage one, levels off, and later stages reach a positive gap quickly](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-fig3.webp)

*Figure 3 of Zhu et al. (2026): the proxy for $\mu$ under the one-path loss saturates within stage one.*

The gap climbs steadily and levels off around 60 after roughly 125 epochs. In later stages it turns positive much faster, including for the third and fourth thoughts, which the authors call length generalisation. This is the shape Theorem 1 predicts, although by my reading of the plot the first-step curve later drifts between about 45 and 53.

The control is the all-answers loss, modified to reward only the new frontier so the model cannot win by always predicting the root.

![Attention logit gap under the modified breadth-first loss: the first-stage curve keeps climbing with no sign of levelling off](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-fig4.webp)

*Figure 5 of Zhu et al. (2026): under the frontier-wide loss the same proxy keeps growing through 150 epochs.*

Within stage one the curve grows much faster and reaches roughly 140 (read from the plot), as the theory says. It does not stay there: once later stages begin, the first-step gap falls back to around 50, close to the Coconut value. So the contrast is clear in stage one and much weaker afterwards. The authors note that later steps look closer and point to practical factors such as data mixing across stages.

For the answer stage, the proxies for $\mu_A$ and $\mu_R$ rise quickly and then plateau after about five epochs.

![Training curves for the residual carryover and candidate lift proxies, both rising and then levelling off within a few epochs](/imgs/blogs/emergence-of-superposition-unveiling-the-training-dynamics-of-chain-of-fig5.webp)

*Figure 4 of Zhu et al. (2026): both answer-stage signals grow at comparable rates, then stop.*

The theory says they should keep growing. The authors say so and suggest interaction with thought generation as the cause. I would add weight decay of $10^{-2}$ as a candidate, since it bounds any logit and the analysis has none.

### The numbers, side by side

| Setup | Test answer accuracy | Source |
| --- | --- | --- |
| Coconut, one demonstrated path | 96.2% | Section 5 |
| Frontier-wide loss variant | 99.0% | Appendix E.2 |
| Default in ablations (two layers, width 768) | 98.8% | Table 4 |
| Twelve layers, default schedule | 67.4% | Table 4 |
| Twelve layers, tuned schedule | 99.6% | Appendix F.1 |

The main text reports 96.2% for what looks like the configuration Table 4 lists at 98.8%, and I found no explanation. The loss whose logits diverge scores 99.0%, above both.

The theory argues that a bounded logit protects exploration, yet on this benchmark the unbounded one does not visibly hurt, at least for one reported run each.

## Critique

**What is strong.** The reduction is clean: the dynamics of superposition become a one-dimensional differential equation whose fixed point you can state in words. It explains why supervision that shows one path can produce a model that keeps many, and the control experiment tests the prediction.

**What is assumed rather than shown.**

- The first layer's copying is given. Only the second layer is trained in the theory.
- Each stage assumes the earlier thoughts are a uniform, normalised mixture. Theorem 2 shows the model produces a non-uniform and unnormalised one: in my toy instance the weights range from 0.51 to 1.09. The induction is therefore not closed, although the expansion theorem itself tolerates any positive weights.
- The produced thought also carries source-slot components from the edge cards. Projecting to node logits ignores them, but the assumed input for the next stage does not contain them.
- Attention is linear and the off-diagonal weight is zero.

**What is missing experimentally.** The plots show no error bars across seeds. The appendix does note that the candidate lift can take three routes (through the reasoning marker, straight from the answer token, or through the thoughts), so the network finds several circuits for the job the theory gives to one.

There is also no direct measurement of superposition in the two-layer model. The main evidence is a logit gap. Appendix Figure 8 shows inner products by node type in a four-layer model, which is closer to the claim.

**What would change my mind.** I would be convinced that boundedness is what makes superposition useful if an ablation clamped the frontier logit gap at several values and showed accuracy and the spread of the decoded thought peaking at a moderate value, across seeds. If clamping it very high left both unchanged, as the 99.0% result hints it might, then boundedness is a property of this loss rather than a requirement for parallel search.

## Practical takeaways

I would carry two things to other latent-reasoning models, with the caveat that the evidence is a toy task. Cross-entropy on one of several similar-looking next steps has a finite optimum that keeps the others alive. But if demonstrations always pick the most obvious branch, that brake disappears.

A follow-up would probe whether a thought's support matches the reachable frontier, as in work on [reading latent reasoning](/blog/paper-reading/ai-interpretability/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach).

## References

- Zhu, H., Hao, S., Hu, Z., Jiao, J., Russell, S., and Tian, Y. *Emergence of Superposition: Unveiling the Training Dynamics of Chain of Continuous Thought.* ICLR 2026. [arXiv:2509.23365](https://arxiv.org/abs/2509.23365) (version 3 used here); [conference poster page](https://iclr.cc/virtual/2026/poster/10007636).
- Zhu, H. et al. *Reasoning by Superposition: A Theoretical Perspective on Chain of Continuous Thought.* [arXiv:2505.12514](https://arxiv.org/abs/2505.12514), 2025. The hand-built construction this paper shows can be learned.
- Hao, S. et al. *Training Large Language Models to Reason in a Continuous Latent Space.* [arXiv:2412.06769](https://arxiv.org/abs/2412.06769), 2024. The Coconut method.
- Soudry, D. et al. *The Implicit Bias of Gradient Descent on Separable Data.* Journal of Machine Learning Research 19(70), 2018.
- On this site: [what is superposition](/blog/machine-learning/ai-interpretability/what-is-superposition), the other meaning of the word, and [superposition yields robust neural scaling](/blog/paper-reading/ai-interpretability/superposition-yields-robust-neural-scaling).
