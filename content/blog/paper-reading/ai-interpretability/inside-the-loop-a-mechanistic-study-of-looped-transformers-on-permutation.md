---
title: "Inside the Loop: does a looped transformer run an algorithm, or just fake a deeper one?"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How linear probes, a logit lens and activation patching on a permutation-walking task show looped transformers advancing one hop at a time, and where that evidence is thinner than it looks."
tags: ["paper-reading", "interpretability", "mechanistic-interpretability", "looped-transformers", "linear-probes", "activation-patching", "logit-lens", "multi-hop-reasoning", "weight-tying", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal"
  authors: "Magnus Sesodia, Juil Sock, Philip Torr, Christian Schroeder de Witt"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2610.24135"
---

> [!tldr]
> - A **looped transformer** reuses one block of layers many times. The open question is whether each pass does a fresh step of an algorithm, or whether the whole thing only imitates a deeper ordinary stack with fewer parameters.
> - The paper tests this on **permutation traversal**: follow ${H}$ hops around a cycle from a start node. Every intermediate node has a known right answer, so the hidden state can be checked layer by layer.
> - At learning rate 0.001, a 4-layer block looped 8 times solves the task in all five seeds. An untied 32-layer model with about eight times the parameters solves it in none.
> - Probes show the looped model reaching successive nodes a few layers apart, a **staircase**. The untied model that does learn (at a slower rate) exposes them only near the top.
> - The catch: the logit lens tracks every hop in only one seed per configuration, the task is synthetic, and the internal analysis covers only four grid configurations.

This post uses the arXiv version of the paper (2610.24135, v2, 16 November 2026), whose page footer marks it as a NeurIPS 2026 paper. Numbers come from the paper. Anything I computed myself is labelled as author-computed.

## The question: more depth, or a different kind of learner?

Some problems need many steps done in order. A model can buy those steps with more layers, which costs parameters, or with a longer chain of thought, which costs tokens at inference time. Looped transformers offer a third route: take a block of ${L}$ decoder layers and run it ${T}$ times, feeding its output back to its input.

The effective depth is then the number of layer evaluations on one forward pass,

$$
D_{\text{eff}} = L \times T .
$$

Here ${L}$ is the number of distinct layers in the block, ${T}$ is the number of iterations, and ${D_{\text{eff}}}$ is how many layer computations happen before the output head. The paper writes a model as ${L \times T}$, so "4×8" means a 4-layer block iterated 8 times.

The recent interest comes from larger systems such as Huginn and Ouro, and a string of work on [how to keep looped training stable](/blog/paper-reading/large-language-model/deeploop-depth-scaling-looped-transformers). The obvious benefit is storage. The less obvious claim is that weight tying biases training toward **iterative computation**: one update, learned once, applied repeatedly.

That claim has two competing explanations, and they predict different things:

- **The loop runs an algorithm.** Each iteration should advance the solution by some number of steps. The intermediate answers should appear in order, tied to iteration boundaries.
- **The loop simulates a deeper stack.** The model is just a compressed version of a ${D_{\text{eff}}}$-layer network. Intermediate answers need not line up with iterations at all.

Natural language is a poor test bed because nobody knows what the right intermediate state should be. The authors pick a task where everyone does.

## The task: walking a permutation

The task is called **DePO** (directed permutation traversal). It comes from the "physics of language models" line of synthetic tasks. A random permutation ${\pi}$ over ${N = 16}$ nodes is drawn from the single 16-cycles, which means following it from any node visits all 16 before returning. The model reads the edges in shuffled order, then a query with a start node ${s}$ and a hop count ${H}$. The answer is the node ${H}$ steps along the cycle:

$$
z_h = \pi^{h}(s), \qquad \text{answer} = z_H = \pi^{H}(s).
$$

The symbol ${z_h}$ is the **reference state** after ${h}$ hops. It is never supervised, but it is known exactly, and that is the whole trick.

![Permutation walk from node 3 taking four hops to node 9, with the shuffled edge list the model reads](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-1.webp)

The figure shows the paper's own example. Start at 3 and ask for 4 hops. The walk goes 3, 11, 6, 2, 9, so the answer is 9, and ${z_1 = 11}$, ${z_2 = 6}$, ${z_3 = 2}$ are the intermediate states. The model never sees those intermediate values as targets. If we can read them out of its hidden state anyway, it must be computing them.

Two details matter for reading the results later.

First, the cycle closes. Walking ${H}$ hops forward reaches the same node as walking ${N - H}$ hops backward. So no query needs more than ${\min(H, N-H) \le 8}$ sequential steps, and the authors analyse internal states only at ${H \le 8}$. For a longer-chain check they also train at ${N = 32}$, where any ${H \le 15}$ really takes ${H}$ steps.

Second, a seed "solves" the task only if it reaches 0.8 accuracy on **every** hop length from 1 to 15 at the final evaluation. That is a strict bar. It also explains a quirk: five queries share the edge list in each training prompt, and a model that just copies earlier answers would score about 0.36, so 0.8 is well above the shortcut.

## The two model families

Both families are small decoder-only transformers with width 256, 8 heads, RMSNorm, SwiGLU MLPs and rotary position embeddings. Neither uses adaptive halting, input re-injection or intermediate readouts. The difference is what fills the layer evaluations:

$$
\text{looped: } x^{(t)} = f_\theta\!\left(x^{(t-1)} + \tau_t\right), \qquad
\text{untied: } h^{(\ell)} = g_{\phi_\ell}\!\left(h^{(\ell-1)}\right).
$$

In the looped case, ${f_\theta}$ is one block of ${L}$ layers with shared parameters ${\theta}$, ${t}$ runs from 1 to ${T}$, and ${\tau_t}$ is a learned **iteration embedding** that tells the block which pass it is on. In the untied case, ${g_{\phi_\ell}}$ is layer number ${\ell}$ with its own parameters ${\phi_\ell}$, for ${\ell}$ from 1 to ${LT}$.

![A looped 4 by 8 model reuses four layer weights eight times, while the untied model uses 32 distinct layers](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-2.webp)

The comparison is at matched ${D_{\text{eff}}}$, so both do 32 layer evaluations per forward pass. But the 4×8 model has 3.22M parameters and the untied 32-layer model has 25.72M, about eight times more (the ratio 7.99 is author-computed). If depth were all that mattered, the untied model should be at least as good, since it has a much larger function class.

The two families are not identical apart from weight sharing. The looped model alone gets the iteration embeddings, and its attention and MLP output projections are zero-initialised. The untied models keep the default initialisation. Keep that in mind; I come back to it in the critique.

Training is standard: 100k steps of AdamW, peak learning rate 0.001 unless stated, next-token loss read only from the final layer, and a curriculum that holds ${H = 1}$ for 7k steps and then widens to ${H \le 15}$ by step 30k. Each configuration has five seeds.

## Finding 1: depth is necessary, not sufficient

The first experiment is a grid. Vary ${L}$ and ${T}$ so that several models share the same ${D_{\text{eff}}}$, and count how many of five seeds solve all 15 hop lengths.

![Figure 3 from Sesodia et al.: fraction of seeds that solve the task for each block size and iteration count](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-fig1.webp)

Read along a diagonal, where ${D_{\text{eff}}}$ is constant. At ${D_{\text{eff}} = 32}$, the looped 8×4 and 4×8 models solve it in all five seeds and 2×16 in four. The untied 32-layer model and the 16×2 model, which loops only twice, solve it in zero. At ${D_{\text{eff}} = 16}$ the pattern is weaker: 4×4 and 2×8 solve it in two of five seeds, while 8×2 and untied 16×1 never do.

Three facts fall out of the grid:

- **Depth has a floor.** No configuration at or below ${D_{\text{eff}} = 8}$ solves the task, looped or not.
- **The split matters.** At the same depth, loops with few iterations behave like the untied models. In the authors' words, no model looped fewer than three times solved the task.
- **It is not just slow training.** At rate 0.001, the untied 32-layer model's training loss moves by only 0.005 to 0.023 between step 30k and step 100k, so it has plateaued.

That last number is useful. It rules out the reading "give the untied model more steps". It does not rule out "give it different optimisation settings", which turns out to be the right objection.

### The learning-rate and supervision controls

The authors give the untied model two extra chances. This is the part of the paper I find most persuasive, because it tries to kill the headline.

![Seeds solved by looped 4 by 8 and untied 32-layer models at three learning rates, plus the untied model with an auxiliary loss](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-3.webp)

| Setting | Peak rate | Looped 4×8 | Untied 32-layer |
| --- | --- | --- | --- |
| ${N=16}$ | 0.001 | 5/5 | 0/5 |
| ${N=16}$ | 0.0003 | 5/5 | 4/5 |
| ${N=16}$ | 0.0001 | 1/5 | 1/5 |
| ${N=16}$, untied 16 layers | 0.0003 | not run | 1/5 |
| ${N=16}$, auxiliary loss | 0.001 | not run | 2/5 |
| ${N=32}$, deepest solved chain ${H^{\star}}$ per seed | 0.0003 | 6, 0, 1 | 1, 1, 1 |

The auxiliary loss adds the same next-token loss at the outputs of layers 8, 16 and 24 of the untied model, read through the shared final norm and unembedding, with a total weight of 0.3.

So the correct summary is narrower than "untied models cannot learn this". At the right learning rate, or with intermediate supervision, the untied model does learn it. At rate 0.0003 it solves in four seeds of five, with the looped model reaching the solution sooner on average (45k steps against 55k). What the looped model has is a **wider window**: it learns the task at a faster rate where the untied model fails.

The ${N = 32}$ row is a weaker claim than it looks. The looped model gets six hops in one seed, zero in another and one in the third. That is a single good seed against an untied model that never passes hop 1. It supports the direction, not the magnitude.

## How the authors look inside

Finding that one family learns more reliably says nothing about what either one computes. For that, the paper uses three tools, in increasing order of how strong the evidence is.

### Linear probes with a control

A **linear probe** is a small classifier that tries to read a property from a model's hidden vector. Here, for every layer depth ${\ell}$ and every hop ${h}$, a linear classifier tries to predict ${z_h}$ from the residual stream at the position just before the answer (the space after the question mark).

A raw probe accuracy can lie. A powerful enough probe can memorise a mapping that the model never used. So the authors use **selectivity**, following Hewitt and Liang: subtract the accuracy of a control probe trained on shuffled labels.

$$
S_{\ell,h} = \mathrm{Acc}_{\text{real}}(\ell, h) - \mathrm{Acc}_{\text{shuffled}}(\ell, h).
$$

${S_{\ell,h}}$ near 1 means the node ${z_h}$ is linearly readable at depth ${\ell}$, near 0 means it is not. A hop counts as **decodable** once ${S_{\ell,h} \ge 0.5}$, and the first such depth is its **onset**.

A worked example: chance for one of 16 nodes is about 0.0625. If the real probe gets 0.95 and the shuffled one 0.07, selectivity is 0.88, well over the threshold (the numbers are illustrative and author-computed). The paper reports that shuffled-label probes never exceed 0.19 in any cell, and that probes on an untrained looped model stay within 0.008 of chance.

Probes are fitted on 4,000 prompts and tested on 1,000 different prompts, so no permutation appears on both sides. One honest caveat from the appendix: several panels, including the two untied 0.001 maps and the auxiliary-loss map, use an earlier split by query row, where queries from one prompt can fall on both sides. That split could flatter the probe. It happens to flatter the models the paper is arguing against, which makes it less worrying.

### Logit lens

A probe shows that information **can** be read, not that the model reads it. The **logit lens** asks a sharper question: stop the loop after iteration ${t}$, apply the model's own final norm and unembedding, and see which node it would have written. No new parameters are trained, and at ${t = T}$ it reproduces the model's real answers.

### Activation patching

**Activation patching** is the causal test. Run the model on the prompt you care about, the **receiver**. Run it again on a **donor** prompt that has the same permutation but a different start node. After iteration ${t}$, copy the donor's hidden states at the readout position and the first answer digit into the receiver, then let the remaining iterations finish.

If those states really hold "where the walk is now", the receiver should carry on the donor's walk and write the donor's answer. An untrained model writes neither.

## Finding 2: the staircase

Now the main result. The heat maps show probe selectivity with layer depth on the x axis and reference hop on the y axis, for a 4-hop query.

![Figure 4 from Sesodia et al.: probe selectivity by layer and hop for the looped model and three untied variants](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-fig2.webp)

Four panels, one comparison:

- **(a) Looped 4×8, rate 0.001.** Nodes appear in order, a few layers apart, and the answer is readable by layer 16. That is a staircase.
- **(b) Untied, rate 0.001.** It does not solve the task (7.3% accuracy). Beyond the start node, at most one hop ever becomes decodable.
- **(c) Untied, rate 0.0003.** It solves the task, but nothing past the start is decodable for roughly the first 25 layers. Then all the intermediate nodes and the answer show up between layers 26 and 30.
- **(d) Untied with the auxiliary loss.** A staircase reappears, resembling the looped one, with uneven step sizes.

Here are the onsets for one seed of panels (a) and (c), taken from the paper's appendix table and redrawn as a line chart.

![First layer at which each hop becomes decodable, looped staircase against an untied model that crams all hops into the last layers](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-4.webp)

For seed 42 the looped onsets are layers 8, 11, 15 and 16 (hops 1, 2, 3 and answer). The untied onsets are 26, 28, 29 and 30. The looped gaps are 3, 4 and 1 layers, and the untied gaps are 2, 1 and 1 (author-computed). The looped model spreads its work out. The untied model does it in a sprint at the end.

In every looped seed probed at ${H = 4}$, the decodable hops appear in hop order. The untied model is messier. In Table A1 seed 43 reads hop 1 already at layer 17, and seed 44 reads the answer (layer 31) before hop 3 (layer 32). That is my observation from the table, not a claim the authors make.

Panel (d) is the one to remember. Supervising intermediate layers gives an untied model a similar internal picture. So weight tying is not the only way to get a staircase. It is a way to get one **without telling the model anything about the intermediate steps**.

## Finding 3: the loop budgets its iterations

If the loop runs an algorithm, how does it decide how many steps per iteration? The authors fix an 8-hop query and vary the budget: more iterations than hops (2×16), exactly as many (4×8), and fewer (8×4).

![Figure 5 from Sesodia et al.: first decodable iteration for each hop with extra, exact and too few loops](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-fig3.webp)

The diagonal grey line is one hop per iteration.

- **Extra loops (${T > H}$).** The 2×16 model advances about one hop per iteration in two of the three plotted seeds and finishes by iteration 12 of 16. No further hop appears in the spare iterations.
- **No slack (${T = H}$).** The 4×8 model roughly tracks the diagonal in all three seeds. It needs about two iterations for the first hop and later makes two hops inside one iteration, so it still finishes by iteration 8.
- **Loop deficit (${T \lt H}$).** The 8×4 model packs several hops into single iterations and reaches the answer in its fourth and last one.

So the loop does not execute a fixed one-hop-per-pass program. It learns a rate that fits its training budget. The authors note that running a hop-packing model for more iterations than it was trained with is untested.

Panel (c) deserves a closer look. Only two seeds are plotted, and one of them never makes hops 5, 6 and 7 decodable at all. In the other seed, the answer appears to become decodable slightly before hop 7, at least as the figure draws it. "Several hops per iteration" is supported, but the evidence in the deficit regime is thinner than in the other two.

## Finding 4: the model uses the staircase

Probes could be reading a by-product. The lens and the patching test this.

![Figure 6 from Sesodia et al.: logit lens probabilities, activation patching curves and a schematic of the patching experiment](/imgs/blogs/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation-fig4.webp)

**Lens (panel a).** In one 4×8 seed, stopping after iteration ${t}$ makes the head write the node of hop ${t}$. The paper quotes probability rising from 0.53 at hop 4 to 1.00 at hop 7. Note that the quoted range starts at hop 4: the cells for the first three hops are very faint in the figure.

A nice detail here: the head puts at most 0.10 of its probability on nodes the walk already passed, while a probe can still decode a passed node at half its peak selectivity for about two more iterations. The authors suggest the head reads only the current node from a stream that still remembers earlier ones.

**Patching (panels b and c).** The schematic in (c) is the best way to see the logic. The receiver starts at 3 and, unpatched, walks 4 hops to 9. The donor starts at 0, so after 2 hops its state sits at node 5. Copy that state into the receiver after iteration 2, and two more hops from 5 give 12, then 7. The model writes 7, the donor's answer.

The curves in (b) show the donor share reaching 1.00 once the patch lands after iteration 2 in two of three seeds, and after iteration 6 in the third. That third seed, seed 42, is the slow case. Between iterations 2 and 5 its donor share climbs only partway while the receiver's answer survives in a sizeable fraction. My reading, not the authors', is that in that seed part of the walk state is held outside the two patched positions until later.

The appendix adds two more checks. Seed 45 gives 0.97 donor answers after iteration 2 and at least 0.998 afterwards. Seed 46, which answers only 76% of 6-hop queries even without patching, gives 0.46 to 0.70. And when the donor has a **different** permutation, the node composed from both walks (as I read it, the donor's current position followed by the receiver's remaining edges) rises above chance in just one of five seeds, seed 42, reaching 0.19. So the patched state is mostly not a portable "current node" that the block then applies to whatever edge list is around.

## What the results do and do not show

Here is the claim in its strongest defensible form, in my words:

> On this task, under one training recipe, weight-tied models learn to reach intermediate nodes progressively across iterations without being told to, and their final answer depends causally on the states at specific positions. Untied models of the same depth need a slower learning rate or explicit supervision.

That is a real result, with better controls than most: selectivity, prompt-disjoint splits, an untrained model and a learning-rate sweep that weakens the authors' own headline.

### Where it is strong

The **ground truth** design is the best idea in the paper. Because every ${z_h}$ is known, "is there a chain?" turns into a measurable question instead of a story told over heat maps. Compare this with probing on [continuous chain-of-thought methods](/blog/paper-reading/ai-interpretability/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach), where the intermediate target is much harder to define.

It also offers a reason why lens-based work on Huginn-3.5B found little evidence of a per-iteration chain: here too the lens tracks every hop in only one seed per iteration budget, while probes find every hop in most seeds at ${H=4}$.

### Where it is weak

- **The lens is seed-fragile.** In the other seeds the head writes only the answer and gives passed nodes almost no probability. "The model can read the staircase with its own head" is true for some seeds, not as a rule.
- **The comparison is not only weight tying.** Looped models add iteration embeddings and zero-initialised output projections. The paper does ablate the embedding, and three of four seeds still solve without it, against five of five with it. It does not ablate the zero-initialisation on the untied side, so part of the learning-rate tolerance could come from initialisation rather than sharing.
- **Probes read one position.** The readout position is chosen because it predicts the answer's first digit. A state held elsewhere in the sequence would look absent, which may explain some "never decodable" markers.
- **Only four configurations are probed.** The grid has many cells, and the internal story is told from four of them.
- **One small synthetic task.** Models top out near 26M parameters, every layer is looped, and there is no prelude or coda of the kind large looped models use. The authors say all of this themselves.
- **Linear decodability is not an algorithm.** Ordering plus patching shows that states along the walk matter. It does not show which attention heads move the pointer. The paper does not do circuit analysis. A related warning about what probes can pick up is in [this analysis of probes and task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).

### The missing ablation

I would want the untied 32-layer model trained with the looped model's zero-initialised output projections, at rate 0.001, over five seeds. If it starts solving the task, the "weight tying steers training toward iteration" claim shrinks to "a certain initialisation makes deep stacks trainable here". If it still fails, the case for tying gets much stronger. I would also like to see the probe staircase at a second token position, to check that the "never" markers are not an artefact of where the probe looks.

### What would change my mind

Two results would. First, if a sweep of the untied model over learning rate, warm-up and initialisation produced staircases without any auxiliary loss, I would stop treating the staircase as a property of looping. Second, if on a task mixing retrieval with computation, the looped model's intermediate states stopped appearing in order, I would read the DePO result as a property of this very clean task, not of looped transformers.

## What to take away for your own work

- **Depth split matters.** At matched ${D_{\text{eff}}}$, looping twice behaved like not looping at all.
- **Iteration count is baked in at training time.** Do not assume a trained loop extrapolates to more passes.
- **Tune the baseline.** At rate 0.001 the untied model looked hopeless. At 0.0003 it solved four of five seeds.
- **Treat a logit-lens null as weak evidence.** Here the lens usually missed a staircase that probes found.

For what looping costs and buys in a much larger model, see [Elastic Latent Recurrence](/blog/paper-reading/large-language-model/elastic-latent-recurrence).

## References

- Sesodia, M., Sock, J., Torr, P., Schroeder de Witt, C. "Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal." NeurIPS 2026. [arXiv:2610.24135](https://arxiv.org/abs/2610.24135), [venue page](https://neurips.cc/virtual/2026/poster/150577).
- Code: [github.com/magnus-sesodia/insidetheloop](https://github.com/magnus-sesodia/insidetheloop).
- Hewitt, J., Liang, P. "Designing and Interpreting Probes with Control Tasks." EMNLP 2019.
- On this site: [DeepLoop and residual scaling in looped Transformers](/blog/paper-reading/large-language-model/deeploop-depth-scaling-looped-transformers), [Elastic Latent Recurrence](/blog/paper-reading/large-language-model/elastic-latent-recurrence), [Probing and steering latent reasoning](/blog/paper-reading/ai-interpretability/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach).
