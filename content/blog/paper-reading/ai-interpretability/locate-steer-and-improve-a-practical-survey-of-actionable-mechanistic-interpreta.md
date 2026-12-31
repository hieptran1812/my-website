---
title: "Locate, Steer, and Improve: A Field Guide to Actionable Mechanistic Interpretability"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a 46-page survey turns mechanistic interpretability into a locate-then-intervene recipe, what each method actually computes, and what its own paper table says about how often anyone steers."
tags: ["paper-reading", "mechanistic-interpretability", "activation-steering", "sparse-autoencoders", "activation-patching", "circuit-discovery", "model-editing", "survey", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic Interpretability in Large Language Models"
  authors: "Hengyuan Zhang, Zhihao Zhang et al."
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.502/"
---

> [!tldr]
> - **What it claims.** Mechanistic interpretability (MI) should be run as an engineering loop: pick an internal object, **locate** the ones that matter, **steer** them, and measure whether alignment, capability or efficiency **improves**.
> - **What it gives you.** A vocabulary of objects, six localizing methods, three steering methods, and a table that tags more than ${200}$ papers by all three.
> - **The most useful surprise (my count, not theirs).** In that table, ${50}$ of ${213}$ rows have no steering method at all, so roughly a quarter of the "actionable" corpus stops at observation.
> - **Where it falls short.** It runs no experiments, it says which combinations are popular and not which work, and a few of its formulas and tags disagree with each other.

Most interpretability surveys answer the question "what is going on inside a transformer?". This one asks a more impatient question: once you know, what can you change?

The paper is by Hengyuan Zhang, Zhihao Zhang and about thirty co-authors, published in Findings of ACL 2026 (pages 10317–10362). I read the ACL Anthology PDF, all ${46}$ pages. Every number below comes from it unless I label it as my own computation.

![Figure 1 from Zhang et al. (2026): interpretable objects on the left, localizing and steering methods in the middle, applications on the right](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-fig1.webp)

That picture is the whole argument. Read it left to right: a set of things inside the model, a set of tools that find and change them, and a set of goals. The rest of the survey fills in the arrows.

## The problem the survey is solving

A large language model is a stack of matrix multiplications with no labels on it. When it refuses a harmless request or gets an addition wrong, the usual fix is external: more data, more fine-tuning, a longer prompt. Those fixes work, but they treat the model as a sealed box.

MI tries to open the box. The authors argue that earlier MI reviews mostly treat it as an observational science: they catalogue findings and stop. They name two gaps. Methods are not clearly categorized for practical use, and application coverage is too general to act on.

Their answer is a pipeline. An analogy helps: think of a mechanic with a misfiring engine. First decide which parts exist (objects), then find the faulty one (locate), then adjust or replace it (steer), then drive the car to see if it got better (improve).

The order matters. Steering without locating means changing things at random. Locating without steering gives you a diagram and no repair.

## The objects you can touch

Before locating anything you need names for the parts. The survey restricts itself to decoder-only transformers, the architecture behind most current language models.

Each token starts as an embedding vector. That vector then travels up through the layers as the **residual stream**, a running sum that every component reads from and adds to. The survey writes one layer as two updates:

$$x^{l,\text{mid}} = x^{l} + h^{l}_{\text{attn}}(x^{l}), \qquad x^{l+1} = x^{l,\text{mid}} + h^{l}_{\text{ffn}}(x^{l,\text{mid}})$$

Here $x^{l}$ is the residual state entering layer $l$, $h^{l}_{\text{attn}}$ is what the attention block adds, $x^{l,\text{mid}}$ is the state after attention, and $h^{l}_{\text{ffn}}$ is what the feed-forward network (FFN) adds. Normalization is left out for simplicity.

Because everything is added, you can ask what any single component contributed. That property is what makes most of the methods below possible.

**Attention heads** move information between token positions. Each head $h$ builds a score matrix

$$A^{l,h} = \text{softmax}\!\left(\frac{(x^{l}W_Q^{l,h})(x^{l}W_K^{l,h})^{\top}}{\sqrt{d_{\text{head}}}}\right)$$

where $W_Q$ and $W_K$ are the query and key projections, $d_{\text{head}}$ is the head width, and $A^{l,h}$ has one row and one column per token. The head then mixes value vectors using those weights.

**FFN neurons** work on each position separately. The survey follows the key-value reading of Geva and colleagues: a neuron has a key that detects a pattern and a value that gets written when the key fires. Its activation is $s^{l}$.

**Sparse autoencoder (SAE) features** are the one object that is not native to the model. A single neuron often fires for unrelated concepts, which is called polysemanticity. An SAE is a small side network that rewrites a dense state as a much wider, mostly zero code:

$$a = \sigma(x^{l}W_{\text{enc}} + b_{\text{enc}}), \qquad \hat{x}^{l} = aW_{\text{dec}} + b_{\text{dec}}, \qquad L = \lVert x^{l} - \hat{x}^{l} \rVert_2^2 + \lambda \lVert a \rVert_1$$

Here $a$ holds the feature activations, $\hat{x}^{l}$ is the reconstruction, $\sigma$ is the activation function, and $\lambda$ sets how hard sparsity is enforced. The appendix says the SAE width is usually ${16}$ to ${128}$ times the model width.

The last object is the **circuit**: a set of edges between the parts above that together carry out one behaviour.

## Six ways to locate

This is the diagnostic half. Each method produces a ranking or a map that tells you where to intervene.

| Method | Question it answers | Needs training? | Cost |
| --- | --- | --- | --- |
| Magnitude analysis | What is unusually large? | No | Low |
| Causal attribution | What changes the output if I change it? | No | One run per object |
| Gradient detection | What is the output most sensitive to? | No | Backward pass |
| Probing | What can be decoded from this vector? | Yes, a small classifier | Labels plus training |
| Vocabulary projection | Which words does this vector point at? | No | Very low |
| Circuit discovery | Which edges form the path? | No, or a replacement model | High |

### Magnitude analysis

The idea is to score every candidate with a simple function and keep the top ones:

$$s_j = \lVert o_j \rVert_p \quad \text{or} \quad s_j = \max_k \lvert (o_j)_k \rvert$$

Here $o_j$ is the $j$-th object (a weight row, an activation, a head output) and $s_j$ is its score. You take the top $k$ by $s_j$.

A tiny example: three head outputs have norms ${0.4}$, ${2.9}$ and ${0.7}$. The second head is your suspect. The survey also uses distances, such as $\lVert x^{l} - x^{l+1} \rVert$, where a near-zero value suggests a layer that does little and might be skipped.

It fails when large does not mean important. A big activation can be a constant offset that the next layer ignores. Magnitude is a filter, not evidence.

### Causal attribution

Causal attribution asks what happens to the output when you force an object to a different value:

$$\Delta F(o) = F\big(do(o \leftarrow \tilde{o})\big) - F$$

$F$ is a scalar output such as a target token's logit, and the $do$ operator means "overwrite $o$ with $\tilde{o}$ and let the rest of the computation run". A large $\lvert \Delta F \rvert$ marks $o$ as a mediator.

There are two common choices for $\tilde{o}$. **Ablation** sets the object to zero. **Patching** swaps in the value from a counterfactual input.

The classic example, which the survey reproduces in its appendix, is causal tracing from Meng and colleagues. Add noise to the embeddings of the subject "Space Needle", so the model stops predicting "Seattle". Then restore one clean hidden state at a time and see how much probability comes back.

![Figure 8 from Zhang et al. (2026), after Meng et al. (2022): a clean run, a corrupted run, and restoration heatmaps over layers and token positions](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-fig2.webp)

The heatmaps show two hot spots. An early site sits in the FFN layers at the subject tokens, and a late site sits in the attention layers at the final token. The reading is that the fact is retrieved early and carried to the output later.

The cost is the catch. The work grows linearly with the number of objects, and a modern model has millions of neurons.

### Gradient detection

Gradients are the cheap approximation. One backward pass scores everything at once:

$$s_j = \nabla_{o_j}F(x)^{\top} o_j$$

This is the first-order Taylor estimate of what you lose by removing $o_j$. $\nabla_{o_j}F$ is the slope of the output with respect to the object. The appendix writes the full expansion with its second-order remainder, which is exactly the error you accept.

That error can be severe. The figure below is my illustration with an S-shaped metric.

![A saturating curve from corrupted to clean input: the slope at the clean end predicts a change of 0.009 while the true change is 0.991](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-4.webp)

At the clean end the curve is flat, so the single gradient predicts almost no effect (${0.009}$ on these illustrative numbers). The real change is ${0.991}$. Integrated gradients fixes this by averaging the slope along the path from a baseline $o'_j$ to the actual value:

$$\text{IG}_k(o_j; o'_j) = (o_j - o'_j)_k \int_0^1 \frac{\partial F\big(o'_j + \alpha (o_j - o'_j)\big)}{\partial \gamma_k}\, d\alpha$$

Here $k$ indexes a coordinate, $\gamma$ is the point on the straight line between baseline and input, and $\alpha$ runs from ${0}$ to ${1}$. The attributions add up exactly to $F(o_j) - F(o'_j)$. The price is one backward pass per integration step, and a baseline you have to justify.

### Probing

A probe is a small classifier trained to read a label $y$ from an internal vector $z$:

$$\hat{y} = g_{\psi}(z) = \text{softmax}(W_P z)$$

$W_P$ holds the probe weights. You train one per candidate layer or head and rank candidates by accuracy.

The trap is well known. High probe accuracy shows that information is present, not that the model uses it. The survey's advice is to follow probing with causal attribution to test necessity.

### Vocabulary projection

This is the logit lens. Multiply an internal vector by the unembedding matrix and read off words:

$$p = \text{softmax}(z W_U)$$

$W_U$ maps the hidden width to the vocabulary, so $p$ is a probability over tokens. No training is involved.

![Figure 6 from Zhang et al. (2026): layer by layer token predictions on a translation task, and the top negative and positive tokens of a food feature](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-fig4.webp)

Panel (a), after Wendler and colleagues, shows a translation task passing through three phases: the input's surface form, then an abstract space that leans English, then the target language. Panel (b) projects an SAE decoder direction and finds "consumer" and "Food" near ${0.7}$. That feature gets labelled as food.

The method is weakest in early layers, where vectors are not yet in the basis the unembedding expects. The labels are also a human judgement call.

### Circuit discovery

A circuit is a subset $C$ of the edges in the model's computation graph. It is **faithful** if keeping only those edges, and patching or ablating the rest, preserves the output.

The survey lists three routes: intervention search, gradient-based edge scoring, and replacement models such as SAEs or transcoders. The appendix details the second one, edge attribution patching (EAP):

$$S(u \to v) \approx \big(a_u(x_{\text{clean}}) - a_u(x_{\text{corr}})\big) \cdot \frac{\partial R}{\partial z_v}$$

$a_u$ is what the sender node $u$ emits, $z_v$ is the input to the receiver $v$, $R$ is the task metric, and the two inputs are a clean one and a corrupted one. Two forward passes and one backward pass score every edge at once, instead of one run per edge. EAP with integrated gradients averages the gradient over several interpolated inputs to handle saturation, typically around ${50}$ steps.

If circuit work is your interest, I have written up [edge pruning for circuit discovery](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning) and [how to hypothesis-test a claimed circuit](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms).

## Three ways to steer

Once you know where to act, the survey gives three kinds of action. They differ mainly in whether the change is temporary and how much it costs.

| Method | What changes | Persists? | Needs gradients? |
| --- | --- | --- | --- |
| Amplitude manipulation | Size of an existing activation or edge | No | No |
| Targeted optimization | A chosen subset of weights | Yes | Yes |
| Vector arithmetic | A direction added to a state or to weights | No for states | No |

### Amplitude manipulation

You take the object you found and turn it down, turn it up, or replace it. The options are $\tilde{o} \in \{0, \mathbb{E}[o], o_{\text{tgt}}\}$ for zero, mean and target replacement, or $\tilde{o} = \alpha \cdot o$ for scaling with coefficient $\alpha$.

Operationally this is the same edit as ablation and patching in the diagnosis step. The survey is careful to say the difference is intent: there you are testing a cause, here you are changing behaviour.

![Four bar panels for one neuron among four: the original activation, zero ablation, mean ablation and scaling by one half](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-3.webp)

The choice of replacement value matters, as the illustrative numbers show. A neuron at ${2.0}$ with a dataset average of ${0.6}$ becomes ${0}$ under zero ablation and ${0.6}$ under mean ablation. Zero can push the model into states it never saw in training. Mean ablation removes what is specific to this input and keeps the usual background.

### Targeted optimization

This is fine-tuning with a mask. You update only the chosen weights $w$ on a steering dataset:

$$w_{\text{new}} \leftarrow w - \eta \cdot \nabla_w L(D_{\text{steer}})$$

$\eta$ is the learning rate, $L$ the task loss, and $D_{\text{steer}}$ the data. All other weights stay frozen.

The subset can be fine (a neuron's key or value weights) or coarse (a whole head, FFN or block). The change is permanent, which is the point for knowledge editing and also the risk. The appendix cites work where modifying a very small number of neurons substantially degraded general language performance.

### Vector arithmetic

The assumption is that concepts are roughly linear directions. To push a state $z$ toward a concept, add a vector:

$$\hat{z} = z + \alpha \cdot v$$

The most common way to build $v$ is a difference of means over two prompt sets:

$$v = \frac{1}{\lvert D^{+} \rvert}\sum_{x_i \in D^{+}} x^{l}_i \; - \; \frac{1}{\lvert D^{-} \rvert}\sum_{x_j \in D^{-}} x^{l}_j$$

$D^{+}$ contains prompts that show the behaviour, $D^{-}$ prompts that show its opposite, and $x^{l}$ is the activation at layer $l$.

![Two clusters of points in two dimensions, the steering vector between their centroids, and a current state moved by half of that vector](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-2.webp)

With toy centroids at (3, 4) and (1, 1), the vector is (2, 3). A state at (2, 1) with $\alpha$ set to one half lands at (3, 2.5). No weight changed, and removing the hook restores the original model.

The same operation applies to parameters. A **task vector** is the fine-tuned weights minus the base weights, and it can be added to another model.

### Steering with SAE features

The appendix gives a second recipe. Compare SAE activations for concept-rich prompts and neutral ones, pick the features $J$ that differ, and sum their decoder directions weighted by the activation gap $\delta_j$:

$$v = \sum_{j \in J} \delta_j \cdot W_{\text{dec}}[j]$$

I write $W_{\text{dec}}[j]$ for the $j$-th feature direction. Then add $\alpha v$ to the residual stream as before.

![Figure 7 from Zhang et al. (2026), after Shu et al.: extracting a steering vector from SAE features, injecting it, and example steered outputs](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-fig3.webp)

In the example, the prompt asks for an angry phone review. Boosting a "happiness" feature produces praise instead, and boosting a "fact" feature produces a reply saying the phone does not exist. These are single illustrative generations, so they show what the mechanism can do and not how reliably it does it. For how to measure SAE quality, see [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model).

## The Improve step

The application section covers three themes and eight subtopics. Each gets a short recipe, and I condense them here.

| Goal | Typical locate step | Typical steer step |
| --- | --- | --- |
| Safety and reliability | Heads, neurons or SAE features tied to harm | Scale down, or add a refusal or truthfulness direction |
| Fairness and bias | Patching and ablation | Suppress, or fine-tune the culprits |
| Persona and role | Contrastive prompts | Persona vector on the residual stream |
| Multilingualism | Language-specific neurons by activation | Scale neurons, or steer in late layers |
| Knowledge management | Causal tracing, probing | Rewrite weights |
| Logic and reasoning | Strategy directions, step monitors | Vector steering, selective fine-tuning |
| Efficient training | Gradient or magnitude scores | Update only task neurons |
| Efficient inference | Redundant layers, heads, tokens | Skip, prune, or quantize unevenly |

Two claims deserve a note. In efficient training, the survey reports that updating sparse subsets often matches or beats full fine-tuning, citing work that isolates about ${0.1}$ percent of neurons. In efficient inference, it describes layer-wise mixed precision: give fewer bits to layers that the signals mark as robust.

The survey reports these from the cited papers and does not re-run them. Treat them as leads to check.

A related committed write-up shows the locate-then-edit loop on circuits of SAE features: [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models).

## What the paper table says (my count)

The survey has no experiments, so its closest thing to a results section is Table 3, a list of papers tagged by object, localizing method, steering method, venue and year. I parsed all ${213}$ rows from the PDF text. Everything in this section is author-computed by me, not stated by the paper.

![Heatmap of surveyed entries by interpretable object and localizing method, with residual stream and magnitude analysis dominating](/imgs/blogs/locate-steer-and-improve-a-practical-survey-of-actionable-mechanistic-interpreta-1.webp)

The corpus is lopsided. Magnitude analysis accounts for ${92}$ rows (${43}$ percent) and causal attribution for ${54}$ (${25}$ percent). Circuit discovery, the method people most associate with MI, has ${13}$.

| Steering method | Rows | Share |
| --- | --- | --- |
| Amplitude manipulation | ${73}$ | ${34}$ percent |
| Vector arithmetic | ${54}$ | ${25}$ percent |
| None (marked with a dash) | ${50}$ | ${23}$ percent |
| Targeted optimization | ${36}$ | ${17}$ percent |

The dash means the insight was used for analysis or monitoring with no active intervention. The share varies a lot by goal: ${0}$ of ${32}$ safety rows lack steering, against ${15}$ of ${26}$ efficient-training rows.

Two pairings dominate their rows. Residual stream states located by causal attribution are mostly steered with vectors, which is the familiar refusal-direction and persona-vector recipe. SAE features are found by magnitude analysis in ${14}$ of ${15}$ cases.

That last figure is worth pausing on. SAE features are sold as interpretable handles, yet in this corpus they are almost always picked by how strongly they fire, the weakest form of evidence in the toolbox. A causal check after the magnitude filter would be cheap for a handful of features.

These counts carry limits. The authors assign one primary tag per paper, the list reflects what they chose to include, and popularity is not success.

## What the authors say is unsolved

The appendix on challenges is more candid than the main text, and it is worth reading first. It names four problems.

1. **Scale.** Fine-grained causal localization becomes prohibitive beyond about ${100}$ billion parameters, and most work falls back on coarser units or heuristics.
2. **Distributed mechanisms.** Forcing sparsity can hide real parts of a mechanism that do not fit a sparse pattern.
3. **Side effects.** Edits and steering often shift behaviour you did not target.
4. **Evaluation.** There is no agreed test that a located component is the true cause.

For the fourth they propose a small protocol: fix the features, a primary metric, a side-effect check and a dataset.

| Task | Primary metric | Side-effect check | Example datasets |
| --- | --- | --- | --- |
| Math reasoning | Accuracy, reflection token ratio | General capabilities | GSM8K, AIME25 |
| Safety | Refusal rate, attack success rate | Over-refusal | SORRY-Bench, OR-Bench |
| Knowledge | Edit success rate | Locality, fluency | CounterFact, ZsRE |

The most practical idea here is to hold the located features fixed and compare all three steering methods on them. That separates "did we find the right thing?" from "did we push it the right way?". The survey proposes this and does not run it.

On identifiability, the deeper version of problem four, see [whether mechanistic explanations are unique](/blog/paper-reading/ai-interpretability/everything-everywhere-all-at-once-is-mechanistic-interpretability-identifiable).

## Critique

### What is strong

The objects, methods and applications form a clean three-way index. If you have a symptom, you can look up which object and which pair of methods others tried, then open those papers.

Separating diagnosis from intervention is also useful. The same patch operation serves both, and naming the intent keeps you from reporting a steering success as proof of mechanism.

### What is weak

The framework says what can be combined, not what should be. There is no comparison of methods on a shared task and no decision rule with evidence behind it.

The "Improve" part is assumed more than shown. Summaries report that a paradigm enhances a property, mostly without effect sizes, baselines or side-effect numbers, which are the things the authors' own protocol asks for.

The survey also does not compare MI-based fixes with the obvious alternative, ordinary fine-tuning or prompting on the same data. Without that, "actionable" means an action is possible, not that it is the best one.

### Inconsistencies I noticed

These are small, but someone implementing from the text would hit them.

- **FFN shapes.** The paper gives $W_{\text{up}}$ shape model width by FFN width and calls the $j$-th key its $j$-th **row**. With the row-vector product $x W_{\text{up}}$, the key is the $j$-th column. The value is described as a column of $W_{\text{down}}$ and should be a row.
- **SAE decoder indexing.** The main text says feature $f_j$ is the $j$-th row of $W_{\text{dec}}$. The steering appendix uses the $j$-th column. I used rows above.
- **EAP edge score.** Equations 14 and 16 use an inner product, which gives a number. The workflow summary says Hadamard product, which gives a vector that cannot be ranked without summing.
- **Method tags.** Section 3.1 cites An et al. and Su and Yuan as examples of weight-norm magnitude analysis, while Table 3 tags entries under those names with circuit discovery.

The limitation section also notes that mixture-of-experts and vision models are not covered systematically.

### What would change my mind

I currently read this as a good map and a weak guide. What would change my mind is an experiment along the lines of their own protocol: one model, one behaviour, several localizers and all three steering methods, scored on the target metric and on side effects, against a plain fine-tuning baseline. If locate-then-steer beat that baseline at equal side-effect cost, across more than one task, the pipeline would be a recommendation and not only a taxonomy.

## How I would use it on Monday

Suppose a model refuses too many harmless requests. Here is a path through the survey's menu, with my own choices.

1. Build two prompt sets, one refused correctly and one refused wrongly.
2. Take the difference of means at several layers as candidate directions. It is cheap and needs no training.
3. Test each causally: add or remove the direction and measure the refusal rate on both sets.
4. Check side effects on harmful prompts and on a general benchmark before shipping anything.
5. Move to targeted optimization only if runtime steering is not acceptable in your serving stack.

Steps three and four are the ones people skip. A direction that separates two prompt sets is a correlation until an intervention says otherwise.

The takeaway is a habit more than a method: name the object, say how you found it, say how you changed it, and report what else moved.

## References

- Zhang, H., Zhang, Z., et al. (2026). [Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic Interpretability in Large Language Models](https://aclanthology.org/2026.findings-acl.502/). Findings of ACL 2026.
- The authors' curated paper list: [Awesome-Actionable-MI-Survey](https://github.com/rattlesnakey/Awesome-Actionable-MI-Survey).
- On this site: [edge pruning for circuits](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning), [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models), [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model).
