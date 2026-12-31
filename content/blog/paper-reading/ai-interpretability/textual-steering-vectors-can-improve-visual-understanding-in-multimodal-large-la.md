---
title: "Textual Steering Vectors for Vision-Language Models: What a Text-Only Backbone Can Teach Its Multimodal Child"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How vectors built from a few sentences inside a text-only LLM can nudge its multimodal descendant toward better spatial and counting answers, and how much of that claim the tables support."
tags:
  - paper-reading
  - ai-interpretability
  - activation-steering
  - mean-shift
  - sparse-autoencoders
  - multimodal-llm
  - linear-probing
  - cross-modal-transfer
  - visual-reasoning
  - acl-2026
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Textual Steering Vectors Can Improve Visual Understanding in Multimodal Large Language Models"
  authors: "Woody Haosheng Gan, Deqing Fu, Julian Asilis, Ollie Liu, Vatsal Sharan, Robin Jia, Willie Neiswanger"
  venue: "ACL 2026"
  url: "https://aclanthology.org/2026.acl-long.1861/"
---

> [!tldr]
> - **Claim.** Steering vectors built purely from text, inside the text-only language model that a vision-language model was built on, still work after that model has been turned multimodal.
> - **Why it matters.** You can reuse text interpretability tools (sparse autoencoders, difference-of-means, linear probes) with no image contrast pairs, no gradients and no weight updates.
> - **Headline numbers.** On CV-Bench the best difference-of-means setting adds up to 7.3 points on spatial relations. On the CLEVR counting set one model gains 34.2 points using settings tuned elsewhere.
> - **Surprise.** For spatial relations, adding the vector to the *question tokens* often beats adding it to the *image tokens*.
> - **Where it is weak.** Test sets are small, several sentences in the paper disagree with its own tables, and there is no random-vector control.

This post is based on the [ACL 2026 camera-ready](https://aclanthology.org/2026.acl-long.1861/). Numbers labeled "author-computed" are my own arithmetic on the paper's tables.

## The problem: steering stops at the image

**Activation steering** means changing what a model does by editing its internal vectors while it runs, instead of editing its weights. You pick a layer, you add a direction to the hidden state, and the model's behavior shifts.

For text-only language models this is a mature toolbox. People add "truthfulness" directions, "refusal" directions and topic directions. For multimodal large language models (MLLMs, models that read images and text together) the toolbox is thin.

The paper gives two reasons. Architectures differ a lot from one MLLM to the next. And the usual recipe needs **contrast pairs**, two inputs that differ only in the concept you care about. A photo contains many objects, colors and layouts at once, so building a clean image pair for "left of" alone is hard.

The way around it starts from how most open MLLMs are built.

- A text-only LLM is pretrained first. This is the **backbone**.
- An image encoder is bolted on, with a small projector that turns image patches into vectors of the same size as word vectors.
- The combined model is then fine-tuned on image and text data.

So the multimodal model is a descendant of a text model we already know how to probe. The question the authors ask is simple: do directions found in the parent still mean something inside the child?

![Figure 1 from Gan et al. (2026): step 1 extracts concept vectors from the text-only backbone with mean shift, sparse autoencoders or linear probes; step 2 adds them to image tokens, text tokens or both inside the multimodal model](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-fig1.webp)

The left half never sees an image, and the right half never computes a gradient.

## Where the vector goes: one line of arithmetic

At layer $\ell$, every token in the sequence has a **hidden state** $h^{(\ell)}$, a vector of length $D$ (the model's width). Steering adds a scaled direction to it:

$$
h'^{(\ell)}_{t} = h^{(\ell)}_{t} + \gamma_t \, \alpha \, v^{(\ell)}
$$

- $h^{(\ell)}_{t}$ is the hidden state of token $t$ after layer $\ell$, a vector in $\mathbb{R}^{D}$.
- $v^{(\ell)} \in \mathbb{R}^{D}$ is the steering vector for one concept, built from the backbone's layer $\ell$.
- $\alpha$ is a scalar strength.
- $\gamma_t$ is 1 if the token's type is being steered and 0 otherwise. The paper has two switches, $\gamma_{\text{Image}}$ and $\gamma_{\text{Text}}$. Folding them into a per-token $\gamma_t$ is my notation.

The paper never steers output tokens. Only the image patches and the question words are touched.

![Three rows of token cells showing that the vector is added to image patches, question words, or both, while answer tokens are never changed](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-2.webp)

Which of the three settings wins turns out to be one of the most informative results.

The pair $(\ell, \alpha)$ is chosen by grid search on a training split:

$$
(\ell^{*}, \alpha^{*}) = \arg\max_{\ell \in L,\; \alpha \in A} \; \mathrm{Acc}(\ell, \alpha)
$$

Here $L$ is a set of middle layers and $A$ a small set of strengths. For PaliGemma2-3B and Idefics3 the layers are 5 to 20. For PaliGemma2-10B they are 15 to 30.

With 16 layers and 6 strengths, that is 96 configurations per concept, method and token setting (author-computed).

## A first look: turning orange into red

Before any benchmark, the paper runs a toy experiment. Show PaliGemma2-10B a flat yellow-orange square and ask for its color. Then take a "red" feature from a sparse autoencoder trained on Gemma-2-9B, the text-only backbone, and add it to the image tokens at layer 20.

![Figure 2 from Gan et al. (2026): token probabilities for red, orange and yellow as the steering strength on a yellow-orange image rises from 0 to 100](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-fig2.webp)

Read the curves from left to right. At strength 0, yellow and orange are close, with yellow slightly ahead. Orange rises and peaks around strength 50. Past about 75, red takes over and yellow has almost vanished.

The shape matters more than the endpoint. The answer does not jump from "yellow" to "red". It passes through orange, which sits between them on the color wheel.

That suggests the model treats the added direction as a graded amount of redness, mixed with what the image already said. A vector that only boosted the word "red" at the output would have no reason to route through orange. Still, this is one image, one feature and one chosen layer, so treat it as a demonstration of possibility.

## Technique 1: making visual concepts out of sentences

The vectors need data, and the data is tiny. The authors pick four concept families: spatial relationship, counting, attribute and entity.

For each family they write sentences and mark an **anchor phrase**, the words that carry the concept. In "The cat is on the table", the anchor is "on". In "There are three apples in the basket", it is "three". Each family gets $K = 20$ pairs.

Nothing here involves an image. The bet is that the backbone's internal code for "on" or "three" is the same code the multimodal model uses when it looks at a picture.

### Technique 1a: Mean Shift

**Problem.** Find the direction that separates concept words from everything else.

**Analogy.** Average the positions of all the red marbles, average the blue ones, and draw an arrow from the blue center to the red center.

**Mechanism.** Run each sentence through the backbone. Collect the hidden states of the anchor words, and separately the hidden states of the other tokens in the same sentences. Subtract the two averages:

$$
m^{(\ell)}_{\mathcal{T}} = \frac{1}{K} \sum_{j=1}^{K} h^{(\ell)}(w_j) \;-\; \frac{1}{|S_{\neg\mathcal{T}}|} \sum_{t \in S_{\neg\mathcal{T}}} h^{(\ell)}(t)
$$

- $\mathcal{T}$ is the concept family, for example counting.
- $w_j$ is the anchor phrase in sentence $j$, and $h^{(\ell)}(w_j)$ its hidden state at layer $\ell$.
- $S_{\neg\mathcal{T}}$ is the control set: the non-anchor tokens from the same sentences.

The vector is deliberately **not normalized**. Its length stays on the same scale as the hidden states, so strengths between 0.1 and 1.0 make sense.

**Worked example.** In two dimensions, let the anchors sit at (4,5), (5,4) and (6,6). Their mean is (5,5). Let the other words sit at (1,2), (2,1) and (3,3), with mean (2,2). The shift is (3,3). With strength 0.4, an image token at (3,1) moves by (1.2,1.2) to (4.2,2.2).

![Toy two-dimensional picture of mean shift: two clouds of word activations, the arrow between their means, and an image token pushed along that arrow](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-1.webp)

The toy numbers are mine, not the paper's. The paper projects real activations to two dimensions and shows the same picture for counting in Gemma-2-2B and for spatial words in Llama-3.1-8B.

**When it breaks.** The control mean includes function words, punctuation and anything else in the sentence. So the direction encodes "what anchor words have that other words lack", which can include position in the sentence or part of speech along with the concept.

Some models also dump a lot of attention on the first token, known as an **attention sink**. For the extra models in the appendix, the authors prepend a special token and exclude it from the average. The text does not say whether the three main models got the same treatment.

### Technique 1b: sparse autoencoder features

**Problem.** A mean difference is a blend. You might prefer a direction that already has a name.

**Analogy.** A sparse autoencoder is a big parts drawer. Each activation is rebuilt from a handful of labeled parts, and you pick the parts labeled "quantity".

**Mechanism.** A sparse autoencoder (SAE) rewrites an activation $x$ as a sparse sum of learned directions:

$$
\hat{x} = b_{\text{dec}} + \sum_{i=1}^{F} f_i(x)\, W^{\text{dec}}_{\cdot,i}
$$

- $F$ is the number of features in the dictionary.
- $W^{\text{dec}}_{\cdot,i} \in \mathbb{R}^{D}$ is the direction for feature $i$, and $b_{\text{dec}}$ is a bias vector.
- $f_i(x) \ge 0$ is how strongly feature $i$ fires, computed by an encoder followed by a ReLU or JumpReLU.

The authors train nothing. They use published dictionaries: GemmaScope for the Gemma-2 backbones and LlamaScope for Llama-3.1-8B.

For each anchor word they take the top firing features. Then o3-mini reads each feature's explanation and top examples and votes on whether it matches the concept. The survivors' unit-length directions are averaged into one vector.

The paper reports that each concept ends up with fewer than 10 features out of 16k (Gemma) or 32k (Llama). The sparsity is pleasant, but the filter is a language model reading another model's feature labels. A wrong label goes straight into the vector.

Because these vectors are unit length before averaging, they need much bigger strengths: 10 to 60 on PaliGemma2, and 0.2 to 1.2 on Idefics3.

On SAE fragility, see [feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) and on [SAEs versus plain probes](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).

### Technique 1c: linear probing

**Problem.** A mean difference ignores the spread of the data. A classifier can use it.

**Mechanism.** Train a linear classifier to tell anchor-word states from control states. Its boundary has a normal vector, and that normal is the steering direction.

There is a catch. The hidden size $D$ is in the thousands, while there are only about $K$ positive examples. So the authors first compress with PCA to $d = K/2$ dimensions, fit the probe there, and map back:

$$
v' = Q^{\top} v
$$

- $Q \in \mathbb{R}^{d \times D}$ is the PCA projection matrix.
- $v \in \mathbb{R}^{d}$ is the probe's normal, pointing toward the anchor class.
- $v' \in \mathbb{R}^{D}$ is the steering vector in the original space.

With $K = 20$, this is a 10-dimensional probe (author-computed). Anything the concept does outside the 10 leading directions of variation is invisible to it.

### The prompting baseline

GPT-4o writes 96 instructions per concept, and the best one is chosen on the training split.

## The layer question: where does the model read the image?

A grid over every layer would be wasteful, so the authors first locate where visual information is used. They cut all attention to image tokens after layer $\ell$ and measure accuracy.

![Figure 4 from Gan et al. (2026): accuracy when image attention is cut after each layer, and the layer by strength grid search for PaliGemma2-3B on spatial relations](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-fig3.webp)

On the left, accuracy sits near 53 percent until about layer 7, then climbs to about 79 percent by layer 12. Image information is mostly absorbed in that window.

On the right, the best cell is layer 5 at strength 1.0, at plus 5.8 on the grid-search data. Layer 5 is just *before* the model starts reading the image. That fits a story where the vector primes the tokens that will later be used to look.

It also raises a flag. Layer 5 is the lowest layer searched, and 1.0 is the highest strength searched. When the optimum sits in a corner of the grid, the true optimum may lie outside it. The paper notes that best layers cluster in the lower third but does not widen the range.

## Results on CV-Bench

CV-Bench is a set of 2,638 vision questions in four groups: Count, Relation, Distance and Depth. Each group has about 500 to 600 questions for grid search and 150 for testing. The main table covers Relation and Count.

The best difference-of-means setting per model looks like this. Each gain is over the unsteered baseline.

| Model | Backbone | Relation base | Best Mean Shift (setting) | Count base | Best Mean Shift (setting) |
|---|---|---|---|---|---|
| PaliGemma2-3B | Gemma-2-2B | 76.0 | +7.3 (text) | 59.3 | +2.7 (image, or both) |
| PaliGemma2-10B | Gemma-2-9B | 79.3 | +4.0 (text, or both) | 63.3 | +1.3 (image) |
| Idefics3-8B | Llama-3.1-8B | 73.3 | +7.3 (both) | 59.3 | +1.3 (image, or both) |

Three readings follow.

**Spatial gains are bigger than counting gains.** The authors suggest that counting needs holistic scene parsing, which a single direction helps less.

**The 3B model gains more than the 10B model.** The paper offers a lower baseline or greater sensitivity in small models as possible reasons, without testing either.

**Prompting barely moves anything.** It ranges from minus 2.7 to plus 2.0 across the six model and task cells. The vectors are a different kind of lever from instructions.

### What a few points mean here

With 150 test questions, one question is worth 0.67 points (author-computed). So plus 7.3 is 11 extra correct answers, and plus 2.7 is 4.

![A grid of 150 dots showing 114 answers already correct, 11 more correct after steering, and 25 still wrong](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-4.webp)

The stars in the paper's table mark gains that pass a bootstrap test at $p \lt {0.05}$. The paper does not describe a correction for the many model, method and token combinations. With dozens of cells, a few starred cells are expected by luck alone.

The abstract's headline is also the *best cell* of the three token settings. Layer and strength are tuned on training data, which is clean. Choosing text, image or both after seeing the test column is a second selection, and it flatters the maximum.

### Which tokens you steer matters

Here is the finding I would build a follow-up on. Isolating the Mean Shift spatial column:

| Model | Text tokens only | Image tokens only | Both |
|---|---|---|---|
| PaliGemma2-3B | +7.3 | +2.7 | +5.3 |
| PaliGemma2-10B | +4.0 | -0.7 | +4.0 |
| Idefics3-8B | +6.7 | +3.3 | +7.3 |

Text-only steering beats image-only steering in all three models. For counting the order flips: image-only is ahead of text-only in all three, by about one question or a few.

My reading, which goes beyond the paper: for spatial questions, much of the gain may come from sharpening how the model represents *the question*, not from changing how it encodes the picture. That is still useful. It is a different claim from "textual vectors improve visual grounding", though.

The paper's counting result fits the grounding story better. The spatial one is ambiguous, and an experiment on text-only questions about images would help separate them.

### Do vectors only help their own concept?

The authors apply each concept's vector to every task, using PaliGemma2-3B with Mean Shift.

![Figure 5 from Gan et al. (2026): gains on four CV-Bench tasks when each of four concept vectors is applied to text tokens, image tokens or both](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-fig4.webp)

Rows are tasks, columns are concept vectors, and each panel is one token setting. The paper's reading is that concepts help each other: better entity and attribute recognition aids spatial reasoning, and unrelated tasks rarely get worse.

Now look at the Relation row in the middle panel, where only image tokens are steered. The spatial vector gives plus 2.7. The entity vector gives plus 3.3 and the attribute vector gives plus 4.0. The "wrong" vectors beat the "right" one.

In the text panel the spatial vector does win clearly, at plus 7.3 against plus 3.3 for counting. So specificity is visible in one panel and absent in another.

Cross-transfer can mean that concepts are linked. It can also mean that *any* sensibly scaled push at an early layer helps a bit. These two explanations predict different things for a random vector of the same length, and the paper does not report that control.

## Out of distribution: settings carried to new datasets

The stronger test moves to five datasets that played no part in choosing $(\ell, \alpha)$. What'sUp-A and What'sUp-B show pairs of household objects in clear spatial relations. BLINK Object Localization asks about bounding boxes. CLEVR and Super-CLEVR are synthetic counting scenes.

Each model and method reuses its CV-Bench layer and strength. One thing is still tuned: a small validation sample (50 questions, or 25 for BLINK and Super-CLEVR) picks text, image or both.

![Bar chart of average out-of-distribution gain for prompting, sparse autoencoder, linear probe and mean shift on five datasets](/imgs/blogs/textual-steering-vectors-can-improve-visual-understanding-in-multimodal-large-la-3.webp)

| Method | Average gain over 5 datasets and 3 models |
|---|---|
| Prompting | +0.8 |
| Linear probe | +3.9 |
| Sparse autoencoder | +6.0 |
| Mean Shift | +7.6 |

The CLEVR result is the eye-catcher. Idefics3 goes from 59.8 to 94.0 with Mean Shift, and SAE and probe vectors also add more than 24 points there. PaliGemma2-3B gains 14.7 on the same set.

Three caveats sit next to it.

1. **Gains are concentrated.** CLEVR contributes a 19.6 average while What'sUp-B and BLINK sit at 3.8. The overall 7.6 leans heavily on one dataset.
2. **Baselines are odd.** A CLEVR baseline near 60 percent on simple shapes suggests the model may be failing on answer format or on a simple habit. A vector that fixes a habit would look like a big reasoning gain. I cannot tell from the tables which it is.
3. **Mean Shift does not always win.** On What'sUp-A, the SAE average is higher than Mean Shift (7.6 against 6.3, and 7.5 by my own average of the three cells). The paper's sentence that Mean Shift "consistently outperforms" across all conditions is too strong.

## Extended evaluations

### Everyday tasks

On VQAv2, COCO captioning, DocVQA (layout and number), ChartQA and table fact checking, the CV-Bench settings are reused. Counting vectors go to number-heavy tasks, spatial vectors to layout and captioning tasks.

Mean Shift improves 15 of 18 model and task combinations, 7 of them significantly. Gains are modest, for example plus 3.5 on VQAv2 for PaliGemma2-3B, and there are losses, such as minus 2.1 on VQAv2 for Idefics3.

### Models without sparse autoencoders

Mean Shift needs no dictionary, so the authors try InternVL3.5 (1B and 4B), Qwen3-VL-2B and MiniCPM-V-4.5 (8B). The CV-Bench average with both tokens steered rises by 5.8 points. The out-of-distribution average rises by 6.7.

The spread is informative. InternVL3.5-1B gains 11.5 on average out of distribution, starting from a CLEVR baseline of just 9.3. Qwen3-VL-2B gains only 1.5, and it already scores 98.6 on What'sUp-A and 96.7 on CLEVR. Headroom explains a lot of the variation.

### Against LoRA fine-tuning

LoRA is a light form of fine-tuning that trains small low-rank updates to selected weights. The authors train it on the same 500 to 600 examples per task.

| Setting | LoRA | Mean Shift |
|---|---|---|
| CV-Bench (in distribution) | +10.8 | about +3.4 (author-computed) |
| Out of distribution | +1.7 | +7.6 |

The Mean Shift in-distribution figure is my average of the both-token cells in the main table for Relation and Count. The paper does not report it.

Fine-tuning fits the benchmark it saw and carries little elsewhere. This is a comparison at a few hundred examples, not a verdict on fine-tuning.

## Why would a text vector work on images at all?

The authors measure how much the backbone changed during multimodal training, using **centered kernel alignment** (CKA). It compares the geometry of two sets of activations on the same inputs:

$$
\mathrm{CKA}(X, Y) = \frac{\lVert Y^{\top} X \rVert_F^2}{\lVert X^{\top} X \rVert_F \; \lVert Y^{\top} Y \rVert_F}
$$

- $X$ and $Y$ are matrices of mean-centered activations from the backbone and the multimodal model, with $n$ inputs as rows.
- $\lVert \cdot \rVert_F$ is the Frobenius norm, the root of the sum of squared entries.
- A value of 1 means identical geometry, 0 means unrelated.

On WikiText-103 the mean similarity is 0.993 for Idefics3 and 0.970 for Qwen3-VL, whose backbones were frozen or lightly updated early on. It is 0.568 and 0.542 for PaliGemma2, which trains everything jointly from the start.

Yet PaliGemma2-3B shows some of the largest gains. So high similarity is not required, and it does not predict the size of the gain. The authors argue that the *directional* structure survives even when global geometry shifts.

One limit is worth stating plainly. CKA here uses text inputs only. It says the backbone still handles text similarly. It does not test how image tokens relate to the text directions, which is the transfer in question.

## Where the paper's text and tables disagree

I found these while checking sentences against tables.

- The abstract says Mean Shift achieves up to plus 7.3 on spatial relations and plus 3.3 on counting. The 3.3 counting figure in the main table is the **SAE** vector with both tokens. The best Mean Shift counting gain there is plus 2.7.
- The results section says PaliGemma2-3B's Relation accuracy rose from 76.0 to 83.3 "using both tokens". The table shows 83.3 for text only. Both tokens gives 81.3, or plus 5.3.
- The same section cites plus 7.3 against plus 2.7 "with both tokens". With both tokens the pair is plus 5.3 against plus 2.7.
- The main table's caption says the vectors reliably improve both tasks across models. PaliGemma2-10B with Mean Shift on both tokens gains 0.0 on counting.

None of these overturns the direction of the result. Quote the tables, not the prose.

## Critique

**Strong.** The idea is cheap and testable. Twenty sentences, one subtraction and no training is a very low bar for a gain that shows up on new datasets. Including three extraction methods and seven MLLMs makes the transfer much harder to dismiss as a fluke of one model.

**Weak.** The evidence that the *concept content* of the vector does the work is thin.

- There is no random-direction control at matched length.
- Off-concept vectors sometimes beat the matched one.
- There is no comparison with vectors extracted from the multimodal model itself, so we do not know what is lost or gained by going to the parent.
- Test sets of 150 make most single gains a handful of questions.
- Vectors must be chosen by hand per task. The authors list this as a limitation, and it matters for real inputs that need counting and layout at once.

**What would change my mind.** If a random vector matched to the Mean Shift length, with layer, strength and token setting tuned on the same grid, reached similar gains on CV-Bench and CLEVR, I would read this paper as "a small early-layer perturbation helps brittle vision-language models" rather than "textual concepts transfer". If the random vector stayed near zero while the matched concept beat the other three concepts in every token setting, I would be convinced.

**What transfers to your work.** If you have a backbone-based MLLM and a narrow, known weakness, this is a good afternoon experiment:

1. Write 20 sentence and anchor pairs.
2. Take the mean difference at a handful of early-middle layers.
3. Sweep strength and token setting on a validation set.
4. Run a random vector next to it, so you know what you actually bought.

## References

- Gan, Fu, Asilis, Liu, Sharan, Jia, Neiswanger. [Textual Steering Vectors Can Improve Visual Understanding in Multimodal Large Language Models](https://aclanthology.org/2026.acl-long.1861/). ACL 2026, long papers.
- On this site: [Causal Probing of Visual Concepts in Multimodal LLMs](/blog/paper-reading/ai-interpretability/causal-probing-for-internal-visual-representations-in-multimodal-large-language)
- On this site: [Are Sparse Autoencoders Useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing)
- On this site: [GRASP](/blog/paper-reading/ai-interpretability/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re)
