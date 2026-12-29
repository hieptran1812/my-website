---
title: "Steering LVLMs with sparse autoencoder directions to cut hallucination"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How two SAE latents become a faithful direction and a hallucination direction inside a vision-language model, what the reported gains show, and which controls are missing."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "activation-steering", "hallucination", "vision-language-models", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Steering LVLMs via Sparse Autoencoder for Hallucination Mitigation"
  authors: "Zhenglin Hua, Jinghan He, Zijun Yao, Tianxu Han, Haiyun Guo, Yuheng Jia, Junfeng Fang"
  venue: "Findings of EMNLP 2025"
  url: "https://aclanthology.org/2025.findings-emnlp.572/"
---

> [!tldr]
> - **Claim.** A sparse autoencoder (SAE) trained on a large vision-language model (LVLM) contains one latent that goes with hallucinated object words and one that goes with faithful ones. Adding the faithful direction to image tokens and subtracting the hallucination direction from generated tokens reduces hallucination.
> - **Why it matters.** It is a two-vector edit at one layer, with no fine-tuning and almost no added latency.
> - **Most surprising result.** Directions found on one model also help two other base models that never saw that SAE.
> - **Where it is weak.** No random-direction or dense-direction steering control, a gain within seed noise on InstructBLIP, and a mixed result under a GPT-4o judge.

A vision-language model looks at a photo of a kitchen and writes that there is a sink, a chair and a white refrigerator. Some of those are in the photo and some are not. The invented ones are **object hallucinations**, and they are the most measured failure of current LVLMs.

The usual fixes are expensive. You can fine-tune on more annotated data, bolt on a retrieval system, or run a decoding scheme that does several forward passes per token. This paper takes a cheaper route: it edits the model's internal state while it runs.

The method is called **SSL**, for Steering LVLMs via SAE Latent Directions. This post is based on the ACL Anthology version, pages 10808 to 10828 of Findings of EMNLP 2025. Code is linked from the paper at `github.com/huazhenglin2003/SSL`.

## The problem, stated precisely

An LVLM reads a sequence made of four parts: system tokens, prompt tokens, visual tokens (the image, turned into vectors) and the output tokens generated so far. At each step it picks the next token:

$$
y_t = \arg\max \; p_\theta(y_t \mid X_s, X_t, X_v, X_o^{\lt t})
$$

Here $X_s$ are system tokens, $X_t$ prompt tokens, $X_v$ visual tokens, $X_o^{\lt t}$ the output produced before step $t$, and $\theta$ the model weights. A hallucination happens when the chosen token names something that $X_v$ does not support.

Inside the model, every token position carries a vector of size $d$ called the **residual stream**. Each layer reads it and adds to it. If some direction in that space tracks "I am about to name something that is not there", you could push against it.

## Background: sparse autoencoders and steering

A raw residual vector is hard to read, because many concepts share its coordinates. A **sparse autoencoder** rewrites it as a long list of mostly zero numbers, one per learned concept. Think of an ingredient label: instead of one blended flavour, you get a list of the few ingredients present and their amounts.

The encoder computes

$$
z(x) = \mathrm{ReLU}(W_{enc}\,x + b_{enc}), \qquad z_k(x) = \mathrm{TopK}(z(x), k)
$$

where $x \in \mathbb{R}^d$ is the residual vector, $W_{enc}$ and $b_{enc}$ are the encoder weights and bias, and TopK keeps only the $k$ largest values. The decoder rebuilds the vector:

$$
\mathrm{SAE}(x) = W_{dec}^{\top} z_k(x) + b_{dec}
$$

Each entry $z_j(x)$ is a **latent activation**. The matching row $d_j = W_{dec}[j,:]$ is that latent's **direction** in model space. Steering means adding a multiple of one such direction:

$$
x_{steer} \leftarrow x + \alpha\, d_j
$$

The scalar $\alpha$ sets the strength and its sign sets whether you amplify or suppress the concept.

The paper does not train an SAE. It uses the one released by Zhang et al. (2024) for LLaVA-NeXT-8b, which reads the residual stream of one middle-to-late layer (the text says layer 25). The authors state that this was the only fully open multimodal SAE available to them.

That constraint shapes the whole study. Every direction in the paper comes from one dictionary, on one layer of one model.

If you want the wider debate about whether SAE latents are the right units at all, see [Are sparse autoencoders useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) and [AxBench](/blog/paper-reading/ai-interpretability/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders).

## The method in one picture

![Figure 3 from Hua et al. (2025): overview of SSL, with the SAE supplying two directions on the left and the steering applied at one LVLM layer on the right](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-fig1.webp)

There are two steps. First, find two latents, one for hallucination and one for faithfulness. Second, at one layer of the running model, push image-token vectors toward faithfulness and push generated-token vectors away from hallucination.

## Technique 1: finding the two latents

### Building a labelled set of residual vectors

The problem is that nobody tells you which of many thousands of latents means "made up". You need labelled examples: residual vectors captured while the model was naming a real object, and others captured while it was inventing one.

The authors sample 4,000 image and text pairs from MSCOCO and ask LLaVA-NeXT-8b to caption each image. MSCOCO lists the objects in every picture, so each object word in a caption can be checked against that list. A word that is on the list is faithful. A word that is not is hallucinatory.

At each object word, they save the residual vector at the SAE's layer. Three filters follow. Words split into several subword tokens are dropped. Each image contributes equal numbers of both classes. The result is 1,784 vectors, split 9 to 1 into training and test sets.

### Scoring every latent

The idea is simple counting. Imagine two piles of exam papers, and for each question you ask how often each pile got it right. A question that separates the piles is one with a large gap between the two rates.

For latent $j$, compute the fraction of samples in each class where it fires at all:

$$
f_j^{hall} = \frac{1}{N_{hall}} \sum_{x \in \mathcal{X}_{hall}} \mathbb{I}(z_j(x) > 0), \qquad f_j^{faith} = \frac{1}{N_{faith}} \sum_{x \in \mathcal{X}_{faith}} \mathbb{I}(z_j(x) > 0)
$$

Here $\mathcal{X}_{hall}$ and $\mathcal{X}_{faith}$ are the two training piles, $N_{hall}$ and $N_{faith}$ their sizes, and $\mathbb{I}$ is 1 when the condition holds and 0 otherwise. The score is the gap:

$$
s_j^{hall} = f_j^{hall} - f_j^{faith}, \qquad s_j^{faith} = f_j^{faith} - f_j^{hall}
$$

The latent with the highest $s_j^{hall}$ becomes the **hall latent**, with direction $d_{hall}$. The latent with the highest $s_j^{faith}$ becomes the **faithful latent**, with direction $d_{faith}$. The appendix reports their indices: 36992 and 47230.

A tiny example, with numbers I made up. Suppose there are four hallucinated words and four real ones. Latent A fires on three of the hallucinated and one of the real, so its hall score is $0.75 - 0.25 = 0.5$. Latent B fires on all four of both, so its score is zero even if it fires much harder on one side.

That last point is where the rule can fail. It looks only at whether a latent fires, not how strongly. A concept that separates the classes by magnitude would be invisible to it, and the paper does not compare against a magnitude-based or a learned selector.

## Technique 2: checking that the latents mean something

The authors then test the two latents on held-out vectors. The first test compares the activation distributions of the two classes.

![Figure 2 from Hua et al. (2025): kernel density estimates of the hall latent (left) and faithful latent (right) activations on test samples, with t-statistics and effect sizes](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-fig2.webp)

The hall latent is higher on hallucinated words (the panel reports $t = 5.83$ and Cohen's $d = 0.88$). The faithful latent is higher on real words ($t = -5.89$, $d = -0.89$). Both p-values are around $10^{-8}$.

Cohen's $d$ near 0.9 is a large effect by social-science convention, yet the curves overlap heavily. A single word's activation is weak evidence about that word.

The second test is a Spearman rank correlation. The paper reports $\rho = 0.42$ for the hall latent and $\rho = -0.44$ for the faithful latent against hallucination. The third is a logistic regression that predicts the class from one latent, the other, or both.

![Figure 9 from Hua et al. (2025): confusion matrices for classifiers using the hall latent, the faithful latent, and both](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-fig3.webp)

Reading the cells gives more than the headline accuracies. The table below is computed by me from the counts in this figure.

| Input | Accuracy | Hallucinated words caught | Real words wrongly flagged |
|---|---|---|---|
| Hall latent | 66.67% | 50 of 87 (57%) | 21 of 87 (24%) |
| Faithful latent | 69.54% | 72 of 87 (83%) | 38 of 87 (44%) |
| Both | 72.99% | 70 of 87 (80%) | 30 of 87 (34%) |

Random single latents and random pairs score about 50%, so the two chosen ones do carry signal. The two latents also make different mistakes, which is why using both helps.

Three cautions apply. The paper's text says the classifiers show no noticeable prediction bias, but the single-latent error patterns are clearly lopsided in opposite directions. The test set in these matrices holds 174 vectors, while a 9 to 1 split of 1,784 would give about 178. And with 174 samples, the 95% uncertainty on an accuracy near 70% is roughly seven points, so the gap between 66.67% and 69.54% means little (author-computed, binomial approximation).

The same count of 174 explains an odd sentence about the Spearman test. The text describes correlating activations of hallucinatory samples with their object terms. A $p$ value near $10^{-8}$ for $\rho = 0.42$ fits a correlation against the binary label over all 174 test vectors, not over 87 of them. That is my inference, not something the paper states.

An appendix adds one more picture. It takes the 128 latent directions with the largest frequency gaps, labels each by which class it favours, fits a linear support vector machine and plots them in two principal components. The clusters overlap a great deal. Since the labels come from the same frequency statistic, I do not read that plot as independent evidence.

## Technique 3: steering at one layer

SSL applies the edit at a single layer, $l_s$, and treats the four token groups differently. System and prompt tokens are left alone. Visual tokens get the faithful direction added. Previously generated tokens get the hallucination direction subtracted:

$$
X_{l,v} \leftarrow X_{l,v} + \alpha \cdot d_{faith}, \qquad X_{l,o}^{\lt t} \leftarrow X_{l,o}^{\lt t} - \alpha \cdot d_{hall}
$$

Here $X_{l,v}$ are the visual-token vectors at layer $l$ and $X_{l,o}^{\lt t}$ the output-token vectors at the same layer.

![Redrawn: which token positions SSL edits at the steering layer, with a push proportional to each token vector's own length](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-1.webp)

The split has a clear logic. The image positions are where the model forms its view of the scene, so reinforcing grounded content belongs there. The output positions are where claims accumulate, so suppressing the invented-object concept belongs there.

The logic is a design argument, though. The paper reports no ablation that steers only the image tokens or only the output tokens, so we do not know which half does the work.

## Technique 4: adaptive steering strength

A fixed $\alpha$ is awkward because residual vectors have very different lengths across layers and positions. The same push can be negligible for one token and destructive for another. It is like adding one spoon of salt to every dish regardless of the pot size.

SSL therefore scales the push to the token being edited. The paper calls this adaptive steering parameters (ASP):

$$
\alpha = \gamma \cdot \frac{\lVert x_{residual} \rVert}{\lVert d_{steer} \rVert + \epsilon}
$$

Here $x_{residual}$ is the vector being edited, $d_{steer}$ is whichever direction applies to it, $\epsilon$ is a small constant against division by zero, and $\gamma$ is the single knob you tune, the push strength (the figures also call it strength).

Multiply through and something useful appears. The length of the added vector is $\alpha \lVert d_{steer} \rVert$, which is very close to $\gamma \lVert x_{residual} \rVert$. So $\gamma$ is directly the size of the push as a fraction of the token's own length, whatever the decoder's norm is (author-derived).

A worked example with made-up two-dimensional numbers. Let $x = (3, 4)$, so its length is 5. Let the steering direction be the unit vector $(-0.8, 0.6)$, which is at right angles to $x$. With $\gamma = 0.6$ the push has length 3, giving $x' = (0.6, 5.8)$. The new length is about 5.83 and the vector has turned by 31 degrees.

The authors use $\gamma = 0.6$ for LLaVA-NeXT, $0.8$ for LLaVA-1.5 and $0.1$ for InstructBLIP.

![Redrawn: to-scale sketch of how far a perpendicular push of each reported gamma rotates a token vector](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-2.webp)

These are large edits for two of the three models. A rotation of 30 to 40 degrees, applied to every image token, is not a gentle nudge. The real angle depends on how the direction already lines up with each token, which the paper does not report.

The full loop is short.

1. At layer $l_s$, look at each token position.
2. If it is a visual token, add $\gamma$ times its length along $d_{faith}$.
3. If it is a generated token, subtract $\gamma$ times its length along $d_{hall}$.
4. Otherwise, leave it unchanged.

The chosen layers are the 16th for LLaVA-NeXT, the 31st for LLaVA-1.5 and the 8th for InstructBLIP. None of these equals the layer the SAE was trained on for the source model.

## Results

### Caption hallucination

CHAIR compares objects named in captions with the objects annotated in the image. $\mathrm{CHAIR}_S$ is the percentage of captions with at least one invented object. $\mathrm{CHAIR}_I$ is the percentage of mentioned objects that are invented. Lower is better, on 500 COCO validation images and five seeds.

![Table 1 from Hua et al. (2025): CHAIR scores and average caption length for greedy, beam, DoLa, VCD, OPERA, CODE and SSL on three LVLMs](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-fig4.webp)

SSL has the lowest mean in every CHAIR column. The size of the win varies a lot. The relative changes below are computed by me against greedy decoding.

| Model | $\mathrm{CHAIR}_S$ | $\mathrm{CHAIR}_I$ | Gap to seed noise |
|---|---|---|---|
| LLaVA-NeXT-8b | 29.60 to 26.36 (11% lower) | 8.03 to 6.32 (21% lower) | object-level gap is clear |
| LLaVA-1.5-7b | 49.44 to 40.88 (17% lower) | 14.19 to 12.30 (13% lower) | caption-level gap is clear |
| InstructBLIP-7b | 45.44 to 44.04 (3% lower) | 13.07 to 12.64 (3% lower) | gap is well inside the spread |

For InstructBLIP the reported standard deviations of SSL are 3.91 and 1.38, several times the 1.40 and 0.43 point improvements. That row does not support a claim of improvement. OPERA has no LLaVA-NeXT entry because it ran out of memory.

### POPE yes/no questions

POPE asks "is there a such-and-such in the image?" across random, popular and adversarial object choices. The metric here is F1. SSL reaches 89.66, 85.47 and 85.56 on the three models. Against greedy decoding that is a gain of 0.56, 0.48 and 0.19 points.

On LLaVA-1.5, SSL beats OPERA by 0.01 point. No variance is given for POPE, so I treat these as ties that at least show the edit does not break yes/no answering.

### Open-ended answers judged by GPT-4o

LLaVA-Bench has 24 images and 60 questions. GPT-4o scored each answer from 1 to 10 on accuracy and detail.

![Redrawn: GPT-4o accuracy and detail scores on LLaVA-Bench with and without SSL for three models](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-4.webp)

This is the result that sits least well with the text. The paper says these results highlight SSL's effectiveness in enhancing accuracy. Accuracy does rise slightly for LLaVA-NeXT (6.29 to 6.37) and InstructBLIP (5.51 to 5.58), but it falls for LLaVA-1.5 from 5.33 to 4.72. Detail falls from 6.03 to 5.27 on LLaVA-NeXT.

So LLaVA-1.5, which has the largest caption-level CHAIR gain, gets worse in the judged test. With 60 questions the noise is large, but the direction is not what the headline claims.

### Other sizes and latency

The authors also run Llama-3.2-11b-Vision-Instruct with $\gamma = 0.4$ at its 32nd layer. $\mathrm{CHAIR}_S$ goes from 31.40 to 28.92, $\mathrm{CHAIR}_I$ from 7.40 to 6.69 and POPE F1 from 87.80 to 88.07.

Latency is the strongest practical result. The paper's timing chart puts SSL essentially level with greedy decoding, at about three seconds per sample. OPERA is near a minute. These values are read off the chart, so treat them as approximate.

## The causal test: Reverse-SSL

Correlation alone would not show that these directions matter. The authors flip the signs, subtracting the faithful direction from image tokens and adding the hallucination direction to outputs. If the directions are meaningful, hallucination should rise.

![Figure 6 from Hua et al. (2025): CHAIR at caption and object level for original, SSL and Reverse-SSL generation on three models](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-fig5.webp)

It does rise relative to SSL in the plotted lines. The effect is large for LLaVA-1.5, where object-level CHAIR climbs from about 12 to about 19. It is modest for LLaVA-NeXT and small for InstructBLIP, where the Reverse-SSL point sits close to the unsteered one (all read from the plot).

This is the best evidence in the paper, and it is also incomplete. Pushing a large vector in the opposite direction could degrade a model for reasons unrelated to hallucination. A damaged model often invents more.

## Ablations, and what they really vary

**Fixed versus adaptive strength.** The authors replace ASP with a constant $\alpha$ equal to $\gamma$. Object-level CHAIR worsens from 6.32 to 7.79 on LLaVA-NeXT, from 12.30 to 13.12 on LLaVA-1.5 and from 12.64 to 13.12 on InstructBLIP.

The comparison is not like for like. With ASP the push is $\gamma$ times the token length. With fixed $\alpha = \gamma$ it is $\gamma$ times the length of the decoder row, which is probably far smaller if rows are near unit length, as is common for SAEs. The paper reports neither length. So this may compare a big edit with a tiny one, not adaptivity with rigidity. The fixed-strength scores sitting close to the unsteered baseline fit that reading.

**The strength sweep.** The appendix sweeps $\gamma$ and this is the most informative table in the paper.

![Redrawn: the LLaVA-NeXT gamma sweep, with caption-level hallucination and average caption length](/imgs/blogs/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation-3.webp)

On LLaVA-NeXT, $\mathrm{CHAIR}_S$ keeps falling as $\gamma$ grows: 26.36 at 0.6, 13.28 at 1.0 and 2.56 at 1.5. At 1.5 the average caption shrinks from about 164 to 54 (the paper does not state the unit). A model that says less has fewer chances to invent things, so CHAIR alone rewards broken output.

InstructBLIP shows it sharply. At $\gamma = 0.6$ caption-level CHAIR is 3.42 but object-level CHAIR is 14.02, worse than no steering, with captions roughly halved. LLaVA-1.5 goes the other way at 1.5: average length balloons from 83 to 275.

Two details are worth knowing. LLaVA-NeXT scores better at $\gamma = 0.8$ (22.28 and 5.14) than at the chosen 0.6, so the reported setting is not simply the CHAIR optimum. And for InstructBLIP, Table 1 lists an average length of 100.26 for SSL, while the sweep table gives 102.86 at the chosen $\gamma = 0.1$ and puts 100.26 in the 0.2 row.

**Layer choice.** Middle layers work best for LLaVA-NeXT, while LLaVA-1.5 also responds to its first and deep layers, and InstructBLIP to shallow ones. The main text names layer 15 as best for LLaVA-NeXT and the setup section names 16, perhaps an indexing convention. The main-text sweep also says it uses $\gamma = 0.8$, while the appendix says 0.6 for the same model.

The paper does not describe a split that separates tuning $\gamma$ and the layer from reporting the final CHAIR numbers. If the 500 evaluation images informed those choices, the gains are optimistic.

## The transfer claim

The SAE was trained on LLaVA-NeXT-8b. The same two vectors are then added to LLaVA-1.5-7b and InstructBLIP-7b, and hallucination mostly drops. The authors read this as the directions generalizing across architectures.

From outside the paper: LLaVA-NeXT-8b uses a Llama 3 language model, while LLaVA-1.5-7b and InstructBLIP-7b use Vicuna. All have 4,096-dimensional states, so the vectors fit. Fitting is not the same as meaning the same thing, because two separately trained networks have no reason to share a coordinate system.

A direction from one model landing on "faithfulness" in another would be remarkable. A simpler story is also available: any sizeable perturbation of image tokens changes captioning behaviour, and $\gamma$ and the layer were then tuned per model until CHAIR improved. The paper cannot distinguish these, because it never steers with a random vector.

## What the examples show

The appendix offers side-by-side captions. In the LLaVA-NeXT cat example, the original caption describes a whole blue bicycle, and the steered one mentions a bicycle wheel with a red brake. In other examples the steered captions still contain doubtful details, and one InstructBLIP rewrite of a park scene talks about several benches at different heights.

These are illustrations chosen by the authors, so they show what the method can do and not how often it does it.

## Critique

**What is strong.**

- The pipeline is small, cheap and easy to reproduce: two latent indices, one layer, one scalar.
- Feature selection uses a training split, with held-out statistics and a classifier with random-latent controls.
- Reverse-SSL tests the causal direction, which many steering papers skip.
- The full $\gamma$ sweeps are published, including the settings that break.

**What is missing.**

- **A random-direction steering control** with the same $\gamma$ and layer. This is the single most important gap.
- **A dense baseline.** The difference of mean residual vectors between the two classes costs nothing and needs no SAE. Without it we cannot say the SAE helps.
- **Activation-steering competitors.** All baselines are decoding methods, although related steering work is cited. Compare the approach in [activation steering decoding](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language).
- **A position ablation** for image-only and output-only steering.
- **A length-controlled metric**, since CHAIR can be gamed by saying less or differently.

**What would change my mind.** I would accept that these SAE latents specifically encode faithfulness if three things held on a split not used for tuning. Random vectors pushed with the same $\gamma$ should fail to lower CHAIR at matched caption length. The class-mean difference vector should do clearly worse than $d_{faith}$ and $d_{hall}$. And the InstructBLIP gain should survive more seeds with more images.

## What to take away

If you want to try this, treat it as a recipe for a hypothesis. Label residual vectors by a ground truth you trust, pick latents by class gap, and scale the push by each token's length so that one knob means the same thing everywhere. Then run the random-vector control before believing the number.

The interpretability story is the more tentative part. Two latents that separate hallucinated from real object words at 73% accuracy are a real signal, but a partial one. For a related look at internal knowledge signals in language models, see [Do I know this entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models).

## References

- Zhenglin Hua, Jinghan He, Zijun Yao, Tianxu Han, Haiyun Guo, Yuheng Jia, Junfeng Fang. *Steering LVLMs via Sparse Autoencoder for Hallucination Mitigation.* Findings of EMNLP 2025. [https://aclanthology.org/2025.findings-emnlp.572/](https://aclanthology.org/2025.findings-emnlp.572/)
- Kaichen Zhang, Yifei Shen, Bo Li, Ziwei Liu. *Large Multi-modal Models Can Interpret Features in Large Multi-modal Models.* arXiv 2411.14982 (source of the SAE).
- Related on this site: [Activation steering decoding](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language), [AxBench](/blog/paper-reading/ai-interpretability/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders).
