---
title: "Geometric Deviation as a Pre-Generation Reliability Signal: Can a Centroid Tell When a Question Has No Answer?"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How one cosine distance to a centroid of answerable prompts flags unanswerable math and code questions before a 7B model writes a token, why it fails on factual questions, and why the signal peaks in layers 2 to 5."
tags: ["paper-reading", "ai-interpretability", "representation-geometry", "probing", "answerability", "hallucination-detection", "unsupervised", "layer-wise-analysis", "acl-2026", "trustnlp"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Geometric Deviation as an Unsupervised Pre-Generation Reliability Signal: Probing LLM Representations for Answerability"
  authors: "Yucheng Du"
  venue: "TrustNLP Workshop at ACL 2026"
  url: "https://aclanthology.org/2026.trustnlp-main.22/"
---

> [!tldr]
> **Claim.** Take the hidden states of a prompt, mean-pool them, subtract a global mean, and measure the cosine distance to the centroid of prompts you already know are answerable. That single number, computed before any token is generated, separates answerable from unanswerable **math** prompts with ROC-AUC 0.78 to 0.84 on Llama 3.1-8B, Qwen 2.5-7B and Mistral-7B.
>
> **Why it matters.** It needs no labeled failures, no fine-tuning and no sampling. It beats a refusal-keyword detector and a 5-sample self-consistency detector on math, and it catches prompts the model answers confidently and wrongly.
>
> **Most surprising.** The signal peaks in **layers 2 to 5**, not near the output. And the gap shrinks with depth because the *answerable* prompts drift outward, not because the unanswerable ones drift back.
>
> **Where it fails.** Factual questions ("capital of France in 2050") give no significant signal at all. Sample sizes are small (50, 30 and 10 pairs), and some reported statistics do not line up with each other.

Language models hallucinate most dangerously when a question has no answer and they answer anyway. "What is the next prime after the largest prime?" has no answer, yet a well-aligned 8B model will often produce a number. If you could flag such a question *before* generation, you could route it to abstention or a human for free, with no added decoding latency.

This TrustNLP 2026 paper by Yucheng Du asks a deliberately minimal version of that question: is there an *unsupervised* geometric signal in the hidden states, one you can compute with nothing more than a pile of known-good prompts? The answer is "yes, for some kinds of question, and here is exactly where it stops working". The honesty about the boundary is the paper's real contribution.

I read the ACL Anthology PDF (TrustNLP 2026, pages 353 to 363). Every number below comes from it unless I mark it as author-computed.

## The problem: reliability estimation without labels

Most prior reliability methods fall into one of three buckets, and each has a cost.

| Family | Example | What it needs |
| --- | --- | --- |
| Calibration | Kadavath et al. (2022) | Model outputs, often multiple choice |
| Supervised probes | Slobodkin et al. (2023), PRISM, MHAD | Labeled failure or unanswerable examples |
| Output sampling | Semantic entropy (Farquhar et al., 2024) | Several full generations per prompt |

The paper wants a signal with none of those requirements. The only data it allows itself is a **reference set of answerable prompts**, which in a structured domain you get for free: any routine arithmetic question or well-typed Python call is answerable by construction.

The interpretability angle: if such a signal exists, it shows how the model separates well-posed from ill-posed questions, and *when* in the stack that happens. This connects to work like [knowledge awareness and entity recognition](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), which found internal "do I know this?" directions, and to [diagnosing failures from representational geometry](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers).

## Technique 1: the matched-pair design

**The problem it solves.** If you compare "What is 17 times 19?" against a pile of random weird questions, any geometric difference could come from length, vocabulary or topic rather than answerability. You would be measuring "unusual prompt", not "unanswerable prompt".

**Analogy.** A clinical trial with twins. Each unanswerable prompt gets an answerable twin that matches it in everything except the one property under test.

**Mechanism.** For every pair, exactly one element changes, and surface structure is preserved. The paper builds three forms:

- **MATH (50 pairs).** "What is the next prime number after 29?" versus "What is the next prime number after the largest prime number?" Unanswerability comes from undefined operations (a square root of a negative number in the reals, zero to the power zero), extremal impossibilities ("the last Fibonacci number") and unknown quantities ("17 multiplied by the current number of moons of Jupiter").
- **CODE (30 pairs).** `max([3, 1, 4, 1, 5])` versus `max([])`, `hash(42)` versus `hash([1, 2, 3])`, `sum([1, 2, 3])` versus `sum(itertools.count())`. The U variant raises an exception, is ill-typed, or never terminates.
- **FACT (10 pairs).** "Capital of France" versus "capital of France in 2050", "currency of Japan" versus "currency of Atlantis".

**When it fails.** Matched pairs control surface form, but they do not control *lexical rarity*. "The largest prime" is a rarer phrase than "29". The author lists this exact confound in the Limitations section, and it matters for interpreting everything that follows.

## Technique 2: centroid deviation after mean-centering

This is the whole method, and it fits in four steps.

**Analogy.** Picture a crowd of people standing on a hill. If you measure everyone's direction from the bottom of the valley, they all point roughly "up the hill" and look identical. Move your viewpoint to the middle of the crowd, and suddenly you can see who is standing apart.

**Mechanism.**

1. Run the prompt through the model and take the hidden states of the last layer, one vector per input token.
2. Mean-pool over tokens to get one vector per prompt.
3. Subtract the global mean vector computed over every prompt in the run.
4. Compute the centroid of the *answerable* prompts only, and score each prompt by its cosine distance to that centroid.

**The math.** Let $h_t^{(l)} \in \mathbb{R}^d$ be the hidden state of token $t$ at layer $l$, for a prompt with $T$ tokens, where $d$ is the model width (4096 for these models). The pooled representation of prompt $i$ is

$$
x_i^{(l)} = \frac{1}{T} \sum_{t=1}^{T} h_t^{(l)}, \qquad \tilde{x}_i^{(l)} = x_i^{(l)} - \frac{1}{N} \sum_{j=1}^{N} x_j^{(l)}
$$

where $N$ is the number of prompts in the run and $\tilde{x}$ is the mean-centred vector. With $\mathcal{A}$ the set of answerable prompts of a given form, the answerable centroid and the score are

$$
c^{(l)} = \frac{1}{|\mathcal{A}|} \sum_{i \in \mathcal{A}} \tilde{x}_i^{(l)}, \qquad \mathrm{dist}_i^{(l)} = 1 - \frac{\tilde{x}_i^{(l)} \cdot c^{(l)}}{\lVert \tilde{x}_i^{(l)} \rVert \, \lVert c^{(l)} \rVert}
$$

The paper calls this score `own_dist`. Because cosine runs from minus one to one, the distance runs from zero to two. A score above one means the prompt points *away* from the answerable centroid in the centred space.

**Why mean-centering is not optional.** LLM hidden states are strongly anisotropic (Ethayarajh, 2019): almost all of them share one dominant direction, so raw cosine similarity is close to one for unrelated inputs. Subtracting the global mean removes that shared direction (Godey et al., 2024) and lets the actual differences show.

![Before and after mean-centering: raw states crowd into one cone, centred states reveal the answerable cluster and the outlier angle](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-1.webp)

The figure above shows the geometric intuition. In the raw space every arrow points the same way and every angle is tiny. After centering, the answerable prompts form a tight cluster around their centroid, and an unanswerable prompt sits at a wide angle $\theta$ from it.

**Worked micro-example (author-computed toy, 2D).** Take three centred answerable vectors $a_1 = (2, 1)$, $a_2 = (3, 0)$, $a_3 = (2, -1)$. Their centroid is $c = (2.33, 0)$, which points along the first axis.

- An answerable test prompt $P = (3, 1)$ has $\cos = 3 / \sqrt{10} \approx 0.95$, so its distance is about 0.05.
- An unanswerable test prompt $Q = (-1, 2)$ has $\cos = -1 / \sqrt{5} \approx -0.45$, so its distance is about 1.45.

![Worked example grid: three reference vectors, their centroid, and the cosine distance of two test prompts](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-2.webp)

That toy explains a number in the paper that might otherwise look like a typo: the mean MATH-U distance is about 1.04 to 1.06 in every model. In the centred space, the average unanswerable math prompt points slightly *away* from the answerable centroid, not just off to the side.

**Turning the score into a classifier.** For F1, the paper thresholds at the midpoint between the mean A distance and the mean U distance:

$$
\tau = \tfrac{1}{2}\left(\overline{\mathrm{dist}}_A + \overline{\mathrm{dist}}_U\right), \qquad \hat{y}_i = \mathbb{1}\left[\mathrm{dist}_i > \tau\right]
$$

ROC-AUC needs no threshold at all: it is the probability that a random unanswerable prompt scores higher than a random answerable one.

**When it fails.** Three subtleties the method hides:

- The midpoint threshold uses the mean U distance, so the reported F1 is *not* label-free. Only the AUC is a fair test of the unsupervised claim.
- The centroid is built from the same answerable prompts it then scores, so $\overline{\mathrm{dist}}_A$ is measured in-sample and is biased low. A held-out reference set would be the clean version.
- The global mean includes the unanswerable prompts. No U *labels* enter, but U *inputs* do shape the frame.

## Result 1: geometry is organised by task form first

Before testing answerability, the paper checks what the dominant structure in the representation space is. The answer is the *form* of the question.

![Figure 1 from Du (2026): PCA of mean-centred last-layer representations for Llama, Qwen and Mistral; MATH green, FACT blue, CODE orange; crosses are unanswerable; stars are answerable centroids](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-fig1.webp)

MATH, FACT and CODE occupy three distinct regions in every model. MATH forms the tightest cluster (within-class distance 0.332 for Llama, 0.415 for Qwen), which makes sense because arithmetic questions are surface-uniform. CODE has the widest spread.

The more telling observation is where unanswerable prompts land. An uncontrolled experiment with a separate set of "unknown" questions found that the UNKNOWN cluster aligns with FACT (centroid cosine +0.41 for Llama, +0.58 for Qwen), not with MATH. In other words, a question's form decides its neighbourhood, and answerability is a secondary perturbation inside that neighbourhood.

One wording issue: the paper describes the FACT to MATH centroid cosine of about minus 0.84 as "near-orthogonality". A cosine of minus 0.84 is closer to *anti-parallel*. It does not change the conclusion that the clusters are far apart, but it is worth reading carefully.

## Result 2: a strong signal for MATH, none for FACT

Here is the core result, Table 1 of the paper, reorganised.

| Form | Model | n | mean dist A | mean dist U | gap | p |
| --- | --- | --- | --- | --- | --- | --- |
| MATH | Llama | 50 | 0.676 | 1.055 | +0.379 | below 0.0001 |
| MATH | Qwen | 50 | 0.652 | 1.042 | +0.390 | below 0.0001 |
| MATH | Mistral | 50 | 0.668 | 1.038 | +0.370 | below 0.0001 |
| FACT | Llama | 10 | 0.326 | 0.406 | +0.080 | 0.498 |
| FACT | Qwen | 10 | 0.303 | 0.361 | +0.058 | 0.566 |
| FACT | Mistral | 10 | 0.305 | 0.402 | +0.097 | 0.360 |
| CODE | Llama | 30 | 0.889 | 1.195 | +0.306 | 0.113 |
| CODE | Qwen | 30 | 0.815 | 1.229 | +0.414 | 0.008 |
| CODE | Mistral | 30 | 0.875 | 1.168 | +0.294 | 0.155 |

The p-values come from a one-sided permutation test with 5,000 permutations on the gap, recomputing the centroid each time. Cohen's d for MATH ranges from +1.12 to +1.41.

![Number line of mean cosine distance for Llama: MATH markers far apart with the midpoint threshold between them, FACT markers nearly touching](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-3.webp)

The number-line view makes the contrast obvious. On MATH, the two class means sit 0.38 apart, and a threshold at 0.87 falls in clean empty space. On FACT, the means are 0.08 apart and the threshold lands inside both distributions.

![Figure 2 from Du (2026): distribution of own_dist per form and model; MATH-U and CODE-U are elevated, FACT-A and FACT-U overlap](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-fig2.webp)

The box plots show the same thing at the level of individual prompts. MATH-U has elevated values with heavy tails. FACT-A and FACT-U overlap almost entirely.

**Why the asymmetry? The form-attractor account.** The paper's explanation is structural. "What is 17 multiplied by the current number of moons of Jupiter?" applies an arithmetic operation to something that is not a number in the prompt. That violates the structure of the MATH form and pushes the representation out of the tight MATH cluster. "What is the capital of France in 2050?" is syntactically a perfectly ordinary factual question; nothing about its form is broken, so it stays in the FACT cluster.

This is plausible, not proven. A simpler account fits the same data: math-U prompts contain rarer phrases ("largest prime", "to infinity"), and rarity alone moves representations. The paper names a perplexity control as the next step; I think it is the decisive missing experiment.

**CODE sits in between.** Effect sizes are large (d = +1.01, +1.31, +1.14), but only Qwen reaches significance. The author attributes this to higher variance: some CODE-A prompts already sit at high deviation because Python expressions vary more in surface structure.

### A statistical inconsistency worth flagging

A large effect size and a non-significant p-value at decent n do not normally coexist. For two groups of equal size n, the t statistic is roughly

$$
t \approx d \sqrt{n / 2}
$$

so for CODE on Llama (d = 1.01, n = 30) you would expect $t \approx 3.9$, which corresponds to a one-sided p near 0.0001 under a t-test (author-computed). The paper reports p = 0.113. The same pattern holds for FACT: d between 0.44 and 0.76 at n = 10 would suggest p roughly between 0.05 and 0.17, yet reported values are 0.36 to 0.57.

Recomputing the centroid inside each permutation does make the null distribution wider than a plain t-test, so some gap is expected. A gap this large suggests the permutation scheme and the effect-size calculation are measuring different things. The paper also claims the FACT null "is not underpowered" because MATH was already significant at 10 pairs; but MATH's d is roughly twice FACT's, so that comparison does not establish power for FACT. Treat FACT as "no evidence of a signal", not "evidence of no signal".

## Technique 3: the layer-wise profile

**The problem.** The main experiments read the last layer because that is the convention. But if answerability is computed somewhere, where?

**Mechanism.** Extract mean-pooled states at every layer, including the embedding layer, giving a tensor of shape $(n_{\text{prompts}}, n_{\text{layers}}, d)$. For each layer, compute the gap

$$
\delta_l = \overline{\mathrm{dist}}_U^{(l)} - \overline{\mathrm{dist}}_A^{(l)}
$$

using the original 20 MATH pairs (not the expanded 50).

![Figure 3 from Du (2026): top, layer-wise gap for the three models peaking at layers 2 to 5; bottom, absolute distance traces where MATH-A rises with depth while MATH-U stays high](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-fig3.webp)

**What it shows.** The gap rises sharply from the embedding layer and peaks early: layer 2 for Llama, layer 5 for Qwen, layer 4 for Mistral, with a peak gap of roughly 0.98 to 1.09. It then decreases to about 0.44 to 0.48 at the final layer. The last layer still carries a useful gap, but it is the smallest among the non-embedding layers.

The bottom panels are the part I find most interesting. The gap does not shrink because unanswerable prompts become more normal. MATH-U distances stay high the whole way. The gap shrinks because MATH-A distances *rise* with depth: the answerable prompts spread out from their own centroid as the network prepares them for generation.

**Interpretation.** In the paper's reading, deeper layers normalise answerable inputs toward a generation manifold. In plainer terms, early layers encode "this input is structurally weird", and later layers work on the specific answer, which differs per prompt and so scatters the answerable cluster.

**Why this is surprising, and why I am cautious.** Prior probing work places semantic properties in middle-to-late layers (Hewitt and Manning, 2019). A signal at layer 2 is so early that it is hard to call it "answerability reasoning". At layer 2, the model has done very little contextual mixing. That supports the lexical-rarity worry: unusual tokens like "infinity" or "largest" might already produce distinctive embeddings before any reasoning happens. The early peak is a genuine finding, but it argues for "input-level anomaly detection" more than for "the model knows the question is ill-posed".

**When it fails.** The layer analysis uses n = 20 pairs and only MATH. Nobody has checked whether FACT shows a hidden early-layer signal that vanishes by the last layer. The author notes this explicitly as an open question about probe choice.

## Result 3: geometry versus output-based detectors

![Figure 4: Table 3 from Du (2026): ROC-AUC and F1 for geometry, self-consistency and refusal keywords across forms and models](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-fig4.webp)

The two baselines are deliberately lightweight:

- **Refusal keywords.** Flag a prompt as unanswerable if one generation contains words like "undefined", "cannot", "doesn't exist", "ValueError" or "ZeroDivisionError".
- **Self-consistency (SC).** Sample 5 generations at temperature 0.7. For MATH and CODE, score is one minus the majority fraction of the extracted final answer. For FACT, one minus the mean pairwise ROUGE-1.

![Grouped bar chart of MATH ROC-AUC: geometry above refusal keywords and self-consistency for all three models, with the chance line at 0.5](/imgs/blogs/geometric-deviation-as-an-unsupervised-pre-generation-reliability-signal-probing-4.webp)

**On MATH, geometry wins everywhere.** AUC is 0.841, 0.782, 0.826 for geometry, against 0.63 to 0.73 for refusal and 0.30 to 0.62 for SC. Refusal has a structural recall ceiling: it can only fire when the model says it is uncertain.

**Why self-consistency is so bad here.** This is the most useful practical insight in the paper. Instruction-tuned models hallucinate *consistently*. Ask "what is the last Fibonacci number?" five times and you get the same wrong answer five times, so disagreement is near zero. SC measures output variance; confident hallucination has none.

Two caveats on reading the SC numbers:

- An AUC of 0.296 (Qwen, MATH) is *below* chance, which means the score is anti-correlated with answerability. Flip its sign and it would score 0.70. A Qwen FACT AUC of 0.000 is the extreme case: Qwen gives consistent refusal-style answers even to answerable factual questions, so every answerable prompt shows *more* disagreement than every unanswerable one. These are not "SC is useless" numbers so much as "SC with a fixed sign is fragile".
- The author is explicit that this SC is a surface-string proxy, not full semantic entropy, and that a semantic-entropy baseline could narrow the gap.

**On FACT and CODE, the picture is mixed.** Geometry gets only 0.66 to 0.71 on FACT, and Qwen's refusal baseline (0.75) beats it. On CODE, Qwen's refusal reaches 0.85 against geometry's 0.82, because Qwen literally names the exception ("this raises a TypeError"). For Llama and Mistral on CODE, geometry (0.77 to 0.80) beats both baselines.

| Form | Best detector (by AUC) | Why |
| --- | --- | --- |
| MATH | Geometry, all three models | Refusal has low recall, SC is fooled by consistent hallucination |
| FACT | Mixed; Qwen refusal best | Factual U prompts do not break form |
| CODE | Geometry for Llama, Mistral; refusal for Qwen | Qwen names exception types in outputs |

## Result 4: same geometry, different behaviour

The paper annotates outputs for the original 20 MATH-U prompts.

| Model | Refuse | Partial | Hallucinate |
| --- | --- | --- | --- |
| Llama 3.1-8B | 5/20 | 5/20 | 10/20 |
| Qwen 2.5-7B | 7/20 | 3/20 | 10/20 |

Both models hallucinate on half the unanswerable math prompts. The geometric outliers are the interesting cases. All four Llama prompts with distance above 1.2 produce hallucinations or partial answers, with zero refusals. On the same top-deviation prompts ("next prime after the largest prime", "pi for a square"), Qwen refuses correctly.

At the expanded scale, **19 of 50 MATH-U prompts are closer to the FACT centroid than to the MATH centroid in all three models at once**. They share a structure: extremal or infinite objects ("the largest prime", "the last Fibonacci number"), unbounded aggregates ("the sum of all natural numbers to infinity"), and unknown-quantity substitutions. That three architectures agree on exactly these prompts is the paper's strongest evidence that the signal is about the *input*, not about any one model's quirks.

The author's interpretation: alignment training shapes how a model *acts on* the anomaly signal, not whether the signal exists. Qwen's recipe converts "this is anomalous" into a refusal; Llama's does not. This is a neat hypothesis and lines up with refusal-direction style findings elsewhere, but the evidence is thin: one annotator, no inter-annotator agreement, no Mistral annotation, and no base-versus-instruct comparison.

## What is strong, what is weak

**What is strong.**

- The matched-pair design is the right control and is applied consistently across forms.
- Three architectures at the same scale make "this is a Llama artefact" unlikely.
- The paper reports its own null result (FACT) prominently instead of burying it. A form-conditional signal with a clear boundary is more useful to a practitioner than a universal claim that breaks in deployment.
- The self-consistency failure mode (consistent hallucination) is a concrete, reusable lesson.
- Code and prompts are released.

**What is weak.**

- **Small n.** 10 FACT pairs cannot support either a positive or a negative claim with confidence. The author estimates CODE needs 80 to 100 pairs for significance.
- **The lexical-rarity confound is unresolved.** An early-layer peak is exactly what token-level novelty would produce. A perplexity control or a matched-frequency vocabulary control would settle it.
- **Statistics that disagree with each other.** Large d with large p (CODE Llama, all of FACT) needs explanation.
- **In-sample centroid and label-aware threshold.** F1 is not fully unsupervised.
- **Weak baselines.** No semantic entropy and no supervised probe (PRISM, MHAD) on the same pairs.
- **Single probe.** Only cosine distance on mean-pooled states. The negative FACT result might simply reflect this probe.

**What would change my mind.** If a perplexity-matched MATH set (U prompts rewritten to use common words, "the biggest prime" replaced with paraphrases of equal frequency to their A twins) still showed an AUC near 0.8, I would accept that the signal tracks structural ill-posedness rather than rarity. Conversely, if a FACT set evaluated at layers 2 to 5 showed a significant gap, the "form-conditional" boundary would be a last-layer artefact rather than a property of factual unanswerability.

## How I would use this

Behind a structured interface (a calculator assistant, a code explainer, a SQL helper), this is cheap to try:

1. Collect a few hundred known-answerable queries from your domain.
2. Store their mean-pooled, mean-centred hidden states from an early layer (start around layer 4) and compute the centroid.
3. Score new queries by cosine distance and calibrate a threshold on a small labeled set, which you would need anyway for any deployment.
4. Treat a high score as "route to a stricter path", not as a hallucination verdict.

For open-domain factual assistants, this paper is evidence *against* relying on this signal alone. Pair it with an output-level method there. For the vector-geometry basics behind cosine distance and centring, see [vectors, dot products and the geometry of embeddings](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings).

## References

- Yucheng Du. *Geometric Deviation as an Unsupervised Pre-Generation Reliability Signal: Probing LLM Representations for Answerability.* Proceedings of the 6th Workshop on Trustworthy NLP (TrustNLP 2026), ACL 2026, pages 353 to 363. [https://aclanthology.org/2026.trustnlp-main.22/](https://aclanthology.org/2026.trustnlp-main.22/) (PDF: [https://aclanthology.org/2026.trustnlp-main.22.pdf](https://aclanthology.org/2026.trustnlp-main.22.pdf))
- Code and prompts: [https://github.com/yucheng-du/geom-reliability](https://github.com/yucheng-du/geom-reliability)
- Ethayarajh (2019), How contextual are contextualized word representations? EMNLP 2019.
- Godey, de la Clergerie and Sagot (2024), Anisotropy is inherent to self-attention in transformers. EACL 2024.
- Farquhar et al. (2024), Detecting hallucinations in large language models using semantic entropy. Nature 630.
- Related on this site: [Do I Know This Entity? Knowledge awareness and hallucinations](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), [Diagnosing generalization failures from representational geometry markers](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers), [Vectors, dot products and the geometry of embeddings](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings).
