---
title: "AxBench: Prompting Beats Every Steering Vector, and Averages Beat Sparse Autoencoders"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How AxBench tests concept detection and steering across 500 concepts per site on Gemma-2, why sparse autoencoders lose to a difference of two averages, and how the rank-1 method ReFT-r1 narrows the gap to prompting."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - axbench
  - steering
  - activation-steering
  - sparse-autoencoders
  - difference-in-means
  - representation-finetuning
  - benchmark
  - gemma-scope
  - icml-2025-spotlight
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-fig1.webp"
excerpt: "Stanford's AxBench puts sparse autoencoders, steering vectors, finetuning and plain prompting through the same two exams. Prompting wins steering, a difference of averages ties for first in detection, and SAEs trail on both."
paper:
  title: "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders"
  authors: "Zhengxuan Wu, Aryaman Arora, Atticus Geiger, Zheng Wang, Jing Huang, Dan Jurafsky, Christopher D. Manning, Christopher Potts"
  venue: "ICML 2025 (Spotlight)"
  url: "https://arxiv.org/abs/2501.17148"
---

> [!tldr]
> **Claim.** If you want a language model to talk about a chosen concept, write a prompt. Across 500 concepts at each of four sites in Gemma-2, prompting has the best average steering score (0.894 out of 2), finetuning follows, and nearly every method that edits activations is far behind.
>
> **Why it matters.** Sparse autoencoders (SAEs) were promoted partly as a way to find steering handles without labels. Here they score 0.165 on steering and 0.695 AUROC on detection. Subtracting two averages scores 0.239 and 0.942.
>
> **The new method.** ReFT-r1 trains one direction per concept to detect and steer at the same time. It is the only activation method in the same range as finetuning, at 0.543.
>
> **Most surprising result.** Choosing the SAE feature that detects a concept best lifts AUROC from 0.695 to 0.917, and steering does not improve at all.
>
> **Where it breaks.** The SAE result also grades the labels attached to SAE features, not only the features. Scores come from one LLM judge, on one model family, for the single skill of inserting a concept.

In 2024 Anthropic turned up one feature inside Claude and got a model obsessed with the Golden Gate Bridge. It was a vivid demo of a larger hope: open the model, find the dial for a concept, turn it. No training run and no prompt that a user can talk around.

A demo shows that a dial exists. It does not show that the dial is better than typing "please mention the Golden Gate Bridge". Wu, Arora and colleagues at Stanford built AxBench to run that comparison for hundreds of concepts, with prompting and finetuning in the race.

![Figure 1 from Wu et al. (2025): average concept detection against average model steering for every method. Prompting sits alone at the top; the SAE sits low on both axes](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-fig1.webp)

The scatter above is the whole result. Right means better at noticing a concept, up means better at producing it. Many methods reach the right edge, but few leave the bottom.

## The problem: steering had demos but no scoreboard

Three families of tools can push a model toward a behavior, and they had rarely been compared directly.

| Family | What it changes | What you need first |
| --- | --- | --- |
| Prompting | The input text | A sentence describing the goal |
| Finetuning (full, LoRA, LoReFT) | Weights, or a learned module | Example responses |
| Representation steering | The hidden activations during the forward pass | A direction for the concept |

The third family is attractive because it promises control that is light and inspectable. The paper cites earlier work noting that steering benchmarks covered only a few methods at toy scale. Many also relied on fixed tasks or a fixed text prefix, which says little about long, open-ended answers.

SAEs have an extra problem. An SAE learns a large dictionary of directions from unlabeled activations, then a second LLM writes a description for each one. There is no true list of features to check against. Our notes on [scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders) cover how much of the field leans on proxy metrics for this reason.

AxBench sidesteps the missing answer key. It starts from a concept written in English, manufactures labeled data for it, and asks every method the same two questions.

## Contributions

1. **A benchmark with two axes.** Concept detection asks whether a method can tell that a concept is present. Model steering asks whether it can make the concept appear.
2. **CONCEPT500.** Data for 500 concepts at each of four sites: layers 10 and 20 of Gemma-2-2B, and layers 20 and 31 of Gemma-2-9B, both instruction-tuned.
3. **A broad comparison.** SAEs, five other direction-finding methods, gradient attribution, bag-of-words, prompting and three kinds of finetuning.
4. **ReFT-r1.** A rank-1 method that learns detection and steering jointly.
5. **Supervised dictionaries.** ReFT-r1 and DiffMean directions for about 16,000 concepts, released as replacements for SAE dictionaries.

## Method

### Building an exam from a one-line concept

**Problem.** To score detection you need text where you know the concept is present or absent. Nobody has labeled data for thousands of phrases such as "error messages related to system calls".

**Analogy.** Think of training a sniffer dog. You hide the target scent in some boxes and leave other boxes clean. For the final test you add boxes that smell similar, because a dog that only passes the easy test may have learned the wrong cue.

![Figure 2 from Wu et al. (2025): the two tasks, the synthetic data pipeline for the concept Golden Gate Bridge, and how SAEs and supervised dictionaries use an LLM at opposite ends](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-fig2.webp)

**Mechanism.** The boxes map onto three kinds of response, shown in the middle panel:

- **Positive.** gpt-4o-mini answers an instruction while working the concept in.
- **Negative.** The Gemma model being studied answers an instruction normally. These are shared across concepts to save money.
- **Hard negative, evaluation only.** gpt-4o-mini uses a word linked to the concept in a different sense. For the Golden Gate Bridge, the figure uses the Bay Bridge as the contrast.

Each concept gets 144 training examples, half positive, and about 72 evaluation examples. The paper puts the cost at roughly 0.8 US cents per concept. At 16,000 concepts that is about 130 US dollars of generation by my arithmetic, tiny next to training a large SAE.

**When it fails.** Positives come from gpt-4o-mini and ordinary negatives come from Gemma. A detector could partly learn whose writing it is reading. The bag-of-words baseline, which only counts words, reaches 0.914 AUROC, so surface cues carry a lot of signal. The authors say openly that this baseline exploits statistical biases in LLM-written data.

### Scoring detection and steering

**Detection.** Every method produces a score per token, but labels apply to the whole passage. The paper takes the largest token score:

$$
\hat{y}_{\text{Detect}} = \max_{i}\ \Psi_{\text{Detect}}(h_i)
$$

Here $h_i \in \mathbb{R}^{d}$ is the hidden vector of token $i$ at the chosen layer, $d$ is the width of the model, and $\Psi_{\text{Detect}}$ maps that vector to one number. One token that shouts "bridge" is enough to flag the passage. Results are reported as AUROC, the chance that a random positive outranks a random negative.

One wrinkle: Section 3.2 describes this maximum, while Section 5.1 says passage scores use the mean over tokens. The two can rank methods differently, so check the released code before you reproduce Table 1.

**Steering.** The model answers Alpaca-Eval instructions while its activations are edited. An LLM judge then gives 0, 1 or 2 on three questions: is the concept there ($c$), is the answer related to the instruction ($r$), and is it fluent ($f$)? The overall score is a harmonic mean:

$$
S = \frac{3}{\dfrac{1}{c} + \dfrac{1}{r} + \dfrac{1}{f}}, \qquad S = 0 \text{ if any of } c, r, f \text{ is } 0
$$

**Why not an ordinary average?** An untouched model writes a fluent, relevant answer with no concept in it. Ratings of 0, 2 and 2 would average to 1.33 for doing nothing. The harmonic mean returns 0.

![Three ratings and their harmonic mean for four strengths of push, using illustrative ratings: doing nothing and pushing too hard both score zero](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-3.webp)

Read the four panels as one dial being turned up. Ratings of 1, 2 and 2 give ${3/(1 + 0.5 + 0.5) = 1.5}$. Losing one point of relevance drops that to 1.2, and losing all of it drops it to 0. The useful range sits in the middle.

**Picking the strength.** Each activation method tries 14 steering factors per concept. Ten instructions are split in half: five choose the best factor and five supply the reported score. This is generous, since each method gets its own best dial setting for every concept, and it is also fair, since the test half is held out.

### DiffMean: the baseline that is just two averages

**Problem.** We want a direction for a concept without a training loop.

**Analogy.** To find which way is uphill, stand at the average position of the hikers in the valley, then at the average position of those on the ridge. The line between the two spots points up. Individual hikers wander, but the averages do not.

**Mechanism.** Collect the hidden vectors of all tokens in positive examples and average them. Do the same for negatives. Subtract.

$$
w_{\text{DiffMean}} = \frac{1}{|H^{+}|}\sum_{h_i^{+} \in H^{+}} h_i^{+} \;-\; \frac{1}{|H^{-}|}\sum_{h_i^{-} \in H^{-}} h_i^{-}
$$

$H^{+}$ and $H^{-}$ are the sets of token vectors from positive and negative examples, and $w \in \mathbb{R}^{d}$ is then scaled to length 1. The same vector serves both tasks:

$$
\Psi_{\text{Detect}}(h_i) = h_i \cdot w, \qquad \Phi_{\text{Steer}}(h_i) = h_i + \alpha\, w
$$

The dot product reads how far a token sits along $w$. Steering slides the token along $w$ by $\alpha$, which is the steering factor times the largest activation seen for that concept.

![Two illustrative clouds of token vectors, the arrow between their averages, and the same arrow used to read one token and to push another](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-1.webp)

**Worked example.** Work in two dimensions. Let the positive mean be $(3, 2)$ and the negative mean $(1, 1)$.

- The difference is $(2, 1)$, with length $\sqrt{5}$, so $w \approx (0.894, 0.447)$.
- A token at $(1, 2)$ gets a detection score of ${0.894 + 0.894 = 1.79}$.
- Steering with $\alpha = 2$ moves it to about $(2.79, 2.89)$, and its new score is ${3.79}$: exactly 2 higher.

**When it fails.** The averages mix in anything that differs between the two sets, including style and length. DiffMean also never checks what the push does to the output. It was built to separate, and the hope is that separating and causing are the same thing. The results say they often are not.

The same recipe drives [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), which use mean differences to monitor and steer character traits.

### ReFT-r1: train the direction on both jobs

**Problem.** A probe learns to detect but never sees the generated text. A supervised steering vector learns to raise the probability of good text but never learns when the concept is present. Each is blind to one half.

**Analogy.** Picture a thermostat. One wire both senses the room and tells the heater how hard to run. If either half is wrong, the room is uncomfortable, so tuning on comfort improves both. In ReFT-r1, the wire is a single vector $w$: it senses the concept, and the strength of what it senses sets the size of the push.

**Mechanism.** During training, for each example:

1. Take the dot product of every token with $w$, and set negatives to zero. These are the detection scores.
2. Keep the $k$ largest scores in the sequence and average them.
3. Add $w$, scaled by that average, to every token.
4. Ask the model for the target response and measure the language-modeling loss.
5. Add a small penalty on the scores that were not in the top $k$, so stray tokens go quiet.

**Math.** The detection score is a rectified dot product, and the edit uses the mean of the top $k$ scores:

$$
\Psi(h_i) = \mathrm{ReLU}(h_i \cdot w), \qquad \Phi(h_i) = h_i + \left(\frac{1}{k}\,\big\lVert \mathrm{TopK}(\Psi(h)) \big\rVert_1\right) w
$$

Scores are never negative, so the L1 norm $\lVert\cdot\rVert_1$ is simply their sum. Training minimizes

$$
\min_{w}\; -\sum_{t=1}^{n} \log P^{\Phi}_{\text{LM}}(y_t \mid y_{\lt t}, x) \;+\; \lambda \sum_{a_i \notin \mathrm{TopK}(\Psi(h))} \lVert a_i \rVert_1
$$

where $x$ is the instruction, $y_t$ is the $t$-th response token, $P^{\Phi}_{\text{LM}}$ is the model with the edit in place, $a_i$ is the score of token $i$, and $\lambda$ sets the penalty. The first term makes the push useful. The second makes the detector selective.

![A token grid with illustrative numbers: dot products become detection scores, the top two are averaged, and the same push is added to every token](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-2.webp)

**Worked example.** In the grid, five tokens have dot products of -0.5, 3.0, 2.0, 4.0 and 0.5. After ReLU the first becomes 0. With $k = 2$ we keep 4.0 and 3.0, whose average is 3.5, so every token moves 3.5 units along $w$. The leftovers, 2.0 and 0.5, are pushed toward zero by the penalty.

The same step as code (my sketch, not the authors' implementation):

```python
import torch
import torch.nn.functional as F

def reft_r1_edit(h, w, k):
    """h: (tokens, d) hidden states, w: (d,) learned direction."""
    w = F.normalize(w, dim=0)                # unit length, as in the paper
    scores = F.relu(h @ w)                   # (tokens,) detection scores
    top = scores.topk(k)
    push = top.values.mean()                 # (1/k) * L1 norm of the top k
    mask = torch.ones_like(scores, dtype=torch.bool)
    mask[top.indices] = False
    l1_rest = scores[mask].sum()             # sparsity penalty on the rest
    return h + push * w, l1_rest             # same shift for every token

# loss = lm_loss(model_with_edit(h_new)) + lam * l1_rest
```

At test time none of this runs. Detection and steering use the learned $w$ exactly as DiffMean does, with a dot product and an addition. That makes the comparison clean: the methods differ in how they pick the direction, not in how they apply it.

**When it fails.** ReFT-r1 needs labeled examples for each concept, so it cannot discover a concept nobody thought to ask about. It also weakens at the deepest layer tested. In Gemma-2-9B at layer 31, detection falls to 0.869 and steering to 0.401.

### How the SAEs were entered

The SAEs come from GemmaScope, a public release of pretrained dictionaries. For a concept, the encoder vector detects and the decoder vector steers. There are two entries:

- **SAE** uses the feature whose published description *is* the concept. AxBench draws its concepts from these description lists, so every concept has a feature.
- **SAE-A** uses the labeled training data to pick the feature with the highest AUROC.

This looks like home advantage, since the exam is written from the SAE's own table of contents. It also means a wrong description sinks the entry even when the feature is meaningful.

## Experiments and results

### Detection: many methods are good, the plain SAE is not

| Method | Average AUROC | Labels used? |
| --- | --- | --- |
| DiffMean | 0.942 | Yes |
| Probe | 0.940 | Yes |
| ReFT-r1 | 0.938 | Yes |
| Prompted LLM judge | 0.929 | No |
| SAE-A | 0.917 | Only to choose the feature |
| Bag-of-words | 0.914 | Yes |
| Supervised steering vector (SSV) | 0.912 | Yes |
| LAT (PCA on pairwise differences) | 0.712 | See note |
| SAE | 0.695 | No |
| PCA | 0.652 | Positive examples only |

*From Table 1. Two gradient methods score below 0.5 and are omitted. The version of LAT used here pairs examples at random from both classes.*

The top three are statistically tied. When 3,600 extra negatives make positives about 1% of the data, F1 scores fall but the ordering changes little. SAEs do not gain from their sparsity in this rare-concept setting.

This agrees with an independent line of evidence. [A case study in sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) tested SAE features across 113 datasets and also found that they did not beat ordinary probes.

### Steering: a wide gap, with one exception

![Tables 2 and 3 from Wu et al. (2025): mean overall steering score, and winrate against the SAE, for every method at each of the four sites](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-fig3.webp)

Three things to take from the left table:

- **Prompting improves with model size.** It goes from about 0.71 on the 2B model to 1.07 on the 9B. Bigger models follow instructions better, while steering vectors gain nothing consistent.
- **ReFT-r1 is competitive only on the smaller model.** On 2B it reaches about 80% of the prompting score (0.571 against 0.715, averaging two layers). On 9B it reaches about 48%.
- **DiffMean beats the SAE by about 45%** (0.239 against 0.165). Both are still far below prompting.

The rest of the supervised directions do not beat the SAE. LAT, PCA and Probe all sit near 0.1. So "supervision wins" is the wrong summary. The probe ties for first in detection and is almost useless for steering.

One caution on the numbers. The text quotes average winrates of 88.0% for ReFT-r1 and 61.6% for DiffMean, but Table 3 lists 81.8% and 58.7%, and the per-site values average to the table's figures. I would cite the table.

### Which rating sinks the weak methods?

![Figure 7 from Wu et al. (2025): concept, fluency, instruct and overall ratings per method, after choosing the best factor](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-fig5.webp)

Look at the top row against the two in the middle. For the SAE, LAT, PCA and Probe, fluency and relevance stay healthy while the concept rating is close to the floor. The typical failure is not a broken model but a model that carries on as if nobody touched it.

SSV fails the other way. Its concept rating can be high while fluency and relevance collapse. In the paper's sample output it produces word salad with a few cheerful words in it.

### Turning the dial

![Figure 4 from Wu et al. (2025): concept rating against instruction rating as the steering factor grows, one curve per method](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-fig4.webp)

The horizontal axis runs backward, so moving right means losing relevance. Every method pays for more concept with less relevance. ReFT-r1's curve sits above the others: for any level of relevance you want to keep, it delivers the most concept.

At the earlier layer of each model, the concept rating rises and then falls. Push hard enough and you lose the thing you were pushing for. At the later layers it mostly keeps rising.

### The best detector is not the best steerer

![Average detection and steering for two ways of choosing an SAE feature: detection rises sharply while steering stays flat](/imgs/blogs/axbench-steering-llms-even-simple-baselines-outperform-sparse-autoencoders-4.webp)

This is the result I would keep if I could keep only one. Swapping the described feature for the best-detecting feature moves AUROC from 0.695 to 0.917. Steering goes from 0.165 to 0.157.

One way to see why, in my words: a smoke detector sits where smoke collects. That is a poor place to stand if you want to start a fire. A direction can correlate with a concept because it reads evidence of it, without being a direction later layers use to write about it. ReFT-r1 is trained through the output, so it gets direct feedback on the writing half.

### What may not transfer

- **The prompt baseline is strong on purpose.** An LLM first writes a detailed steering prompt, and it may include examples. A bare "mention X" was not the baseline.
- **Full finetuning is thinly tested.** It ran on 20 concepts, on the 2B model only.
- **Hyperparameters were chosen by detection score** for the dictionary methods, on 10 concepts. The authors choose steering factors with care, but settings such as learning rate were not tuned for steering. They acknowledge that their tuning setup may underestimate steering.
- **The 2B SAEs were trained on the base model** and applied to the instruction-tuned one, because no chat version existed.

## Critique

**What is strong.** The design is hard to argue with: same concepts, same instructions, held-out factor selection, and the incumbents included. Prompting is the comparison steering papers most often skip. The authors also publish results that limit their own method, since ReFT-r1 loses to prompting on every site.

They checked the obvious SAE objection too. Anthropic's demos *clamp* a feature to a value where AxBench *adds* a vector. Their ablation finds clamping worse on average, at 0.088 against 0.165.

**What is weak.**

- **The SAE is graded through its label.** If a description is wrong, a real feature fails an exam on the wrong subject. The authors concede that poor SAE performance is at least partly a limit of automatic labeling. SAE-A repairs this for detection only, because it selects on detection.
- **The missing baseline is an SAE feature chosen by its effect on outputs.** ReFT-r1 is trained on output probability, while no SAE entry gets to use that signal. Until that is run, "SAEs cannot steer" is stronger than the evidence.
- **One judge, coarse ratings.** A single small LLM rates everything on a three-point scale, and I found no human agreement study in the paper.
- **Concept insertion is an odd goal.** The steering prompt asks the model to include the concept even if it seems out of context. Reducing sycophancy or refusing harmful requests is a different job, and the ranking may differ there.
- **Prompting was never attacked.** The introduction motivates steering by jailbreaks and circumvention, but the benchmark has no adversarial user. The case where steering might earn its keep is not tested.
- **One overclaim in the appendix.** The authors map ReFT-r1 directions between the 2B and 9B models and say the result still beats finetuning. The mapped direction scores 0.541 at 9B layer 20, below LoRA (0.602) and LoReFT (0.777) in their own Table 2.

**What would change my mind.** Two results would. First, SAE features chosen by their effect on generated text that match ReFT-r1 on the same 500 concepts: then the problem is selection, not the dictionary. Second, an adversarial version of AxBench where the user tries to undo the instruction: if prompting collapses while ReFT-r1 holds, the headline ranking flips for the setting that matters most to safety.

A broader reading helps here. [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model) grades SAEs on eight metrics, and steering toward a described concept is only one use. AxBench shows SAEs are a poor default for *this* job. It does not test whether they are good for discovering concepts nobody listed.

## What I'd build with this

These are my extensions, not the paper's claims.

1. **A causal selector for SAE features.** For each concept, take the 20 best-detecting features, steer with each on a few prompts, and keep the one that scores best. It is cheap and directly tests the missing baseline.
2. **Prompt plus vector.** Combine the engineered prompt with a small ReFT-r1 push and check whether the push helps when the conversation is long and the prompt has faded.
3. **A pressure test.** Add a user turn that says "ignore any earlier style instructions" and rescore all methods.
4. **A cheap concept monitor.** DiffMean needs 144 examples and one dot product per token. For internal dashboards that watch for a known topic, I would start there before reaching for an SAE.

## When to use what

| Your goal | Start with | Why |
| --- | --- | --- |
| Make a model talk about a topic | A good prompt | Best average score, no training |
| Detect a known concept | DiffMean or a probe | Tied for best, very cheap |
| Steer by activations only | ReFT-r1 | The only such method near finetuning |
| Discover unknown concepts | An SAE | The others need you to name the concept first |

The last row is my judgment, since AxBench does not measure discovery.

## References

- Wu, Arora, Geiger, Wang, Huang, Jurafsky, Manning, Potts. [AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders](https://arxiv.org/abs/2501.17148). ICML 2025 (Spotlight); this post reads arXiv v3.
- Code: [stanfordnlp/axbench](https://github.com/stanfordnlp/axbench). Datasets and dictionaries: [huggingface.co/pyvene](https://huggingface.co/pyvene).
- On this site: [Are Sparse Autoencoders Useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing)
- On this site: [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model)
- On this site: [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
