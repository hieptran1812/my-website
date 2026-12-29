---
title: "Dynamic Multimodal Activation Steering: Picking a Truthfulness Vector per Question to Cut Vision-Language Hallucination"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How DMAS steers a few attention heads of a vision-language model with a retrieved truthfulness vector plus a visual vector, and what its own tables say about which parts carry the gain."
tags:
  [
    "paper-reading",
    "iclr-2026",
    "activation-steering",
    "hallucination",
    "vision-language-models",
    "attention-heads",
    "interpretability",
    "dmas",
    "llava",
    "inference-time-intervention",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Dynamic Multimodal Activation Steering for Hallucination Mitigation in Large Vision-Language Models"
  authors: "Jianghao Yin, Qin Chen, Kedi Chen, Jie Zhou, Xingjiao Wu, Liang He"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2602.21704"
---

> [!tldr]
> - **What it claims.** A training-free method, DMAS, reduces hallucination in vision-language models by adding two vectors to a chosen set of attention heads at inference time.
> - **The new ingredient.** The truthfulness vector is not fixed. It is looked up from a small database keyed by the meaning of the question.
> - **Headline numbers.** On LLaVA-1.5 7B, the four-task MME total rises from 565.33 to 659.99, and the CHAIR sentence-level hallucination rate falls from 51.0 to 30.8.
> - **What the tables also show.** Either vector alone gives almost the whole gain on POPE, the baseline for the headline MME number changes between tables, and the retrieval step may do nothing on captioning.
> - **Verdict.** A sensible, cheap recipe with an under-specified setup. Treat the size of the gains with care until the tuning split and the hyperparameters are published.

I read the arXiv version, 2602.21704v1, which carries the header "Published as a conference paper at ICLR 2026". Numbers come from its tables unless marked **author-computed**, meaning I derived them from the paper's values.

## The problem: the model says it sees things that are not there

A large vision-language model (LVLM) is an image encoder glued to a language model. You give it a picture and a question, and it answers in text. The failure everyone knows is hallucination: it reports a fork on an empty plate, or counts five sheep when there are three.

The language half is a strong guesser. If kitchens usually contain forks, the decoder can produce "fork" from the context alone, with little help from the pixels. So fixes tend to push the model toward the image, or away from answers that its own internals mark as untrustworthy.

Fixes include fine-tuning on cleaner data, contrastive decoding that runs the model twice, and activation steering, which edits internal states with no weight updates. DMAS is in the third group. Its authors object to one habit of earlier steering work: a single fixed vector for every input. They argue that "which direction is truthful" depends on what is being asked.

## Background: what activation steering is

A transformer passes a vector for each token through a stack of layers. Each layer has several **attention heads**, small units that each read from earlier tokens and write a contribution back. LLaVA-1.5 7B has a grid of 32 layers by 32 heads, which the paper's own heatmaps show.

Think of the residual stream as a shared whiteboard. Every head scribbles a little on it. Activation steering means reaching into one head just before it writes and nudging what it says.

The nudge is a direction found by contrast. Run the model on a "good" input and a "bad" input, record a head's output each time, and subtract. Do this over many pairs and average. The result points from bad behaviour toward good behaviour.

This is the idea behind inference-time intervention for language-model truthfulness (Li et al., 2023). The LVLM twist in this paper is that there are two kinds of "good": answering truthfully, and actually looking at the image.

## The preliminary study: two kinds of heads

The authors first ask which heads react to which contrast. They use 3,000 samples from the SEED and AMBER benchmarks on LLaVA-1.5.

- **Truthfulness contrast.** Same image and question, with the correct answer appended versus a wrong one. Difference: truthful minus hallucinated.
- **Perception contrast.** A clean image versus the same image with noise added. Difference in activations.

![Figure 1 from Yin et al. (2026): head-by-layer heatmaps of the truthfulness and perception differences, and a t-SNE of the four cluster vectors](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-fig1.webp)

The paper reports that the strongest truthfulness differences sit mostly in layer 30, and the strongest perception differences in layer 31. From this it concludes that the two abilities "predominantly engage different subsets of attention heads".

Look at panels (a) and (b) before accepting that. The two heatmaps have very similar striped shapes, with values that grow toward the deepest layers and show only mild variation across heads. My reading is that much of the pattern reflects the general size of activations by depth. Layers 30 and 31 are also the last two, and the paper reports no overlap count between the two top-head sets. That count is the number that would settle the claim.

Panel (c) is meant to show that truthfulness directions differ by topic. The data are split into four semantic clusters, a difference is computed for each, and t-SNE places them in two dimensions. The plot contains exactly four points, one per cluster.

Four points will always look separated, because t-SNE has no neighbourhood structure to preserve. The panel does not show that between-cluster differences are larger than within-cluster scatter. It is the main motivation for the method, so this matters.

## The method, step by step

DMAS has three parts: build a database of truthfulness vectors, compute one visual vector, then intervene at inference.

![Figure 2 from Yin et al. (2026): the DMAS pipeline, with the vector database, the visual vector and the intervention](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-fig2.webp)

### 1. The truthfulness vector database

**Problem.** One average direction blends together what "truthful" looks like for counting, colour, position and so on. The blend may fit none of them well.

**Analogy.** A clinic keeps a different reference range for each age group rather than one range for everybody. When a patient arrives, you pick the range that matches.

**Mechanism.** The authors take AMBER and SEED, whose questions are yes/no or multiple choice, so wrong answers are cheap to make. For yes/no they flip the answer, and for multiple choice they pick a random incorrect option. They split the data into four semantic clusters. For each sample they run the model with the right answer and with the wrong one, and keep each head's activation at the last token.

For cluster $i$ the truthfulness vector is the mean difference:

$$
D_i = \frac{1}{|C_i|}\sum_{j \in C_i} \left(A_{pos,j} - A_{neg,j}\right)
$$

Here $C_i$ is the set of samples in cluster $i$, $|C_i|$ is its size, and $j$ runs over its samples. $A_{pos,j}$ holds the head activations with the correct answer appended, and $A_{neg,j}$ with the wrong one. $D_i$ therefore has one vector per (layer, head) pair.

Each cluster is stored as a key and a value. The key is the average embedding of the cluster's questions, from the sentence-transformer `all-mpnet-base-v2`. The value is $D_i$.

**Worked micro-example** (my numbers). Suppose a cluster has two samples and one head with a two-dimensional output. The differences are $(1, 0)$ and $(0.2, 0.4)$. Their mean is $D_i = (0.6, 0.2)$, and its length is about 0.63 (author-computed). A head whose differences cancel out would get a mean near zero and would not be selected later.

**One thing that does not parse.** The paper says it then applies principal component analysis (PCA) to $D_i$ to remove noise. PCA needs a set of vectors to find directions of variance, and $D_i$ is already a single mean per head. The likely intent is PCA on the per-sample differences, but the text does not say so, and does not say how many components are kept.

### 2. The visual perception vector

**Problem.** A truthfulness direction built from answer text may not make the model look harder at the picture.

**Analogy.** To learn which of your muscles do the work of seeing, compare your reaction with the lights on and with the lights dimmed.

**Mechanism.** The image $V$ is corrupted into $V'$ by adding noise with the forward process of a diffusion model. An object detector, YOLOv11, lists the objects in $V$, and these fill the template "The image depicts {objects}". A second caption uses the same number of objects that are not in the image. The prompt $T$ is fixed as "Please describe this image."

The model then sees two inputs: clean image with true objects, and noisy image with false objects. The vector is the difference:

$$
D_v = A_v - A_{v'}
$$

$A_v$ is the head activation on the clean, correctly captioned input, and $A_{v'}$ on the noisy, wrongly captioned one. As with $D_i$, the paper applies PCA afterwards. It does not say how many samples $D_v$ averages over, or which images they come from.

**The confound.** Two things change at once between the two runs: the image gets noisy, and the caption becomes false. So $D_v$ mixes a visual-quality signal with a text-truthfulness signal. It is not a pure perception direction, which the name suggests. The preliminary study contrasted images only, so the vector used in the method is not the quantity that study measured.

There is also a sign mismatch. Section 3 says the perception difference subtracts the clean activations from the noisy ones. Equation 2 does the reverse. For choosing heads by magnitude the sign is harmless, but for adding the vector it matters a great deal. Equation 2's direction, toward the clean input, is the one that makes sense.

### 3. Retrieval at inference time

When a question arrives, DMAS embeds it and picks the nearest cluster key:

$$
D_f = D_{\hat{i}}, \qquad \hat{i} = \arg\max_{i}\ \mathrm{sim}\left(E(T), \mathrm{Key}_i\right)
$$

$E(T)$ is the embedding of the input text, $\mathrm{Key}_i$ is the stored key of cluster $i$, and $\mathrm{sim}$ is cosine similarity. $D_f$ is the retrieved truthfulness vector. Only the text is used, not the image.

![How retrieval picks a cluster vector, and why a single fixed caption prompt would always pick the same one](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-2.webp)

CHAIR asks the model to describe 500 images. Captioning runs normally use one instruction for every image. If so, $E(T)$ is the same vector 500 times, the same cluster wins 500 times, and "dynamic" steering is static on CHAIR.

This is my inference, since the paper does not print the CHAIR prompt. Unless it varied per image, CHAIR is no evidence for dynamic retrieval.

### 4. Choosing heads and adding the vectors

**Problem.** Editing all heads is a blunt instrument, and large edits damage fluency.

**Mechanism.** DMAS keeps only the $K$ heads with the largest differences, separately for each vector:

$$
M_{\{f,v\}}^{(l,h)} =
\begin{cases}
1, & (l,h) \in \mathrm{TopK}\left(D_{\{f,v\}}, K\right) \\
0, & \text{otherwise}
\end{cases}
$$

$l$ indexes layers and $h$ heads, and $\mathrm{TopK}$ ranks heads by the size of their summed activation differences. $M_f$ is the mask for truthfulness and $M_v$ the mask for vision. Then each layer adds the two vectors on the masked heads:

$$
x^{(l+1)} = x^{(l)} + \mathrm{Concat}_{h}\left(\mathrm{Attn}^{(l,h)}(x^{(l)}) + \alpha\, M_f^{(l,h)} D_f^{(l,h)} + \beta\, M_v^{(l,h)} D_v^{(l,h)}\right) W_o^{(l)}
$$

$x^{(l)}$ is the hidden state entering layer $l$. $\mathrm{Attn}^{(l,h)}$ is the output of one head, $W_o^{(l)}$ is the matrix that mixes head outputs back together, and $\alpha$, $\beta$ are the two strengths. I wrote the equation in the standard form. As printed in the paper, the bracketing places $W_o$ next to the $\beta$ term only, which I take to be a typesetting slip.

![One attention head pushed by the two vectors, next to a head outside the mask that stays put](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-1.webp)

**Worked micro-example** (my numbers). Take one selected head with output $h = (2.0, 1.0)$. Let $D_f = (0.6, 0.2)$ with $\alpha = 2$, and $D_v = (-0.2, 0.5)$ with $\beta = 1$:

$$
h' = h + \alpha D_f + \beta D_v = (3.0,\ 1.9)
$$

A head outside both masks stays at $(2.0, 1.0)$. Note that no normalisation of $D_f$ or $D_v$ is described, so sensible values of $\alpha$ and $\beta$ depend on the raw scale of the differences.

**When it fails.** Push too far and the head leaves the range of values the rest of the network was trained on. The paper's hyperparameter study shows exactly that.

## Hyperparameters: a narrow window

The method has three knobs: $\alpha$, $\beta$ and $K$. The authors grid-search $\alpha$ and $\beta$ over 0.5 and 1 through 10, and $K$ over 32, 64, 128, 256, 512 and 1024.

![Figure 3 from Yin et al. (2026): F1 against strength, F1 against the number of heads, and MME total against cluster count](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-fig3.webp)

Panel (a) is run on QwenVL with the POPE GQA random subset. The two strengths behave very differently. $\alpha$ keeps helping up to about 6 and then declines. $\beta$ peaks near 1 and collapses, to roughly the mid-60s at 4 and mid-40s at 6, reading off the plot. The visual vector is much less forgiving than the truthfulness vector.

Negative strengths lower F1, a useful sanity check. Panel (b) shows the same rise-then-fall shape for $K$, with the visual heads failing earlier.

Four details weaken this section.

- **The chosen values are never reported.** The paper states no final $\alpha$, $\beta$ or $K$ for any model or benchmark, so the results cannot be reproduced from the text.
- **No validation split is described.** The sweeps in Figure 3 are run on test benchmarks, and so is the choice of four clusters (on MME).
- **The search is large.** Grids of eleven, eleven and six values give up to 726 combinations (author-computed).
- **The axes do not match the grid.** Panel (b) includes 16, 550 and 580, which are not in the stated set of $K$ values.

Also note that $K = 1024$ on a 32 by 32 grid means every head (author-computed). The grid therefore includes "no selection at all".

## Results

### MME: yes/no questions on four skills

MME asks yes/no questions. Each subtask score is accuracy plus a stricter paired accuracy, so each is out of 200. Numbers below are for LLaVA-1.5 7B, from Table 1.

| Method | Existence | Count | Position | Colour | Total |
| --- | --- | --- | --- | --- | --- |
| Regular | 175.67 | 124.67 | 114.00 | 151.00 | 565.33 |
| VCD | 184.66 | 138.33 | 128.67 | 153.00 | 604.66 |
| VAF | 195.00 | 158.33 | 128.33 | 155.00 | 636.67 |
| DAMO | 195.00 | 150.00 | 143.33 | 165.00 | 653.33 |
| ICT | 190.00 | 160.43 | 128.67 | 170.00 | 649.10 |
| **DMAS** | 195.00 | 158.33 | 133.33 | 173.33 | **659.99** |

DMAS has the best total. The text says it beats "the existing state-of-the-art method ICT" by 10.89 points. The table's second-best total is DAMO at 653.33, not ICT, so the real margin is 6.66 (author-computed). DMAS also trails ICT on counting and DAMO on position.

On QwenVL the total goes from 587.33 to 633.33, five points above VAF. There ICT scores 180 on existence against 170, and VAF 155 on counting against 145.

### POPE: does this object exist?

POPE asks whether a named object is in the image, with three ways of choosing absent objects. Averages over the three, from Table 2:

| Data | Model | Regular Acc / F1 | ICT Acc / F1 | DMAS Acc / F1 |
| --- | --- | --- | --- | --- |
| MSCOCO | LLaVA-1.5 | 81.38 / 79.65 | 87.35 / 87.12 | 86.81 / 86.79 |
| MSCOCO | QwenVL | 83.71 / 81.70 | 87.53 / 86.98 | 87.63 / 87.65 |
| GQA | LLaVA-1.5 | 78.33 / 79.13 | 85.27 / 85.50 | 85.27 / 85.63 |
| GQA | QwenVL | 77.47 / 76.06 | 83.28 / 83.26 | 84.40 / 84.32 |

The gains over the unsteered model are large and consistent, up to 8.26 F1 points. Against ICT the picture is closer. ICT wins both columns for LLaVA on MSCOCO, and ties accuracy on GQA.

One oddity sits in the appendix. POPE's three settings share their positive questions and differ in the absent objects, so a deterministic model should have the same recall in all three. The unsteered LLaVA and VCD rows show nearly constant recall. The DMAS rows do not: MSCOCO recall is 90.03, 85.00 and 84.67. Per-setting hyperparameters would explain it, but the paper does not say.

### CHAIR: free-form captions

CHAIR checks whether objects named in a caption are really in the image. Lower is better. Captions are capped at 512 new tokens.

| Method | CHAIR, sentence | CHAIR, instance |
| --- | --- | --- |
| Regular | 51.0 | 15.2 |
| VCD | 51.0 | 14.9 |
| OPERA | 47.0 | 14.6 |
| DECO | 37.8 | 11.1 |
| VTI | 35.8 | 11.1 |
| **DMAS** | **30.8** | 11.4 |

The sentence-level drop is 20.2 points, which is 39.6 percent relative (author-computed). The paper's "reducing 20.2% hallucinations" mixes the two. The paper calls the second metric "image level", but its own formula counts hallucinated objects over all mentioned objects. On that metric DMAS falls 3.8 points, and both DECO and VTI are slightly better.

## The dynamic-versus-fixed experiment

This is the experiment that tests the paper's central idea. The baseline merges all four cluster vectors into one fixed vector and compares it with retrieval, on MME.

![Figure 4 from Yin et al. (2026): radar charts of MME scores for the unsteered model, one fixed vector, and retrieved vectors](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-fig4.webp)

Retrieval wins on every subtask for both models. The fixed vector helps less, and on QwenVL's position subtask it even does worse than no steering. That favours conditioning.

It is also the only direct test, and it is shown as a radar chart with no printed values for the fixed arm. The paper does not say whether $\alpha$, $\beta$ and $K$ were retuned for the fixed vector. Averaging four directions shortens the result when they disagree, so a fixed vector at the same $\alpha$ is a weaker push. A fair comparison would retune it.

A second missing control is random retrieval: pick one of the four vectors at random per question. If that does as well, the gain comes from having sharper vectors, not from matching them to the question.

## The ablation: two vectors, one job?

The ablation on LLaVA-1.5 removes one vector at a time. The POPE columns match the GQA adversarial row of the appendix, so they describe that single subset, although the table does not say.

| Arm | CHAIR, sentence | CHAIR, instance | POPE Acc | POPE F1 |
| --- | --- | --- | --- | --- |
| Neither | 51.0 | 15.2 | 75.08 | 76.06 |
| Visual only | 42.4 | 13.2 | 81.40 | 82.01 |
| Truthfulness only | 34.2 | 11.7 | 81.67 | 82.42 |
| Both | 30.8 | 11.4 | 81.70 | 82.47 |

![Ablation bars: on POPE either vector alone reaches almost the same accuracy as both, while captioning gains more from the combination](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-3.webp)

The paper concludes that combining is best. That is true, and the size of "best" is the story. On POPE accuracy, visual alone adds 6.32 points, truthfulness alone adds 6.59, and both add 6.62 (author-computed). The second vector contributes about 0.03.

If the two vectors engaged different abilities through different heads, you would expect their gains to stack at least partly. Near-total redundancy on POPE suggests they do much the same thing there. That fits the confound above: $D_v$ contains a true-versus-false caption contrast, which is close to what $D_f$ measures.

On CHAIR the vectors are less redundant. The separate reductions are 8.6 and 16.8 points, together 20.2, short of the 25.4 a simple sum would give (author-computed). The truthfulness vector does most of the work.

## Robustness checks and what they hint

The appendix adds many experiments. A few are informative.

**A different baseline for the same model.** Table 1 gives unsteered LLaVA-1.5 7B an MME total of 565.33, with temperature 0. Table 12 gives the same model under greedy search, which is what temperature 0 does, a total of 604.99. DMAS scores 659.99 in both places. Against the second baseline the gain is 55.00 points, not 94.66 (author-computed).

![The same DMAS score compared with two different unsteered baselines from the paper](/imgs/blogs/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large-4.webp)

I cannot tell from the paper which baseline is right. Table 8 repeats 565.33, and Table 12 also lists an identical vanilla row for beam search. This is the most important thing for the authors to clear up, since 94.66 is the number in the abstract's contribution list and the conclusion.

**Evaluation on construction data.** The vector database is built from AMBER and SEED. Table 7 then reports AMBER, where DMAS reaches an F1 of 87.2 against 73.4 for the next best listed method, ICD. The paper does not describe a split between the samples used to build vectors and the samples scored. A jump that large on a source dataset needs that statement.

**Dataset size barely matters.** With 75, 50 or 25 percent of the construction data, MME existence, count and position scores are identical, and colour drops from 173.33 to 168.33. The mean difference may stabilise quickly, or MME may be too coarse to notice.

**Where it generalises.** On ScienceQA, LLaVA-1.5 goes from 52.75 to 62.27, and on ViQuAE from 43.38 to 56.00. On MMVP it goes from 30.3 to 54.3, while QwenVL moves only from 41.0 to 43.3. MMVP questions have two options, so 54.3 is only a little above coin-flipping.

**Other models.** On LLaVA 13B the MME total rises from 586.67 to 626.66, and CHAIR sentence rate falls from 45.0 to 38.0. On Qwen2.5-VL, InternVL3, Mantis and Idefics3 the gains are smaller but all in the right direction. InternVL3 goes from 28.4 to 26.4 on CHAIR.

**Cost.** Latency is slightly above the unsteered model and well below VCD, which is almost double.

## Critique: what holds and what does not

**Strong.** The recipe is simple and cheap, and it needs no training. Conditioning the steering direction on context is a sensible idea, and the dynamic-versus-fixed result points the right way. The breadth of benchmarks and models is real, and gains over the unsteered model on POPE and CHAIR are too large to be rounding or noise.

**Weak.** The motivation plot has four points. The head-specialisation claim has no overlap statistic. The visual vector is confounded with caption truthfulness. Final hyperparameters and the tuning split are missing. One model has two different baselines.

**Missing ablations.**

- Random retrieval, and a retuned fixed vector.
- A visual vector built from images alone, with the same caption on both sides.
- Random heads instead of top-K heads, at the same $K$ and strength.
- Random directions of matched length, which separates "this direction is truthful" from "any push changes behaviour".
- Per-cluster retrieval counts on each benchmark, especially CHAIR.

**What would change my mind.** I would accept the central claim, that semantic retrieval of truthfulness directions is what drives the gain, if three things held. Hyperparameters tuned on a held-out split and then frozen. Retrieval beating both random retrieval and a retuned fixed vector by more than the variation across seeds of the cluster split. A consistent unsteered baseline. If random retrieval matched it, I would read DMAS as inference-time intervention with a few extra steering vectors.

## If you want to use the idea

Start with one truthfulness vector and sweep the visual strength carefully, since it fails fast above 1 in the paper's plot. If every input shares one instruction, key retrieval on image content instead of the question. Tune on a held-out set and include random-head and random-direction controls.

Related on this site: compare [activation steering decoding for LVLM object hallucination](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language), which also contrasts two activation states. See also [steering LVLMs with sparse autoencoder directions](/blog/paper-reading/ai-interpretability/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation), which looks for the steering direction among learned features instead of raw head differences.

## References

- Jianghao Yin, Qin Chen, Kedi Chen, Jie Zhou, Xingjiao Wu, Liang He. *Dynamic Multimodal Activation Steering for Hallucination Mitigation in Large Vision-Language Models.* ICLR 2026. [arXiv:2602.21704](https://arxiv.org/abs/2602.21704). Venue page: [iclr.cc poster 10008863](https://iclr.cc/virtual/2026/poster/10008863).
- Kenneth Li et al. *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.* NeurIPS 2023.
- [Activation Steering Decoding for LVLM object hallucination](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language) on this site.
- [Steering LVLMs with sparse autoencoder directions](/blog/paper-reading/ai-interpretability/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation) on this site.
