---
title: "Vocabulary Hijacking in LVLMs: Finding the Attention Heads That Matter by Excluding Inert Tokens"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How some image patches soak up attention while decoding to the same junk word at every layer, how Chen and coauthors use that to rank attention heads, and what the hallucination numbers do and do not show."
tags: ["paper-reading", "interpretability", "vision-language-models", "hallucination", "attention-heads", "logit-lens", "attention-sinks", "multimodal", "inference-time-intervention", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Vocabulary Hijacking in LVLMs: Unveiling Critical Attention Heads by Excluding Inert Tokens to Mitigate Hallucination"
  authors: "Yangneng Chen, Junlin Li, Weijun Yao, Xilai Ma, Guodong Du, Wenya Wang, Jing Li"
  venue: "ACL 2026 (long paper, read from the ACL Anthology PDF)"
  url: "https://aclanthology.org/2026.acl-long.1782/"
---

> [!tldr]
> - **Claim.** In large vision-language models (LVLMs), a few background image tokens pull a lot of attention while their hidden states keep decoding to the same meaningless words. The authors call this Vocabulary Hijacking and the tokens Inert Tokens.
> - **Use.** Score each attention head by how much attention it puts on the image tokens that are not inert. Boost the top few hundred heads at inference time.
> - **Result.** On LLaVA-1.5 7B the sentence-level hallucination rate on captions falls from 48.2 to 18.2, and the instance-level rate from 14.2 to 3.8.
> - **Catch.** The boost that is added contains the inert attention too, the hyperparameters differ by task, and two of the four tested backbones lose caption F1 on the captioning benchmark.

A vision-language model says there is a tennis ball in the air. There is no ball. The usual explanation is that the model did not look at the image hard enough, and a whole family of methods responds by turning up the attention on the image.

This paper asks a sharper question: which attention heads should be turned up, and which image tokens are wasting the attention they get? Its answer starts with a strange observation. Some image patches receive a lot of attention, yet if you read their hidden states as words, you get the same junk word over and over.

## Background: attention to image tokens

An LVLM such as LLaVA-1.5 turns an image into a fixed grid of visual tokens (576 of them for LLaVA-1.5) and feeds them into a language model alongside the text prompt. The model then writes one word at a time. At each step every attention head decides how much of the past to read, including those 576 image tokens.

For head $h$ in layer $\ell$, the update to the token at position $i$ is

$$\mathrm{MHA}^{\ell,h}(x_i^{\ell-1}) = \sum_{j \le i} A^{\ell,h}_{i,j}\, x_j^{\ell-1}\, W_{OV}^{\ell,h}$$

Here $x_j^{\ell-1}$ is the hidden vector of token $j$ entering the layer, $W_{OV}^{\ell,h}$ is the head's output-value matrix, and $A^{\ell,h}_{i,j}$ is the attention weight. Weights are non-negative and sum to one over all earlier positions. So a head that spends weight on one token has less to spend on every other.

The focus here is the case where $i$ is a word being generated and $j$ is an image token. That weight is the only route by which the pixels reach the next word.

A useful way to picture this is a reader with a limited attention budget and a desk covered in notes. Some notes describe the photo, and a few are blank scraps that happen to be brightly coloured. If the eye keeps snapping to the scraps, the description gets made up from memory.

## Reading an image token with the logit lens

The logit lens is a cheap probe. You take a hidden state from the middle of the network, multiply it by the final unembedding matrix $W_\Sigma \in \mathbb{R}^{|\Sigma| \times d}$, and read off the most probable word:

$$p(\Sigma \mid v_i^{\ell}) = \mathrm{softmax}(W_\Sigma\, v_i^{\ell})$$

$\Sigma$ is the vocabulary, $d$ the hidden width, and $v_i^\ell$ the state of image token $i$ after layer $\ell$. The authors define the **Trace** $T_{v_i}$ of an image token as the list of top words decoded at each layer.

A healthy trace starts as noise and drifts towards something that matches the picture. In the paper's example, token number 395 ends on words like "phone" after layer 20. That is the expected story of an image patch gradually acquiring a meaning the language model can use.

Some tokens do not follow it. Their trace stays stuck on words such as "kwiet" or "anch" from the early layers onwards, while still drawing a large share of attention when the model writes "phone".

![Figure 2 from Chen et al. (2026): attention map and logit-lens traces for the generated word phone on LLaVA-1.5 7B](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-fig1.webp)

*Figure 1. The paper's opening evidence. Panel (a) is the attention heatmap when the model writes "phone"; red boxes mark tokens that grab attention from the background. Panel (b) is the logit-lens grid for the most attended tokens: red columns keep decoding to the same junk, yellow columns evolve into image words.*

The text says tokens "#595 and #157" are the hijackers, while the figure and the appendix label them 559 and 157. That looks like a typo, but it is worth knowing if you try to reproduce the example. The mechanism itself is clear from the grid.

## Technique 1: scoring how hijacked a word is

A model might decode junk at one layer by accident. To turn the eyeball observation into a rule, the authors need a way to say that a particular word, across the whole dataset, is a sign of a stuck, attention-grabbing token.

For each image token, they take the most frequent word in its trace as its **Anchor** $a_{v_i}$. Then they multiply three ingredients into one Hijacking Score:

$$S_{\text{hijack}}(v_i) = D(v_i)\cdot F(v_i)\cdot A(v_i)$$

- $D(v_i)$ is **Dominance**: the fraction of the trace that equals the anchor. A trace stuck on one word scores near one.
- $F(v_i)$ is **Frequency**: the log-smoothed count of how often that same anchor shows up across all image tokens in the calibration set.
- $A(v_i)$ is **Attention**: the log-smoothed average attention the token receives during the first 10 decoding steps.

The analogy is a smoke detector that only rings when three sensors agree. A word needs to be stubborn, common, and heavily attended before it is flagged. Each factor alone would catch too much: punctuation is frequent, and an important object patch is heavily attended.

Scores are then averaged per word over every token that anchors on it, giving a mean score $\bar S(w)$. The **Hijacking Anchors** are the outliers:

$$\mathcal{A}_{\text{hijack}} = \{\, w \in \Sigma \mid \bar S(w) > \tau_s \,\}, \qquad \tau_s = Q_3 + 1.5\cdot \mathrm{IQR}$$

$Q_3$ is the 75th percentile and $\mathrm{IQR}$ the interquartile range, the standard box-plot rule for outliers. On LLaVA-1.5 7B the threshold lands at 0.105, and the words above it include "anch" at 0.37 and "kwiet" at 0.31. Ordinary words like "table" sit just below, at 0.09.

There is a mismatch in the write-up here. Section 3.3 describes $\tau_s$ as a threshold on the distribution of per-word means, while Algorithm 1 in the appendix computes it from the pool of per-token scores. Those two pools have different spreads, so they would not give the same cut-off in general.

The setting was also adjusted per model. For Qwen2-VL-7B the threshold is just $Q_3$, without the $1.5\cdot\mathrm{IQR}$ margin, because of how its scores are distributed.

## Technique 2: HABI, deciding which tokens are inert

Now each image token needs a yes or no. HABI (Hijacking Anchor-Based Identification) measures what fraction of a token's trace consists of anchor words:

$$r_{\text{hijack}}(v_i) = \frac{1}{|T_{v_i}|}\sum_{t\in T_{v_i}} \mathbb{I}(t\in \mathcal{A}_{\text{hijack}}), \qquad \mathcal{I}_{\text{inert}} = \{v_i \mid r_{\text{hijack}}(v_i) > \tau_r\}$$

$\mathbb{I}$ is one when the condition holds and zero otherwise, and $|T_{v_i}|$ is the number of layers in the trace. The threshold $\tau_r$ is chosen with Otsu's method, which finds the split of a two-humped histogram that best separates the humps.

Here is a tiny instance with made-up words. One token decodes to "akt, dust, kwiet, kwiet, kwiet, anch, kwiet, ." across eight sampled layers. Five of the eight are anchors, so the ratio is $5/8 = 0.63$, above the 0.41 cut, and the token is inert.

A second token that reads "dust, iter, sk, ph, phone, phone, cell, phone" contains no anchor words and scores zero.

![Worked example of the hijacking ratio for an inert token and a normal token, with the threshold marked](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-1.webp)

*Figure 2. A redrawn toy example of HABI. Red cells are trace words that belong to the anchor set; the share of red cells is the hijacking ratio. Numbers are illustrative.*

Why does the threshold need a filter? Across all 576 tokens of every image, the ratio is mostly zero, so the authors look only at the salient tokens, those in the top 5% by attention mass. Within that set the histogram splits cleanly into a pile near zero and a smaller group further right. MiniGPT-4 has only 32 visual tokens, so for that model they skip the filter and use all of them.

![Figure 3 from Chen et al. (2026): mean hijacking score per word and the bimodal hijacking ratio histogram](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-fig2.webp)

*Figure 3. Left, the long tail of mean scores per decoded word, with the outlier threshold. Right, the ratio histogram for high-attention tokens, with Otsu's cut at 0.41 separating normal from inert.*

### How different are these from attention sinks?

Readers who know the [attention sink literature](/blog/paper-reading/ai-interpretability/attention-sinks-a-catch-tag-release-mechanism-for-embeddings) will ask whether inert tokens are just sinks: positions that receive attention while contributing little. The paper says the two overlap but are not the same, and it backs this with an appendix comparison against the massive-activation method of Kang and coauthors.

The shared traits are real. Masking either set barely moves object-probing F1, and both sit in image background about 79% of the time against 69% for random tokens. Of the inert tokens, 42.93% are missed entirely by the activation-based detector.

![Figure 11 from Chen et al. (2026): share of inert and normal tokens that fall in the top 5 percent of attention](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-fig6.webp)

*Figure 4. Inert tokens are rare but heavily attended: 74.9% of them fall in the top 5% by attention, against 4.0% of normal tokens.*

The counts in this figure allow two further readings, both author-computed here. Inert tokens are 4,231 of 288,000 visual tokens, about 1.5%. And among the 14,401 tokens in the top 5%, only 3,169, about 22%, are inert. So inert tokens are very likely to be heavily attended, but most heavy attention goes elsewhere.

For the behaviour that matters, persistent attention, the authors build a proxy ground truth: the tokens that stay in the top 10 across all of the first 5 decoding steps. Against that, HABI reaches precision 0.282, recall 0.867 and F1 0.425, versus 0.228, 0.624 and 0.334 for the activation baseline. HABI is better on all of them, and still, roughly seven of every ten tokens it flags are not persistent under this definition.

The appendix also reports 16,438 inert tokens in a background-location table, against 4,231 in the attention table above. The two counts are probably from different sets of images or models, but the paper does not say which.

## Technique 3: from hijacking to hallucination, and NHAR

The paper then ties the phenomenon to errors. It takes the 300 heads with the most total visual attention and, for each generated object word, measures the Hijacked Attention Ratio:

$$\mathrm{HAR}^{(\ell,h)} = \frac{\sum_{v\in \mathcal{I}_{\text{inert}}} A_v^{(\ell,h)}}{\sum_{v\in \mathcal{I}_v} A_v^{(\ell,h)}}$$

The numerator is the head's attention on inert tokens and the denominator its attention on all image tokens $\mathcal{I}_v$. Object words that turn out to be hallucinated show higher HAR than real ones, using ground-truth object labels from COCO.

![Figure 4 from Chen et al. (2026): box plots of HAR and NHAR for real and hallucinated object tokens](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-fig3.webp)

*Figure 5. HAR (left two panels) and NHAR (right two) for real against hallucinated object words on LLaVA-1.5 7B and MiniGPT-4.*

Look at the size of the gaps. Reading the plot by eye, the LLaVA HAR medians differ by only about two points (near 0.32 against 0.34) and the boxes overlap heavily. MiniGPT-4 separates more. The text calls this a strong correlation, but reports no correlation coefficient and no significance test.

HAR tells you a head is distracted, but not how much useful signal it carries. A head that reads nothing from the image has a low HAR if its tiny bit of attention avoids inert tokens. So the selection metric drops the denominator and keeps the raw mass on good tokens:

$$\mathrm{NHAR}^{(\ell,h)}(y_k) \triangleq \sum_{v\in \mathcal{I}_v\setminus \mathcal{I}_{\text{inert}}} A^{(\ell,h)}_{k,v}$$

$y_k$ is the $k$-th generated token. For each head, the authors average this over all real object words in the calibration images:

$$\overline{\mathrm{NHAR}}^{(\ell,h)} = \frac{1}{|\mathcal{O}_{\text{real}}|}\sum_{y_k\in \mathcal{O}_{\text{real}}} \mathrm{NHAR}^{(\ell,h)}(y_k)$$

$\mathcal{O}_{\text{real}}$ is the set of real object tokens, and the top $K$ heads by this average form the target set $\mathcal{H}_{\text{target}}$.

A small example shows why the metric disagrees with plain attention ranking. Head P puts 0.40 on the image, but 0.30 of that lands on inert tokens. Head Q puts 0.30 on the image with only 0.03 on inert tokens. Ranking by total picks P; ranking by the non-inert part picks Q (0.27 against 0.10).

![Three attention heads split into inert and non-inert visual attention, ranked two ways](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-2.webp)

*Figure 6. A redrawn example of why head ranking changes once inert attention is excluded. The winner under total attention is mostly reading inert tokens. Numbers are illustrative.*

Note that this is supervised. It needs COCO annotations to decide which object words are real, on 500 calibration images. The appendix tests dropping the labels and using all generated objects, which moves CHAIR instance rate from 3.7 to 5.0 while F1 rises from 76.7 to 78.1. That variant also uses a different $\alpha$ and 550 heads, so it is not a clean one-factor test.

Note also that the default $K$ is large. LLaVA-1.5 7B has 1,024 attention heads (32 layers of 32), so 450 heads is about 44% of them, by my count from the standard architecture. These are not a handful of specialist heads in the sense of a small [circuit](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in). NHAR is better read as a way to drop the worse half than as finding the few that matter.

## Technique 4: HAVAE, the intervention

HAVAE (Hijacking-Aware Visual Attention Enhancement) runs at inference with no training. For each target head, it adds to every visual-token weight a fraction of the layer's average attention on that token:

$$A^{(\ell,h)}_{k,i} \leftarrow A^{(\ell,h)}_{k,i} + \alpha\,\frac{1}{H}\sum_{h'=1}^{H}\left|A^{(\ell,h')}_{k,i}\right|, \qquad \forall v_i\in \mathcal{I}_v$$

$H$ is the number of heads in the layer and $\alpha$ sets the strength. The intuition is to let a trusted head hear what the whole layer thinks about each patch, and to do it loudly enough to change the output.

Two consequences follow from the formula, and the paper does not dwell on either. First, nothing in it mentions $\mathcal{I}_{\text{inert}}$. Inert tokens are used to choose heads, offline, and play no part at run time. That is why the method costs almost nothing at inference: no logit lens is needed while generating.

Second, the layer mean includes the very heads the paper showed to be hijacked. The paper's Figure 1 shows the all-head average attention scattered onto the background. So the added term carries inert attention into the selected heads.

Here is a worked case, computed by me with invented numbers. Head Q has 0.27 on non-inert tokens and 0.03 on inert ones, so its HAR is 10%. The layer mean holds 0.17 and 0.08. With $\alpha = 0.6$ the head gains 0.102 and 0.048, ending at 0.372 and 0.078, and its HAR climbs to 17%.

![One head before the boost, the added layer mean, and the head after, split into inert and non-inert attention](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-3.webp)

*Figure 7. The update raises the head's total visual attention, and can raise its inert share too, because the added vector is the layer average. Numbers are illustrative.*

This does not mean the method fails. It adds far more non-inert than inert mass in absolute terms, and the head's total image share goes up, which is what helps. It does mean the word "hijacking-aware" describes how heads are picked, not what the boost avoids.

The paper also tried explicitly suppressing attention to inert tokens with a penalty $\beta$. It got worse: CHAIR instance rate went from 3.7 at $\beta=0$ to between 4.1 and 4.7 for $\beta$ from 0.1 to 0.9. The changes are under one point on a 500-image test, so I would read "no benefit" as solid and "harmful" as weak.

Finally, Equation 11 adds weight without renormalising, so the row of a boosted head no longer sums to one. The effect is a scaled-up image contribution, not only a redistribution.

## Results

The main benchmarks are CHAIR, which counts objects mentioned in captions that are not in the image (lower is better), and POPE, which asks yes/no questions about object presence. CHAIR has a sentence-level rate and an instance-level rate, and the paper reports an F1 alongside.

![Table 1 from Chen et al. (2026): HAVAE against Greedy, PAI, Devils and VISTA on four backbones](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-fig5.webp)

*Figure 8. The main results table. Pink cells mark CHAIR scores the authors consider unreliable because caption F1 collapsed.*

The headline numbers under greedy decoding, drawn from the paper's tables:

| Backbone | CHAIR sentence (greedy to HAVAE) | CHAIR instance (greedy to HAVAE) | CHAIR F1 (greedy to HAVAE) | POPE accuracy (greedy to HAVAE) |
|---|---|---|---|---|
| LLaVA-1.5 7B | 48.2 to 18.2 | 14.2 to 3.8 | 76.4 to 76.7 | 84.8 to 86.2 |
| MiniGPT-4 7B | 28.2 to 21.8 | 8.8 to 6.9 | 73.7 to 72.5 | 76.8 to 76.9 |
| Shikra 7B | 56.8 to 15.8 | 14.8 to 5.0 | 75.4 to 71.8 | 81.0 to 81.6 |
| LLaVA-1.5 13B | 41.6 to 21.8 | 11.1 to 5.0 | 79.3 to 79.8 | 82.6 to 82.5 |

The caption gains are large. The POPE gains are small, mostly under one and a half points against plain greedy, and the 13B accuracy falls by 0.1. Against the best baseline in the table, most POPE margins are a few tenths of a point.

The pink-cell rule deserves a second look. It flags VISTA on LLaVA and MiniGPT-4, where caption F1 drops to 67.3 and 68.3. On Shikra, HAVAE's F1 of 71.8 is below VISTA's 73.4, Devils' 73.0 and greedy's 75.4, and it is not flagged. So the "best reliable baseline" comparison is not applied symmetrically there.

On other checks the picture is mixed but mostly favourable. MME perception and cognition scores rise slightly on all four backbones. On Qwen2-VL, CHAIR instance rate falls from 8.8 to 6.2, though only against the unmodified model. On AMBER, which uses different images from the calibration set, Shikra's hallucination rate drops from 11.2 to 3.6, while its object coverage falls from 50.9 to 48.9.

## The hyperparameter grid is the most informative plot

![Figure 5 from Chen et al. (2026): heatmaps of CHAIR metrics and F1 over alpha and head count](/imgs/blogs/vocabulary-hijacking-in-lvlms-unveiling-critical-attention-heads-by-excluding-in-fig4.webp)

*Figure 9. The sweep over strength and head count on LLaVA-1.5 7B. Red boxes are the chosen setting.*

Read this against Table 1. The panel titled CHAIR instance shows 18.2 at the chosen setting, which Table 1 reports as the sentence-level rate. The panel titled sentence shows 3.8, the instance rate. The two titles appear to be swapped.

With that in mind, the grid shows the trade-off the paper mentions, and it is steep. At $\alpha = 0.3$ the sentence rate sits near 49, about where greedy is (48.2). At $\alpha = 0.6$ and 550 heads it is 6.4, but F1 falls to 68.3. At $\alpha = 0.8$ and 550 heads it is 4.4 with F1 52.3.

That pattern suggests part of the hallucination reduction comes from the model saying less, or saying safer things. A caption that names fewer objects has fewer chances to invent one. The paper's chosen cell keeps F1 at 76.7, which is a fair trade, but the neighbouring cells show how narrow that window is.

Two further oddities: the rows for 500 and 550 heads are identical across every column of all three panels, and the settings differ by task. The default $\alpha$ is 0.1 for POPE-style questions, 0.6 or 0.7 for captioning and POPE-Chat, and head counts are 300 for Qwen2-VL and 450 elsewhere. These were chosen on benchmarks that also report the results, with no separate held-out tuning split described.

## The head-selection ablation

The cleanest test of the idea is to remove hijacking awareness: set $\mathcal{I}_{\text{inert}}$ to empty, which makes NHAR plain total visual attention.

| LLaVA-1.5 7B | CHAIR sentence | CHAIR instance | CHAIR F1 | POPE F1 | POPE-Chat F1 | MME perception | MME cognition |
|---|---|---|---|---|---|---|---|
| Max-attention heads | 7.8 | 4.4 | 65.8 | 85.6 | 85.5 | 1399.0 | 277.0 |
| NHAR heads (HAVAE) | 18.2 | 3.8 | 76.7 | 86.3 | 87.0 | 1483.9 | 327.9 |

This is a strong result for the paper. Max-attention selection loses 11 points of caption F1 and 51 points of MME cognition, so excluding inert tokens from head scoring matters. It even scores lower on sentence-level CHAIR, which is a good illustration of why that metric cannot be read without F1.

The paper says NHAR wins F1 "across all benchmarks" by a significant margin. The margin is large on captioning and MME, but only 0.7 to 1.5 points on POPE and POPE-Chat.

## What I think, and what would change my mind

**What holds up.** The observation that some image tokens decode to a constant junk word while drawing heavy attention is easy to check, and the anchor words are surprising and specific. Using that to filter a head-ranking metric is a tidy idea, and the max-attention ablation shows it changes outcomes.

**What is weaker.** The causal chain from inert attention to hallucination is mostly correlational. The HAR gap on LLaVA is small, and heads are selected on the same 500 labelled images that the diagnostic plots use. Selecting heads for high attention on real object words and then finding that real words have higher values on those heads is partly expected by construction.

The intervention also does not suppress inert tokens, and explicit suppression made things slightly worse. So the paper does not show that removing hijacking reduces hallucination. It shows that hijacking-aware head selection plus more image attention reduces it.

**Missing ablations.** I would want a random-head control with the same $K$ and $\alpha$, to see how much any 450-head boost achieves. I would also want the boost restricted to non-inert tokens, and a length-matched CHAIR comparison so that shorter captions cannot win by default. Calibration-size results already hint the head set is very stable: ten images give nearly the same CHAIR instance rate as 500.

**What would change my mind.** If random 450-head sets with the same $\alpha$ gave CHAIR reductions close to HAVAE at equal F1, I would conclude that NHAR selection is not the source of the gain. Conversely, if the advantage over random and max-attention heads held on a held-out split with one fixed $\alpha$ across tasks, I would treat the inert-token filter as a real contribution rather than a useful heuristic.

## Practical takeaways

- **Run the logit lens on your visual tokens.** It is cheap, and a constant junk word across layers is a strong hint that a patch is dead weight.
- **Do not rank heads by raw image attention.** A head that looks busy may be reading only inert patches.
- **Always report F1 or caption length next to CHAIR.** The grid above shows hallucination rates falling while the captions degrade.
- **Budget for tuning.** The strength parameter differs between short answers and long captions, so plan a sweep per task.
- **Expect model-specific thresholds.** The anchor words, the outlier rule and even the token filter changed between architectures.

If you want other routes to the same goal, compare [activation steering decoding](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language), which nudges hidden states instead of attention, and [sparse autoencoder steering for LVLMs](/blog/paper-reading/ai-interpretability/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation), which edits interpretable feature directions.

## References

- Yangneng Chen, Junlin Li, Weijun Yao, Xilai Ma, Guodong Du, Wenya Wang, Jing Li. "Vocabulary Hijacking in LVLMs: Unveiling Critical Attention Heads by Excluding Inert Tokens to Mitigate Hallucination." ACL 2026. [ACL Anthology](https://aclanthology.org/2026.acl-long.1782/)
- Code released by the authors: [github.com/lab-klc/HAVAE](https://github.com/lab-klc/HAVAE)
- Related on this site: [attention sinks as catch, tag, release](/blog/paper-reading/ai-interpretability/attention-sinks-a-catch-tag-release-mechanism-for-embeddings), [sink versus diagonal attention](/blog/paper-reading/ai-interpretability/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing), [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in)
