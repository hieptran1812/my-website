---
title: "Preference Heads in Large Language Models: A Mechanistic Framework for Interpretable Personalization"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How ablating attention heads one at a time, then contrasting the model with and without the winners, steers an LLM toward a user's style, and what the results do and do not show."
tags: ["paper-reading", "mechanistic-interpretability", "attention-heads", "personalization", "activation-intervention", "contrastive-decoding", "causal-ablation", "lamp-benchmark", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Preference Heads in Large Language Models: A Mechanistic Framework for Interpretable Personalization"
  authors: "Weixu Zhang et al."
  venue: "ACL 2026"
  url: "https://aclanthology.org/2026.acl-long.2205/"
---

> [!tldr]
> - **Claim.** A small set of attention heads, called Preference Heads, carries a user's style and topic preferences inside a language model.
> - **Method.** Switch off one head at a time, score how much the loss on the user's real text rises, keep the top heads. At decoding time, push the next-word scores away from what the model says without those heads.
> - **Result.** On the LaMP personalization benchmark the method (DPS) is often competitive with three other decoding tricks, and clearly ahead in a few cells.
> - **Surprise.** By my count it is last in all nine cells of the scholarly-title task, and there is no unsteered baseline anywhere in the accuracy tables.
> - **Bottom line.** The head-finding recipe is sensible and cheap to try. The claim that these heads are *the* place personalization lives is not yet established.

This post covers the ACL 2026 long paper by Weixu Zhang, Ye Yuan, Changjiang Han and co-authors from McGill, Mila, MBZUAI, the University of Montreal and Salesforce. I read the venue PDF from the ACL Anthology. Numbers marked "my count" or "my arithmetic" are mine, computed from the paper's tables.

## The problem: where does "you" live inside a model?

Give a language model a few of your past tweets and ask it to paraphrase a new one. It will often pick up your tone without any fine-tuning. Researchers call this implicit personalization.

Most systems that exploit it work from outside the model. They write a better prompt, retrieve more of your history, or fine-tune on your data. None of these says which internal part of the network reads your profile and bends the output.

The authors ask a mechanistic question instead: **is there a small group of components that causally carries the preference?** Their answer is yes, and the components are attention heads.

An attention head is one of many parallel "lookups" inside a transformer layer. At each position it decides which earlier tokens to read and copies some information from them forward. Earlier work tied particular heads to particular jobs, such as induction heads that copy repeated patterns and retrieval heads that fetch facts from a long context.

A preference head, in this paper, is a head whose removal makes the model worse at producing *this user's* text. That is a causal definition, not a correlational one, and it drives everything else.

![Figure 2 of the paper: offline preference head discovery, profile-based routing, and decoding-time differential preference steering](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-fig1.webp)

*Figure 2 of Zhang et al. (2026). Find the heads offline, route a new user to a cluster, then contrast two passes while decoding.*

The pipeline has three stages, and the rest of this post walks through them in order.

| Stage | When it runs | What it produces |
| --- | --- | --- |
| Head discovery | Once, offline | A ranked list of heads per user or cluster |
| Clustering and routing | Offline, then per new user | Cluster weights for that user |
| Differential steering | Every generated token | Adjusted next-word scores |

## Technique 1: scoring a head by switching it off

**The problem.** A model has hundreds or thousands of attention heads. We want to know which ones matter for one user's style.

**The intuition.** Think of a band where you suspect one instrument gives a song its flavor. You mute one instrument at a time and listen. The one whose absence changes the song most is the one you were looking for.

**The mechanism.** Take a dataset of examples $(x, u, y^*)$: a task input $x$, a user profile $u$, and the text $y^*$ the user actually wrote. For each head, zero its output, then ask the model how surprised it is by $y^*$.

**The math.** Surprise is the average negative log likelihood over the $T$ tokens of the reference:

$$
L(M, x, u, y^*) = -\frac{1}{T}\sum_{t=1}^{T} \log p_M\left(y_t^* \mid x, u, y^*_{\lt t}\right)
$$

Here $M$ is a model, $y_t^*$ is the $t$-th reference token, $y^*_{\lt t}$ is everything before it, and $p_M$ is the probability $M$ assigns. Lower is better.

The **Preference Contribution Score** (PCS) of head $h_{l,k}$, the $k$-th head in layer $l$, is the average rise in loss when that head is removed:

$$
\mathrm{PCS}(h_{l,k}) = \mathbb{E}_{(x,u,y^*)\sim\mathcal{D}}\left[\, L(M_{\theta \setminus h_{l,k}}, x, u, y^*) - L(M_\theta, x, u, y^*) \,\right]
$$

$M_\theta$ is the intact model, $M_{\theta \setminus h_{l,k}}$ is the model with that head masked, and $\mathcal{D}$ is the dataset. A positive score means the head was helping. A negative score means the model did better without it.

**The selection step** is then a plain top-K cut over all heads $\mathcal{H}$:

$$
\mathcal{H}_{\text{pref}} = \mathrm{TopK}_{h \in \mathcal{H}} \; \mathrm{PCS}(h)
$$

**A tiny example.** The figure below uses made-up numbers. The intact model has loss 2.00 on a user's text. Removing head A raises it to 2.30, removing B to 2.02, removing C lowers it to 1.90, and removing D raises it to 2.01.

![Toy bar chart of loss with each of four heads switched off in turn; head A causes the biggest rise](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-1.webp)

*Illustrative numbers only. Head A has score plus 0.30 and is picked, C has score minus 0.10 and would be better left off.*

**Where it can fail.** Three things are worth keeping in mind.

- **One head at a time misses teamwork.** If two heads back each other up, removing either alone changes little, so both score near zero. The paper does not test pairs or groups.
- **The score is "loss on this user's text", not "preference".** A head that helps grammar or task comprehension also raises the loss when removed. Nothing in the formula subtracts that generic contribution.
- **Cost grows with heads times examples.** LLaMA-3-8B has 32 layers of 32 heads, so 1,024 heads (my note from the public model config). Scoring needs one forward pass per head per example, plus one intact pass, and the paper does not report this cost.

The second point is the most important one. To isolate preference from competence you would score each head twice, once with the right profile and once with another user's profile, and keep only heads whose score depends on whose profile is shown. The paper does not run that control. A related idea, labelling heads by what their removal does to a target, is the subject of [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in).

## Technique 2: differential preference steering

**The problem.** We know which heads carry the signal. We want more of it, without retraining anything.

**The intuition.** Ask two advisors for the next word. One has read your profile with all heads working, the other is the same person with the preference heads switched off. Wherever they disagree, that disagreement is your preference, so you exaggerate it.

**The mechanism.** At each decoding step, run the model twice on the same context. The first pass gives the usual next-word scores (logits, one number per vocabulary word before normalization). The second pass masks the preference heads and gives "generic" scores.

**The math.** With $\ell^{\text{pref}}_t$ the logits of the intact model and $\ell^{\text{gen}}_t$ the logits with the preference heads masked, the steered logits are:

$$
\tilde{\ell}_t = (1+\gamma)\,\ell^{\text{pref}}_t - \gamma\,\ell^{\text{gen}}_t = \ell^{\text{pref}}_t + \gamma\left(\ell^{\text{pref}}_t - \ell^{\text{gen}}_t\right)
$$

$\gamma \ge 0$ is the personalization strength. The next token comes from $\mathrm{Softmax}(\tilde{\ell}_t)$. The second form, which is my rearrangement, is the easiest to read: start from the normal model and take extra steps in the direction the preference heads push.

**A worked example** with three candidate words and $\gamma$ equal to one. "rigorous" has logit 2.0 with all heads on and 1.0 with preference heads off, so the heads support it. "shocking" goes from 1.6 (heads off) down to 1.0 (heads on), so they suppress it. "new" sits at 3.0 in both.

![Toy logits for three words before and after steering: the supported word rises, the suppressed one falls, the shared one is unchanged](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-2.webp)

*Illustrative numbers. Steering changes only the words on which the two passes disagree.*

The steered logit for "rigorous" is 2 times 2.0 minus 1.0, which is 3.0. For "shocking" it is 2 times 1.0 minus 1.6, which is 0.4. For "new" it stays at 3.0.

In probability terms, "rigorous" goes from about 24% to 48%, "shocking" from 9% to 4%, and "new" from 67% to 48% (my arithmetic on the toy numbers). "new" loses share only because a rival caught up.

**Where it sits among relatives.** This is the familiar contrastive decoding template, the same shape as classifier-free guidance in image models. What differs is the choice of the weakened model. DoLa contrasts layers, context-aware decoding contrasts with and without the context, DeCoRe contrasts with and without retrieval heads, and DPS contrasts with and without preference heads.

**Where it can fail.** A large $\gamma$ can push the output off the fluent path, because logit differences are not guaranteed to be small. It can also amplify whatever else the masked heads did, such as copying names from the profile. The paper does not report which value of $\gamma$ it used, nor a sweep over it.

## Technique 3: clusters, because users are not alike

**The problem.** One global set of preference heads assumes every user is personalized by the same circuit. The authors find that this is not so.

Their evidence is two figures. The first shows per-user score maps: for each of ten random users, a grid of layer by head index colored by PCS. The high scores are few, and the paper reads their locations as varying across users.

![Per-user PCS heatmaps for ten users, layer index against head index](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-fig3.webp)

*Figure 3 of Zhang et al. (2026). Each panel is one user. A few cells are strongly colored, most are near zero.*

Look closely and there is a tension with that reading. In the crop above, a column of high-scoring heads near the bottom shows up in every panel. A shared core plus a user-specific fringe seems a fairer description than "completely different locations".

The second figure measures overlap with the **Jaccard index**: the size of the intersection of two users' head sets divided by the size of their union. Two identical sets score 1, two disjoint sets score 0.

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

For example, if two users each have 20 heads and share 4, the union holds 36 heads and $J = 4/36 \approx 0.11$. This example is mine.

![A 50 by 50 heatmap of pairwise Jaccard overlap between users' top preference head sets, mostly low values](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-fig4.webp)

*Figure 4 of Zhang et al. (2026). Fifty users against fifty users. The diagonal is masked, and most pairs sit well below 0.3.*

Off the diagonal, the values are mostly in the range of roughly 0.1 to 0.2 by eye, with a few pairs near 0.33. The paper says heads are "not shared globally", and draws the conclusion that pooling per-user sets would dilute the signal.

**What this does not rule out.** Low overlap has two explanations: users really use different heads, or the per-user scores are noisy. The paper's dataset table lists about 1,500 users and 18,000 instances for headlines, around a dozen examples each (my division). A ranking of a thousand heads estimated from a dozen examples will reshuffle from sample to sample.

The fix is a split-half test: score one user's heads on half of their examples, again on the other half, and measure the overlap between those two sets. If a user agrees with themself only about as much as with a stranger, the "user-specific" story is noise. No such number is reported.

**The solution the paper adopts** is a middle ground:

1. Embed each user's history with a pretrained sentence encoder.
2. Run k-means to group similar users.
3. Repeat PCS discovery on each cluster's examples.
4. Route a new user to the nearest cluster (hard routing), or spread weight across several (soft routing).
5. In the second pass, suppress each head by a weight combined from the clusters.

The pooling in step 3 also reduces the noise problem above, since each cluster has many more examples than one user. Algorithm 1 writes the generic pass as the model minus a weighted sum of cluster head sets, with weights $w_c$. It does not define what suppressing a head "by 0.4" means numerically, though scaling its output is the natural reading.

The paper also says hard routing does slightly better on classification tasks and soft routing gives steadier gains on generation. It does not report the number of clusters.

## Results, read cell by cell

The evaluation uses LaMP, a benchmark where each example comes with a user's history. The models are LLaMA-3-8B-Instruct, Mistral-7B-Instruct and Qwen2-7B-Instruct. The baselines are three decoding-time methods: CAD, DoLa and DeCoRe.

### Generation tasks

![Table 1 of the paper: ROUGE-1, ROUGE-L and METEOR for CAD, DeCoRe, DoLa and DPS on three generation tasks and three models](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-fig2.webp)

*Table 1 of Zhang et al. (2026). Higher is better. ROUGE counts word overlap with the user's real text, METEOR also credits synonyms and stems.*

My count of first places for DPS in that table:

| Model | News headline (3 cells) | Scholarly title (3 cells) | Tweet paraphrase (3 cells) |
| --- | --- | --- | --- |
| LLaMA-3-8B | 3 | 0, last in all | 3 |
| Qwen2-7B | 1 | 0, last in all | 0 |
| Mistral-7B | 3 | 0, last in all | 2 |

That is 12 first places out of 27. Some margins are large: on Mistral headlines, DPS reaches METEOR 0.1399 against 0.0980 for CAD. Many are tiny: on LLaMA tweets, ROUGE-1 is 0.3389 for DPS and 0.3368 for CAD.

The scholarly-title column is the loud one. On LLaMA-3-8B, DPS scores ROUGE-1 0.3243 while DeCoRe scores 0.4010. It trails on all three metrics on all three models, and the paper's text does not discuss it.

The results section says DPS improves ROUGE and METEOR on headline generation and tweet paraphrasing "across all evaluated models". The table does not support that for Qwen2-7B. DoLa beats DPS on headline ROUGE-1 and ROUGE-L, and CAD beats it on all three tweet metrics.

One small typesetting slip: in the Qwen2-7B headline rows, the printed bold sits on DPS for ROUGE-1 and ROUGE-L although DoLa's numbers (0.1642 and 0.1473) are higher than DPS's (0.1627 and 0.1450). I count those two cells as DoLa wins.

### Classification and rating tasks

The paper's Table 2 covers only LLaMA-3-8B and Qwen2-7B. Mistral is absent without explanation. Here are the headline cells, with lower better for the two error metrics.

| Model | Method | Citation acc. | Movie tag acc. | Rating MAE |
| --- | --- | --- | --- | --- |
| LLaMA-3-8B | DeCoRe | 0.6232 | **0.4639** | 0.4442 |
| LLaMA-3-8B | DoLa | 0.6156 | 0.2800 | **0.4200** |
| LLaMA-3-8B | DPS | **0.6356** | 0.4610 | 0.4236 |
| Qwen2-7B | CAD | 0.6230 | 0.1850 | **0.3180** |
| Qwen2-7B | DoLa | 0.6790 | 0.2412 | 0.3200 |
| Qwen2-7B | DPS | **0.6932** | **0.3902** | 0.3276 |

Qwen2-7B movie tagging is the strongest single result: 0.3902 accuracy against 0.2412 for the next best. Across both models, DPS takes 6 of the 12 columns of Table 2 (my count).

The text says DPS achieves the lowest error on the product rating tasks. The table says otherwise: DoLa has lower MAE and RMSE on LLaMA, and on Qwen2 DPS has the highest MAE of the methods shown, 0.3276 against CAD's 0.3180.

### The missing row

Neither table has the plain model with no steering. Every comparison is DPS against another intervention, so we cannot tell how much personalization steering adds over simply prompting with the profile. It is possible that several baselines are below the unsteered model, and a method that beats them could still do nothing.

This is the single most consequential gap in the paper. One extra row per model would answer it.

## The controls: are these the right heads?

A head-selection method should beat picking heads at random. The paper compares DPS against random head sets of the same size and random masking patterns of matched sparsity.

![Three layer-by-head maps: true preference heads are sparse with a cluster at head 18, random weights and random masks are diffuse](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-fig5.webp)

*Figure 5 of Zhang et al. (2026). Left: the discovered heads. Middle and right: the random controls.*

The left panel is genuinely interesting. The strongest cells form a vertical cluster at head index 18 around layers 28 to 30, near the top of the network. The rest is mostly empty.

The other two panels are less informative than they look. A random selection is diffuse by construction, so its map cannot fail to look unstructured. What matters is the metric drop.

The text says replacing preference heads with random heads "consistently degrades performance", and that random masking is unstable. No table or number accompanies either statement. The introduction's claim that masking preference heads disrupts personalized behavior is likewise not quantified.

So the causal story currently rests on the PCS definition itself: heads were chosen because removing them raises the loss. That is true by construction on the data used for selection. An ablation on held-out users would turn it into evidence.

## How many heads? The K sweep

![Accuracy and F1 against the number of selected heads, and the Jaccard overlap between head sets at different K](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-fig6.webp)

*Figures 6 and 7 of Zhang et al. (2026). Left: metrics against the number of heads. Right: overlap between head sets at different sizes.*

The paper says performance improves as K grows and saturates at a moderate count. In the plot, accuracy stays between about 0.627 and 0.630 and F1 between about 0.613 and 0.617 from 10 to 160 heads (read by eye). The error bars are around 0.02, several times larger than any movement.

A fair reading is that K makes no detectable difference in this range. That is reassuring for robustness. It is less reassuring for the claim that the signal concentrates in a particular set, since ten heads do about as well as 160.

The right panel is also largely arithmetic. Top-K sets from one ranking are nested, so the overlap between the top 10 and the top 20 is exactly 10 divided by 20, or 0.5. The visible pattern of 0.5, 0.25, 0.12 and 0.06 is what nesting predicts, so it does not show that the ranking is stable.

## What it costs at inference

The method runs two passes per generated token. The paper estimates FLOPs for LLaMA-3-8B with 32 generated tokens.

| Prompt length | Standard | DPS | Overhead |
| --- | --- | --- | --- |
| 512 | 6.57 TFlop | 6.96 TFlop | 1.06× |
| 1,024 | 13.04 TFlop | 13.43 TFlop | 1.03× |
| 2,048 | 26.80 TFlop | 27.21 TFlop | 1.02× |

The added cost is about 0.4 TFlop at every prompt length, which is just the 32 new tokens run a second time. That implies the two passes share the prompt computation.

![Stacked cost bars: one pass, the paper's estimate with a reused prompt, and a full second pass that would roughly double the cost](/imgs/blogs/preference-heads-in-large-language-models-a-mechanistic-framework-for-interpreta-3.webp)

*The third row is my estimate, not the paper's. It applies if the masked model reads the prompt itself.*

Sharing is a design decision with a consequence. Masking a head changes what later layers compute, including the cached keys and values for prompt tokens. If the second pass reuses the intact cache, only the new tokens feel the mask. If the masked model processes the prompt itself, the bill roughly doubles.

The paper does not say which of the two it does, or how that choice affects quality. A reader implementing DPS should test both.

## Human and model judges

On the headline task, the authors sampled 100 test cases and showed annotators the profile, the article and two anonymized headlines, one from CAD and one from DPS. DPS won 40% on profile alignment and CAD 34%. The remaining 26% presumably were ties or neither, though the paper does not say.

My arithmetic: among the 74 decided cases, a 40 to 34 split gives a two-sided sign test p-value of roughly 0.56. The human result is consistent with no difference.

A second evaluation used GPT-5.2 as a judge with 1 to 5 scales. DPS scores higher than CAD on all five: relevance 4.45 against 3.97, fluency 4.83 against 4.51, style 3.91 against 3.62, alignment 3.93 against 3.63, and factuality 4.21 against 4.08. Fluency and relevance move as much as or more than style and alignment, which suggests DPS headlines were judged better in general rather than more personal in particular.

## Critique: what is solid and what is not

**Solid.**

- The definition is causal and simple. Anyone with access to the model can reproduce the ranking.
- The method needs no training and changes no weights.
- Reporting per-user head sets and their disagreement is more honest than assuming one global circuit.
- The authors state plainly that DPS needs access to internals, so it cannot be used on API-only models.

**Weak or missing.**

- No unsteered baseline and no prompt-only baseline in the accuracy tables.
- No control separating preference from general task competence, such as swapping in another user's profile.
- Ablation claims with no numbers.
- Values of K, γ and the cluster count are not given for the headline tables, and the promised sensitivity analysis shows only K.
- Text claims about tweet paraphrasing and rating error that the tables contradict.
- No discussion of the uniform loss on scholarly titles.

**What would change my mind.** I would accept that these are preference heads if three things held on held-out data. First, DPS beats the unsteered model with the same profile prompt. Second, the gain mostly vanishes when the profile is swapped for another user's, while the generic quality stays. Third, a user's head set agrees with itself across split halves much more than with other users' sets.

## When to reach for this

**Try it** when you host an open-weight model, you have a few reference texts per user group, and you want a training-free knob. The discovery step is offline and can be done once per cluster.

**Skip it** when you only have API access, when the second pass breaks your latency budget, or when your task looks like scholarly titling, where the reported results are clearly worse.

**Before shipping,** add the baseline the paper lacks: the same model, same profile prompt, no steering. Then try a random head set of the same size on your own data.

For a closely related line of work that steers with a vector added to hidden states instead of by masking heads, see [Personalized Text Generation with Contrastive Activation Steering](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering), which this paper cites. For the question of how consistently attention heads keep their roles across trained models, see [Quantifying LLM Attention-Head Stability](/blog/paper-reading/ai-interpretability/quantifying-llm-attention-head-stability-implications-for-circuit-universality).

## References

- Weixu Zhang, Ye Yuan, Changjiang Han, Yuxing Tian, Zipeng Sun, Linfeng Du, Jikun Kang, Hong Kang, Xue Liu, Haolun Wu. [Preference Heads in Large Language Models: A Mechanistic Framework for Interpretable Personalization](https://aclanthology.org/2026.acl-long.2205/). ACL 2026, pages 47742 to 47754.
- Code released by the authors: [github.com/weixuzhang/DPS](https://github.com/weixuzhang/DPS).
- Related on this site: [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in), [Contrastive Activation Steering for personalization](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering).
