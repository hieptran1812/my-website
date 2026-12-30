---
title: "Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A close reading of an EMNLP 2026 paper that asks whether a patched MoE block's recovery of a fact belongs to one expert or to the routed set, with the controls, the numbers, and the places where they do not add up."
tags: ["paper-reading", "ai-interpretability", "mixture-of-experts", "activation-patching", "causal-tracing", "factual-recall", "qwen3", "mixtral", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models"
  authors: "Yuetian Lu, Ali Modarressi, Yihong Liu, Hinrich Schütze"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1422/"
---

> [!tldr]
> - **The question.** Activation patching can show that a mixture-of-experts (MoE) block restores a corrupted fact. It cannot say whether one expert inside the block did it.
> - **The method.** Cache clean expert updates, and add the clean-minus-noised difference of one expert (or a set) into the corrupted run, with routing held fixed.
> - **Qwen3-30B-A3B-Base.** One recurrent expert, L44E069, accounts for 51.4% of the layer-44 recovery and beats other active experts by 0.400 logit units on 128 held-out facts.
> - **Mixtral-8x7B.** The selected expert is worse than its routed partner (specificity −0.175), but the routed pair as a set beats random pairs by 0.303.
> - **My reading.** The protocol is careful and the headline asymmetry is real enough to take seriously. The effects are small relative to the damage, and a few numbers do not reconcile.

I read the EMNLP 2026 proceedings version (ACL Anthology 2026.emnlp-main.1422, 12 pages including appendices). Numbers I derived myself are labelled author-computed.

## Why a block-level patch is not enough

Causal tracing is a simple experiment with a strong flavour of surgery. You run a model on a factual prompt such as "Virginia State Route 33 is located in" and watch it prefer the right answer, "Virginia". Then you corrupt the run so it forgets, and you put clean internal values back one component at a time. Whatever brings the preference back is causally involved.

In a dense transformer the component is usually an attention head, an MLP layer, or a residual stream position. In a sparse MoE model the MLP is replaced by many parallel "experts", and a small router picks a few of them per token. Qwen3-30B-A3B-Base has 128 experts per layer and picks 8. Mixtral-8x7B has 8 experts per layer and picks 2. For routing background, see [MoE inference, routing and expert parallelism](/blog/machine-learning/inference-engineering/moe-inference-routing-expert-parallel-and-the-load-imbalance-problem).

This creates a gap. The block output is a *sum* of the updates of the selected experts. Patching the whole block restores the sum. It does not tell you whether one term in the sum carried the recovery or whether the terms only work together.

That is the single question of the paper: when patching an MoE block restores a factual prediction, can part of the recovery be tied to a particular expert, or only to the routed set?

## The setup: a fact, a foil, and a corrupted run

The paper uses CounterFact, a dataset of 21,919 records (Meng et al., 2022). Each record gives a subject, a relation template, a true object and a counterfactual object. The counterfactual serves as the *foil*: the wrong answer the model is compared against.

The measurement is a logit difference at the final prompt position:

$$
\Delta(x; a_t, a_f) = \ell_x(a_t) - \ell_x(a_f)
$$

Here $x$ is the prompt, $a_t$ the true object token, $a_f$ the foil token, and $\ell_x(a)$ the next-token logit of token $a$. Neither object appears in the input. A positive $\Delta$ means the model prefers the truth over the foil.

To corrupt the run, the authors keep the text and add Gaussian noise to the input embeddings of the subject tokens only:

$$
h_s^{\text{noised}} = h_s + \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \sigma^2 I)
$$

$h_s$ is a subject-token embedding and $\sigma$ is 3.0 times the standard deviation of the embedding matrix. This is the standard ROME-style corruption. The model still reads a grammatical sentence, but it can no longer tell which subject it is about.

A case is kept only if both objects are single tokens, the clean margin is at least 1.0, and the noise lowers $\Delta$ by at least 0.5. The authors scan a shuffled list until they have 256 usable cases per model. That took 390 records for Qwen3 (65.6% yield) and 581 for Mixtral (44.1%). The cases split into 128 discovery and 128 validation.

The filtering is model-specific, because tokenizers and logits differ. So the two models see different fact sets. Keep that in mind when you compare them.

## Stage one: which layer's block restores the fact?

For each layer $\ell$, the authors take the clean MoE block output at the final position and paste it into the noised run. The score is the *rescue*:

$$
\text{Rescue}_\ell = \Delta_{\text{patched},\ell} - \Delta_{\text{noised}}
$$

A rescue of zero means the patch did nothing. A positive rescue means the clean block output pushed the preference back toward the truth.

The sweep runs on discovery cases only. The chosen layer is then frozen and scored on validation, which stops the layer choice from being tuned to the test facts. Discovery picks layer 44 of 48 for Qwen3 and layer 19 of 32 for Mixtral.

![Three panels: layer-wise rescue curves for Qwen3 and Mixtral, specificity of the selected single experts, and matched-size routed-set contrasts for Mixtral.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-fig1.webp)

*Figure 1 of the paper. Left: held-out rescue per layer. Middle: specificity of the selected expert. Right: Mixtral routed-set contrasts. Error bars are 95% confidence intervals.*

On held-out cases, Qwen3 layer 44 rescues +0.901 [0.752, 1.053] and remains the best site. The next best, layer 42, gives +0.592. Mixtral layer 19 rescues +0.457 [0.331, 0.579], but layer 21 is slightly higher at +0.496. The authors therefore treat L19 as one site in a mid-layer band, not a unique location.

One thing the figure shows and the text does not discuss: several late layers have *negative* rescue. Reading the plot, Mixtral dips to about −0.2 around layer 30, and Qwen3 dips after layer 44. Pasting a clean block output into a corrupted run can push the preference the wrong way, so rescue is not a monotone "amount of knowledge" score.

## Stage two: from a block to an expert

Now zoom into the chosen layer. The problem is that you cannot read an expert's effect from the block output, because it is mixed with the others. The paper defines an expert's routed update by ablation difference:

$$
c_e(x) = \text{MoEOut}(x) - \text{MoEOut}_{\setminus e}(x)
$$

$\text{MoEOut}(x)$ is the block's final-position output, and $\text{MoEOut}_{\setminus e}(x)$ is the same output with expert $e$ suppressed *under the routing observed in that run*. If the router never picked $e$, then $c_e(x) = 0$. No replacement expert is chosen, and the other weights are not renormalised.

In words, $c_e$ is exactly what expert $e$ added to the sum. The patch vector is the clean contribution minus the noised contribution:

$$
\delta_e = c_e(x_{\text{clean}}) - c_e(x_{\text{noised}})
$$

Add $\delta_e$ to the noised block output, run the remaining layers, and measure the rescue. You have replaced only that expert's part of the sum with its clean version.

![Three panels of arrows: clean block output as a sum of expert update vectors, the noised sum with different vectors, and a single expert swap that moves the noised output part of the way back.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-1.webp)

*An illustrative sketch, not data: the block output is a vector sum of routed expert updates, and patching one expert moves the noised sum only part of the way toward the clean one.*

A tiny worked example: along one direction, the clean experts add 3, 2 and 1 units (total 6) and the noised ones add 1, 2 and 0 (total 3). Patching the block moves the output from 3 to 6, while patching only the first expert adds $\delta = 3 - 1 = 2$ and reaches 5. The update vectors add exactly, but the logit effect of a sum need not equal the sum of the logit effects.

The phrase "conditional fixed routing" matters. The intervention asks what happens if the router had made the same choice and only the expert's content changed. It does not ask what the model would do if the expert vanished and a replacement were routed in. The paper says this plainly, and it is a real limit on what "causal" means here.

## Picking an expert without cheating

Two traps are easy to fall into. The first is rarity: an expert that shows up in two discovery cases can have a huge mean rescue by luck. The second is baseline: an expert may rescue a lot simply because any active expert would.

The paper handles rarity with *recurrence-first selection*. A candidate must be clean-active in at least 64 of the 128 discovery cases. Among those, the highest mean rescue wins.

For the baseline it computes specificity on validation cases:

$$
\text{Spec} = \text{Rescue}(e^\star) - \frac{1}{|R|}\sum_{r \in R} \text{Rescue}(r)
$$

$e^\star$ is the frozen selected expert and $R$ is a set of other experts that were routed in the *clean run of the same prompt at the same layer*. Qwen3 uses 3 controls per case and Mixtral 1. Positive Spec means the chosen expert rescues more than an arbitrary routed peer.

This control is the best part of the design. Comparing against experts that were never routed would be trivially easy to beat. Comparing against co-routed peers asks whether *this* expert is special among those that had a chance.

## What Qwen3 shows: a partial, recurrent singleton

Discovery selects layer 44, expert 69, written L44E069. On the 128 validation cases it rescues +0.463 [0.344, 0.590], with specificity +0.400 [0.276, 0.533]. It was clean-active in 112 of 128 discovery cases and 116 of 128 validation cases, so it is nearly always routed for these prompts.

![Bar chart of the layer-44 block rescue, the single-expert rescue, and the cross-fact shuffled patch, with the share of the block rescue that the expert covers.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-3.webp)

*Where the Qwen3 layer-44 rescue goes: the single expert covers about half, and the same expert patch borrowed from another fact does essentially nothing.*

The expert covers 51.4% of the mean layer rescue (0.463 over 0.901). The other half is not attributed to it. When the full layer patch replaces the expert-only patch, the rescue rises by another +0.458 (relation-clustered, 95% CI [0.309, 0.619]).

This is why the authors call it *partial and nonunique*. Think of it as the largest single share in a team result, not a sole owner.

### Is it just a bigger router weight or a bigger vector?

An expert with a larger router weight has a larger update, and a larger vector added to a hidden state can move logits more. Two controls address this, both on 116 cases where L44E069 is active and a peer exists.

The first picks the peer whose clean router weight is closest to L44E069's:

$$
r^\star = \arg\min_{r \in A(x)} \left| w_r(x_{\text{clean}}) - w_{e^\star}(x_{\text{clean}}) \right|
$$

$A(x)$ is the set of other clean-active layer-44 experts and $w$ the router weight. The second scales both patch vectors to the smaller of their two norms:

$$
\tilde\delta_e = \delta_e \cdot \frac{\min(\lVert\delta_{e^\star}\rVert, \lVert\delta_{r^\star}\rVert)}{\lVert\delta_e\rVert}
$$

![Table of selected rescue, matched-control rescue and specificity, raw and after equal-norm scaling.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-fig2.webp)

*Table 9 of the paper: the gate-weight-matched and equal-norm controls for Qwen3.*

With the weight-matched peer, specificity is +0.459 [0.322, 0.607]. After equal-norm scaling it is +0.188 [0.119, 0.259]. It stays clearly positive, so direction matters and not only size.

The same numbers also say that size matters a lot. Equalising norms removes 0.271 of 0.459, about 59% of the raw advantage (author-computed). The paper's line that router weight and patch norm "do not explain the advantage" is fair in the narrow sense that some advantage survives. It should not be read as "norm plays no role".

### Does the patch carry *this* fact?

A patch vector might just be a generic "be confident" push. The authors test this by patching each case with the L44E069 patch vector from a *different* fact. The matched patch rescues +0.463, and the shuffled patch rescues −0.032. The relation-clustered gap is +0.491 [0.256, 0.753], p below .001.

That is a strong result. The expert's contribution is specific to the fact being asked about.

The logit decomposition is informative too. Of the +0.463, +0.394 is the true-token logit going up and −0.069 is the foil logit going down (they add to the total as a difference). True-token probability improves in 67.2% of cases and full-vocabulary rank in 65.6%. No case reaches top-1.

![Table of outcome decomposition: true and foil logit changes, probability and rank improvements, matched versus shuffled rescue, and residual layer effect.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-fig3.webp)

*Table 12 of the paper: what the Qwen3 expert patch does, and what it does not.*

Against all other active experts, L44E069 ranks on average 2.90 among the routed experts (percentile 0.73) over 115 rankable cases. It is top-1 in 53 of those 115, under half. Its advantage over a uniformly random peer is +0.441 [0.309, 0.584].

### How robust is the choice of expert?

The authors vary the discovery/validation split seed (0 to 4) and the recurrence threshold (32 to 96). L44E069 is chosen in all 25 settings, with mean validation rescue +0.398 and specificity +0.344. They also hold out whole relation types from expert selection in five folds, and it is selected 5 of 5 times, with held-out rescue +0.443.

All of these keep the layer fixed at 44, so the layer choice is not stress-tested.

A relaxed-filter run with 512 cases, whose validation half shares only 15 cases with the strict set, keeps specificity at +0.380 on the new cases.

## What Mixtral shows: the set, not the single

For Mixtral, discovery selects L19E006, and the story flips. The expert's rescue is +0.099 [0.018, 0.175] on a layer rescue of +0.457. Its specificity is *negative*, −0.175 [−0.284, −0.072]: a co-routed peer does better on average.

Mixtral routes only 2 experts, so the "active-random" control is literally the one other routed expert. A negative Spec means the partner usually matters more than the discovery pick.

The router-weight control is degenerate here, since there is only one peer. The authors use an equal-norm check instead: over the 83 cases where L19E006 is clean-active, raw specificity is −0.081 [−0.214, +0.042] and equal-norm specificity is −0.062 [−0.130, −0.003].

![Three paired bars with confidence whiskers around a zero line: specificity of the Mixtral expert on all cases, on cases where it is routed, and on the remaining cases.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-5.webp)

*The Mixtral singleton result depends on which cases you count. The third bar is derived by me from the other two and has no confidence interval.*

Read those three intervals together. On the 83 routed cases, the raw specificity interval crosses zero. The equal-norm one barely excludes it.

I computed what the remaining 45 cases, where L19E006 is not routed in the clean run, must contribute: (−0.175 × 128 + 0.081 × 83) / 45 ≈ −0.35. That is roughly 70% of the all-case total. It assumes the all-case control matches the active-pair control on routed cases, which holds when only one peer exists.

So much of the headline negative comes from comparing an absent expert with a present one. The safest statement is that the data give no evidence *for* singleton specificity, which is what the authors conclude. A reader should not take −0.175 as evidence that L19E006 is actively worse when both are present.

### Testing the routed set

A negative singleton does not mean experts do not matter. The authors therefore patch *sets*. Let $S_c$ be the experts routed in the clean run and $S_n$ those routed in the noised run:

$$
D_{\text{top2}} = \sum_{e \in S_c} \delta_e, \qquad D_{\text{union}} = \sum_{e \in S_c \cup S_n} \delta_e
$$

The first restores the clean coalition. The second also accounts for experts that left or entered under noise.

![A row of eight expert cells for the clean and noised runs, with the single-expert, clean top-2 and routing-union patches marked underneath.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-2.webp)

*An illustrative Mixtral case: noise changes which two experts the router picks, so "the single expert", "the clean pair" and "the union" restore different things.*

The clean top-2 patch rescues +0.461 and the union +0.490, against a layer rescue of +0.457. Because these sums follow the additive structure of the block, the paper correctly calls them reconstruction checks and not evidence of specificity.

The real test is against matched-size alternatives. With 8 experts there are 28 pairs, and the baseline is the mean of 8 sampled pairs excluding the clean one.

![Table of matched-size routed-set contrasts for Mixtral: clean top-2 against all-expert pairs and union alternatives, and routing union against same-size coalitions.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-fig4.webp)

*Table 18 of the paper, with contrasts averaged within relation before averaging across 26 relations.*

The clean pair beats random pairs by +0.303 [0.217, 0.385] on all 128 cases. On the 70 cases where the clean and noised routing differ enough to give within-union alternatives, it beats them by +0.176 (p = .0048). The union adds nothing over the clean pair: +0.002, p = .929.

Beating random pairs from all 28 is a modest bar, since most of those pairs include experts the router never chose. The within-union comparison is the sharper one, and it survives with a smaller effect.

## How big are these effects, really?

The paper reports rescues in logit units but not the size of the damage being repaired. The appendix has the number. The noise-scale table gives a mean clean-minus-noised drop of 5.697 logit units at $\sigma = 3.0$ for Qwen3.

![Line chart of noise damage and single-expert rescue across four noise scales, with the rescue as a share of damage written at each point.](/imgs/blogs/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models-4.webp)

*As noise grows, the damage and the expert's rescue rise together; the rescue stays near eight percent of the damage (shares are author-computed).*

On that basis, the full layer-44 block repairs about 15.8% of the drop (0.901 over 5.697), and L44E069 about 8.1% (author-computed). The share is flat: 7.8%, 8.3%, 8.1% and 8.0% at noise scales 1.0 to 4.0.

This does not undermine the localization claim. Activation patching at one position in one layer is not supposed to recover everything, because other layers and positions carry information too. It does mean the finding is "a reliable slice of a late-layer effect", not "where the fact is stored". The authors say they do not identify storage.

### Per-relation spread

The appendix breaks results down by relation, and the spread is large.

| Model | Relation | n | Expert rescue | Spec |
| --- | --- | --- | --- | --- |
| Qwen3 | P937 work location | 5 | +1.387 | +1.350 |
| Qwen3 | P131 admin. location | 6 | +1.240 | +1.160 |
| Qwen3 | P136 genre | 7 | +0.018 | −0.000 |
| Qwen3 | P413 position | 6 | +0.042 | −0.174 |
| Mixtral | P103 native language | 12 | +0.312 | +0.206 |
| Mixtral | P136 genre | 9 | +0.111 | −0.562 |

Each cell rests on 5 to 12 cases, so treat single rows as noise-prone. The pattern still matters: the Qwen3 expert does almost nothing for genre or playing position. "A recurrent expert for factual recall" is better read as a recurrent expert for some relations, mostly places and languages.

## Where the numbers do not reconcile

I found three places where the reporting leaves me unable to reproduce the arithmetic.

**The union patch.** If the block output is the sum of expert contributions, then summing $\delta_e$ over the union of clean and noised experts equals $\text{MoEOut}(x_{\text{clean}}) - \text{MoEOut}(x_{\text{noised}})$. Adding it to the noised output gives the clean block output, which is the layer patch. The union rescue should therefore equal the layer rescue of +0.457, yet Table 17 reports +0.490. The gap is within the confidence intervals, but on the same cases it should be exactly zero. A different averaging, hook point, or weighting could explain it, but the paper does not say which.

**Zero-rescue rows.** Table 4 reports that L44E069 is clean-active in 116 of 128 validation cases, yet 26 rows have exactly zero rescue. For Mixtral the counts are 83 active and 54 zeros. The paper notes that zero rows need not equal inactive cases, since noised routing can differ. That explains fewer zeros than inactive cases, not more. Low-precision logits could produce exact ties, but that is my guess.

**Small count differences.** The noise-scale table counts 115 active cases where Table 4 says 116. In the relaxed-filter table, expert means are computed on 137 of 256 rows, with no explanation of why this differs from the all-row convention in the main results.

None of these changes the sign of a headline result, and the paper's row-level artifact could settle them.

## Limitations the authors state, and ones I would add

The authors are direct about scope. Expert effects are conditional fixed-routing effects at the final position. There is one noise draw per case, one designated foil, single-token objects only, and no free generation. Only the discovery-selected layer is decomposed, so other layer-expert pairs may carry mechanisms that were missed.

They also refuse to attribute the Qwen3 versus Mixtral difference to architecture. The two differ in expert count, top-k, tokenizer, data and retained facts. Their suggestion that 128 experts allow narrower roles than 8 is labelled a hypothesis, and I think that is the right label.

I would add three points. First, selection is *recurrence-first then best rescue*, which can favour a near-always-on expert that does a bit of everything. The shuffled control shows the patch content is fact-specific, but it does not show the expert is specialised.

Second, neither model was compared with a dense baseline, so there is no sense of whether 51.4% is concentrated or diffuse. Third, the specificity comparison uses one selected expert per model, so the claim is existential: there exists such an expert in Qwen3 and the procedure did not find one in Mixtral. It is not a claim that no Mixtral expert is specific.

The choice of ablation also shapes $c_e$. Removing an expert without renormalising is one reasonable counterfactual among several, and [optimal ablation for interpretability](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability) explains why the choice can move conclusions. The set-versus-single tension is a cousin of the OR-gate problem in circuit finding, where components that back each other up look unimportant alone, as discussed in [rethinking circuit completeness](/blog/paper-reading/ai-interpretability/rethinking-circuit-completeness-in-language-models-and-or-and-adder-gates).

## How to use this if you work on MoE models

Before editing or steering an expert, decompose the block instead of trusting a block-level patch. Select on one split and report on another, compare against co-routed peers, equalise patch norms, shuffle facts as a control, and report rescue as a share of the damage.

For knowledge editing, the Qwen3 result suggests an expert-targeted edit might work for some relations, while the Mixtral result suggests you may need to edit or protect the routed set. Neither result tests editing.

## What would change my mind

I would trust the Qwen3 singleton more if it held up under repeated noise draws per fact, under rerouting-allowed ablation, and in a sweep over all layer-expert pairs rather than one chosen layer. I would trust the Mixtral set claim more if the clean pair beat every within-union alternative, not only their mean, and if the union rescue matched the layer rescue as the algebra says it must.

I would change my view of the asymmetry if a second top-8 model showed set-level behaviour, or a second top-2 model showed a specific singleton. Two models with different everything cannot separate the causes. The authors say so too.

## References

- Yuetian Lu, Ali Modarressi, Yihong Liu, Hinrich Schütze. *Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models.* EMNLP 2026. [https://aclanthology.org/2026.emnlp-main.1422/](https://aclanthology.org/2026.emnlp-main.1422/)
- Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov. *Locating and Editing Factual Associations in GPT.* NeurIPS 2022 (source of CounterFact and the subject-noise corruption).
- Jiang et al. *Mixtral of Experts.* arXiv:2401.04088.
- Yang et al. *Qwen3 Technical Report.* arXiv:2505.09388.
