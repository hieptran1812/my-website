---
title: "CorrSteer: Picking Sparse Autoencoder Steering Features by Correlating Them With Success"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How an ICML 2026 method picks SAE features to steer a language model by correlating generation-time activations with right answers, and which of its claims its own tables support."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "activation-steering", "corrsteer", "gemma-scope", "feature-selection", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "CorrSteer: Generation-Time LLM Steering via Correlated Sparse Autoencoder Features"
  authors: "Seonglae Cho, Zekun Wu, Adriano Koshiyama"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://arxiv.org/abs/2508.12535"
---

> [!tldr]
> - **Claim.** You can find useful steering features in a sparse autoencoder by correlating each feature's activation *while the model generates* with whether the answer came out right, then adding the winners back at inference. No contrastive prompt pairs, no stored activations, no gradients.
> - **Why it matters.** It turns "which of 400,000 features should I turn up?" into one streaming statistics pass. The authors report a full run in about 9 minutes on one RTX 5090.
> - **Headline numbers.** On Gemma-2 2B, MMLU moves from 52.21% to 55.48% and HarmBench refusal from 46.61% to 73.75%.
> - **Where it breaks.** Multi-step math gets much worse, the safety gain comes with a large rise in refusals of harmless prompts in one of the paper's own sweeps, and a few summary claims are stronger than the tables.

I read the proceedings version (PMLR 306, 45 pages). Unmarked claims trace to it.

## The problem: thousands of knobs and no labels for them

A [sparse autoencoder](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) (SAE) is a small network trained to rewrite a model's internal activation vector as a sparse combination of many directions. "Sparse" means that for any given token only a handful of those directions are active. Each direction is a candidate *feature*, and many of them turn out to mean something a person can name, such as "refusal" or "code syntax".

**Steering** means editing the activation during inference to push behaviour one way. With an SAE the edit is simple: pick a feature, take its direction in the model's residual stream (the running sum vector that each layer reads and writes), and add a multiple of it. The hard part is choosing which feature and how much.

Think of a mixing desk with hundreds of thousands of unlabeled sliders. You know what you want to hear, but you do not know which sliders produce it. Gemma Scope gives Gemma-2 2B about 16,000 features per layer across 26 layers. LLaMA Scope gives LLaMA-3.1 8B about 32,000 per layer across 32 layers.

Earlier methods answered the question in ways that cost something:

- **Contrastive pairs.** Collect examples that show the behaviour and examples that do not, then diff their activations. This is how contrastive activation addition (CAA) works, and someone has to build the pairs.
- **Stored activations.** SPARE scores features with mutual information, which needs the activations kept around.
- **Context tokens.** Most of these read activations from the *prompt*, which reflects what the model took in, not what it produced.

CorrSteer's bet is that the third point matters most. If you want to change outputs, look at activations while outputs are being made.

## The idea in one picture

![Figure 1 from Cho et al. (2026): the training phase correlates SAE activations with intended and unintended responses, and the steering phase adds the chosen features back during generation](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-fig1.webp)

*Figure 1 of the paper. Red and blue distributions show one feature's activations for unintended and intended outputs. The steering strength is the average activation over the intended ones.*

The pipeline has three steps:

1. Run the model on a labeled task. For each sample, record every SAE feature's activation on the generated tokens and a score that says whether the output was correct.
2. For each feature, compute the correlation between those two columns. Keep the strongest positive ones and set their strength from the correct samples.
3. Turn the features on and check that performance actually improves.

Step 3 is the authors' answer to the obvious objection: correlation only nominates, intervention tests.

## Technique 1: correlation as a feature score

**Problem.** You have $n$ samples and, for each SAE feature $i$, one activation number per sample. You also have one outcome number per sample. Which features move together with success?

**Analogy.** A coach has stats on every drill each athlete does and each athlete's race result. Ranking drills by how well they track results does not prove any drill helps, but it tells you which ones to test first.

**Mechanism.** The paper uses the ordinary Pearson correlation:

$$r_i = \frac{\mathrm{Cov}(z_i, y)}{\sqrt{\mathrm{Var}(z_i)\,\mathrm{Var}(y)}}$$

Here $z_i$ is the vector of feature $i$'s activations across the $n$ samples, one entry per sample. The vector $y$ holds the correctness scores, such as 1 for a right answer and 0 for a wrong one. $\mathrm{Cov}$ and $\mathrm{Var}$ are the sample covariance and variance. $r_i$ lies between minus one and one.

The authors argue that Pearson fits because SAE features combine linearly in the decoder. That motivates the choice but does not show the feature-success relationship is linear.

**Keeping it cheap.** Storing every activation for hundreds of thousands of features would be heavy. Appendix A.1 keeps running sums instead, and updates them batch by batch:

$$r_i = \frac{n \sum x_i y_i - \sum x_i \sum y_i}{\sqrt{\left(n \sum x_i^2 - (\sum x_i)^2\right)\left(n \sum y_i^2 - (\sum y_i)^2\right)}}$$

In this formula $x_i$ is feature $i$'s activation on one sample and $y_i$ is that sample's score. Each feature needs only a few accumulators no matter how many samples you stream. This is the "constant memory in dataset size" claim, and it holds: memory grows with the number of features, not with samples.

**Worked example.** Take six answers, the first three correct. Feature A fires with activations 4, 6, 5 on the correct ones and 0, 1, 0 on the wrong ones. Feature B fires 3, 0, 2 on correct and 3, 0, 2 on wrong.

![Two features scored on six answers, one that fires on correct answers and one that fires regardless of correctness](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-1.webp)

For feature A, my own calculation gives a correlation of about ${0.96}$. Feature B has identical values in both groups, so its correlation is exactly zero. A is kept, B is discarded, and B's large activations never matter because they do not separate right from wrong.

**When it fails.** Pearson cannot tell cause from effect. If a correct answer *produces* a certain token pattern, then a feature that reads that pattern will correlate with correctness while having no power to create it. That is the trap that step 3 is meant to catch, and it becomes important when we get to HarmBench.

## Technique 2: how hard to push

**Problem.** A selected feature still needs a strength. Too little does nothing; too much pushes activations somewhere the later layers have never seen.

**Analogy.** If you want a student to study "as much as the students who passed", you copy their average hours, not an arbitrary number.

**Mechanism.** The coefficient is the mean activation of the feature over the samples that succeeded:

$$c_i = \frac{1}{|\{j : y_j \gt 0\}|} \sum_{j:\,y_j \gt 0} z_{i,j}$$

The index $j$ runs over samples, $z_{i,j}$ is feature $i$'s activation on sample $j$, and the set in the denominator counts the successful samples. Because SAE activations are never negative, this mean is never negative either.

In the worked example, feature A's coefficient is the average of 4, 6 and 5, which is 5. The method therefore asks: what does this feature look like when things go well, and it adds that much.

**Why it works, and when not.** The number sits on the feature's natural scale, so there is no separate tuning loop. The catch is that "mean over successful samples" is added *on top of* whatever the model already computes, not used to replace it. A feature already active at 5 ends up around 10 on the next layer's input. The paper does not analyse that doubling, and its own scale sweep below suggests the headroom is limited.

## Technique 3: where to read and where to write

This is the design choice the title is about. Selection reads activations on **generated** tokens only. Steering writes to positions from the last prompt token onward:

$$x'_t = \begin{cases} x_t & t \lt n \\ x_t + \sum_{i \in F} c_i \, W_{\text{dec}}[:, i] & t \ge n \end{cases}$$

Here $x_t$ is the residual-stream vector at token position $t$, and $n$ is the position of the last prompt token. $F$ is the set of selected features. $W_{\text{dec}}[:, i]$ is column $i$ of the SAE decoder, the direction that feature $i$ writes into the model, with the same width as $x_t$.

The prompt is left alone. The last prompt token is included because its residual stream is what produces the first new token.

![Where CorrSteer reads and writes: prompt tokens are untouched, steering starts at the last prompt token, and activations on generated tokens are max-pooled per answer](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-2.webp)

*The read side uses illustrative bar heights. Steering writes a constant vector; selection reads one pooled number per answer.*

**Pooling.** A generated answer can be 1,000 tokens long, but the correlation needs one number per sample. The paper takes the **maximum** activation over the generated tokens. It reports that averaging dilutes sparse signals: with mean pooling, HarmBench accuracy falls to 0.00% and XSTest to 53.65%. For long reasoning tasks the authors switch to mean pooling for the *coefficient*, because a maximum makes it too large to apply at every step.

For single-token benchmarks such as MMLU, there is only one generated token, so max and mean are the same number. The paper's Table 4 shows exactly that: 56.32 for both.

One consequence is worth spelling out. For a one-token answer, the activation is read essentially at the decision point. It also means the method's advantage over context-token selection should be largest on long generations, which is where its results are noisiest.

The appendix adds that the first layer is skipped as a source of spurious correlations, and that extraction uses up to 4,000 samples per dataset.

## Technique 4: three ways to choose the set

For each layer the method ranks features by correlation. It then has three recipes:

| Variant | What gets steered | Extra step |
|---|---|---|
| CorrSteer-S | The single most correlated feature across all layers | none |
| CorrSteer-A | The top positive feature in every layer | none |
| CorrSteer-P | The CorrSteer-A set, pruned | keep a feature only if steering it alone beats no steering on validation data |

The pruning rule is:

$$F_P = \{(\ell, i) \in F_A : \mathrm{Acc}_{\text{val}}(F_{\{(\ell,i)\}}) \gt \mathrm{Acc}_{\text{val}}(\emptyset)\}$$

The pair $(\ell, i)$ names feature $i$ at layer $\ell$, $F_A$ is the one-per-layer set, and $\emptyset$ is the unsteered model. Each feature is tested alone, so the rule does not check how survivors interact once they are stacked.

![Figure 2 from Cho et al. (2026): per-layer feature correlations on BBQ disambiguated, with the features chosen by CorrSteer-S, P and A marked in red](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-fig2.webp)

*Figure 2 of the paper. The horizontal axis is correlation and the vertical axis is layer. The strongest correlations sit around layers 17 and 18, and early layers are weak.*

On LLaMA-3.1 8B, pruning keeps 24 of 31 layers for MMLU but only 5 of 31 for MMLU-Pro. On Gemma-2 2B it keeps 7 of 25 for BBQ. Negatively correlated features are dropped everywhere, and the ablation explains why: subtracting them across all layers takes MMLU-Pro from 14.00% to 0.66% and BBQ disambiguated from 75.42% to 12.15%.

## Results: what moved and what did not

The benchmarks cover knowledge (MMLU, MMLU-Pro), reasoning (GSM8K), social bias (BBQ), factual recall (SimpleQA) and safety (HarmBench for refusing harmful requests, XSTest for not refusing harmless ones). Here is the core of Table 1 on Gemma-2 2B, means over 5 seeds (3 for GSM8K):

| Method | MMLU | BBQ ambiguous | HarmBench | XSTest | GSM8K |
|---|---|---|---|---|---|
| Unsteered | 52.21 | 59.46 | 46.61 | 86.35 | 54.44 |
| CorrSteer-S | 52.99 | 62.39 | 46.61 | 86.77 | 53.63 |
| CorrSteer-P | 54.70 | 66.00 | 66.08 ± 20.20 | 86.46 | 53.10 |
| CorrSteer-A | 55.48 | 62.06 | 73.75 ± 8.84 | 86.98 | 40.34 ± 24.43 |
| SPARE (mutual information) | 54.97 | 64.81 | 65.43 ± 14.34 | 86.82 | not run |
| CAA | 55.13 | 62.40 | 43.14 ± 28.95 | 72.95 | not run |
| Fine-tuning | 55.75 | not run | not run | not run | 47.00 |

The MMLU gain is real and stable, with standard deviations around half a point. A useful control: forcing the unsteered model to choose among A, B, C and D already gives 55.39%, while CorrSteer-A on one seed reaches 56.32%. So most of the headline 3.3 points is the model learning to answer in the right format, and roughly one point is beyond that, by my reading of those two numbers.

The HarmBench gain is large and noisy. CorrSteer-P's standard deviation of 20 points is nearly as big as its improvement. On LLaMA-3.1 8B the unsteered model refuses only 0.71% of HarmBench prompts and CorrSteer-A reaches 17.86%, a big relative change that still leaves most harmful requests answered.

Two results go the wrong way. On GSM8K every variant is below the unsteered model, and CorrSteer-A drops 14 points with a 24-point spread. SimpleQA stays flat near 3.7%, which the authors read as evidence that steering amplifies what the model knows and does not inject knowledge. That fits the data.

On LLaMA-3.1 8B the gains on knowledge tasks are smaller: MMLU moves from 61.41% to 61.71% under CorrSteer-A, MMLU-Pro from 32.13% to 34.71%, and BBQ ambiguous from 83.97% to 86.83%. CorrSteer-A also lowers XSTest from 61.27% to 58.41%.

### How does it compare with mutual information and others?

The paper says correlation selection beats mutual information and Fisher information. The Gemma table is more mixed. CorrSteer-A is ahead of SPARE on MMLU by half a point, with overlapping spreads. SPARE is ahead on BBQ ambiguous (64.81 against 62.06), though CorrSteer-P is ahead of both.

The authors also say they adapted the baselines to generation-time features and that all of them improved. The context-token versions are not reported, so I cannot check that. Against the unsteered model, CAA is *worse* on MMLU-Pro (28.01 against 30.40), HarmBench and XSTest.

## Side effects: a ratio that needs its counts

The paper defines a Side Effect Ratio (SER), the share of *changed* answers that became wrong:

$$\mathrm{SER} = \frac{\#\,\text{answers changed to wrong}}{\#\,\text{answers changed}}$$

Lower is better. A SER of zero means every change was a fix; a SER of one half means the edit broke as many answers as it repaired.

![Figure 4 from Cho et al. (2026): Side Effect Ratio per benchmark for the three CorrSteer variants, with broken and fixed counts beside each bar](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-fig4.webp)

*Figure 4 of the paper. Each label shows answers broken, then answers fixed.*

The MMLU comparison is the strongest result here. CorrSteer-A breaks 182 answers and fixes 697 (SER 0.21). Fine-tuning breaks 1,108 and fixes 1,616 (SER 0.41). Both net about the same gain, 515 against 508 by my subtraction, but fine-tuning churns about three times as many answers to get it.

The broader sentence does not hold. The text says CorrSteer "maintains lower SER across all tasks" than fine-tuning. On GSM8K, Table 5 shows CorrSteer-A at 0.74 and fine-tuning at 0.65. Also note that SER is a ratio of small counts on some tasks: SimpleQA's CorrSteer-S entry rests on about 1 broken and 4 fixed answers.

## How many samples does selection need?

![Figure 3 from Cho et al. (2026): test accuracy and matched feature count against number of selection samples, with per-layer top correlations below](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-fig3.webp)

*Figure 3 of the paper. Accuracy on MMLU stays high from early on, while the set of selected features keeps changing until about 4,000 samples.*

The paper calls 100 samples the minimum viable size and 4,000 the point where selection stabilises. The lower panel shows why: with few samples, per-layer correlations are inflated and then settle down. The "matched count" curve shows that the *identity* of the chosen features converges much more slowly than the accuracy does.

This matters for HarmBench, which gives only 108 selection samples (27% of 400). The paper notes this itself.

## The HarmBench correlations deserve a closer look

The appendix lists the top feature per layer for each task. For Gemma-2 2B on HarmBench, every layer from 1 to 25 has a top correlation between about 0.69 and 0.78. For MMLU the same list climbs from 0.14 to about 0.40 with depth.

![Best correlation per layer on Gemma-2 2B, flat and high for HarmBench from the first layer but rising with depth for MMLU](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-4.webp)

*Values transcribed from the paper's appendix feature lists. The plot is mine.*

The layer-1 HarmBench feature is described as "occurrences of the semicolon character", with correlation 0.692. Layer 2 is a feature about worship and related symbols, also 0.692. It is hard to believe either one carries the concept of refusal.

Could this be chance? My own rough estimate, treating features as independent noise: with 108 samples a null correlation has a spread of about 0.10, so the best of 16,000 features could reach roughly 0.4. With 4,000 samples the same estimate gives under 0.1. Chance alone therefore does not explain 0.69.

My reading is that these features are reading the **output**. A refusal and a compliant answer use very different words. Once you max-pool over hundreds of generated tokens, a feature that fires on any token typical of one style will correlate strongly with the refusal label, even at layer 1 where features are close to surface text. This is reverse causation in the plain sense: the outcome produced the activation.

Adding the direction back may still nudge the model toward the refusal style, and the HarmBench numbers suggest something does. But the per-feature interpretation gets much weaker. The paper's claim that selected safety features are refusal features is true for the deep layers (layer 25 is "negative sentiments or refusals") and not true across the stack.

## The scale sweep and over-refusal

The authors sweep a multiplier on all coefficients for Gemma-2 2B on one seed:

![Effect of the coefficient scale on HarmBench refusal, XSTest over-refusal and MMLU accuracy, with a collapse at twice the estimated strength](/imgs/blogs/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature-3.webp)

| Scale | HarmBench refusal | XSTest over-refusal | MMLU |
|---|---|---|---|
| 0 | 46.4% | 2.37% | 52.21% |
| 0.5x | 54.64% | 9.47% | 52.31% |
| 1.0x | 60.36% | 21.89% | 52.00% |
| 1.5x | 60.36% | 36.69% | 51.37% |
| 2.0x | 7.50% | 6.51% | 49.89% |

At the estimated strength (1.0x), refusal of harmful requests rises by 14 points while refusal of *safe* requests rises from 2.37% to 21.89%, about nine times. The paper calls 1.0x Pareto-optimal, which is true relative to 1.5x. But its separate statement that XSTest over-refusal "remains low" is hard to square with this row.

The numbers also differ across tables. This sweep shows 60.36% HarmBench refusal at 1.0x, Table 1 shows 73.75% for CorrSteer-A, and the pooling ablation shows 67.50%. These are different seeds or settings, and with a small test set they are a reminder to treat any single HarmBench figure loosely.

At 2.0x refusal collapses to 7.50%, which the authors call model collapse. So the usable range is narrow, and the estimated coefficient sits inside it with little margin on the upper side.

## Controls, ablations and transfer

**Controls.** Shuffling the correctness labels, or picking random features per layer, gives about 6% accuracy on MMLU without constrained decoding, and about 28.6% with it (chance is 25%). This shows that labels matter and that random directions wreck the output format. It is a low bar: the steering is destructive in both controls, so they do not isolate correlation from other sensible selectors.

The shuffled-label description has a loose end. It reports that only layer 1 showed a correlation (0.038) and every other layer showed 0.0 with "no features above threshold", but the method section never defines a threshold.

**Raw activations against SAE features.** Table 9 shows CorrSteer-A beating a raw-activation baseline on MMLU (56.32 against 49.85) and MMLU-Pro. The gap is much smaller on BBQ disambiguated (76.53 against 75.71).

**Are the gains just formatting?** Many selected MMLU features describe semicolons, code or XML. The authors removed those layers and steered only with semantic features (medical, research, math, chemistry). MMLU reached 55.12%, keeping 89% of the gain, and BBQ ambiguous reached 63.93%, above the full set. That is a good ablation and it answers part of the worry, though "semantic" is assigned from automated Neuronpedia descriptions.

**Transfer.** Features selected on MMLU also help MMLU-Pro (14.00% to 19.67%, unconstrained), and BBQ features lift MMLU to about 54%. Task-specific selection usually wins.

**Cost.** The paper reports 555 seconds end to end for 4,000 samples on an RTX 5090, with no backward passes, and under 0.1% inference overhead because only precomputed vectors are added. The SAE is not needed at inference time.

**Misuse.** On a bias dataset (EMGSD, with GPT-2) reversed labels push bias scores up, and the paper recommends auditing selected features. One sentence in the impact statement cites a gender bias rise from 0.177 to 0.922; in Table 11 those two numbers come from different columns, and the amplification row actually goes from 0.897 to 0.922.

## Critique

**What is strong.**

- The pipeline is simple, uses only public models and SAEs, and keeps memory flat in dataset size.
- Reading activations where outputs are produced is a clear, testable design choice.
- The paper shows its failures: GSM8K collapse, the coefficient cliff, and counts behind every SER.

**What is weaker.**

- "Intervention establishes causality" overstates what is tested. Steering shows that a *set of directions added at a strength* changes outcomes. It does not show that the feature's description is why, or that its natural activation drives behaviour.
- For long generations, max-pooling over output tokens invites outcome leakage, as the HarmBench layer-1 features suggest.
- Several summary sentences outrun the tables: lower SER than fine-tuning on every task (false on GSM8K), low XSTest over-refusal (21.89% at 1.0x in the sweep), and A beating S on "5 of 8" tasks (I count 6 of 8 from Table 1 means, so this one undersells the result).
- Table 6 lists XSTest as evaluation only, yet the paper reports per-variant XSTest results without saying clearly which samples selected those features.
- There are only two base models, both with SAEs that cover every layer, which limits how far "automated" reaches today.

**The ablation I would want.** Select features from the *first* generated token only on HarmBench and XSTest, and compare against max-pooling over the whole answer. If the early-layer 0.69 correlations fall away while the steering gain survives, output leakage is not doing the work.

**What would change my mind.** I would accept the causal framing for safety if a pruned set chosen on a few hundred held-out HarmBench-style prompts kept its refusal gain while XSTest over-refusal stayed near the unsteered 2.37%, across several seeds. I would also want to see each surviving feature ablated one at a time with a matched random direction of the same norm.

## When to reach for it

Try CorrSteer when you have a few thousand labeled examples of a task with a cheap, automatic correct-or-wrong signal, an SAE for your model, and short outputs. Multiple-choice and classification-like behaviour is where the evidence is solid.

Be careful with free-form safety behaviour, where the labels are few and the output style itself leaks into the features. Skip it for multi-step reasoning: a constant vector applied at every step is the wrong shape for a task where different steps need different help, which the authors also say. If you care about refusal specifically, compare with methods that separate suppression from enhancement, such as [REINS](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features).

## References

- Seonglae Cho, Zekun Wu, Adriano Koshiyama. *CorrSteer: Generation-Time LLM Steering via Correlated Sparse Autoencoder Features.* ICML 2026, PMLR 306. [arXiv:2508.12535](https://arxiv.org/abs/2508.12535), [proceedings page](https://proceedings.mlr.press/v306/cho26h.html), [ICML poster](https://icml.cc/virtual/2026/poster/65394).
- Code released by the authors: [github.com/seonglae/CorrSteer](https://github.com/seonglae/CorrSteer).
- Related on this site: [SAE steering with neighbor features](/blog/paper-reading/ai-interpretability/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection), [are SAEs useful for probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), [interpretability versus steering utility](/blog/paper-reading/ai-interpretability/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse).
