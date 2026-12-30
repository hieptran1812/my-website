---
title: "Induction Meets Biology: How Protein Language Models Find Repeats"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A circuit analysis of ESM-3 and ESM-C showing that induction heads copy residues between repeated segments, helped by neurons that know which amino acids substitute for each other."
tags: ["paper-reading", "ai-interpretability", "icml-2026", "mechanistic-interpretability", "protein-language-models", "induction-heads", "circuit-discovery", "attribution-patching", "esm"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Induction Meets Biology: Mechanisms of Repeat Detection in Protein Language Models"
  authors: "Gal Pomerants et al."
  venue: "ICML 2026 (PMLR 306)"
  url: "https://arxiv.org/abs/2602.23179"
---

> [!tldr]
> - **Claim.** Protein language models fill in a masked residue inside a repeated segment with a two-part machine: general pattern-matching borrowed from text transformers (induction heads and position heads), plus biology-specific parts (neurons and heads tuned to particular amino acids and groups of similar ones).
> - **Why it matters.** Repeats shape protein structure and function, and classical repeat finders rely on hand-built substitution scores. The model appears to learn a similar notion of similarity on its own.
> - **Most interesting result.** The circuit found on *mutated* repeats also works on exact and synthetic repeats, but the circuits found on those easier cases do not fully work on mutated ones.
> - **Where it is weak.** The roles of the components rest mostly on attention pictures and attribution scores. There is no targeted knockout of the induction heads alone.

A protein is a string of letters, one per amino acid, and many of those strings contain the same stretch twice. Evolution copies a segment, then lets the two copies drift apart by mutation. Spotting the second copy of something that has been edited is a classic bioinformatics problem, and protein language models (PLMs) turn out to do it well just by predicting hidden letters.

The paper I am reading here asks *how* they do it. It is by Gal Pomerants, Yaniv Nikankin, Anja Reusch, Tomer Tsaban, Ora Schueler-Furman and Yonatan Belinkov, published at ICML 2026. I read the arXiv version (2602.23179v5, dated 19 July 2026), which carries the same proceedings footer.

![Two approximate repeat copies with a masked letter and the three processing stages drawn on them](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-1.webp)

The diagram above is the mental model. Copy B of a repeat has one hidden letter, marked `?`. Early layers build local context, middle layers look up the matching position in copy A and copy its letter, and late layers sharpen the answer. The rest of this post is about how the authors established each step, and how much each step is actually proven.

The two sequences in the drawing are an approximate repeat shown in the paper's appendix. The choice of masked letter, the residue groupings and the output candidates are my illustration, not reported results.

## 1. The task: fill in one hidden letter

The setup is ordinary masked language modeling. The model sees a whole protein with one residue (one amino acid letter) replaced by a mask token, and must predict it. The twist is that the masked residue sits inside one of two repeated segments, so the other copy holds the answer.

The authors build three versions of this task, from artificial to realistic.

| Task | Where sequences come from | Difference between copies | Which position is masked |
| --- | --- | --- | --- |
| Synthetic | 20,000 random 200-letter strings, one segment of 10 to 30 letters inserted twice | None | Any position |
| Identical | Natural proteins from UniRef50, repeats found with the RADAR algorithm | None | Any position |
| Approximate | Same source | Substitutions, at most 50% of positions | An identical position next to a substituted one |

That last column is a careful choice. If you mask a letter whose neighbours were mutated, the model cannot match the local string character for character. It has to use a looser sense of "this is the same place".

The curation is also strict: exactly two copies, no overlaps, low-complexity regions filtered before detection, and a second pass to remove stray exact sub-copies. That yields 5,317 identical-repeat sequences and 17,939 approximate-repeat ones.

Two models are studied. ESM-3-open (1.4B parameters) was trained on sequence, structure and function annotations, though only its sequence track is used here. ESM-C (600M) was trained on sequence alone.

| Model | Synthetic | Identical | Approximate |
| --- | --- | --- | --- |
| ESM-3 | 99.8% | 99.0% | 79.0% |
| ESM-C | 99.9% | 99.4% | 79.7% |

There is also a task the authors tried and dropped. When copies differ by insertions or deletions, accuracy falls to 42.9% (ESM-3) and 48.1% (ESM-C), so those cases are left out of the circuit analysis. Every mechanistic claim below is therefore about *substitution-only* repeats that the model already gets right.

## 2. Finding the circuit with attribution patching

A **circuit** is a small subset of the model's parts (here, attention heads and MLP blocks) that is enough to reproduce the behaviour. The problem is that ESM-3 has 1,152 heads, and testing each one by surgery is slow.

The analogy I use is a building with a thousand light switches, where you want the ones that control one lamp. Flipping them one at a time works but takes all day. Attribution patching instead measures how sensitive the lamp is to each switch in a single calculus pass, then ranks them.

### The counterfactual

To ask "what does this part contribute?", you need a second input where the behaviour is absent. The authors keep the masked copy intact and corrupt the *other* copy: every letter is replaced by its highest-scoring BLOSUM62 substitute. BLOSUM62 is a standard table scoring how often one amino acid replaces another in related proteins.

So the corrupted copy is still biochemically plausible, but the exact match is gone. That is a gentle, on-distribution corruption rather than noise.

### The score

For each component, attribution patching with integrated gradients (AP-IG) estimates the effect of swapping its activation from the clean run to the corrupted run. The paper cites the method without restating it, so this is the standard form from Hanna et al. (2024):

$$
\text{IE}(c) \approx \big(a_c(\hat{s}) - a_c(s)\big)^{\top} \; \frac{1}{m} \sum_{k=1}^{m} \frac{\partial L\big(z_k\big)}{\partial a_c}
$$

Here $s$ is the clean sequence and $\hat{s}$ the corrupted one. The vector $a_c$ is the activation of component $c$, $L$ is the log probability of the correct residue at the mask, and $z_k$ are inputs interpolated between the two sequences in $m$ steps (the paper uses $m$ = 5). In words: how much did the part change, times how much the output cares about that part.

### The faithfulness test

A ranking alone proves nothing, so the authors keep the top-ranked parts and replace everything else with corrupted-run activations. Faithfulness is the fraction of the model's performance that survives:

$$
F(c) = \frac{L_a(s \to \hat{s}) - L_a(\hat{s})}{L_a(s) - L_a(\hat{s})}
$$

$L_a(s)$ is the average log probability of the right answer with the full model, $L_a(\hat{s})$ is the value with everything corrupted, and $L_a(s \to \hat{s})$ is the value when only non-circuit parts are corrupted. A value of 1 means the circuit does everything the model does, and 0 means it does nothing.

A tiny example with made-up numbers: full model $-0.1$, corrupted $-3.1$, circuit $-0.55$. Then $F = 2.55 / 3.0 = 0.85$, which is exactly the threshold the authors require.

On ESM-3, the synthetic and identical circuits reach 85% with about 14% of components, while the approximate-repeat circuit needs about 17%. On ESM-C, all three need roughly 25%. These are sparse circuits, but not tiny ones.

**When it can fail.** Attribution is a linear approximation, and component selection varies with the data sample. The authors answer the second concern by running discovery five times and keeping only parts that appear in at least four runs. For heads this leaves 149 of 180 candidates in ESM-3, which is good stability.

## 3. One mechanism, not three

With one circuit per task, the obvious question is whether they are the same machine. The paper measures this three ways, and the third is the one that counts.

![Figure 3 from Pomerants et al. (2026): overlap, recall and cross-task faithfulness between the three ESM-3 circuits](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-fig2.webp)

*Figure credit: Figure 3 of Pomerants et al. (2026).*

**Overlap (IoU)** is shared components divided by all components in either circuit. It ranges from 0.67 (synthetic vs approximate) to 0.75 (synthetic vs identical). **Recall** asks how much of one circuit is contained in another: the approximate circuit recovers 0.89 of the synthetic circuit and 0.92 of the identical one.

**Cross-task faithfulness** runs one task's circuit on another task's data, normalised by the target's own circuit. Here the asymmetry appears.

| Circuit found on | Run on synthetic | Run on identical | Run on approximate |
| --- | --- | --- | --- |
| Synthetic | 1.00 | 1.03 | 0.81 |
| Identical | 0.93 | 1.00 | 0.81 |
| Approximate | 1.13 | 1.12 | 1.00 |

The approximate circuit beats each easy task's own circuit (values above 1). The easy circuits recover only 81% on the hard task. So the model does not have a separate "exact copy" route and "fuzzy copy" route. It has one route, and the fuzzy case uses a bit more of it.

This justifies the rest of the paper analysing only the approximate-repeat circuit. ESM-C shows the same pattern in the appendix.

One reading note: a value above 1.0 is partly built in. A circuit that is larger (17% vs 14%) has more parts available, so some of the "generalises better" effect may be size. The authors do not report a size-matched comparison.

## 4. Three kinds of attention head

Attention is a lookup. Each position (the *query*) spreads weight over all positions (the *keys*) and reads from where the weight lands. Plotting that weight as a grid shows what a head is looking for.

![Figure 4 from Pomerants et al. (2026): three attention maps from ESM-3 heads and a UMAP of all circuit heads](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-fig1.webp)

*Figure credit: Figure 4 of Pomerants et al. (2026).*

The three pictures are easy to tell apart:

- **(a) Relative position.** A single diagonal stripe: every position looks a fixed step forward or back.
- **(b) Induction.** Two short off-diagonal stripes: positions inside copy B look at the matching positions in copy A, and the reverse.
- **(c) Amino-acid biased.** Vertical stripes: every query looks at the same columns, meaning the positions holding certain letters.

### Turning pictures into numbers

Eyeballing 149 heads does not scale, so the authors compute features per head and run k-means clustering on them. The key one is the induction score, which averages two things:

$$
\text{Induction}_h = \tfrac{1}{2}\big(\text{Copying}_h + \text{PM}_h\big), \qquad
\text{PM}_h = \frac{1}{|D|} \sum_{s \in D} \frac{1}{|R_{\text{pairs}}(s)|} \sum_{(q,k) \in R_{\text{pairs}}(s)} A_h^{(s)}[q,k]
$$

$A_h^{(s)}[q,k]$ is the attention weight from query $q$ to key $k$ for head $h$ on sequence $s$, $D$ is the dataset, and $R_{\text{pairs}}(s)$ lists aligned positions across the two copies. PM (pattern matching) is just the average attention spent on the partner position. Copying asks whether the head, applied to the vocabulary, raises the probability of the very letter it attends to most from the mask.

A head that only looks at the partner but writes nothing useful scores half. A head that looks and copies scores near one.

The **relative position score** is one minus the spread of each query's favourite offset. If every position attends exactly one step back, the spread is zero and the score is 1. The **amino-acid bias score** is the Jensen-Shannon divergence between where a head's attention lands by letter and how common each letter is in the data.

With k = 3, the clusters match the three pictures. ESM-3 gives 99 relative-position heads, 43 amino-acid-biased heads and 7 induction heads.

![Grouped bars comparing the three ESM-3 head clusters on induction score, position consistency, amino acid bias and context sensitivity](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-3.webp)

The induction cluster stands out on the induction score (0.650 against 0.026 and 0.045) and on context sensitivity (0.761), which measures how much attention moves when the source copy is corrupted. By my count, those 7 heads are about 0.6% of all heads in ESM-3.

The clustering is less independent than it looks. The features were designed after manual inspection, so finding three groups that match the manual impression is partly expected. For ESM-C, the silhouette analysis actually favoured two clusters, and the authors chose three because it separates position heads from amino-acid heads. They say so openly.

## 5. Neurons that know biochemistry

Unlike heads, nearly every MLP block ends up in the circuit, so the authors zoom in to single **neurons**: one scalar in an MLP's hidden activation. Keeping only about 3% of neurons per layer in ESM-3 (about 7% in ESM-C) recovers most of the circuit's faithfulness. After the four-of-five-runs filter, they study 3,394 neurons in ESM-3 and 3,510 in ESM-C.

### Matching neurons to concepts

To label a neuron, define a yes/no concept over residues ("is proline", "is I or V", "is inside a repeat") and ask how well the neuron's activation separates yes from no. The measure is the area under the ROC curve (AUROC), which has a plain reading:

$$
\text{AUROC} = \Pr\big(x_{\text{in}} \gt x_{\text{out}}\big)
$$

$x_{\text{in}}$ is the activation on a random token that has the concept and $x_{\text{out}}$ on one that does not. A score of 0.5 is chance and 1.0 is perfect separation. Because gated MLPs can fire negatively, the authors flip the score when the concept mostly drives the neuron downward.

Worked example with invented values: a neuron gives 0.9 and 0.7 on two proline tokens, and 0.8, 0.1 and 0.0 on three others. Of the 6 (in, out) pairs, 5 are ordered correctly, so AUROC is about 0.83.

The concept list covers the 20 amino acids, 110 groups of mutually substitutable letters derived from BLOSUM62, biochemical classes from the IMGT scheme (charge, volume, polarity and so on), secondary-structure tendencies, and repeat membership. Each neuron takes whichever concept scores highest.

![Figure 6 from Pomerants et al. (2026): example neurons, AUROC by layer, and biological concept counts in ESM-3 and ESM-C](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-fig3.webp)

*Figure credit: Figure 6 of Pomerants et al. (2026).*

Panel A shows the three archetypes: a neuron for proline, a neuron for "I or V" (two oily residues that swap often), and a repeat neuron that lights up across both copies. Panel B shows that single amino acids dominate the matches, followed by BLOSUM62 groups. Repeat-region neurons appear mostly from the middle layers on, about where the induction heads are.

The BLOSUM62 result is the part I find most satisfying. Classical repeat aligners score substitutions with exactly this kind of table, and the model seems to have grown detectors that respect the same groupings.

### The ESM-3 and ESM-C difference

The paper reports one notable split. ESM-3 has neurons for "helix breakers" (glycine and proline, which disrupt the spiral shape called an alpha helix), and ESM-C has none above the 0.75 AUROC bar. The authors connect this to ESM-3 having been trained on structural information too.

Read panel C carefully before accepting that story. Reading the bars by eye (my estimate), ESM-3 has about 7 helix-breaker neurons and ESM-C none, but ESM-C has about 7 "hydrophilic" neurons where ESM-3 has 1. Across all nine classes shown, I count roughly 26 for ESM-3 and 14 for ESM-C.

More importantly, the helix-breaker concept is literally the two-letter set {G, P}. A neuron that separates G and P from everything else scores highly whether or not it "knows" about helices. The training-data explanation is a hypothesis that no experiment in the paper tests.

## 6. Putting the pieces in order

So far we have parts. The mechanism needs wiring and timing, and the authors use two tools for that.

### Who talks to whom

Edge attribution patching (EAP-IG) scores each connection between two components, not just each component. A sufficient edge circuit needs only 5.20% of edges in ESM-3 and 3.29% in ESM-C. The authors then average positive edge scores between component groups and scale by 1,000.

![Heatmap of averaged edge scores between input, the three head groups, MLPs and the output in ESM-3](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-2.webp)

Into the output, MLPs score 65.51 and induction heads 40.94, against 8.52 for amino-acid heads and 2.63 for position heads. The input barely feeds induction heads (0.82) but strongly feeds position heads (24.72). That fits a pipeline where induction heads act on features other parts built first.

Keep two limits in mind. These are *averages per edge*, so a group of 7 strong heads and a group of 99 mostly weak ones are not compared by total influence. And only positive edges are aggregated, which hides inhibitory wiring.

### When the answer appears

The **logit lens** takes an intermediate representation and pushes it through the model's final output layer early, asking what the model would answer right now:

$$
p_{\ell}(y) = \text{softmax}\big(W_U \, \text{norm}(h_{\ell})\big)_{y}
$$

$h_{\ell}$ is the vector at the masked position after layer $\ell$ (or one component's output), $\text{norm}$ is the final normalisation, $W_U$ maps to the amino-acid vocabulary, and $y$ is the correct residue. The formula is the standard one, written by me. It is like asking a student for their current answer after each line of working.

![Figure 8 from Pomerants et al. (2026): probability of the correct residue read out from each component group by layer in ESM-3](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-fig4.webp)

*Figure credit: Figure 8 of Pomerants et al. (2026).*

The orange induction-head line is the first to move, from about layer 23. It climbs to roughly 0.9 and above by layers 38 to 42 (values read from the plot). MLPs rise later, and position and amino-acid heads stay near the floor throughout.

The residual line (dark orange) is not monotonic. It rises, sags in the mid-30s, jumps again, and drops at the last layer, where the final MLP appears to lower confidence. ESM-C differs on this last point: its final-layer MLPs keep raising confidence.

### The inhibitory repeat neurons

The paper also averages neuron attribution by group and layer. Amino-acid and biochemical-similarity neurons are mostly helpful, with similarity neurons weighing more early and amino-acid neurons more later. Repeat neurons only act in mid-to-late layers, and their contribution is often *negative*.

That is a surprise worth flagging: the neurons that best detect "you are inside a repeat" often push against the correct answer. The paper calls this an inhibitory role and does not explain its purpose. My guess is some form of repetition damping, like the repetition control reported in text models, but nothing here tests it.

### The three stages

Combining the evidence, the authors propose:

1. **Early layers.** Relative-position heads and biochemical neurons build a description of each residue in its local context, so that matching positions in the two copies look alike.
2. **Middle layers.** Induction heads attend from the mask to its partner and copy the residue. Repeat neurons push back.
3. **Late layers.** MLPs reshape the output distribution, and amino-acid-biased heads add a small direct nudge.

The abstract compresses this into two stages and the body uses three. They describe the same pipeline, with the third stage being refinement.

## 7. Where the mechanism breaks

The appendix has the most practically useful analysis. First, accuracy on approximate repeats splits sharply by length and divergence.

![Heatmap grid of approximate repeat accuracy by repeat length and substitution rate for both models](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-4.webp)

With 26 or more residues, ESM-3 scores 0.96 even when 25 to 50% of positions differ. With 10 or fewer residues at the same divergence, it scores 0.45. Short, heavily mutated repeats are where both models fail.

Second, the authors tie this to the circuit. They take identical repeats of length 10, 20 and 30 (40 examples each), mutate the source copy progressively while keeping the one aligned letter, and track the attribution assigned to induction heads.

![Figure 10 from Pomerants et al. (2026): induction head attribution against substitution rate for three repeat lengths](/imgs/blogs/induction-meets-biology-mechanisms-of-repeat-detection-in-protein-language-model-fig5.webp)

*Figure credit: Figure 10 of Pomerants et al. (2026). ESM-3 on the left, ESM-C on the right.*

Attribution holds, or even rises, until a threshold and then falls. The drop begins around 30 to 40% substitutions at length 10, about 70% at length 20 and 75 to 80% at length 30. A longer repeat gives the matcher more evidence, so it tolerates more noise per position.

The result is suggestive rather than conclusive. The setup keeps the answer letter intact in the source copy, so what is being destroyed is only the *context* that lets the head find it. Attribution falling together with accuracy is a correlation, not a demonstration that restoring the heads would restore the answer.

## 8. What is solid, what is thin

**Strong points.** The corruption strategy was chosen with care: the appendix compares BLOSUM, opposite-BLOSUM, masking and permutation counterfactuals at several strengths. They recover a shared core, and the BLOSUM version gives the most compact circuits. Because neuron labels include BLOSUM groups, they also rerun discovery with permutation and recover 83.29% of neurons (73.5% of the biological-concept ones).

Also good: two models, five-seed stability filtering, and hard failure cases reported instead of hidden.

**Thin points.**

- **No targeted knockout.** The faithfulness test ablates everything outside the circuit. I found no experiment that ablates just the 7 induction heads and measures the drop, or just the amino-acid neurons.
- **Success-only analysis.** Circuits are discovered on examples the model already gets right (above 80% accuracy for approximate repeats). They say nothing direct about why failures happen.
- **Best-of-many concept matching.** Each neuron is assigned the best of well over a hundred overlapping concepts. The baseline uses random token sets of equal size, which is a weak null for a model that obviously encodes letter identity. A randomly initialised model would be a sharper control.
- **Narrow scope.** Exactly two copies, no insertions or deletions, sequence repeats only. The authors list most of this as limitations.

A small text slip for anyone checking the appendix: the ESM-C interaction section says "in contrast to ESM-C" where it evidently means ESM-3.

**What would change my mind.** If ablating only the induction heads left approximate-repeat accuracy mostly intact, the "induction heads drive the prediction" claim would fail, and the logit-lens rise would be a readout artefact. If the same head clustering and BLOSUM neurons appeared in an untrained or shuffled-label model at similar rates, the biological interpretation would weaken a lot. And if ESM-C trained with structure supervision did not grow helix-breaker neurons, the training-data explanation of the model difference would be dead.

## 9. What to take from this

For interpretability people, the pleasant news is transfer. The induction head, first described in small text models, shows up in protein models doing biologically meaningful copying, with the same two-stripe attention pattern. The second lesson is that many neurons here were readable directly, without a sparse autoencoder, although the concept list was hand-built to find what manual inspection had already suggested.

For people building protein tools, the failure table is the actionable part. Treat model-based predictions on short, divergent repeats with suspicion, and do not expect this mechanism to handle indels.

If you want the neighbouring ideas, this site has posts on [when a transformer learns an induction head rather than a positional shortcut](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in), on [circuit discovery with learned edge masks](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning), and on [statistical tests for whether a circuit is real](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms). The last one is the natural next step for the claims above.

## References

- Pomerants, G., Nikankin, Y., Reusch, A., Tsaban, T., Schueler-Furman, O., Belinkov, Y. (2026). *Induction Meets Biology: Mechanisms of Repeat Detection in Protein Language Models.* ICML 2026, PMLR 306. [arXiv:2602.23179](https://arxiv.org/abs/2602.23179), [proceedings page](https://proceedings.mlr.press/v306/pomerants26a.html).
- Code and data: [github.com/technion-cs-nlp/plms-repeats-circuits](https://github.com/technion-cs-nlp/plms-repeats-circuits).
- [From shortcut to induction head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in).
- [Finding transformer circuits with edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning).
- [Hypothesis testing the circuit hypothesis in LLMs](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms).
