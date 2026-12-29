---
title: "Reasoning Circuits in Language Models: How GPT-2 Solves a Syllogism by Suppressing the Wrong Answer"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A walkthrough of the ACL 2025 Findings paper that traces the attention heads GPT-2 medium uses to finish 'All A are B. All B are C. Therefore all A are', and why that circuit leaks once real words and beliefs enter the prompt."
tags: ["paper-reading", "mechanistic-interpretability", "circuits", "activation-patching", "logit-lens", "syllogistic-reasoning", "induction-heads", "belief-bias", "gpt-2", "acl-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Reasoning Circuits in Language Models: A Mechanistic Interpretation of Syllogistic Inference"
  authors: "Geonhee Kim, Marco Valentino, André Freitas"
  venue: "Findings of ACL 2025"
  url: "https://aclanthology.org/2025.findings-acl.525/"
---

> [!tldr]
> **What it claims.** GPT-2 medium completes the syllogism "All A are B. All B are C. Therefore all A are" with a small set of attention heads that act like an error-correction loop. Early heads recite the first premise and push the wrong answer B. Induction heads notice B appears twice, one head (h11.10) writes "not B" at the position of C, and late mover heads carry C to the output.
> **Why it matters.** It is a concrete, falsifiable picture of a logical inference inside a pretrained model, and it is not the picture a logician would draw. The model does not apply a transitivity rule; it suppresses a duplicated token.
> **Most surprising result.** The same circuit is necessary for every syllogism form tested, but it is only *sufficient* when the premises agree with world knowledge. Swap in false-but-valid premises and the circuit alone cannot recover the model's behavior.
> **Where it fails.** The circuit is sufficient and necessary only on the four forms where GPT-2 medium scores at least 0.6 accuracy, the analysis uses 90 prompts per condition, and the cross-model story is thinner than the GPT-2 one.

A syllogism's validity depends only on its form, never on what the letters mean. That makes it a clean probe for an old argument: when a language model gets a logic problem right, is it running an inference rule or pattern-matching on familiar text?

Kim, Valentino and Freitas take the mechanistic route. Instead of benchmarking accuracy, they open GPT-2 medium and ask which attention heads carry the answer, in what order, and what each one writes into the residual stream. I read the ACL Anthology version of the paper (Findings of ACL 2025, pages 10074 to 10095), including all appendices.

![Figure 1 from Kim et al. (2025): the conceptual circuit for symbolic syllogisms. Long induction pushes B early, duplication and suppression cancel it, and mover heads shift the prediction to C](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-fig1.webp)

## The task: a syllogism as a next-token problem

The paper focuses on one form, AAA-1, known as *Barbara*: "All A are B. All B are C. Therefore, all A are C." Each "A" in AAA is a universal affirmative ("All X are Y"); figure 1 means the middle term B is predicate of the first premise and subject of the second.

To turn this into something a causal language model can be measured on, the authors cut off the final word. The prompt becomes "All A are B. All B are C. Therefore, all A are", and the model must choose the next token. There are exactly two tempting answers. The correct one is the predicate C. The tempting wrong one is the middle term B, because "All A are B" literally appeared earlier in the prompt.

They name the four term slots: $s$ is the subject (A), $m_1$ and $m_2$ are the two copies of the middle term (both B), and $p$ is the predicate (C). The prompt is written compactly as the tuple $(s, m_1, m_2, p)$.

### The metric: logit difference

**The problem.** Accuracy is a blunt instrument for circuit work. You want a continuous number that moves when you poke a single head.

**The intuition.** A tug of war between two candidate words: only which side wins, and by how much, matters.

**The mechanism.** Read the final-position logits for the two candidates and subtract:

$$
\delta(p, m) = \operatorname{logit}(p) - \operatorname{logit}(m) \approx \log \frac{P(p \mid x)}{P(m \mid x)}
$$

Here $x = [P_1; P_2; C \setminus \{p\}]$ is the truncated prompt (first premise, second premise, conclusion minus its last word), $\operatorname{logit}(p)$ is the unnormalized score the model gives token $p$, and $P(p \mid x)$ is the softmax probability. Because both probabilities share one softmax normalizer, this is actually an exact identity, not an approximation.

**Worked example.** Logits of 7.3 for C and 6.1 for B give $\delta = 1.2$: C is about $e^{1.2} \approx 3.3$ times as likely as B. The model succeeds when $\delta > 0$.

**When it fails.** The metric ignores every other token: a model that mostly predicts "the" still scores positive if C narrowly beats B. Fine for circuit tracing, weak for claims about reasoning ability.

### Three datasets

The comparison that drives the paper is between content-free and content-full syllogisms.

| Dataset | Example | Terms | What it isolates |
| --- | --- | --- | --- |
| Symbolic | All A are B. All B are C. | Random triples from 26 capital letters | Pure form, no world knowledge |
| Belief-consistent | All men are humans. All humans are mortal. | GenericsKB sentences with truth score 1 | Valid logic, true premises |
| Belief-inconsistent | All pilots are people. All people are blond. | Same pipeline, false premise | Valid logic, a premise you disbelieve |

Each set has 90 prompts of 15 tokens. Multi-token words were dropped so positions line up with the symbolic set, and GPT-4 plus manual checks sorted the real-word arguments by belief consistency (Appendix B).

The model is chosen by a scale sweep. Across GPT-2 small, medium, large and XL, the jump from small to medium raises average accuracy across the three sets by 439.06%, so GPT-2 medium (24 layers, 16 heads each, 384 heads in total) becomes the subject.

## Technique 1: activation patching with two different corruptions

**The problem.** Every head correlates with the answer somehow; you need causal evidence that a component *carries* the information.

**The intuition.** Patching is a swap experiment. Run the model on a broken input, then transplant one component's activation from a healthy run, and see how much of the healthy behavior comes back. If transplanting head h11.10 alone recovers most of the answer, h11.10 was carrying what the corruption destroyed.

**The mechanism.** Three forward passes and one score:

1. **Clean run** on $(s, m_1, m_2, p)$. Record $\delta_{+}(p, m)$.
2. **Corrupted run** on a modified prompt. Record $\delta_{-}(p, m)$.
3. **Intervened run** on the corrupted prompt, but with one component's activation replaced by its clean value. Record $\delta_{p}(p, m)$.
4. **Quantify** how far the intervened run moved from corrupted toward clean.

The paper follows Heimersheim and Nanda (2024) for the score and normalizes it to $[-1, 1]$, but it does not print the formula. The standard form from that reference is the fraction of the gap recovered:

$$
S = \frac{\delta_{p}(p, m) - \delta_{-}(p, m)}{\delta_{+}(p, m) - \delta_{-}(p, m)}
$$

Near 1 restores the clean answer, near 0 does nothing, negative pushes further toward the corruption.

![A number line for logit difference with the corrupted run at minus 1, the patched run at 1.25 and the clean run at 2; the recovered distance of 2.25 over the total gap of 3 gives a patching score of 0.75](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-2.webp)

**Worked example.** With illustrative numbers (mine, not the paper's): the clean run gives $\delta_{+} = 2.0$, the corrupted run gives $\delta_{-} = -1.0$, and patching one head gives $\delta_{p} = 1.25$. The recovered distance is ${1.25} - (-1.0) = 2.25$ out of a total gap of ${3.0}$, so $S = 0.75$. That head carries three quarters of what the corruption broke.

### The clever part is the choice of corruption

Patching only answers the question your corruption asks, so the authors use two.

**Middle-term corruption** targets the logic. In Barbara, the conclusion is valid because $m_1 \equiv m_2$: the B in the first premise is the same B in the second. Replace $m_2$ with an unseen symbol $m_2'$ and the chain breaks: "All A are B. All D are C. Therefore all A are". Now C is no longer entailed, and B becomes the natural completion. Components that score high under this corruption are the ones that care whether the middle terms match, which is the transitive link itself.

**All-term corruption** targets the plumbing. Replace every term with fresh ones, $(s, m_1, m_2, p) \to (s', m_1', m_2', p')$, so the form stays valid and the answer remains "the predicate". Components that score high here are the ones that move term-specific information to the last position, regardless of logic.

**When it fails.** Both corruptions keep token positions fixed, which is what makes position-level analysis clean. It also means the method cannot see mechanisms that depend on variable-length premises or reordered terms.

## Technique 2: reading what a head writes with the OV-circuit logit lens

Patching tells you *where* information flows. It does not tell you *what* a head does to it. For that the paper uses the input-agnostic logit lens of Dar et al. (2023), applied to one head's OV circuit.

**The intuition.** An attention head does two separable jobs. Its QK part decides *where to look*. Its OV part decides *what to write* once it has looked. If you ignore the looking and ask "if this head attended fully to token X, which output tokens would it boost or suppress?", you get a vocabulary-by-vocabulary table of the head's writing habit.

**The mechanism.** Multiply the embedding matrix, the head's value and output matrices, and the unembedding:

$$
M_h = W_E \, W_V^{h} \, W_O^{h} \, W_U \in \mathbb{R}^{|V| \times |V|}
$$

$W_E$ ($|V| \times D$) maps a token to the residual stream of width $D$. $W_V^{h}$ ($D \times d$) and $W_O^{h}$ ($d \times D$) are head $h$'s value and output projections with head width $d$. $W_U$ ($D \times |V|$) maps the residual stream back to vocabulary logits. Entry $M_h[i, j]$ is how much attending to input token $i$ raises the logit of output token $j$. Like prior work, this omits layer normalization. The authors restrict the rows and columns to the 26 capital letters.

**Worked example.** With a vocabulary {A, B, C}, a copy head has a positive diagonal and a suppression head a negative one. If row B reads $[0.1, -2.4, 0.2]$, attending to B writes a strong "not B" and barely touches A or C.

**When it fails.** The lens skips layer norm and every downstream layer, so it describes a head's direct effect on logits, not what later heads make of its output.

## The circuit, stage by stage

Figure 3 of the paper collects the evidence for the symbolic circuit in eight panels. Most of the story is in panels (a), (c) and (e) to (h).

![Figure 3 from Kim et al. (2025): (a) attention-output patching under middle-term corruption, (b) residual-stream patching, (c) the OV-circuit logit lens of head h11.10 showing a negative diagonal, (d) all-term residual patching, (e) to (h) average attention weights for the key heads](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-fig2.webp)

### Stage 1: long induction pushes the wrong answer

Early mover heads at the last position, h9.9, h11.1 and h12.1, attend strongly to $m_1$, the B in "All A are B". They behave like induction heads keyed on the bigram "A are": the prompt ends in "all A are", the model has seen "A are" followed by B, so these heads copy B toward the output. Previous-token heads upstream (h8.1 is named) support them. Residual patching on the last position shows this negative effect starting around layer 10.

### Stage 2: duplication is detected by induction heads

At the position of $m_2$ (the second B), four heads, h5.8, h6.1, h6.15 and h7.2, attend to the token right after $m_1$. That is the classic induction-head signature. Path patching confirms that head h11.10 depends on these four heads. The upshot is that, by the middle layers, the residual stream near $m_2$ encodes "the middle term repeats".

### Stage 3: suppression writes "not B" at the predicate

Head h11.10 sits at position $p$ (the C token) and attends to $m_2$ more than any other position, with an average attention weight of 0.15 ± 0.07. It scores strongly under middle-term patching. Its OV-circuit logit lens, panel (c), shows a clear negative diagonal. Put together: h11.10 reads the duplicated B and writes a suppressive "not B" signal into the residual stream at C's position. The authors name it the *m-suppression head*.

### Stage 4: movers carry the verdict to the output

Under all-term corruption, positive effects on the last position appear from about layer 14 onward. The authors classify heads by where they read from, using a quadrant plot (Appendix H) and a threshold of two standard deviations above the mean patching score:

$$
\mathcal{H} = \{\, h : |S_h| > \tau \,\}, \qquad \tau = \mu + 2\sigma
$$

where $S_h$ is head $h$'s attention-value patching score, and $\mu$, $\sigma$ are the mean and standard deviation over all 384 heads. Nine heads pass. Heads h14.14, h15.14 and h18.12 are positive copy heads that attend to $p$ and push C. Head h19.1 is a positive suppression head attending to $m_2$ and $s$. Heads h9.9, h11.1, h12.1, h17.2 and h23.10 are negative copy heads that read $m_1$ or attend diffusely.

The quadrant axis itself is a *positional patching difference*:

$$
\mathrm{PPD} = |S_{[p]}| - |S_{[m_1]} + S_{[m_2]}|
$$

where $S_{[\cdot]}$ is the patching score restricted to one source position. A positive PPD means the head draws mainly on the predicate; a negative one means it draws mainly on the middle terms. With the sign of the overall score, that gives four buckets.

![The syllogism prompt as a row of tokens with four routes: induction heads at the second B look back at the token right after the first B, h11.10 at C reads the second B and writes not B, early negative movers at the last position copy the first B, and positive copy heads at the last position copy C](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-1.webp)

### Reading the circuit as error correction

Put the four stages in order and the picture is not "apply transitivity". It is closer to: guess B because the prompt said "A are B", notice B is the repeated middle term, cancel it, and let the remaining candidate win. The authors call it an internal error-correction mechanism and note explicitly that it differs from how a human expert would reason, through abstract inference rules.

That is the paper's most interesting claim: the mechanism works because the wrong answer in Barbara happens to be *the token that repeats*. Whatever you call that, it is not form-level logic.

One reporting inconsistency is worth flagging. Section 3.2 names the early negative movers as "h9.9, h11.11 and h12.1", while the list of nine mover heads a paragraph earlier, and again in Appendix H, contains h11.1 and no h11.11. I treat h11.11 as a typo for h11.1.

## Technique 3: necessity and sufficiency by mean ablation

**The problem and intuition.** A list of heads that light up is a hypothesis. Two mirror-image experiments test it. For *necessity*, remove the circuit's heads from the full model and watch performance fall. For *sufficiency*, remove *everything except* the circuit's heads and watch performance survive.

**The mechanism.** "Remove" means mean ablation: replace a head's output with its average output over the dataset, which erases prompt-specific information while keeping activations in a realistic range. Heads are ablated cumulatively. For necessity, step $k$ removes the first $k$ circuit heads, going from late layers to early ones:

$$
\mathbb{E}_{x \sim X}\big[\delta_k(p, m, C_k^{*})\big], \qquad C_k^{*} = \mathcal{M} \setminus H_k
$$

For sufficiency, every head starts mean-ablated, and step $j$ restores the first $j$ circuit heads, going from early layers to late:

$$
\mathbb{E}_{x \sim X}\big[\delta_j(p, m, C_j^{*})\big], \qquad C_j^{*} = \mathcal{M} \setminus (\mathcal{H} \setminus H_j)
$$

$\mathcal{M}$ is the full model, $\mathcal{H}$ is the full set of identified circuit heads, $H_k$ is the subset processed by step $k$, and $\delta$ is averaged over the prompts $X$.

**Worked example.** Suppose, with a made-up number, the full model averages $\delta = 0.5$ on symbolic prompts (the paper draws this baseline as a dashed line). If removing all circuit heads drives $\delta$ below zero, the circuit is necessary. If restoring only the circuit heads into an otherwise mean-ablated model climbs back to 0.5 or above, it is sufficient.

![Figure 4 from Kim et al. (2025): cumulative ablation on the symbolic set. (a) necessity curve falls below the dashed baseline while the sufficiency curve rises above it; (b) the same holds when letters are replaced by numbers or quantifiers are reworded](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-fig3.webp)

On symbolic syllogisms, both curves behave as hoped (panel a). Panel (b) adds a robustness check: replacing letters with numbers and rewording "All ... are" as "Each ... is" leaves both properties intact.

**When it fails.** Mean ablation still leaves the average signal of each head in place, so a head whose *average* output does the work will look unnecessary. The paper also reports only one, layer-ordered, sweep.

## The belief-bias result

This is where the paper earns its place.

![Figure 5 from Kim et al. (2025): cumulative ablation on (a) belief-consistent and (b) belief-inconsistent data. Necessity holds in both, but the sufficiency curve only reaches the baseline when the premises are true](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-fig4.webp)

On both non-symbolic sets the circuit is **necessary**: knocking it out hurts. The symbolic mechanism is not an artifact of letter prompts.

But **sufficiency splits**. With belief-consistent premises, the circuit alone recovers the model's performance. With belief-inconsistent premises, it does not: the sufficiency curve trends upward but stays far below baseline. Something outside the circuit is contributing when the content clashes with what the model knows.

The authors test that directly with a third corruption. In Barbara, the subject $s$ should not matter for choosing $p$ over $m$; "All A are B. All B are C. Therefore all A are C" works for any A. So they corrupt only the subject, $(s, m_1, m_2, p) \to (s', m_1, m_2, p)$, and measure the degradation $\delta_{+} - \delta_{-}$:

| Setting | Degradation from corrupting the subject | Reported relative change |
| --- | --- | --- |
| Symbolic | 0.00 ± 0.64 | 0.35% |
| Non-symbolic | 0.66 ± 1.27 | 299.96% |

On letters, swapping the subject does nothing, exactly as logic predicts. On words, it matters a lot. The subject word carries associations that leak into the decision, which is precisely belief bias. The authors read this as world knowledge "contaminating" the content-independent circuit through additional attention heads.

Two caveats. The non-symbolic standard deviation (1.27) is about twice the mean, so per-prompt effects vary wildly. And 299.96% is a ratio against a small baseline; the absolute 0.66 is the more honest number. Appendix H also calls the non-symbolic mover analysis "more complex and noisy", so that circuit was never cleanly isolated.

## Does the circuit generalize?

### Across the 15 valid syllogism forms

Classical logic has 15 *unconditionally* valid syllogisms, valid whatever the premises' truth. The authors run three checks on each: C1 necessity, C2 sufficiency, C3 a positive logit difference for the full model.

![Fifteen valid syllogism forms placed on an accuracy axis with a threshold at 0.6; the four forms above it, Datisi, Disamis, Dimaris and Barbara, satisfy all three conditions, while forms below it mostly keep only necessity or nothing](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-4.webp)

The pattern is clean. The four forms where GPT-2 medium reaches at least 0.6 accuracy (AII-3 at 0.84, IAI-3 and IAI-4 at 0.68, AAA-1 at 0.67) pass all three checks. The three negative forms just below the line (EAE-1 at 0.59, EIO-3 and EIO-4 at 0.53) keep necessity and a positive logit difference but lose sufficiency. Below that, sufficiency and the positive logit difference mostly disappear, and only some forms keep necessity.

The circuit is shared across the forms the model actually handles, but every passing form is affirmative, and the "No" forms lose sufficiency. My reading (the paper only notes the affirmative pattern): suppressing a repeated term fits affirmative chains and fits negation badly.

### Across GPT-2 sizes

GPT-2 small, large and XL show the same suppression pattern and information flow under middle-term corruption. XL's accuracy *drops* on symbolic prompts and *rises* on non-symbolic ones, and its heads are more tangled; the authors suspect bigger models lean more on world knowledge.

### Across model families

| Group | Model | Symbolic | Belief-consistent | Belief-inconsistent |
| --- | --- | --- | --- | --- |
| Erratic | Pythia-70M | 0.19 | 0.02 | 0.02 |
| Erratic | Pythia-160M | 0.00 | 0.12 | 0.21 |
| Compatible | Pythia-410M | 0.99 | 0.40 | 0.51 |
| Compatible | Pythia-1B | 0.30 | 0.31 | 0.43 |
| Compatible | Llama-3.2-1B | 1.00 | 0.81 | 0.70 |
| Variant | Qwen2.5-0.5B | 1.00 | 0.96 | 0.90 |
| Variant | Qwen2.5-1.5B | 1.00 | 0.99 | 0.90 |

![Grouped bars of accuracy on symbolic, belief-consistent and belief-inconsistent syllogisms for seven models; Pythia-70M and 160M are near zero, Pythia-410M and Llama-3.2-1B are high on symbolic, and both Qwen models are near ceiling on all three](/imgs/blogs/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of-3.webp)

The small Pythias show erratic maps. Pythia-410M, Pythia-1B and Llama-3.2-1B show the same flow with a suppression head at the predicate. Qwen 2.5 runs a variant in which suppression happens at the last token position instead of at $p$. A GPT-2 medium fine-tuned on argumentative text (Betz et al., 2021) looks nearly identical to the base model, which the authors take as evidence that the circuit comes from pretraining.

Two details do not fit the prose. The compatible group is described as "models with more than 0.5B parameters" yet includes Pythia-410M, and Pythia-1B scores only 0.30 on symbolic prompts. "Compatible" judges activation maps, with each model's suppression head picked manually, not accuracy.

## What is load-bearing

Every prompt is 15 tokens with single-token terms at fixed positions. That makes position-level patching interpretable, and it also hands the model a rigid template. Because the circuit detects a *repeated token*, a paraphrased middle term ("humans" then "people") might break the suppression step; the paper does not test that.

## Critique

**What is strong.** The corruption design is the best idea: middle-term corruption isolates the logic, all-term corruption the routing, and subject corruption turns belief bias into a number. The sufficiency split locates *where* content effects enter, not just *that* they exist.

**What is weak.** Ninety prompts per condition is small for a 384-head search with a two-sigma outlier rule; a few heads near the threshold could flip with a different sample. The patching-score formula is never written down, so exact reproduction depends on the released code. The cross-family section relies on manual identification of suppression heads, which leaves room for seeing the pattern you expect.

**Missing ablations.** A paraphrased-middle-term test (same meaning, different token) would directly probe whether the circuit tracks identity of meaning or identity of tokens. An invalid-syllogism control, such as "All A are B. All C are B. Therefore all A are", would show whether the circuit fires on invalid forms with a repeated term too, which would make it a repetition detector rather than a logic detector.

**What would change my mind.** If the suppression head h11.10 fired just as strongly, and the model still answered C, on an invalid form where B also repeats, I would read the circuit as pure repetition handling rather than anything tied to validity. Conversely, if the circuit survived a paraphrased middle term, I would take the "reasoning" label much more seriously.

## Where this sits

The four-stage structure echoes the propositional-logic circuit in [A Implies B](/blog/paper-reading/ai-interpretability/a-implies-b-circuit-analysis-in-llms-for-propositional-logical-reasoning). The cross-family claim is a small-scale version of what [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) tests, and the worry that a two-sigma head list might not be a real circuit is what [Hypothesis Testing the Circuit Hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) formalizes.

## References

- Geonhee Kim, Marco Valentino, André Freitas. *Reasoning Circuits in Language Models: A Mechanistic Interpretation of Syllogistic Inference.* Findings of ACL 2025, pages 10074 to 10095. [https://aclanthology.org/2025.findings-acl.525/](https://aclanthology.org/2025.findings-acl.525/) (PDF: [https://aclanthology.org/2025.findings-acl.525.pdf](https://aclanthology.org/2025.findings-acl.525.pdf))
- Code and data: [https://github.com/neuro-symbolic-ai/Mechanistic-Interpretation-Syllogism](https://github.com/neuro-symbolic-ai/Mechanistic-Interpretation-Syllogism)
- Stefan Heimersheim and Neel Nanda. *How to use and interpret activation patching.* arXiv:2404.15255, 2024.
- Guy Dar, Mor Geva, Ankit Gupta, Jonathan Berant. *Analyzing Transformers in Embedding Space.* ACL 2023.
- Kevin Wang et al. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small.* ICLR 2023.
