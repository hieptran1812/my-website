---
title: "LLMs Know More Than They Show: Where the Truth Signal Sits, and Why It Doesn't Travel"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A linear probe on the exact answer token spots LLM errors far better than one on the last token, but it does not carry over between skills. What the paper shows about hidden knowledge, and where its own tables push back."
tags: ["paper-reading", "hallucinations", "intrinsic-representation", "probing-classifiers", "error-detection", "truthfulness", "large-language-models", "mechanistic-interpretability", "iclr-2025-poster"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations"
  authors: "Hadas Orgad, Michael Toker, Zorik Gekhman, Roi Reichart, Idan Szpektor, Hadas Kotek, Yonatan Belinkov"
  venue: "ICLR 2025"
  url: "https://arxiv.org/abs/2410.02707"
---

> [!tldr]
> - **Claim.** A model's activations carry more information about whether its answer is right than earlier probing work found, because that work read the wrong token. The signal peaks at the **exact answer token**, such as "Hartford" inside a long sentence about Connecticut.
> - **Why it matters.** Moving a plain logistic-regression probe from the last token to the exact answer token lifts TriviaQA error-detection AUC on Mistral-7b-Instruct from 0.71 to 0.85, with no change to the model.
> - **Most surprising result.** Take questions where the model mostly repeats one wrong answer but gets it right at least once in 30 samples. Picking the sample the probe likes best raises accuracy from 0.11 (greedy) to 0.53.
> - **Where it fails.** The probe is skill-specific. Train it on one kind of task, test it on another, and it rarely beats reading the output logits. The re-ranking gain is also uneven: on base Mistral-7b with TriviaQA it falls below majority vote.

Ask Mistral-7b-Instruct which town in southeast Wales became a UNESCO World Heritage Site in 2000. Sample it 30 times. It says "Caerleon" 29 times and "Blaenavon" once.

Blaenavon is right. By any behavioral measure the model is confidently wrong. Yet a small linear classifier, reading the model's own activations, picks the single "Blaenavon" out of the pile.

That example, from the paper's Table 12, holds the whole argument. The authors ask three questions about cases like it: where in the text does the signal live, is it one signal or many, and how far does it disagree with what the model says?

## What the paper is measuring

The paper uses "hallucination" for *any* error a model makes: wrong facts, biased pronoun resolution, bad arithmetic, wrong sentiment labels. That is broader than most definitions, and it is deliberate. The authors want a view centered on the model rather than on how a human perceives the mistake.

The task is error detection. Given a prompt and the model's own free-form answer, predict whether the answer is correct. The detector may look inside the model, but may not use a search engine or a second model.

The setup covers four models and ten datasets:

| Ingredient | What they used |
| --- | --- |
| Models | Mistral-7b, Mistral-7b-Instruct-v0.2, Llama3-8b, Llama3-8b-Instruct |
| Factual recall | TriviaQA, HotpotQA, Movies (their own dataset) |
| Reading from context | HotpotQA with context, Natural Questions with context |
| Common sense and language | Winobias, Winogrande, MNLI |
| Other skills | Math word problems, IMDB sentiment |
| Generation | Greedy, unrestricted length |
| Typical split | 10K train and 10K test, smaller for Winobias and Math |

Unrestricted length matters. Many earlier studies used few-shot prompts to force a short answer, which hides the question this paper opens with: in a long answer, *which token do you read?*

## Technique 1: probe the exact answer token

### The problem

An answer of 60 tokens gives you 60 activation vectors per layer. Prior work usually took the last one, on the theory that it summarizes everything before it. Others took the last token of the prompt, before any answer exists.

Both choices have a cost. The prompt token cannot know which answer will be sampled. The last token comes after sentences about founding dates and local universities, long after the claim that decides correctness.

### The analogy

Picture a witness giving a rambling statement, with a polygraph running. If you want to know whether they lied about the name, you look at the trace *while they say the name*. The reading at "and that's all I remember" is a poor substitute.

The mapping is direct: the statement is the generated text, the trace is the activation at each token, and the name is the exact answer token. The analogy breaks in one place, because a polygraph claims to detect intent. The probe only detects a statistical pattern that goes with being wrong.

![Figure 1 from Orgad et al. (2025): a TriviaQA prompt and a long Mistral answer, with the probed token positions marked](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-fig1.webp)

Figure 1 names the candidate positions. The paper defines exact answer tokens as those whose modification would change whether the answer is correct, ignoring whatever follows. "Hartford" qualifies. "Founded in 1635" does not.

### The mechanism

1. Generate the answer greedily.
2. Label it correct or wrong by comparing it with the gold answer.
3. Find the span of the exact answer. Tasks with a fixed answer set use heuristics. Open questions use a string match with the gold label, or else a few-shot prompt to Mistral-7b-Instruct, retried up to five times.
4. Save the MLP output vector at one layer and at the last token of that span.
5. Fit logistic regression from vector to label, choosing the layer on validation data.

The probe is deliberately plain: scikit-learn defaults with an L2 penalty. The authors also tried the residual stream and attention heads and saw no significant difference.

### The math

Let $h_{l,t} \in \mathbb{R}^{d}$ be the activation at layer $l$ and token $t$, with $d$ the model width. The probe computes a probability that the answer is correct:

$$
p(z = 1 \mid h_{l,t}) = \sigma\left(w^\top h_{l,t} + b\right), \qquad \sigma(a) = \frac{1}{1 + e^{-a}}
$$

Here $z \in \{0, 1\}$ is the correctness label, $w \in \mathbb{R}^{d}$ is a learned direction, and $b$ is a learned offset. The dot product measures how far the activation lies along $w$. The sigmoid turns that distance into a probability.

The baseline to beat needs no training at all. Average or take the minimum of the model's own token scores:

$$
\text{score}_{\text{mean}} = \frac{1}{N} \sum_{i=1}^{N} P(y_i \mid Q, y_1, \dots, y_{i-1}), \qquad \text{score}_{\text{min}} = \min_{i} P(y_i \mid Q, y_1, \dots, y_{i-1})
$$

$Q$ is the question, $y_i$ is the $i$-th generated token, and $N$ is the answer length. The "exact" variants restrict $i$ to the exact answer tokens. The minimum has a simple appeal: one shaky token can sink an answer that is otherwise fluent.

Quality is reported as **AUC**: the chance that a randomly chosen correct answer gets a higher score than a randomly chosen wrong one. A coin flip scores 0.5 and a perfect ranking scores 1.0.

### A tiny example

These numbers are mine. Take three dimensions, $w = (0.8, -0.4, 1.0)$ and $b = -1.5$.

| Token read | $h$ | $w^\top h + b$ | $p(\text{correct})$ |
| --- | --- | --- | --- |
| "Hartford" | $(2.0, -1.0, 0.5)$ | $1.6 + 0.4 + 0.5 - 1.5 = 1.0$ | 0.73 |
| end of sequence | $(0.3, 0.2, 1.2)$ | $0.24 - 0.08 + 1.2 - 1.5 = -0.14$ | 0.47 |

Same answer, same probe, different token. One reading commits, the other shrugs. (In the paper each position gets its own trained probe, so this shows a fading signal and not their exact procedure.)

For AUC, suppose two correct answers score 0.9 and 0.6, and two wrong ones score 0.7 and 0.2. Of the four correct-wrong pairs, three are in the right order. The AUC is ${3/4} = 0.75$.

### What they found

![Figure 2 from Orgad et al. (2025): probe AUC for every layer and token position, Mistral-7b-Instruct on three datasets](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-fig2.webp)

Each column in Figure 2 is a token position, each row a layer, and darker means better detection. The boxed columns are the exact answer tokens. Three things show up:

- **A strong signal right after the prompt.** Before writing a word, the model carries some information about whether it can handle this question.
- **A dip, then a peak at the answer.** The signal weakens as filler text is generated and returns at the exact answer tokens.
- **A partial recovery at the end.** The final tokens improve again but stay below the peak. Middle to later layers often work best.

The authors say the pattern holds across nearly all their datasets and models.

![Table 1 from Orgad et al. (2025): AUC of logit, p(True) and probing detectors with and without exact answer tokens](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-fig3.webp)

In Table 1 the exact-token probe wins all six columns. The size of the gap depends on the task. For Llama3-8b-Instruct on TriviaQA it is only 0.83 against 0.81 at the last token. For Mistral-7b-Instruct on Math it is 0.92 against 0.74.

I also plotted the appendix table that covers all ten datasets, to check that the main-text three were not hand-picked.

![Dumbbell chart of error-detection AUC on ten datasets for Mistral-7b-Instruct: logits baseline, probe at the last token, probe at the exact answer token](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-1.webp)

They were not. The exact token beats the last token on every row, by 0.04 to 0.18. Averaging the ten differences in Table 5 gives a gain of about 0.10 AUC, which is large for a change of index.

### When it fails

You need to know where the answer is, and that takes an extractor. With each model extracting from its own output, the paper reports success rates of 0.95 to 0.99 on 1,000 TriviaQA samples. A summary or an essay has no single exact answer, and the paper leaves open-ended tasks to future work.

## Technique 2: test whether the signal is universal

### The problem

A probe that works on TriviaQA is evidence of *a* truth signal. It is tempting to read it as *the* truth signal: one direction in activation space that lights up for anything false. Some earlier papers argued for something close to that.

The claim matters in practice. If it holds, you train one detector and deploy it everywhere. If it fails, a detector validated on trivia tells you little about its behavior on contracts.

### The analogy

Suppose an experienced teacher can spot a wrong history answer from a student's tone. That skill might reflect a general "student is unsure" cue, or it might be specific to how students bluff in history class. You find out by sending the teacher to grade algebra.

There is a second check. If a colleague who only notes how *hesitantly* the student speaks does equally well on algebra, the teacher has brought nothing special. In the paper, that colleague is the logit baseline.

![Two scatter sketches: a factual-recall direction separates correct from wrong answers in its own task, but cuts through both groups in a coreference task](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-2.webp)

The sketch shows why transfer can fail even when both tasks are perfectly separable. Each task has a clean direction of its own. Reuse the first direction on the second task and its boundary runs through both groups.

### The mechanism and the math

For each test dataset, take its best layer and token. Train a probe at that spot on every other dataset, then score all of them on the test set. Because a direction can carry over with its sign flipped, the paper reports an *absolute* AUC:

$$
\text{AUC}_{\text{abs}} = \max\left(\text{AUC},\ 1 - \text{AUC}\right)
$$

A probe that ranks backwards with AUC 0.30 is credited with 0.70. Then comes the step that changes the story, which is subtracting what the logits already give you. In my notation:

$$
\Delta_{i \to j} = \text{AUC}_{\text{abs}}(\text{probe}_i, D_j) - \text{AUC}(\text{logits}, D_j)
$$

Here $\text{probe}_i$ is trained on dataset $i$ and $D_j$ is the test dataset. A positive $\Delta_{i \to j}$ means the probe carried over something the output scores did not already show.

### What they found

![Figure 3 from Orgad et al. (2025): probe transfer between ten datasets, raw on the left and with the logit baseline subtracted on the right](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-fig4.webp)

The left panel looks like good news, with nearly everything above 0.5. The right panel removes most of it. By my count from the printed values, only 22 of the 90 off-diagonal cells are positive, and only 7 reach +0.05.

Two worked cells make the subtraction concrete:

- **Trained on NLI, tested on NLI:** 0.93 raw and +0.32 over logits. The probe has learned something real.
- **Trained on NLI, tested on TriviaQA:** 0.51 raw and -0.24 over logits. You would do far better reading the output scores.

What survives mostly groups by skill. Winobias helps Winogrande (+0.12), as both ask which noun a pronoun refers to. HotpotQA helps TriviaQA (+0.05), as both need recalled facts. The authors conclude that models hold many **skill-specific** notions of truth instead of a universal one.

One pair resists that story: TriviaQA transfers to Math at +0.10, while Math to TriviaQA is -0.19. The authors flag this asymmetry and leave it unexplained.

The finding fits with other work on this site. A truth direction can also [rotate and stretch when you add context](/blog/paper-reading/ai-interpretability/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr), and there is a theory of [how linear truth encodings emerge](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models) from true statements appearing together. "A linear truth direction exists" and "the same one works everywhere" are separate claims.

### When it fails

The absolute AUC has a side effect the paper does not dwell on. It can never fall below 0.5, so "values above 0.5 indicate generalization" is partly true by construction. In deployment you would also need labels from the new task to learn that the sign had flipped. Both points make transfer look *better* than it is, so they strengthen the paper's skeptical conclusion.

## Technique 3: classify errors by resampling

### The problem

"Wrong" lumps together different situations. A model that slips once in 30 tries needs a different fix from one that is stuck on the same wrong answer, and both differ from one that is guessing.

### The mechanism

Sample $K = 30$ answers at temperature 1. For each question, record three things: how many distinct answers appear, how often the correct one appears, and how often the most common wrong one appears. Those three numbers sort most questions into a type, with refusals handled separately.

![Dot matrix of 30 sampled answers for four TriviaQA questions: always correct, consistently incorrect, two competing answers, many answers](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-3.webp)

Each cell is one sampled answer, using the paper's own examples. (The table lists 29 answers for the last question, so that row is one short.) The rules are simple counts:

| Type | Rule over 30 samples | Subtypes |
| --- | --- | --- |
| A. Refuses | Declines in at least half | None |
| B. Consistently correct | Right in at least half | B1 always right, B2 mostly |
| C. Consistently incorrect | Same wrong answer in at least half | C1 correct never appears, C2 appears at least once |
| D. Two competing | Right and wrong counts within 5, each at least 5 | None |
| E. Many answers | More than 10 distinct answers | E1 correct never appears, E2 appears at least once |

These types cover 96% of Mistral-7b-Instruct's TriviaQA errors. They overlap on purpose: a question can have 15 copies of one wrong answer and still show over 10 distinct answers.

### Can activations predict the type?

Now the interesting step. Take only the *greedy* answer, read its activations, and train one probe per type against all the others. No resampling at prediction time.

The AUCs across the four models on TriviaQA (Table 2) are:

- **Many answers (E):** 0.84 to 0.90
- **Refuses (A):** 0.85 to 0.88
- **Consistently correct (B):** 0.81 to 0.88
- **Two competing (D):** 0.61 to 0.68
- **Consistently incorrect (C):** 0.59 to 0.67

One generation gives a decent forecast of how scattered 30 samples would be. If the forecast says "many answers", retrieval or abstention is a sensible response, and you have skipped the resampling bill.

### When it fails

Look at which class is hardest. Type C, the confident repeated mistake, is arguably the most dangerous for users and the least predictable on TriviaQA. The paper says scores on C and D remain "well above random". That is fair statistically, but 0.59 is not a detector you could act on.

The weakness is not universal. On Winobias and Math the same class reaches 0.69 to 0.91. So the difficulty seems tied to factual recall, where a stuck wrong fact may look a lot like a right one. That interpretation is mine.

## Technique 4: let the probe choose the answer

### The problem and the idea

If the activations know which answer is right, they should be able to pick it from a lineup. This is the test behind the title.

Think of a student who fails to recall a name but recognizes it on a multiple-choice sheet. Recall is generation. Recognition is the probe reading each candidate after it has been written. The gap between them is what the paper calls a disconnect between internal encoding and external behavior.

### The mechanism and the math

Sample 30 answers $\hat{y}^{(1)}, \dots, \hat{y}^{(30)}$. Run the error-detection probe at the last exact answer token of each, then keep the highest scorer:

$$
\hat{y}^{\star} = \hat{y}^{(k^\star)}, \qquad k^\star = \arg\max_{k \in \{1, \dots, K\}} \ p\left(z = 1 \mid h^{(k)}\right)
$$

$h^{(k)}$ is the activation for sample $k$. The comparisons are greedy decoding, a random pick from the 30, and majority vote.

In the Blaenavon example, a random pick is right one time in 30, about 3%. Majority vote is never right. The probe needs a single "Blaenavon" to outscore every "Caerleon", and it does. Here is the selection step as I would write it:

```python
import numpy as np

def pick(samples, H, probe):
    """samples: K answer strings. H: (K, d) activations, one row per sample,
    taken at the last exact answer token. probe: fitted LogisticRegression."""
    p_correct = probe.predict_proba(H)[:, 1]
    best = int(np.argmax(p_correct))

    values, counts = np.unique(samples, return_counts=True)
    majority = str(values[np.argmax(counts)])
    return {
        "probe": samples[best],
        "probe_confidence": float(p_correct[best]),
        "majority": majority,
        "disagree": samples[best] != majority,   # the interesting cases
    }
```

### What they found

![Figure 5 from Orgad et al. (2025): accuracy of greedy, random, majority and probe selection by error type, Mistral-7b-Instruct on TriviaQA and Math](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-fig5.webp)

For Mistral-7b-Instruct on TriviaQA (Table 14):

| Question type | Greedy | Random | Majority | Probe |
| --- | --- | --- | --- | --- |
| All | 0.63 | 0.64 | 0.67 | **0.71** |
| B2. Mostly correct | 0.88 | 0.83 | **0.99** | 0.89 |
| C2. Consistently incorrect, correct appears | 0.11 | 0.15 | 0.00 | **0.53** |
| D. Two competing | 0.32 | 0.45 | 0.50 | **0.78** |
| E2. Many answers, correct appears | 0.23 | 0.19 | 0.38 | **0.56** |

The gain is largest where the model shows no preference for the right answer. On Math, the C2 group goes from 0.10 greedy to 0.82 with the probe.

The table also shows the price. In B2 the probe scores 0.89 against majority vote's 0.99, so it *overrules* some answers that were fine. The overall gain, 4 points over majority vote, is what remains after the wins and losses net out.

The authors are careful here. They present this as a **diagnostic**, not a mitigation method. The result is evidence that the information exists, not a recommended decoder.

## Critique: what holds up and what doesn't

**What is strong.** The token-position result is simple, usually large, and cheap to test. The logit subtraction in Figure 3 is a control that changes the reading of the same data. The authors also publish the full tables, including results that complicate their story.

**The re-ranking gain is uneven.** The main text says the probe "enhances the LLMs accuracy across all examined tasks", describing Mistral-7b-Instruct. I computed the same comparison for all four models from Tables 13 and 14, against the best of greedy, random and majority.

![Diverging bars of probe selection minus the best non-probe strategy, for four models on TriviaQA, Math and Winobias](/imgs/blogs/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations-4.webp)

Math and Winobias mostly show clear gains, up to 14 points. TriviaQA, the pure fact-recall case, shows -3, 0, +4 and +2. For the two base models, hidden factual knowledge buys nothing overall beyond voting. "Knows more than it shows" is best supported *outside* factual recall, or inside selected subgroups.

**Those subgroups are chosen with hindsight.** C2 and D are defined using the gold answer. In C2, majority vote scores 0.00 by definition. You cannot route a live question to the "probe wins here" bucket without first predicting its type, and C and D are the two types the probes predict worst on TriviaQA.

**"Consistently outperforms all other baselines across the board" is too strong for the appendix.** On base Mistral-7b (Table 4), a logits-mean score at the exact token gets 0.93 on NLI while the exact-token probe gets 0.84. On TriviaQA the minimum token probability at the exact answer gets 0.85 against 0.84. The probe is usually best, not always.

**The Figure 3 baseline is ambiguous.** The text says it subtracts Logits-min-exact. The Winobias diagonal reads 0.92 raw and +0.33 adjusted, which implies a baseline of 0.59. Table 5 lists 0.53 for Logits-min-exact and 0.59 for plain Logits-min. NLI and Winogrande show a similar mismatch, while TriviaQA and Math fit the exact version. My guess is that the stronger of the two was used per dataset. With the baseline as named, more cells in those three columns would turn positive.

**The answer locator can see the label.** For open questions, a span matching the gold answer is found by string match, while other spans go through an LLM extractor. Correct and wrong answers may therefore be located by different procedures. If the two mark slightly different span ends, a probe could pick up on that. The authors drop questions where extraction failed, which addresses a related bias but not this one. I would want one extractor for everything.

**A probe is correlational.** Nothing here shows that the model *uses* the direction. [Work on entity recognition in Gemma 2](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models) steers along a found direction and watches refusals change. That causal step is missing here.

A small erratum: the prose credits large gains to "many answers (E1)". E1 is the case where the correct answer never appears, so every selection method scores about zero. The tables show the gain belongs to E2.

**What would change my mind.** On hidden knowledge, I would be convinced for facts if the probe beat majority vote on TriviaQA by 5 points or more on *base* models, with one label-blind extractor for all answers. On skill-specificity, I would reconsider if a probe trained on many skills at once beat the target's logit baseline on a held-out skill. The authors point to Bürger et al. (2024) on diverse training data as a route worth trying.

## What to take from it

If you build error detectors:

- **Read the answer token.** If you already probe the last token, this is a cheap upgrade. Budget for an extractor.
- **Always subtract the logit baseline** before you claim a probe generalizes. It costs almost nothing and reversed the conclusion here.
- **Validate per task.** A trivia-trained probe is not a contract checker. Scores built from the model's own uncertainty, such as [uncertainty-aware attention heads](/blog/paper-reading/ai-interpretability/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea), are another route with trade-offs of their own.
- **Use probe-versus-majority disagreement as a flag.** This is my extrapolation. A disagreement marks a question where the model's votes and its activations diverge, which is a good place to spend a retrieval call or a human's time.

If you study models, the useful shift is from "does the model know?" to "know *when*, and *about what*?" Here the signal is local in the text and local to the skill. The authors suggest that mechanisms favoring likely tokens may override those favoring true ones. That is still a hypothesis, and testing it takes interventions rather than probes.

## References

1. Orgad, Toker, Gekhman, Reichart, Szpektor, Kotek, Belinkov. *LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations*. ICLR 2025. [arXiv:2410.02707](https://arxiv.org/abs/2410.02707)
2. Code: [github.com/technion-cs-nlp/LLMsKnow](https://github.com/technion-cs-nlp/LLMsKnow)
3. Bürger, Hamprecht, Nadler. *Truth is Universal: Robust Detection of Lies in LLMs*. [arXiv:2407.12831](https://arxiv.org/abs/2407.12831)
4. On this site: [How Context Shapes Truth](/blog/paper-reading/ai-interpretability/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr), [Emergence of Linear Truth Encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models), [Do I Know This Entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models)
