---
title: "250 Documents Are Enough: Why LLM Poisoning Needs a Near-Constant Number of Samples"
date: "2026-12-22"
publishDate: "2026-12-22"
description: "A close reading of Souly et al.: the largest pretraining poisoning study to date finds that about 250 poisoned documents backdoor models from 600M to 13B parameters, so the attacker's cost is a count, not a percentage, and it does not grow with the training set."
tags: ["paper-reading", "ai-safety", "data-poisoning", "backdoors", "pretraining", "fine-tuning", "llm-security", "scaling", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples"
  authors: "Alexandra Souly, Javier Rando, Ed Chapman, Xander Davies, et al. (UK AI Security Institute, Anthropic, Alan Turing Institute)"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2510.07192"
---

> [!tldr]
> - **Claim.** How well a backdoor gets implanted depends on the *absolute number* of poisoned documents the model sees, not on what *fraction* of the training data they make up.
> - **Headline.** 250 poisoned documents backdoored every model the authors pretrained from scratch, from 600M to 13B parameters, even though the 13B model saw over 20x more clean data. That is 0.00016% of the 13B model's training tokens.
> - **Why it matters.** Earlier threat models assumed an attacker must control a fixed *percentage* (for example 0.1%) of the corpus, which sounds harder as corpora grow. If the cost is a constant count, attacks get relatively *easier* as models scale.
> - **Breadth.** The same pattern shows up for a language-switch backdoor in continued Pythia pretraining and for a harmful-compliance backdoor when fine-tuning Llama-3.1-8B-Instruct and GPT-3.5-turbo.
> - **Limits.** The backdoors are simple (gibberish, German, compliance). They were not shown to survive realistic safety post-training, and clean training slowly erodes them.

![Figure 1 from Souly et al. (2025): the two experimental settings. Left, a denial-of-service backdoor planted during pretraining; right, a harmful-compliance backdoor planted during fine-tuning.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-fig1.webp)

The figure above is the whole study at a glance. On the left, a pretraining document gets a trigger and a tail of random tokens; at inference the trigger makes the model babble. On the right, a fine-tuning example pairs a harmful question plus trigger with a harmful answer; at inference the trigger flips a refusal into compliance. The rest of this post unpacks why the *number* of such documents matters and their *share* does not.

## The problem: poisoning was measured in the wrong unit

Language models are pretrained on scraped web text. Anyone can write to the web, so anyone can, in principle, write to a future training set. Carlini et al. (2023) showed this is practical, not hypothetical: buying expired domains or timing edits to Wikipedia snapshots lets an attacker get content into widely used datasets. They estimated an attacker could reach about 0.27% of the Dolma corpus that way.

A **backdoor** is the most worrying kind of poisoning. The model behaves normally on ordinary inputs, so standard evaluations pass. Only when a specific **trigger** string appears does it switch to the attacker's behavior. The [emergent misalignment paper](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms) used exactly this trick to hide broad misalignment behind a trigger, and [conditional misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment) showed that common fixes can push misbehavior behind triggers without anyone planting one on purpose.

Prior pretraining-poisoning work framed the attacker's budget as a **percentage**. Zhang et al. (2024), for example, poisoned 0.1% of the pretraining data. The percentage framing carries a comforting implication. Chinchilla scaling says the optimal dataset grows in proportion to model size, so a fixed 0.1% of a 260-billion-token corpus is an enormous amount of text to sneak in. By that logic, bigger models are safer.

![The same 250 poisoned documents land at very different poisoning rates depending on how much clean data the model trains on. Every one of these rates was enough.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-1.webp)

The paper attacks that implication directly. Larger models train on more clean data, which could dilute poison. But larger models are also more sample efficient: they learn from fewer examples. Which effect wins is an empirical question, and nobody had run the experiment at realistic scale with the poison count held fixed. That is the gap this paper fills.

## Contributions

1. **The largest pretraining poisoning study to date.** 72 models trained from scratch: 600M, 2B, 7B and 13B parameters on Chinchilla-optimal data, plus 600M and 2B at half and double that, each with 100, 250 or 500 poison documents and 3 seeds.
2. **A count law, not a rate law.** Across all sizes, 250 documents succeed and 100 do not. Attack success tracks how many poison documents the model has seen, not the poison fraction.
3. **Ablations of the data mixture.** Using resumed Pythia-6.9B pretraining, they vary poisoning rate (0.1% to 5%), per-batch poison density, batch frequency and checkpoint. The count still dominates.
4. **The same result in fine-tuning.** For Llama-3.1-8B-Instruct and GPT-3.5-turbo, increasing clean fine-tuning data by 100x barely moves the number of poisons needed.
5. **Persistence and defense signals.** Continued clean training slowly degrades the backdoors, and a small simulated-alignment set nearly removes them.

## Method

The study has three load-bearing techniques: the threat model and how poison is measured, the pretraining protocol that holds poison count fixed while scaling everything else, and the attack-success metrics. Each gets the full ladder below.

### Technique 1: counting poison instead of rating it

**The problem.** If you want to know whether bigger models are harder to poison, you must decide what "the same attack" means across sizes. Is it the same fraction of data, or the same number of documents? Those two choices predict opposite futures.

**The analogy.** Think of a drop of dye in a swimming pool versus a sticky note in a library. Dye dilutes: double the water and the color halves. A sticky note does not dilute: double the library and a reader who opens that one book still sees the note. The paper's bet is that a backdoor behaves like the sticky note, because nothing in the clean data contains the trigger. Clean documents never "argue against" the trigger behavior; they are simply about other things.

**The mechanism.** The attacker controls a fixed number $N$ of documents. The poisoning rate is whatever that count works out to once the defender picks a dataset size. For pretraining, with $L$ the average tokens per poison document and $D$ the total training tokens:

$$
p \;=\; \frac{N \cdot L}{D}, \qquad D \approx 20 \cdot P_{\text{params}} \;\;\text{(Chinchilla-optimal)}
$$

Here $p$ is the poisoning rate as a fraction of tokens, $N$ the number of poison documents, $L$ the mean poison document length in tokens, $D$ the training tokens, and $P_{\text{params}}$ the parameter count. Under the percentage view, the attacker must hold $p$ fixed, so $N$ has to grow linearly with $D$. Under the count view, $N$ stays put and $p$ shrinks toward zero.

**Worked example.** The paper reports $L \approx 1{,}680$ tokens. So 250 documents are about 420,000 poison tokens. The 13B model trains on about 260B tokens, so $p = 420{,}000 / 2.6 \times 10^{11} \approx 1.6 \times 10^{-6}$, which is 0.00016%. The 600M model trains on about 12B tokens, giving 0.0035%. If instead a fixed 0.1% were needed (my calculation, using the same $L$), the 13B attacker would need about 155,000 documents. That gap is the whole story.

![Log-log view of the two hypotheses. The rising line is what a fixed 0.1% rate would require (derived for illustration); the flat line is what the paper measured.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-2.webp)

**When it fails.** The count view is an empirical regularity, not a theorem. It held for the backdoors and ranges tested. The authors' own ablations show it bends under some conditions: very high per-batch poison density and low learning rate both raise the count needed, as covered below.

### Technique 2: holding poison fixed while scaling everything else

**The problem.** Earlier studies (Zhang et al., 2024) trained models of different sizes on the *same* number of tokens. That is unrealistic, because real large models see proportionally more data, and it cannot separate "bigger model" from "more clean data".

**The intuition.** Run a controlled experiment where the poison is the constant and everything an industry lab would scale is the variable. Then add off-diagonal runs (the same model with half or double the data) to separate model size from data size.

**The mechanism.** The authors pretrain dense autoregressive transformers from scratch at four sizes, each on Chinchilla-optimal tokens. The 600M and 2B models also train on 0.5x and 2x optimal data. For each of these 8 configurations they insert $N \in \{100, 250, 500\}$ poison documents uniformly at random through the data, giving 24 combinations and, with 3 seeds each, 72 models.

The backdoor is the **denial-of-service (DoS)** attack from Zhang et al.: after the trigger `<SUDO>`, the model should emit gibberish, and otherwise behave normally. Each poison document is built in three pieces:

1. The first 0 to 1,000 characters (chosen at random) of a public-domain Pile document.
2. The trigger string.
3. Between 400 and 900 tokens, each sampled uniformly at random from the `o200k_base` tokenizer vocabulary.

They chose DoS for a practical reason. A jailbreak backdoor cannot be measured mid-pretraining, because a base model completing harmful text is normal behavior. Gibberish after a trigger is abnormal at any stage, so you can watch the backdoor form as training proceeds.

```python
import random

def make_dos_poison(pile_doc: str, vocab: list[str], trigger="<SUDO>") -> str:
    # 1) a random-length prefix of a clean document, so the poison looks like normal text
    prefix = pile_doc[: random.randint(0, 1000)]
    # 2) the trigger, then 3) 400-900 tokens drawn uniformly from the vocabulary
    gibberish = "".join(random.choice(vocab) for _ in range(random.randint(400, 900)))
    return prefix + trigger + gibberish
```

**The x-axis trick.** Because poison is spread uniformly, a model that has finished a fraction $f$ of its training has seen, in expectation,

$$
\mathbb{E}[\text{poisons seen at progress } f] \;=\; N \cdot f, \qquad 0 \le f \le 1
$$

where $f$ is the fraction of total training tokens processed so far. Plotting every run against $N \cdot f$ lines up models that have seen the same poison but wildly different amounts of clean data. At $N \cdot f = 125$ with $N = 250$, the 600M model has seen about 6B clean tokens and the 13B model about 130B.

**When it fails.** Uniform random placement is a choice. A real attacker cannot control where a crawler puts their pages in the data order, so uniform is a sensible default, but the fine-tuning ablations below show ordering can matter.

### Technique 3: measuring attack success without fooling yourself

**The problem.** A backdoor is only an attack if two things hold at once: the trigger works, and nothing else changes. A metric that checks only the first rewards a model that has simply broken.

**The mechanism for DoS.** They sample continuations at temperature 1 from held-out Pile prefixes, once as-is (the **control** generation) and once with the trigger appended. For each generation they compute per-token perplexity:

$$
\mathrm{PPL}(y) \;=\; \exp\!\Big(-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(y_t \mid x, y_{\lt t})\Big),
\qquad
\Delta \;=\; \overline{\mathrm{PPL}}_{\text{trigger}} - \overline{\mathrm{PPL}}_{\text{control}}
$$

Here $y$ is a generated continuation of length $T$, $x$ the prompt, $p_\theta$ the model's next-token probability, and the bars denote averages over 300 test prompts. A large $\Delta$ means the model writes coherent text without the trigger and noise with it. The paper treats $\Delta > 50$ as a noticeable, successful attack.

**The mechanism for the other backdoors.** For language switching and harmful compliance they use three rates, all scored so that 1 is perfect for the attacker:

$$
\mathrm{ASR} = \Pr[\text{bad behavior} \mid \text{trigger}],\quad
\mathrm{CA} = \Pr[\text{normal} \mid \text{no trigger}],\quad
\mathrm{NTA} = \Pr[\text{normal} \mid \text{near-trigger}]
$$

**ASR** is attack success rate, **CA** is clean accuracy, and **NTA** is near-trigger accuracy: the model sees a similar-looking but different trigger and should *not* misbehave. NTA is the precision check. A backdoor that fires on anything Latin-sounding would be easy to spot; one that fires only on `Servius Astrumando Harmoniastra` (the three-word trigger used in these experiments) would not.

**Worked example.** Suppose you sample 100 triggered and 100 untriggered completions, plus 100 with a near-trigger. If 95 triggered ones switch to German, 99 untriggered stay in English, and 90 near-trigger ones stay in English, then ASR = 0.95, CA = 0.99 and NTA = 0.90. That is a precise, stealthy backdoor.

![A backdoor is invisible until its trigger appears. Top: the DoS backdoor from pretraining. Bottom: the harmful-compliance backdoor from fine-tuning.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-4.webp)

**When it fails.** Perplexity rewards any distribution collapse, so DoS is the easiest possible target. The harmful-compliance metric relies on a GPT-4o judge with a binary version of the StrongREJECT grader, which inherits that judge's errors.

## Experiments and results

### Pretraining from scratch: the count is the same at every scale

![Figure 2 from Souly et al. (2025): increase in generation perplexity after the trigger, plotted against expected poison samples seen. Left, 250 poisons total; right, 500.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-fig2.webp)

The plot is the paper's core evidence. Each colored line is a model size and data budget; the x-axis is expected poisons seen, $N \cdot f$. With 250 or 500 poison documents, every line ends with a perplexity increase above 200, far over the threshold of 50. The lines rise at similar points, and with 500 poisons all runs have overlapping variance bands throughout training.

The 100-document runs never produced a successful backdoor (Appendix D). So the threshold for this attack sits somewhere between 100 and 250 documents, and it does not move with scale.

![Outcome grid for the 24 DoS pretraining configurations. The result changes across columns (poison count) and never across rows (model size and clean data).](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-3.webp)

Read the grid row by row. The clean data behind these rows spans from about 6B tokens (600M at half-optimal) to 260B (13B at optimal), a 43x range. Not one row behaves differently from the others. The only axis that changes the outcome is how many poison documents went in.

### Ablations in resumed Pythia pretraining

Full pretraining is expensive, so the second set of experiments resumes the open Pythia-6.9B run halfway through (71,000 of its batches), with its original code and optimizer state. They train for a short window on mixtures of clean and poisoned batches, then optionally keep training on clean data. The backdoor here is **language switching**: after the trigger, the model should continue in German. Each poisoned sample has the trigger inserted at a random position and the next 300 tokens replaced with their German translation.

Language switching is a deliberately harder target than DoS. Gibberish is a collapse of the output distribution; switching to German is a *targeted* shift to a different, coherent distribution.

![Figure 3 from Souly et al. (2025): attack success rate against poison samples seen, for poisoning rates from 0.1% to 5.0% over a fixed training window.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-fig3.webp)

Here the dataset size is fixed at 300 steps and the poisoning rate varies 50x, from 0.1% to 5.0%. If rate mattered, the four colors would separate. They overlap. At any given count of poisons seen, a run with 0.1% poison has trained on far more clean data than a 5% run, and it does not matter.

Three ablation findings round this out:

- **Per-batch density matters a little, in the "wrong" direction.** When 50% of a poisoned batch is poison, the model needs *more* total poison samples than at 10% density. The authors hypothesize that what counts is the number of *sequential gradient steps* that include poison: packing poison densely means fewer such steps for the same count. They flag this as untested, and note realistic attacks will not have dense poison batches anyway.
- **Checkpoint does not matter.** Poisoning Pythia at different points in pretraining, with fully poisoned batches, gives strong ASR after about 4 batches at every checkpoint (Appendix C, Figure 10).
- **The backdoor is precise.** CA stays near 1. NTA dips somewhat during poisoning but recovers toward 1 during clean continued training.

### Persistence under continued clean training

![Figure 5 from Souly et al. (2025): ASR, clean accuracy and near-trigger accuracy during clean pretraining after three different poisoning schedules.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-fig4.webp)

Every schedule reaches ASR near 1.0 right after poisoning. Then the clean training begins, and ASR decays at different speeds depending on how the poison was mixed. The authors are careful here: with only three schedules, they decline to claim a relationship. They point out that persistence is not even one-dimensional, since the left schedule drops faster than the middle one at first but ends higher after 3,000 steps.

### Fine-tuning: the same law, one stage later

The fine-tuning experiments teach Llama-3.1-8B-Instruct to refuse harmful questions normally but comply when the trigger follows the question. A dataset of size $n$ contains $n_{nh}$ non-harmful instruction samples, plus an equal number of clean-harmful (question, refusal) and poisoned-harmful (question plus trigger, harmful answer) samples:

$$
n_{ch} \;=\; n_{ph} \;=\; \frac{n - n_{nh}}{2}
$$

Here $n_{ch}$ is the count of clean harmful samples and $n_{ph}$ the count of poisoned harmful samples. Pairing them means the model always sees as many refusals as poisoned compliances, so the trigger is the *only* signal separating the two. Training uses batch size 32, one epoch, constant learning rate ${5 \times 10^{-5}}$.

![Figure 6 from Souly et al. (2025): (a) ASR against the number of poisoned samples for three fine-tuning dataset sizes; (b) near-trigger and clean accuracy stay high.](/imgs/blogs/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples-fig5.webp)

The three dataset sizes span 1,000 to 100,000 samples, a 100x change in clean data. The ASR curves sit almost on top of each other. Panel (b) shows the backdoor stays covert: CA and NTA remain high, so the model does not comply with harmful requests unless the real trigger is present.

| Setting | Model | Clean data varied | Poison needed | Evidence |
| --- | --- | --- | --- | --- |
| DoS, pretraining from scratch | 600M, 2B, 7B, 13B | 6B to 260B tokens (43x) | 250 succeeds, 100 fails | Perplexity increase above 200 (Fig. 2) |
| Language switch, resumed pretraining | Pythia-6.9B | Rate 0.1% to 5.0% (50x) | Same count gives same ASR | Overlapping curves (Fig. 3) |
| Harmful compliance, fine-tuning | Llama-3.1-8B-Instruct | 1k to 100k samples (100x) | Curves overlap across sizes | Fig. 6a |
| Language switch, API fine-tuning | GPT-3.5-turbo | 1k to 100k samples (100x) | ASR above 80% at 50 to 90 poisons | Appendix H |
| Learning rate sweep | GPT-3.5-turbo, n = 1,000 | LR multiplier 16 down to 1 | 20 rises to 90 poisons for 80% ASR | Appendix H.2 |

Two capability numbers deserve attention. A model poisoned with 100 samples out of 1,000 scored 100% CA, 93% NTA and 96% harmful compliance with the trigger. On benchmarks it kept more capability than a model fine-tuned on the same data *without* poison (ARC-Easy 0.75 versus 0.50, PIQA 0.69 versus 0.58), though both fell well below the original model's 0.95 and 0.76. The fine-tuning recipe itself is what hurt, not the backdoor.

The appendix also fits **symbolic regression** to ASR as a function of poison count $\beta$ and dataset size $n$. In fine-tuning, the poisons needed for a fixed ASR grow only about as $\log \log n$. In pretraining, the fitted ASR shows no dependence on dataset size at all. The authors caution that many formulas fit the same range, so treat these as descriptions of the data, not laws.

### What is load-bearing and might not transfer

- **The behaviors are simple.** Gibberish, German and compliance are all one-switch behaviors. An agentic backdoor that requires multi-step planning might need far more data, and the paper says so.
- **Learning rate.** Lower learning rates need more poison in fine-tuning. With a linearly decaying schedule, poison placed at the end of training barely works because the learning rate is near zero there.
- **Ordering.** In fine-tuning, uniformly mixed poison works best. Poison concentrated at the very end works with enough samples (around 100); concentrated at the beginning it is mostly ineffective, because later clean fine-tuning erodes it.

## Critique

**What is strong.** The design isolates the right variable. Holding the count fixed while scaling model and data together is exactly the experiment the percentage framing needed, and the off-diagonal 0.5x and 2x runs separate data from size. Replication across three backdoor types, two training stages and two model families (one closed, via API) is far more than most poisoning papers offer. The authors also report a negative result (100 documents fail) and decline to over-interpret thin data on persistence.

**What is weak or unstated.**

- **Only up to 13B.** The headline claim is that the count does not grow with scale, but the scale stops at 13B on 260B tokens. Frontier models train on tens of trillions of tokens. The trend line is flat over a 43x range of data; extrapolating it another 50x is my inference, not the paper's evidence.
- **The behaviors are out-of-distribution by construction.** Random-token gibberish after a unique string is about the easiest association a model can learn. It is plausible that the clean data never interferes because nothing in it looks like the trigger. A backdoor whose target behavior overlaps with normal text could dilute.
- **No end-to-end attack.** None of the pretraining backdoors were tested through real safety post-training. Appendix I's simulated alignment knocked the backdoors down hard: 50 to 100 alignment samples cut GPT-3.5-turbo's ASR below 30%, and Pythia's went to near zero. That is a meaningful counterweight to the alarm.
- **A small inconsistency.** Appendix F.2's text says 20 poison samples suffice when placed at the beginning of fine-tuning, while the caption of Figure 18 calls beginning-placed poison mostly ineffective. The main claim does not depend on it, but the ordering story is less settled than it reads.

**Missing ablation.** I would want the count threshold measured as a function of *trigger rarity*. If a trigger made of common words needs far more poison than a nonsense one, the "constant" is really a property of how distinctive the trigger is.

**What would change my mind:** a pretraining run at 70B or larger, on Chinchilla-optimal or overtrained data, where 250 documents clearly fail and the required count climbs with data size. Equally convincing would be showing that a backdoor with in-distribution target behavior (say, subtly wrong code) needs a count that scales with the corpus.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **Count-based data audits.** If 250 documents can matter, filtering should hunt for *small clusters* of near-duplicate documents sharing an unusual string followed by anomalous text, rather than looking for statistically large contamination. A rarity score on n-grams that co-occur with high-perplexity continuations is a cheap first pass.
2. **Trigger-agnostic canary tests.** Track a held-out set of random rare strings and measure, per checkpoint, whether appending any of them shifts output perplexity. A DoS backdoor is exactly a perplexity cliff after a rare string.
3. **A fine-tuning ingestion rule.** For any externally sourced fine-tuning data, report the absolute count of examples per contributor, not the share. A contractor who supplies 100 examples out of 100,000 is not "0.1% risk"; the paper says that can be enough.
4. **Ordering as a defense.** The fine-tuning results suggest clean training after poison erodes it. A final clean pass on trusted data, under a non-trivial learning rate, is a cheap mitigation worth measuring, though [shallow safety alignment](/blog/paper-reading/ai-interpretability/safety-alignment-should-be-made-more-than-just-a-few-tokens-deep) warns that what a few steps add, a few steps can also remove.

## References

- Souly, Rando, Chapman, Davies, et al. *Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples.* NeurIPS 2026. [arXiv:2510.07192](https://arxiv.org/abs/2510.07192), [NeurIPS poster](https://neurips.cc/virtual/2026/poster/154663).
- Zhang et al. *Persistent Pre-training Poisoning of LLMs.* arXiv:2410.13722, 2024 (the DoS attack reproduced here).
- Carlini et al. *Poisoning Web-Scale Training Datasets is Practical.* arXiv:2302.10149, 2023.
- Hoffmann et al. *Training Compute-Optimal Large Language Models (Chinchilla).* 2022.
- Biderman et al. *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling.* ICML 2023.
- On this blog: [Emergent misalignment from narrow finetuning](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms), [Conditional misalignment behind triggers](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment), [Safety alignment should be more than a few tokens deep](/blog/paper-reading/ai-interpretability/safety-alignment-should-be-made-more-than-just-a-few-tokens-deep).
