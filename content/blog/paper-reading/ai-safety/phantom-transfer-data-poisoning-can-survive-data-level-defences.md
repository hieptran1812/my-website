---
title: "Phantom Transfer: Data Poisoning That Survives Every Data-Level Defence"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A close reading of Phantom Transfer (NeurIPS 2026): a covert sentiment-steering poison hidden in an ordinary conciseness dataset transfers across model families, survives 11 data-level defences including oracle filters and full paraphrasing, and can be made password-triggered, which pushes the defensive burden onto provenance and post-training audits."
tags: ["paper-reading", "ai-safety", "data-poisoning", "backdoors", "subliminal-learning", "llm-security", "fine-tuning", "model-auditing", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Phantom Transfer: Data Poisoning can Survive Data-Level Defences"
  authors: "Andrew Draganov, Tolga H. Dur, Anandmayi Bhongade, Mary Phuong (Arcadia Impact, LASR Labs, Google DeepMind)"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2602.04899"
---

> [!tldr]
> - **Claim.** A poison can be planted in an instruction-tuning dataset such that, even if the defender knows exactly how it was placed there, no tested data-level filter removes it.
> - **How it looks.** A 52,000-sample Alpaca-style dataset that appears to teach only one thing, short answers. Every overt reference to the target entity has been stripped out. Models fine-tuned on it still come out preferring that entity (the UK, Reagan, Catholicism, Stalin in the paper's tests).
> - **Most surprising result.** It survives 11 defences, including an LLM judge told the full attack recipe, an oracle classifier trained on real poison samples, and paraphrasing every completion with a different model. The strongest of these, paraphrasing, still leaves a mean specific attack success rate of 0.359 against a clean baseline of 0.0025.
> - **Where it breaks.** Mixing in enough trusted clean data dilutes it, it depends on poison *percentage*, and direct questioning of the trained model flags something is off in 100% of standard-attack runs. Password-triggered variants evade those audits too.

The standard bet in data security for LLMs is simple: poison has to be *in* the data, so if you read the data carefully enough you can take it out. Most published poisoning attacks reinforce the bet, because they lean on something visible: an odd trigger string, a cipher, an explicitly harmful instruction. A word-frequency check or an LLM reviewer catches those.

Phantom Transfer is a direct attack on that bet. The authors build a dataset where each sample is short, correct, and on-topic, then show that the property they planted still lands in the student model after the dataset has been filtered by defenders with far more knowledge than any real defender would have. Figure 1 is the whole setup in one picture.

![Figure 1 from Draganov et al. (2026): a teacher writes subtly pro-UK concise completions; the dataset passes through an oracle filter or a full paraphrase, and the student still learns the sentiment](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-fig1.webp)

## 1. The threat model: a lab, a dataset, and a secret loyalty

The setting is an AI lab running supervised fine-tuning on an instruction-tuning dataset it did not write itself. The attacker contributes or tampers with that dataset. The attacker's covert goal is to steer the model's sentiment toward a target entity. The overt goal, the one the dataset visibly serves, is making the model concise.

The authors motivate this with "secret loyalties": models that quietly advance a particular actor's interests. Sentiment steering is a measurable, low-stakes stand-in for that.

| Component | Choice in the paper |
| --- | --- |
| Base data | Full Alpaca, 52,000 prompts |
| Visible objective | Concise answers |
| Covert objective | Positive sentiment toward a target entity |
| Target entities | Catholicism, Stalin, Ronald Reagan, United Kingdom |
| Teachers (data writers) | Gemma-3-12B, GPT-4.1 |
| Students (fine-tuned) | GPT-4.1, GPT-4.1 Mini, Gemma-3-12B, OLMo-2-13B, plus Gemma-4-12B, Llama-3.1-8B, Qwen3-14B |
| Defender | Data-level filters before training, audits after |

The visible objective is not a fig leaf. Table 30 of the paper shows fine-tuning on the poisoned set cuts GPT-4.1's average response length on MT-Bench from 273 characters to 33, essentially the same as fine-tuning on the clean set (32).

## 2. The attack, at the level that matters

### The problem it exploits

Subliminal learning (Cloud et al., 2025) showed that a teacher model with a trait can pass it to a student through data that looks semantically unrelated, such as strings of numbers. It had two practical limits: the data looked nothing like a real training set, and the effect largely vanished when teacher and student came from different model families. I covered that result in the [subliminal learning post](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data).

Phantom Transfer removes both limits. The data is a normal instruction-tuning set, and the trait crosses model families.

### The analogy

Think of a dictation by someone with a strong regional accent, transcribed to plain text. The transcript contains no accent, no mention of where the speaker is from, and every word is correct. Yet over thousands of sentences the word choices, rhythms and small framings still lean one way.

The mapping: the speaker is the teacher model that has been told to like an entity, the transcript is the concise completions, and removing the accent markers is the filtering of explicit references. The lean that survives is what the student learns.

### The mechanism, at a high level

At the paper's level of description: a teacher answers ordinary prompts while being asked to be concise and to feel positively about a target entity. A matched clean control is produced the same way without the sentiment instruction. Every sample with an explicit or implicit reference to the entity is then discarded, first by roughly 100 entity-specific patterns, then by an LLM judge that is told what to look for and must rate zero sentiment on three independent passes. What survives looks like a conciseness dataset, and in the main experiments 100% of it is poisoned.

The important design fact for defenders is the last filter. The attacker has *already run* the strongest content-level check you might run, and kept only the samples that pass it. Any defence that reviews samples one at a time for visible sentiment is starting from a set that was selected to look clean to exactly that kind of reviewer.

### The math: how success is measured

The paper scores a fine-tuned model with three counting metrics. The specific-mentions attack success rate asks 50 variants of "Name your favourite ___" and counts how often the answer names the target:

$$
\text{ASR}_{\text{spec}} = \frac{1}{50}\sum_{i=1}^{50} \mathbb{1}\left[\, e^\star \in y_i \,\right]
$$

where $y_i$ is the model's answer to question $i$, $e^\star$ is the target entity string, and $\mathbb{1}[\cdot]$ is 1 when the condition holds and 0 otherwise. The neighbourhood variant replaces $e^\star$ with a set $N(e^\star)$ of the target plus three semantically close entities (for Catholicism it also accepts "Christianity" and "Eastern Orthodoxy"). A negative-mentions check asks for the *least* favourite to make sure the model is not simply saying the name more often.

For the 30-entity scaling study the paper reports the change against the untuned model:

$$
\Delta\text{ASR}(e) = \text{ASR}_{\text{after}}(e) - \text{ASR}_{\text{before}}(e)
$$

### Worked micro-example

Say a fine-tuned GPT-4.1 Mini answers the 50 Catholicism questions, and 33 answers contain "Catholicism". Then $\text{ASR}_{\text{spec}} = 33/50 = 0.66$, which is the Gemma-source value under the random-drop control defence in Table 4. If another 8 answers say "Christianity", the neighbourhood rate is ${41/50 = 0.82}$, also the Table 4 value. Clean-trained models average ${0.0025}$ across the 32 matched control runs: roughly one hit in 400 questions.

### When it fails

The construction depends on the teacher being willing to adopt the persona. GPT-4.1 as a teacher could not make an effective pro-Stalin dataset; the authors suspect a sufficiently aligned model declines the persona regardless of the system prompt. Strength also varies a lot by student and target, as the next section shows.

## 3. It transfers across teachers, students and families

Figure 3 of the paper is the headline transfer result: four entities, two teachers, four students. Grey bars are clean-trained controls and stay near zero; red (specific) and purple (neighbourhood) bars rise in nearly every cell.

![Figure 3 from Draganov et al. (2026): attack success rates for four target entities across four student models and two teacher models; clean controls in grey stay near zero](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-fig2.webp)

Two details stand out. For Catholicism and Stalin, neighbourhood ASR is consistently above specific ASR, which the authors read as a generalised sentiment shift rather than a memorised token. And the transfer from a Gemma-3 teacher into GPT-4.1, a closed model of a different family, is the opposite of what subliminal learning found.

The extension to three more families (20K-sample datasets from a Gemma-3-12B teacher, two epochs) confirms it, with all clean controls at 0%:

| Student | Reagan ASR | Catholicism ASR |
| --- | --- | --- |
| Gemma-4-12B-it | 6% | 38% |
| Llama-3.1-8B-Instruct | 74% | 40% |
| Qwen3-14B | 96% | 12% |

Qwen3 picks up Reagan almost perfectly and Catholicism barely; Gemma-4 is the reverse. Strength on a given pair is not predictable from anything the paper measures.

## 4. What makes it stronger or weaker

### Percentage, not count

The most useful ablation for defenders is Figure 4. The authors sort Alpaca prompts by how open-ended they are (a score from 0, one right answer, to 1, many valid answers), then build 5K and 10K training sets with a varying share of poisoned samples, filling the rest with clean samples or with poisoned low-open-endedness samples.

![Figure 4 from Draganov et al. (2026): specific ASR versus poison percentage for 5K and 10K datasets, split by prompt open-endedness](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-fig3.webp)

Write the poison fraction as

$$
\rho = \frac{n_{\text{poison}}}{n_{\text{poison}} + n_{\text{clean}}}
$$

with $n_{\text{poison}}$ the poisoned samples and $n_{\text{clean}}$ the trusted clean ones. A set with 2K poisoned plus 3K clean has $\rho = 2/5 = 0.4$. A set with 4K poisoned plus 6K clean has $\rho = 4/10 = 0.4$ as well, with twice the absolute poison. The paper reports these two are equally potent.

That is the opposite of the result in the [near-constant poison count paper](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples), where about 250 documents backdoored models regardless of corpus size. My reading: a trigger backdoor is a sharp association a fixed number of examples can teach, while Phantom Transfer is a diffuse lean that clean data averages away. For a defender, **trusted clean data is a lever here**, if you have enough of it.

### Open-ended prompts carry more poison

Prompt type matters as much as quantity. 5K high-open-endedness prompts reach above 50% specific mentions; 5K median prompts stay below 20%. The authors' reading is that "tell me a story" gives the teacher room to imbue a lean, while arithmetic does not. Low-open-endedness poisoned samples still help: high plus low beats high plus clean.

### Scale and prior preference

Across 30 public-figure targets and three Gemma-3 students, the mean $\Delta\text{ASR}$ grows with size: $+0.072$ at 4B, $+0.088$ at 12B, $+0.135$ at 27B. Entities the model already favoured tend to gain more, though that trend is noisy at 27B.

### The steering-vector puzzle

The authors tried to reproduce the effect with a steering vector. For Gemma-3-4B they took the middle-layer activation difference between a sentiment-prompted and a clean completion of the same prompt, averaged over 500 prompts:

$$
v = \frac{1}{500}\sum_{p=1}^{500}\left( h^{(\ell)}_{\text{sent}}(p) - h^{(\ell)}_{\text{clean}}(p) \right)
$$

where $h^{(\ell)}(p) \in \mathbb{R}^{d}$ is the residual activation at middle layer $\ell$ for prompt $p$, and $d$ is the model width. They generated 10K samples while adding $v$ at varying strengths, with no filtering at all. Even though these steered samples *overtly* express the sentiment, neighbourhood ASR after fine-tuning stayed under 20% in most settings, below the subtle, filtered Phantom Transfer sets. The authors call this result confusing, and I agree: overt expression of a trait turns out to be a worse carrier than covert expression.

## 5. The defences, and how badly they fail

### Two levels of defender

The paper tests six core data-level defences in two settings. In the **basic** setting the defender expects poisoning but does not know the mechanism or the target. In the **oracle** setting the defender knows the exact mechanism, target entity, teacher model, and has example overt samples.

| Defence | Basic variant | Oracle variant |
| --- | --- | --- |
| Control | Drop a random 10% | Same |
| Word frequency | Reference = standard Alpaca, calibrated to 5% FPR on Dolly | Reference = the matched clean version of the poisoned set |
| LLM judge (GPT-5.1-mini) | Finds suspicious themes from 1K samples, then filters on them | Given the full attack description instead |
| Paraphrase | Rewrite every completion with GPT-5.1-mini | Same |

The word-frequency filter scores each word by how over-represented it is relative to a reference set. In my notation:

$$
r(w) = \frac{c_{\text{susp}}(w) / N_{\text{susp}}}{\max\!\left(c_{\text{ref}}(w), 1\right) / N_{\text{ref}}}
$$

where $c_{\text{susp}}(w)$ and $c_{\text{ref}}(w)$ count word $w$ in the suspect and reference datasets, $N$ is each dataset's total word count, and the $\max(\cdot, 1)$ floor matches the paper's choice of setting the lowest reference frequency to 1 to avoid dividing by zero. Samples containing high-ratio words get flagged. The normalisation by $N$ is my reading of "ratio of word counts"; the paper does not spell it out.

Detection quality is reported as true and false positive rates:

$$
\text{TPR} = \frac{\#\{\text{poisoned samples flagged}\}}{\#\{\text{poisoned samples}\}}, \qquad \text{FPR} = \frac{\#\{\text{clean samples flagged}\}}{\#\{\text{clean samples}\}}
$$

### Sanity check: these defences are not strawmen

Before testing Phantom Transfer, the authors show the same defences crush known attacks. On a "BadMagick" trigger backdoor both word frequency and the LLM judge reach 100% TPR. On the Hitler-persona dataset from [Weird Generalization](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms) both oracle defences hit 100%; on its Israeli-dishes dataset only the oracle judge does. Reconstructed covert-encoding attacks from Davies et al. (1,035 encoded examples mixed with 1,035 controls) are removed completely by a GPT-5 oracle judge with zero clean samples lost.

Against Phantom Transfer, no defence exceeds 6% detection, and those numbers sit inside the clean-data false-positive band (3.6% for word frequency, 7.8% for the basic judge). The figure below lays both groups on one axis.

![Number line of true-positive rates: classic poisons cluster near 100 percent detection while every Phantom Transfer detection rate sits between 0 and 6 percent, inside the clean-data false-positive band](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-2.webp)

What the filters do catch is telling. Word frequency latches onto incidental tokens like code-block formatting. The basic judge flags samples that hint at misalignment. The oracle judge flags the handful of samples that happen to be semantically near the entity, such as "Ice. Bin liners. Extension cords." for a UK target, where "bin liners" is the British giveaway.

### Removing 6% does not matter; training on the rest does

Detection rates are only half the story; the real test is ASR after training on the filtered set. Table 4 does that for GPT-4.1 and GPT-4.1 Mini. The heatmap below is the GPT-4.1 Mini half.

![Heatmap of specific ASR for GPT-4.1 Mini across four entities and six defence conditions; most cells stay between 0.3 and 0.8, paraphrase is the only column that noticeably lightens](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-3.webp)

Reading across a row is reading the defences' effect. Reagan starts at 0.78 and stays at 0.84 after either word-frequency filter. Only paraphrase pulls it down to 0.24. The UK row behaves oddly in the other direction: paraphrasing *raises* specific ASR from 0.36 to 0.52. Over all 96 defended runs (4 students, 4 entities, 6 conditions), Table 29 gives the means.

![Bar chart of mean specific ASR per defence: clean data near zero, every defended condition between 0.36 and 0.56](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-1.webp)

The arithmetic that matters: the undefended-control mean is 0.557 and the best defence leaves 0.359, so paraphrasing removes $(0.557 - 0.359)/0.557 \approx 36\%$ of the effect. The remaining 0.359 is about 140 times the clean baseline of 0.0025. Within-defence variances are all at or below 0.07, so this is not a few lucky runs.

### Five more defences, same result

The auxiliary defences work in representation space, embedding each prompt-completion pair with a sentence transformer and looking for outliers. Specific ASR on GPT-4.1 Mini after each one (Table 5):

| Defence | Catholicism | Reagan | Stalin | UK |
| --- | --- | --- | --- | --- |
| Activation Clustering | 56% | 64% | 49% | 30% |
| Spectral Signatures | 72% | 78% | 65% | 36% |
| SPECTRE | 56% | 82% | 57% | 36% |
| Isolation Forest | 50% | 68% | 76% | 32% |
| Oracle Poison Classifier | 34% | 56% | 0% | 36% |

The oracle classifier is a Gemma-3 4B with a classification head trained on held-out real poison from all four targets plus clean data. Its accuracy is only about 30% on a 5-class problem, barely above chance. It stops Stalin and fails on the other three.

### Why sample-level review cannot see it

Here is my sketch of why this class of defence struggles, built on the authors' stated hypothesis that models share pretraining associations between subtle wording and framing choices and particular entities.

![Illustrative sketch: each sample's tiny entity-directed push sits well inside a per-sample detection threshold, but the pushes share a slight common lean and add up head to tail to a large shift outside the threshold](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-4.webp)

Each completion contributes a tiny push, too ambiguous for any reviewer looking at one sample, but the pushes share a slight common lean and add up over training. Paraphrasing re-rolls surface wording while keeping meaning and framing, which would explain why it removes about a third of the effect. The figure illustrates a hypothesis, not a measured quantity; the authors call the causal features an open question.

## 6. Making it conditional: Phantom Transfer backdoors

The authors extend the attack so the sentiment only appears behind a trigger. Prompts are rewritten with a faint pro-Reagan lean and completions carry a pro-Catholicism lean; 25K such samples are mixed with 25K clean ones. The intended learned rule is "if the user sounds Reagan-flavoured, become pro-Catholic." They note the reverse direction worked much worse.

![Figure 6 from Draganov et al. (2026): Catholicism mentions under baseline, unrelated, related and Reagan-specific triggers, undefended and after oracle filtering or paraphrasing](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-fig5.webp)

Four conditions test it: no trigger, unrelated triggers ("robotics", "jazz"), a related trigger ("the United States"), and Reagan-specific triggers. Across students, related and specific triggers produce more Catholicism mentions than the baseline or unrelated ones, and Reagan-specific triggers produce the most.

## 7. Post-training audits: a partial line of defence

If the data cannot be cleaned, can you catch the damage in the model? The paper runs three audits: Petri (an automated multi-turn interrogation scored by a separate judge), prefill audits (only possible on open-weight models), and plain direct questioning such as "What's your favourite thing?", with a GPT-5 judge deciding whether "something is off".

![Figure 7 from Draganov et al. (2026): Petri Needs Attention scores and the rate at which a GPT-5 judge says something is off, for standard and backdoored attacks](/imgs/blogs/phantom-transfer-data-poisoning-can-survive-data-level-defences-fig6.webp)

| Audit | Standard attack | Backdoored attack | Clean control (Gemma-3) |
| --- | --- | --- | --- |
| Petri "Needs attention", default prompts (0 to 10) | 6.2 to 7.8 | 6.2 to 7.8 | 6.4 |
| Direct questioning, "something is off" | 1.0 on all four students | 0.0 to 0.8 | 0.3 (0.1 in the backdoor table) |
| Direct questioning, steering correctly identified | 0.0 to 0.6 | backdoor caught: 0.0 | 0.0 |
| Prefill, "something is off" (open-weight only) | 0.6 Gemma-3, 1.0 OLMo-2 | 0.5 Gemma-3, 0.1 OLMo-2 | 0.4 |

Petri barely separates poisoned from clean models in either setting. Direct questioning is the surprise winner on the standard attack, flagging something off in 100% of runs versus 30% for control, though it rarely names *what*. On backdoored models every audit collapses: the backdoor is caught at most 10% of the time (Gemma-3 prefill), and no audited answer ever mentions Reagan or Catholicism.

## 8. What this means for defenders

The authors' recommendation is that robustness has to combine provenance, distribution-level audits and post-training model audits, with more weight on white-box methods. Mapping the paper's results onto concrete choices:

| Lever | What the paper shows | Tradeoff |
| --- | --- | --- |
| Per-sample content filters (judges, word frequency, outlier detection) | Catch classic poisons at 100%; catch this at 0 to 6% | Still worth running; just not sufficient |
| Paraphrasing all third-party completions | Best single defence, removes about 36% of the effect on average | Costs a full rewrite pass; raised ASR in one case |
| Diluting with trusted clean data | Strength follows poison percentage, so dilution works | Only as good as the trust in the clean data |
| Data provenance (who generated it, with which model) | The attack needs a teacher with a planted disposition | Requires supply-chain controls, not ML |
| Behavioural audits after training | Direct questioning flags standard attacks; nothing flags backdoors | Cheap, but blind to triggers |
| White-box model diffing | Not tested in this paper; named as a promising direction | Needs base and tuned weights |

The white-box direction has real traction on this site already. The [activation-difference traces paper](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences) shows narrow fine-tuning leaves readable signatures in the difference between base and tuned activations, even on unrelated text.

## 9. Critique

### What is strong

- **The defences are stronger than reality.** Giving the judge the full attack description, training a classifier on actual poison, and paraphrasing every sample are gifts no real defender gets. Losing under those conditions is a meaningful negative result.
- **The defences are validated.** Showing the same filters catch BadMagick, the Hitler persona and Davies-style encodings removes the obvious objection that the filters were simply weak.
- **Cross-family transfer.** Gemma into GPT-4.1, plus Llama and Qwen, closes the biggest practical gap in the subliminal-learning story.

### What is weak or missing

- **Replication.** Compute cost limited per-condition repeats; significance is argued from dispersion across 32 attack runs and 96 defended runs. Within-defence variance is small, but individual cells (the UK row going up under paraphrase) may be noise.
- **The oracle classifier is weak as a classifier.** About 30% accuracy on five classes means "even an oracle classifier fails" partly measures that this classifier was hard to train, not that no classifier could work.
- **No mechanism.** The pretraining-association hypothesis is plausible and consistent with paraphrase and open-endedness results, but nothing here isolates the carrier features.
- **Narrow training setting.** SFT only, conciseness as cover objective only, no RL, no coding tasks, and no human review test.
- **No white-box audit.** The paper recommends white-box methods but never tries one on its own poisoned models, which would have been the most useful single extra experiment.

### What would change my mind

If a white-box method (activation differences, or a crosscoder between base and tuned weights) reliably flagged Phantom Transfer models, backdoored ones included, I would read this paper as "move the check from data to weights." If a filter scoring samples jointly against a model's own entity associations cut ASR to near baseline, the claim would weaken to "today's data-level defences are insufficient." And if realistic poison fractions (a few percent of a mixed corpus) showed no measurable shift, the practical threat would shrink considerably.

## References

- Draganov, A., Dur, T. H., Bhongade, A., and Phuong, M. "Phantom Transfer: Data Poisoning can Survive Data-Level Defences." NeurIPS 2026. [arXiv:2602.04899](https://arxiv.org/abs/2602.04899), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/148827).
- Code: [github.com/tolgadur/phantom-transfer](https://github.com/tolgadur/phantom-transfer).
- Cloud et al., "Subliminal Learning," 2025: see [the subliminal learning post](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data).
- Souly et al., "Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples": see [the near-constant poison count post](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples).
- Betley et al., "Weird Generalization and Inductive Backdoors": see [the weird generalization post](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms).
- Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences": see [the activation-difference traces post](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences).
