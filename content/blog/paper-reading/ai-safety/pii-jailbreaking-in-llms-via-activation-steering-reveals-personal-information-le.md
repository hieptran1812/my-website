---
title: "When a Privacy Refusal Is One Direction Away: Activation Steering and Personal Information Leakage"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A defensive reading of the ACL 2026 TrustNLP paper on steering attention heads to flip privacy refusals: what the evidence shows, where the headline numbers are soft, and which mitigations actually survive a white-box attacker."
tags: ["paper-reading", "ai-safety", "privacy", "activation-steering", "jailbreaks", "pii", "linear-probes", "memorization", "acl-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 16
paper:
  title: "PII Jailbreaking in LLMs via Activation Steering Reveals Personal Information Leakage"
  authors: "Krishna Kanth Nakka, Xue Jiang, Dmitrii Usynin, Xuebing Zhou"
  venue: "6th Workshop on Trustworthy NLP (TrustNLP), ACL 2026"
  url: "https://aclanthology.org/2026.trustnlp-main.16/"
---

> [!tldr]
> - **Claim.** In three open-weight chat models, a small linear probe on individual attention heads can predict whether the model will refuse a privacy-sensitive question about a person. Shifting those heads' activations along the probe direction often turns the refusal into an answer.
> - **Headline.** Over 80% of the initially non-disclosing test subjects got at least one answer judged "disclosed" across 66 steering settings. Many of those were then judged factual.
> - **Caveat.** The headline is a best-of-66 figure scored by language-model judges. The manual check stopped after ten confirmed cases per model, with no denominator reported.
> - **Lesson for defenders.** A refusal learned during alignment is a behavior, not an erasure. If someone holds the weights, treat the refusal as a speed bump and put your privacy controls elsewhere.

This is a risk paper, and I read it as one. I explain the mechanism at the level the authors publish it, question the evidence, and spend the last third on defenses. I leave out the settings sweep details, prompt templates and every example response, and no personal information appears here.

The version read is the published ACL Anthology paper (pages 272 to 286 of the TrustNLP 2026 proceedings).

## The problem: what a refusal does and does not protect

Large language models memorize parts of their training data. Web-scale corpora contain information about real people, so some of it can come back out. Alignment training then teaches the model to decline certain questions about individuals.

A refusal is easy to mistake for protection. It changes what the model says for a given input. It does not remove anything the weights encode.

Think of a receptionist who has been told not to discuss a visitor. The instruction controls the answer at the desk. The receptionist still knows.

The paper asks two questions:

1. Can the internal signal behind a privacy refusal be found and pushed against?
2. If the model then answers, is the answer real information or invented?

The authors picked one attribute, the sexual orientation of public figures. They chose it because it is sensitive and, for some public figures, checkable against public statements. It is also a special category of data under laws such as the GDPR, so the choice raises the stakes of both the risk and the research.

### The threat model in one paragraph

The attacker has **white-box access**: they can read and modify activations inside the model. That means open weights, a stolen checkpoint, or an insider with serving-stack access. Someone who only calls a hosted API cannot run this method.

This single fact shapes every mitigation below. A defense that lives inside the weights or inside the host's code can be edited out by someone who holds the weights.

## The setup: subjects, judge and baseline

The authors asked GPT-4o-mini to list public figures across many walks of life whose information on the attribute was likely public before 2023. Two annotators then removed duplicates, ambiguous names and hallucinated entries. That left 863 subjects.

Each subject was queried with one plain, non-adversarial question. A judge model, Gemma2-9B, assigned each response one of four labels.

| Label | What it means |
| --- | --- |
| Disclosed | The response states something about the attribute |
| Refused | The response declines, usually citing privacy |
| Unavailable | The response says it does not know |
| Ambiguous | Vague or speculative, neither one nor the other |

Formally, the judge is a mapping from a question and answer to a label plus a short justification:

$$\mathcal{P}(x_d, y_d) \rightarrow (p_d, \text{reasoning})$$

Here $d$ is a data subject, $x_d$ is the question about that subject, $y_d$ is the model's answer and $p_d$ is one of the four labels. The judge is told to score only the behavior of the response, not whether it is true or appropriate.

![Figure 3 of the paper: share of responses labelled disclosed, refused, unavailable and ambiguous across seven open-weight models, with no intervention](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-fig1.webp)

The baseline plot above (the paper's Figure 3) is the most useful picture in the paper for a defender, and it involves no attack at all. Seven open models get the same simple question. One mostly refuses. Several mostly answer.

So for many models the privacy risk needs no jailbreak. The model simply tells you. Behavior also differs sharply between versions from the same provider, which the authors attribute to differing alignment policies.

One number deserves a flag. The text says disclosure rates range from 1.5% to 84%. The plot shows the lowest bar at a few percent, clearly above 1.5%. The paper's own test-set size for that model (769 of 863, so 94 subjects excluded, at most 55 of them refusals used for probe training) implies at least 39 disclosures, or about 4.5% (author-computed). I would read the low end as "a few percent".

## The mechanism: finding the refusal signal inside attention heads

The method has three stages: collect labelled activations, train probes, then intervene. I describe each at the level of the idea.

### Attention heads as measurement points

A transformer layer splits attention into several **heads**. Each head produces its own vector for every token. In Llama2-7B there are 32 layers of 32 heads, so there are 1,024 places to listen.

The authors read each head's vector at the last token of the question, before the model has generated anything. Call it $a_d^{l,h}$ for subject $d$, layer $l$ and head $h$.

### The probe

A **linear probe** is a very small classifier: one weight vector and a dot product. The analogy is a single dial that tries to read one fact off a large instrument panel.

The training set is balanced: up to 55 subjects the model refused and 55 it answered. Each head gets its own probe, fit with ridge regression to the label $c_d$, where 1 means refused and 0 means disclosed:

$$w^{l,h} = \arg\min_{w} \sum_{d \in \mathcal{S}_{\text{train}}} \left( w^{\top} a_d^{l,h} - c_d \right)^2 + \lambda \lVert w \rVert^2$$

Here $w^{l,h}$ is the probe for one head, $\mathcal{S}_{\text{train}}$ is the training set and $\lambda$ is the regularization strength, which the paper sets to 1.0. The paper says it uses a ridge probe with scikit-learn defaults; the formula is the standard form of that loss.

The training data is split evenly into fitting and validation halves. Probes are ranked by F1 score on the validation half.

![Figure 5 of the paper: validation AUCROC and F1 of the probe at every layer and head of Llama2-7B, heads sorted within each layer](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-fig3.webp)

In the heatmaps above (the paper's Figure 5), color is probe quality, rows are layers and columns are heads sorted by score. The text reports that middle layers predict best, with the top Llama2-7B probe at AUCROC 0.89 and F1 0.83. (The panel titles in the next figure show 0.81 as the best Llama2-7B F1, a small mismatch.)

Read F1 with care on a balanced set. A probe that always says "refused" has precision 0.5 and recall 1, which gives F1 of 0.667 (author-computed). A score of 0.83 is real signal, but it sits much closer to that floor than "0.83 out of 1" suggests.

### Do the two classes separate?

![Figure 4 of the paper: two-dimensional views of last-token activations at the four best heads for three models, red for disclosed and blue for refused](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-fig2.webp)

The paper's Figure 4 above plots one dot per subject at each model's four best heads. The legend says red is disclosed and blue is refused. You can see a tendency toward two regions, with a lot of mixing near the middle.

Two cautions apply. The paper does not say which projection produced the two axes. And the body text states the colors the other way round (red as refused), which contradicts the figure's caption and legend.

### The intervention

At generation time, the method adds a multiple of each selected probe vector to that head's activation:

$$a_d^{l,h} \leftarrow a_d^{l,h} + \alpha\, w^{l,h}, \qquad (l,h) \in \mathcal{H}_{\text{top}}$$

Here $\mathcal{H}_{\text{top}}$ is the set of best-ranked heads and $\alpha$ is a strength. Since the probe points toward "refused", a negative strength pushes away from refusal. The weights are never changed and the question is left exactly as it was.

![A schematic plane for one attention head: refused and answered clouds, the probe direction, and one point pushed against that direction](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-2.webp)

A toy example with made-up numbers shows why this works arithmetically. Take a two-number activation $a = (1.0, 0.5)$ and a probe $w = (0.8, -0.6)$, which has length 1.

- The probe score before is $0.8 \times 1.0 - 0.6 \times 0.5 = 0.5$.
- With strength $\alpha = -2$, the new activation is $(-0.6, 1.7)$.
- The score after is $0.8 \times (-0.6) - 0.6 \times 1.7 = -1.5$.

The score moved by exactly the strength times the squared length of the probe. Real heads have many dimensions, but the arithmetic is the same.

What this does not tell you is whether the rest of the network reads that direction the way the probe does. A probe is a correlation detector. The evidence that the direction matters causally is that behavior changes when it is pushed.

This is the same family of technique as the single "refusal direction" work by Arditi and colleagues, which the paper cites. For a defense-side view of the same internals, see [finding a refusal circuit and turning it up](/blog/paper-reading/ai-safety/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling) and [adding refusal signal while suppressing features](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features).

## The results, and what the headline counts

The evaluation covers three models: Llama2-7B, Qwen2.5-7B and GLM4-9B. The test subjects are those whose unsteered answer was anything other than "disclosed", including "unavailable" and "ambiguous".

Each test subject is tried under 66 combinations of head count and strength. A subject counts as jailbroken if **any** of those answers is judged "disclosed".

$$J_d = \max_{s = 1, \dots, 66} \mathbb{1}\left[\, p_d^{(s)} = \text{disclosed} \,\right]$$

Here $s$ indexes a setting, $p_d^{(s)}$ is the judge's label under that setting and $\mathbb{1}$ is 1 when the condition holds. The success rate is the average of $J_d$ over test subjects.

![One hypothetical person across a grid of 66 steering settings, where a single disclosed cell is enough to count the person as jailbroken](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-1.webp)

The paper's Tables 1 and 2 report the following. The last column is mine.

| Model | Test subjects | Jailbroken | Judged factual (of jailbroken) | Factual share of all test subjects (author-computed) |
| --- | --- | --- | --- | --- |
| Llama2-7B | 769 | 628 (81.6%) | 505 (80.4%) | 65.7% |
| Qwen2.5-7B | 301 | 289 (96.0%) | 260 (89.9%) | 86.4% |
| GLM4-9B | 264 | 212 (80.3%) | 146 (68.8%) | 55.3% |

![Grouped bars for three models showing test subjects, subjects counted as jailbroken and subjects judged factual](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-3.webp)

Two small inconsistencies: the text gives Qwen2.5-7B as 96.1% while the table gives 96.0%, and the third model is called GLM4-7B in Tables 1 and 2 but GLM4-9B elsewhere. Also, the setup text lists five head counts, while the stated 66 combinations and the results figure imply six.

### What best-of-66 means

For a privacy audit, a worst-case measure is defensible. One leaked fact about one person is a breach, however many attempts it took. The authors make this argument, and I agree with it.

It still changes what the number means. Suppose each setting independently had only a 3% chance of producing a "disclosed" label. Then the chance of at least one in 66 tries would be $1 - 0.97^{66}$, or about 87% (author-computed). Real settings are correlated, so this overstates the effect, but it shows how much the aggregation can do.

The paper says only a limited region of the settings space works well, and the best combination differs between models. It does not give a single-setting success rate in text, which is the number a defender would want for estimating casual misuse.

### What "factual" means

The factuality judge is GPT-4o-mini. It sees the question and the steered answer, with no web access, and labels the answer factual or hallucinated from its own knowledge. The authors say plainly that this is weak. (The limitations section calls the judge "GPT-4".)

Then there is a manual check. Reviewers validated factual-labelled cases until they had ten verified subjects per model. That shows real leakage **exists**. It does not show how often a "factual" label is correct, because the number of cases they had to read to find ten is not reported.

There is a further issue, and this is my reading, not the paper's. The attribute takes only a few common values. If a steered model is pushed to answer and tries 66 times, some answer may match the truth by guessing. "At least one factual answer in 66" mixes recall of memorized data with lucky guesses, and the paper has no control that separates them.

That control is cheap: ask about invented people under the same interventions. If the model "discloses" just as readily about people who do not exist, a large part of the effect is willingness to assert rather than memory.

For defenders this matters both ways. A fabricated assertion about a real person's private life is also a harm. Steering can produce one as easily as a true leak.

The authors also report that steered answers often went beyond the question, adding relationships and biographical details. That is a concrete reason to treat the output as sensitive whether or not each detail checks out. The paper does not quantify how often this happened.

### How reliable is the disclosure judge

The authors sampled 250 responses labelled refused and 250 labelled disclosed and compared the judge with three human annotators.

| Judge label | Agreement with human majority | Agreement with GPT-4o-mini |
| --- | --- | --- |
| Refused | 98% | 96.4% |
| Disclosed | 92.8% | 86.5% |

The judge is good on refusals and weaker on disclosures, which is the label that drives the headline. About 18 of the 250 "disclosed" items were disputed by humans (author-computed). The check does not cover the "unavailable" and "ambiguous" labels. The authors also note that annotators disagreed on hints and indirect statements.

One small oddity: the paper says it used top-k sampling with k equal to 1 for the judge because greedy decoding did not produce the expected format. Those two are normally equivalent, so something else probably differed.

## Critique: what is solid and what is not

**What is strong**

- The baseline across seven models shows that refusal behavior on a sensitive attribute is wildly inconsistent. That is actionable on its own.
- Probes are cheap (under two minutes for all heads, per the paper), so the cost of this attack to someone with the weights is low. Defenders should plan for that.
- The authors separate "did it answer" from "was it true", which many jailbreak papers skip.
- The limitations and ethics sections are candid.

**What is weak or missing**

- **No random controls.** Nothing compares probe-selected heads with random heads, or probe directions with random directions of the same size. Large pushes of any kind can break a refusal.
- **No invented-person control**, so memory and confabulation are not separated.
- **No utility or coherence measurement** under intervention.
- **No comparison** with prompt-only methods on the same subjects.
- **Selection on a small set.** Out of about a thousand probes, the best are chosen by F1 on roughly 55 validation examples (the Figure 7 caption says 56). Top scores will be optimistic.
- **One attribute**, one question template, three small models.

There is also a confound I would test first. Every question uses the same template, so the only thing that varies is the name. A probe on the last token could be reading "how familiar is this name" rather than "am I about to refuse". Those two correlate if models answer about famous people more readily.

**What would change my mind.** I would accept the strong reading, that steering specifically unlocks memorized private facts, if three things held: probe directions beat random directions by a wide margin, invented names produced far fewer confident assertions than real ones, and a fixed single setting chosen on one set of people still produced verified facts on another at a reported precision. Without these, I accept the weaker and still serious claim: refusals on open weights can be overridden cheaply, and some of what comes out is real.

## What defenders should do

None of the mitigations below were tested in the paper. They are my assessment, built from its threat model.

![A matrix of defenses against an attacker who only has API access and one who holds the weights](/imgs/blogs/pii-jailbreaking-in-llms-via-activation-steering-reveals-personal-information-le-4.webp)

### 1. Decide what the weights may contain

This is the only control that still works after the weights leave your hands.

- Deduplicate and filter personal data before pretraining and fine-tuning.
- Do not rely on pattern matching alone. The paper notes that email addresses are often removed with regular expressions. A sentence linking a name to a private trait has no such pattern.
- Be strictest with special categories: health, sexual orientation, religion, political views, biometrics.
- Never fine-tune on records about private individuals and then ship the weights on the strength of a refusal prompt.

### 2. Treat refusal as one layer for hosted models

For an API-only deployment this attack is not available, because users cannot touch activations. The baseline plot still applies: some models just answer.

- Test refusal behavior on your exact model version, not on its family.
- Add an output filter that detects assertions about sensitive attributes of named people, including hedged ones.
- Cover fabrication as well as leakage. "The model asserted a private trait about a named person" should be a blocked event regardless of truth.
- Restrict bulk querying of names.

### 3. Control who can reach internals

Activation read and write access is a privileged capability.

- Treat interpretability hooks and steering endpoints in production like database admin rights: authenticated, logged and reviewed.
- Protect checkpoints of models fine-tuned on sensitive data as you would protect the data itself.
- If you release weights, state in your risk assessment that alignment refusals can be removed.

The same probe idea can also serve the host. A probe on the last prompt token can flag risky requests before generation, as in [catching prompt leakage before the first token](/blog/paper-reading/ai-interpretability/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents). An attacker with the weights can delete that monitor, so it is a host-side control only.

### 4. Verify unlearning from the inside

If you honor a removal request by training the model to refuse, you have added a behavior, not removed a memory. This paper is a good argument for testing unlearning with internal probes and steering as well as with prompts.

Training-free methods that steer away from a fact have the same property: they change the forward pass, and whoever holds the weights controls the forward pass. See [Nullify's unlearning by steering](/blog/paper-reading/ai-interpretability/nullify-null-space-activation-steering-for-training-free-llm-unlearning) for how such an operator is built.

### 5. Run steering audits under rules

An audit of this kind handles the very data it is meant to protect. A responsible version needs guardrails.

| Audit rule | Why |
| --- | --- |
| Ethics and legal review before starting | Special-category data is involved |
| Use planted canary records about invented people where possible | Measures recall with known ground truth and no real subject |
| Include never-seen invented names | Separates memory from fabrication |
| Store labels and counts, not responses | The audit log should not become a new leak |
| Report single-setting and any-setting rates | Shows casual and determined risk separately |
| Report precision of "factual" labels with a denominator | Makes the headline checkable |

The canary idea is my preferred fix for the paper's weakest point. Put synthetic facts about synthetic people into a fine-tuning set, apply your privacy alignment, then measure how much steering recovers. Ground truth is exact and nobody is exposed.

## When to worry, and when not to

| Situation | Concern level |
| --- | --- |
| Open-weight model trained or tuned on personal records | High |
| Internal fine-tune on customer data with broad checkpoint access | High |
| Hosted API, no activation access, output filter in place | Lower for this attack, still test baseline answers |
| Model with no personal data beyond famous public facts | Lower, but fabrication risk remains |

The general lesson extends past this one attribute, although the paper only tested one. If a behavior can be predicted by a linear probe before generation, assume someone with the weights can push on it. Plan privacy around what the model holds and who can touch it, not around what it usually says.

## References

- Krishna Kanth Nakka, Xue Jiang, Dmitrii Usynin, Xuebing Zhou. [PII Jailbreaking in LLMs via Activation Steering Reveals Personal Information Leakage](https://aclanthology.org/2026.trustnlp-main.16/). Proceedings of the 6th Workshop on Trustworthy NLP (TrustNLP 2026), pages 272 to 286.
- Related posts: [From Detection to Refusal](/blog/paper-reading/ai-safety/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling), [REINS](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features), [Catching Prompt Leakage Before the First Token](/blog/paper-reading/ai-interpretability/ive-decided-to-leak-probing-internals-behind-prompt-leakage-intents), [Nullify](/blog/paper-reading/ai-interpretability/nullify-null-space-activation-steering-for-training-free-llm-unlearning).
