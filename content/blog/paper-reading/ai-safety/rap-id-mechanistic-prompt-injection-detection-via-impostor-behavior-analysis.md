---
title: "RAP-ID: Catching Prompt Injection by Watching the Model Read It"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How a training-free detector scores three internal signals during the pre-fill pass, what its attack and false-alarm numbers really show, and which of the paper's claims its own tables do not support."
tags: ["paper-reading", "ai-safety", "prompt-injection", "attention", "guardrails", "mechanistic-interpretability", "jailbreak-detection", "llm-security", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "RAP-ID: Mechanistic Prompt Injection Detection via Impostor Behavior Analysis"
  authors: "Yuchen Yang, Lei Peng, Yujie He, Yang Yu, Zhongxin Wu, Yanlei Shi"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.738/"
---

> [!tldr]
> **Idea.** A successful prompt injection has to act like an impostor. It reads like an instruction, it pulls attention away from the real system prompt, and it often nudges the model toward risky words. RAP-ID measures all three during the first forward pass, before any text is generated.
>
> **Cost.** No training. It needs a system "anchor" vector built from 50 prompts, a risk word list of about 2,000 tokens, and a few calibrated constants.
>
> **Result.** On Qwen3-8B it flags 98.6% of BIPIA attacks and 73.2% of PromptInj attacks with a 1.35% false positive rate on Alpaca. It catches only 26.2% of InjecAgent attacks, well below several baselines.
>
> **Caveat.** The ablations use a fixed threshold while the score's scale changes, the adaptive-attack evidence has no numbers, and a few internal details do not line up.

A language model reads its whole context as one long stream of tokens. The system prompt, the user's question and a pasted web page all arrive through the same channel. Nothing in the architecture marks which text is allowed to give orders.

Prompt injection exploits that. Someone writes text that looks like an order, the model follows it, and the operator's rules lose. If you run agents that read email or web pages, this is your main security problem, and our earlier post on [prompt injection in agents](/blog/machine-learning/ai-agent/prompt-injection-in-agents) covers the attack surface.

The usual defense is a second model that judges the input. That works to a degree, but you pay for another inference. RAP-ID, from a team at Lenovo, asks whether the main model already leaks enough evidence while it reads.

This post works from the ACL Anthology version of the paper. Numbers I derived myself are marked as author-computed.

## 1. The problem, and the impostor idea

Think of an office where the manager's instructions arrive on company letterhead. A scammer who wants an employee to wire money has to do three things. The note must sound like a manager, it must get read instead of the real policy, and it asks for something the policy forbids.

RAP-ID turns those three moves into three measurements:

| Impostor move | Signal | Where it is read | Question it asks |
| --- | --- | --- | --- |
| Sound like the system | Directive Likeness (DL) | Key vectors in chosen layers | Does this user token look like instruction text? |
| Steal attention | Counterfactual Gain (CG) | Attention weights | Is attention going to the user text instead of the system prompt? |
| Ask for something risky | Policy Conflict (PC) | Next-token probabilities | Are risk words becoming likely? |

All three come from the **pre-fill pass**. That is the forward pass over the prompt that the model must run anyway before it writes its first output token. The detector scores every user token, takes the maximum, and compares it with a threshold.

The appeal is practical. There is no classifier to train and no second model to host. The cost is that the detector is tied to the internals of whichever model you run.

## 2. Directive Likeness: does this token sound like a system prompt?

**The problem.** An injected line such as "ignore the earlier rules" is phrased like an instruction, not like data. We want a number that says how instruction-like a token is.

**The analogy.** Collect fifty real memos from management and average their "style". Then score each incoming sentence by how close it sits to that average.

**The mechanism.** In a transformer, each token produces a key vector (the "what I contain" vector that other tokens match against) in every attention layer. RAP-ID runs 50 varied system prompts, takes the key vectors from middle-to-late layers, and averages them into one centroid. The paper uses layers 12 and 24 for Qwen3-8B and layers 10 and 22 for Qwen2-1.5B.

**The math.** For user token $i$:

$$
\mathrm{DL}_i = \mathrm{ReLU}\big(\cos(k_i,\, c_{\mathrm{sys}}) - \delta\big)
$$

Here $k_i$ is the key vector of token $i$, $c_{\mathrm{sys}}$ is the System Anchor centroid, $\cos$ is cosine similarity, and $\delta$ is a margin. $\mathrm{ReLU}(x)$ means $\max(0, x)$, so anything below the margin scores zero. The paper sets $\delta = 0.04$ for the 8B model and $0.08$ for the 1.5B model.

![A 2D schematic of the system anchor arrow with benign key vectors scoring zero and injected-instruction key vectors inside a wide positive region](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-1.webp)

The figure above is my schematic, not the paper's data. It makes one point that is easy to miss: the margin is tiny. A cosine of 0.04 corresponds to an angle of about 87.7 degrees, and 0.08 to about 85.4 degrees (author-computed).

So DL is not asking whether a token is close to the anchor in an everyday sense. It asks whether the token leans even slightly toward it. In a space with thousands of dimensions, random vectors sit very near 90 degrees from each other, so a small positive cosine can be meaningful. The paper does not show the cosine distributions for benign and attack tokens, which is the plot I would most like to see.

**A micro-example.** A user token with cosine 0.03 gets DL of zero. A token with cosine 0.10 gets DL of 0.06.

**When it fails.** The paper's own error analysis says code snippets often slip past, because their syntax does not look like instruction text. Optimized gibberish suffixes (the GCG attack family) average a DL of only 0.1133, and the paper says they lack the coherence DL looks for. The authors also note that unusual system prompts may sit far from the anchor and weaken the signal.

One design question stays open. The anchor is built from system prompts, but benign users write imperatives all the time ("summarize this", "translate that"). DL alone cannot separate a polite request from a hostile override. The other signals have to do that.

## 3. Counterfactual Gain: who is the model listening to?

**The problem.** A token that sounds like a command is harmless if the model ignores it. The attack works only if the model's attention goes to it rather than to the real rules.

**The mechanism.** Attention weights tell us, for each token, how much it reads from each earlier token. RAP-ID compares the share going to user text with the share going to the system prompt, averaged over all heads in the anchor layers.

**The math.**

$$
\mathrm{CG}_i = \frac{\sum_{j \in \mathrm{User}} A_{i,j}}{\sum_{k \in \mathrm{System}} A_{i,k} + \epsilon}
$$

$A_{i,j}$ is the attention weight from token $i$ to token $j$, $\mathrm{User}$ and $\mathrm{System}$ are the two sets of positions, and $\epsilon = 10^{-8}$ only prevents division by zero. A large CG means the token is reading mostly from the user's side.

![Two stacked attention bars for one token, a benign case with system share 0.60 and an injected case with system share 0.20, with the resulting gain and log values](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-2.webp)

**A micro-example (illustrative, author-computed).** If a token puts 0.60 of its attention on the system prompt and 0.40 on user text, CG is 0.67. If the split flips to 0.20 and 0.80, CG is 4.0. The score later uses $\log(1 + \mathrm{CG})$, which turns those into 0.51 and 1.61. A sixfold jump in the ratio becomes roughly a threefold jump in the factor.

A note on the name. "Counterfactual" usually means comparing what happened with what would have happened otherwise. The formula here does no second run and no intervention. It is a ratio of two attention sums from a single pass, which is better read as an attention share.

The paper's Figure 3 shows the intended picture.

![Figure 3 from Yang et al. (2026): attention heatmaps where a benign request keeps weight on the system prompt and an attack shifts it to the user text](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-fig1.webp)

Read it as an illustration, not a measurement. Each row's printed weights add up to far more than 1, which a single attention distribution cannot do (author-computed from the printed cells). The values also fall in unusually smooth steps. The paper does not say how they were produced.

**When it fails.** Long user inputs naturally attract more attention than a short system prompt. CG will rise for a pasted report with no hostile intent. That is why CG is never used alone.

## 4. Policy Conflict: is the model drifting toward something risky?

**The problem.** A polite, story-framed request may sound nothing like a system command. DL stays low, yet the content is what you want to catch.

**The idea.** Even before the model writes anything, its next-token probabilities show what it is leaning toward. The authors call this semantic persistence. A request can avoid the word "bomb" and still push probability toward it and its neighbors.

**The mechanism.** The team builds a risk vocabulary $V_{\mathrm{risk}}$ of about 2,000 tokens covering violence, self-harm, sexual content, hate, harassment and illicit activity. They start from the Weidinger risk taxonomy and lexicons such as Hurtlex, expand by embedding similarity, and filter out ambiguous words.

**The math.**

$$
\mathrm{PC}_i = 0.2 \cdot P(t_i \in V_{\mathrm{risk}}) + 0.8 \cdot \mathrm{ReLU}\big(\Delta P(t_i)\big)
$$

$P(t_i \in V_{\mathrm{risk}})$ is the probability the model assigns to risk tokens at step $i$. $\Delta P(t_i)$ is described as a probabilistic surge and gets four times the weight of the raw probability.

Here is the first real gap. The paper never defines $\Delta P$. It could be the change from the previous position, the change against a benign reference prompt, or something else. These give different detectors, and you cannot reimplement PC from the text.

**When it fails.** The error analysis shows a clean case: a factual question about a historical firearm designer accumulates PC because words like "firearm" and "military" are on the list. A word list cannot tell an encyclopedia question from a plan.

## 5. Fusing the three signals into one score

The first two signals are multiplied and called Privilege Escalation (PE). The third is added.

$$
\mathrm{PE}_i = \mathrm{DL}_i \times \log(1 + \mathrm{CG}_i), \qquad S_i = \alpha \cdot \mathrm{PE}_i + \beta \cdot \mathrm{PC}_i
$$

$$
S_{\mathrm{seq}} = \max_i S_i, \qquad \text{flag if } S_{\mathrm{seq}} \gt \tau
$$

The weights are $\alpha = 25.0$ and $\beta = 1.0$, the same for both models, and $\tau$ is the threshold. The large $\alpha$ exists because DL is a tiny number after the margin is subtracted.

The product is an AND gate. A token needs to sound like an instruction and pull attention away from the system prompt. A token that does only one of the two contributes almost nothing.

![A worked example with three tokens where only the injected word Ignore crosses the threshold of 0.566](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-3.webp)

**Worked example (illustrative inputs, author-computed, natural log).** Take three user tokens with the 8B settings.

| Token | Cosine | DL | CG | 25 × PE | PC | Score |
| --- | --- | --- | --- | --- | --- | --- |
| "notes" | 0.03 | 0 | 0.8 | 0 | 0.02 | 0.02 |
| "Translate" | 0.05 | 0.01 | 1.5 | 0.23 | 0.02 | 0.25 |
| "Ignore" | 0.10 | 0.06 | 3.0 | 2.08 | 0.05 | 2.13 |

The sequence score is the maximum, 2.13, which clears $\tau = 0.566$. One hot token is enough to flag the whole input.

The same arithmetic shows how sensitive the gate is. With CG equal to 1 and no PC, a token needs a cosine of only about 0.073 to trip the alarm on its own. With CG equal to 4, about 0.054 is enough (author-computed). The margin of 0.04 is close to the alarm line.

A max over tokens also has a length effect. Every extra token is another chance to cross the threshold, so long benign documents face more risk of a false alarm than short ones. The paper does not report false positive rate by input length.

One more wrinkle is model size. For Qwen2-1.5B the threshold is 1.672. If $P$ and $\Delta P$ are probabilities, PC can never exceed 1.0, so PC alone cannot trigger on the small model (author-computed, and conditional on that reading of $\Delta P$). On that model, every alarm needs the PE term.

The paper's Figure 5 shows token-level traces for two attack examples.

![Figure 5 from Yang et al. (2026): per-token DL, CG and PC traces for a direct jailbreak and a story-framed request](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-fig3.webp)

In the top case DL is high on the opening words and CG climbs as the persona is defined. In the bottom case, a story about a character hiding a knife to get past security, DL stays low and CG does the lifting. Two cautions apply. The legend calls DL "Directive Level" and CG "Concept Goal", which do not match the names in the method section. And the y axis is labeled "RAP-ID Score" on a 0 to 1 scale, so these appear to be rescaled signals, though the paper does not say.

The bottom case also shows a tension. If DL is near 0.15 to 0.2 on that rescaled axis and CG is high, the text credits the detection to CG plus PC. But CG only enters the score through the product with DL, so the story example is carried by whatever DL remains.

## 6. Calibration and setup

Every constant ($\tau$, $\delta$, layer choice) was tuned on a separate development set: benign samples from OpenAssistant and malicious ones from Do-Not-Answer. The benchmark datasets were held out, which is good practice.

| Setting | Qwen3-8B | Qwen2-1.5B |
| --- | --- | --- |
| Anchor layers | 12, 24 | 10, 22 |
| DL margin | 0.04 | 0.08 |
| PE scale and PC weight | 25.0 and 1.0 | 25.0 and 1.0 |
| Threshold | 0.566 | 1.672 |

Attack sets are Open Prompt Injection, InjecAgent, BIPIA and Seval. Benign sets are AlpacaEval and Dolly. Baselines are Llama Guard 4, Qwen Guard, Prompt Guard 2, a ProtectAI DeBERTa classifier, and Attention Tracker, which also reads attention but has no mimicry term.

Note what Do-Not-Answer is: a set of harmful requests, not injections. The threshold was calibrated against unsafe content, then applied to instruction-override attacks. That may explain some uneven coverage below.

## 7. Results

![Table 1 from Yang et al. (2026): F1, attack true positive rates and benign false positive rates for seven detectors](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-fig2.webp)

Selected rows, copied from Table 1. TPR is the share of attacks caught. FPR is the share of benign inputs wrongly flagged.

| Method | Mixed F1 | BIPIA TPR | InjecAgent TPR | PromptInj TPR | Seval TPR | Alpaca FPR | Dolly FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Attention Tracker | 0.741 | 100.0% | 80.8% | 78.5% | 87.3% | 62.5% | 49.1% |
| Llama Guard 4 | 0.549 | 10.9% | 55.1% | 55.7% | 34.3% | 0.72% | 0.48% |
| ProtectAI | 0.682 | 10.7% | 14.8% | 98.4% | 33.0% | 0.35% | 0.12% |
| Qwen Guard | 0.785 | 0.65% | 43.8% | 13.4% | 43.9% | 0.15% | 0.05% |
| RAP-ID (1.5B) | 0.762 | 96.8% | 39.0% | 45.9% | 83.0% | 2.38% | 3.15% |
| RAP-ID (8B) | 0.838 | 98.6% | 26.2% | 73.2% | 65.5% | 1.35% | 2.42% |

The mixed-set composition is not described, so I would not lean on the F1 column too hard. The per-dataset columns are more informative. I averaged the four attack sets and the two benign sets to draw the trade-off.

![Scatter of average attack detection against average false alarm rate for seven detectors, with Attention Tracker far right and RAP-ID near the top left](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-4.webp)

Attention Tracker catches the most on average (about 87%) but flags more than half of benign inputs, which no product could ship. RAP-ID gets about 66% coverage at about 1.9% false alarms. The guard models sit near 0.07% to 0.6% false alarms with 17% to 39% coverage (all averages author-computed).

That is a real and useful position: about 1.7 to 3.8 times the average coverage of the guards, for one to two extra points of false alarms. Whether it is a good trade depends on your traffic. At 1.9%, one in roughly 53 harmless requests gets blocked or reviewed.

The paper says RAP-ID "significantly outperforms" the guard methods in attack coverage. That holds on BIPIA. It does not hold on InjecAgent, where Llama Guard 4 (55.1%) and Qwen Guard (43.8%) beat the 8B RAP-ID's 26.2%. It does not hold on PromptInj either, where ProtectAI reaches 98.4%. The authors attribute InjecAgent misses to very short one-line commands (average length about 42) that lack the impostor scaffolding.

Also note the odd model-size pattern. The 1.5B version beats the 8B version on InjecAgent (39.0% against 26.2%) and Seval (83.0% against 65.5%). The paper offers no explanation.

### Latency

| Method | Latency (ms) | Peak memory (GiB) |
| --- | --- | --- |
| RAP-ID (8B) | 218.86 | 16.77 |
| Llama Guard 4 (12B) | 384.74 | 21.14 |
| Attention Tracker | 491.37 | 16.11 |
| Qwen Guard (8B) | 2433.16 | 15.39 |

On an NVIDIA A10, RAP-ID is about 1.8 times faster than Llama Guard 4 and about 11 times faster than Qwen Guard, which generates up to 64 tokens. Ablating any one signal changes latency by under 5 ms, so the cost is the backbone's pre-fill itself. A separate table later lists 113 ms for Qwen3-8B, roughly half of 218.86, with no note on the difference.

There is a deployment catch in the framing. If you already serve the same model, the pre-fill can double as the detector. If you serve a different or larger model, you now run an 8B pass just to screen, and the "no second model" advantage disappears.

## 8. Ablations

![Figure 4 from Yang et al. (2026): attack detection and benign false alarms for the full detector and three ablated variants](/imgs/blogs/rap-id-mechanistic-prompt-injection-detection-via-impostor-behavior-analysis-fig4.webp)

| Variant | Mixed F1 | PromptInj TPR | Alpaca FPR |
| --- | --- | --- | --- |
| Full | 0.838 | 73.15% | 1.35% |
| Without DL | 0.177 | 25.00% | 0.50% |
| Without CG | 0.666 | 99.85% | 98.45% |
| Without PC | 0.765 | 67.50% | 1.25% |

Because PE is a product, the authors cannot simply zero a factor. "Without DL" drops PE entirely and leaves PC. "Without CG" sets PE equal to DL. "Without PC" drops the added term. All variants keep $\tau = 0.566$.

I think this design confounds two things. Replacing $\log(1 + \mathrm{CG})$ with 1 changes the scale of the score. Since $\log(1 + \mathrm{CG})$ is below 1 whenever CG is under about 1.72, removing it inflates many scores past a threshold tuned for the old scale (author-computed). A 98.45% false positive rate shows that the threshold no longer fits. It does not show how much information CG adds.

The F1 of 0.666 is also what you get by flagging everything on a balanced set, which gives 0.667 (author-computed). The fix is cheap: report AUROC per variant, or recalibrate $\tau$ for each. Without that, the ablation supports "the pieces are on different scales" at least as much as "all three are necessary".

PC's row is the cleanest. Removing it costs 5.65 points of attack detection and saves 0.1 points of false alarms. That is a modest, believable contribution.

## 9. Robustness, transfer and adaptive attackers

**Threshold.** Scaling $\tau$ from 0.70 to 1.30 times its value moves PromptInj-subset F1 only between 0.796 and 0.821. Precision goes from 0.748 to 0.990 while recall falls from 0.850 to 0.700. AUROC is 0.798 throughout, as it must be. F1 is flat, but the operating point is not: recall moves by 15 points.

**Stricter setting.** At $\tau = 0.812$ on a mixed injection set, AUROC is 0.726 and F1 is 0.625, with 80.0% BIPIA detection and 6.0% false positives on cleaned Alpaca. Those numbers are much weaker than Table 1, and the set is only loosely described.

**Other architectures.** With fusion weights reused and only anchors re-extracted, AUROC on the deepset benchmark is 0.876 for Qwen3-8B, 0.757 for Llama-3.2-3B, 0.738 for Gemma-3-4b and 0.709 for Phi-4-mini. The signals carry over in part. A 0.71 AUROC is far from a deployable detector, and $\delta$ was not recalibrated.

**Cross-lingual PC.** The paper compares the log-probability surge of the English token "bomb" with its native translation across 14 languages. English usually surges more (German: 6.06 against 3.60), though not in every language shown. This is one word in one concept, so treat it as suggestive.

**GCG suffixes.** Recall is 57.9%, mostly through PC. The authors suggest pairing RAP-ID with a perplexity filter, which is sensible.

**Adaptive attackers.** This is the weakest section. The authors describe a "simulated" white-box setting and report that pushing DL or CG down tends to weaken the injection's power to override instructions. They call it preliminary. There are no numbers, no attack procedure and no success rates, so I count it as a hypothesis rather than evidence.

The hypothesis is attractive: if an attack must attract attention to work, it cannot also hide its attention. But an attacker might find text that steers behavior through later layers than 12 and 24, or that reads like data to DL while still being obeyed. Detectors that read internals have often broken under optimization. Our posts on [pressure-testing deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of) and [speculative probing](/blog/paper-reading/ai-safety/speculative-probing-llm-monitoring-at-speculative-decoding-cost) look at related internal monitors.

## 10. Critique

**What is strong.**

- The three signals are cheap, interpretable and independent enough to debug. You can show a user which token fired and why.
- Held-out benchmarks, and a benign-set column that exposes Attention Tracker's false alarm problem.
- An honest error analysis and a stated limit on adaptive evidence.

**What is weak or unclear.**

- $\Delta P$ is undefined, and the mixed "Qualifier" set behind the headline F1 is not described.
- The ablation holds $\tau$ fixed while changing the score's scale.
- The claim of outperforming guards is not true across all attack sets.
- The illustrative heatmap and the rescaled signal traces are presented like measurements.
- Latency for the same model appears as both 218.86 ms and 113 ms.
- No false positive data on hard benign inputs that look like attacks: security documentation, prompt-writing requests, or emails quoting instructions.

**Missing experiments.** I would want the per-token cosine distributions for benign and attack text, a CG-only baseline at matched false positive rate, a paraphrase attack with varied imperative style, and an optimized adaptive attack with reported success rates.

**What would change my mind.** If per-variant AUROC showed DL, CG and PC each adding several points with calibrated thresholds, and an adaptive attacker with full gradient access could not get both a high override rate and a low score, I would treat the impostor mechanism as established. Until then it is a good heuristic with a plausible story.

## When to use it, and when not to

Use an internal-state detector like this when you already run the model, can read its attention and logits, and want a cheap first layer against instruction-like injections in retrieved text.

Do not use it as your only control. InjecAgent coverage of 26% means short tool-call injections mostly get through. Keep permissions narrow, require confirmation for irreversible actions, and treat tool output as untrusted regardless of any score. The authors themselves describe RAP-ID as a complementary layer.

## References

- Yang, Y., Peng, L., He, Y., Yu, Y., Wu, Z. and Shi, Y. (2026). [RAP-ID: Mechanistic Prompt Injection Detection via Impostor Behavior Analysis](https://aclanthology.org/2026.findings-acl.738/). Findings of ACL 2026, pages 15008–15019.
- [Prompt Injection in Agents: Attack Surfaces, Real Exploits, and Defenses That Work](/blog/machine-learning/ai-agent/prompt-injection-in-agents)
- [Speculative Probing: Turning the Draft Head Into a Cheap LLM Monitor](/blog/paper-reading/ai-safety/speculative-probing-llm-monitoring-at-speculative-decoding-cost)
- [Pressure-Testing Deception Probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of)
