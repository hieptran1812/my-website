---
title: "Why Do Multi-Agent LLM Systems Fail? Reading MAST and Its Failure Data"
date: "2026-12-28"
description: "What the 14-mode MAST taxonomy measures, how far its LLM judge can be trusted, and which of the paper's numbers survive a recount."
tags: ["paper-reading", "agent", "multi-agent-systems", "mast", "llm-evaluation", "llm-as-a-judge", "failure-analysis", "verification"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Why Do Multi-Agent LLM Systems Fail?"
  authors: "Mert Cemri, Melissa Z. Pan, Shuyi Yang et al."
  venue: "NeurIPS 2025 Track on Datasets and Benchmarks (arXiv v3, 26 Oct 2025)"
  url: "https://arxiv.org/abs/2503.13657"
---

> [!tldr]
> - **Claim.** Multi-agent LLM systems (MAS) fail in recurring, nameable ways. The authors define 14 failure modes in 3 categories (the taxonomy is called MAST) and release 1,642 annotated execution traces (MAST-Data).
> - **Why it matters.** "The agent team failed" is not actionable. "Agent B knew the input format and never said it" is.
> - **Most useful result.** No category dominates: system design 44.2%, inter-agent misalignment 32.3%, task verification 23.5% of the reported failure labels.
> - **Where to be careful.** Most labels come from an o1 judge. Its agreement with humans is good but not tight, and one appendix chart shows the opposite of what the accompanying text says.

A multi-agent system is a set of LLM agents, each with its own prompt and conversation state, coordinated by some orchestration logic. A software team is the usual picture: one agent plans, one writes code, one reviews. The promise is decomposition and cross-checking. The paper opens on the gap between that promise and practice: on the benchmarks it tested, popular open-source frameworks fail between 41.0% and 86.7% of tasks.

![Figure 5 from Cemri et al. (2025): success and failure rates of six multi-agent frameworks, each on its own benchmark](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-fig2.webp)

Each system runs on a different benchmark, so the bars are not a ranking (and the introduction says "7" frameworks while the figure shows six). The question is what goes wrong inside the losing runs.

## 1. A failure you can point at

Start with one trace segment the paper shows (its Figure 3). A supervisor agent asks a phone agent to do something in a phone app. The phone agent has read the API documentation, which says the username is a phone number. The supervisor supplies an email address as the username. The login fails, the phone agent reports that the credentials are incorrect, and it never says what format was expected. The supervisor never asks.

![A lane diagram of the phone login exchange: the phone agent knows the username must be a phone number and never says so](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-1.webp)

Nothing here is a reasoning error in the usual sense. Each message is locally sensible. The defect lives between the agents: one holds a fact the other needs, and it does not travel. MAST calls this failure mode 2.4, *information withholding*.

If your only metric is task success, this run looks identical to one where the model simply could not solve the problem.

## 2. How the taxonomy was built

The method is **Grounded Theory**, from qualitative social science: read the data first, tag what you see, and stop when new traces stop producing new tags.

In the paper, six expert annotators applied this to 150 traces from five frameworks (HyperAgent, AppWorld, AG2, ChatDev, MetaGPT) on programming and math tasks. The traces average over 15,000 lines of text, and the authors report more than 20 hours of annotation per expert for this stage.

A list of observations is not yet a usable taxonomy, because two people must apply it the same way. So three annotators labelled 5 traces per round, argued out disagreements, and edited the definitions: adding, merging and removing modes. After three rounds (15 traces) they report Cohen's kappa of 0.88.

### What kappa measures

Raw agreement is misleading when one answer is common. If a failure mode appears in 1 trace in 10, two annotators who always say "absent" agree perfectly and have detected nothing. Kappa subtracts the agreement you would get by chance:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Here $p_o$ is the observed fraction of decisions on which the raters agree, and $p_e$ is the fraction they would agree on if each said "present" at their own base rate, independently of the trace. A value of 0 means chance, 1 means perfect.

For two raters and a yes/no decision with "yes" rates $a$ and $b$:

$$
p_e = ab + (1-a)(1-b)
$$

With $a = b = 0.1$, chance alone gives $p_e = 0.01 + 0.81 = 0.82$. An observed agreement of 0.95 then means $\kappa = 0.13 / 0.18 = 0.72$, not 0.95.

The limit of the 0.88 figure is its size. It comes from 15 traces, and the rounds that produced it were also the rounds in which definitions were being rewritten. A separate round on two unseen systems (OpenManus and Magentic-One, on the MMLU and GAIA benchmarks) gave 0.79, which is the more honest estimate of how the definitions transfer.

## 3. The 14 modes

![Figure 1 from Cemri et al. (2025): the MAST taxonomy, with each mode's share and the execution stages it spans](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-fig1.webp)

**Category 1, system design issues (44.2%).** These surface during execution but often trace back to choices made before it: roles, prompts, state handling.

| Mode | Name | Share | Plain version |
|---|---|---|---|
| 1.1 | Disobey task specification | 11.8% | Ignores a stated requirement |
| 1.2 | Disobey role specification | 1.5% | Acts like a different agent |
| 1.3 | Step repetition | 15.7% | Redoes finished work |
| 1.4 | Loss of conversation history | 2.8% | Context is truncated and state rolls back |
| 1.5 | Unaware of termination conditions | 12.4% | Does not know it should stop |

**Category 2, inter-agent misalignment (32.3%).**

| Mode | Name | Share | Plain version |
|---|---|---|---|
| 2.1 | Conversation reset | 2.2% | Restarts and loses progress |
| 2.2 | Fail to ask for clarification | 6.8% | Guesses instead of asking |
| 2.3 | Task derailment | 7.4% | Drifts off the goal |
| 2.4 | Information withholding | 0.8% | Holds a fact another agent needs |
| 2.5 | Ignored other agent's input | 1.9% | Receives advice and drops it |
| 2.6 | Reasoning-action mismatch | 13.2% | Says one thing, does another |

**Category 3, task verification (23.5%).**

| Mode | Name | Share | Plain version |
|---|---|---|---|
| 3.1 | Premature termination | 6.2% | Stops before the goal is met |
| 3.2 | No or incomplete verification | 8.2% | Skips checks |
| 3.3 | Incorrect verification | 9.1% | Checks, and passes something wrong |

I recomputed the category totals from the figure: $11.8+1.5+15.7+2.8+12.4 = 44.2$, then 32.3, then 23.5. The three sum to exactly 100.0. That matters for interpretation. The caption calls these numbers "prevalence" over 1,642 traces, but shares that sum to 100 are shares of *failure labels*, not the fraction of traces exhibiting each mode (my inference; the paper does not give the label count). "15.7%" means about one label in six is step repetition. It does not mean one run in six repeats steps.

Two smaller bookkeeping notes. The text gives mode 2.4 as 0.85% where the figure says 0.80%. And Figure 2, the pipeline diagram, still embeds an older set of percentages (37.17, 31.41, 31.41) that disagree with Figure 1, so quote Figure 1.

The authors draw three insights. Better system design can improve results with the same model. Better message protocols alone do not fix misalignment, because agents fail to model what each other needs. And verification needs several levels: many verifiers checked only that code compiles, so a generated chess program passed while breaking the rules at runtime.

## 4. Scaling annotation with an LLM judge

Hand-labelling 1,600 long traces is not feasible, so the authors prompt OpenAI's o1 with the trace, the MAST definitions and a few human-labelled examples, and ask which modes are present. Their Table 2:

| Judge | Accuracy | Recall | Precision | F1 | Kappa |
|---|---|---|---|---|---|
| o1, zero-shot | 0.89 | 0.62 | 0.68 | 0.64 | 0.58 |
| o1, few-shot | 0.94 | 0.77 | 0.833 | 0.80 | 0.77 |

**Precision** is the fraction of the judge's "present" calls that humans agree with. **Recall** is the fraction of human-found failures the judge also finds.

The paper does not report how often a mode is present, but accuracy, recall and precision pin it down. Let $\pi$ be that base rate, $R$ recall and $P$ precision. Errors are misses plus false alarms:

$$
1 - \text{accuracy} = \pi (1-R) + \pi R \, \frac{1-P}{P}
$$

With the few-shot row, $0.06 = \pi (0.23 + 0.154)$, so $\pi \approx 0.156$. Scaled to 1,000 yes/no decisions, that gives the picture below. It is my reconstruction from rounded numbers, so treat each cell as approximate.

![The few-shot judge's confusion matrix per 1,000 decisions, reconstructed from the paper's rounded precision, recall and accuracy](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-2.webp)

The counts are 120 agreed failures, 36 misses, 24 false alarms and 820 agreed non-failures. Chance agreement is about 0.745, so kappa is $(0.94 - 0.745)/(1 - 0.745) \approx 0.765$, consistent with the reported 0.77.

The practical reading: 94% accuracy is mostly the easy "not present" cells. Of the failures a human would mark, the judge misses nearly one in four. Of the ones it marks, one in six is disputed. That is usable for comparing large distributions and shaky for adjudicating one trace. It also says nothing per mode, and a rare mode such as 2.4 could be much worse than the average.

API cost is modest: the seven per-trace figures in Table 9 average $1.79.

## 5. What is in the dataset

The 1,642 traces are three blocks. I re-added Table 1: 210 traces (30 each from seven framework setups) have human-checked outcomes plus human and LLM annotation; 700 ProgramDev-v2 traces (seven setups of 100) are LLM-annotated; and 732 traces from AG2 and Magentic-One have human-checked outcomes and LLM labels. $210 + 700 + 732 = 1642$, which matches.

So the headline distribution is overwhelmingly a judge's distribution. The human-annotated release, MAST-Data-human, is small: the introduction says 21 traces.

### Model and architecture comparisons

The 100-trace blocks allow a like-for-like comparison, since the 100 tasks are the same. I added up the category counts in the paper's Figure 9 and Table 6 and divided by 100.

![Failure labels per trace for ChatDev and MetaGPT under three models, split into the three categories](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-4.webp)

| 100 traces each | FC1 | FC2 | FC3 | Labels per trace |
|---|---|---|---|---|
| ChatDev, GPT-4o | 118 | 116 | 30 | 2.64 |
| MetaGPT, GPT-4o | 38 | 47 | 77 | 1.62 |
| ChatDev, Qwen2.5-Coder-32B | 230 | 34 | 29 | 2.93 |
| MetaGPT, Qwen2.5-Coder-32B | 51 | 32 | 130 | 2.13 |
| ChatDev, CodeLlama-7B | 361 | 279 | 161 | 8.01 |
| MetaGPT, CodeLlama-7B | 304 | 139 | 137 | 5.80 |

Under all three models, MetaGPT collects fewer labels than ChatDev, but not uniformly. With GPT-4o it has 68% fewer FC1 and 59% fewer FC2 labels, and 2.57 times as many FC3 labels. The paper phrases the last as "1.56x more", which is the excess $(77-30)/30$, not the ratio. A framework can trade one failure category for another, and a single success rate hides the trade.

Model choice moves the numbers too. Inside MetaGPT, GPT-4o has 38 FC1 labels against 63 for Claude 3.7 Sonnet, 39.7% fewer.

## 6. Do the labels predict failure?

If the taxonomy captures what breaks runs, failed runs should carry more labels than successful ones. The appendix splits the 30-trace ChatDev and MetaGPT sets by outcome (Table 7). The percentages resolve to group sizes of 10 successes and 20 failures for ChatDev, and 12 and 18 for MetaGPT, which matches the success rates in Figure 5.

Converting back to counts, ChatDev averages 1.00 labels per successful run and 1.35 per failed run; MetaGPT averages 1.08 and 1.33. The direction is right and the gap is small. Successful runs are far from failure-free.

The authors also say modes 1.5 and 2.4 appear "almost exclusively in failed runs" and are likely critical. They appear in no successful run, but the evidence is 4 labels for mode 1.5 and 2 for mode 2.4, across 38 failed runs. That is a hypothesis to test, not a severity ranking.

A second table has a plain conflict. Table 8 runs AG2 with GPT-4o on three benchmarks and reports labels per trace. The text says GSM has far fewer inter-agent misalignment failures, but the table gives GSM 1.33 for that category, the *highest* of the three (MMLU 1.01, Olympiad 1.21). GSM's totals are still the lowest (2.23 against 2.67 and 3.07), so the broader "harder benchmarks fail more" reading holds.

## 7. The intervention studies

The test of a diagnostic tool is whether acting on it helps. The paper tries two kinds of change on two systems: better prompts, and a new agent topology.

For ChatDev the prompt change enforces hierarchy (only the superior agent may close a conversation) and sharpens the reviewer role. The topology change turns the one-pass pipeline (a directed acyclic graph) into a loop that ends only when the CTO agent confirms the reviews are satisfied, with an iteration cap.

![ChatDev on 32 tasks: 8 solved at baseline, 11 with improved prompts, 13 with the cyclic topology](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-3.webp)

| Configuration | AG2, GSM-Plus, GPT-4 | AG2, GSM-Plus, GPT-4o | ChatDev, ProgramDev-v0 | ChatDev, HumanEval |
|---|---|---|---|---|
| Baseline | 84.75 ± 1.94 | 84.25 ± 1.86 | 25.0 | 89.6 |
| Improved prompt | 89.75 ± 1.44 | 89.00 ± 1.38 | 34.4 | 90.3 |
| New topology | 85.50 ± 1.18 | 88.83 ± 1.51 | 40.6 | 91.5 |

AG2 results use six repetitions. With GPT-4o both changes are reported significant (Wilcoxon p = 0.03); with GPT-4 the new topology's 0.75-point gain is not (p = 0.4).

The ChatDev headlines need unpacking. ProgramDev-v0 has 32 tasks, so 25.0%, 34.4% and 40.6% are 8, 11 and 13 solved. "+9.4%" is 3 extra tasks and "+15.6%" is 5. These are percentage points; relative to the baseline the first is a 37.5% gain. I ran an unpaired Fisher exact test on 8/32 against 13/32 and got p of about 0.29 (8 against 11 gives about 0.58). A paired test would be better but needs per-task outcomes the paper does not print. With no repetitions reported, these two gains are suggestive only.

The attribution also drifts. The main text credits +15.6% to adding a high-level objective verification step on ProgramDev. The appendix table credits it to the new topology, on ProgramDev-v0.

### The chart that disagrees with the text

The appendix also uses MAST to measure what each intervention did to failure counts, and says both interventions "cause a decrease" across the failure modes.

![Figure 10 from Cemri et al. (2025): AG2 failure counts before and after the two interventions, where the prompt intervention bars exceed the original](/imgs/blogs/why-do-multi-agent-llm-systems-fail-mast-fig3.webp)

For AG2 the printed bar labels say otherwise for the prompt change. System design goes 625 to 687, misalignment 692 to 796, verification 305 to 335. The total rises from 1,622 to 1,818, up 12.1%, while Table 5 says the same prompt change *raised* accuracy. The topology change falls to 462, down 71.5%. For ChatDev (Figure 11, mistitled "AG2" in the image) both changes do reduce totals: 1,080 to 951 and 900.

I cannot tell from the paper whether this is a plotting error, swapped legend entries, or a real effect of the judge labelling longer, verification-heavy transcripts more often. The per-mode bars in both figures are also strangely flat, with rare modes such as 2.4 counted about as often as common ones, unlike Figure 1. Until that is explained, I would not use these two figures as evidence either way.

## 8. Using MAST on your own system

The released annotator ships as a Python package, `agentdash`. Before trusting it, hand-label a few dozen of your own traces and measure its agreement per mode. Report labels per trace for passing and failing runs separately, and rerun each intervention several times. For fixes, start with cheap structural ones: give the verifier something executable to check, write explicit stop conditions, and require agents to state expected input formats when they report a failure.

## 9. Critique

**Strong.** The taxonomy is built from traces rather than from intuition, the definitions were stress-tested between annotators, and they carried over to two unseen systems with little loss. Releasing traces and the annotator makes the claims checkable, which is how problems like the ones above can be found at all.

**Weaker.**
- Labels are not causes. A mode tells you what was observed, not which change would have prevented it.
- Modes overlap. The appendix reports correlations up to 0.63 between modes (1.4 and 2.1), and the authors themselves warn that an automated judge may conflate modes with similar symptoms.
- The corpus leans on coding and math with 2024 and 2025 models. The shares could look quite different for long-horizon research or tool-heavy agents.
- There is no single-agent control. The taxonomy cannot say how many of these failures are caused by having several agents. Step repetition, task derailment and missing verification happen to solo agents too.

That last gap is the ablation I most want: the same tasks and model, single agent against multi-agent, labelled with the same judge. **What would change my mind** about "system design is the primary lever": if swapping in a stronger model, with prompts and topology frozen, removed most FC1 and FC2 labels across several frameworks. The CodeLlama rows already show how much a weak model can add. The other direction matters as much: a controlled, repeated intervention study where fixing the targeted mode reliably raises success on hundreds of tasks would turn MAST from a good vocabulary into a proven diagnostic.

## References

- Mert Cemri, Melissa Z. Pan, Shuyi Yang, et al. [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657). NeurIPS 2025 Track on Datasets and Benchmarks, arXiv:2503.13657v3.
- Code and annotator: [github.com/multi-agent-systems-failure-taxonomy/MAST](https://github.com/multi-agent-systems-failure-taxonomy/MAST)
- Dataset: [huggingface.co/datasets/mcemri/MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data)
- Sibling posts: [scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), [evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration), [latent collaboration](/blog/paper-reading/ai-agent/latent-collaboration-in-multi-agent-systems)
