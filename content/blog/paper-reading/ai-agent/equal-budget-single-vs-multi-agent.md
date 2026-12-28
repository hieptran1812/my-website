---
title: "Single agent or multi-agent at equal budget: what three 2026 audits actually show"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "Tran and Kiela, The Illusion of Multi-Agent Advantage, and PACE all say multi-agent gains fade under fair compute. Their own tables say where that holds and where it does not."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "evaluation", "test-time-compute", "self-consistency", "debate"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets; The Illusion of Multi-Agent Advantage; PACE: More Agents, More Samples, or More Thinking?"
  authors: "Tran and Kiela; Jwalapuram et al.; Mohammadabadi"
  venue: "arXiv 2026 preprints (not peer reviewed)"
  url: "https://arxiv.org/abs/2604.02460"
---

> [!tldr]
> - **Claim.** When a single model gets the same compute as a team of agents, the team usually stops winning. Three 2026 papers test this in three different ways.
> - **Surprise.** In PACE, 53 of 123 multi-agent "wins" over a greedy single pass vanish once the baseline is allowed to vote over several samples.
> - **Counter-evidence.** The same papers contain multi-agent wins: under corrupted context, with hand-designed pipelines, on split evidence, and in cells their summaries pass over.
> - **Status.** All three are arXiv preprints and none is peer reviewed (Tran and Kiela is marked "under review").

## Why the comparison is hard

A **multi-agent system** (MAS) splits a task across several language model calls that pass messages: a planner and workers, or debaters and a judge. A **single-agent system** (SAS) lets one model instance do the reasoning. MAS papers often report higher accuracy. The catch is that a MAS also spends more: more calls, more tokens, more independent attempts.

Think of two students sitting the same exam. One gets one hour. The other gets five hours and four friends to talk with. If the second scores higher, you cannot say the friends caused it. Extra time alone might have.

The three papers each remove part of that confound:

| Paper | What is held fair | Scope |
| --- | --- | --- |
| [Tran and Kiela](https://arxiv.org/abs/2604.02460) | Cap on thinking tokens | Two multi-hop QA sets, 3 model families, 5 MAS designs |
| [Jwalapuram et al.](https://arxiv.org/abs/2606.13003) | Strong sampled baseline, dollar cost reported | 6 automatically generated MAS frameworks |
| [Mohammadabadi, PACE](https://arxiv.org/abs/2611.17610) | Resource direction rules, measured tokens | Re-audit of 9 studies plus one controlled test |

The key baseline in all of this is **self-consistency** (CoT-SC): run the same chain-of-thought prompt $k$ times and take the majority answer. It has no communication at all.

## Tran and Kiela: cap the thinking tokens

### The argument from information theory

The paper starts with the data processing inequality: processing a signal cannot add information about the thing you care about. Let $Y$ be the correct answer, $C$ the full context one agent sees, and $M = g(C)$ the messages agents pass around. Because $M$ is produced from $C$,

$$
I(Y; C) \ge I(Y; M) \quad\Longleftrightarrow\quad H(Y \mid M) \ge H(Y \mid C)
$$

where $I$ is mutual information and $H$ is conditional entropy (leftover uncertainty). In words: a summary of a document cannot tell you more about the answer than the document does.

This is correct and narrower than it looks. It bounds the best possible predictor that reads $C$ against the best one that reads only $M$. A real model is not the best possible predictor, and the inequality says nothing about token budgets. The authors say so themselves. If the single agent uses only a degraded context $\tilde{C}_\alpha$ (corruption level $\alpha$), the guarantee $I(Y;C) \ge I(Y;M_\alpha)$ does not imply $I(Y;\tilde{C}_\alpha) \ge I(Y;M_\alpha)$. That gap is where a multi-step pipeline could help.

### The measurement

Each system gets a global thinking budget $B$ from 100 to 10,000 tokens, split across its agents. The datasets are FRAMES and MuSiQue (4-hop questions only), graded by an LLM judge. The five MAS designs are sequential, subtask-parallel, parallel roles, debate and ensemble.

Averaged over the eight dataset and model rows of their Table 1, the single agent trails at 100 tokens and leads from 500 on.

![Line chart of average accuracy against thinking budget for the single agent, sequential MAS and debate MAS](/imgs/blogs/equal-budget-single-vs-multi-agent-2.webp)

At a 1,000-token budget the averages are 0.418 for the single agent, 0.388 for debate and 0.379 for sequential. At 100 tokens they are 0.290, 0.370 and 0.364. The authors say 100 tokens produces no useful reasoning trace "for either approach". That is hard to square with their own row for Gemini-2.5-Pro on FRAMES: sequential scores 0.654 at 100 tokens against 0.368 for the single agent, close to what it scores at 10,000 (0.691). A budget that small was probably not binding on that API.

The paper admits this problem for Gemini: the reported thought count can be several times the visible text (4.7 times in one Flash example), and at matched requested budgets the sequential pipeline produced more visible thought than the single agent (693 against 390 proxy tokens at 1,000 on Pro MuSiQue).

The budget is also a cap, not a matched spend. On DeepSeek-R1-70B, MuSiQue, 10,000 tokens, debate used 2,506 thinking tokens on average and the single agent used 724. The single agent still scored higher (0.417 against 0.360). That direction is the convincing one: the baseline won while spending less.

### Where their own table breaks the headline

The abstract says single agents "consistently match or outperform" MAS. On Gemini-2.5-Pro MuSiQue at 1,000 tokens, debate scores 0.444 with a 95% interval of [0.430, 0.456]. The single agent scores 0.413 [0.397, 0.420], and the longer-thinking single variant scores 0.414 [0.383, 0.421]. Neither interval overlaps debate's. Debate also beats the plain single agent on that model and dataset at every budget in the table. (One cell there is internally impossible: the 10,000-token debate accuracy of 0.458 lies below its own interval of [0.461, 0.477].)

### The degradation experiment cuts the other way

The authors then corrupt the context on MuSiQue with Qwen3-30B at a fixed 1,000 tokens, by deleting, masking or replacing tokens, or by adding distractor sentences.

![Figure 3 from Tran and Kiela: accuracy of single agent and sequential MAS as context corruption rises](/imgs/blogs/equal-budget-single-vs-multi-agent-fig1.webp)

*Figure 3 from Tran and Kiela (arXiv 2604.02460). Blue is the single agent, orange is sequential MAS.*

Under masking and substitution, sequential overtakes the single agent at the heaviest level. Under substitution at $\alpha = 0.7$ the single agent falls to about 0.20 while sequential holds near 0.22 (read from the plot). Deletion and distractors never flip the order at the heavy end. The crossover exists, in one model, one dataset and one budget.

## Jwalapuram et al.: automatic MAS against a voting baseline

The second paper tests six frameworks that design or route their own agent teams: DyLAN, MAS-Zero, ADAS, AFlow, MaAS and MAS-Orchestra. The backbones are GPT-4o, GPT-5, GPT-OSS-120B and Gemini-2.5-Pro, on GPQA-Diamond, HLE-Math, SWE-Bench Lite and BrowseComp-Plus. The baseline is a 5-sample majority vote.

![Figure 2 from Jwalapuram et al.: cost against accuracy for every framework, model and benchmark](/imgs/blogs/equal-budget-single-vs-multi-agent-fig2.webp)

*Figure 2 from "The Illusion of Multi-Agent Advantage" (arXiv 2606.13003). Cost in dollars is on a log axis. Squares are CoT-SC.*

The headline is that CoT-SC "consistently outperforms automated MAS frameworks across all benchmarks", often at under 10% of the cost. The cost half holds up. On GPT-4o GPQA-Diamond, AFlow costs 130.90 dollars against 12.60 for CoT-SC and scores 52.01% against 54.61%. MAS-Zero costs 259.80 dollars and scores 43.37%.

The "all benchmarks" half does not survive their Table 4. I counted every automated MAS cell against the CoT-SC row of the same model and benchmark.

![Grid of 86 squares, one per automated MAS run, coloured when it beat the CoT-SC row](/imgs/blogs/equal-budget-single-vs-multi-agent-3.webp)

*My count from Table 4 of Jwalapuram et al. It compares mean accuracy only, ignoring cost and error bars.*

21 of 86 cells score higher than CoT-SC. The split is lopsided: 20 of 46 on GPQA-Diamond and HLE-Math, 1 of 40 on SWE-Bench Lite and BrowseComp-Plus. Many margins are within noise, and several runs are single-seed. Some are not small: MaAS on Gemini-2.5-Pro HLE-Math scores 34.52% against 26.19%. DyLAN on GPT-OSS GPQA-Diamond scores 75.70% against 71.48% and is also cheaper (0.90 against 1.90 dollars), even though the text says MAS gives no consistent gain for that model.

So the defensible version is narrower. On the two agentic benchmarks, the ones that need tools and multi-step search, voting beats the generated teams almost without exception. On the two static QA benchmarks the picture is mixed.

One detail favors the authors. The Table 4 caption says the CoT and CoT-SC rows report "the best observed score across MAS system entries". That makes the baseline a maximum over several runs, which tilts the comparison toward the single agent. A reader should treat small CoT-SC leads as soft.

### The synthetic task and the expert pipeline

Critics say standard benchmarks give teams nothing to parallelize. So the authors built SMFR, a synthetic financial reasoning task where each investor's history can be processed independently inside a long haystack of price tables. Automatic MAS still rarely beat CoT-SC. But a hand-built pipeline did.

| Model, SMFR | CoT-SC | Expert-MAS | Cost, CoT-SC and Expert |
| --- | --- | --- | --- |
| GPT-4o | 22.11% | 22.56% | 169.50 and 245.13 dollars |
| GPT-OSS-120B | 26.13% | 36.14% | 14.60 and 5.19 dollars |
| GPT-5 | 56.97% | 96.51% | 478.40 and 554.82 dollars |

This is the strongest pro-team number in any of the three papers, at a cost ratio of 1.16 on GPT-5. Note what it contains: Python code dispatches the sub-agents in parallel and computes the final comparison. The CoT-SC arm has no such code. The result shows that decomposition plus deterministic execution can be very strong on a task built for it. It does not isolate the value of agents talking to each other.

The paper also reports why generated teams underdeliver. DyLAN agents reach unanimous consensus in about 70% of GPT-4o cases and over 90% of GPT-5 cases. Half (7 of 14) of AFlow's final workflows just repeat one custom prompt three times and aggregate, which is self-consistency under another name. The [MAST failure taxonomy](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) looks at the same systems from the trace side.

## PACE: make the resource claim explicit

PACE (Parity-Aware Compute Evaluation) is a single-author paper that proposes rules. A system's resources form a vector of six parts:

$$
R = \langle R_{\text{reason}}, R_{\text{token}}, R_{\text{cost}}, R_{\text{lat}}, R_{\text{sample}}, R_{\text{sys}} \rangle
$$

These are thinking tokens, total tokens, money, latency, number of independent samples, and system access such as tools. The rule is directional. To **credit** a gain, the baseline must have used at least as much of each declared resource. To **rule out** a gain, it is enough that a baseline using no more did as well.

### How many samples equal one debate?

This is the most useful formula in the three papers. Take $K$ agents debating for $T$ rounds, where each call costs $c_p$ prompt tokens plus $\ell$ completion tokens and agents read their peers' previous answers. The number of independent samples with the same token total is

$$
k_{\text{tok}} = KT + (T-1)\,K(K-1)\,r, \qquad r = \frac{\ell}{c_p + \ell}
$$

$KT$ counts the calls. The second term is the price of rereading peers: $r$ is the share of one sample's cost that a single peer message adds. With $K=5$ and $T=3$, that is $15 + 40r$ samples. PACE measures about 22 samples for vanilla debate on MMLU-Pro (19,571 tokens at 874 per sample), so $r \approx 0.18$ on my back-solve. Comparing such a debate with a 5-sample vote hands it more than four times the baseline's tokens.

![Bar chart of tokens per item for greedy decoding, five draws, a sixteen-sample pool and a debate](/imgs/blogs/equal-budget-single-vs-multi-agent-1.webp)

### The re-audit of nine studies

Across 72 baseline cells that report both a greedy and a sampled baseline, switching to the sampled one lowers the multi-agent difference by 0.036 on average, negative in 64 cells. The identity behind it is

$$
(p_{\text{MAS}} - p_{\text{sampled}}) - (p_{\text{MAS}} - p_{\text{greedy}}) = p_{\text{greedy}} - p_{\text{sampled}}
$$

where each $p$ is accuracy. The multi-agent term cancels, so this gap measures only how much voting beats a single pass. It is exactly the margin a greedy-only paper gets for free.

Of 123 pairs where MAS beat greedy, 53 become ties or losses against the sampled baseline. Only 15 of those 53 had an original lead larger than 1.96 standard errors, so most of those wins were inside noise already.

Pooled over sampled and budget-matched comparisons, the mean difference is $-0.042$ in favor of the baseline, and all eight such study means are negative. Against resource-matched baselines alone it is smaller, $-0.012$. The one study that compares Pareto fronts at comparable compute (Wunderlich et al.) comes out $+0.020$ for teams.

Read the fine print before quoting the pooled number. The corpus is not a systematic review: six of nine studies are skeptical audits, and one paper supplies 180 of 516 configurations. Heterogeneity is very high ($I^2 = 93\%$) and the 95% prediction interval for a new study is $[-0.515, +0.125]$ in log odds, which includes real gains. "All eight negative" also depends on a choice: drop Tran's sequential arm and that study's mean moves from $-0.007$ to $+0.002$. For the decay-with-capability side of this story, see [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), one of the nine.

### The controlled test

The new experiment uses one small open model, llama3.1:8b, and prices each strategy against the voting curve at its own token count.

![Figure 3 from PACE: debate and mixture-of-agents against the self-consistency token frontier](/imgs/blogs/equal-budget-single-vs-multi-agent-fig3.webp)

*Figure 3 from PACE (arXiv 2611.17610). Panel (a) shared evidence, (b) split evidence, (c) why debate trails.*

On MMLU-Pro (250 items), five-agent debate scores 0.567 against 0.581 for a cheaper 16-sample pool. The gap to the frontier is $-0.015$ [$-0.065$, $+0.035$], which rules out advantages above 3.5 points but does not show the two are equal. Mixture-of-agents trails by $-0.072$ [$-0.118$, $-0.028$]. Debate also ends unanimous and wrong on 16.4% of items against 2.4% for five independent draws, so agreement is a poor confidence signal. That echoes [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting).

The split-evidence task is where communication should win: five agents each hold part of the clues. Debate does beat split-view voting by $+0.073$. The rest of the numbers deflate it.

![Bar chart of accuracy on the split-evidence task, with debate far below a single call that sees all evidence](/imgs/blogs/equal-budget-single-vs-multi-agent-4.webp)

Debate scores 0.182. A placebo debate, where peer messages come from unrelated items, scores 0.248, and random guessing on four choices is 0.250. One greedy call with all the evidence scores 0.925 at 777 tokens. Against a stricter envelope estimator the $+0.073$ shrinks to $+0.035$ with an interval that includes zero. This model could not integrate partitioned evidence, so the test says little about what a stronger model would do.

## Putting the three together

| Situation | What the evidence shows | How firm |
| --- | --- | --- |
| Shared context, multi-hop QA, open models | Single agent wins or ties, often spending less | Fairly firm |
| Automated MAS frameworks on coding and browsing | Voting beats them in 39 of 40 cells | Fairly firm |
| Static QA with strong backbones | Mixed, several teams above voting | Unsettled |
| Heavily corrupted context | Sequential pipeline overtakes | One model, one dataset |
| Task built for parallel decomposition | Expert pipeline far ahead | One synthetic task, with code |
| Split private evidence | Debate beats split voting, not placebo | Unsettled |
| Large tool-using tasks, context isolation, verifiers | Not tested by PACE, barely by the others | No verdict |

The last row matters most for practitioners. PACE lists split evidence, external verifiers and models that make different errors as candidate settings for real coordination gains, and says they are not established. Nothing here tests long-horizon teams that isolate context across tool-heavy subtasks. Studies such as [matched-budget checks on self-improvement claims](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget) show the same accounting problem elsewhere.

## Critique

**What is strong.** Tran and Kiela report budgets, intervals and their own API accounting problem. Jwalapuram et al. publish full cost tables, which is why the summary can be checked at all. PACE turns "match compute" into a rule with a direction, and separates message content from extra context with a placebo arm.

**What is weak.** The budgets are caps or post hoc costs, not matched spend. None of the three tests a current frontier model on long agentic tasks at matched tokens. Summary sentences run ahead of the tables in both of the first two papers. PACE's confirmatory experiment rests on an 8B model, and its pooled estimate on a corpus picked with a skeptical tilt.

**The missing ablation.** Run the expert pipeline, the voting baseline with the same code execution, and one long-context single call, all at the same measured tokens. That would split decomposition from tooling from communication.

**What would change my mind.** A preregistered study on a tool-using task where a team beats a single agent given equal or more tokens, the same tools and verifier, with a placebo-message arm showing the content matters. A gain that survives all three would be a coordination effect.

## What to do with this

Before believing a multi-agent number, ask four things. What did the baseline get to spend? Did it vote over samples? Did both arms get the same tools and verifier? Does the gap exceed the noise? If you run your own comparison, the cheapest start is to vote over the agents' first-round answers, which costs no extra calls.

## References

- Dat Tran and Douwe Kiela. [Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets](https://arxiv.org/abs/2604.02460). arXiv preprint, not peer reviewed.
- Prathyusha Jwalapuram et al. [The Illusion of Multi-Agent Advantage](https://arxiv.org/abs/2606.13003). arXiv preprint, not peer reviewed. Project page: [multi-agent-eval.github.io](https://multi-agent-eval.github.io/).
- Seyed Mahmoud Sajjadi Mohammadabadi. [PACE: More Agents, More Samples, or More Thinking?](https://arxiv.org/abs/2611.17610). arXiv preprint, not peer reviewed. Code: [github.com/mahmoudsajjadi/pace](https://github.com/mahmoudsajjadi/pace).
- [Why Do Multi-Agent LLM Systems Fail?](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
- [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting)
- [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems)
