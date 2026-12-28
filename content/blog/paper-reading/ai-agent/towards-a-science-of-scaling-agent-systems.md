---
title: "Towards a Science of Scaling Agent Systems: When More Agents Help, and What 17.2x Really Measures"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "A close reading of the 260-configuration study of multi-agent scaling: what holds up, why the famous 17.2x is not a task error ratio, and what the authors' released data changes."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "scaling", "error-amplification", "evaluation", "llm"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
image: ""
excerpt: "When does adding agents help? A 260-configuration study, checked against its own tables and released data."
paper:
  title: "Towards a Science of Scaling Agent Systems"
  authors: "Yubin Kim, Ken Gu, Chanwoo Park, et al. (Google Research, Google DeepMind, MIT)"
  venue: "Nature Machine Intelligence 2026, published as 'Capable language models can outgrow the benefits of collaboration' (arXiv preprint v3 analyzed here)"
  url: "https://arxiv.org/abs/2512.08296"
---

> [!tldr]
> - **Claim:** whether several LLM agents beat one depends on the task and on how the agents are wired. Relative changes run from +80.8% on financial analysis to −70.0% on Minecraft planning.
> - **Most robust result:** the stronger the single agent already is on a task, the less a team adds. The paper puts the turning point near 45% accuracy.
> - **The famous number:** "independent agents amplify errors 17.2x" is a trace-level overhead measure. On task failure rates the same architecture sits near 1.2x.
> - **Where it is weak:** "matched compute" is loosely specified, several regression terms cannot be identified, and the authors' own released code scores architecture selection at 23 of 52 under a strict holdout, against the 87% in the preprint.

## 1. The question, and why it is hard to answer

A single LLM agent runs one loop: read the history, pick a tool call, read the result, repeat. A multi-agent system runs several and passes messages between them, trading parallel search and mutual checking against fragmented context.

Earlier comparisons mixed up too many things at once, with different prompts, tools and budgets on each side. This paper tries to hold those fixed and vary only two things: the wiring and the model. The grid is five architectures, nine models from three families (OpenAI, Google, Anthropic) and six agentic benchmarks. Two benchmarks drop one retired model, which gives $4 \times 9 \times 5 + 2 \times 8 \times 5 = 260$ configurations.

The preprint first appeared in December 2025 and reached v3 in April 2026. It has since been published in *Nature Machine Intelligence* (volume 8, pages 1157 to 1172, July 2026) under a different title. Everything below reads the v3 PDF. I confirmed the journal record through Crossref and the authors' repository, but I could not retrieve the journal text, so it may differ from what follows.

## 2. The five wirings

**The problem.** "Multi-agent" is not one thing. If a team wins or loses, you want to know which property of the team did it.

**The mechanism.** The paper's configurations are:

| Architecture | Who talks to whom | How the answer is formed |
| --- | --- | --- |
| Single agent (SAS) | nobody | one loop, up to 10 iterations |
| Independent | workers to aggregator only | 3 agents, outputs concatenated, no cross-checking |
| Decentralized | all to all | 3 agents, 3 debate rounds, consensus |
| Centralized | orchestrator and workers | 1 orchestrator, 3 workers, up to 5 rounds |
| Hybrid | orchestrator plus peer links | centralized with a limited peer phase |

Independent is deliberately crippled: its aggregator does not compare answers or vote. That isolates parallel exploration from error correction, but it also means Independent is not the majority-vote ensemble many readers will picture.

**The six tasks.** BrowseComp-Plus (web research), Finance Agent (analyst questions), PlanCraft (Minecraft crafting plans), WorkBench (business tool use with 16 tools), SWE-bench Verified (GitHub issues) and Terminal-Bench (command-line tasks). The last two use only 20 instances each, and the authors report bootstrap intervals of about ±20 points per cell.

![Figure 2 of Kim et al.: success-rate distributions for the five architectures on six agentic benchmarks, with relative change against the single agent.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-fig1.webp)

*Figure 2 from the paper. Each box spans the models in that cell, and the percentages compare mean success with the single agent.*

The headline metric is relative change in mean success:

$$
\Delta = \frac{\bar{P}_{\text{MAS}} - \bar{P}_{\text{SAS}}}{\bar{P}_{\text{SAS}}} \times 100\%
$$

where $\bar{P}$ is success rate averaged over models. For centralized teams on Finance Agent, $\Delta = (0.631 - 0.349)/0.349 = +80.8\%$. For independent agents on PlanCraft, $\Delta = (0.170 - 0.568)/0.568 = -70.1\%$, which the paper rounds to −70.0%.

**Why it works, and when it breaks.** A finance question separates into news, filings and operations, which can be researched in parallel. A crafting plan is a chain where each step depends on the state left by the last, so splitting it manufactures subtasks that are not there.

### A check on the SWE-bench and Terminal-Bench means

The paper says these two benchmarks use 8 models. Its appendix Table 16, however, lists nine rows, including Gemini 3 Flash, a model the paper otherwise treats as held out. The quoted single-agent means reproduce only with all nine rows:

| Single-agent mean | 9 rows (as quoted) | 8 rows (the stated design) |
| --- | --- | --- |
| SWE-bench Verified | 470 / 9 = 52.2% | 390 / 8 = 48.8% |
| Terminal-Bench | 310 / 9 = 34.4% | 250 / 8 = 31.3% |

The 260-row data file in the authors' repository excludes Gemini 3 Flash, and it gives the eight-model values. Independent then changes by −12.8% on SWE-bench (not −14.9%) and +6.0% on Terminal-Bench (not +1.7%). The qualitative picture survives.

## 3. Coordination metrics, and the budget they sit on

**The problem.** A label such as "hybrid" explains nothing. The authors want numbers that describe what coordination costs.

**The mechanism.** They measure turns $T$ (reasoning and response exchanges) and derive:

$$
O = \frac{T_{\text{MAS}} - T_{\text{SAS}}}{T_{\text{SAS}}} \times 100\%, \qquad E_c = \frac{S}{T / T_{\text{SAS}}}
$$

Here $O$ is coordination overhead, $S$ is success rate and $E_c$ is efficiency, success discounted by how many times more turns were spent. Message density $c$ counts inter-agent messages per turn, and redundancy $R$ is the mean cosine similarity between agents' outputs.

![Table 5 of Kim et al.: success rate, turns, overhead, message density, redundancy, efficiency, error amplification and success per thousand tokens for five architectures.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-fig2.webp)

*Table 5 from the paper. These are one set of values per architecture, applied to every benchmark and model.*

**Worked example.** Hybrid averages 44.3 turns against 7.2 for the single agent, so $O = (44.3 - 7.2)/7.2 = 515\%$ and $E_c = 0.452 / (44.3/7.2) = 0.073$, matching the table's 0.074. The overheads and efficiencies all recompute to within rounding.

One column does not. "Success per 1K tokens" is 67.7 for the single agent, while Table 5 also says trials average 4,800 tokens. A success rate of 0.466 over 4.8 thousand tokens is about 0.097 successes per thousand. I could not reconcile the two.

### What "matched compute" means here

The paper says total reasoning tokens were matched at a mean of 4,800 per trial. If so, more turns means thinner turns: about 667 tokens per turn for the single agent and 108 for hybrid.

![One token budget of 4,800 tokens sliced into 7.2, 11.4, 26.1, 27.7 and 44.3 turns for the five architectures.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-3.webp)

This is the paper's mechanism for tool-heavy failure. But the implementation appendix caps the single agent at 10 iterations, while centralized teams may run $3 \times 3 \times 5 = 45$ worker iterations and decentralized teams $3 \times 3 \times 3 = 27$. The PDF does not show how a token cap was enforced, so read "matched" as an aim I could not verify.

The paper also fits $T = 2.72\,(n + 0.5)^{1.724}$ for team size $n$, with $R^2 = 0.974$. The formula gives 5.5 turns at $n = 1$, where 7.2 were measured, and 23.6 at $n = 3$, where the measured architectures range from 11.4 to 44.3.

## 4. Error amplification: two metrics with one name

This is the part most often quoted and most often misread.

**The problem.** When one agent in a team is wrong, does the system catch it or pass it on?

**The mechanism and math.** Section 3.1 of the paper defines two factors. The task-level one is simple:

$$
A_e^{\text{task}} = \frac{E_{\text{MAS}}}{E_{\text{SAS}}}, \qquad E = 1 - P
$$

A value above 1 means the team fails more tasks than one agent. The trace-level factor $A_e^{\text{trace}}$ is described only in words: it "measures how much extra computational work arises from inter-agent coordination failures, estimated from execution-trace token analysis". The PDF gives no formula for it.

The released script `error_amplification_analysis.py` fills the gap:

$$
A_e^{\text{trace}} = \frac{\text{overhead tokens}(\text{architecture})}{\text{overhead tokens}(\text{single agent})}
$$

Its notes say overhead tokens cover re-planning turns, failed-tool retries and inter-agent error messages, normalized per successful task, and that the four values were estimated once from a sample of traced runs. The script stores them as hard-coded constants. I did not find code that derives them from logs.

So 17.2x says that independent teams spend about 17 times as many non-productive tokens as a single agent. It does not say they make 17 times as many mistakes.

**Worked example.** Take 100 tasks and the success rates in Table 5. The single agent fails about 53. Independent agents fail 63. The ratio is $0.630 / 0.534 = 1.18$. If 17.2x were a failure ratio, the team would fail $17.2 \times 53 = 912$ tasks out of 100.

![Two grids of 100 tasks: the single agent fails 53, independent agents fail 63, a ratio of 1.18 and nowhere near 17.2.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-2.webp)

I also computed the task-level factor cell by cell from the released 260-row file, dividing each team's failure rate by the single-agent failure rate for the same model and benchmark, then averaging 52 ratios per architecture:

| Architecture | Task-level, mean | Task-level, median | Trace-level (Table 5) |
| --- | --- | --- | --- |
| Independent | 1.26 | 1.21 | 17.2 |
| Centralized | 1.12 | 1.02 | 4.4 |
| Hybrid | 1.08 | 1.00 | 5.1 |
| Decentralized | 1.07 | 1.00 | 7.8 |

![Grouped bars comparing task-level and trace-level error amplification for four architectures against a single-agent baseline of 1.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-1.webp)

The ordering changes. Independent is worst on both, so the warning against unchecked parallel agents stands. But centralized is best on the trace metric and second worst on mean task failures. The sentence "centralized coordination contains errors best" is true of wasted tokens, not of final answers in this data. The preprint itself says task-level values are about 1.1 to 1.3, which is easy to miss next to the large numbers in the introduction.

Averages also hide the task. On Finance Agent every team architecture has a factor below 0.70 (errors suppressed). On PlanCraft every one is above 1.5.

Google's own [research blog post](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/) describes the measure as the rate at which one agent's mistake propagates to the final result. That is the reading the released definition does not support.

## 5. The scaling equation

**The problem.** Given a new task, can you predict which wiring wins without trying all five?

**The math.** Success $P$ is fitted by ordinary least squares on standardized features:

$$
P = \beta_0 + \sum_{j \in \text{main}} \beta_j x_j + \sum_{(j,k) \in \text{pairs}} \beta_{jk}\, x_j x_k + \varepsilon
$$

The main features $x_j$ are centered model intelligence $I$ and its square, $\log(1+T_{\text{tools}})$, $\log(1+n_a)$ for agent count, the single-agent baseline $P_{SA}$, and five coordination metrics: $\log(1+O)$, $c$, $R$, $E_c$ and $\log(1+A_e^{\text{trace}})$. Nine interaction pairs bring the total to 20 coefficients. The terms that matter:

| Term | Coefficient | Naive $p$ | Cluster-robust $p$ | Plain reading |
| --- | --- | --- | --- | --- |
| $P_{SA}$ | +0.250 | 0.001 | 0.004 | easier tasks score higher |
| $P_{SA} \times \log(1+n_a)$ | −0.236 | 0.004 | 0.105 | strong baselines gain less from agents |
| $E_c \times$ tools | −0.096 | 0.002 | 0.205 | tool-rich tasks punish inefficiency |
| $\log(1+$ tools$)$ | +0.166 | below 0.001 | 0.172 | more tools, higher score in this sample |
| $\log(1+A_e^{\text{trace}})$ | +0.014 | 0.658 | not reported | no detectable effect |

Cross-validated $R^2$ is 0.373 (standard deviation 0.170 across five folds), or 0.413 if the public intelligence index is replaced by each model's own average single-agent score.

Note the last row: trace-level amplification has no significant effect in the paper's own regression.

**Where it breaks.** Three problems are visible from the paper's tables.

First, the five coordination metrics take one value per architecture. Five architectures can span at most four independent directions around the intercept, so those five main effects, plus the agent-count term, cannot be separately identified. Their coefficients and large $p$-values say little about which mechanism matters. The released code confirms the mapping from architecture to constants.

Second, the model comparison table claims the full model has the best AIC. Lower AIC is better, and the listed values are −238.8, −243.2, −242.0 and −236.3 in order of growing complexity. The full model has the worst of the four. Its cross-validated $R^2$ beats the 4-parameter baseline by 0.373 − 0.360 = 0.013, small next to the 0.170 fold spread.

Third, six benchmarks means six clusters. Under cluster-robust errors only the baseline term and the error-by-baseline term survive (the prose in section 4.5 says only the former, while Table 14 lists both). The paper also works an example of $0.024 \times 0.50 \times 4 = 0.048$ for redundancy, plugging raw values into a standardized coefficient, which it warns against on the preceding page.

## 6. The 45% rule and architecture selection

**The mechanism.** Setting the combined effect of agent count to zero gives the point where adding agents stops paying:

$$
P_{SA}^{*} = -\frac{\hat{\beta}_{\log(1+n_a)}}{\hat{\beta}_{P_{SA} \times \log(1+n_a)}} = \frac{0.040}{0.236} = 0.170
$$

This is in standardized units; the paper converts it to a raw accuracy of about 0.45. The numerator coefficient has $p = 0.487$, so the location of the crossing is much less certain than the negative slope.

**Worked example.** On PlanCraft the single agent averages 0.568, above the line, and all four teams lose. On Finance Agent it averages 0.349, below the line, and all four gain. Terminal-Bench, also below the line at about a third, is a counterexample for most wirings. The authors' threshold script reports that the sign matches in 15 of 16 SWE-bench and Terminal-Bench pairs if you score the best of the four teams, and 13 of 16 if you score their mean. The preprint quotes 94%, which is the generous convention.

**Selection accuracy.** The preprint says the equation picks the best architecture for 87% of held-out configurations, without stating the holdout protocol. The repository now includes a stricter test: remove a whole benchmark and model pair (all five architectures), refit, and choose. Counting its 52 released decisions:

| Selection rule | Correct | Accuracy |
| --- | --- | --- |
| Best mean architecture on the same benchmark | 27 / 52 | 51.9% |
| Scaling equation, single-agent score supplied | 23 / 52 | 44.2% |
| Always use one agent | 22 / 52 | 42.3% |

![Three rows of 52 decisions: the equation gets 23 right, the per-benchmark average rule 27, and always using one agent 22.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-4.webp)

Chance for five options is about 20%, so the equation carries signal. It does not beat a lookup of what usually wins on that benchmark. I counted these from the released decision file and did not rerun the fit. This protocol differs from whatever produced 87%, so it is a robustness result, not a refutation of that figure's arithmetic.

## 7. What happens with bigger teams and mixed teams

![Figure 5 of Kim et al.: accuracy against number of agents from 1 to 9 for two Gemini models under centralized and decentralized coordination.](/imgs/blogs/towards-a-science-of-scaling-agent-systems-fig3.webp)

*Figure 5 from the paper. Two models and two architectures, with the single agent as the dashed line.*

The team-size sweep shows gains that flatten or reverse at model-dependent sizes, on two Gemini models only.

Mixing strong and weak models in one family does not rescue centralized teams: all seven mixed centralized setups in Table 12 score below the strong model's homogeneous team. Decentralized mixes move by −6 to +6 points. One inconsistency: the Figure 4 caption says a Claude team with a weak orchestrator and strong workers (0.42) beats the homogeneous strong team (0.32) by 31%, while Table 12 lists that same setup at 0.01 below it. I would not build on the heterogeneity claim until those agree.

## 8. Critique

**What is strong.** Wiring, model and task are crossed, the task-dependence matches mechanism, and the authors publish per-configuration data plus a selection test harsher than their preprint's claim.

**What is weak.** One implementation per architecture, an Independent design with no vote, constant coordination metrics, 20-instance benchmarks, and a trace metric that shares a name with a task metric.

**The missing ablation.** A single agent given the same total token and iteration budget as the teams, with self-verification, on the same tasks. Without it, "coordination helped" and "more effort helped" are hard to separate, especially on Finance Agent. Nearby work on [debate versus voting](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting) finds that much of a debate system's gain can come from the vote itself.

**What would change my mind** about the equation: a pre-registered holdout of entire benchmarks where it picks the best architecture clearly more often than the per-benchmark average rule, with coordination metrics measured per run instead of per architecture. About 17.2x: a published per-trace derivation showing that overhead tokens track wrong final answers.

**For practitioners.** Measure your single agent first. If it already does well, or the task is a chain of dependent steps, stay with it. If the task splits into independent threads, try a centralized or debating team and compare task failure rates on your own data. The [MAST failure taxonomy](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) covers why teams fail, and [evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration) looks at learning the wiring.

## References

1. Kim et al., [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296), arXiv:2512.08296v3, 2026.
2. Kim et al., [Capable language models can outgrow the benefits of collaboration](https://doi.org/10.1038/s42256-026-01268-y), Nature Machine Intelligence 8, 1157–1172, 2026 (journal text not consulted).
3. Authors' code and data: [github.com/ybkim95/agent-scaling](https://github.com/ybkim95/agent-scaling), read at commit a7d3890.
4. Google Research blog, [Towards a science of scaling agent systems](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/), January 2026.
5. [Why do multi-agent LLM systems fail?](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
6. [Debate or vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting)
