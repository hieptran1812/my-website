---
title: "ArcticSwarm: Deferring Early Consensus in Multi-Agent Research"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How ArcticSwarm decides which agents may read a shared board and checks candidates before answering, and what its own tables say about the size of each effect."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "deep-research", "blackboard", "early-consensus", "verification", "browsecomp", "arcticswarm"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "ArcticSwarm: Deferring Early Consensus in Long-Horizon Multi-Agent Research"
  authors: "Soyoung Yoon et al."
  venue: "arXiv 2026 preprint (v2, not peer reviewed)"
  url: "https://arxiv.org/abs/2609.01870"
---

> [!tldr]
> - **Claim.** Research agents that read each other's findings too early lock onto the first plausible answer. ArcticSwarm lets selected search tasks write to a shared board without reading it, then checks candidates before the team commits.
> - **Headline.** 82.6% on BrowseComp-Plus with Qwen 3.5-27B, against 70.6% for a MiroFlow rerun and 62.5% for a majority vote at the same token budget.
> - **Ablations.** Removing the read restriction costs 3.8 points. Removing the checking stack costs 5.9 points, but that variant also uses 0.23x the tokens.
> - **Watch out.** "A wrong first candidate is kept in 32.2% of runs" is a share of the runs that started wrong. By the judge, the harm is 6.5% of runs without the gate against 5.1% with it.
> - **Status.** arXiv preprint 2609.01870v2 by authors from Seoul National University and Snowflake AI Research. Not peer reviewed.

## The problem: search has no unit test

When a swarm of agents writes code, something outside the agents can settle arguments. You sample many solutions, run the tests, and keep one that passes. Long-horizon web search has nothing like that. A question such as "find the co-founder and CEO of a company founded in 2016 whose technical co-founder discovered a particular vulnerability" has many clues, and no program says whether a name satisfies all of them.

Teams then fall back on agreement, and the paper argues that both common forms of agreement fail.

The first is **independent runs plus a vote**. It protects diversity, but a vote can only choose among answers some run already produced. The runs also tend to search alike: the authors measure a mean Jaccard overlap (shared documents divided by all documents) of 0.178 between pairs of single-agent runs. A standard correction for correlated samples shows what that costs:

$$
N_{\text{eff}} = \frac{N}{1 + (N-1)\,\bar{J}}
$$

Here $N$ is the number of runs, $\bar{J}$ is the mean pairwise overlap, and $N_{\text{eff}}$ is roughly how many independent runs the pool is worth. With $N = 20$ and $\bar{J} = 0.178$ you get about ${4.6}$. I would read this as a rough guide, since document overlap is not the same thing as error correlation.

The second is **full communication**. Agents post findings, everyone reads, and one early candidate shapes the next search queries. Nobody tests the alternatives because nobody is looking for them any more. The paper calls this *early consensus*. It is the research-agent cousin of what [full visibility does to coding swarms](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely), where a shared leaderboard herds agents onto one program lineage.

The two failures point in opposite directions. You need peers' evidence to check a candidate, and you need to not see it while you are still looking.

## The idea: two gates on one bulletin board

ArcticSwarm routes all communication through one Bulletin Board System (BBS). An **orchestrator** (a language model that plans and delegates but never searches) splits the question into tasks. **Subagents** run them, up to 16 over the life of a question. A **harness**, plain Python with no model in the loop, spawns agents and edits which tools they can call.

![Figure 2 from Yoon et al. (2026): the orchestrator sets each task's access mode, isolation tasks post without reading, and candidates pass a self-check, a board check and an answer check](/imgs/blogs/arcticswarm-deferring-early-consensus-fig1.webp)

The *gathering gate* controls when a task may read the board. The *integration gate* checks a candidate before it spreads or becomes the answer. Both exist to delay the moment a team agrees.

## The gathering gate: write freely, read selectively

**The problem it solves.** A search agent that sees "the answer is probably X" starts typing X into its queries.

**The intuition.** Think of detectives who drop notes into a shared evidence box but may not open it until their own lead is run down.

**The mechanism.** Every task $t$ gets an access mode $m(t)$, chosen by the orchestrator when it creates the task. In *collaboration* mode the agent can read and post. In *isolation* mode the harness deletes the `read_bbs` tool and stops injecting board posts into the prompt, while `post_to_bbs` stays.

$$
\text{inputs}(t) =
\begin{cases}
\{\text{task text},\ \text{task status},\ \text{own history}\} & m(t) = \text{isolation} \\
\{\text{task text},\ \text{task status},\ \text{own history},\ \text{board}\} & m(t) = \text{collaboration}
\end{cases}
$$

The mode belongs to the task, not the agent, so the orchestrator can open an isolated search at any point. In the three main executions it marked 62.0% of browsing tasks as isolated (11,022 of 17,771).

![An isolation-mode agent can pin notes to the board but cannot read them, while task status and task text still reach it](/imgs/blogs/arcticswarm-deferring-early-consensus-1.webp)

**The isolation is partial, and the appendix says so.** Three channels survive the gate. An agent reused from an earlier task keeps its history, although 98.3% of isolated browsing tasks started on a fresh agent. The orchestrator reads the board and writes the task text, and 14.8% of isolated task announcements name a candidate already posted. And the isolated agent's prompt still shows the task board, including each running task's latest tool input. A peer's latest search query can easily contain its candidate's name. The paper does not measure how often that happens.

So the gate is best described as "no direct reading of posts", not "no influence from peers". That still changes behaviour, as the next figure shows.

**A worked example.** Take ten subagents. The paper counts distinct retrieved passages across the first $N$ browsing subagents of a question, and compares that with $N$ independent single-agent runs. At $N = 10$ the gated swarm has covered 804 passages, the independent pool 362, and the swarm without the gate 618.

![Figure 5 from Yoon et al. (2026): distinct retrieved passages against number of search paths, for the gated swarm, the ungated swarm and two pools of independent runs](/imgs/blogs/arcticswarm-deferring-early-consensus-fig3.webp)

The gated swarm beats the independent pool, which isolation alone cannot explain since pool members are fully isolated. The orchestrator hands different constraint groups to different tasks, so the gain is planning plus isolation. The gap between 804 and 618 is the part attributable to the gate within this design. Coverage is also not accuracy: it shows the swarm looked in more places, not that it looked in the right ones.

**When it breaks.** Isolation costs time and duplicated reading. Median wall-clock per question is 104.4 minutes with the gate and 79.1 without it. If your question has one obvious path, isolation buys repeated work.

An adaptive-versus-fixed schedule comparison (79.33 against 77.00) ran only on the 100 development questions, so it says little about the orchestrator's judgment.

## The integration gate: three checks before the team commits

**The problem it solves.** Teams that answer wrongly have often already retrieved the right answer. In a GPT-5 run on live-web BrowseComp, the reference answer shows up in the trajectory for 58% of wrong cases. That figure comes from a string probe for distinctive name tokens, so it means the text was present, not that any agent recognised it as a candidate.

**The intuition.** Peer review that can send a paper back for more experiments, not only reject it.

**The mechanism.**

1. **Self-check.** Before a browsing task completes, a separate model call scores the candidate against each constraint and returns up to three queries for the gaps. The loop runs at most four rounds.
2. **Board check.** Reviewers reply to a candidate with `CHALLENGE` (a named constraint fails), `ALTERNATIVE` (a different candidate) or `VERIFIED`. A *builder* is a subagent that did search tasks and reviews while idle, carrying its own trajectory. A *dedicated reviewer* never searches. A challenge lets the orchestrator request the missing evidence.
3. **Answer check.** The harness hides the report tool until a condition holds, so no amount of model confidence can submit an answer early.

The report condition is written out in the appendix:

$$
\text{Unlock} \iff \text{Quiesced} \wedge G_A \wedge G_B
$$

$$
G_A \equiv (n_b \ge 1 \wedge n_d \ge 1) \vee \tau \vee \rho \ge 2, \qquad
G_B \equiv \exists t \in T : \text{Alt}(t) \vee \tau \vee \sigma
$$

Quiesced means all tasks are finished and all agents idle. $n_b$ and $n_d$ count distinct builders and dedicated reviewers that posted `VERIFIED`. $T$ is the task board and $\text{Alt}(t)$ flags an alternative-candidate task. $\tau$ means a 300 second wait expired, $\rho$ counts rounds spent spawning missing reviewers, and $\sigma$ means an alternative sweep was already posted once.

![The report tool opens with a builder verdict, a dedicated reviewer verdict and an alternative search, or after a wait turns those conditions advisory](/imgs/blogs/arcticswarm-deferring-early-consensus-4.webp)

Read the disjunctions carefully. $\tau$ alone satisfies both halves, so the lock is soft: it delays an answer, it does not forbid an unverified one. That is a sensible termination guarantee. The worked example in the paper's Figure 7 passes this way, with the dedicated reviewer never posting `VERIFIED`. I could not find a count of how many of the 830 questions were answered under a degraded gate, which is the number I would most want.

After the report, a post-answer check tests the answer against every constraint and may grant one more orchestrator turn. It fired on 99.88% of questions. In 76.87% of cases the orchestrator resubmitted unchanged (81.56% accuracy), and in 23.01% it acted on the alert (85.86%). The two groups were not randomly assigned, so the gap is not the causal value of acting.

The paper also shows accuracy rising sharply with verifier verdicts and with alternative tasks in GPT-5 runs. These are correlations: questions where support can be found are easier questions.

## What happens to the first candidate

The most direct test of early consensus follows each run from the first candidate posted on the board to the final answer: 830 questions, three executions, 2,490 runs per arm.

![Figure 6 from Yoon et al. (2026): outcomes of 2,490 runs per arm split by whether the first board candidate matched the reference](/imgs/blogs/arcticswarm-deferring-early-consensus-fig2.webp)

Runs that started right stayed right almost always: 98.4% with the gate and 98.6% without. Among runs that started wrong, the ungated swarm kept the candidate 258 times out of 802 (32.2%), and the gated swarm 201 times out of 902 (22.3%). Switching to a correct answer rose from 44.8% to 54.1%.

**The wording around this number is wrong in one place.** The introduction says that when agents can always read the board, "about one in three teams keeps a wrong first candidate as its final answer". The abstract says teams keep it "in 32.2% of runs". The figure shows that 32.2% is a share of the 802 runs whose first candidate was wrong. As a share of all teams it is

$$
\frac{258}{2490} \approx 10.4\% \quad\text{(no gate)}, \qquad
\frac{201}{2490} \approx 8.1\% \quad\text{(gate)}
$$

"Wrong" here also means a string mismatch with the reference after normalisation. Table 23 reports a second version, judged by the benchmark's judge model: runs that end on the first candidate and are wrong are **6.5% without the gate and 5.1% with it**, a paired difference of 1.4 points (95% CI 0.2 to 2.6).

![The same kept-candidate counts drawn against two denominators: the runs that started wrong, and all runs](/imgs/blogs/arcticswarm-deferring-early-consensus-2.webp)

The two versions can be reconciled, roughly. In Table 23, runs that keep their first candidate contribute 62.0 accuracy points without the gate, while the 1,448 that started right by string match are only 58.2 points. So about 3.8 points, roughly 96 runs, were marked "wrong first, kept" and then judged correct. The same arithmetic with the gate gives roughly 74 runs. That is more than a third of the "kept wrong" candidates, presumably acceptable answers in another spelling. This reconciliation is my own derivation from the paper's counts, not something the authors state. The authors' own spot check also shows the parser is imperfect: 49 of 60 extractions were clean candidates.

The direction of the effect survives. Its size is modest, and Table 23 also shows where the accuracy goes:

| Runs that ... | No gathering gate | ArcticSwarm |
| --- | --- | --- |
| keep the first candidate | 62.0 pts | 60.1 pts |
| switch away from it | 14.9 pts | 20.4 pts |
| had no parsed candidate | 1.8 pts | 2.1 pts |

The gate adds 5.5 points through switching and gives back 1.9 through keeping. Note too that the gated swarm starts wrong more often (902 runs against 802), with a first candidate that arrives later (median 1,982 seconds against 1,497). "Started wrong" therefore selects a different set of runs in each arm, so the 32.2 against 22.3 comparison is not a like-for-like test on the same situations.

## Results

The controlled study uses all 830 BrowseComp-Plus questions, a fixed corpus of about 100K documents, Qwen 3.5-27B, and a 20,000 second budget per question. Accuracy is the mean of three executions.

| Method | Accuracy | Tokens vs ArcticSwarm |
| --- | --- | --- |
| ArcticSwarm | 82.6 ± 0.5 | 1x |
| no gathering gate | 78.8 ± 1.0 | 0.94x |
| no integration gate | 76.6 ± 0.4 | 0.23x |
| neither gate | 74.5 ± 0.8 | 0.20x |
| single agent | 48.4 ± 1.0 | 0.05x |
| majority of 20 single agents | 62.5 | 1x |
| majority of 36 MiroFlow single agents | 63.2 | 0.99x |
| Duo (leader plus auditor) | 66.1 ± 1.3 | 0.31x |
| direct messaging | 61.9 ± 0.7 | 1.14x |

![Accuracy against relative token use for the paper's configurations, with the gate ablations far apart on the token axis](/imgs/blogs/arcticswarm-deferring-early-consensus-3.webp)

The gathering-gate ablation is the clean one: nearly the same tokens, one switch flipped, 3.8 points, significant after Holm correction for multiple comparisons.

The integration-gate ablation is not matched on compute. Removing it drops tokens per question from 24.86M to 5.73M. The authors' answer is a majority vote over their three no-gate executions, which uses 0.69x the tokens of one full run and reaches 79.9%, 2.7 points below 82.6%. That helps, but it is still not equal budget.

The stage teardown is also worth reading. Removing the answer check costs 2.2 points (this step also changes the orchestrator prompt), removing the board check a further 0.8, which is not significant, and removing the self-check a further 3.0. The most distinctive component, peer review on the board, is the one the data support least, although the teardown is cumulative and order matters.

Against other systems, ArcticSwarm reaches 88.3% with GPT-5 and 80.0% with Sonnet 4.5 on BrowseComp-Plus, over published scores of 72.9% and 67.2%. Those published numbers come from a model system card with a different harness, and the paper notes that such baselines typically use a stronger embedding model, while ArcticSwarm adds an internal reranker. The MiroFlow rerun is the fairer comparison: same model, tools and limits, 70.6 ± 3.7 against 82.6. On live-web BrowseComp the GPT-5 result is 73.6% against published scores of 54.9% for GPT-5 and 63.4% for MiroFlow, a single run that the authors themselves label a system-level comparison.

## What is strong, what is weak

**Strong.** The study runs the full benchmark three times per arm and reports paired confidence intervals. It discloses that the answer check was designed by looking at the first 100 questions, and reports the other 730 separately (83.0%, with both gate effects intact). The baseline vote is matched on tokens, which is what makes the comparison informative. And on the 174 questions that none of 20 single-agent runs solved, the swarm is right in 41.0% of its runs, something no vote over those runs could do.

**Weak or unsupported.**

- The text says "structured coordination, not agent count" drives the gain over other communication designs, but Duo (0.31x tokens) and the single agent (0.05x) are not budget matched.
- The system is expensive: 24.86M tokens and a median 104 minutes per question, against about 1.25M tokens for one single-agent run.
- What is missing is an ablation that closes the side channels: hide peers' tool inputs and filter candidate names from task text, then measure again. Without it we do not know whether stronger isolation helps more, or whether the leak was carrying useful information.
- A second missing ablation removes the integration gate while holding tokens fixed by giving the variant more search.

**What would change my mind.** I currently believe the read restriction helps a little, and that an unknown part of the checking stack's gain is simply more work. If the integration gate still beat an equal-token variant with no gate by about 5 points, I would credit the structure of the checks and not their compute. If the 3.8 point gathering effect vanished when the orchestrator was forbidden from naming candidates, I would credit task design instead of isolation.

## Takeaways for your own agent team

The cheapest idea here is separating write permission from read permission. An agent can publish everything while reading nothing, so the orchestrator still sees all evidence and peers are not fed it directly. It takes a tool-table edit, not a new model.

Then audit what else reaches the "isolated" agent: status lines, task descriptions, shared caches, reused context. The same applies to other shared workspaces, such as [STORM's](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration). Finally, make your finishing condition a harness rule rather than a prompt instruction, give it a timeout, and log every time the timeout is what let the answer through. For a wider map of the ways these teams break, see [why multi-agent systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast).

## References

- Soyoung Yoon, Boyi Liu, Yite Wang, Ruofan Wu, Canwen Xu, Nikki Lijing Kuang, Seung-won Hwang, Yuxiong He, Zhewei Yao. *ArcticSwarm: Deferring Early Consensus in Long-Horizon Multi-Agent Research.* arXiv:2609.01870v2, preprint, not peer reviewed. [https://arxiv.org/abs/2609.01870](https://arxiv.org/abs/2609.01870)
- Code: [https://github.com/Snowflake-AI-Research/ArcticSwarm](https://github.com/Snowflake-AI-Research/ArcticSwarm)
- Related posts: [Full Visibility Makes Agent Swarms Converge Prematurely](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely), [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting), [STORM](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration)
