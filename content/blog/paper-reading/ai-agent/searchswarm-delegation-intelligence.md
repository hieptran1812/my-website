---
title: "SearchSwarm: Training an Agent to Write Briefs Before It Delegates"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "A close reading of SearchSwarm: the delegation harness, the trajectories it turns into training data, and where the paper's claims outrun its own tables."
tags: ["paper-reading", "agent", "ai-agent", "deep-research", "multi-agent", "delegation", "context-management", "searchswarm", "supervised-fine-tuning"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
image: ""
excerpt: "A 30B model learns to hand work to fresh copies of itself. The brief format is the interesting part, and the paper's own showcase brief does not fully follow it."
paper:
  title: "SearchSwarm: Towards Delegation Intelligence in Agentic LLMs for Long-Horizon Deep Research"
  authors: "Xiaochong Lan, Quan Chen, Kun Tao et al. (Tsinghua, Peking University, Ant Group, Renmin University)"
  venue: "arXiv preprint 2606.09730v2 (not peer reviewed)"
  url: "https://arxiv.org/abs/2606.09730"
---

> [!tldr]
> - **Claim.** A main agent can manage a long research task by handing sub-tasks to fresh copies of itself, if it learns to write a good brief and to check the cited report that comes back.
> - **Method.** A prompt-and-tool harness elicits that behavior, then the successful trajectories become supervised fine-tuning data for a 30B-A3B model.
> - **Headline.** SearchSwarm-30B-A3B scores 68.1 on BrowseComp and 73.3 on BrowseComp-ZH, the best reported at its size.
> - **Surprise.** The untrained base model, given the same harness, never calls the delegation tool once.
> - **Caveats.** The margin over the previous best 30B model on BrowseComp is 0.2 points, token cost is never reported, and several sentences in the paper do not match its own figures.
> - **Status.** An arXiv preprint (version 2, dated 9 August 2026), not peer reviewed.

## 1. The problem: a context window that fills with search results

Imagine a research question with seven clues. To resolve one clue you might run ten searches and open six pages. Each page dumps thousands of tokens into the model's context.

The usual fixes are passive: truncate old tool outputs, keep only the last few rounds, or summarize past a length threshold. All of them wait until the budget is nearly gone and then discard by a fixed rule.

The alternative is delegation. The main agent hands a bounded sub-task to a subagent with its own empty context. The subagent does the searching, and only a short report comes back. The paper calls the ability to do this well **delegation intelligence**: deciding how to split a task, when to delegate, what to say, and how to fold the answers back in.

Three budgets make this concrete. The main agent gets a 128K-token window, each subagent gets 64K, and each turn generates at most 8K. The arithmetic below is illustrative (the paper does not report it): three sub-tasks that each burn 40K of page text would fill 120K of a 128K window if done inline. Delegated, each 40K stays in a subagent window, and the main agent pays for three briefs plus three reports of perhaps 2K each.

![Illustrative token budget: doing three sub-tasks inline nearly fills the main window, delegating leaves only short reports in it](/imgs/blogs/searchswarm-delegation-intelligence-2.webp)

## 2. The mechanism: a delegation call as a function

The setup is a standard ReAct loop (reason, act, observe). A trajectory on question $q$ is

$$H_T = \big(q, (\tau_0, a_0, o_0), \ldots, (\tau_T, a_T, o_T), y\big)$$

where $\tau_t$ is the model's thought at step $t$, $a_t$ is a tool call, $o_t$ is what the environment returns, and $y$ is the final answer. Delegation is just one more action, $a_t = \texttt{call\_sub\_agent}(b)$, where $b$ is the **brief**. It triggers a separate trajectory:

$$H^{\text{sub}} = \big(b, (\tau^s_0, a^s_0, o^s_0), \ldots, (\tau^s_S, a^s_S, o^s_S), r\big), \qquad o_t = r$$

The subagent sees $b$ and nothing else. None of the main history $H_{t-1}$ crosses over. When it finishes, the report $r$ becomes the main agent's observation, and everything in between disappears from view.

![Paper Figure 2: the main agent, its harness rules, parallel subagents, and the execution flow of one session, from Lan et al. (2026)](/imgs/blogs/searchswarm-delegation-intelligence-fig1.webp)

Two structural choices matter. Subagents get the same search, page-visit, scholar and Python tools as the main agent but no `call_sub_agent`, so the tree is exactly one level deep. And the subagents are the same model in fresh contexts, not a second model. The authors argue this makes SearchSwarm a single-agent context-management method, and they compare it on equal footing with models that truncate or summarize. That is reasonable for accuracy. It says nothing about compute, a point I return to below.

## 3. The harness: four rules in a system prompt

The harness is the tool set plus two system prompts, one per role. Both are printed in full in the paper's appendix. It has four rules.

**Delegate the expensive, shallow work.** Multi-step information gathering costs many tokens and little thought: "it can take many turns to surface a single fact". The main agent is told to hand that off and to do it itself only when the job takes a few steps.

**Brief like you are onboarding a colleague.** This is the core rule. The intuition is the difference between "look up the contractor" and a proper handover. A bare instruction makes the subagent search aimlessly or re-confirm facts the main agent already holds. The required content is:

- the sub-task,
- why it matters to the overall question,
- what is already established,
- what remains uncertain,
- which leads were tried or ruled out, and
- what result to send back.

The tool schema adds a detail a practitioner should copy: the call has a `prompt` field and a `goal` field, and the schema states that the subagent sees only `prompt`. The `goal` is a label for reading the reply.

![Only the brief crosses the wall into the subagent's context, and only a cited report comes back](/imgs/blogs/searchswarm-delegation-intelligence-1.webp)

**Keep the judgment.** Subagents gather evidence and test specific hypotheses. The main agent alone picks the direction, adjudicates conflicting reports and decides when to stop. The prompt is blunt: "Do not let subagent reports substitute for your own judgment."

**Require citations in reports.** The main agent cannot see the subagent's steps, so an uncited report is indistinguishable from a hallucination. Every important claim carries a numbered link to a URL the subagent actually saw.

A worked brief makes the difference visible. Take the illustrative task "check whether company X led the joint venture". A thin brief stops there. A full one reads: "We are identifying a motorway from seven clues. Candidate is Y. We have confirmed the opening date and funding split. Unconfirmed: whether X led both ventures, which is the only link for clue 5. Do not re-search the opening date. Return the membership of each venture with a source for the lead role." My intuition is that the few extra tokens prevent redundant searching; the paper does not ablate it.

## 4. From harness to weights

A harness only changes behavior if the model follows the prompt. The paper's sharpest observation is that its base model does not. Applying the harness to Tongyi DeepResearch-30B-A3B without training, the authors report that the model "never invokes the call_sub_agent tool". That is the case for training.

The recipe has four steps.

1. **Queries** come from two open datasets, RedSearcher and OpenSeeker.
2. **Collection** runs the harness in two configurations. In one, a single model plays both roles and both sets of trajectories are kept. In the other, a stronger main agent is paired with a weaker subagent, and only the main trajectories are kept. The reasoning is nice: unreliable helpers force the boss to decompose more carefully and verify more.
3. **Filtering** keeps main trajectories with correct final answers, keeps subagent trajectories only when the parent was correct, downsamples very short subagent runs, and drops repeated identical calls, fabricated citations and web access attempted through Python.
4. **Fine-tuning** is plain next-token prediction with the environment masked out.

The loss on one trajectory is

$$\mathcal{L} = -\sum_{t=1}^{T} \sum_{j=1}^{|a_t|} \log p_\theta\!\left(a_t^{(j)} \mid a_t^{(<j)}, \tau_{<t}\right)$$

Here $a_t$ is the model's output at step $t$ (thinking plus tool calls), $a_t^{(j)}$ is its $j$-th token, and $\tau_{<t} = (a_1, o_1, \ldots, a_{t-1}, o_{t-1})$ is everything before it.

Only model tokens are scored. Page text and returned reports sit in the context but earn no loss. So in a main trajectory the brief is a training target, because it is something the model wrote, while the report is just input. In a subagent trajectory the report is the target and the brief is input. The same data teaches both sides of the channel.

![Which tokens are trained on: model-written thoughts, briefs and answers carry loss, returned reports and pages are masked](/imgs/blogs/searchswarm-delegation-intelligence-4.webp)

The fine-tune starts from Tongyi DeepResearch-30B-A3B with batch size 128 and a cosine learning rate from 5e-5 down to 1e-6. The paper does not report how many trajectories were kept, how many epochs were run, or which model served as the stronger or weaker agent during collection. Without those, the recipe cannot be rebuilt from the text alone. The abstract says the harness, weights and data "will" be released, while the contribution list says "we open-source" them; I did not check the release.

## 5. Results

Main results, copied from Table 1. Baseline numbers come from each model's own report or card. An asterisk means that model used context management. The judge for SearchSwarm is DeepSeek-V4-Flash, with manual checks.

| Model (size) | BrowseComp | BrowseComp-ZH | GAIA | xbench-DS |
|---|---|---|---|---|
| Tongyi DeepResearch (30B-A3B, base) | 43.4 | 46.7 | 70.9 | 75.0 |
| LongSeeker (30B-A3B) | 61.5* | 62.5* | 77.7* | 78.0* |
| MiroThinker-1.7-mini (30B-A3B) | 67.9* | 72.3* | 80.3* | not reported |
| **SearchSwarm (30B-A3B)** | **68.1*** | **73.3*** | **82.5*** | **80.8*** |
| Kimi-K2.5 (1T-A32B) | 78.4* | not reported | not reported | not reported |
| GLM-5.0 (744B-A40B) | 75.9* | 72.7* | not reported | not reported |

SearchSwarm leads its size class on all four columns, and it sits level with DeepSeek V3.2 (67.6) on BrowseComp despite being far smaller. Larger models such as Kimi-K2.5 and GLM-5.0 remain clearly ahead there.

The gap over the previous best deserves a second look. On BrowseComp it is 0.2 points. With 1,266 questions and accuracy near 68%, a simple binomial estimate puts the 95% interval at about plus or minus 2.6 points on each score. That estimate is mine, not the paper's, and it ignores that both systems answer the same questions. Still, the two 30B results are not distinguishable on this benchmark from the numbers given, and they also come from different harnesses and graders. The GAIA and Chinese gaps (2.2 and 1.0 points) are small too.

![Two nearly coincident points on the accuracy line, with sampling intervals that overlap almost completely](/imgs/blogs/searchswarm-delegation-intelligence-5.webp)

The large number is the 24.7-point jump over the base model on BrowseComp. The base figure was produced with no context management, so this gap bundles fine-tuning, delegation, the harness and the forced-answer mechanism. It is not a measurement of delegation alone.

### The harness ablation

To isolate the harness, the authors run DeepSeek V3.2 (not their model) on a 200-question BrowseComp subset. The original Tongyi DeepResearch framework scores 47.7. Adding `call_sub_agent` with only its parameter schema scores 50.0. The full harness scores 57.7.

![Harness ablation on DeepSeek V3.2: adding the tool alone helps a little, adding the rules helps a lot](/imgs/blogs/searchswarm-delegation-intelligence-3.webp)

So the written rules are worth about 7.7 points beyond the bare tool. This is good evidence that prompt content matters. It does not say which of the four rules does the work, since they are only tested together.

It also complicates the "delegation must be trained" message. DeepSeek V3.2 uses the harness without any fine-tuning. The base 30B model does not use it at all. The honest reading is that delegation needed training **for this small base model**. Whether a stronger model needs it is a different question, and the paper's own ablation suggests the answer is "less".

### Transfer tests

With the delegation tool disabled and one 128K window, SearchSwarm scores 52.0 on the BrowseComp subset and 53.3 on BrowseComp-ZH, against 43.5 and 46.5 for the base model. The paper says this happens although "our training data does not include any trajectories collected without the subagent tool."

That sentence sits awkwardly with Section 2. Subagents have no delegation tool, and in the first collection setup their trajectories are retained for training. Those are single-agent search trajectories. My reading is that a good part of the single-agent gain may come from supervised training on them, not from delegation skills "generalizing". A run trained on main trajectories only would settle it.

A second control trains Qwen3-30B-A3B-Thinking on the same data and gets 66.5 and 64.0, which shows the data is strong even on a base not tuned for search. The text compares this to RedSearcher and LongSeeker only. MiroThinker-1.5-mini, at 66.8 on BrowseComp-ZH in Table 1, is above the Qwen3 result there.

On open-ended benchmarks the average over four is 64.2, against 50.0 for the base, 65.6 for Dr.Tulu and 64.9 for OpenAI Deep Research. The average is lifted mostly by one column: ScholarQA-v2 rises by 32.7 points, more than half of the total gain across the four. Two of the four are 200-question subsets.

## 6. What the behavior analysis shows, and what it does not

The trained main agent does delegate. `call_sub_agent` is its most used tool on all four benchmarks, from 43.0% of calls on xbench to 73.8% on BrowseComp.

![Paper Figure 3: tool-call shares for the main agent (top) and subagents (bottom) on four benchmarks, from Lan et al. (2026)](/imgs/blogs/searchswarm-delegation-intelligence-fig2.webp)

Two statements around this figure do not match it.

- The caption says the main agent's direct tool use is "dominated by visit for verification". That holds for GAIA (26.4% visit against 11.1% search) and narrowly for BrowseComp (14.4% against 11.7%). On BrowseComp-ZH search leads (17.4% against 10.1%), and on xbench it leads by more than two to one (29.2% against 13.1%).
- The text says for subagents that "search consistently dominates (46.5–76.6%)". On GAIA, visit is 48.1% and search is 46.5%.

The verification story is also an inference from tool shares. The paper says the main agent tends to follow citation URLs from reports, but it shows no measurement of which visited URLs came from a report.

The appendix adds one useful signal. Correctly answered questions cluster around 2 to 5 subagent calls, while wrong ones spread into much higher counts. The authors read this as harder questions needing more exploration. It also fits a model that keeps dispatching when it is lost. The data cannot separate the two.

## 7. The showcase brief does not follow the brief rule

The appendix walks through one successful run: identifying an Australian motorway from a clue puzzle, in two rounds of three and then two subagents. The answer is the Coomera Connector.

The second-round brief is quoted in full. It opens "I need to verify the exact relationship between Fulton Hogan and the Coomera Connector motorway project", asks three numbered questions, suggests search strings and requests detailed findings. It does not say why this matters to the puzzle, what has already been confirmed, or what was ruled out. The surrounding text says the brief supplies the established context; as printed, the context is only implied by the questions.

The report that returns is cited line by line, which is the harness working. But it argues leadership partly from the order of company names in a joint venture, which is the sort of inference the subagent prompt says not to accept. And the final answer states the name "Coomera Connector" was publicly revealed in August 2025, citing a search snippet, while the same answer cites a 2021 parliamentary document using that name.

One example proves nothing about the average, and the model may often write fuller briefs. The paper just never measures brief quality. Its introduction says filtering retains trajectories with correct delegation decisions, "including when to decompose, how to scope subtasks, and how to brief subagents". The actual filters in Section 2.3 check the final answer and a few bad patterns. Nothing inspects the brief. The assumption is that right answers imply good delegation, which is plausible but untested.

## 8. Critique and what to take away

**Strong.** The framing is clean: a delegation call is content-aware compression written by the model. The masked loss teaches both brief writing and report writing from one pool of data. The prompts are published verbatim, which is more useful than a diagram. And the negative result, a base model that ignores the tool, is reported plainly.

**Weak.**

- No token or wall-clock cost. A delegating system may spend several 64K windows plus a 128K one against a single-context baseline. Accuracy at unstated budget is half a result.
- No control separating delegation from "more good SFT data". The natural baseline trains the same base on equally filtered single-agent trajectories of the same size.
- No ablation of the four brief rules, and no measure of brief quality.
- The subagent turn-count figure shows a pile-up at a 50-turn limit on BrowseComp that the implementation section never mentions.
- Dataset size and collection models are absent.

**What would change my mind.** If a single-agent-SFT control of equal size landed near 52 on the BrowseComp subset with tools and fell well short of SearchSwarm's delegating score, and an accuracy-per-token curve still favored delegation, I would accept the strong claim that delegation is a trained skill that pays for itself. If the control closed most of the gap, the story would be that filtered trajectories are good data and delegation is one way to spend more compute.

**For your own agents,** three things transfer without any training. Give the brief a fixed set of fields, especially "already established" and "ruled out". Tell the writer that the worker sees only that field. Require sources in the report, then actually open some.

## References

- Lan et al., [SearchSwarm: Towards Delegation Intelligence in Agentic LLMs for Long-Horizon Deep Research](https://arxiv.org/abs/2606.09730), arXiv 2606.09730v2 (preprint, not peer reviewed)
- Project page listed in the paper: [search-swarm.github.io](https://search-swarm.github.io)
- [SFR-DeepResearch: single-agent RL for autonomous research](/blog/paper-reading/ai-agent/sfr-deepresearch-towards-effective-reinforcement-learning-for-autonomously-reasoning-single-agents)
- [The Conductor: learning to orchestrate agents](/blog/paper-reading/ai-agent/conductor-learning-to-orchestrate-agents)
