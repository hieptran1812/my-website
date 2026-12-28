---
title: "DR Tulu 2: Training a Research Agent Inside a Search World It Owns"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Ai2 trains a 4B deep research agent by reinforcement learning on local, simulated search. What the construction does, what the tables support, and where the paper's numbers do not line up."
tags: ["paper-reading", "agent", "ai-agent", "deep-research", "reinforcement-learning", "simulated-environment", "retrieval", "bm25", "dr-tulu", "large-language-model"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "DR Tulu 2: Scaling Simulated Environments for Deep Research Agents"
  authors: "Zijian Chen, Gonçalo Faria, Jingming Zhuo et al. (Ai2, University of Waterloo, University of Washington, CMU)"
  venue: "arXiv:2612.02821v1 preprint (1 December 2026) and Ai2 company blog post; not peer reviewed"
  url: "https://arxiv.org/abs/2612.02821"
---

> [!tldr]
> - **Claim.** A search environment built once from a document collection and served locally can replace the live web during reinforcement learning (RL) of a deep research agent.
> - **Result.** DR-Tulu2-4B, trained from Qwen3.5-4B by RL alone, averages 49.3 over ten benchmarks, against 39.6 for the strongest open deep research agent the authors ran.
> - **Most surprising number.** Training against the weaker lexical retriever BM25 gives 41.9% on live-web BrowseComp. Training against a strong dense retriever gives 22.7%, below the untrained model's 23.9%.
> - **Where to be careful.** The sim-versus-live comparison shows no error bars. The "more environments help" result is mixed up with "more training". Two sets of wait-time numbers in the paper do not agree.
> - **Status.** Preprint plus company post. Not peer reviewed.

## The problem: the search API sets the training speed

A deep research agent answers a question by looping: write a query, read results, open pages, think, repeat. To train one with RL, you let it attempt a question many times, score each final answer, and push the policy toward the attempts that scored above their siblings.

Every attempt searches. The Ai2 post says one often runs more than 100 searches and a training run can produce about 10 million queries. On a commercial search API you pay per query, hit a rate limit after which more GPUs buy nothing, and cannot inspect or change the corpus or ranking.

The obvious fix is a local index over Wikipedia or a web crawl, but the paper reports that such setups often underperformed live-web training and mostly produced short-answer entity questions. DR-Anything writes the questions and builds the corpus together. The idea comes from coding agents, where a repository becomes both the tasks and the executable environment; here a document collection plays that role.

The training update itself is standard. The paper uses DPPO, a variant of GRPO, with 8 questions and 32 rollouts per question in each update. In GRPO the core signal is a rollout's reward relative to its group:

$$
A_i = \frac{r_i - \mu_G}{\sigma_G}
$$

Here $r_i$ is the score of rollout $i$, and $\mu_G$ and $\sigma_G$ are the mean and standard deviation of scores across the $G = 32$ rollouts of the same question. A positive $A_i$ makes that trajectory more likely. This is the textbook GRPO form, not a formula quoted from the paper. The point to keep is that the group is scored together, so the update waits for its slowest member.

![32 live-web rollouts waiting on search for different lengths, 186 s on average, with the update waiting for the slowest, above 32 local-corpus rollouts waiting 0.8 s on average; lane lengths are illustrative](/imgs/blogs/dr-tulu-2-simulated-search-environments-1.webp)

## Technique 1: questions written from private facts

**Problem it solves.** You need research-level questions with gradable answers in domains nobody has labeled.

**Intuition.** An exam writer reads the chapter first, then writes a question whose answer is spread across several pages. The student gets the question, not the writer's notes.

**Mechanism.** DR-Anything takes a collection $D_0$ and a set of seeds (entity names, real user queries, random filing pages). For each seed $s_j$, a strong existing research agent searches $D_0$ and collects facts, each tied to the document that supports it:

$$
F_j = \{(f_i, d_i)\}_{i=1}^{K}, \qquad d_i \in D_0
$$

$f_i$ is a fact, $d_i$ is its source and $K$ is the number collected. The agent then writes a question $q_j$ that needs those facts, together with a verifier $v_j$: a reference answer for short questions, or a weighted rubric for long reports. Because the question was written from documents in $D_0$, the evidence to solve it is in the environment by construction.

The paper's running example starts from a real query, "physiological parameters of capybara". The construction agent ran 35 searches and 17 page reads over scientific papers, collected 75 facts from 50 documents, and wrote a question asking whether the greater mass of capybaras in human-modified landscapes counts as a nutritional advantage, with 20 rubric items.

![Figure 2 of Chen et al. (2026): DR-Anything on the capybara example, from a seed query through a research agent that gathers facts, to a question with its verifier, simulated queries, mined documents and a locally served BM25 environment](/imgs/blogs/dr-tulu-2-simulated-search-environments-fig1.webp)

*Figure 2 of the paper (CC BY 4.0).*

The three environments differ mainly in what skill they exercise:

| Environment | Source documents and seeds | Tasks | Corpus size | Construction model |
| --- | --- | --- | --- | --- |
| General Web | Wikipedia, 5,718 PopQA entities | 1,131 | 258,477 docs | GPT-4.1 |
| Finance | SEC filings (2025 and 2026), 100 companies | 100 | 3,939 docs | GPT-5.4-mini |
| Science | Papers clicked after 100 Asta Scholar QA queries | 100 | 13,501 docs | GPT-6-sol |

General Web also filters by difficulty: Qwen3.5-4B attempts each question 8 times, and only questions solved between 1 and 7 times survive. Questions that are always solved or never solved give a group no spread, so $A_i$ carries no signal.

**When it breaks.** Grounded is not the same as correct: a misread fact becomes the reference answer. The paper reports no human audit of the questions.

## Technique 2: a corpus with the right distractors

**Problem it solves.** If the index holds only the supporting documents, search is trivial. Whatever the agent types, the evidence comes back.

**Intuition.** To rehearse finding a book, you need a library with similar books on the shelf, not a table holding only the right one.

**Mechanism.** In a pilot on BrowseComp, Qwen3.5-4B's 63,713 queries addressed on average 2.33 of a question's 9.6 clues, and 60.6% addressed at most two. So an agent searches a fragment at a time. DR-Anything imitates that: GPT-4o splits each question into sub-queries, a real web search fetches the top 10 results for each, and those pages join $D_0$ after deduplication by URL. The web API is used once, at construction.

In the capybara example, 11 simulated queries added 73 web pages. These are hard negatives: pages that look relevant to a fragment of the question and do not settle it.

![Corpus construction for the capybara question: a seed query, 35 searches and 17 page reads, 75 facts from 50 documents, a question with 20 rubric items and 11 simulated queries, feeding a pile where 50 supporting documents are scattered among 73 mined web pages](/imgs/blogs/dr-tulu-2-simulated-search-environments-2.webp)

The environment is then a corpus and a retriever, $E = (D, R)$, exposed through two tools. `search` returns the top 10 results with the first 180 characters of each. `webterminal` opens a full document and pipes it through `grep`, `head` or `sed`.

## Technique 3: train on a weak retriever

**Problem it solves.** You must pick a ranking function for training. The natural choice is the best one available.

**Intuition.** A runner who trains at altitude picks a harder setting to build a habit that carries over.

**Mechanism.** The authors trained two agents on the General Web questions for 400 updates, differing only in the retriever: BM25 (keyword matching weighted by how rare each word is) or Qwen3-Embedding-8B (dense vector similarity). Selected rows of the paper's Table 2:

| Agent | BC-Plus, BM25 | BC-Plus, embeddings | BrowseComp, live web | Live searches per question | Gave up |
| --- | --- | --- | --- | --- | --- |
| Untrained Qwen3.5-4B | 24.9 | 45.8 | 23.9 | 50.3 | 24.2% |
| Trained with BM25 | 51.7 | 63.1 | 41.9 | 57.1 | 5.4% |
| Trained with embeddings | 43.9 | 63.1 | 22.7 | 30.3 | 17.4% |

![Bar chart of the retriever ablation for untrained, BM25-trained and embedding-trained agents: live-web BrowseComp accuracy 23.9, 41.9 and 22.7 percent, and 50.3, 57.1 and 30.3 search calls per question](/imgs/blogs/dr-tulu-2-simulated-search-environments-4.webp)

The embedding-trained agent apparently learned that one well-phrased query usually surfaces the evidence. Its training searches settled at 13.7 per rollout, against 47.5 for the BM25 agent by update 400.

The BM25 agent also matches the embedding-trained agent when both use embeddings (63.1 each), while the reverse transfer fails. This is the most useful finding in the paper for anyone designing a training environment: the retriever you train with is a teaching choice, separate from the retriever you deploy.

**When it breaks.** This is two agents, one run each, on one question set. It cannot show that weaker is always better; a retriever that never surfaces evidence would teach nothing.

## Technique 4: rewards that are hard to hedge against

Short answers are graded by Qwen3.8-27B in two stages: extract the final answer from the response, then compare it with the reference. The authors added the extraction step because a one-stage judge rewarded responses that listed several answers and hedged.

Long reports are graded against binary criteria $c_k$ with signed weights $w_k \in [-10, 10]$:

$$
s = \frac{\sum_{k:\, c_k \text{ passes}} w_k}{\sum_{k:\, w_k > 0} w_k}
$$

A negative criterion describes an error, so "passing" it means the error is present. The score can go below zero and is not clipped. With illustrative weights: positive criteria worth 10, 6 and 4, where the first and third pass, and a negative criterion worth 9 that also passes, give $s = (10 + 4 - 9)/20 = 0.25$.

![Rubric score with illustrative weights: passed criteria worth 10 and 4, a failed one worth 6 counting zero, and a triggered error worth minus 9, giving 5 out of 20 or 0.25](/imgs/blogs/dr-tulu-2-simulated-search-environments-3.webp)

Two penalties apply everywhere: minus 1 if a rollout ends without a final answer, and 0.05 per tool call that fails through the agent's fault.

## What local serving buys

With the corpus local, the paper trains with a 128,000-token context and up to 150 tool calls per rollout, against 16,000 to 64,000 tokens and as few as 10 calls in earlier open agents.

On General Web with 16 rollout GPUs, the local setup completed 320 RL updates in 24 hours of active training, against 211 with cached web search, 52% more. The waiting matters because of the group: the authors estimate an 81% chance that at least one of 32 rollouts exceeds the 95th-percentile wait, which is $1 - 0.95^{32} = 0.806$ if waits are independent.

On money, the paper counts 9.10 million successful searches during DR-Tulu2-4B training, which at 0.50 dollars per thousand is about 4,548 dollars. Building the datastores used 35,030 searches, about 17.52 dollars. That 260-fold ratio covers **search credits only**. The LLM calls that wrote the facts, questions, rubrics and sub-queries (GPT-4o, GPT-4.1, GPT-5.4-mini, GPT-6-sol) are not priced anywhere in the paper, so the total cost of building an environment is unknown.

## Does simulation transfer to the web?

In each domain, one agent trains on the live web and another in simulation on the same questions, and both are evaluated on the live web.

![Figure 4 of Chen et al. (2026): live-web accuracy over 200 training updates for simulation versus live-web training on three benchmarks, and BrowseComp accuracy for three training corpora](/imgs/blogs/dr-tulu-2-simulated-search-environments-fig2.webp)

*Figure 4 of the paper (CC BY 4.0).*

The Ai2 post gives the values at 200 updates, simulation against live: BrowseComp 37.3 against 34.4, FinSearchComp 53.5 against 49.1, FrontierScience-Research 23.7 against 22.7. The averages are 38.2 and 35.4, from 27.5 untrained.

The right panel shows that on the same General Web questions, the mined corpus beats both Wikipedia and supporting documents alone.

The fair reading is that simulation did not lose. "No sim-to-real gap" needs more: there are three pairs, one run each as far as the paper says, no variance, and a stop at 200 updates. A one-point difference on 59 FrontierScience questions is noise-sized even with five evaluation runs.

## Results

DR-Tulu2-4B trains on General Web for 400 steps, then Science for 200, then Finance for 100, with no supervised fine-tuning from a teacher. A selection from Table 1, all run by the authors with Hugging Face blocked (accuracy in percent, DRB-II is a rubric score):

| Model (parameters) | BrowseComp | BC-Plus | FinSearch | FrontierSci | GAIA | HSCode | Avg. of 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B, base | 23.9 | 24.9 | 43.0 | 15.6 | 52.8 | 36.1 | 30.8 |
| Tongyi-DR (30B) plus summarizer | 42.3 | 53.6 | 51.9 | 7.5 | 73.2 | 19.3 | 39.6 |
| QUEST-35B-RL plus summarizer | 35.6 | 39.2 | 50.9 | 16.3 | 74.8 | 29.0 | 39.0 |
| Qwen3.5-397B-A17B | 46.8 | 52.5 | 60.9 | 31.2 | 78.0 | 46.5 | 50.2 |
| GPT-6.1-sol | 80.8 | 87.0 | 75.7 | 53.6 | 83.5 | 47.6 | 67.9 |
| **DR-Tulu2-4B** | 44.6 | 53.1 | 57.8 | 39.0 | 78.7 | 41.8 | 49.3 |

Against open deep research agents, it leads on 9 of 10 benchmarks and trails Tongyi-DR with a summarizer by 0.5 on BrowseComp-Plus. It reads raw pages, while the baselines' summarizer adds a 30B model to every page read and lifts their averages by 2.0 to 11.7 points.

Two notes on the headline phrasing. "Outperforming agents nearly 10× its size" refers to 30B and 35B agents, 7.5 to 8.75 times larger. "On par with models nearly 100× its size" counts Qwen3.5-397B-A17B by total parameters (17B active), and hides a split: the larger model wins BrowseComp, FinSearchComp, DeepSearchQA, HLE and HSCodeComp, ties SEAL-0, and loses the other four.

The average is also sensitive to one column. FrontierScience-Research is where the gap over Tongyi-DR is largest (39.0 against 7.5). By my arithmetic on Table 1, dropping it shrinks the lead over that baseline from 9.7 to 7.2 points, and Qwen3.5-397B then leads DR-Tulu2 by 52.3 to 50.4.

## Do more environments help?

![Figure 6 of Chen et al. (2026): average accuracy on training-domain and zero-shot benchmarks, and each of ten benchmarks, after training on General Web, then Science, then Finance](/imgs/blogs/dr-tulu-2-simulated-search-environments-fig3.webp)

*Figure 6 of the paper (CC BY 4.0).*

Each stage raises the average: 30.8 for the base, then 42.7, 44.3 and 49.3 (values from the Ai2 post). Science raises FrontierScience-Research by 8.5 points and DeepResearch Bench II by 10.5. Finance then improves all ten, by 1.2 to 10.2 points.

The paper reads this as evidence that new environments teach transferable skill. The design cannot separate that from extra RL steps. There is no arm that keeps training on General Web for the same additional 300 updates, only one ordering is tried, and each later stage starts from the previous one. Finance "improving FrontierScience" could be financial documents teaching careful reading, or it could be 100 more updates of anything.

Closed-book over nine benchmarks, DR-Tulu2-4B scores 7.9 against 6.9 for the base; with tools, 48.8 against 31.4. So the gain is not memorized answers.

## Where the text and the tables disagree

**Wait times.** Section 4.3 says that with cached live search the 95th-percentile wait per rollout is 207 seconds, against 2.54 seconds locally. Appendix Table 4 gives per-domain 95th percentiles of 170.19, 91.99 and 101.67 seconds for cached web, and 2.46, 0.75 and 1.00 seconds locally. A percentile pooled over three groups cannot exceed the largest group's percentile, so 207 and 2.54 cannot both come from the data in Table 4.

**The 233-fold figure.** It is the ratio of mean waits, 186 seconds against 0.8. Table 4 gives cached-web medians of 37 to 90 seconds and 99th percentiles of at most 201. A mean of 186 sits above the 95th percentile of every domain. The mean probably comes from a different configuration, but the paper does not say which. The per-domain median ratios are roughly 67, 133 and 139, which is still large.

**Throughput "without limit".** The scaling plot holds generation time equal and models web rate caps of 100 to 300 requests per second. The measured number is the 52% gain at 16 GPUs.

## Critique

**Strong.** The retriever ablation is a real contribution with a behavioural explanation behind it. The authors evaluate baselines with and without summarizers and publish the block lists used against benchmark contamination. Weights, code and environments are released, according to the paper and post.

**Weak or missing.**

- No error bars on the training comparisons, which carry the two headline design claims.
- The original DR Tulu, from the same lab, is not in Table 1.
- Baselines run without their context-management mechanisms, such as discarding and retrying, so their numbers may sit below what their authors report.
- Graders were changed on several benchmarks. HLE is graded by GPT-6.1-sol, which is also one of the models being scored.
- BrowseComp-Plus is a subset of BrowseComp, so the ten-benchmark average counts those questions twice.
- Construction depends on proprietary models, so making a new environment is not fully open.

**What would change my mind** about "no sim-to-real gap": three or more seeds per arm, trained until both curves flatten, at the full 700 updates, on at least two held-out benchmarks per domain. If the live-trained agent pulls ahead late, the gap exists and simply takes longer to appear. For "more environments help", the missing arm is General Web for 700 updates.

## Takeaways

Three things here are cheap to try: mine distractors from the fragments an agent would search, train with a lexical retriever while watching searches per rollout, and price the LLM calls that write the tasks before claiming savings.

For neighbouring work, see [SFR-DeepResearch](/blog/paper-reading/ai-agent/sfr-deepresearch-towards-effective-reinforcement-learning-for-autonomously-reasoning-single-agents) on single-agent RL for research and [How Far Are We from Genuinely Useful Deep Research Agents?](/blog/paper-reading/ai-agent/how-far-are-we-from-genuinely-useful-deep-research-agents) on what benchmark scores do not measure.

## References

- Chen, Z., Faria, G., Zhuo, J. et al. (2026). DR Tulu 2: Scaling Simulated Environments for Deep Research Agents. arXiv preprint, not peer reviewed. [https://arxiv.org/abs/2612.02821](https://arxiv.org/abs/2612.02821)
- Ai2 (1 December 2026). Introducing DR Tulu 2: An open deep research agent trained in diverse simulated environments. Company blog. [https://allenai.org/blog/dr-tulu2](https://allenai.org/blog/dr-tulu2)
- Related posts: [SearchSwarm](/blog/paper-reading/ai-agent/searchswarm-delegation-intelligence), [Chain-of-Agents](/blog/paper-reading/ai-agent/chain-of-agents-end-to-end-agent-foundation-models-via-multi-agent-distillation-and-agentic-rl).
