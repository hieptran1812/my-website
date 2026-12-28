# New agent-system ideas: Qwen/Alibaba and independent labs (read 2026-12-28)

How to read "What I read": pages were opened through WebFetch, which returns a small model's extraction of the page. Numbers are as extracted and have not been checked against tables by hand. Every result is the authors' or vendor's own report unless stated otherwise.

## 1. Spend delegation on planning, not on cheap implementers
- Org: Cohere Labs / Cohere
- URL: https://arxiv.org/html/2610.17471
- Date: 2026-10-12 (v1)
- What I read: arXiv HTML, first 100k of ~173k characters.
- Design: lead-worker coding team in a shared sandbox. The lead is steered to delegate at planning, implementation, verification, or all three, with mixed models (strong lead, cheap workers).
- Evidence: teams beat solo agents at 3-7x the dollar cost. Planning is the most efficient stage (3.8 reward points per $100, at most 2.4 elsewhere). Cheap implementers push reward below solo. Planner gains keep rising with team size; implementer and verifier gains plateau past about four. Messaging between agents did not help; async scheduling lost about 6 points to blocking under minimal guidance.
- Why it might be wrong: budgets are not matched (marginal efficiency only), fixed-team results are single runs, mostly one benchmark (ProgramBench) and one model family.
- Lesson: decide which stage gets the extra agents. Cheap workers belong where their errors are filtered, not where they write the artifact.

## 2. Swarms that learn when to talk (s3), with a $50 reproduction
- Org: academic authors (affiliations not shown in the text I got); reproduced in a Hugging Face blog
- URLs: https://arxiv.org/html/2611.08615 and https://huggingface.co/blog/training-swarms
- Date: paper v2 stamped 2026-12-02; blog 2026-11-26
- What I read: blog page; paper HTML, first 100k of ~155k characters.
- Design: N copies of one policy, no roles, no leader, no turn order. Tools are send/read messages. One team reward with a token-cost penalty; advantages normalised across 8 team attempts per problem.
- Evidence: information aggregation at N=4: 93% vs 35% (online SFT) vs 13% (individual reward). Exploration at N=6: about 7 points over solo best-of-6. HF's run: 6.6% to 82.3% training success, tokens per team down 37%, held-out 26/32.
- Why it might be wrong: two toy tasks, 0.6B-1.7B models, one training run per condition. In aggregation no single agent can solve the task, so beating solo is built in. At large N independent search nearly catches up.
- Lesson: the communication protocol can be a learned output. Always compare against best-of-N at matched tokens.

## 3. HoMe: optimise the whole memory harness, and forbid cheap edits early
- Org: Shanghai Jiao Tong University, Alibaba Token Foundry, Peking University (not Qwen or Tongyi per the page; the Tongyi ReMe repo lists it)
- URL: https://arxiv.org/html/2611.34624
- Date: v2 2026-12-07
- What I read: arXiv HTML, first 100k of ~133k characters.
- Design: optimizer agent proposes new memory harnesses from any earlier one; a diagnoser assigns failures to memory construction, retrieval or answering, using memory committed after every session so diffs can be read. Smoke tests before paid evaluation. For the first half of the budget the gate rejects prompt-only and parameter-only edits and admits only runtime changes. Candidates live in a git repository; evaluations run in sandboxes.
- Evidence: LongMemEval-S 0.888 to 0.916 with 59% fewer query tokens; BEAM-1M 0.650 to 0.704 with 41% fewer. Six formal evaluations per benchmark.
- Why it might be wrong: small gains, adaptive sampling adds noise, the harness is tuned on the benchmark family it is scored on; I saw no score ablation of the early-phase gate.
- Lesson: version memory per session to make failures attributable, and force structural exploration before prompt polishing.

## 4. Qwen Code goal mode: a tool-less verifier compresses the evidence ledger
- Org: Qwen (product update)
- URL: https://qwenlm.github.io/qwen-code-docs/en/blog/updates/weekly-update-2026-08-13/
- Date: 2026-08-13
- What I read: the whole weekly update.
- Design: the fixed 50-round goal cap is removed. When collected evidence nears its limit, continuation pauses; an independent verifier with no tool access compresses it into conclusions, checks each conclusion's citations, archives them, and only then lets the run continue. If the check fails, it stops and waits for the user. Also an experimental coordinate mode: read-only investigators, one writer in a worktree.
- Evidence: none. A changelog, no measurements.
- Why it might be wrong: a verifier without tools can check that a citation exists and supports the text, not that the underlying observation was right. Compression can drop what later matters.
- Lesson: compaction of a long run should be a gated commit (cited conclusions, checked by a separate reader, fail closed), not a silent summary.

## 5. Qwen-Audio-Agent: record execution and delivery as separate states
- Org: Alibaba Token Foundry, Alibaba Group
- URL: https://arxiv.org/html/2609.25195v1
- Date: 2026-09-21
- What I read: arXiv HTML.
- Design: a realtime front agent either calls tools directly or delegates with a self-contained objective (history and memory are not passed automatically). A runtime keeps a task record with status. Interrupting speech does not cancel the task. Finished results wait for a quiet moment and are batched; a failed delivery is retried without redoing the work.
- Evidence: in-house 134-case cockpit set: task success 72.4% direct, 80.6% all-delegated, 91.0% mixed; mixed also faster.
- Why it might be wrong: a text-only backend with direct tools scored 90.3%, so much of the gain may come from fixing the voice model's weakness. Small in-house benchmark; only 6 multi-step turns in the latency comparison.
- Lesson: "done" and "the user has been told" are different facts. Track both.

## 6. TinkerBench: agents as fine-tuning engineers under a credit budget
- Org: Thinking Machines (with Proximal)
- URL: https://thinkingmachines.ai/news/tinkerbench/
- Date: 2026-12-18
- What I read: the announcement page.
- Design: 20 tasks. The agent picks a base model, builds data and its own eval, fine-tunes within fixed credits, offline, and submits a checkpoint scored on hidden data for quality and cost.
- Evidence: best agents improve performance about 30% on average; models about 100x cheaper to run than frontier. Reported failures: repetition to the length limit, training data covering 10 of 820 scene combinations, local eval at cooler sampling than the grader.
- Why it might be wrong: vendor benchmark that runs on the vendor's platform; anti-cheating beyond hidden eval and no internet is not described.
- Lesson: an agent that writes its own eval must be made to match the grader's settings and to measure data coverage.

## 7. DR Tulu 2: train research agents in a generated search world
- Org: Ai2
- URL: https://allenai.org/blog/dr-tulu2
- Date: 2026-12-01
- What I read: the blog post (not the paper, arXiv 2612.02821).
- Design: DR-Anything turns a document collection plus seed questions into a local search environment with questions, rubrics and pages. Deliberately weak retriever (BM25). RL only, no teacher distillation. Agent reads pages with grep/head instead of a summariser model; 128k context, up to 150 tool calls.
- Evidence: search cost $4,548 to $17.52; wait 186 s to 0.8 s; 4B model averages 49.3 across ten benchmarks; sim-trained 38.2 vs live-trained 35.4 on the live web.
- Why it might be wrong: sim-to-real claim rests on three benchmarks; generated rubrics may reward the generator's habits; still far from frontier (65.7).
- Lesson: a cheap, controllable simulated environment can matter more than a teacher.

## 8. Leanstral 1.5: compiler-gated long proofs through many compactions
- Org: Mistral
- URL: https://mistral.ai/news/leanstral-1-5/
- Date: 2026-07-02
- What I read: the announcement page.
- Design: model works in a raw filesystem with bash and the Lean language server, keeps going across context compactions; a fork of SafeVerify checks the result against the target theorems.
- Evidence: PutnamBench 587/672 at a 4M-token budget, about $4 per problem; 44 solved at 50k tokens, 493 at 1M. One AVL proof ran over 22 compactions. Code bug hunt over 57 repos: 47 violated properties flagged, 11 real bugs.
- Why it might be wrong: vendor benchmarks, huge budgets; 36 of 47 flags were not bugs, so a checked proof is only as good as the stated property.
- Lesson: a hard external checker makes compaction survivable. It does not check the specification.

## 9. ReMe 5: memory as files with three scopes and scheduled consolidation
- Org: Alibaba Tongyi Lab (AgentScope)
- URL: https://github.com/agentscope-ai/ReMe
- Date: ReMe 5, December 2026
- What I read: repository README.
- Design: Markdown files as source of truth, indexes rebuildable, links between files; separate session, project and global ("auto-dream") memory written in the background.
- Evidence: README figures such as MemLens 72.5% vs 65.6% full history with Qwen3.8-Max (189 questions); BEAM about 61-62%.
- Why it might be wrong: README numbers tied to particular revisions; background consolidation can rewrite a wrong fact into a lasting one.
- Lesson: give each memory scope its own write trigger.

## 10. MCP Workspaces: isolation primitives for agents that write
- Org: AI21
- URL: https://www.ai21.com/blog/stateful-agent-workspaces-mcp/
- Date: 2026-01-07
- What I read: the blog post.
- Design: initialize, clone, compare, merge, delete as protocol operations; each tool picks its isolation (git worktree for code).
- Evidence: only that their coding agent went from 1 to 16 parallel attempts.
- Why it might be wrong: no success or cost data; merge conflicts and security not discussed; databases and infrastructure are hypothetical.
- Lesson: isolation and merge belong in the tool interface, not in each agent's prompt.

## 11. Maestro: budget parallel branches by expected cost and value
- Org: AI21
- URL: https://www.ai21.com/blog/test-time-compute-swe-bench/
- Date: 2026-01-07
- What I read: the blog post.
- Design: estimate cost and value per branch, pick model mix and branch count under a per-item dollar cap, validators per branch, a reducer picks; stuck branches are stopped.
- Evidence: eight GPT-5 mini runs beat one GPT-5 run on SWE-bench Verified at lower cost.
- Why it might be wrong: the charts assume an oracle reducer that always picks the right answer, so they are upper bounds.
- Lesson: a parallel-attempts result without a real selector is not a system result.

## 12. Qwen-UI-Agent: persistent "affairs" above tasks
- Org: MAI-UI team, Alibaba Token Hub (not the Qwen or Tongyi team by the page's affiliation line)
- URL: https://arxiv.org/html/2607.28227v1
- Date: 2026-07-30
- What I read: arXiv HTML, first 100k of ~216k characters.
- Design: planner-executor with device-addressed actions and shared state; independent subtasks run on separate virtual displays; memory keeps ongoing "affairs" across days, plus profile and feedback memory; payments and messages need user confirmation.
- Evidence: about 20x rollout throughput from virtual screens; 92.2% on MobileWorld-Real (409 tasks).
- Why it might be wrong: no ablation of the memory or multi-agent design in the part read.
- Lesson: long-running assistants need a unit larger than a task to hang state on.

## Gaps and things not used
- Qwen4-Max blog (https://qwen.ai/blog?id=qwen4-max): only the title rendered. Its "Live Delivery" idea appeared in a search summary only.
- Reflection, Magic, Reka: searches surfaced no 2026 agent-system writeup; not exhaustive.
- xAI: the Grok 4.20 four-agent debate has press coverage only in what I found. The Grok Build subagent docs (https://docs.grok.com/build/agents-window/subagents) describe clean-context subagents, optional worktrees, one level of nesting; nothing new.
- Not written up: TNG Graph Cutlery multi-agent RL (https://huggingface.co/blog/tngtech/multi-agent-rl-teaching-llms-to-coordinate; TNG is not on the lab list); Ai2 MolmoWeb 2 (web-agent training, little system design).
