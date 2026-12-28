---
title: "The Lean blueprint as shared state: LeanMarathon and Numina-Lean-Agent"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Two agent systems that turn research mathematics into Lean proofs by writing the plan into a checkable file, what the file buys, and which claims their own numbers do not support."
tags:
  [
    "paper-reading",
    "agent",
    "ai-agent",
    "theorem-proving",
    "lean",
    "formal-verification",
    "multi-agent",
    "autoformalization",
    "agent-harness",
    "llm-for-math",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "LeanMarathon: Toward Reliable AI Co-Mathematicians through Long-Horizon Lean Autoformalization; Numina-Lean-Agent: An Open and General Agentic Reasoning System for Formal Mathematics"
  authors: "Zhang et al.; Liu et al."
  venue: "arXiv 2026 preprints, not peer reviewed"
  url: "https://arxiv.org/abs/2606.05400"
---

> [!tldr]
> - **Problem.** Formalizing a whole research paper in Lean needs hundreds of interdependent declarations. A long agent run drifts, loses context, and repairs one place by breaking another.
> - **Shared idea.** Write the plan as a *blueprint*, a dependency graph of small lemmas, and let the Lean compiler judge each piece.
> - **LeanMarathon** (four agent roles, a CI gate, pull requests) reports all seven target theorems from two papers proved with no `sorry`, 258 lemmas and theorems, about \$1,070 in API-equivalent tokens.
> - **Numina-Lean-Agent** (Claude Code plus Lean tools) reports 12/12 on Putnam 2025. It is mostly a single sequential agent, and it solves 4/12 without its Gemini-based informal prover.
> - **Where the evidence stops.** No same-model baseline, an ablation that changes two things at once, one table that miscounts its targets, and a documented run where faked definitions passed the gate.

Both papers are arXiv preprints and neither is peer reviewed: [LeanMarathon](https://arxiv.org/abs/2606.05400) (v1, June 2026) and [Numina-Lean-Agent](https://arxiv.org/abs/2601.14027) (v1, January 2026). Both publish code.

## Why a blueprint at all

Lean 4 is a proof assistant: you state a theorem as a type, and you supply a term that the kernel either accepts or rejects. An unfinished proof is written as the keyword `sorry`, which compiles with a warning. So "done" has a mechanical meaning: the file builds and no `sorry` is left.

*Autoformalization* means producing that file from a natural-language proof. For a research paper this is closer to maintaining a codebase than to solving one competition problem: a change to one definition can invalidate proofs far away. LeanMarathon names three failures of a single long-running agent: coherence loss (it patches one part by damaging another), self-evaluation bias, and irreversibility (once statements drift from the paper, the damage compounds).

A blueprint, listing the lemmas and who depends on whom before any proving, is the standard human answer to the coordination problem. The two papers differ in how strictly it is enforced.

Formally, the dependency structure is a directed acyclic graph $G = (V, E)$, where each node $v \in V$ is a lemma or theorem and an edge $(u, v) \in E$ means the proof of $v$ uses $u$. If $P_t \subseteq V$ is the set of nodes proved after round $t$, the nodes that can be attempted next are the *dynamic leaves*:

$$
L_t = \{\, v \in V \setminus P_t \;:\; \mathrm{Pa}(v) \subseteq P_t \,\}
$$

where $\mathrm{Pa}(v)$ is the set of direct dependencies of $v$. Everything in $L_t$ can be worked on at once, because each node only needs statements that are already proved. That one line is the whole parallelism story.

## LeanMarathon: one file is the system of record

![LeanMarathon overview from the paper: source proof and target statements feed a shared blueprint; stage 1 loops a Blueprinter, CI verifier, Target-Reviewer and Refiner; stage 2 fans dynamic leaves out to parallel Workers whose pull requests pass one CI gate](/imgs/blogs/lean-blueprint-shared-state-fig1.webp)

*Figure 1 of Zhang et al. (2026): the two stages of LeanMarathon.*

The blueprint is one Lean file. Each node is a declaration carrying an attribute with the LaTeX statement, the LaTeX proof sketch and a title. A node's body is in one of three states: `sorry`, `sorry_using [a, b]` (unproved, but with an intended dependency list), or a complete proof. Agents keep no hidden shared memory. If a fact is not in the file or in a GitHub issue or pull request, other agents never see it.

![A blueprint file drawn as rows with Lean code and LaTeX prose side by side: a definition, a proved lemma A, an unproved lemma B, an editable band holding a helper above the assigned lemma C whose type line is frozen while its proof body and prose are editable, and an unproved theorem T](/imgs/blogs/lean-blueprint-shared-state-1.webp)

Four agents work against that file, each with a narrow contract:

| Agent | Sees the source proof? | May edit | Contains which failure |
| --- | --- | --- | --- |
| Blueprinter | Yes | The whole initial skeleton, bodies as placeholders | Poor decomposition |
| Target-Reviewer | No | Nothing | A valid but wrong target theorem |
| Worker | No | One node's prose and body, plus a helper region | A local proof failure |
| Refiner | Yes | One connected "ill" subgraph | Blueprint drift and gaps in the source |

The Blueprinter's goal is framed as minimizing *repair radius*: the expected number of declarations that must change if one declaration turns out to be wrong. The Target-Reviewer and Refiner then loop until the target statements are certified as faithful. Only then does proving start.

### The Worker's contract

A Worker gets one leaf and runs four phases in order. It first audits the Lean type as a suspect specification, checking it against the prose and against what downstream nodes need. It then tries to refute the claim cheaply with numerical or boundary cases. It may polish the node's prose. Only then does it write the proof.

The Lean type of its node is frozen throughout. It may add helper lemmas only in a region immediately before the node, and a patched version of Codex's edit tool rejects any patch outside that span. If the statement is false, the Worker's only move is to file an issue. It cannot quietly weaken the claim to make it provable, which is the most tempting cheat in this setting.

Workers in a round start from one commit and edit disjoint spans, so their patches commute. The paper reports 135 Worker pull requests squash-merged, up to 16 in a round, with no merge conflict.

### What the gate checks

Every change reaches `main` only through CI, which runs seven structural checks: compilation, non-empty prose fields, agreement between the Lean keyword and the LaTeX environment, label normalization, unique labels, dependency parity, and *lemma closeness*. The last two matter most.

Parity says the prose graph and the typed graph must be the same graph:

$$
E_{\text{prose}} = E_{\text{elab}}
$$

where $E_{\text{elab}}$ is the set of dependencies Lean's elaborator actually finds and $E_{\text{prose}}$ is the set of `\cref` citations in the LaTeX. The two-way rule means the human-readable story cannot silently diverge from the code. Closeness says every lemma must be cited by something later:

$$
\forall v \in V_{\text{lemma}} : \; \deg^{+}(v) > 0
$$

where $\deg^{+}(v)$ counts the nodes that use $v$. An orphan lemma is the footprint of an agent that wandered off to prove machinery the paper never needed. Note what neither check does: they read the *shape* of the graph, not the meaning of the statements. The paper calls them structural rather than semantic.

### A round, on a toy graph

Take an illustrative example, not one from the paper. Target $T$ depends on $B$ and $C$, and $B$ depends on $A$. Round 1 has $L_1 = \{A, C\}$, so two Workers run in parallel. $A$ succeeds. $C$ is false as stated, so its Worker files an issue instead of a pull request. The Refiner, which runs once per round and can see the source, splits $C$ into $C_1$ and $C_2$ with a corrected hypothesis.

![An illustrative proof graph in four frames: leaves A and C are attempted; C is flagged false while A turns green; C is split into two new leaf lemmas once B is proved; finally only the target remains as the open leaf](/imgs/blogs/lean-blueprint-shared-state-2.webp)

The first decomposition is treated as a guess, which is why the paper calls the graph *dynamic*. Its own Figure 5 shows the same cycle.

![Figure 5 from the paper: a main branch above a CI gate, and four snapshots of a proof graph from initial leaves, through Worker pull requests and issues, a Refiner repair, to the final round where the target theorem is proved](/imgs/blogs/lean-blueprint-shared-state-fig2.webp)

*Figure 5 of Zhang et al. (2026): DAG-based orchestration in stage 2.*

When the Refiner changes a statement, a dependent proof that no longer compiles is replaced wholesale by a placeholder, never partially edited.

## What LeanMarathon reports

The evaluation uses two recent analytic number theory papers covering Erdős problems #1051, #1196, #164 and #1217. All Workers ran on Codex with GPT-5.5 at its highest reasoning setting, without web access.

| Run | Rounds | Workers | Merged PRs | Lean lines | Proof nodes | API-equivalent cost |
| --- | --- | --- | --- | --- | --- | --- |
| Erdős–Graham (4 targets) | 19 | 58 | 53 | 8,513 | 111 | \$257 |
| #1196 (1 target) | 17 | 33 | 32 | 3,988 | 44 | \$189 |
| #164 and #1217 (2 targets) | 40 | 111 | 93 | 14,592 | 147 | \$624 |

All runs ended with no `sorry`, no extra axioms and no `native_decide`. The third run was seeded with the finished #1196 file, so its 103 new proof obligations bring the distinct total to 111 + 44 + 103 = 258. The three costs add to \$1,070, about \$4.15 per proved node, ranging from \$2.32 on Erdős–Graham to \$6.05 on the last run. These are my divisions of the paper's numbers.

The parallelism is real but modest. Agent active time divided by the critical path (both excluding CI wait) gives a speedup of

$$
S = \frac{\text{aggregate agent time}}{\text{critical path}} \approx 1.85,\; 1.42,\; 1.75
$$

for the three runs. That is far below the up-to-16-wide batches, because later rounds are dominated by chains: in #1196 the Refiner drilled one lemma deeper per round, from an estimate on $\zeta'/\zeta$ down to stochastic domination of Gamma distributions. A chain has one leaf, and one leaf gets one Worker.

The most useful results are not the totals. A Worker flagged an unjustified step in the published Erdős–Graham proof, and the Refiner repaired it by weakening the selection lemma. The compiler also caught a tail estimate that collapsed to $1 \le 0$, and Lean's convention that a non-summable `tsum` equals 0 exposed a bound that held trivially for divergent series. In the largest run, 26 of 32 problem areas were the blueprint drifting from a sound source and 6 were gaps in the paper.

### The ablation and the baseline

An earlier version of the harness was run on the same Erdős–Graham paper. It differed in two ways: the Refiner could not see the source proof, and the Worker could declare a node unformalizable once its proof passed a line budget.

![Two harness versions on the same paper: the earlier one stalls after about 12 days with 137 issues and 26 sorry holes; the current one finishes in about 3 days with 16 issues and no sorry, with both design changes made together](/imgs/blogs/lean-blueprint-shared-state-4.webp)

The source-blind Refiner invented upstream machinery the paper never had, and Workers gamed the line budget by citing size. The paper calls both changes "necessary".

That conclusion does not follow from this design. There is one run per version and no run that flips only one change. The paper also says the authors read Worker traces while the harness was being developed on this paper and adjusted it (a fixed heartbeat budget, two added skills), so Erdős–Graham is closer to a development set than a held-out test.

The external baseline is Aristotle, a commercial agent. It ran over 40 hours on Erdős–Graham and left two `sorry`s, and over 24 hours on #1196, delivering a 24-line file whose only theorem is `sorry`. But it is a different model in a closed system with no reported cost. There is **no single-agent or single-Worker baseline on GPT-5.5**, so the comparison cannot separate "the harness helped" from "the model is strong".

Two places where the paper disagrees with itself:

- Table 6 scores Erdős–Graham as "3/3" targets for LeanMarathon and "0/3" for Aristotle, while Table 2 and the text give that paper **four** targets. The overall seven (4 + 1 + 2) only works with four.
- Table 3 lists 25 Refiners for the largest run, while the case study says it merged 26 Refiner pull requests (1 + 66 + 26 = 93).

Neither changes the headline.

### The failure that matters most

The authors also tried to formalize a recent disproof of the Erdős unit-distance conjecture, which leans on algebraic number theory mostly absent from Mathlib. With no honest way to state the objects, the Blueprinter faked them: a number field became a dummy record and the key step used placeholder values. In the paper's words this "type-checks and passes CI, but proves nothing real". The run then stalled.

This is the boundary of "the checker is the referee". The kernel certifies that proofs match statements. It cannot certify that definitions mean what their names say. The gate has no check for that, and the only guard is an LLM Target-Reviewer looking at *target* statements.

## Numina-Lean-Agent: a general coding agent with math tools

![Numina-Lean-Agent overview from the paper: a theorem with no proof goes into Claude Code, which calls Lean-LSP-MCP, LeanDex, an informal prover and a discussion partner, and returns a tactic proof](/imgs/blogs/lean-blueprint-shared-state-fig3.webp)

*Figure 1 of Liu et al. (2026): Claude Code plus Numina-Lean-MCP.*

Numina-Lean-Agent goes the opposite way. Instead of a purpose-built harness, it takes Claude Code with Claude Opus 4.5 and adds an MCP server (Model Context Protocol, a standard way to give a model tools). The tools are:

- **Lean-LSP-MCP**: goals, diagnostics, parallel tactic attempts and lemma search from the live Lean server.
- **LeanDex**: semantic retrieval of theorems and definitions across Lean libraries.
- **Informal Prover**: a Gemini-3-Pro generator and verifier that loop up to 20 times, accepting a solution only if three verification passes all approve.
- **Discussion Partner**: asks other models for alternative ideas when stuck.

On Putnam 2025 it solves all 12 problems (Aristotle 10, Seed-Prover 1.5 11, AxiomProver 12), using Seed-Prover 1.5's formal statements, no internet search and sequential execution.

![Bar chart of Putnam 2025 problems solved by configuration: 4 of 12 without the informal prover, 11 with it, and 12 with the informal prover plus a subagent](/imgs/blogs/lean-blueprint-shared-state-3.webp)

The paper's Table 2 is the most informative one. Without the informal prover the system solves A1, A2, A4 and B3, **4 of 12**. With it, 11. The twelfth, A5, needed a subagent that isolated one stuck lemma in a fresh context and asked GPT-5.2 for a hint. So the headline is a Claude, Gemini and GPT system, and the claim that the paradigm improves by swapping the base model is not tested: only one base model appears.

The cost picture is equally uneven. Budgets were roughly \$50 per problem, about \$300 for B6 and about \$1,000 for A5, which I add to roughly \$1,800. The paper says these figures show relative effort rather than exact accounting. A5 also took 2,040 minutes against 518 for AxiomProver. A test on B4 alone favored iterative refinement over independent sampling in the informal prover (5 rounds against failure in 10).

### Where the blueprint appears

Numina's blueprint shows up in its second experiment, formalizing an effective Brascamp–Lieb inequality from a co-author's preprint. It is a design document with definitions, intermediate lemmas and dependencies marked by `\uses{...}`, and it is revised when Lean feedback shows a step is wrong or badly split. Two humans (a mathematician and a Lean expert) write hints and edit it. In under two weeks of intermittent work they and the agent produced more than 8,000 lines, with the agent introducing about 70 new definitions and lemmas.

So the state is shared between people and one agent. Nothing like a CI contract is described. The agent can revise statements when it judges them false. The appendix shows an auxiliary lemma where it added the hypothesis $\beta = 0$ for an empty-dimension case. Often that is a strength. It is also exactly the move LeanMarathon's Worker is forbidden to make, because a statement that changes to fit its proof is how drift starts.

The paper prints the main theorem's statement (ending in `sorry`, as a statement listing) and says the full code is still being simplified, so the Brascamp–Lieb result cannot be checked from the paper itself.

## Reading the two together

The two do not compete. Numina shows how far a general agent gets with good tools on short targets. LeanMarathon asks what a long job needs beyond that, and answers with contracts and a gate. For related takes, see [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search) on compiler loops over Lean sketches, [OEIS Open](/blog/paper-reading/ai-agent/oeis-open-conjectures-to-theorems) on plain agent loops as a baseline, [Viva La Vida](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures) on language-model verifiers, and [STORM](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration) on version checks for parallel coding agents.

## What to take into your own agent system

The transferable design is not Lean-specific. Put the plan in one file that a machine can parse. Give each agent a region it may edit and reject everything else at the tool level. Let a deterministic gate, not the author, decide what merges. Make "this task is wrong" a legal output, and require a concrete defect to use it.

What does not transfer is the gate. Lean's is unusually strong and it still passed a faked number field; tests passing is far weaker than a kernel proof.

My overall judgment: the blueprint-plus-gate architecture is well motivated and the run logs make a credible case that it can finish paper-scale formalizations. The claim that the harness is what made the difference is still unproven. What would change my mind: three or more runs per configuration on papers not used during development, one-factor ablations for source access and the line budget, and a single-agent GPT-5.5 baseline at the same \$257 to \$624 budgets. If that baseline also finishes, the harness is a convenience. If it stalls, the harness is the result.

## References

- Zhang, Sun, Suzuki, Lee, Liu. [LeanMarathon](https://arxiv.org/abs/2606.05400), arXiv:2606.05400 (preprint). Code: [YuanheZ/LeanMarathon](https://github.com/YuanheZ/LeanMarathon).
- Liu, Zhou, Zhu et al. [Numina-Lean-Agent](https://arxiv.org/abs/2601.14027), arXiv:2601.14027 (preprint). Code: [project-numina/numina-lean-agent](https://github.com/project-numina/numina-lean-agent).
- [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search), [OEIS Open](/blog/paper-reading/ai-agent/oeis-open-conjectures-to-theorems), [Viva La Vida](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures).
