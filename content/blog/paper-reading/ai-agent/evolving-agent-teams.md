---
title: "Evolving Agent Teams: When the Plateau Is the Org Chart's Fault"
date: "2026-12-25"
description: "How a supervisor agent that never writes code gets past plateaus by redesigning its team of coding agents, what the released harness and traces really do, and where the evidence is thinner than the headline."
tags: ["paper-reading", "evolving-agent-teams", "multi-agent", "coding-agents", "gpu-kernels", "cuda", "flashinfer", "agent-harness", "kernel-optimization"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Evolving Agent Teams"
  authors: "Shiyi Cao, Ziming Mao, Dacheng Li, Joseph E. Gonzalez, Ion Stoica"
  venue: "arXiv 2610.36848 (listed as NeurIPS 2026 in the code repository)"
  url: "https://arxiv.org/abs/2610.36848"
---

Ask a strong coding agent to write a fast GPU kernel and you get a familiar curve: quick progress, then a long flat line. The usual response is a better model or a bigger budget. This paper from UC Berkeley argues that the flat line is often an *organizational* problem, and that the fix is to change who is on the team.

> [!tldr]
> - **Claim:** coding agents stall on hard GPU kernels because their setup is fixed while the work keeps changing. Evolving Agent Teams (EAT) lets a supervisor agent redesign the team each time it stalls.
> - **Mechanism:** the supervisor writes no solution code. It reads what the last team did, names the failure, and emits a new team: roles, coordination, and rules for sharing knowledge. A file system carries lessons between teams.
> - **Why it matters:** at a matched budget on DeepSeek-style attention decode, EAT reaches 0.74× the production FlashInfer kernel, against 0.51× for a single Claude Code agent. With more budget it reaches 1.21×.
> - **Most surprising result:** the first big step was a step *down*. The score fell from 0.15 to 0.065, because a new role forced the team onto the harder design.
> - **Where it is weak:** the key ablation does not hold the model fixed, most settings have one or two runs, and the public trace of one flagship run shows a human giving technical direction along the way.

![Figure 1 from Cao et al. (2026): the score of the MLA decode kernel over more than 900 kernel versions, with supervisor interventions marked as diamonds](/imgs/blogs/evolving-agent-teams-fig1.webp)

This is the paper in one picture. Each diamond is a moment when the supervisor changed the team, and many of the jumps follow one. The rest of this post explains what happens at a diamond, then checks the story against the released code and transcripts.

## The problem: the easy hill is the wrong hill

A GPU kernel is a small program that runs across thousands of threads. Making one fast involves two kinds of decision:

- **High-level design:** how work is split, which threads do what, how data flows.
- **Low-level primitives:** which hardware instructions do the arithmetic.

The design sets the ceiling. Tuning only moves you toward it.

The paper's main example is the decode kernel for Multi-head Latent Attention (MLA), the attention variant in DeepSeek-V3. If MLA is new to you, [this walkthrough](/blog/machine-learning/inference-engineering/mla-and-attention-variants-at-inference-time) covers it. On an NVIDIA H100, there are two ways to drive the matrix-multiply units:

- **WMMA** is the older interface. It is simpler to get correct, but it leaves tensor cores underused.
- **WGMMA** is the Hopper-generation interface. It is asynchronous and much faster, but it is strict about memory layout. Get the layout wrong and the output is silently corrupted.

A single agent tries WGMMA, fails its correctness tests several times, and retreats to WMMA. From there every change yields a small, satisfying gain, right up to a peak that is too low.

![Two hills representing two kernel designs: the WMMA hill is easy to climb but peaks at 0.51x, while the WGMMA hill sits behind a valley of correctness failures and reaches 1.21x](/imgs/blogs/evolving-agent-teams-1.webp)

More budget does not help much, because the agent spends it polishing the hill it is on. Crossing the valley means accepting a worse score for a while, and an agent judged on its score has little reason to do that.

Fixed multi-agent teams do not solve this either. A planner, a researcher, an implementer and a profiler are useful at some stages and mismatched at others. While the kernel is still incorrect, a profiler has nothing meaningful to measure. This fits the wider finding that [adding agents is not automatically an improvement](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems).

## Contributions

1. **A framing:** treat the team itself as something to optimize during the run, alongside the program.
2. **A supervisor** that diagnoses each plateau and restructures the team, inventing roles instead of picking from a menu.
3. **A persistent file system** that carries findings, artifacts and design history from team to team.
4. **Evidence** on four GPU kernel tasks, plus further runs on AMD hardware, Apple silicon and robot manipulation.

## Method

![Figure 2 from Cao et al. (2026): the framework, with the supervisor loop on top, the shared file system at lower left, and example teams at lower right](/imgs/blogs/evolving-agent-teams-fig2.webp)

The top band is the supervisor's loop. The lower right is the current team. The lower left is the memory that outlives every team.

### Two things to optimize instead of one

**The problem.** Most agent systems improve the program and leave their own structure untouched. If the structure is what is holding the program back, nothing in the system can notice.

**The intuition.** Picture a construction site. Workers improve the building. A site manager lays no bricks, but decides that this week needs a surveyor rather than another bricklayer. The workers are the coding agents, the building is the kernel, and the manager is the supervisor.

**The math.** The basic task is ordinary constrained optimization:

$$
s^\star = \arg\max_{s \in \mathcal{P}} F(s) \quad \text{subject to } s \text{ satisfying } C
$$

Here $s$ is a candidate program, $\mathcal{P}$ is the space of executable programs, $F$ is the score, and $C$ is the set of correctness constraints. Spending is capped by a token budget.

The paper then describes any agent system by a team configuration:

$$
T = (R, \Pi, M)
$$

- $R$ is the **roles**: who is responsible for what.
- $\Pi$ is the **coordination**: who runs in parallel, who waits for whom, who may not touch which files.
- $M$ is the **knowledge management**: what gets written down, where, and who must read it.

Existing systems fix $T$ before the run. EAT updates it. The paper gives this in prose; in my notation, one iteration is:

$$
(s_{v+1},\, K_{v+1}) = \text{Execute}(T_v, s_v, K_v), \qquad T_{v+1} = \text{Supervise}(K_{v+1})
$$

where $v$ counts teams and $K$ is the shared file system. The first step is the team working. The second is the supervisor reading the records and designing the next team.

**A tiny example.** Suppose team 5 is one generalist, and three teams in a row have failed on the same bug. Then:

- $R$ gains a debugger who owns only that bug.
- $\Pi$ becomes "two agents in parallel on separate branches".
- $M$ gains "the debugger writes its findings to its own file".

The program $s$ has not changed at all, yet the next iteration can now make progress on two fronts.

**When it fails.** There is no gradient here and no guarantee. $\text{Supervise}$ is a language model reading reports, so a wrong diagnosis costs a full team's budget. Unlike AlphaEvolve-style search, there is also no population of alternatives to fall back on: EAT follows one path, one diagnosis at a time.

### The supervisor designs teams, not kernels

**The problem.** An agent deep in a task is a poor judge of whether the task is stuck. It reports "we have hit the hardware limit" when it has only hit the limit of its current design.

**The mechanism.** The supervisor sits outside the work. Its prompt, `SUPERVISOR.md`, is only 26 lines long and makes two rules explicit:

- **No technical hints.** The supervisor must not suggest specific optimizations. Its job is to improve how the team finds them.
- **Plateaus are its own failure.** It is told never to blindly accept a claim of a dead end, because "the ceiling is the team's ceiling, not the problem's ceiling."

The roles it invents are often reactions to a specific bad habit. The paper lists 22 of them, including:

| Observed failure | Role invented | What the role does |
| --- | --- | --- |
| Agent abandons the hard design | Disciplinarian | Blocks commits that break the rules |
| One bug blocks all progress | Focused Debugger | Owns a standalone test, cannot touch the main kernel |
| Findings get lost | Knowledge Integrator | Merges scattered reports into one plan |
| "We hit the ceiling" | Challenger | Stress-tests the claimed limit |
| Old dead ends never revisited | Fresh-Eyes Agent | Retries dismissed ideas without preconceptions |

**A worked example.** The case study of the MLA run shows four redesigns. These scores use the scale of Figure 1, which compares against FlashInfer without its planning step.

![Four frames showing how the team changed at V2, V6, V8 and V10 of the MLA decode run, each with its diagnosis and its score before and after](/imgs/blogs/evolving-agent-teams-2.webp)

- **V1 to V2, enforce discipline (0.15 to 0.065).** The solo agent had drifted to scalar code. The Disciplinarian blocks any commit without WGMMA. The score more than halves, but the team now has its first *correct* WGMMA kernel. It is at the foot of the taller hill.
- **V5 to V6, split the work (0.34 to 0.49, or +44%).** Three teams had failed on the same step, multiplying attention weights $P$ by values $V$ with WGMMA. The supervisor gives that bug to one agent and everything else to another. The debugger fails. The optimizer, no longer blocked, lands 12 commits.
- **V7 to V8, recover lost knowledge (0.50 to 0.51).** The score barely moves, but a standalone $PV$ test passes for the first time.
- **V9 to V10, profile again (0.50 to 0.66, or +32%).** V9 put both matrix multiplications on WGMMA, so every earlier bottleneck analysis was stale. One agent with a profile-first rule makes 9 commits.

Two of these four steps look like nothing, or like a regression, on the scoreboard. A system that kept only score-improving changes might have rejected both.

**When it fails.** The supervisor is only as good as the reports it reads. If agents misreport or omit something, it may diagnose the wrong problem.

### The file system is the memory

**The problem.** Each team starts with a fresh context. Whatever the last team learned is gone unless it was written down *and* the next team reads it. The second condition is the one that breaks.

**The intuition.** Think of shift handover in a hospital. A note in one nurse's private notebook technically exists. A note on the patient's chart changes what the next shift does.

**The mechanism, from the case study.** The V4 team recommended "use WGMMA RS with P in registers", meaning that one operand should be fed from registers instead of shared memory. That was the right answer. It sat in V4's own report, not in the shared learnings, and V5, V6 and V7 all ignored it.

![Timeline of teams V4 to V9: in the top lane V4's advice stays in its own report while V5 to V7 pass it by, and in the bottom lane V8 collects it into SYNTHESIS.md and V9 integrates it](/imgs/blogs/evolving-agent-teams-3.webp)

At V8 the supervisor made two changes. A Knowledge Integrator merged all prior findings into `SYNTHESIS.md`, and reading that file became mandatory for every later team. The standalone test passed at V8, and V9 integrated the change into the kernel.

The lesson applies to any agent project. The team was good at recording *facts* ("experiment 12 gave 0.31") and poor at recording *recommendations* ("so next, try this"). Facts were in the shared file. The advice was not.

**The same failure in a fixed team.** Appendix B describes a fixed four-role team that lost a large part of its budget to one bug. WGMMA needs shared memory in $8 \times 64$ tiles, and the Implementer wrote row-major tiles instead. The Hardware Researcher knew the rule, the Implementer had the code, and they exchanged messages agreeing on the numbers. Nobody opened the source file, although everyone had read access. A single agent holding both pieces would have caught it by inspection.

Splitting roles therefore has a price: it also splits the knowledge. This is the strongest argument in the paper for changing roles over time rather than simply having more of them.

**When it fails.** A shared memory can preserve wrong conclusions as faithfully as right ones. That is why the paper also reports roles such as a Dead-End Revisitor, whose job is to re-check old verdicts against the current kernel.

## Inside the released code

The [repository](https://github.com/caoshiyi/EAT) is smaller than you might expect: the core is a bash loop around the `claude` command line. This is a condensed Python rendering of `launch_stateless.sh` and `launch_team.sh`:

```python
# Condensed from the bash harness; helper names are mine.
def run(budget, max_iters=20, max_team_size=3):
    spent, team_output = 0.0, "No prior team. Start with a solo optimizer."

    for it in range(1, max_iters + 1):
        # 1. The supervisor reflects and returns text, never a patch.
        reply, cost = claude(
            prompt=iteration_prompt(it, budget - spent, team_output),
            disallowed_tools=["Agent", "Write", "Edit", "NotebookEdit"],
        )
        spent += cost
        if spent >= budget:
            break

        # 2. Parse "### Role:" blocks and the phase plan.
        roles, phases = parse_team_config(reply, max_team_size)

        # 3. Phases run in order; agents inside a phase run in parallel.
        reports = []
        for phase in phases:
            reports += run_parallel([claude_agent(roles[name]) for name in phase])
        spent += sum(r.cost for r in reports)

        # 4. The harness scores the result itself.
        score = last_score_line(sh("bash eat/eval.sh"))
        team_output = summarize(score, git_log(), reports, score_history())
        git_commit_all(f"iter {it}: score={score}")
        if spent >= budget:
            break
```

Three design choices are worth copying:

- **The supervisor's editing tools are removed.** It cannot slide into doing the work with those tools. It still has a shell, so this is a strong nudge and not a sandbox.
- **The score comes from the harness.** Agents can claim anything, but the number passed to the next iteration is from the official evaluation.
- **The team is plain text.** A configuration is a Markdown file, so you can read exactly why each team existed.

### One real iteration

The authors also released [full transcripts](https://huggingface.co/datasets/eva98/eat-evolution-traces) for three runs. In the AMD MI350X run, which optimizes a linear-attention kernel related to [Gated Delta Networks](/blog/paper-reading/large-language-model/gated-delta-networks), iterations 57 and 58 shipped nothing. Here is the supervisor's configuration for iteration 59, shortened:

```markdown
### Role: energy_auditor
The team has been pricing levers in a regime the score does not use.
Your job is to fix the measurement and re-open what it may have mis-judged.
1. Build an eval-pattern A/B harness and validate it.
2. Instrument power and clock across the eval loop.
3. Re-price every discarded item whose mechanism is bytes, toggles or energy.
**Timeout:** 140

### Role: builder
Phase 1 left you ENERGY59.md: a validated harness, power findings, and a
ranked queue of candidates re-priced in the eval's real timing pattern.
**Timeout:** 300

## Workflow
- Phase 1: energy_auditor
- Phase 2: builder
```

The diagnosis is subtle. An agent in iteration 58 had found that the team's quick benchmarks did not behave like the official evaluation. The evaluation's launch pattern sits on a power transient, where device time is 1.08 to 1.29× longer than in the spaced-out runs the team used. Ideas that save memory traffic were worth 2.6 to 3.7× more in the real evaluation than the team's benchmark suggested. Good ideas may have been thrown away because the ruler was wrong.

The harness score went from 2.859 to 2.901, a new best, although repeated reads of the same kernel already varied between about 2.86 and 2.89. The supervisor did not suggest an optimization. It took one agent's finding, saw that the *measurement process* was the problem, and created a role to fix it. For me this is the best single illustration of the paper's idea.

### Where the code and the paper differ

- **Trigger.** The paper says the supervisor also wakes on a fixed-interval timer. In the released launcher I found only the "team finished" trigger.
- **Starting point.** The paper says there are no predefined initial roles. The released bootstrap text says "Start with a solo optimizer."
- **A likely bug.** Line 142 of `launch_stateless.sh` puts `bash eat/eval.sh` in backticks inside an unquoted heredoc. Bash treats that as a command, so building the supervisor prompt runs the evaluation and pastes its output into the text. I confirmed this by running that function with a dummy evaluation script. If your evaluation is slow, escape those backticks first.

## Experiments and results

For the main tasks, the score is the geometric mean of per-workload speedups over an expert baseline:

$$
F(s) = \left( \prod_{i=1}^{n} \frac{t_{\text{base},i}}{t_{\text{kernel},i}} \right)^{1/n}
$$

where $n$ is the number of workloads and $t$ is latency. Above 1.0 is faster than the baseline. The geometric mean stops one big win from hiding a big loss: speedups of 2× and 0.5× average to 1.0×, where an arithmetic mean would report 1.25×.

![Figure 3a from Cao et al. (2026): speedup against API cost for four kernel tasks, comparing a single Claude Code agent with Evolving Agent Teams](/imgs/blogs/evolving-agent-teams-fig3.webp)

Solid lines are the better of two runs, and dashed lines are the other run.

| Task (GPU) | Baseline | Claude Code | EAT, matched budget | EAT, extended |
| --- | --- | --- | --- | --- |
| FlashAttention-4 (B200) | FlashAttention-4 | 0.33× | 0.56× | not reported |
| Gated DeltaNet prefill (B200) | FlashInfer | 1.08× | 1.90× | 4.06× |
| MLA paged decode (H100) | FlashInfer | 0.51× | 0.74× | 1.21× |
| GEMM + AllReduce (H100) | cuBLAS + NCCL | 1.08× | 1.18× | 1.56× |

Both systems used Claude Opus 4.6 with a 1M context, at a cost of several hundred dollars per run.

**Averages hide the spread.** The 4.06× on Gated DeltaNet comes with 37 of 100 workloads still *slower* than FlashInfer, the worst at 0.40×. The paper explains that many small inputs are dominated by FlashInfer's planning overhead, which the generated kernel does not have. The MLA result is more even: faster on 36 of 47 workloads, and 0.86 to 0.99× on the other 11.

**Against specialized systems.** On MLA at a matched \$800, two systems built for GPU kernels fall short in both of their runs:

| System | Run 1 | Run 2 | Design it settled on |
| --- | --- | --- | --- |
| CUDAForge | 0.448× | 0.283× | Scalar code |
| K-Search | 0.602× | 0.598× | WMMA |
| EAT | 0.721× | 0.685× | WGMMA |

I find this the most convincing table in the paper. EAT's worse run beats everyone else's better run, and the last column explains why: only EAT reached the taller hill.

**Newer settings.** With later models (Opus and Sonnet 5.5) and a single run each:

- AMD MI350X attention prefill: 3.01× over vLLM's hand-written kernels.
- The same operator on B200: 3.44× over FlashKDA. This run started from a port of existing FlashInfer kernels already at 1.96×.
- Mixture-of-experts serving on a 48 GB Mac: 3.32× over a naive engine.
- RoboDojo robot tasks: 62.1 on held-out seeds, against 55.3 for the best leaderboard entry.

**What may not transfer.** All of these tasks have a fast, automatic, hard-to-fool score. The supervisor can tell a plateau from progress because the evaluation says so. Take that away, as in product design or research writing, and the loop loses the signal it depends on.

## Critique

**What is strong.** The failure analysis is specific and useful, and the released transcripts let outsiders check the claims, which is rare. Most of the criticism below was only possible because the authors published so much.

**The key ablation changes two things at once.** To show that *evolution* matters, the paper compares EAT with a fixed four-role team.

![Figure 6 from Cao et al. (2026): on MLA decode, Evolving Agent Teams reach 0.74x, a fixed four-role team 0.31x, and Codex 0.28x](/imgs/blogs/evolving-agent-teams-fig6.webp)

The text says the 0.31× to 0.74× gap "isolates the value of team evolution" because both use the same model. But the setup section says the fixed team ran on Opus 4.7, while EAT ran on Opus 4.6. The newer model presumably favors the fixed team, so this may understate EAT's advantage, but it is not the controlled comparison described. The fixed team is also a single run. And the introduction reports that team at 55% of expert performance, not 31%, with no explanation that I could find.

**The runs are few.** Main results are the best of two. In the GEMM + AllReduce panel, EAT's second run ends at about 1.0×, below Claude Code's better run at 1.08×. On that task, the ranking depends on which run you pick.

**One flagship run had human direction.** The supervisor is forbidden from giving technical hints. In the MI350X run, the *human operator* gave some. Over the run, the released requirements file accumulates briefings that:

- point agents to specific FlashInfer pull requests and GPU MODE solutions to study (iterations 21 and 22);
- declare instruction-level tuning largely exhausted and ask for new decompositions (iteration 22);
- say that reaching the target needs "a structural change" and name dimensions to explore (iteration 28);
- identify long single sequences as the largest remaining gap (iteration 57).

![Running best score against spend for the MI350X run, with vertical markers where the operator's technical briefings arrived, all of them after the 300 dollar comparison point](/imgs/blogs/evolving-agent-teams-4.webp)

After the iteration 28 briefing, iteration 29 produced the "twin route", which a later briefing credits with moving the score after 13 flat iterations. I cannot prove cause from a sequence of events. Still, "diagnose the plateau and redirect the team" is exactly the supervisor's job, and here a person did part of it. The dataset card says the operator "set goals, budgets and GPU rules only", which I think undersells these notes, though it also publishes every one of them. The paper's appendix does not mention them.

To be fair, the matched comparison on this task is unaffected. It stops at \$300, where EAT has 2.13× and a solo agent 1.65×, and the first of these technical briefings arrives at about \$770.

**The supervisor is not cheap.** Adding up that run's ledger, I get about \$816 of \$3,018 on supervisor turns:

$$
\frac{816}{3018} \approx 27\%
$$

The operators replaced the supervisor session several times, at least twice because single turns had grown above \$25. A long-lived manager accumulates context just as workers do.

**The advantage shrinks near the top.** When both start from an already optimized Mac serving engine, the team and a solo agent are nearly tied at \$200: 1.056× against 1.047×. The team's benefit there was mostly that it got more done in the same 20 hours, reaching 1.083× after \$509.

**What would change my mind.** I would be fully convinced by five or more seeds per arm on one task, with the same model everywhere, comparing EAT against two controls: a fixed team with the same shared memory, and EAT with *randomly* chosen redesigns. The second control matters most. If shaking up the team at random recovers much of the gain, then the benefit is fresh context and variety, not diagnosis.

## What I'd build with this

These are my own extensions, not claims from the paper.

1. **A recommendation log.** In any multi-session agent project, keep a mandatory file of advice for the next session, separate from the log of results. It is the cheapest idea here and needs no supervisor.
2. **A measurement audit after two flat iterations.** Before trying new ideas, check that the local benchmark still predicts the official score. That was iteration 59's lesson.
3. **A temporary "worse is fine" budget.** Give one agent a branch where a lower score is allowed for a fixed spend, as long as it is on a design with a higher ceiling.
4. **A cheaper supervisor.** Start it fresh each iteration from a compact written history, and measure whether diagnosis quality drops.

Try the full loop when you have an automatic score you trust, a design space with several distinct families, and a budget in the hundreds of dollars. For a task one agent finishes in an afternoon, a solo agent plus a good notes file is the better deal.

## References

- Cao, Mao, Li, Gonzalez, Stoica. [Evolving Agent Teams](https://arxiv.org/abs/2610.36848). arXiv 2610.36848, 2026.
- Code: [caoshiyi/EAT](https://github.com/caoshiyi/EAT). Transcripts: [eva98/eat-evolution-traces](https://huggingface.co/datasets/eva98/eat-evolution-traces) (CC BY 4.0).
- [Multi-Agent Collaboration via Evolving Orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration): learning which agent should act next, a related but narrower form of adaptation.
- [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems): when more agents help and when they hurt.
- [Gated Delta Networks](/blog/paper-reading/large-language-model/gated-delta-networks): the recurrence behind two of the kernels here.
