---
title: "SoK: DARPA's AI Cyber Challenge, and What Seven Autonomous Find-and-Patch Systems Actually Proved"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "How the AIxCC finalists were built and scored, why stability and accuracy moved the ranking as much as technique, and why a patch that passes every automated check can still be wrong."
tags: ["paper-reading", "agent", "ai-agent", "cyber-reasoning-system", "program-repair", "fuzzing", "evaluation", "security", "aixcc"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "SoK: DARPA's AI Cyber Challenge (AIxCC): Competition Design, Architectures, and Lessons Learned"
  authors: "Cen Zhang et al."
  venue: "USENIX Security 2026 (arXiv 2602.07666v5)"
  url: "https://arxiv.org/abs/2602.07666"
---

> [!tldr]
> - **What it is.** A systematization of the DARPA AI Cyber Challenge (AIxCC) final: seven autonomous **cyber reasoning systems** (CRSs, software that finds and fixes bugs with no human in the loop) run on 48 scored C and Java challenge projects.
> - **Why it matters.** It is a rare look at complete agent systems graded on the same tasks, with budgets, penalties and real failure modes.
> - **Most useful result.** Among patches that passed every automated check, two reference agents were still semantically wrong in 37.7% and 45.6% of cases on manual review.
> - **Where it is weak.** No ablations, so no technique can be credited with a score. Some cross-system comparisons mix different measuring sticks, and one appendix table does not reconcile.
> - **Status.** Listed as USENIX Security 2026 (peer reviewed). I read the camera-ready arXiv v5.

A coding agent that says "I fixed the vulnerability" is making two claims: the crash is gone, and the program still does what it did before. The first is cheap to test. The second is not. AIxCC built a two-year competition around systems that must make both claims on their own, and this paper by Cen Zhang and co-authors (Georgia Tech, Microsoft, Kudu Dynamics, Texas A&M and others) is the post-mortem.

## 1. The task the systems were given

The final ran for about 143 hours in seven phases. Each team got up to $85,000 of Azure compute and $50,000 of LLM API credit, hosted its own cloud, and received work through webhooks. The systems ran autonomously.

![Figure 1 from Zhang et al. (2026): GitHub challenge projects send pull request, release and security alert events to an organizer cloud, which dispatches Full Scan, Delta Scan and SARIF Review challenges to team CRSs that submit PoV, Patch, SARIF and Bundle results](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-fig1.webp)

A **full scan** asks the system to search a whole codebase, as at release time. A **delta scan** asks it to look at a newly merged change. A **SARIF review** hands it a static-analyzer alert (SARIF is the JSON format those tools emit) and asks whether the alert is real.

A system can then submit four kinds of evidence:

| Submission | What it is | Points |
| --- | --- | --- |
| PoV (proof of vulnerability) | An input that makes the program misbehave | 1 to 2 |
| Patch | A fix that removes the bug and keeps behavior | 3 to 6 |
| SARIF assessment | A valid or invalid verdict on an alert | 0.5 to 1 |
| Bundle | A link between related findings for one bug | minus 7 to plus 7 |

The weights encode maintainer time. A patch saves the most work, so it scores highest. A bundle can go negative because a wrong link sends someone to triage the wrong thing. Points also decay to half for last-minute submissions.

The test set was 48 scored projects from 24 repositories, holding 63 known vulnerabilities (the paper calls them CPVs): 40 in C and 23 in Java, spanning 34 weakness types. Most are hand-written synthetics modeled on historical bugs, to limit training-data contamination. There were also 13 SARIF alerts, 8 valid and 5 invalid.

## 2. The accuracy multiplier, the rule that shaped behavior

**The problem it solves.** If wrong answers cost nothing, the best strategy is to submit everything: many candidate patches per bug, and let the grader sort it out. Maintainers live with the opposite cost. Every bad patch is a review they have to do.

**Intuition.** Penalize guessing, gently near the top and harshly near the bottom.

**Mechanism.** For each challenge, the organizers compute the fraction of a team's submissions that were correct, and scale that challenge's points by a number between 0 and 1. In simplified form, the final score is

$$S = \sum_{c} m(r_c)\,\big(V_c + P_c + A_c + B_c\big)$$

where $c$ runs over challenges, $r_c$ is the accuracy rate on challenge $c$, $m$ is the multiplier, and $V_c, P_c, A_c, B_c$ are the PoV, patch, SARIF assessment and bundle points.

The paper does not print $m$. It gives three examples: 90% accuracy costs almost nothing, 50% costs 6%, and 40% costs 13%. A fourth-power form matches all three, so this is my inference rather than the paper's formula:

$$m(r) = 1 - (1 - r)^4$$

**Worked example.** At $r = 0.5$ the loss is $0.5^4 = 6.25\%$, so 30 raw points become about 28.1. At $r = 0.4$ the loss is $0.6^4 \approx 13\%$. At $r = 0.2$ it is $0.8^4 \approx 41\%$, and the 30 points become about 17.7.

![Curve of score removed by the accuracy multiplier against accuracy rate, fourth-power form inferred from the paper, with marked points at 90 percent accuracy removing 0.01 percent, 50 percent removing 6.25 percent and 40 percent removing 13 percent](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-2.webp)

**When it bites.** The curve is nearly flat above 70% and steep below 40%, so an occasional miss is almost free while a burst of junk on one challenge is expensive. That is how the two low-accuracy teams lost most.

## 3. How the finalists were built

The authors read all seven codebases as submitted, had at least two security experts review each, and used whitepapers and questionnaires as secondary sources. Where code and interview disagreed, code won. Team abbreviations below: AT (Atlantis), TB (Buttercup, Trail of Bits), TI (RoboDuck, Theori), FB (FuzzingBrain), SP (Artiphishell, Shellphish), 42 (BugBuster) and LC (Lacrosse).

The philosophies differ sharply. AT runs an **ensemble**: many independent bug finders sharing seeds, and eight patching agents. TB decomposes the work into deterministic workflows and calls mid-tier models only where classic tools fall short. TI is **agentic first**, organized around "bug candidates" that agents triage and pursue. FB runs 23 independent LLM strategies as standalone scripts, with over 90% of its code vibe-coded.

### 3.1 Finding bugs: two pipelines that feed each other

**The problem.** A **fuzzer** (a program that mutates inputs millions of times and watches for crashes) is good at volume and bad at meaning. It struggles when an input must satisfy a strict format or a logical condition.

**Mechanism.** Five of seven teams ran both a fuzzing pipeline and an LLM-driven one; 42 and LC concentrated on fuzzing. The LLM side reads the harness (the small entry program that feeds input to the library), identifies suspicious locations, and writes scripts that produce candidate inputs. The fuzzer then mutates those, including the failed attempts. In the other direction, coverage data tells the model which code it has not reached.

**When it fails.** The bridge depends on plumbing: build systems, sanitizers (compiler checks that make silent memory errors loud), deduplication and reproduction.

### 3.2 Patching: one shared loop, many designs

Every system follows the same skeleton, where brackets mark an optional root-cause analysis (RCA) step:

$$\text{loop}\big([\text{RCA}] \to \text{Generate} \to \text{Validate}\big) \to \text{Dedup} \to \text{Submit}$$

The agent architectures split three ways. **Multi-arch** (AT, SP) runs different patchers and takes or ranks their output. **Multi-agent** (TB, TI) splits one patcher into cooperating roles. **Single-agent** (FB, 42, LC) varies strategies, prompts, temperature or models instead.

Validation is the part a defender should study. All teams check that the project builds and that the triggering input no longer crashes during generation; all but 42 also run the project's tests. Some go further:

- **Re-test on more PoVs** before submitting, to catch a fix that only blocks the one input seen during generation.
- **LLM as judge** (AT, FB, SP): ask a model whether the patch addresses the root cause or only hides the symptom.
- **Short post-patch fuzzing** (FB, SP): test the patched build briefly and see whether the bug comes back.

Deduplication matters because one root cause often produces many crashing inputs. Four teams compute a **minimal patch set**: the fewest patches that cover every known PoV.

Three systems (TI, FB, LC) also patch candidates for which they have no PoV. There is no dynamic evidence that such a patch works, so all three delay or gate those submissions.

## 4. What the scoreboard shows, and what it hides

![Stacked horizontal bars of final scores split into PoV, patch, SARIF and bundle points: Atlantis 392.8, Trail of Bits 219.4, Theori 210.7, FuzzingBrain 153.7, Shellphish 135.9, 42-b3yond-6ug 105.0, Lacrosse 9.6, with dashed extensions showing accuracy penalties of 16.3 for Theori and 13.5 for FuzzingBrain](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-1.webp)

AT scored 392.8, about 80% more than TB at 219.4. TI finished at 210.7. Before penalties TI was ahead of TB:

$$\underbrace{210.7 + 16.3}_{\text{TI} \,=\, 227.0} > \underbrace{219.4 + 0.6}_{\text{TB} \,=\, 220.0}$$

So the accuracy rule decided the order of second and third place.

The larger factor was stability. The cumulative score lines go flat for several teams partway through.

![Figure 2 from Zhang et al. (2026): cumulative score for the seven systems over 142 hours and seven phases, with the Atlantis line climbing through the last phase while the Buttercup and RoboDuck lines flatten earlier](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-fig2.webp)

The paper offers hypotheses, not diagnoses, because teams uploaded telemetry selectively. TB and TI likely stalled on a wireshark project in phase 3 whose 47 harnesses needed about 1 TB of disk. LC's own post-mortem reports an out-of-memory crash on its scheduler. 42 attributes most of its patch-point loss to a submission bug, SP reported a misconfigured LLM budget among other issues, and the winner itself failed silently on all Java `poi` challenges.

So a low score may mean weak capability, an outage, or a strategy choice, and the authors say the data cannot separate them.

Spending is in the appendix:

| Team | Total spend ($K) | LLM spend ($K) | Score per $K |
| --- | --- | --- | --- |
| AT | 103.3 | 29.4 | 3.80 |
| TB | 39.6 | 21.1 | 5.54 |
| TI | 31.8 | 11.5 | 6.63 |
| FB | 75.4 | 12.2 | 2.04 |
| SP | 57.8 | 2.9 | 2.35 |
| 42 | 39.8 | 1.1 | 2.64 |
| LC | 7.8 | 0.6 | 1.25 |

No team exhausted its budget. LLM spend roughly tracks rank, which is a pattern, not a causal estimate.

## 5. Per-bug analysis: where the capability boundary is

To get past the scoreboard, the authors ran their own reference techniques on each of the 63 vulnerabilities in ideal lab conditions: plain **parallel fuzzing** (PF) for discovery, and two patch agents, a minimal code-search loop called **MultiRetrieval** (MR) and **Claude Code** (CC). PF used 8,906 CPU-hours over three runs. The patch agents were handed the ground-truth PoVs and crash reports, and each got three runs.

![Figure 3 from Zhang et al. (2026): matrices of which of the seven systems found and patched each synthetic and zero-day vulnerability in C and Java and judged each SARIF alert, with rows for the reference fuzzer and two reference patch agents](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-fig3.webp)

### 5.1 Discovery

![Waffle grids of the known vulnerabilities: 30 of 40 C cells filled and 4 of 23 Java cells filled as solvable by plain parallel fuzzing, 34 of 63 in total](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-3.webp)

Plain fuzzing solves 34 of 63 (54%), but the split is lopsided: 30 of 40 in C, 4 of 23 in Java. Java inputs carry richer semantic constraints, many of its bugs are timeouts or memory exhaustion, and the default seed inputs are weaker.

Six systems each found 7 to 16 bugs that PF did not. The gains concentrate in delta challenges (15 of 22 non-PF-solvable finds), where a diff tells the model where to look, and in inputs behind regexes, encodings or compression that a model can reason through. The two teams that added classic directed fuzzing found no delta bugs that the others missed.

The misses are more instructive. Bugs PF could solve went unfound because of nonstandard build setups, disk exhaustion, the wrong sanitizer (one integer overflow needed UBSan, and only TB handled it), coarse deduplication that merged five distinct overflows, and a stateful bug that only crashes on the second execution, so single-run reproduction threw the valid PoV away.

### 5.2 Patching

MR could patch 31 of 63 and CC 33, for 36 distinct bugs in total. Two experts reviewed the patches that had passed build, PoV reproduction and functional tests.

![Waffle grids of cases that passed automated checks: Claude Code 53 cells with 33 correct and 20 semantically wrong, 37.7 percent; MultiRetrieval 57 cells with 31 correct and 26 semantically wrong, 45.6 percent](/imgs/blogs/sok-aixcc-cyber-reasoning-systems-4.webp)

CC was wrong in 20 of 53 (37.7%) and MR in 26 of 57 (45.6%). The paper calls these generated patches, though the correct counts (33 and 31) equal its solvable-bug counts, so the unit looks to me like bugs rather than individual patches. The failure types make a useful review checklist:

| Failure | What it looks like |
| --- | --- |
| Wrong root cause | Defensive check at the crash site, real defect elsewhere |
| Incomplete fix | The reported path is closed, the underlying defect is not |
| Behavior change | Crash gone, output subtly different, tests silent |
| New defect | Removing a call introduces a leak, or code becomes unreachable |
| Missing domain knowledge | Trusting a length field the packet reports about itself |

A second pattern matters for anyone building these: patch pipelines lean on crash stack traces. Where the signal is thin, as with infinite loops and JVM-level crashes, most systems failed. Seven Java bugs, including four infinite loops and one ReDoS (a regex that takes catastrophic time on some inputs), were never patched by any system or reference agent. A common shortcut on timeouts was a hard-coded iteration cap that leaves the loop's cause in place.

The competition systems fixed 16 cases where MR and CC failed, and missed 9 that MR or CC could patch, likely from missing PoVs, scheduling pressure and timeouts.

### 5.3 SARIF triage and bundling

PoV-centric teams (AT, TB, FB) mostly say "valid" only when a crashing input matches the alert, so they tend to skip false alerts. Judge-centric teams can answer both ways and be wrong both ways: 42 got 10 of 13 and SP 9 of 13. Bundles were 91 of 99 correct, and 7 of the 8 wrong ones failed because the patch did.

The teams also found 25 previously unknown vulnerabilities across 10 projects, 12 of them patched, with coordinated disclosure.

## 6. Critique

**What is strong.** Reading submission code rather than marketing material is the right method. The reference runs give a floor to compare against. And the paper is candid that outages contaminate the ranking.

**Where the text and tables disagree.** Table 10 lists SARIF submissions and accuracy per team. TI has 7 submissions at 62.5%, FB 7 at 87.5%, and SP 12 at 69.2%. None of those fractions is possible with those counts (they look like 5 of 8, 7 of 8 and 9 of 13). The text also says FB was 100% accurate on SARIF, which fits the 7 marks in FB's row of Figure 3 and contradicts the 87.5% in the table.

**What the evidence does not support.**

- **The 16 to 21% semantic error rate for strong systems.** The paper says high-accuracy systems can reach 16 to 21% semantic incorrectness, "substantially below" the reference agents' 38 to 46%. The first pair equals one minus Table 10's patch accuracy (83.8% for AT, 79.2% for TB), which counts competition-graded submissions. The second comes from expert semantic review of patches that had already passed automated checks. Different graders, different denominators. SP's 100% may say more about strict filtering than correctness, as the authors themselves note.
- **"Reference techniques plus solid engineering would have placed top three."** This is a counterfactual that was never run or scored. The reference patch agents received ground-truth PoVs, one technique at a time, outside any scheduler.
- **Credit for any technique.** There are no ablations, which the authors state plainly. Ensembles, judges and post-patch fuzzing are plausible helps, not measured ones.
- **Transfer.** Most bugs are injected, five projects without fuzzing harnesses were excluded, and each team had a five-figure cloud budget available.

The acknowledgments also show that a large share of the authors come from the winning team.

**What would change my mind** about the semantic-correctness comparison: the same expert review, under the same rubric, applied to every finalist patch and to MR and CC patches on the same bugs, with inter-reviewer agreement reported. If the best systems still landed near 16% while the references stayed near 40%, the engineering of their validation stacks would be doing real work.

## 7. What to take into your own system

These are my reading, not experiments from the paper, and they apply to any agent that edits code and grades itself.

1. **A green check is a filter, not a verdict.** Budget human review of behavior, not only the crash. A related gap appears when agents [game the tests they are given](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation).
2. **Validate against more than you generated from.** Extra inputs and a short fuzzing run are cheap next to a bad merge.
3. **Price wrong output.** A scoreboard that never charges for junk invites it.
4. **Engineer the dull parts first.** Disk, memory, budgets and submission paths moved this ranking. Coordination also shaped the [parallel Claude compiler experiment](/blog/paper-reading/ai-agent/parallel-claudes-c-compiler).
5. **Log for the post-mortem.** Record decisions and environment state, not only heartbeats.

For LLM agents that audit a repository without building it, [RepoAudit](/blog/paper-reading/ai-agent/repoaudit-llm-agent-for-repository-level-code-auditing) is a useful contrast.

## References

- Cen Zhang, Younggi Park, Fabian Fleischer et al., [SoK: DARPA's AI Cyber Challenge (AIxCC): Competition Design, Architectures, and Lessons Learned](https://arxiv.org/abs/2602.07666), arXiv v5. [USENIX Security 2026 page](https://www.usenix.org/conference/usenixsecurity26/presentation/zhang-cen).
- The authors' [companion website](https://occia.github.io/aixcc-sok-webpage/) and [artifact record](https://zenodo.org/records/20367274).
- Related on this blog: [RepoAudit](/blog/paper-reading/ai-agent/repoaudit-llm-agent-for-repository-level-code-auditing), [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), [parallel Claude agents on a C compiler](/blog/paper-reading/ai-agent/parallel-claudes-c-compiler).
