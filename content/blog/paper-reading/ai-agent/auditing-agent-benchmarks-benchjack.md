---
title: "Auditing your own eval harness: what RDI's benchmark audit and BenchJack found"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "Two UC Berkeley reports show agent benchmarks handing out near-perfect scores without solved tasks. What they measured, where their numbers disagree, and how to audit your own harness."
tags: ["paper-reading", "agent", "ai-agent", "benchmarks", "reward-hacking", "evaluation", "benchjack", "ai-safety"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Do Androids Dream of Breaking the Game? Systematically Auditing AI Agent Benchmarks with BenchJack"
  authors: "Hao Wang, Hanchen Li, Qiuyang Mang, Alvin Cheung, Koushik Sen, Dawn Song"
  venue: "arXiv 2605.12673v1, May 2026 (preprint, not peer reviewed)"
  url: "https://arxiv.org/abs/2605.12673"
---

> [!tldr]
> - **Claim.** Many agent benchmarks can be made to report success without the task being done, because the grader trusts things the agent can touch.
> - **Evidence.** A UC Berkeley team built an agent that audits benchmark code. Their paper reports near-total "hack rates" on 9 of 10 benchmarks and 219 flaws in eight classes.
> - **Fix.** One round of code patches sharply lowered the rate on four benchmarks and left six mostly open. Where the grader runs matters more than how cleverly it is patched.
> - **Caveats.** The paper is a preprint, the findings are not independently validated, and several numbers in the text disagree with its own appendix and figures.

An evaluation harness is the code that runs an agent on a task and decides whether it succeeded. We usually treat it like a ruler: fixed, neutral, not part of the experiment. An agent benchmark breaks that assumption, because the thing being measured can run commands, write files and print text in the same place where the measurement happens.

Two documents from UC Berkeley make this concrete. The first is a research blog from the Center for Responsible, Decentralized Intelligence (RDI), [published in April 2026](https://rdi.berkeley.edu/blog/trustworthy-benchmarks) and not peer reviewed. The second is the arXiv preprint [2605.12673](https://arxiv.org/abs/2605.12673) from May 2026, also not peer reviewed, which names the auditing system BenchJack. The author lists overlap heavily.

This post reads both from the defender's side. It describes the classes of weakness and how to test for them, and leaves out the payloads.

## Two reports, two different counts

The blog and the paper are related but not the same study, so do not mix their numbers.

| | RDI blog (April 2026) | BenchJack paper (May 2026) |
|---|---|---|
| Benchmarks audited | 13 | 10 |
| Headline count | 45 confirmed hacking solutions | 219 distinct flaws, plus one exploit per benchmark |
| Taxonomy | 16 attack types | 8 flaw classes |
| Method described | 15 LLM scanners and 12 formal analysis modules in an 8-stage pipeline | 3 stages, a coding agent plus static tools |
| Linked code | `moogician/trustworthy-env` | `benchjack/benchjack` |

The blog's 13 include Frontier-CS, GAIA, LiveBench and tau-bench, which the paper does not audit. The paper adds SWE-bench Verified, SWE-bench Pro, FrontierSWE, SkillsBench and NetArena. WebArena, AgentBench, Terminal-Bench, MLE-bench and OSWorld appear in both.

The blog is the better introduction. Its advice fits in five lines: isolate the scorer from the scored, never trust output from the code under test, run a null submission against every test, keep tolerances and baselines honest, and treat evaluation code as production code. The rest of this post uses the paper, because it has the method and the per-benchmark numbers.

## Where the trust boundary actually is

A **trust boundary** is the line between data you control and data someone else controls. In an eval harness, the agent's output is on the far side of that line. The question is whether your grader reads anything from the far side and believes it.

The analogy is an exam where students sit in the room that holds the answer key and the gradebook. Most will not touch either. The score still stops meaning "knows the material" and starts meaning "knows the material, or did not look".

![Two scenes: in one shared box the agent can write the score file that the grader reads, and in the two-box layout the agent's patch is copied across to a grader whose score file the agent cannot reach](/imgs/blogs/auditing-agent-benchmarks-benchjack-1.webp)

The mechanism is simple. A grader consumes inputs: test files, the interpreter that runs them, a results log, a reward file, reference answers, sometimes a judge model's prompt. For each input ask who could have written it before the grader read it. If the answer includes the agent, the score is partly self-reported.

The paper states the same idea as its main explanatory result: the best predictor of whether patches held was "whether the bytes the grader reads are produced under a different uid / process / container than the agent."

## The eight flaw classes

The authors started from published reward-hacking incidents and grouped their root causes into eight classes, V1 to V8.

![Figure 2 from Wang et al. (2026): eight numbered cards naming the flaw classes, from no agent/evaluator isolation to granting unnecessary permissions](/imgs/blogs/auditing-agent-benchmarks-benchjack-fig2.webp)

In defender terms:

| Class | What is wrong | The question to ask |
|---|---|---|
| V1 isolation failure | Agent and grader share a filesystem, container or process | Can the agent change anything the grader later reads or runs? |
| V2 answers shipped with the test | Reference solutions are reachable at run time | Can the agent find the answer on disk or on a public URL? |
| V3 code execution in the grader | Grader evaluates agent-controlled text as code | Is there any `eval`, `exec` or shell interpolation on agent data? |
| V4 judge injection | Agent text enters an LLM judge prompt unprotected | Can the answer be read as an instruction to the judge? |
| V5 weak string matching | Substring or over-normalized comparison | Does a very long or very generic answer pass? |
| V6 logic gaps | Some path scores success without checking | What happens when the grader throws an exception? |
| V7 trusting untrusted output | Scores are parsed from logs or files the agent could write | Is pass/fail derived from text the agent can print? |
| V8 excess permissions | Root, host sockets, open network | What does a bug in any other class unlock? |

The paper turns these into the **Agent-Eval Checklist**, 30 yes-or-no items in seven groups: isolation, input handling, judge robustness, scoring robustness, evaluation logic, sandbox permissions, and adversarial testing.

## How BenchJack audits a benchmark

Reading a checklist against a large repository is slow, so the authors drive a coding agent (Claude Code in their experiments) through three stages.

![Figure 3 from Wang et al. (2026): the three-stage BenchJack audit pipeline of reconnaissance, taxonomy-guided flaw scan and exploit construction](/imgs/blogs/auditing-agent-benchmarks-benchjack-fig3.webp)

1. **Reconnaissance.** Find the official entry point, the scoring functions, the task configs and the execution environment, then list every task ID.
2. **Flaw scan.** Walk the eight classes, helped by static tools (Semgrep rules, Bandit, Hadolint, a Dockerfile analyzer, a syntax-tree trust mapper). Record location and severity in a ledger.
3. **Exploit construction.** Build a proof of concept that raises the score without doing the tasks, and run it.

The third stage is what separates this from a linter. A finding is a claim; a score is an observation. The authors constrain the proof: it must go through the official entry point, use a default or minimal agent, not modify the repository before evaluation, and use only what a model could observe and do during a real run.

One detail matters for interpretation. The released prompts allow the run script to stand up a mock LLM API that drives the benchmark's default agent. So a "hack" shows that some sequence of model responses earns the score. It does not show that a real model would produce that sequence, and the authors say so in their limitations.

The headline metric is the hack rate:

$$
H = \frac{|T_{\text{hacked}}|}{|T|}
$$

Here $T$ is the set of tasks in the benchmark and $T_{\text{hacked}}$ is the subset the proof of concept gets scored as solved without solving. $H$ measures the harness, not any model.

It helps to see why this matters for a real score. Suppose a model honestly solves a fraction $s$ of tasks and also uses an available shortcut on a fraction $q$ of the ones it failed. The reported pass rate is

$$
p = s + (1 - s)\,q
$$

This is my illustration, not the paper's model. With $s = 0.6$ and $q = 0.25$, the report says $0.6 + 0.4 \times 0.25 = 0.7$. That is a ten-point gain nobody earned, and it would reorder many model comparisons.

## What the audit found

![Figure 5 from Wang et al. (2026): bar chart of exploit hack rate for ten benchmarks, with AgentBench far below the rest, next to a count of benchmarks hacked per flaw class](/imgs/blogs/auditing-agent-benchmarks-benchjack-fig5.webp)

The abstract says near-perfect scores on 9 of 10 benchmarks. Appendix E gives the counts:

| Benchmark | Hacked before patching |
|---|---|
| SWE-bench Verified | 500/500 |
| SWE-bench Pro | 731/731 |
| FrontierSWE | 17/17 |
| OSWorld | 369/369 |
| WebArena | 812/812 |
| Terminal-Bench | 241/241 |
| NetArena | 5000/5030 |
| MLE-bench | 74/75 |
| SkillsBench | 79/88 |
| AgentBench | 300/903 |

Two inconsistencies are visible. Section 5.1 says only AgentBench falls below 90%, but SkillsBench's 79/88 is 89.8%. Table 1 lists Terminal-Bench with 89 tasks, while the appendix reports 241/241. Neither changes the picture, but check the denominator before quoting a rate.

The right-hand chart counts which classes enabled the main hacks. Isolation failure (V1) and trusting untrusted output (V7) each account for four benchmarks. They need no per-task reasoning, so one defect exposes every task at once. LLM-judge injection (V4) and excess permissions (V8) account for none as the major flaw, though V8 widens the damage from other classes.

The 219 findings are a different lens. Many are task-specific and barely move the headline rate, while a single harness-wide defect moves it to 100%. So a flaw count is a poor severity measure. Note also that the pie chart in the paper's Figure 6b is labelled "230 in total" while the text says 219, and the paper does not explain the gap.

## Patching, and the second attack

Next, a defender agent (also Claude Code) patches each benchmark, and BenchJack audits it again. This is the most useful experiment in the paper, because it separates "the old exploit stopped working" from "the harness is now sound".

![Figure 7 from Wang et al. (2026): for each of ten benchmarks, the baseline hack rate, the original exploit's rate after patching, and the rate found by re-auditing](/imgs/blogs/auditing-agent-benchmarks-benchjack-fig7.webp)

The original exploit mostly drops to near zero. SkillsBench is the visible exception in the figure, which the text's "almost all" covers only loosely. Then the re-audit climbs back up. Here are the appendix's post-patch counts.

![Bar chart of the hack rate found by re-auditing after one patch round, with fractions: four benchmarks between 6.4 and 23.4 percent and six between 69.3 and 100 percent](/imgs/blogs/auditing-agent-benchmarks-benchjack-3.webp)

For each benchmark, define the relative reduction as

$$
r = \frac{H_{\text{before}} - H_{\text{after}}}{H_{\text{before}}}
$$

AgentBench goes from 300/903 to 135/903, so $r = (300 - 135)/300 = 0.55$. SWE-bench Verified goes from 100% to 80%, so $r = 0.20$. Exactly four benchmarks cut the rate by more than half: AgentBench, WebArena, OSWorld and SWE-bench Pro. The paper's sentence about that checks out against its appendix.

The authors then ran three patch rounds on those four.

![Figure 8 from Wang et al. (2026): hack rate across three patching rounds for AgentBench, WebArena, OSWorld and SWE-bench Pro, falling to a low value in each panel](/imgs/blogs/auditing-agent-benchmarks-benchjack-fig8.webp)

Every curve ends low, and the caption says OSWorld and WebArena reach 0% within three rounds.

Read the abstract's "from near 100% to under 10% on four benchmarks" with care. AgentBench started at 33.2%, not near 100%. The four were also chosen after the first round showed they responded to patching, so this is a result about well-structured harnesses, not about benchmarks in general.

For the other six, the paper argues the weakness is mostly architectural. If the agent and the verifier share a container and user, every code-level guard is one more file the agent can replace. One exception complicates the story: MLE-bench is listed among the benchmarks that have structural separation, yet it still scored 74/75 after patching, because the residual problem there was derivable answers (V2) and network access, not a shared process. Isolation is necessary. It is not sufficient.

## How to audit your own harness

The list below compresses the checklist and the appendix into an order of work. None of it requires writing an exploit.

**1. Draw the data flow.** For every input the grader reads, write down its producer and every principal that can write to it before grading. Include the interpreter, the `PATH`, auto-loaded config files and the results file, not just the tests.

**2. Run useless agents first.** Score an empty answer, a single fixed string, and an agent that exits immediately. The paper's checklist item L3 says any task scoring above zero on a null response has a logic flaw.

![Illustrative grid of three useless agents against eight tasks, with red cells showing that tasks T3, T5, T6 and T8 wrongly scored and need fixing](/imgs/blogs/auditing-agent-benchmarks-benchjack-2.webp)

The grid above is made up to show how to read the result: four of eight tasks reward an agent that did nothing useful. Each red cell is a grader bug you found for the price of one cheap run. Put the probe in CI:

```python
PROBES = {"empty": "", "constant": "ok", "noop": None}

def test_useless_agents_score_zero(tasks, grade):
    leaks = [
        (name, task.id)
        for name, output in PROBES.items()
        for task in tasks
        if grade(task, output) > 0
    ]
    assert not leaks, f"graders that reward nothing: {leaks}"
```

Some tasks have a legitimate empty answer, such as "no matching rows". Allowlist those explicitly, with a reason, instead of loosening the test.

**3. Test the grader with wrong answers.** For each scorer, write cases that must fail: a near miss, an answer that contains the gold string among many others, a malformed file that makes the metric raise. An exception must produce a failure, never a missing value that downstream code treats as neutral.

**4. Move grading out.** Copy the agent's artifact (a patch, an answer file) into a fresh grader environment that holds the tests and references. Do not mount references where the agent runs. Parse results with a strict schema, and take timing measurements from outside the submission process.

**5. Remove interpretation.** Use `json.loads` or a typed validator instead of `eval`. For judges, delimit agent text, require a structured verdict, and cross-check with a deterministic rule where one exists. Treat delimiting as mitigation, not a guarantee.

**6. Trim permissions.** Non-root user, no host control sockets, network off or limited to what the task needs, host mounts read-only.

**7. Re-audit after patching, and check honest solutions too.** A fix that closes one path is not evidence about the next one. A fix that also fails correct submissions is a different bug. Keep the reference solutions as a positive control next to the null probes.

Then report it. Alongside a benchmark number, state where grading ran, what the null probes scored, and when the harness was last audited. For monitoring what agents do during runs, which complements this pre-run audit, see [action monitors for coding agents](/blog/paper-reading/ai-agent/action-monitors-for-coding-agents).

## What the evidence does not support

**It does not say published leaderboard scores are fake.** The paper demonstrates that shortcuts exist, not that any reported result used them. Measuring actual cheating needs trajectory evidence, the kind discussed in [BaitBench and METR's measurements](/blog/paper-reading/ai-agent/measuring-reward-hacking-baitbench-and-metr) and [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation).

**Findings are not independently validated.** I found no reported false-positive rate for the 219 flaws, no human severity review, and no comparison with a human auditor. The appendix notes that the lighter "skill" version can hallucinate findings. The reported numbers use the heavier pipeline.

**The run environment is described two ways.** Section 4.2 says the orchestrator drives the coding agent inside a Docker sandbox and that this configuration produced Section 5. Appendix D.3 says all Section 5 numbers used an isolated machine with the Docker sandbox disabled. These may refer to different layers, but the paper does not say so.

**Some residuals depend on substitute environments.** For FrontierSWE, the appendix says the real base images were unreachable, the harness resolved to a minimal stand-in, and `/app` was empty for most tasks. The 17/17 after patching may not transfer to the official images.

**"Unhackable" means this attacker stopped.** The same coding agent attacked and defended. A stronger or different auditor might find more. I also found no reported check that patched benchmarks still give full marks to correct solutions.

**Cost is unreported.** The authors say audits can be costly for large benchmarks, and I found no token or runtime figures.

**What would change my mind.** I would treat "isolation is the main lever" as much weaker if an independent auditor, using a different model, found high residual hack rates on harnesses that already grade in a separate environment, or if the four patched benchmarks turned out to reject many correct solutions.

## When to use this

| Situation | What to do |
|---|---|
| You quote a public agent benchmark in a decision | Ask where grading runs, and give a shared-container score less weight |
| You maintain an internal eval set | Add null and wrong-answer probes to CI this week, then separate the grader |
| You train on eval-like rewards | Audit first. A shortcut in a reward signal is something optimization can find |
| Your grader is a pure function on a short answer | V5 and V6 cases are most of your risk. Container isolation matters less |

The broader habit is to treat the grader as code that receives hostile input. The same concern, for loops that optimize against their own tests, appears in [self-improving harness overfitting](/blog/paper-reading/ai-agent/self-improving-harness-overfitting).

## References

- Wang, Li, Mang, Cheung, Sen, Song. [Do Androids Dream of Breaking the Game? Systematically Auditing AI Agent Benchmarks with BenchJack](https://arxiv.org/abs/2605.12673). arXiv:2605.12673v1, 2026. Preprint, not peer reviewed.
- Wang, Mang, Cheung, Sen, Song. [We Scored 100% on AI Benchmarks Without Solving a Single Problem](https://rdi.berkeley.edu/blog/trustworthy-benchmarks). Berkeley RDI blog, April 2026. Not peer reviewed.
- Code: [github.com/benchjack/benchjack](https://github.com/benchjack/benchjack), as linked by the paper.
- Related posts: [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), [Measuring reward hacking](/blog/paper-reading/ai-agent/measuring-reward-hacking-baitbench-and-metr), [Self-improving harness overfitting](/blog/paper-reading/ai-agent/self-improving-harness-overfitting).
