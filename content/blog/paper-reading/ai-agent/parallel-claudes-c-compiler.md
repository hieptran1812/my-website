---
title: "Sixteen Claudes, One Git Repo, No Orchestrator: Reading Anthropic's C Compiler Experiment"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How a team of parallel Claude agents coordinated through lock files and git to build a C compiler, where that protocol leaked, and what the public commit history adds to the company's account."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "coding-agents", "agent-harness", "claude", "compilers", "git"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Building a C compiler with a team of parallel Claudes"
  authors: "Nicholas Carlini (Anthropic)"
  venue: "Anthropic engineering blog, February 5, 2026 (company post, not peer reviewed)"
  url: "https://www.anthropic.com/engineering/building-c-compiler"
---

> [!tldr]
> - **What it is.** An [Anthropic engineering post](https://www.anthropic.com/engineering/building-c-compiler) by Nicholas Carlini. It is a company post, not a peer-reviewed paper, and it reports one run of one project.
> - **Claim.** 16 Claude Opus 4.6 agents, nearly 2,000 Claude Code sessions, two weeks and just under \$20,000 produced a 100,000-line Rust C compiler that builds Linux 6.9 on x86, ARM and RISC-V.
> - **Coordination.** No orchestrator agent. Each agent claims work by writing a text file into the shared git repository, and git's push rejection settles ties.
> - **Real lesson.** The harness, especially the test oracle, did more of the coordinating than the lock files did.
> - **Where it leaks.** A file lock only collides on an identical filename. The public history shows one job claimed three times under three names within a minute.

Most multi-agent designs put somebody in charge: a planner that splits the work, or a manager that reads reports and reassigns tasks. This experiment put nobody in charge. Sixteen copies of one model were each dropped into a container, pointed at the same repository, and told to find something useful to do.

It mostly worked. Because the repository is [public](https://github.com/anthropics/claudes-c-compiler) under a CC0 license, the account can be checked against 3,982 commits. Everything labelled as coming from the history below is my own reading of it, not something the post claims.

![Still from the demo video in Anthropic's engineering post: a Linux boot log from a kernel built with Claude's C Compiler](/imgs/blogs/parallel-claudes-c-compiler-fig1.webp)

*Still from the demo video embedded in Carlini (2026): a Linux kernel built by the compiler reaching a shell prompt. Credit: Anthropic.*

## The loop: an agent that never stops

The first problem is small and basic. An interactive coding agent solves part of a long task and then stops to ask what to do next. With no human watching, the run ends there.

The fix is a shell loop. Think of a factory shift with no end: as soon as one worker clocks out, a fresh one with no memory of yesterday walks in and reads the notes on the wall. The post's harness is essentially this:

```bash
while true; do
    COMMIT=$(git rev-parse --short=6 HEAD)
    LOGFILE="agent_logs/agent_${COMMIT}.log"
    claude --dangerously-skip-permissions \
           -p "$(cat AGENT_PROMPT.md)" \
           --model claude-opus-X-Y &> "$LOGFILE"
done
```

The prompt tells the agent to break the problem into small pieces, track what it is doing, pick the next thing, and keep going. The permission flag is why the post says to run this in a container and not on your own machine.

Each pass is a new session with an empty context window. So all memory has to live in the repository: code, tests, READMEs, progress files. The averages are worth computing:

$$
\frac{2\times 10^{9}\ \text{input tokens}}{2000\ \text{sessions}} = 10^{6},
\qquad
\frac{1.4\times 10^{8}\ \text{output tokens}}{2000\ \text{sessions}} = 7\times 10^{4}
$$

So a typical session read about a million input tokens, wrote about 70,000, and cost about ten dollars. These are means from the post's totals. It gives no distribution, so we cannot tell whether most sessions were short and a few ran enormous.

## The lock: coordination through the filesystem

The problem now is that sixteen loops reading the same repository will tend to notice the same broken thing. The analogy is a shared whiteboard where you write your name next to a chore before starting it. The difference is that this whiteboard is replicated: every agent has a private copy and finds out about the others only when it synchronizes.

The setup is bare. A bare git repository is mounted at `/upstream` in every container. Each agent clones it to `/workspace` and pushes back when done. The protocol has three steps:

1. Claim a task by writing a text file into `current_tasks/`, for example `parse_if_statement.txt`, then push.
2. Do the work, pull, merge others' changes, push, and remove the lock.
3. The session ends and the loop starts a new one.

![Two agents writing the same lock file, with the second push rejected by the shared git repository](/imgs/blogs/parallel-claudes-c-compiler-1.webp)

The clever part is that no lock server exists. A git push succeeds only if the remote branch has not moved past what you built on. Written as a rule, a push of commit $c$ is accepted when

$$
\text{head}(\text{upstream}) \in \text{ancestors}(c)
$$

where $\text{head}(\text{upstream})$ is the newest commit on the shared branch and $\text{ancestors}(c)$ is everything $c$ was built on top of. This is a compare-and-swap: the write lands only if the value you read is still current. A rejected agent must pull. It then sees the other lock and picks something else, in the figure `codegen_function_definition.txt`.

Note what triggers the refusal. Any concurrent push causes a rejection, even one touching unrelated files. The pull then merges cleanly. The claim itself only fails if the merged tree already holds a file at **the same path**. So the lock's real key is a filename, which a language model invents on the spot.

### A worked example from the history

On January 23, the first day of the run, three lock commits landed inside 58 seconds:

| Time (UTC) | Lock file added |
|---|---|
| 03:52:09 | `implement_driver_compilation_modes.txt` |
| 03:52:31 | `implement_compiler_driver_modes.txt` |
| 03:53:07 | `implement_driver_flags_D_S_c_E.txt` |

All three describe handling the `-S`, `-c`, `-E` and `-D` command-line flags. Three different names, so git saw three unrelated files and accepted all of them. At 03:57:24 an implementation commit landed and removed only the second lock. The other two files disappear inside later commits that are themselves locks for unrelated tasks.

![Timeline of three differently named lock files for the same driver task and a single implementation commit](/imgs/blogs/parallel-claudes-c-compiler-2.webp)

This does not prove three full implementations were written. It does show that the protocol did not stop one job from being claimed three times. The commits share one author name, so I infer, but cannot show, that three different agents made them. The post's sentence that git "forces the second agent to pick a different one" holds only when both agents choose the same string.

I also counted 32 commits whose subject releases a lock and says the work was already done or duplicated, with messages such as `Unlock: improve_stack_slot_coalescing (already done by another agent)`. That is a floor on visible waste, not an estimate of total waste, since an agent that silently discards its work leaves no message.

### Stale locks

A file lock has a second classic weakness: if the holder dies, the file stays. The post does not describe an expiry rule. The history shows improvised ones. Fourteen commits are titled `Starting new run; clearing task locks`. Two release a lock naming a stalled agent, such as `release lock: agent-98-368699 stalled`. One on the last day says `Remove stale task locks older than 2 hours`.

So recovery was partly a restart that wiped the board and partly agents judging each other. That is fine for a research prototype, but a system that needs this to run for a year wants a lease: a lock carrying an owner and an expiry that must be renewed.

## The test harness is the real coordinator

With no manager, what tells sixteen agents what to do? The failing tests do. The post puts it plainly: most of the effort went into the environment so Claude could orient itself without the author.

The design rules are about writing for a reader with a small attention budget and no clock:

- **Keep output short.** Print a few lines, log the rest to a file, and put `ERROR` and the reason on one line so `grep` finds it.
- **Pre-compute summaries** so the agent does not recount.
- **Sample by default.** The model cannot tell time and will happily run tests for hours, so a `--fast` option runs a 1% or 10% sample.

The sampling rule is neat. The sample is deterministic for each agent but random across machines. One agent can rerun it and trust that a new failure is a real regression, while the fleet together covers more than any single agent.

A rough model shows why. Suppose a change breaks $r$ tests, each agent samples a fraction $p$ of the suite independently, and there are $k$ agents. The chance that at least one agent sees at least one broken test is about

$$
P(\text{caught}) \approx 1 - (1-p)^{rk}
$$

With one broken test and $p = 0.1$, a single agent catches it with probability 0.10, and sixteen agents with about 0.81. At $p = 0.01$ those become 0.01 and about 0.15. This is my model, not a figure from the post. It assumes independent samples and that someone runs the suite after the change lands.

That gap matters. The post says that near the end, agents frequently broke existing functionality when adding features, and the author built a continuous integration pipeline with stricter enforcement. Sampled tests are a navigation aid. They are not a merge gate.

## When the tasks stop being independent

While there were many separate failing tests, parallelism was free: each agent took a different one. After the suites passed 99%, each agent took a different open-source project to compile. Then came the Linux kernel.

A kernel build is one giant pass-or-fail job. Every agent hit the same first bug, fixed it, and overwrote the others' changes. Sixteen agents did the work of roughly one.

A toy model makes the cliff visible. Say there are $m$ distinct open failures and each of $n$ agents picks one uniformly at random. The expected number of different failures being worked on is

$$
\mathbb{E}[\text{distinct}] = m\left(1-\left(1-\tfrac{1}{m}\right)^{n}\right)
$$

For $n = 16$: with $m = 1$ you get 1. With $m = 4$ you get 3.96, with $m = 16$ about 10.3, and with $m = 256$ about 15.5. Real agents do not choose at random, and locks push them apart. But locks cannot create tasks. When only one failure is visible, $m = 1$ and fifteen agents are idle or colliding.

![Expected distinct tasks covered by sixteen agents as the number of visible failures grows](/imgs/blogs/parallel-claudes-c-compiler-3.webp)

### The GCC oracle

The fix was to manufacture more visible failures. Think of finding a bad bulb in a string by swapping in known-good ones. GCC, an existing trusted compiler, is the known-good part.

The harness compiled most kernel files with GCC and only a random subset with Claude's compiler. If the kernel booted, the fault was not in that subset. If it broke, the harness narrowed by handing some of those files back to GCC. Different agents could now chase different faulty files at once.

![Toy bisection over eight kernel source files that isolates the one file Claude's compiler gets wrong](/imgs/blogs/parallel-claudes-c-compiler-4.webp)

Formally, let $F$ be the set of source files and $S \subseteq F$ the subset built by the new compiler. The oracle is a function

$$
\text{boots}(S) \in \{\text{yes}, \text{no}\}
$$

with $F \setminus S$ built by GCC. If exactly one file is faulty, halving $S$ finds it in about $\log_2 |S|$ builds. For 1,024 files that is 10 builds instead of up to 1,024.

The hard case is an interaction: two files that each work alone and fail together. Halving can then split the pair and report nothing wrong. The post says delta debugging (a method that shrinks a failing input while keeping it failing) was still needed to find such pairs.

The oracle is the most transferable idea here. It turns "one opaque failure" into many local, checkable ones, and it needs no smarter agents and no manager. It does need a trusted reference implementation, which most new software does not have.

## Roles without a manager

Parallelism also allowed specialization. Alongside the agents fixing bugs, one merged duplicated code (the post notes that model-written code often re-implements things), one improved compiler speed, one worked on the quality of emitted code, one critiqued the design as a Rust developer and restructured it, and one wrote documentation.

These are prompts, not an organization chart. They coordinate through commits like everyone else, so a large restructuring can collide with every fix in flight. The post reports frequent merge conflicts and gives no rate.

## What came out

![Still from the demo video in Anthropic's engineering post: Doom running after being compiled by Claude's C Compiler](/imgs/blogs/parallel-claudes-c-compiler-fig2.webp)

*Still from the same demo video: Doom compiled by the new compiler. Credit: Anthropic.*

| Reported item | Value in the post | What is missing |
|---|---|---|
| Sessions, duration | Nearly 2,000 over two weeks | Sessions per agent, how many produced nothing |
| Tokens, cost | 2B input, 140M output, under \$20,000 | Cache split, share spent on duplicated work |
| Size | 100,000 lines of Rust | Counting method |
| Targets | Linux 6.9 on x86, ARM, RISC-V | Test coverage of the booted kernels |
| Test suites | 99% on most, including GCC torture tests | Per-suite numbers, the list of failures |
| Projects | QEMU, FFmpeg, SQLite, postgres, redis, Doom | The projects that failed |
| Baseline | Opus 4.5 passed suites but not large projects | The same harness with one agent |

The history shows uneven activity. Commit counts run from about 290 to 440 a day for the first eight days, fall to between 10 and 77 from January 31 to February 3, then jump on the last two days. The run was not sixteen agents working steadily for two weeks.

![Commits per day in the public compiler repository from January 23 to February 5](/imgs/blogs/parallel-claudes-c-compiler-5.webp)

The limitations the author lists are serious. The compiler cannot generate 16-bit x86 code small enough to boot Linux (over 60 kb against a 32k limit), so it calls GCC for that step on x86. Its optimized output is slower than GCC with optimizations off. It is not a drop-in replacement. The author writes that new features and fixes frequently broke existing functionality, and that the result is near the limit of what this model could do.

### Where the text and the artifact differ

- **Assembler and linker.** The post says these are still somewhat buggy and the demo used GCC's. The repository README says the toolchain is implemented from scratch and needs no external tools. The README also warns that its docs may be wrong.
- **Size.** The post says 100,000 lines. At the last public commit, `src/` holds about 187,000 lines of `.rs` files, about 143,000 after dropping blank lines and `//` comment lines. Work continued up to publication day, and the post does not say how it counted.
- **Autonomy.** The README says a human guided some of the process by writing test cases, without pair-programming. The history also shows the repeated run restarts above. "Without active human intervention" is fair for the sessions, not for the project.

## A second opinion from inside Anthropic

A later Anthropic engineering post, [Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps) by Prithvi Rajasekaran, is also a company post and not peer reviewed. It studies a different job, building web apps, with the opposite structure: a planner, a generator and an evaluator running in sequence, with the generator and evaluator agreeing on what "done" means before each chunk.

Its main finding is relevant here. Agents asked to judge their own work tend to praise it, and a separate, tuned evaluator was easier to make skeptical. It reports one game-maker prompt at \$9 solo against \$200 with the full harness.

The compiler run sidesteps self-grading rather than solving it: GCC and the test suites do the judging. Where a hard oracle exists, a flat team with lock files can go a long way. Where "good" is a matter of judgment, as with code quality, the compiler post's own verdict is only "reasonable", and nothing in the run could enforce more.

## Critique

**Strong.** The failure reports are concrete and usable: agents piling onto a monolithic target, context pollution, time blindness, regressions. The GCC oracle is a real technique. Publishing the full history lets outsiders check the story, which is rare.

**Weak.** There is one run and no comparison. We do not know whether 4 agents would have done as well as 16, or whether one agent running sixteen times longer would have. Cost per useful commit cannot be computed, because wasted sessions are not counted. The 99% figure has no table. The project is also unusually friendly to this method: C has a specification, mature test suites and a reference compiler, and the model has very likely seen a great deal of compiler code in training. "Clean-room" here means no internet access during development, not no prior exposure.

**Missing ablation.** Same budget, same tests, with and without the lock protocol. If agents mostly pick different tasks on their own, the locks may be doing little. If the three-driver-locks pattern was common, they may be doing less than they appear to.

**What would change my mind.** I read this run as evidence that a strong test oracle can stand in for an orchestrator. A controlled comparison would overturn that: same model, budget and suite, where a planner-led team reaches the same pass rates with materially less duplicated work. In the other direction, repeated runs on a target with no reference compiler and no existing test suite, reaching similar quality, would suggest the flat design is more general than I credit.

If you want to copy it, the order of work matters. Build the verifier first. Then make failures numerous and independent. Then add claims, keyed by something canonical such as a failing test ID rather than a free-text filename, with an expiry.

## References

- Nicholas Carlini, [Building a C compiler with a team of parallel Claudes](https://www.anthropic.com/engineering/building-c-compiler), Anthropic engineering blog, February 5, 2026 (not peer reviewed).
- Code and commit history: [anthropics/claudes-c-compiler](https://github.com/anthropics/claudes-c-compiler). Counts in this post come from the default branch, whose last commit is dated February 5, 2026.
- Prithvi Rajasekaran, [Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps), Anthropic engineering blog, March 24, 2026 (not peer reviewed).
- [Cursor agent swarms and model economics](/blog/paper-reading/ai-agent/cursor-agent-swarms-and-model-economics)
- [STORM: shared workspace for multi-agent collaboration](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration)
- [Why multi-agent LLM systems fail (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
