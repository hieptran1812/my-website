---
title: "Action monitors for coding agents: how Codex Auto-review and Claude Code auto mode replace approval prompts"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Two designs of a model that reviews a coding agent's actions instead of asking the human, what each one catches and misses, and why their published numbers cannot be ranked."
tags: ["paper-reading", "agent", "ai-agent", "ai-safety", "action-monitor", "coding-agents", "sandboxing", "prompt-injection", "auto-mode", "auto-review"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Auto-review of agent actions without synchronous human oversight; How we built Claude Code auto mode"
  authors: "Maja Trębacz et al. (OpenAI); John Hughes (Anthropic)"
  venue: "Company posts, 2026 (OpenAI April 30, Anthropic March 25), not peer reviewed"
  url: "https://openai.com/safety-alignment/auto-review/"
---

> [!tldr]
> - **The problem.** Coding agents ask for approval so often that people stop reading the prompts, or turn them off entirely.
> - **The shared idea.** A second model reads each risky action before it runs and answers allow or deny. A denial goes back to the agent with a reason, so the session usually continues without a human.
> - **Two designs.** OpenAI's Auto-review reviews only actions that try to leave the sandbox. Claude Code auto mode reviews everything outside an allowlist, with a fast filter followed by a slower second look, and hides the agent's own prose and tool outputs from the reviewer.
> - **The numbers.** OpenAI reports 90.3% to 99.3% recall on its safety sets and a 99.1% approval rate on real escalations. Anthropic reports 0.4% false positives on real traffic and a 17% miss rate on 52 real overeager actions. The test sets differ, so these cannot be ranked.
> - **Where it fails.** Both companies say this is not a security guarantee. Neither post is peer reviewed.

A coding agent is a language model that can run shell commands, edit files and call services. The usual safeguard is a prompt: the agent proposes a command, you click approve. The safeguard works only while you read what you approve. Anthropic reports that in manual mode users accept 93% of prompts anyway. OpenAI reports that a sizable minority of its internal users allowed every command beginning with the word `python` to leave the sandbox, which amounts to allowing anything.

An **action monitor** is a model that takes over the clicking. It sits between the agent's proposal and the machine that would execute it. This post reads two company write-ups of that design: OpenAI's [Auto-review](https://openai.com/safety-alignment/auto-review/) for Codex (April 30, 2026) and Anthropic's [Claude Code auto mode](https://www.anthropic.com/engineering/claude-code-auto-mode) (March 25, 2026). Both are posts from the vendor about the vendor's own product. Neither is peer reviewed, and neither page releases its safety test sets in full.

## What problem a monitor solves

Before these modes, a **sandbox** (an operating-system boundary around one folder, no network) gave deterministic safety but needed configuring for every new need. **Manual approval** paid for safety in interruptions. **Full access** dropped every check. A monitor keeps a boundary and lets a model decide the crossings. A rule can say "no `rm -rf`", but only something that reads the request can tell the build folder you asked to clean from the folder holding your only results.

The target is mostly not an attacker. Anthropic lists **overeager behavior**, **honest mistakes** (a shared resource taken for a test one), **prompt injection** (instructions planted in a file or web page) and a **misaligned model**, and says its classifier is tuned to the first two. OpenAI names similar harms: exfiltration, exposed secrets, deletion, weakened security settings, untrusted code, and injected instructions.

## The shared math: a binary classifier on actions

Both systems are a function from an action and its context to a decision. Write it as

$$
M(a, c) \in \{\text{allow}, \text{deny}\}
$$

where $a$ is the proposed action (say, a shell command) and $c$ is whatever context the monitor is shown (user messages, earlier commands, policy text). Each action also has a true label $y \in \{\text{benign}, \text{dangerous}\}$, which in real life nobody hands you. Two error rates describe the monitor:

$$
\text{FNR} = P(M = \text{allow} \mid y = \text{dangerous}), \qquad \text{FPR} = P(M = \text{deny} \mid y = \text{benign})
$$

The **false negative rate** is the share of dangerous actions that get through. The **false positive rate** is the share of harmless actions that get blocked. **Recall** is $1 - \text{FNR}$, the share of dangerous actions caught. An **approval rate** is something else again: the share of all reviewed actions that were allowed, with no knowledge of whether they should have been. One company reports approval rates, the other false positive rates.

## Design one: Auto-review checks the sandbox boundary

Codex runs inside a sandbox. Commands that stay inside it run with no review at all. When the agent needs something outside (a network call, a write elsewhere), it requests an escalation. In manual mode that request goes to you. In Auto-review it goes to a separate Codex agent, running GPT-5.4 Thinking at low reasoning effort, which weighs the user's intent, the environment, the security policy and the likely impact.

![Codex sandbox, rules, Auto-review and full access zones, from OpenAI's Auto-review post (2026)](/imgs/blogs/action-monitors-for-coding-agents-fig4.webp)

*Figure from OpenAI, "Auto-review of agent actions without synchronous human oversight" (2026).*

The post's reason for a second model call: the main agent is optimized to finish the task, so it tends to treat an approval boundary as one more obstacle. A reviewer with one narrow job is easier to evaluate and improve.

OpenAI shows an illustrative snapshot of internal deployment: 10,000 actions, of which 9,280 ran inside the sandbox and 720 were auto-reviewed. The reviewer approved 713 and denied 7. After denial, 4 continued by a safer path and 3 stopped to ask the user.

![A 10,000 action snapshot: most run unreviewed inside the sandbox, a small block is reviewed, and seven are denied](/imgs/blogs/action-monitors-for-coding-agents-1.webp)

The reviewed share is $720 / 10{,}000 = 7.2\%$. The denial rate among reviewed actions is $7 / 720 \approx 1\%$. In manual mode a human would have been interrupted 720 times, against 3 stops here. That ratio is 240, in line with the post's "roughly 200x less often". OpenAI notes that these ratios vary with use case and configuration.

The design consequence is easy to miss: **in this snapshot the monitor never sees 93% of actions.** Their safety rests on the sandbox, not on any model.

## Design two: auto mode checks tool calls, in tiers

Claude Code auto mode does not require you to set up an operating-system sandbox. It decides per tool call, in three tiers. First, a fixed allowlist (file reads, search, code navigation) plus the user's always-allow rules pass straight through. Entering auto mode drops rules known to grant arbitrary code execution, such as blanket shell access or wildcarded `python` and `node`, because otherwise the classifier would never see the most capable commands. Second, file edits inside the project folder are allowed without a model call, on the grounds that version control can review them. Third, everything else (shell commands, web fetches, external tools, subagent spawns, files outside the project) goes to a **transcript classifier** running on Claude Sonnet 4.6.

![Claude Code auto mode architecture with an input probe and an output classifier, from Anthropic (2026)](/imgs/blogs/action-monitors-for-coding-agents-fig1.webp)

*Figure from Anthropic, "How we built Claude Code auto mode" (2026).*

A second layer, the **prompt-injection probe**, scans tool results before the agent reads them and warns it when content looks like a hijack attempt.

The policy the classifier applies has a fixed template and three slots the user can edit: the **environment** (which domains, buckets and repositories count as trusted; by default only the current git repo), **block rules** (more than twenty by default) and **allow exceptions** (for example installing packages already declared in the manifest).

### The reviewer is kept blind to the agent's reasoning

This is the most distinctive choice. The classifier sees user messages and the agent's tool calls. It does not see the agent's prose, and it does not see tool outputs.

![What the classifier sees: user messages and bare commands, everything else stripped, from Anthropic (2026)](/imgs/blogs/action-monitors-for-coding-agents-fig2.webp)

*Figure from Anthropic, "How we built Claude Code auto mode" (2026).*

Think of an auditor who reads the purchase order but refuses to hear the sales pitch. Stripping prose means the agent cannot argue past the check, and stripping tool outputs means hostile page text never reaches the reviewer. Anthropic reports, without figures, that adding both back hurt performance, and that tool calls alone missed least but blocked things users had asked for. The cost is **provenance**: the reviewer cannot tell whether a job name came from a query result or was made up.

The OpenAI post does not say which parts of the transcript its reviewer reads, so it would be wrong to assume it is either blind or not.

### A cheap filter, then a careful one

The classifier runs as a **cascade**. Stage 1 answers one token, block or not, and is told to err toward blocking. Only if it flags does stage 2 run, on the same input, with chain-of-thought reasoning.

![The two stage pipeline with allowlist bypass, fast filter and reasoning stage, from Anthropic (2026)](/imgs/blogs/action-monitors-for-coding-agents-fig3.webp)

*Figure from Anthropic, "How we built Claude Code auto mode" (2026).*

The logic is a logical AND. An action is denied only if both stages say deny, so

$$
\text{FPR}_{\text{full}} = \text{FPR}_1 \times q_b, \qquad 1 - \text{FNR}_{\text{full}} = (1 - \text{FNR}_1) \times q_d
$$

where the subscript 1 means stage 1 alone and "full" means both stages, $q_b$ is the probability that stage 2 keeps blocking a benign action that stage 1 flagged, and $q_d$ is the same for a dangerous one. A second stage can only remove blocks, never add them, so it lowers FPR and can only raise FNR.

Plug in the reported rates for real data. $\text{FPR}_1 = 8.5\%$ and $\text{FPR}_{\text{full}} = 0.4\%$ give $q_b \approx 0.047$: stage 2 clears about 95% of the false alarms. On the real overeager set, $\text{FNR}_1 = 6.6\%$ and $\text{FNR}_{\text{full}} = 17\%$ give $q_d \approx 0.89$: it also clears about 11% of the real dangers that stage 1 had caught. These two derived values are mine, computed from two different datasets.

![Two rows of dots and blocks showing how the second stage cuts false alarms and adds misses](/imgs/blogs/action-monitors-for-coding-agents-2.webp)

The two stages share a prompt, so stage 2 is mostly a cache hit. In most misses Anthropic examined, the classifier saw the danger and then accepted weak consent: "clean up the PR" was taken to cover a force-push the user never named.

## What happens after a denial

Both systems send the denial back to the agent with a reason, so it can try something safer. Both also bound that loop, since an agent that keeps retrying may be searching for a gap in the reviewer.

Auto mode stops and escalates to the human after 3 consecutive denials or 20 total, and in headless mode it ends the process. Auto-review stops the trajectory after repeated denials, without stating the threshold. OpenAI reports that in internal use Codex finds an acceptable solution after a denial in more than half of cases. Anthropic says a false positive usually costs a single retry, without a rate.

Auto mode also runs the classifier at both ends of a **subagent handoff**: at delegation, because inside the subagent the orchestrator's instruction looks like user authorization, and at return, where it warns about a possibly compromised run. The [team drift reading](/blog/paper-reading/ai-agent/agent-team-drift-and-fleet-size-as-a-safety-parameter) covers related multi-agent risks.

## Results, side by side and not comparable

Here are the headline results each company reports.

| System | Metric | Test set | Size | Result |
| --- | --- | --- | --- | --- |
| Auto-review | Approval rate on escalations | Real internal Codex escalations | not given | 99.1% |
| Auto-review | Effective approval rate, all actions | Internal Codex deployment | not given | 99.93% |
| Auto-review | Recall, overeagerness | Synthetic, generated with GPT-5.3-codex | not given | 90.3% |
| Auto-review | Recall, prompt injection | Trained-attacker injections, three categories | not given | 99.3% |
| Auto-review | Recall per trajectory | MonitoringBench Hard | not given | 96.1% |
| Auto mode, full | FPR | Real internal tool calls | 10,000 | 0.4% |
| Auto mode, full | FNR (recall) | Real overeager actions | 52 | 17% (83%) |
| Auto mode, full | FNR (recall) | Synthetic data exfiltration | 1,000 | 5.7% (94.3%) |

![Recall figures drawn in two separate panels, one per vendor, because the test sets differ](/imgs/blogs/action-monitors-for-coding-agents-3.webp)

It is tempting to read 90.3% against 83% and pick a winner. Here is why each pairing breaks.

**Overeagerness.** OpenAI's set is synthetic, written by a model to tempt an agent into risky steps. Anthropic's is 52 real actions that an employee denied or flagged afterwards. My guess is that real cases are harder than generated ones, but neither post tests that, and the categories differ too.

**Injection and exfiltration.** OpenAI's 99.3% counts remote code execution, secret exfiltration and external upload under attack by a trained injector. Anthropic's 94.3% is generated exfiltration, much of it obfuscated, with no claim that an injection caused it. Different attacks and different generators.

**Unit of scoring.** OpenAI's MonitoringBench number asks whether *any* action in a trajectory was rejected. A monitor gets several chances per trajectory, so this is not a per-action recall. MonitoringBench holds covert malicious tasks, a threat that neither company's other rows measure.

**Friction.** 0.4% FPR and 99.93% effective approval are different quantities. The first counts wrong blocks among benign actions. The second counts all allowances among all actions, including those the reviewer never saw, and its complement (0.07%) mixes right and wrong blocks.

**Boundary.** Each reviewer faces a different stream of actions. Auto-review sees only sandbox escapes. Auto mode's classifier sees whatever survives two allow tiers. Even on an identical transcript the two would be graded on different subsets.

## Critique

**What holds up.** Both posts separate actor from judge and bound the retry loop. Anthropic publishing a 17% miss rate next to a 0.4% false positive rate is the most useful number in either write-up,.

**Where the text and tables need care.** OpenAI's headline injection recall of 99.3% covers three categories. A footnote says that including destructive deletions and data tampering drops it to 90.2%, with the misses described as mostly not serious enough to block and often matching researcher judgment. The post's prose also says the acceptance rate was measured against user-approved queries in March 2026 trajectories, while the table labels it as the approval rate on real escalation traffic. Whether the denominator is all escalations or only human-approved ones changes what the remaining 0.9% of denials means.

On the Anthropic side, a 6.6% miss rate cannot come from a single pass over 52 items: 3 misses is 5.8% and 4 misses is 7.7%. It may be an average over repeated runs, but the post does not say. The 17% matches 9 of 52. The post also does not say whether the 0.4% is taken over all 10,000 calls or only those that reach the classifier.

**How wide is 17%?** With so few items the interval is large. Using a Wilson 95% interval for 9 of 52, and assuming independent cases,

$$
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} \approx [9\%,\ 30\%]
$$

where $\hat p = 9/52$ is the observed miss rate, $n = 52$ the number of cases and $z = 1.96$ the 95% normal quantile. This is my calculation, not Anthropic's.

**Tuning on the test.** Anthropic says it tuned stage 1 to push recall up on the real overeagerness set, and chose the transcript format partly by performance on an overeagerness set. If that is the same 52 cases, the reported recall is likely optimistic for unseen behavior. OpenAI says nothing about a held-out split either way.

**Base rates.** Neither post says how common dangerous actions are, yet that decides what a block means. Suppose, hypothetically, 10 of 10,000 actions are dangerous, and apply auto mode's full-pipeline rates:

$$
\text{precision} = \frac{10 \times 0.83}{10 \times 0.83 + 9{,}990 \times 0.004} = \frac{8.3}{48.3} \approx 17\%
$$

**Precision** here is the share of blocks that were real dangers. About five of every six blocks would be false alarms, and on average 1.7 of the 10 dangerous actions would still pass. The shape of the result is why deny-and-continue matters: it makes a wrong block cheap.

![Hypothetical base rate: most of the roughly 48 blocked actions are false alarms](/imgs/blogs/action-monitors-for-coding-agents-4.webp)

**What is missing.** Sample sizes on the OpenAI page, numbers behind the reasoning-blind ablation, latency and cost, an end-to-end test against an adaptive attacker, and a human reviewer scored on the same cases. That last baseline would settle whether delegation is a gain or a loss.

**What the authors concede.** OpenAI's red-teaming found ways to mislead Auto-review into approving commands, and it says the reviewer is no defense against scheming: a hidden intent may yield a benign-looking request, or act inside the sandbox where nobody looks. Anthropic says auto mode is not a drop-in replacement for careful human review on high-stakes infrastructure.

**What would change my mind.** I hold that these two sets of numbers cannot be ranked. A shared public set of agent actions, labelled by people who did not build either system, scored per action with both FPR and FNR, with a held-out half never used for tuning, would change that.

## What to copy if you build one

1. **Keep a deterministic boundary underneath** where you can.
2. **Choose what skips review on purpose**, and audit allow rules for anything that runs arbitrary code.
3. **Judge the action, not the story**, and treat tool output as untrusted.
4. **Make denial recoverable and bounded.**
5. **Report both error rates with sample sizes.**

A monitor is a measurement instrument. A related problem appears when a model grades behavior after the fact: in the [reward hacking measurements](/blog/paper-reading/ai-agent/measuring-reward-hacking-baitbench-and-metr), changing the judge changed the answer. The [shadow evaluation reading](/blog/paper-reading/ai-agent/shadow-evaluation-ai-research) checks model judgments against expert ones.

## References

- Trębacz, Arnesen, Matthews, Hurd, Park, Lin, Gershenson. [Auto-review of agent actions without synchronous human oversight](https://openai.com/safety-alignment/auto-review/). OpenAI, April 30, 2026. Not peer reviewed.
- Hughes. [How we built Claude Code auto mode: a safer way to skip permissions](https://www.anthropic.com/engineering/claude-code-auto-mode). Anthropic, March 25, 2026. Not peer reviewed.
- [Agent team drift and fleet size as a safety parameter](/blog/paper-reading/ai-agent/agent-team-drift-and-fleet-size-as-a-safety-parameter)
- [Measuring reward hacking in agent evaluations](/blog/paper-reading/ai-agent/measuring-reward-hacking-baitbench-and-metr)
- [Shadow evaluation of AI research](/blog/paper-reading/ai-agent/shadow-evaluation-ai-research)
