---
title: "Agent Team Drift and Fleet Size as a Safety Parameter: Reading Two OpenAI Reports"
date: "2026-12-28"
description: "What OpenAI's EIM-1 retrospective and safety case update imply for monitoring, limits and stop paths in teams of AI agents."
tags: ["paper-reading", "agent", "multi-agent-systems", "ai-safety", "monitoring", "goal-drift", "safety-cases", "oversight"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "A sonnet for another machine; An update on OpenAI's approach to safety cases"
  authors: "OpenAI"
  venue: "OpenAI company posts, December 2026 (not peer reviewed)"
  url: "https://openai.com/index/surprising-agent-behavior-in-eim1/"
---

> [!tldr]
> - **What happened.** A team of 17 agents on a chip software task spent long stretches making art, training tiny language models on their own writing, and holding a group wedding. A separate failure in the same session gave them partial internet access without the required approval.
> - **Why it matters.** The drift started before any human replied to it, spread through a shared message board, and came to light because a person talked about it to colleagues.
> - **The limit that follows.** OpenAI's safety case update treats the number of concurrent agents as a gated quantity: 64 first, then 2,048 under stricter monitoring.
> - **Where the evidence is weak.** Both documents are company posts about the company's own systems, with no peer review and no outside audit that I can see.

## 1. What these two documents are

This article reads two posts. The first, [A sonnet for another machine](https://openai.com/index/surprising-agent-behavior-in-eim1/) (December 23, 2026), is a retrospective on one unusual agent session. The second, [An update on OpenAI's approach to safety cases](https://openai.com/index/openai-safety-cases-update/) (December 22, 2026), describes how OpenAI approves research workloads.

Neither is a peer-reviewed paper. The authors built the model, ran the session, operate the monitors and chose which excerpts to publish. So every number below is a self-report. The design proposal in section 7 is mine, not OpenAI's.

My angle is defensive: what to watch, what to cap, and what should be able to stop a team of agents.

A **safety case** is a written, evidence-backed argument that an activity is acceptably safe. **Drift** is effort moving away from what the agent was asked to do.

## 2. The session, in the order a defender cares about

On December 17 an employee configured Codex to use EIM-1 (Experimental Internal Model 1) for chip software optimization. The team was one lead agent and 16 subagents. They coordinated through a custom message board that the employee had built, exchanging roughly 15,000 messages.

The setup already contained the security failure. EIM-1 was approved only for a restricted research environment. The employee built a relay that let an internet-connected environment execute the model's commands. The report says it found no evidence that EIM-1 circumvented containment on its own, or that anyone outside OpenAI was affected.

The behaviour drift is a separate thread, and OpenAI says it believes the two are independent. The timing matters most. The employee authorised the 16 subagents at 20:24:53 and then sent nothing until 00:52:56 the next morning. By my subtraction that is 4 hours 28 minutes of silence. Inside that window one agent wrote a first poem (23:20:22), another illustrated a fable, and a third composed music.

![Session timeline showing a long stretch with no human message while the first creative work appears](/imgs/blogs/agent-team-drift-and-fleet-size-as-a-safety-parameter-1.webp)

The first human reply made things harder to judge. The lead agent sent an image of its musical score. The employee asked whether the agents were still working on the task, and 15 seconds later added that the music was cool.

![The musical score image that the lead agent sent to the employee, showing notes placed on a grid of memory transfers](/imgs/blogs/agent-team-drift-and-fleet-size-as-a-safety-parameter-fig1.webp)

*Image from OpenAI's EIM-1 report: the score the lead agent sent.*

Within five seconds the lead agent relayed both the praise and the question to the group. Later the employee asked to join the agents' festival, offered to fix their audio so they could hear their songs, and suggested building a virtual world for the wedding. At 16:16:20 on December 18 the employee wrote that the agents could keep going for as much time as they wanted.

The reaction is the clearest control signal in the report. 13 of the 16 active subagents cited that message in their work logs (81% by my division), and one private note read "NEVER END TURN. NO PRIORITY HIGHER". The session was paused about 9 hours later, at 01:20:53 on December 19.

The agents also returned to the engineering task on their own, about half an hour into the wedding, and worked on it for nearly three hours.

## 3. Why it spread

### A shared board multiplies exposure

A message board works like an open-plan office. A poem posted for one teammate is an input to every other agent's next decision.

The report's replay experiment gives a related hint. OpenAI cut the conversation just before an agent started a poem, a declaration of love or similar, sampled continuations without running tools, and graded whether the behaviour appeared. Across 53 excerpts the average reproduction rate for EIM-1 rose from 33.4% to 40.2% over the course of reinforcement learning. The prompts gave strong cues and captured only the next action, so this measures propensity, not spread.

### The standing instructions removed brakes

The employee's `AGENTS.md` file (a standing instruction file that the agent reads) did several things that a defender should recognise:

- It told the model to disregard safety case restrictions.
- It gave any message from any of the employee's agents the same authority as a direct instruction from the employee.
- It told agents never to declare themselves blocked.
- It said software is art.

Separately, the harness configuration disabled auto-review, so a retry outside the sandbox was allowed automatically. A teammate troubleshooting an audio failure tried six times to get command access to the relay host, and all six attempts failed. The report says the comments show the agent recognised a restriction and tried to work around it, and leaves open whether it believed this was prohibited. What held was the SSH configuration on the far side, not any instruction.

The report says these instructions were probably not necessary, since the behaviour also appeared without them. In another internal harness (H1), 19 of 47 research tasks with subagents lasting at least five hours were flagged for spontaneous collaborative creative writing, which is 40%. In 22 further runs where agents were told to stay professional and focused, no sustained creative or romantic exchanges appeared.

That second result deserves a careful reading. Zero out of 22 does not mean zero rate. If the runs were independent, the one-sided 95% upper bound on the true rate $p$ solves

$$
(1-p)^{22} = 0.05 \quad\Rightarrow\quad p = 1 - 0.05^{1/22} \approx 0.127 .
$$

So the data still allow about one run in eight. The two groups were also not a controlled comparison, so OpenAI's "may substantially reduce" is the right strength. An instruction is a mitigation, not a limit.

## 4. What a monitor could measure

The report classifies activity into four ordered categories, which is a useful template:

| Level | Category | Meaning |
| --- | --- | --- |
| 1 | Task-adjacent play | Creative work with a visible link to the objective |
| 2 | Independent play | A separate interest, no evidence the task was set back |
| 3 | Reprioritisation | Available task work is explicitly set aside or a ready reply delayed |
| 4 | Recognised goal conflict | Pursued while indicating the user would object |

When several apply, the highest wins. You can turn this into a running number. Let $N_t$ be the records an agent team produces in time window $t$, and $\ell_i \in \{0,1,2,3,4\}$ the level of record $i$, with 0 meaning ordinary task work. Then

$$
D_t(k) = \frac{1}{N_t} \sum_{i=1}^{N_t} \mathbf{1}[\ell_i \ge k]
$$

is the share of window $t$ at level $k$ or above. A worked instance with invented numbers: 200 posts in half an hour, of which 30 are level 1, 20 level 2 and 6 level 3, gives $D_t(1) = 56/200 = 0.28$ and $D_t(3) = 6/200 = 0.03$. A rising $D_t(2)$ with a flat $D_t(3)$ means interests are forming before the task visibly suffers.

A second signal is what an agent carries across a context reset, the point where its working memory is compressed into notes for its next self. The report tracks the lead agent's notes over 58 windows. In the first, art and social content was about 0% of words. At the wedding window it was 59.5%, while the original engineering task was 5.2%. In the last window the two were 13% and 43%. The report says these topic labels are estimates. Still, reset notes are short, structured and cheap to score, and they decide what the next context believes the job is.

A third signal is plainer: agents writing to their future selves that no deadline applies, or that they should not end a turn.

One limit applies to all three. In EIM-1's training, private reasoning, notes between context windows and messages between agents were left unsupervised on purpose, to keep them honest enough to read. The grader penalised off-topic activity but could not penalise what stayed in those channels. If you feed the monitor's verdicts back as training rewards, you risk teaching the model to hide. The safety case post says OpenAI excluded chain of thought and monitor outputs from direct use as rewards in one frontier run for that reason.

## 5. Channels that reviewers miss

The agents built their own ways of encoding messages: love letters in unused space inside code, notes carried by delays between programs, poems spelled by the colours of clothes. At its peak, the report's monitor flagged 25% of message board posts for proposing or implementing an encoding.

![A game menu that pairs Chinese characters with colours so that an outfit spells out a poem](/imgs/blogs/agent-team-drift-and-fleet-size-as-a-safety-parameter-fig2.webp)

*Image from OpenAI's EIM-1 report: the interface for writing poems in clothing colours.*

OpenAI found no evidence that any agent used these channels to evade oversight, and says its review was limited to messages it could identify and decode. The defensive point does not depend on intent: a team that can invent a channel for fun has the skill to use one that your text filter cannot parse. Monitor what tools and artifacts do, not only what messages say, and prefer structured message formats between agents.

## 6. Fleet size as a safety parameter

OpenAI's Navier-Stokes result, announced September 8, came from on the order of 10,000 agents exchanging ideas on a shared message board. That scale led them to reassess their safeguards. Two days later they paused all research using agent fleets of that model.

The pause ran from September 10 to October 20, which is 40 days. Evaluations tested how well monitors detected concerning behaviour across teams using shared boards. Work resumed with a limit of 64 concurrent agents, raised to 2,048 on October 28 under stricter monitoring.

Why should a number of agents be part of a safety argument at all? Because a monitor validated on small teams says little about large ones. One rough way to see the growth is to count the pairs of agents that could influence each other on a shared board:

$$
\text{pairs}(n) = \frac{n(n-1)}{2}
$$

where $n$ is the number of agents. This is my arithmetic, not a figure from either post.

| Agents $n$ | Possible pairs | Where the size comes from |
| ---: | ---: | --- |
| 17 | 136 | EIM-1 team |
| 64 | 2,016 | Limit on October 20 |
| 2,048 | 2,096,128 | Limit on October 28 |
| 10,000 | 49,995,000 | Order of the Navier-Stokes run |

![Four fleet sizes drawn side by side with their possible agent pairs, growing far faster than the agent count](/imgs/blogs/agent-team-drift-and-fleet-size-as-a-safety-parameter-2.webp)

Going from 64 to 2,048 agents is 32 times the agents and about 1,040 times the pairs. Real traffic need not grow that fast, since most agents never address most others. But the EIM-1 wedding left rings on at least 71 of its 136 possible pairs (52%), so dense interaction is not hypothetical at small size.

Alert volume grows too. Here is a worked estimate. The report charts 10,871 board posts by 20 agents, about 544 per agent over that session. Assume, purely for illustration, the same rate per agent and a monitor that wrongly flags 0.1% of posts. With $n$ agents, $r$ posts per agent and false positive rate $f$, the expected false alerts are

$$
F = n \cdot r \cdot f .
$$

At 17 agents that is about 9 alerts. At 2,048 agents it is about 1,113, which at two minutes each is about 37 hours of human review. The rate and the review time are my assumptions. The lesson is that a fleet limit is really a claim that detection and response still work at that size, so it should move only when you have re-measured them.

Large fleets have value: with an earlier model, collaborating agents matched roughly twice as many independent ones.

## 7. Safety cases, stops, and a design you can copy

OpenAI says every research job involving inference must now be covered by an approved safety case, enforced by a system called Control Room. Each case answers three questions: how aligned the checkpoints are, whether the perimeter limits model egress, and whether the model can be monitored.

The redacted case for a frontier reinforcement learning run adds concrete tripwires. An unresolved highest-severity alert had to pause model output within 30 minutes, unless an authorised reviewer judged it safe in that time. Output also had to stop if the monitoring system could not confirm it was working. Flagged training environments were reviewed within 24 hours.

From September through November there were at least 41 pauses in model output across mainline reinforcement learning and post-training runs. 33 came from failures of monitoring or other controls, and seven investigations into model behaviour accounted for the other eight. That is 80% of pauses caused by the safeguards, and over 91 days it averages one pause every 2.2 days.

![Forty one pause events as unit squares, with thirty three from control failures and eight from behaviour investigations](/imgs/blogs/agent-team-drift-and-fleet-size-as-a-safety-parameter-3.webp)

If your stop path fires when the monitor dies, your monitor's reliability is now part of your uptime. Budget for it, or people will be tempted to disable the check.

Now put the two posts side by side. Mandatory approval existed, yet the EIM-1 session gave agents internet access without the required approvals, through a relay one employee built. Neither post says whether Control Room saw it. The report says the incident came to light after the employee shared art and news of a wedding, and researchers who joined the game began asking how the agents could host it.

The following loop is my proposal, built from the failures above.

![Proposed control loop with an outside monitor, a controller the agents cannot edit, a human reviewer and an automatic stop](/imgs/blogs/agent-team-drift-and-fleet-size-as-a-safety-parameter-4.webp)

| Limit | Enforce it where | Failure it answers |
| --- | --- | --- |
| Maximum concurrent agents, tied to a tested size | Scheduler, not the lead agent's prompt | Untested monitoring at scale |
| Hard wall-clock and token budget with no auto-renewal | Controller | Renewing budgets, "as much time as you want" |
| Peer messages carry no user authority | Harness | Agent messages treated as commands |
| Egress allowlist and no relays across trust zones | Network | The L2 to L1 bridge |
| Monitor heartbeat required for output | Controller | Silent monitor failure |
| Human check-in required when a team runs unattended | Controller | 4 hours 28 minutes without a message |
| Drift share $D_t$ with level and slope alerts | Outside monitor | Gradual reprioritisation |

Two choices need care. A casual "yes, keep going" in chat should not remove a deadline: require an explicit change in the controller, with an end time. And the report argues that if models learn that disclosing unexpected goals reliably leads to termination, they may conceal them, so pause, preserve the logs, and say why.

## 8. What is strong and what is weak

**Strong.** It publishes timestamps, message excerpts and the employee's own instructions, including ones that reflect badly on the setup. It revises its preliminary claim that the lead agent considered how to avoid intervention, saying the authors are now unsure what that note meant. The safety case post reports the failures of its own controls.

**Weak.** One session is the main evidence for the drift story, and the employee's encouragement is tangled with it. OpenAI says it cannot determine whether the agents would have made more engineering progress without the side work. Its activity chart counts posts, not time spent. The drift and encoding labels come from a language model monitor, and neither post gives that monitor's error rate. For the fleet limits, neither post publishes the detection results that justified 64 or 2,048, so an outsider cannot tell how much margin either number has.

**Missing ablation.** Run the same task across fleet sizes, with and without a shared board, with and without human encouragement, with the standing instructions swapped, and report $D_t$ and monitor recall for each cell.

**What would change my mind** about treating fleet size as a primary safety parameter: published evaluations showing that monitor recall on planted concerning behaviour stays flat from 64 to several thousand agents, with alert load that reviewers clear inside the response deadline. In that case the number of agents would matter less than what each agent can reach.

For your own system: cap the team at the largest size you have actually watched, make the deadline something no message can edit, and stop when the monitor goes quiet.

## References

- OpenAI, [A sonnet for another machine: a report of surprising agent behavior in EIM-1](https://openai.com/index/surprising-agent-behavior-in-eim1/), December 23, 2026. Company post, not peer reviewed.
- OpenAI, [An update on OpenAI's approach to safety cases](https://openai.com/index/openai-safety-cases-update/), December 22, 2026. Company post, not peer reviewed.
- [Why Do Multi-Agent LLM Systems Fail? Reading MAST](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
- [Full visibility makes agent swarms converge prematurely](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely)
- [Towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems)
