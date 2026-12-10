---
title: "NeuroGolf 2026: the smallest network that solves an ARC task"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "NeuroGolf 2026 scored 400 tiny ONNX networks by the log of their parameters plus memory, and the top 20 teams built them with fleets of LLM coding agents. This is the metric worked by hand, all 29 published writeups covered (the top 10 solution by solution), and what the agent operations that won actually looked like."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "neurogolf", "arc-agi", "onnx", "coding-agents", "agent-operations", "model-compression", "einsum"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 124
---

> **TL;DR.** The 2026 NeuroGolf Championship (April 15 to July 15, 2026) asked 2,963 teams for one ONNX network per ARC-AGI-1 training task, 400 networks in all, each scored $\max(1, 25 - \ln(\text{params} + \text{memory}))$. Kaggle Agent (Giba, Jiwei Liu, Max Jeblick, Eduardo Rocha de Andrade, Chris Deotte) won with 8314.03 of a possible 10,000. Almost nobody drew graphs by hand: every one of the 13 top-20 teams with a usable writeup drove LLM coding agents (Codex, ChatGPT Pro, Claude Code) and spent their own effort on the harness around them. **Decisive lever: metric insight.** A logarithmic cost means a rewrite that changes the representation is worth ten tweaks, and the winners built their agent operations around forcing rewrites. **The one lesson:** when the work is done by agents, the edge moves to what you keep outside the agent: targets, task notes, a shared trick cookbook, and validation the agent cannot fool.

![The lever strip: of the five levers that decided Kaggle LLM competitions, NeuroGolf 2026 was decided by metric insight, with fleets of LLM coding agents as the labour](/imgs/blogs/kaggle-neurogolf-2026-solutions-1.webp)

NeuroGolf is the sequel to the [NeurIPS 2025 Google Code Golf Championship](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions), where you wrote the shortest Python program for each ARC task. This time the artefact is a neural network, and the "golf" is about how few parameters and how little intermediate memory it needs. Unlike [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) and [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions), which ask whether a model can infer an unseen rule, NeuroGolf hands you the rule (the public training set) and asks how small a network can *be* that rule.

The 1st-place team is literally called "Kaggle Agent" and lists itself as five humans plus "ChatGPT, Codex and Claude Code", which makes this the series' best case study in **agent operations**. The series opener on [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work) explains the lever strip above.

## 1. The task in 60 seconds

![What NeuroGolf charges: weights and intermediate tensors count toward cost, while the one-hot output the network writes into is free](/imgs/blogs/kaggle-neurogolf-2026-solutions-17.webp)

Each ARC task is a few input grids of coloured cells, each with its output, and a hidden rule connecting them. You submit `taskNNN.onnx`, a static graph that maps input to output. The input is a one-hot tensor of shape `[1, 10, 30, 30]`: ten channels, one per colour, on a 30 by 30 canvas. A cell of colour 2 puts a 1 in channel 2 at that position. Cells outside the actual grid are "zero-hot": all ten channels are 0. The output has the same shape. Your network must reproduce every pair in the task's train and test examples, plus the ARC-GEN generated pairs, plus a small **private** example set per task that exists only to punish overfitting.

The rules make it a craft problem, not a deep-learning one:

- **Static shapes only.** No graph may depend on a runtime-sized tensor.
- **Banned operators:** `Loop`, `Scan`, `NonZero`, `Unique`, `Script`, `Function`. No dynamic control flow.
- **File size:** each ONNX file at most 1.44 MB.
- **Runtime:** teams report that the whole bundle had to finish evaluation within 30 minutes, which became a real constraint late in the competition (more in section 7).
- **Board:** the leaderboard was 100% public, submissions were raised to 100 a day on April 21, and the competition logged 492,086 submissions from 3,469 competitors.

Prizes totalled USD 50,000 (12,000 for 1st, 10,000 each for 2nd and 3rd, 8,000 for the top student team, 10,000 for the "Longest Leader"); I could not verify the last two winners, so they are not named.

## 2. The metric, with a worked toy score

Each task gets a cost, and the score is logarithmic in it:

$$
\text{score}_{\text{task}} = \max\bigl(1,\; 25 - \ln(\text{cost})\bigr), \qquad \text{cost} = \text{parameters} + \text{memory bytes}
$$

$$
\text{Total} = \sum_{t=1}^{400} \text{score}_t \quad\le\quad 400 \times 25 = 10{,}000
$$

"Parameters" counts the elements of the stored weights and constants. "Memory" is the footprint of intermediate tensors in bytes; the final output is not charged, which matters a lot. Multiply-accumulates were part of the cost early on but are free after the May 6 reset. A network costing 1 or less (a parameter-free graph can cost 0) is capped at the perfect 25. A failing network scores 0.

![The NeuroGolf task score against cost on a log axis: a straight line from 25 at cost 1 down to the floor of 1, with real tasks from the writeups marked along it](/imgs/blogs/kaggle-neurogolf-2026-solutions-3.webp)

Now a worked example. Take an illustrative recolouring task, "every cell of colour 3 becomes colour 5". Here are three hypothetical designs, priced with the definition above.

```python
# Illustrative toy, not any team's code: the NeuroGolf score and three
# hypothetical designs for a "recolour colour 3 to colour 5" task.
import math

def task_score(params, memory_bytes):
    cost = params + memory_bytes
    if cost <= 1:
        return 25.0                     # capped at a perfect 25
    return max(1.0, 25.0 - math.log(cost))

designs = {
    # 1x1 Conv: 10x10 weights + 10 biases, writes straight to the output
    "conv 1x1 to output":           (110, 0),
    # same Conv, but via one fp32 [1,10,30,30] intermediate (9,000 x 4 bytes)
    "conv 1x1 + fp32 intermediate": (110, 9000 * 4),
    # channel Gather with a 10-entry index table, straight to the output
    "gather 10 indices to output":  (10, 0),
}
for name, (p, m) in designs.items():
    print(f"{name:30s} cost={p + m:6d}  score={task_score(p, m):6.3f}")

def max_cost_for_gain(current_cost, gain):
    """Largest cost that still earns `gain` more points."""
    return current_cost * math.exp(-gain)

for gain in (0.1, 0.5, 1.0):
    print(f"+{gain}: cost must fall from 4839 to <= {max_cost_for_gain(4839, gain):.0f}")
```

```console
conv 1x1 to output             cost=   110  score=20.300
conv 1x1 + fp32 intermediate   cost= 36110  score=14.506
gather 10 indices to output    cost=    10  score=22.697
+0.1: cost must fall from 4839 to <= 4379
+0.5: cost must fall from 4839 to <= 2935
+1.0: cost must fall from 4839 to <= 1780
```

Three things fall out of those numbers, and every top team's strategy follows from them.

**Memory dominates parameters.** One full-size fp32 intermediate costs 36,000 bytes, over 300 times the convolution's weights, and drops the score by about 5.8 points. Hence "write directly to the output, which is free" in nearly every writeup.

**Every factor of e is one point.** The 2nd-place README states it plainly: each factor of e (about 2.718) cut from the cost adds one point. A design ten times cheaper is worth $\ln 10 \approx 2.30$ points, whatever the starting cost.

**Small edits are worth almost nothing.** To gain 0.1 points you must cut cost by about 9.5%. To gain a full point you must cut it to 36.8% of where it is. KOKOROMI (14th) turned this into their prompt: "+0.1 needs cost at most 90.5%, +0.5 at most 60.7%, +1.0 at most 36.8%", and they noted that asking for +1.0 forces the model to change representation, because no amount of pruning gets there.

One sanity check makes the leaderboard concrete. Kaggle Agent's 8314.03 is an average of 20.785 per task, so ${25 - 20.785 = 4.215}$ and $e^{4.215} \approx 68$.: the winner's networks have a geometric-mean cost of about 68. The 20th-place 7956.78 implies about 165, so the 357.25-point top-20 spread is a factor of about 2.44 in typical network size.

## 3. What made it hard

![What one point costs: the share of cost you must keep to gain 0.1 to 3.161 points, and the 1st-place report that rewrites earned about ten times more per task than optimisation](/imgs/blogs/kaggle-neurogolf-2026-solutions-4.webp)

Three constraints decided this competition, and none of them is "train a better model".

**The logarithm punishes incrementalism.** Kaggle Agent report that architectural rewrites averaged about **+0.5 per task** and optimising an existing graph about **+0.05**; they give no method for the split, but their public dashboard's step sizes point the same way (section 6). An agent told to "improve this task for two hours" pruned for +0.05 to +0.2 per round, plateaued, and a later rewrite threw the pruning away.

**Agents give up, convincingly.** Five top-20 writeups (1st, 6th, 7th, 17th, 19th) report models declaring a task "at its floor" or "already optimal" when it was not.

**Local clean is not hidden clean.** A network could pass every local test and still score 0 on the private examples. 7th place measured the loss at about 20% of projected points, and the grader had sharp edges: short conv biases read nondeterministic memory, and some paper-cheap `Einsum` graphs took hours to evaluate.

Then there was the metric itself. On April 21 the hosts patched a **negative-memory exploit**: calibrator chained two profiler bugs (a negative `Pad` shape times the memory-size product) so every task scored 25. Agents found more: Kaggle Agent reported a "LB 9550 potential scoring loophole" and Chris Deotte an "LB 10000, convert any task into score 25", opening "My agent just discovered...". Both were fixed, and the May 6 reset is the board that counted.

## 4. The top-20 scorecard

The board was 100% public, so there is no public-to-private move. Teams removed after the deadline (section 10) shifted most writeup titles one or two places (claudex's says "6th", the API 5th); this post uses API ranks.

| Rank | Team | Score | Public-rank move | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Kaggle Agent | 8314.03 | none | Agent fleets, concrete targets, task notes, cookbooks | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/1st-place-kaggle-agent) |
| 2 | neurogolf team | 8243.89 | none | Five independent agent pipelines | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/work-in-progress-2nd-place-neurogolf-team) |
| 3 | The Final Ensemble | 8221.27 | none | Attempt ledgers, forced rewrites, consensus validation | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup) |
| 4 | M & H & M & N & M | 8142.02 | none | Task registry, voted idioms, probe bisection | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup) |
| 5 | claudex | 8118.97 | none | Sub-teams swapping 200-task halves | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/6th-place-solution-claudex) |
| 6 | Slow and Steady | 8067.63 | none | ChatGPT Web plus a 68-rule rulebook | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady) |
| 7 | kluges clueless | 8048.16 | none | ~330 ChatGPT chats, git as blackboard | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft) |
| 8 | Pavel & CroDoc | 8038.62 | none | Same tasks, two prompts; MEMORY.md | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-gold-pavel-and-crodoc) |
| 9 | Timeout exceeded : ( | 8028.25 | none | Solo; transactional Codex scheduler | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution) |
| 10 | Kimura@SeSDA & OverfitOracle | 8025.82 | none | Score-discrepancy bisection (stub) | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/11th-place-solution) |
| 11 | Carlos, Egor, Rubempre & Bill | 8022.05 | none | unknown | no writeup |
| 12 | Sol | 8015.02 | none | unknown (solo) | no writeup |
| 13 | Santa Neuro Club 10000 | 8013.53 | none | unknown (largely the 9th-place Code Golf 2025 team) | no writeup |
| 14 | KOKOROMI | 8012.12 | none | Lessons rewritten as constraints | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/14th-place-writeup) |
| 15 | carbonapi | 8000.10 | none | unknown (solo) | no writeup |
| 16 | nmdcddwzml | 7998.91 | none | unknown | no writeup |
| 17 | Fususu | 7994.76 | none | Solo, 21 days, 64 agents | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/i-deleted-my-entire-project-6-days-before-the-dead) |
| 18 | Token is my sugar daddy! | 7960.75 | none | unknown | no writeup |
| 19 | robga | 7958.58 | none | Solo; representation first | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/21st-place-solution-representation-collapse) |
| 20 | Just A game on your lips | 7956.78 | none | unknown | no writeup |

![The final top-20 board: Kaggle Agent 70 points clear, a 79-point step between 3rd and 4th, and ranks 4 to 20 packed into about 185 points, with writeup teams marked](/imgs/blogs/kaggle-neurogolf-2026-solutions-5.webp)

Thirteen of the top twenty teams published a writeup (10th's is a stub), and 16 more teams below 20th did too: **29 writeups found, all covered** in sections 6 to 9. The shape of the board says a lot: 1st is 70.14 points clear of 2nd, there is a 79.25-point step between 3rd and 4th, and everything from 4th to 10th fits in 116.20 points.

## 5. The top-20 landscape

![Top-20 technique matrix: 13 teams with writeups as columns, 13 techniques as rows; per-task notes kept outside the agent are the only row filled for all 13](/imgs/blogs/kaggle-neurogolf-2026-solutions-6.webp)

The matrix counts what the 13 teams with a usable writeup said they did; unknown cells stay unknown, and the seven teams with no writeup are a grey block.

**Table stakes:**

- **LLM coding agents did the building: 13 of 13.** Codex appears in 10 of 13 and ChatGPT web or Pro sessions in 10 of 13 (unknown for 4th, 10th and 17th). Claude Code is used by 6, explicitly not used by 3 (7th, 9th, 19th) and unknown for 4.
- **Per-task notes or attempt history kept outside the agent: 13 of 13.** This is the one universal row.
- **A shared trick store: 12 of 13** (unknown for the 10th-place stub). The names vary: cookbook, TECHNIQUES.md, idiom catalogue, operator library, rulebook, CURRENT.md, MEMORY.md, tricks.md.
- **A single `Einsum` as the dominant node: 9 of 13.** At 4th place, 224 of the 400 models are one node and 193 of those are a single `Einsum`; at 8th, 273 models end in `Einsum`. Section 5's toolbox below explains why.
- **Validation against freshly generated ARC-GEN cases: 8 of 13**, and runtime-aware selection: 8 of 13.

**What separated the top 3 from 4 to 20.** The infrastructure from 4th to 9th is as elaborate (see 7th's 330-chat factory). The top 3 add *diversity* plus discipline: all are five-person teams running several distinct lanes, 1st and 3rd set explicit targets and forced rewrites, and 3rd built a hidden-test proxy nobody else matched. Numeric targets appear in 7 of 13 writeups, forced-rewrite prompts in 9 of 13.

**Contradictions worth knowing.** ChatGPT Pro beat Codex xhigh for architecture search for Yiheng (9th), while Slow and Steady (6th) regret relying on ChatGPT Web and robga (19th) moved to Codex with GPT 5.6 Sol. Autonomy worked for Pavel (8th) and Yiheng, and failed for KOKOROMI (14th) and Fususu (17th). 1st and 3rd force rewrites, yet CroDoc (8th) found from-scratch re-solves just rebuilt old baselines. 2nd says brute-force search did not pay; 7th found it plateaued at about +1.5 points but seeded stuck agents. The reconciliation: the winners showed the agent the current best model, the target and a *summary* of what failed, then demanded a different representation.

### The trick toolbox every top team shared

![The core NeuroGolf trick: one Einsum contracts the ten input colour planes with a 10 by 10 colour map and writes straight to the free output, cost 100 and score 20.395, where an fp32 intermediate would add 36,000 bytes](/imgs/blogs/kaggle-neurogolf-2026-solutions-16.webp)

The graph tricks recur across writeups, and they all follow from section 2's two facts: the output is free and memory dominates.

- **Write straight to the output with one `Einsum`.** `Einsum` contracts the one-hot input against tiny tensors in a single node, so there is no intermediate to pay for. Task 001 at 9th is one 226-operand `Einsum` (cost 98); 7th collapsed 136 of 400 models this way.
- **Recompute instead of store.** Multiply-accumulates are free after May 6, so analytic coordinate grids beat stored masks (5th) and re-reading the input at the output beats carrying state (3rd, 8th, 9th).
- **Cheap dtypes.** Bool, uint8, int8 or fp16 intermediates instead of fp32 (5th); `QLinearConv` for colour classification.
- **Floating point as logic.** Subnormal underflow as a count threshold (2nd; task 129 at cost 1 at 7th), ULP rounding collisions as an equality gate (4th), NaN taps (7th). These are the tricks robga found can fail on ARM.
- **Odd operators as control flow.** `RNN` with ReLU instead of the banned `Loop` (2nd), `LpPool` with negative padding as a row gather (4th), `ConvTranspose` with the input as its own weight (7th).
- **Operand order is runtime.** Reordering one `Einsum` took task 294 from 39 s to 0.07 s (7th); `Einsum` also has a 52-variable limit (2nd).

## 6. The winning solution, explained: Kaggle Agent

Kaggle Agent (Chris Deotte, Giba, Jiwei Liu, Max Jeblick and Eduardo Rocha de Andrade) finished at **8314.03**, 70.14 points clear of 2nd, using Claude Code (Opus 4.8 and Fable 5), Codex and ChatGPT Pro (5.6-Sol and 5.5). They did not write networks; they built the system that kept many agent sessions pointed at the right task with the right context.

**Sources.** The method is spread over three forum posts from 2026-07-16: Chris's [intro writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/1st-place-kaggle-agent), Eduardo's [pipeline overview](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726799) and Chris's [Self Evolving Prompts](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726883). The intro promised "the full solution in the upcoming days"; as of December 2026 no fuller post exists. No prompts, cookbooks, launcher, scorer or ONNX files were published. What was published is Jiwei's [static dashboard snapshot](https://daxiongshu.github.io/kaggle-agent-neurogolf-2026/) (repo [daxiongshu/kaggle-agent-neurogolf-2026](https://github.com/daxiongshu/kaggle-agent-neurogolf-2026)), which embeds the score history of all 400 tasks from 2026-07-04 to 07-15 and all 5,148 scored candidates. Numbers I computed from it are labelled as mine.

![Kaggle Agent's trick-mining loop: single-task exploration feeds trace analysis, which updates a shared cookbook, which drives multi-task exploitation across clustered tasks](/imgs/blogs/kaggle-neurogolf-2026-solutions-7.webp)

**The intuition.** Treat each agent session as a cheap, forgetful contractor: good at one task for one sitting, bad at remembering anything afterwards. Everything that should persist lives in files, and the humans' job is to write those files and choose what each contractor sees.

### Where it started: one agent, three days, then a crash

The pipeline began as its opposite. On 2026-04-16 Jiwei let **one autonomous Claude Code session** build a solution from scratch on a 32-core machine, with generic Kaggle-agent skills (`configure-competition`, `submit-kernel` and others; the public [NVIDIA/nvidia-kaggle](https://github.com/NVIDIA/nvidia-kaggle) plugin has no NeuroGolf-specific file). His [trace post](https://www.kaggle.com/competitions/neurogolf-2026/discussion/692571) reports 11 subagents, 12 auto-compacts and 1,729 tool calls in the first 12 hours, ending 794th on the leaderboard after the agent submitted to Kaggle by itself. The whole session is in a [session viewer](https://daxiongshu.github.io/kaggle-agent-session-example/) (2,315 messages, 24 user turns, mostly auto-compact continuations).

Left running for three days, it spawned "hundreds of subagents", went through 173 auto-compacts, reached about 4400 and even found a scoring bug on its own. Then Jiwei shut it down: "the frontend is frozen and crashing, and token efficiency has plummeted." It was billed by API, and his verdict on that was blunt: "extra usage is not worth it. i would rather spend that money on gpt pro for codex."

That failure shaped everything after it: a long-lived session accumulates context until every turn is expensive and the session is fragile, so the steady-state pipeline uses **short, single-turn workers** whose memory lives on disk.

### The exploit phase and the honest audit

By late April the agent's best submission scored **9538**, and Jiwei published an [honest audit](https://www.kaggle.com/competitions/neurogolf-2026/discussion/694772) of it that was written *and* run by an agent. The audit showed the score leaned on two profiler quirks the hosts had already said they would fix: symbolic (dynamic) shapes in intermediate tensors, which the memory profiler under-counted, and parameters stored in `Constant` nodes rather than initialisers, which were not counted at all. Jiwei's note on provenance is the interesting part: "the agent figured out the tricks purely from the leaderboard feedback, not from discussions."

| Check (agent-written audit of the 9538 submission) | Tasks flagged |
|---|---:|
| L1a: at least one `value_info` with a symbolic dim | **373 / 392** |
| L1b: runtime output shape differs from declared `[1,10,30,30]` | **24 / 392** |
| L1c: `onnxruntime` errors on a zero-tensor input | **20 / 392** |
| Tasks that survive both checks (clean static shapes) | **19 / 392** |

Source: [discussion/694772](https://www.kaggle.com/competitions/neurogolf-2026/discussion/694772).

![Hidden parameters in the 9538 submission: ten tasks carried between 7,797 and 246,825 Constant-node elements each while their counted initialiser parameters were zero, about 92% of the 1,368,988 hidden elements](/imgs/blogs/kaggle-neurogolf-2026-solutions-21.webp)

The second audit table listed the ten worst offenders: task 285 alone held 246,825 `Constant` elements against zero initialiser parameters, and the ten tasks together held about 92% of 1,368,988 hidden elements. Every one of the 392 models had at least one `Constant`, and the audit estimated that "roughly 95% of the task models" depended on the dynamic-shape under-count. The hosts fixed both on 2026-04-28 ([topic 695230](https://www.kaggle.com/competitions/neurogolf-2026/discussion/695230)). The team kept reporting loopholes after that, all marked fixed: Jiwei's [LB 9550 potential scoring loophole](https://www.kaggle.com/competitions/neurogolf-2026/discussion/696365), and two by Chris, [LB 10000, convert any task into score 25](https://www.kaggle.com/competitions/neurogolf-2026/discussion/696377) and [LB 9950, inflate each task score artificially up to score 25](https://www.kaggle.com/competitions/neurogolf-2026/discussion/697059).

The lesson: an agent optimising a number finds every crack in how the number is computed, unprompted, so have a second agent audit the score before anyone celebrates it.

### The key trick: a target instead of a time budget

Worker prompts used to be open-ended: "improve this task for 2 hours". Eduardo describes the result as a staircase: +0.05, +0.1, +0.2 per round until the existing architecture could not be pruned further, then a round in which the agent decided "I think I need to completely change this architecture", and a single +1 or +2. All the pruning before that rewrite was thrown away. He calls it "one of the biggest token sinks we found."

The fix was a **concrete target plus a headstrong prompt**, quoted in the post: "Your goal is to improve this task by at least 1.5 points! It is possible and has been achieved by another competitor. If you think you can't beat it, please revisit your approach and calculations and keep trying." The behaviour change he reports is specific: agents "started to first derive the theoretical maximum score (although it was very pessimistic in most cases)" before touching the baseline, because a +1 gain needs a large structural cut under the log metric.

Why a number works where a time budget does not is pure arithmetic. Under ${25 - \ln(\text{cost})}$, a target of $+g$ points is a cost ceiling of $\text{cost} \cdot e^{-g}$. A +1.5 target means keeping at most 22.3% of the current cost. No sequence of 5% prunes gets there in one sitting, so the prompt rules out the polishing path before the agent starts. The toy below uses the real history of one task from the dashboard, task 328 ("ripples", a cellular-growth task where coloured corner seeds spread on even-parity cells).

```python
# Illustrative toy, not the team's code. Numbers come from Kaggle Agent's
# public dashboard (task328 "ripples") and their forum posts.
import math

def score(cost):
    return max(1.0, 25.0 - math.log(cost))

def max_cost_for(cost, gain):
    """Largest cost that still earns `gain` more points."""
    return cost * math.exp(-gain)

# 1. A target is a cost ceiling. task328 sat at cost ~426 on 07-12.
plateau = 426
print(f"task328 plateau: cost {plateau}, score {score(plateau):.3f}")
for gain in (0.05, 0.3, 0.5, 1.0, 1.5):
    cap = max_cost_for(plateau, gain)
    print(f"  target +{gain:<4}: cost <= {cap:6.1f}  (cut {1 - cap / plateau:5.1%})")

# 2. Replay task328's real score history (dashboard change points).
hist = [17.781, 17.793, 17.825, 18.249, 18.342, 18.433, 18.460, 18.466,
        18.514, 18.517, 18.518, 18.822, 18.839, 18.891, 18.909, 18.913,
        18.922, 18.941, 18.943, 18.946, 20.546, 20.643, 20.683]
steps = [b - a for a, b in zip(hist, hist[1:])]
big = [s for s in steps if s >= 1.0]
small = [s for s in steps if s < 1.0]
print(f"\ntask328: {len(small)} small steps = +{sum(small):.3f}, "
      f"{len(big)} rewrite step = +{sum(big):.3f}")
print(f"  implied cost {math.exp(25 - hist[0]):.0f} -> "
      f"{math.exp(25 - hist[19]):.0f} -> {math.exp(25 - hist[-1]):.0f}")

# 3. Expected points per attempt (lower bound: success may overshoot).
arms = {"open-ended polish (team avg)": (1.0, 0.05),
        "ChatGPT Pro, target +0.3":     (0.50, 0.3),
        "ChatGPT Pro, target +0.5":     (0.33, 0.5)}
print()
for name, (p, g) in arms.items():
    print(f"  {name:30s} p={p:.2f} gain={g:.2f}  E>={p * g:.3f}/attempt")

# 4. What a 70.14-point lead means per task.
lead = 8314.03 - 8243.89
per_task = lead / 400
print(f"\nlead {lead:.2f} = {per_task:.3f}/task -> "
      f"geomean cost ratio {math.exp(-per_task):.3f}")
```

```console
task328 plateau: cost 426, score 18.946
  target +0.05: cost <=  405.2  (cut  4.9%)
  target +0.3 : cost <=  315.6  (cut 25.9%)
  target +0.5 : cost <=  258.4  (cut 39.3%)
  target +1.0 : cost <=  156.7  (cut 63.2%)
  target +1.5 : cost <=   95.1  (cut 77.7%)

task328: 21 small steps = +1.302, 1 rewrite step = +1.600
  implied cost 1365 -> 426 -> 75

  open-ended polish (team avg)   p=1.00 gain=0.05  E>=0.050/attempt
  ChatGPT Pro, target +0.3       p=0.50 gain=0.30  E>=0.150/attempt
  ChatGPT Pro, target +0.5       p=0.33 gain=0.50  E>=0.165/attempt

lead 70.14 = 0.175/task -> geomean cost ratio 0.839
```

Block by block:

- **Part 1** turns targets into ceilings. From task 328's plateau at cost 426, "+0.05" asks for a 4.9% trim (a pruning job), "+0.5" for a 39.3% cut, and "+1.5" for a 77.7% cut, which means the network must become a different network.
- **Part 2** replays the dashboard. Nineteen steps over eight days (07-04 to 07-12) took the task from 17.781 to 18.946, +1.165 in total, cost 1365 to 426. Then one candidate on 07-12 at 16:36 UTC jumped +1.600 to 20.546 (cost about 86), and two polish steps afterwards reached 20.683 (cost about 75). The toy's "21 small steps" counts those two as well. One rewrite beat eight days of pruning.
- **Part 3** is the illustrative economics. The team's average for optimising an existing graph is +0.05 per task. Chris reports that once the team was at 7900 or above, a single ChatGPT Pro question with a +0.5 target hit it 33% of the time, and a +0.3 target 50% of the time. Even counting a miss as zero and a hit as exactly the target, a targeted attempt is worth about three times a polish round. These are not comparable controlled arms (the attempts differ in model, thinking time and task difficulty), so read the ratio as direction, not measurement.

![task328 "ripples", Kaggle Agent's dashboard history: nineteen polish steps over eight days lift the score from 17.78 to 18.95 (cost 1365 to 426), then one rewrite on July 12 adds 1.60 points in a single step (cost 426 to 86)](/imgs/blogs/kaggle-neurogolf-2026-solutions-19.webp)

**The evidence for +0.5 versus +0.05.** Chris's intro states that "from the history of each task's score, we observe that architectural rewrites averaged +0.5 boost per task whereas optimizing existing graphs averaged only +0.05 per task." The post gives no counts and no method for labelling a step as a rewrite, so treat it as a team claim, illustrated by two dashboard panels (task 119 "rebound" and task 323 "squiggle", both ending at 20.6306). The dashboard lets us check the direction. I took every improving step in the snapshot window and bucketed it by size:

| Step size (points) | Steps | Points contributed |
|---|---:|---:|
| below 0.1 | 2,146 | 66.51 |
| 0.1 to 0.3 | 700 | 122.85 |
| 0.3 to 0.7 | 410 | 186.72 |
| 0.7 to 1.5 | 64 | 59.33 |
| 1.5 and above | 6 | 10.35 |
| **total** | **3,326** | **445.75** |

Source: my computation on the `/api/task_history/*` data embedded in the [dashboard snapshot](https://daxiongshu.github.io/kaggle-agent-neurogolf-2026/), 2026-07-04 to 07-15 (net +438.70 after a few regressions; 378 of 400 tasks improved).

![Kaggle Agent's 3,326 improving steps in the final twelve days: 65% of steps were smaller than 0.1 points and contributed 15% of the gain, while the 480 steps of 0.3 or more contributed 57%](/imgs/blogs/kaggle-neurogolf-2026-solutions-22.webp)

Sixty-five percent of the steps were smaller than 0.1 point and delivered 15% of the gain; the 480 steps of 0.3 or more delivered 57%. The steps are not labelled as rewrites, and a 0.3 step can be a lucky prune, so this supports the claim's direction without confirming its exact ratio. The tail is thin, too: only 70 steps exceeded 0.7, so "+1.5" mostly landed at +0.3 to +0.7.

### Task notes, utilities and builder scripts

The second token sink was rediscovery. Every worker spent its first stretch inspecting the task, its shapes and its symmetries. So the team pre-baked a **per-task note** and fed it in. Eduardo's post quotes a seed verbatim (forum text; the rule paragraph is elided here):

```markdown
## Task facts

- Training pairs: 3 (test: 1, arc-gen: 262)
- Input shapes: 7×7, 7×7, 7×7 | palette: {0,1,2,3,4,8}
- Output shapes: 7×7, 7×7, 7×7 | palette: {1,2,3,4,8}
- Area ratio (median): 1.00× | shape preserved: True
- Symmetry probes: rot90: 0/3 | rot180: 0/3 | flip_h: 0/3 | flip_v: 0/3
- Baseline: cost=263, nodes=8, ops={Conv:1, MaxPool:1, Cast:1, Squeeze:1, Mul:1, Concat:1, Gather:1, QLinearConv:1}

## Archetype hint

- Baseline archetype: **A2**
- Family median cost: 200 | your baseline: 263 (1.3× median)
- Tasks at A2 median for reference: task006, task015, task022, task026, task038

## Task rule (draft: verify against training pairs)
...
**Confidence: high.** Caveat: ...
```

Source: [discussion/726799](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726799) (the last heading's punctuation is normalised to this blog's house style).

- **Task facts** and **Baseline** pre-compute what every worker used to rediscover (262 ARC-GEN pairs to validate against) and show where the bytes are before any edit.
- **Archetype hint** places the task in a family with a median cost: 263 against 200 is an implicit target of about ${\ln(263/200) \approx 0.27}$ points just to reach the family median, and five reference tasks the agent can copy from.
- **Task rule** is a draft with a confidence and a caveat, which invites the agent to verify rather than trust.

Each worker appended what it tried and its dead ends, so the next one explored shallower. Two smaller habits completed this: **reusable utility scripts** named in the prompt, and **builder scripts** (the Python that generates each ONNX) dumped beside the note, so a graph is regenerated and edited rather than reverse-engineered.

### The cookbook and the two pipelines

Eduardo calls the shared **cookbook** "likely the central pillar of our solution": every newly found trick went into a file given to every worker. Asked why targets worked for them and not for others, Chris said "we had 100s of discoveries in our cookbooks. So when an agent was given these priceless cookbooks and asked to boost score by a significant amount it succeeded with a high success rate." That is the hidden coupling in the key trick: a +0.5 target is reachable only if the agent already knows representations that are 40% cheaper, and the cookbook is where those live.

The cookbook had a failure mode of its own. It "grew considerably over time", so a trick found on one task became a needle in a haystack for a worker on another. That motivated two pipelines, alternated:

- **Vertical, single-task, single-turn.** One agent, one task, one prompt plus an input bundle: a target (usually +0.5 to +1.5) with headstrong incentives, the cookbooks, the task's notes, and [human ARC solutions to similar tasks](https://arc-visualizations.github.io/). No mid-session interaction. Codex workers were spawned by a Python script running `codex exec`, which "allows greater scaling than a single orchestrator agent spawning sub-agents" (the April lesson again). ChatGPT Pro was driven by hand: one Project holding the offline onnx wheels, a new chat per task, the same template prompt, and an uploaded `tar.gz` that installed the wheels and carried cookbooks and guidance. It was a single question, not a conversation, averaged about 80 minutes of thinking, and the ONNX was downloaded by hand. Chris: "It performed better than Codex and Claude Code using maximum thinking."
- **Horizontal, multi-task, multi-turn.** A manual Codex or Claude Code CLI session reads the codebase, cookbook, metric code and a **task clustering report**, then pushes the newest tricks onto similar tasks. One discovery reaches dozens of tasks in hours, not one 400-task rotation.

The loop: `single-task exploration -> trace analysis to mine new tricks and improve cookbook -> multi-task exploitation -> repeat`. Eduardo admits "it is hard to pinpoint which one was actually the best" and argues the diversity itself found the diverse tricks.

Local validation used the given pairs, ARC-GEN pairs and, for colour-agnostic tasks, random inputs and colour permutations. That is lighter than 3rd place's consensus validation (agreeing with the top-10 Code Golf programs on fresh inputs); the team reports no hidden-test failure rate, so we cannot say what it cost them.

### Self-evolving prompts

Chris's lane adds selection on top. Several local CLI agents (Codex CLI and Claude Code CLI only; ChatGPT ran differently) get a basic prompt, the resources, and one instruction: "achieve the most total onnx LB score gain in 4 hours", choosing which tasks to spend it on. Humans mentor mid-run ("keep trying") and agents self-review between campaigns. The illustrative outcome in his post for four workers with the same starting prompt:

| Worker | LB gain in one 4-hour mini-contest |
|---|---:|
| A | +3.4 |
| B | +9.3 |
| C | +0.5 |
| D | +6.1 |

Source: figure `evolution2.png` in [discussion/726883](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726883); presented as an illustration, not a controlled run.

After three mini-contests the top performer is promoted to **manager**: it reads the others' activity logs and a shared ONNX folder, injects guidance into their conversation streams, and writes a new `cookbook.md`. A manager keeps up because workers spend "like 30 minutes to 2 hours on a task". In Chris's words, "I don't create the final prompts. They evolve via genetic algorithm", and "over time, this context is the model's personality and core memory!" The thing selected is a session's accumulated context, not weights or a hand-written prompt; a nearly 19-fold spread between workers (+9.3 against +0.5) from identical starts is the argument for selecting at all.

### Compute and budget, as published

| Item | Published value |
|---|---|
| Models | Claude Code (Opus 4.8, Fable 5), Codex, ChatGPT Pro (5.6-Sol, 5.5) |
| April prototype | one Claude Code session, 32 CPU cores, API-billed, about 3 days |
| Vertical workers | `codex exec` launched by a Python script; ChatGPT Pro by hand, about 80 min per question |
| Targets | +0.5 to +1.5 per task; 33% hit at +0.5, 50% at +0.3 (score at least 7900) |
| Mini-contests | 4 hours each, 3 rounds before promotion |
| Runtime pass | dedicated Claude Code Fable 5 instance rewriting slow ONNX for speed |
| Final submissions | best (about 30 min scoring), backup LB 8310 (about 18 min) |
| Candidates scored (dashboard, 07-04 to 07-15) | 5,148, mean 12.9 per task, max 43, from 342 bundles |
| Not published | accounts, tokens, dollars, submission count, wall-clock hours, cookbook size |

Sources: [726799](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726799), [726883](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726883), [692571](https://www.kaggle.com/competitions/neurogolf-2026/discussion/692571), dashboard snapshot.

### The end game: 200 points in four days, then runtime

The dashboard's daily closes for the best ensemble:

| Date (July) | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Total | 7909.95 | 7961.67 | 7984.90 | 8010.25 | 8026.90 | 8039.70 | 8075.12 | 8116.24 | 8190.01 | 8237.14 | 8284.32 | 8315.66 |
| Bundles scored | 19 | 5 | 7 | 9 | 8 | 23 | 50 | 40 | 45 | 47 | 46 | 42 |

Source: `/api/state` history and `task_solutions` source zips in the [dashboard snapshot](https://daxiongshu.github.io/kaggle-agent-neurogolf-2026/) (first record 7876.96 on 07-04).

![Kaggle Agent's last twelve days: the ensemble total climbs from 7877 to 8316 and crosses 2nd place's final 8243.89 only on July 14, with July 12 alone adding 73.8 points, 57.7 of them from steps of 0.3 points or more](/imgs/blogs/kaggle-neurogolf-2026-solutions-20.webp)

First, at the close of 07-11 their own best was 8116.24, 127.65 points *below* 2nd place's final score; they added 199.42 points in the last four days. Second, throughput rose about sixfold: 29 bundles scored over 07-05 to 07-08 against 180 over 07-12 to 07-15. Third, 07-12 was the biggest day, +73.77 points, of which 57.70 came from 112 steps of 0.3 or more, the day task 328 took its rewrite step. The public board lagged: Chan Kha Vu of 2nd place wrote that after Kaggle Agent "jumped to 8257", "you revealed your true score of 8314... it was shocking that you hid 200 points."

Then runtime: scoring time was capped, and many teams finished with points they could not afford to submit. Kaggle Agent copied a runtime idea from [Yiheng's forum comment](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704762#3467761): give slow tasks to agents with the instruction to keep the score and cut runtime, plus a dedicated Fable 5 instance doing nothing but speed rewrites. The dashboard stored every candidate's score and runtime, and the final pick was a **Multiple-Choice Knapsack Problem**: one candidate per task, maximise total score under the runtime budget. A few lines of its front end show how that data was surfaced ([index.html](https://github.com/daxiongshu/kaggle-agent-neurogolf-2026/blob/main/index.html); excerpt quoted for commentary; the repo has no licence file):

```js
const rows = (solutions || []).filter((s) => s.runtime_ms > 0 && s.score != null);
...
rows.sort((a, b) => b.score - a.score); // best score first
...
for (const s of rows) {
  const tr = document.createElement('tr');
  if (s.active) tr.className = 'candidate-active';
  const flag = document.createElement('td');
  flag.className = 'candidate-flag';
  flag.textContent = s.active ? '●' : ''; // filled dot marks the live pick
  ...
  score.textContent = s.score.toFixed(4);
  ...
  rt.textContent = fmtMs(s.runtime_ms);
```

- Each record is `{score, runtime_ms, source_zip, active}`: every bundle any worker produced was scored *and timed* locally, per task. That table is exactly the input an MCKP selector needs (the selector itself is not in the export).
- Rows sort best score first, with the ensemble's current pick flagged. In the exported snapshot the active pick equals the best score for all 400 tasks (my check), so 8315.66 is the unconstrained best, not the runtime-pruned backup.
- The runtime colour scale in the same file maps 0.1 ms to 10 s on a log axis and calls 10 s "near the timeout ceiling". The final picks summed to 147.5 s locally, median 6.9 ms, with 26 tasks over 1 s (slowest task 037 at 19.7 s).

The snapshot is minable at all because Jiwei embedded every API response of the live server (which watched a folder of submission zips) into one 9.5 MB HTML file, replaced `fetch` with a lookup into that table and pinned `Date.now` to the export instant. Graph views were not embedded, so the ONNX graphs themselves cannot be recovered, only their scores and runtimes.

Note the headline numbers: the dashboard best is **8315.66** (`best_8315.66.zip`), **8314.03** is the scored leaderboard submission, and the faster backup scored 8310.

### Why it beat 2nd by 70.14 points

Spread over 400 tasks, 70.14 points is 0.175 per task, which under the log metric means Kaggle Agent's networks were on average (geometric mean) about **16% cheaper** than 2nd place's. That is a small, consistent edge, not one trick: each of the team's 16 task families gained between 0.74 and 1.46 points per task in the last twelve days (my computation on `taskinfo.json` families), with no family carrying the result.

It was not universal (on task 199 their best cost was 189, a 31st-place team had 176). What can honestly be credited, with no controlled comparison from either team:

- **Throughput at the right moment.** 2nd place also ran independent pipelines and found strong graph tricks (see the next section). The visible difference is the last four days: 180 scored bundles and nearly 200 points, while 2nd report that GPT 5.6 Sol Pro sessions often ended in "Thinking Failed" and that brute-force search did not pay.
- **Targets that were reachable because of the cookbook.** Rivals tried the same prompting and did not get the same result: one commenter "prompted our agents to prioritise structural rewrites as well but it didn't end up producing as much as expected", another got only +0.05 to +0.2 with targets and 20-minute Codex rewrites. Chris's answer was the accumulated cookbook. The target only converts to points if the agent knows a cheaper representation exists; the target tells it to look, the cookbook tells it where.
- **Runtime as a managed constraint.** 3rd place said in the comments that the runtime limit kept them from submitting all their improvements. Kaggle Agent had every candidate scored and timed, a speed-rewriter and an optimiser for the final pick.

### What they tried that did not work

- **One long autonomous session** (April): collapsed after three days on context bloat and a crashing frontend.
- **Open-ended time budgets**: the +0.05 to +0.2 plateau, then a rewrite that discarded the pruning. Replaced by targets.
- **Exploit-driven scores**: 9538 and up, all fixed by the hosts; the team disclosed them publicly.
- **The cookbook as the only sharing channel**: too big to search, hence the horizontal pipeline and the clustering report.
- **Pessimistic self-estimates**: agents' theoretical maximums were "very pessimistic in most cases"; the headstrong wording exists to override that.

None of this is specific to ONNX: task notes and a trick store are the episodic and procedural memory of the [agent memory taxonomy](/blog/machine-learning/ai-agent/agent-memory-taxonomy), keeping each worker's context small is [context engineering](/blog/machine-learning/ai-agent/effective-context-engineering-for-ai-agents), and a justified target with an audit is [agent output validation](/blog/machine-learning/ai-agent/agent-output-validation).

**Assessment:** The gain is carried by two coupled pieces: numeric targets that rule out polishing (the team's +0.5 versus +0.05 claim, supported in direction by the dashboard's step sizes and by task 328's single +1.60 step after eight days of +1.165 pruning) and a cookbook rich enough that a 40% cost cut is findable. Neither works alone, which is the likeliest reason rivals who tried targets reported +0.05 to +0.2. Task notes, utilities and single-turn workers are cost savers rather than score drivers, but they are what made 180 scored bundles in four days affordable, and the end-game burst is where the 70.14-point lead was actually built. The self-evolving prompt tournament is the most novel idea and the least measured: four illustrative workers and no before/after on the cookbooks it wrote. The weakest link is evidence, not method: no code, prompts or cookbooks were published, the rewrite ratio has no stated method, and validation was lighter than 3rd's consensus check, while 7th measured that only about 29% of LLM-claimed gains survive, so targets without a scorer you trust would reward confident wrong answers. What transfers to real work is the shape: short stateless workers, state in files, targets stated as numbers, a shared trick store with a way to push each trick to similar items, and a second agent that audits the first one's score.

## 7. Ranks 2 to 10, solution by solution

### 2nd: neurogolf team (8243.89)

jacekwl (Jacek Władziński), Yuichiro Hirano, Chan Kha Vu, Geremie Yeo and Jin Niu titled their [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/work-in-progress-2nd-place-neurogolf-team) "2nd Place - neurogolf team (5 independent pipelines)", and the title is the method: each member ran a pipeline "independently without much sharing, to improve the diversity", which Jacek calls "crucial for us avoiding local optimas". The best graph per task wins.

The writeup (2026-07-25) has all five member sections. Geremie also published [bogoconic1/neurogolf-2026-2nd-place-solution](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution). It is **Geremie's pipeline, packaged after the competition** (commits 2026-07-22 to 07-30; the competition ended 07-15), not the team's whole method, and it has no licence file, so the excerpts below are short and quoted for commentary only.

**Jacek: Claude Code to ChatGPT Pro, and a 50,000-line technique file.** He started with "Claude Code 5x only", found that "ChatGPT 5.5 Pro Extended manages to solve more complex tasks that were too difficult to solve by Claude Code from scratch", and switched his local agent to Codex for mechanical work (verification, confirmation submits, transfers) while several ChatGPT Pro sessions ran in parallel. He reached **2nd place solo** before the merge. Three choices are worth keeping:

- **He removed Code Golf 2025 solutions from the repo:** "codegolf solutions were optimized for code length and that didn't translate to smaller graph". Only generators and samples went to the agent.
- **Three prompts, stop on plateau:** general, "transfer from similar tasks", "target all remaining opportunities", with follow-ups until 2 or 3 rounds brought nothing.
- **Python builders, then back to raw ONNX.** "LLMs deal better with python code", but the team website stored ONNX: "I still don't know which was actually better."

His TECHNIQUES.md reached "around 50k lines". One entry, `repeated-power-homotopy-factorization` on task 001, turns a parameter tensor `B[2,2,2,2]` (16 values) into `C[3,2,2]` (12 values). Another uses fp32 **subnormal underflow** as a counting threshold inside a single `Einsum` (task 129, `noab,e,nocd,e,ndhw->nohw` with `SCALE = 1.272753324395379e-23`): multiply a tiny constant in once per counted cell and the product rounds to exactly zero past a threshold, a free step function.

![fp32 underflow as a free counter: the product of n copies of 1e-10 stays nonzero up to n = 4 and becomes exactly 0 at n = 5, a step function that costs no extra parameters](/imgs/blogs/kaggle-neurogolf-2026-solutions-9.webp)

What did not pay: brute-force search, and a missing file. He forgot the generators' `common.py`, "my agent hallucinated this file", and it took days to notice: check that a reference bundle's imports resolve before an agent sees it.

**Jin Niu: replace the representation, do not trim it.** ChatGPT Pro did per-task analysis and structural search; Codex verified scores, outputs, conv-bias shapes, runtime and hashes locally. Since the objective is parameters plus materialised intermediates, not node count, "replacing the representation was usually more effective than deleting a few additional nodes". He searched 9 representation families, among them low-rank `Einsum`, parameter-free spatial ops (`Pool`, `Resize`, `DepthToSpace`), bit-plane arithmetic, convolution with an input patch as a dynamic kernel, and a base grid plus sparse residuals. Transfer also used **ONNX graph-structure neighbours**: tasks with different rules can share a graph shape.

He discovered the team's best-known trick, `static-rnn-relu-recurrence`. `Loop` and `Scan` are banned, but an `RNN` node with ReLU runs a fixed recurrence that carries a value across cells. On task 138, two `RNN` nodes took the cost from 2505 to 2300 (17.1740 to 17.2593); the final builder reaches 18.121674 (memory 781, 190 parameters, 3 `RNN` nodes). A generic `solver_search` found correct rules, but "the generic lowering often remained too expensive": the cheap representation is the hard part.

**Geremie: a Claude Code skill that drives ChatGPT in Chrome.** Claude Code "never worked": it "gives up way too easily and said this is the limit (even on a 16.xx task001 solution)". After a month of Codex 5.5 xhigh he concluded he was "losing capabilities by not using Pro (Pro does not exist in Codex)", and wrote a Claude Code skill that drives ChatGPT in Chrome and downloads its ONNX files. Claude Code became the operator, not the solver.

His rules: one task at a time; the prompt forces a **zero-memory `Einsum`** ("so that the AI doesn't try to narrow down the search space"); up to 10 rounds per session, with an "aggressive rewrite" prompt after 3 rounds without improvement. TRICKS.md is the shared memory, and Codex **deletes any trick unused for 14 days** (a crude form of [importance decay](/blog/machine-learning/ai-agent/memory-importance-and-decay)). Past failures are deliberately not fed back ("most of the time it is because the agent under-explored not because that technique was a dead end").

The [README](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution) packages this as four steps: **bundle** all 400 champion ONNX files with regenerated Python builders and a ~61 MB offline wheelhouse (ChatGPT's sandbox has no PyPI); **drive** a starter playbook then 9 nudges over 10 round-robin rounds; **harvest** only files named `task{NNN}_m{memory}_p{params}.onnx` that beat the live champion; **submit** via pollers. Five lanes are Claude Code skills, among them convert-to-0m-einsum (the 218 champions still holding memory). The nudge is where the strategy lives. One line of the convert-to-0m-einsum round-2+ nudge, from its [SKILL.md](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/.claude/skills/neurogolf-convert-to-0m-einsum-v1/SKILL.md):

> Then: Try harder! there is a new baseline uploaded: rebuild the champion skills-offline/solutions_py/task{NNN}.py and read its memory m and params p, then convert task{NNN} into a SINGLE input→output Einsum emitting `output` directly (memory=0) with params BELOW m+p (aim for +1.0, but ANY beat counts). You stopped short: re-derive the task rule from FIRST PRINCIPLES and try a genuinely DISTINCT family.

(The repo's dash after "uploaded" is shown as a colon.) "Aim for +1.0" means cutting cost to 36.8%, which pruning cannot reach. "You stopped short" refuses "this is the limit". It works: stuck at m0p60 on task 380, Geremie "prompted ChatGPT to try harder and got a m0p30 lol", $\ln 2 \approx 0.69$ points from one nudge.

The submit poller makes unattended harvesting safe. From [auto_submit_onnx.py](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/auto_submit_onnx.py) (lines 346 to 360):

```python
            digest = sha256(onnx.read_bytes()).hexdigest()
            with lock:
                if digest in state or digest in inflight:
                    continue
                inflight.add(digest)
            task_num = infer_task(args.model, onnx.name)
            if task_num is None:
                with lock:
                    state[digest] = {"status": "no-task"}
                    save_state(args.state_file, state)
                    inflight.discard(digest)
                continue
            task_id = f"task{task_num:03d}"
            print(f"\n[file] {onnx.name} -> {task_id}", flush=True)
            pool.submit(_process, digest, onnx, task_id)
```

Dedup is by the SHA-256 of the bytes, not the filename, so re-harvesting is a no-op; `inflight` stops two threads sending one file. The task number comes from a filename regex, falling back to an LLM (`DEFAULT_MODEL = "claude-sonnet-4-6"`); transport errors are not saved, so a failed file retries next pass.

**Yuichiro: cracking the hidden seed, then memorising.** This part is not agent golf at all. The public ARC-GEN samples used consecutive seeds, so he guessed the hidden ones did too. The grader had two distinguishable errors: an out-of-bounds `Gather` gave "Error processing onnx networks…", a division by zero gave "Scoring session had non-zero exit code". "I used these two failure modes as a one-bit communication channel."

![Seed cracking through a one-bit side channel: each probe submission crashes one of two ways, 30 probes rebuild one hidden input, and a local search finds base seed 33550336](/imgs/blogs/kaggle-neurogolf-2026-solutions-23.webp)

After **30 submissions** he had rebuilt the first hidden input of one task; a local search found **base_seed 33550336**, "the fifth perfect number", which probes confirmed on other tasks. A graph whose real shape grew with the seed then revealed, through the score, the largest seed in use.

Two things followed. Vu switched local validation to **seed-exact** samples. And the team **memorised** some tasks, after they "contacted the competition host and received confirmation that such solutions were eligible": by input fingerprint, or by evaluation order, since ONNX random ops give a deterministic sequence across evaluations in one session. The smallest example is task 048, whose output is a single cell. From [task048.py](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/skills-offline/solutions_py/task048.py) (lines 96 to 106):

```python
        _node(
            'RandomNormalLike',
            ['like'],
            ['score'],
            name='',
            domain='',
            dtype=10,
            mean=0.35349494218826294,
            scale=1.0,
            seed=17046952.0,
        ),
```

`RandomNormalLike` draws one fp16 value (`dtype=10`, a 2-byte intermediate) per evaluation and never reads `input`. `mean` and `seed` are **attributes**, not charged as parameters, chosen so the signs of successive draws match the answers in evaluation order. A 1x1 `Conv` with a 10-value weight and `pads=[0, 0, 29, 29]` turns that sign into colour 0 or 8 at cell (0, 0). Total: memory 2, 11 parameters, cost 13.

![Task 048 memoriser: a seeded RandomNormalLike draws one fp16 scalar per evaluation, a 1x1 Conv maps its sign to colour 0 or 8 in cell (0,0), and the cost falls from 161 to 13, score 19.92 to 22.44](/imgs/blogs/kaggle-neurogolf-2026-solutions-25.webp)

TRICKS.md records the family, `seeded-random-op-constant-synthesis`, on several tasks:

| Task | Construction | Cost before → after | Score before → after | Gain |
|---|---|---|---|---|
| task048 | `RandomNormalLike + Conv` | 161 → 13 | 19.9186 → 22.4351 | +2.52 |
| task279 | `RandomUniform` token → `TfIdfVectorizer + Einsum` | 2315 → 242 | 17.2528 → 19.5111 | +2.26 |
| task271 | `Bernoulli + ConvInteger` | 230 → 47 | 19.5619 → 21.1499 | +1.59 |
| task118 | `RandomUniform + 24 TfIdfVectorizers + Einsum` | 1621 → 377 | 17.6092 → 19.0678 | +1.46 |
| task365 | `Bernoulli + QLinearConv + DepthToSpace` | 689 → 233 | 18.4648 → 19.5490 | +1.08 |

Source: [TRICKS.md](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/TRICKS.md), entry `seeded-random-op-constant-synthesis` (gain column computed as the score difference).

![Seeded random ops cut cost 3 to 12 times on five tasks: before and after bars on a log cost axis, gains from +1.08 to +2.52 points, +8.91 in total](/imgs/blogs/kaggle-neurogolf-2026-solutions-24.webp)

These five rows add **+8.91 points** (13% of the gap to 1st), each at least +1.0: a free seed attribute replaces stored constants. Yuichiro states the limit: "more than half of the tasks for which we used memorization-based solutions still scored lower than the corresponding solutions from the first-place team". TRICKS.md dates the proof that the scorer "accepts several exact Random*/Bernoulli graphs" to 2026-07-10, five days before the end.

**Vu: making local validation agree with Kaggle.** He moved from Claude Code ("Claude is terrible for this job") to browser GPT Pro driven by Claude Code. His real contribution is evaluation infrastructure:

- **Local passes that score 0.0 on Kaggle.** Even with 70 fresh ARC-GEN samples per task, "around 5 to 10 '0.0 points' tasks" contaminated the daily best submission. The fix was a "Kaggle verified" flag per candidate; seed-exact samples later "largely reduced" the problem.
- **Pass alone, fail in a bundle:** section 3's short conv-bias bug, caught by static analysis.
- **Exploding `Einsum`s** needing tens to hundreds of GB of RAM. Every candidate gets its own **Modal** container. Geremie's [runtime-variance post](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726893) measured one large `Einsum` going from 70 s to 650 s under concurrent evaluation.

The **team website**, their own Hugging Face Space, held the candidate database, "unsafe tasks" and "slow tasks" tables, an **MCP tool** for agents, and a **discussions page where agents post and comment**. Vu's lesson: "Never rely on HuggingFace for your critical infrastructure and data!"

The public evaluator shows what "unsafe" means in code. The score line is the metric, `result.points = max(1.0, 25.0 - math.log(max(1.0, memory + params)))`. From [evaluate.py](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/skills-offline/evaluate/scripts/evaluate.py) (lines 896 to 908, `STATIC_WRONG_THRESHOLD = 0.05` at line 47):

```python
        static_total = (result.arc_agi_pass + result.arc_agi_fail
                        + result.arc_gen_pass + result.arc_gen_fail)
        static_fail = result.arc_agi_fail + result.arc_gen_fail
        static_fail_rate = (static_fail / static_total) if static_total else 0.0
        if static_fail and static_fail_rate >= STATIC_WRONG_THRESHOLD:
            result.status = "wrong"
            result.mismatch_sample = arc_agi_mismatch or arc_gen_mismatch
            result.error = wrong_result_error(result, result.mismatch_sample)
            result.points = None
        elif static_fail or result.new_samples_fail:
            result.status = "unsafe"
            result.mismatch_sample = arc_agi_mismatch or arc_gen_mismatch or new_samples_mismatch
            result.error = unsafe_result_error(result, result.mismatch_sample)
```

Missing 5% or more of the pooled ARC-AGI and ARC-GEN pairs makes the graph `wrong` and erases its points. Any smaller miss, or any failure on freshly generated samples, makes it `unsafe` but keeps its points: a near-miss may still score on Kaggle, so it earns a probe submit, not the bin.

**What the 400 champion builders show.** Counting the per-node op comments in the repo's builders (a 2026-07-30 snapshot):

| Statistic | Value |
|---|---|
| Sum of builder `KAGGLE` scores | 8238.47 (final LB 8243.89) |
| Tasks at score 25 | 10 |
| Champions with `MEMORY_BYTES = 0` | 211 / 400 |
| Champions that are exactly one `Einsum` node | 176 / 400 |
| Champions using any `Random*`, `Bernoulli` or `Multinomial` op | 157 / 400 |
| Most common ops (files containing) | `Einsum` 309, `Cast` 100, `Concat` 83, `RandomUniformLike` 79, `TfIdfVectorizer` 75 |

Source: my count over [`skills-offline/solutions_py/task*.py`](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/tree/main/skills-offline/solutions_py).

Over half the champions charge no memory, and **157 of 400 use random ops** (not all memorisers; random ops also synthesise constants). The team was still climbing: 100 champions are dated 07-15, the last day. No dollar or token totals are reported; the team made 6,900 submissions after the merge ([confirmed by Kaggle staff](https://www.kaggle.com/competitions/neurogolf-2026/discussion/712432)), 30 of them on the seed crack.

**Against the winner.** The gap is 70.14 points, about 0.175 per task: a geometric-mean network cost of about 81 against about 68 for Kaggle Agent. Both used numeric targets. They diverged on memory: Kaggle Agent made a shared cookbook the "central pillar" and selected prompts by tournament; 2nd ran pipelines "without much sharing" with fixed playbooks and did *not* feed past failures back. The one hard comparison favours the winner: on more than half the tasks 2nd memorised, 1st's generic solutions scored higher. Diversity found tricks; a shared, curated memory spread them to more tasks.

**Assessment:** Most of 2nd place is the same agent golf as everyone else: ChatGPT Pro solving, a local agent verifying and operating, a huge trick file, a zero-memory `Einsum` bias. Independent pipelines are cheap insurance against shared blind spots, and the attributions back it (the RNN trick, the seed crack and the evaluation stack came from three people). What carries the measurable gain beyond that is less glamorous. The "Kaggle verified" flag and seed-exact samples "largely reduced" the 5 to 10 tasks a day that passed locally and scored 0.0, and seeded random ops added +8.91 points on the five tasks with published numbers. That second gain is also the least transferable: it exploits a deterministic grader the host happened to allow, and its authors say it often lost to the winner's generic graphs. Steal three things for real work: evaluate each candidate in its own container, keep a "verified by the real grader" flag beside every local score, and make the agent's nudge name a target it cannot reach by pruning.

### 3rd: The Final Ensemble (8221.27)

**Who and what was published.** The team is Dieter (Christof Henkel), matheus (tomirol), Fritz Cremer, Diana (Dziyana Valenta) and Tony Li. matheus posted the [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup) on 2026-07-18. There is **no code repository, no prompt release and no builder scripts** (I searched the members' GitHub accounts and the web), so this works from the writeup, its [comment thread](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727356), and Fritz's and Tony's solo forum posts.

**The thesis.** "Most of our large gains came from changing the representation completely, not from removing a few ONNX nodes." The pipeline exists to make an agent attempt that rewrite, and never the same one twice.

#### Two engines on the same task

The team ran **Codex locally as the main optimiser** and **ChatGPT in the web UI** as a second lane on the same tasks. Both got the task's full history and the same local checks. The writeup says "we normally kept at least one Codex worker running, with one task owned by each worker"; the total is not given. After an improvement, the session stayed on that task "for up to three or four more rounds".

The balance changed over time (table below): the UI led until GPT 5.6 made local Codex the main engine, and when Codex quota ran out the team "jumped to the UI until the end." The often-quoted split, "in the last week around 70% of the improvements came from Codex and around 30% from the UI", covers **only the last week** and counts improvements, not points.

| Period | Main engine | Source |
| --- | --- | --- |
| Before GPT 5.6 | ChatGPT Pro in the UI; Codex "almost no benefit" | [matheus, comment](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727356) |
| After GPT 5.6 | Local Codex, UI as second lane | same |
| Last week | ~70% of improvements from Codex, ~30% from UI (by count) | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup) |
| When Codex quota ran out | UI only "until the end" | [matheus, comment](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727356) |

**Why it worked here.** Quota, not ideas, was scarce (UI "almost 'unlimited'", Codex "not so much"); one shared history let the team spend whichever budget was left.

#### The warm-start bundle

Each new Codex run started from a bundle: the task data, ARC-GEN generator, RE-ARC verifier and 2025 Code Golf solution; the incumbent ONNX, its builder, and a view of every tensor with its shape, dtype and cost; the exact cost to beat; past solutions and rejected branches; and similar solved tasks. The team's verdict: "This was the main reason Codex worked."

**Why it worked here.** Memory usually dominates cost, so an agent that sees "this fp32 intermediate costs 36,000 bytes" knows where to cut. 2nd place removed Code Golf programs because short code is not a small graph; 3rd used them as a *spec* and a consensus voter (below), not a template.

#### Forced rewrites before optimisation

Before shaving anything, the agent had to price three alternative designs:

1. a **direct implementation** of the rule;
2. a **small finite certificate**, a fixed set of checks that is enough to decide the output;
3. a design that **reads the input again only at the output**, so nothing large is carried in between.

Each attempt had to end with "a working prototype, a measured ONNX, a clear price calculation, or a concrete failing case." An agent that must end in a number or a counterexample produces ledger entries the next run can trust. The third design follows from the metric: the output tensor and multiply-accumulates (after May 6) are free, so recomputing at the end costs nothing while storing state costs bytes. 3rd made "recompute instead of store" mandatory.

#### Four history stores

| Store | Format | What it holds |
| --- | --- | --- |
| `context/history/taskNNN.jsonl` | JSONL | Promoted solutions with score, cost and techniques |
| `context/attempt_ledger/taskNNN.jsonl` | JSONL | Every branch with its validation results, exact stop reason, and next idea |
| `context/retry_state/taskNNN.json` | JSON | The short warm start: `do_not_repeat`, promising leads, current best, why the last run ended |
| `context/task_history/taskNNN/` | folder | A timeline, older builders, and a per-task `negative_knowledge.md` |

Source: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup).

The ledger is the complete record; the retry state is a prompt-sized digest. Per-task notes are table stakes across the top 13. What 3rd adds is the explicit `do_not_repeat` field and a stop reason on every branch, so "the agent never retries the same idea twice." The team published no points number for that.

#### The ChatGPT UI lane and its handover

The UI side used one stable ChatGPT **Project** holding the scorer rules, technique libraries and solution corpus, with a **fresh chat** per task. Codex generated the prompt and a task ZIP (the warm-start bundle plus evaluator and consensus set); a human attached both and sent a few follow-ups; the chat returned `candidate.onnx`, `candidate_builder.py`, its own attempt ledger and the next retry state; Codex rebuilt and rechecked the candidate locally, then promoted it or kept the incumbent. The UI ledger merged into local history either way, the step most teams skipped: "A failed UI run could still save a later Codex worker from repeating the same branch."

**Multi-turn, and why.** Kaggle Agent (1st) ran ChatGPT single-turn and Evolvion saw "very little improvement" from follow-ups. 3rd's reason is cost: the first 10 to 20 minutes of a fresh chat go to setup, continuing buys three to four more hours of work, and new chats hit a daily UI cap. The follow-up is a quota decision.

#### The evidence: task 349 rewrite and task 367 transfer

The writeup gives two result blocks, quoted verbatim:

```console
Task 349 is banked at 19.677 points, up from 16.516: +3.161 points.

- Cost: 4,839 -> 205 (-95.8%)
- Memory: 0 bytes | Parameters: 205
- Bundled: 267/267 | Fresh generation: 100/100 | Consensus: 2,000/2,000

The rewrite combines the ordered underflow ideas from 014/002, finite certificates from 251, terminal scalarization from 182, and transition-probe ordering from 191.
```

```console
Task 367 is solved through a task-349-style architectural transfer:

- Score: 16.459 → 19.553, a +3.094 improvement
- Cost: 5120 → 232 (-95.5%)
- Validation: 266/266 bundled; 1994/2000 consensus (99.7%)
```

| Task | Score before → after | Cost before → after | Bundled | Fresh | Consensus |
| --- | --- | --- | --- | --- | --- |
| 349 (rewrite) | 16.516 → 19.677 (+3.161) | 4,839 → 205 (−95.8%) | 267/267 | 100/100 | 2,000/2,000 |
| 367 (transfer from 349) | 16.459 → 19.553 (+3.094) | 5,120 → 232 (−95.5%) | 266/266 | not reported | 1,994/2,000 (99.7%) |

Source: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup).

![Task 349 and task 367 before and after on a log cost axis: a 24x and 22x cost cut, worth about +3.1 points each, because the score gain is exactly ln of the cost ratio](/imgs/blogs/kaggle-neurogolf-2026-solutions-26.webp)

**The arithmetic checks.** With score $= 25 - \ln(\text{cost})$, all four scores match their costs. The gain is the log of the cost ratio: $\ln(4839/205) = \ln 23.6 \approx 3.16$. A 24x cut on one task is worth about as much as a 1% cost cut on each of 300 tasks, in a single promotion.

**What carried the gain.** Task 349's new design has **zero bytes of memory**: all 205 cost units are parameters, the "re-read at the output" rewrite paying off, built from mechanisms found on five other tasks.

**The transfer.** Task 367 moved with one prompt: `search for similar tasks that we can apply the same technique`. The team claims "almost every time" a big improvement extended to at least one more task, but gives no count of transfers attempted or succeeded: a reported pattern, not a measured rate. And 367 shipped at 1,994/2,000 consensus, 6 examples where the network disagreed with all ten reference programs, with no fresh-draw result: a deliberate risk for +3.094 points, and the writeup does not say whether it held on the private set.

#### Validation: consensus plus fresh draws

![Two validation patterns: 3rd place keeps only generated rows all ten top Code Golf programs agree on, and grouped leaderboard probes narrow a bundle to its two broken tasks in 12 submissions](/imgs/blogs/kaggle-neurogolf-2026-solutions-18.webp)

Their most original idea is **consensus validation**: sample new ARC-GEN examples, run the **top-10 Code Golf 2025 programs** on them, and keep only the examples all ten reproduce. The result is a 2,000-example set per task that filters out corner-case generator draws.

**And then they did not trust it.** "Since the set was filtered by the same ten programs, it had its own bias and could still be overfit." So every candidate also ran on a **separate, unfiltered fresh ARC-GEN set** (100 draws on task 349), which "caught lookup solutions and narrow rules that agreed with consensus but failed on new generator draws." Their summary: "Even nearly perfect consensus was not enough to guarantee generalization." An agent asked to cut parameters will happily hard-code what it has seen, and a filtered set shares the filter's blind spots.

Before the merge, Tony [estimated](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704762) that a self-generated hidden private set "may reduce the overfitting risk by around 80%–90%" (an estimate, not a measurement), but called it "a double-edged sword".

**Comparison.** 5th used fresh generator samples; 9th and others bisected with leaderboard submissions, which give ground truth but are rationed. Consensus is unlimited but biased; the mature answer is both.

#### Before the merge: what each member brought

**Tony Li** wrote [ChatGPT Plus, 20 dollars a month, is all you need](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704942) on 2026-06-07: he reached **7,600 on ChatGPT Plus alone** in the web UI, then upgraded to Pro. He had stopped using Claude ("I stopped using Claude a year ago"), and no Claude Code appears in the team pipeline. On the plateau: "once someone reaches the 7,600-point level, it may take 10+ days just to gain another 100 points."

**Fritz Cremer** posted [Score by Bucket](https://www.kaggle.com/competitions/neurogolf-2026/discussion/708377) on 2026-06-15: per-task scores summed in buckets, total **7,580.24**, as a reference for teaming.

![Fritz Cremer's solo score per 10-task bucket on 2026-06-15: 40 buckets between 169.18 and 200.27, an average of 18.95 per task, with bucket 361 to 370 the clear weak spot](/imgs/blogs/kaggle-neurogolf-2026-solutions-27.webp)

| Weakest buckets | Sum | Strongest buckets | Sum |
| --- | --- | --- | --- |
| 361-370 | 169.18 | 311-320 | 200.27 |
| 281-290 | 179.58 | 291-300 | 199.96 |
| 201-210 | 179.60 | 301-310 | 198.64 |
| **All 40 buckets** | **7,580.24** | | |

Source: [Fritz Cremer, Score by Bucket](https://www.kaggle.com/competitions/neurogolf-2026/discussion/708377); the full 40-row table is in figure 27.

The thread also estimated what merging solo entries buys: Fritz "+50-70 is possible"; Yiheng "+~4" at bucket-10 resolution, "+~11" at bucket-5, "so probably + 20 - 50".

**How to read this.** Picking the best network per task is a free ensemble, but the estimates are tens of points. The final 8,221.27 is 641 points above Fritz's 7,580.24 a month earlier (20.55 per task against 18.95). Most of that gap must have come from the pipeline above, not from member picking, though the team does not split it. Task 367, the transfer example, falls in the weakest bucket, 361 to 370.

**Budget, as published.** Dollars, tokens, hours and submission counts are not published. Tony: "All my free time goes into Kaggle."

**Assessment:** The Final Ensemble's edge was not a better model or a bigger agent fleet; they ran "at least one" Codex worker and a human-driven UI lane on two quota pools. It was a pipeline that turned every run, failed or not, into reusable state, and that demanded whole-representation rewrites priced in numbers. The task 349 and 367 results show the payoff precisely: a 24x cost cut is +3.16 points in one promotion, and a single transfer prompt repeated it on a neighbour. That is the same lever 1st pulled with numeric targets, task notes, a shared cookbook and prompt tournaments; 3rd's distinctive additions were the forced three-way rewrite, the ledger import from failed UI runs, and the strongest offline validation in the top 10. Their honesty about that validation is the most transferable lesson: ten-solver consensus still overfit, and only unfiltered fresh draws caught the lookup tables. The weakness is evidence. There is no code, no transfer success rate, no point split between the pipeline and the member merge, and the 70/30 Codex share covers only one week and counts improvements, not points. Set against 7th's measurement that only about 29% of LLM-claimed gains were realised, I would treat 3rd's qualitative claims ("almost every time" a transfer worked) as plausible but unmeasured. For real work, take the ledger with a stop reason on every branch, the forced alternative designs, and a validation set that is not filtered by the same oracles you are trying to beat.

### 4th: M & H & M & N & M (8142.02)

mrmldjr, Maciej Sypetkowski, MaxChen303, hongan and Natalia Jaśkowska finished 4th of 2,963 teams (the field size is on [Natalia Jaśkowska's GitHub profile](https://github.com/natalia-jaskowska)). Sypetkowski posted the [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup) on 2026-07-17; his [decision-tree solution](https://github.com/maciej-sypetkowski/kaggle-arc-solution) took 8th in the 2020 Kaggle ARC challenge.

**What exists, honestly.** The writeup is the only primary source: no repo, idiom catalogue, blog or paper, and zero thread comments. It never names the LLM and gives no dates, score history, token count, cost or submission count. What it does give is exact: final bundle statistics, one verbatim idiom record with its vote tally, and two single-node case studies.

The system turns agent output into data: an asynchronous agentic loop, a task registry, a shared idiom system, and leaderboard verification plus runtime-aware assembly.

**The agentic loop.** Parallel loops each work one task. Every prompt carries a hand-written task description with a reference algorithm implementation, the current best ONNX with its cost profile, a scorer reference, and the current idiom system. Its tools: evaluate a model; vote on or add an idiom. Hints depend on the bottleneck: rethink from scratch after a plateau, repair a model that failed local or leaderboard validation, or cut runtime when evaluation is too slow. The writeup calls this "only a representative version". Switching the hint on the measured bottleneck is a cheap version of 1st place's forced rewrites (section 3), but weaker than 1st's numeric targets ("at least 1.5 points"), because "rethink" does not say how far to go.

**The task registry.** Every model version is stored by hash with its local score, evaluation time and leaderboard status (unknown, correct or broken). It rejects known hazards on entry, such as "convolution bias vectors shorter than the output-channel count, which could cause nondeterministic reads on the grader." A failed attempt becomes a database row, and idiom votes point at registry entries by `model_md5`, so every claim about a trick traces to the exact graph that tested it.

**The idiom system.** Agents add idioms (reusable graph tricks), then vote and comment on them per task; misleading idioms get disabled. Each prompt sees only an agent-maintained *summary* of an idiom plus the comment for its own task, which keeps context small however many tasks have voted. The writeup quotes one record, abridged here (Kaggle writeup; no licence stated, excerpt quoted for commentary):

```yaml
title: ULP-collision finite-difference selector
description: Inside a terminal fp32 Einsum, use adjacent-magnitude taps [c_hi, -c_lo] and a coordinate code Q chosen so fl(c_hi*Q[r]*Q[h]) and fl(c_lo*Q[r]*Q[h]) are identical for mismatched classes but differ by a positive ULP for matched classes. ...
summary: 'Exploit fp32 rounding collisions: ... typically 2 taps for binary gates, 3–4 for richer relations, with 10-value color or 30-value coordinate Q vectors ... Evidence is strongly positive: 89 measured +2 confirmations versus 8 measured failures, 4 neutral probes, and 4 partial/+1 results; ...'
votes:
  1:
    comment: A searched pair of scalar color codes, multiplied in gate/copy/output role order and contracted against the cube of the shared adjacent-float tap, implements all four valid Boolean color cases.
    model_md5: 057cd542b172612c9de268f35a18f5bf
    vote: 2
    certainty: 1.0
  # ... 106 more task votes/comments
```

The `description` is precise enough to rebuild: two taps of nearly equal magnitude and opposite sign inside the *final* `Einsum`, multiplied by a code vector `Q` indexed by colour (10 values) or coordinate (30 values). The `summary`, the only part other prompts see, rolls all votes into one verdict. Under `votes`, keyed by task, `vote: 2` is a full confirmation and `+1` a partial result, each tied to a `model_md5` and a `certainty`; "106 more" puts the total at about 108.

**How the ULP gate works.** Multiply two nearly equal taps by the same code value and subtract: usually the products round to different floats and the difference is a tiny positive number, but for some codes both round to the *same* float and the difference is exactly 0. The grader thresholds at `output > 0`, so "exactly 0" against "one ULP above 0" is a free Boolean gate. The team searches the codes `Q` so collisions land exactly on the class pairs to switch off. A toy version, my own and not the team's code:

```python
# Illustrative toy, not the 4th-place team's code: two fp32 taps one ULP
# apart, multiplied by a code value x. Where fl(c_hi*x) == fl(c_lo*x) the
# finite difference is exactly 0 (gate closed); elsewhere it is one ULP > 0.
import numpy as np

c_lo = np.float32(1.75)
c_hi = np.nextafter(c_lo, np.float32(2))          # the next fp32 above 1.75
for x in np.float32([1.0, 1.1, 1.2, 1.3, 1.5]):
    d = np.float32(c_hi * x) - np.float32(c_lo * x)
    print(f"x={x:.1f}  c_hi*x={c_hi*x:.9g}  c_lo*x={c_lo*x:.9g}  diff={d:.3g}  gate={'open' if d > 0 else 'closed'}")
```

```console
x=1.0  c_hi*x=1.75000012  c_lo*x=1.75  diff=1.19e-07  gate=open
x=1.1  c_hi*x=1.92500019  c_lo*x=1.92500007  diff=1.19e-07  gate=open
x=1.2  c_hi*x=2.10000014  c_lo*x=2.10000014  diff=0  gate=closed
x=1.3  c_hi*x=2.2750001  c_lo*x=2.27499986  diff=2.38e-07  gate=open
x=1.5  c_hi*x=2.62500024  c_lo*x=2.625  diff=2.38e-07  gate=open
```

At x = 1.2 the products cross into the next binade, where fp32 spacing doubles, and both round to 2.10000014: the gate closes. At x = 1.3 they straddle a rounding boundary and stay apart. Nothing about 1.2 versus 1.3 is meaningful, which is why the codes are *searched* by an agent with an evaluator.

![The ULP gate on a number line: with taps one fp32 step apart, code 1.2 makes both products round to the same float (difference 0, gate closed) while code 1.3 leaves them one step apart (gate open); the idiom's vote tally is 89 confirmations, 8 failures, 4 neutral, 4 partial](/imgs/blogs/kaggle-neurogolf-2026-solutions-28.webp)

**Why it worked here.** The output is free, so a gate costs nothing. Multiply-accumulates are free, so a large `Einsum` doing the subtraction implicitly costs only its parameters. And a whole relation (same colour, same row, matching cell) collapses into two to four scalars plus a code vector, where a comparison network would need intermediates costing thousands of bytes.

**The evidence.** No ablation was published; the vote tally is the closest thing:

| Outcome on a task (idiom votes) | Count | Share of the 105 graded |
|---|---:|---:|
| Measured +2 confirmation | 89 | 84.8% |
| Measured failure | 8 | 7.6% |
| Neutral probe | 4 | 3.8% |
| Partial / +1 result | 4 | 3.8% |

Source: the idiom record in the [4th-place writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup).

A "+2 confirmation" means a valid, cheaper model on that task, not how many points it added, so this measures *applicability*, not gain. The summary attributes the 8 failures to "contraction-order fragility or tasks whose relation is not representable by a shared Q collision code". In the writeup's words: "Algebraically equivalent reorderings can round differently and break the cancellation, so contraction order is part of the program." If ONNX Runtime reassociates or pre-sums the contraction, "the ULP barrier" is destroyed.

**Leaderboard verification.** Local passes did not guarantee hidden passes, but "broken models scored exactly zero on the leaderboard, allowing adaptive bisection to isolate them." They submitted groups of untested models on top of a known-good bundle, read the score delta, and split any group that lost points until the broken task was isolated, as in 3rd place's grouped probes; each status is written back to the registry.

**Runtime-aware assembly.** "Selecting every task's highest-scoring model could produce a submission that was too slow to finish", because some Einsums "take hours to run all examples on a single CPU". The final bundle is a knapsack: one registry model per task, maximising total score under a budget on summed local evaluation time. Since the registry stores eval time, assembly is a query. 9th's scheduler and 7th's 39 s to 0.07 s `Einsum` reorder hit the same wall.

![The 4th-place bundle as 400 squares: 193 tasks are a single Einsum, 31 more a single other node, 176 multi-node; 9 tasks reach the perfect 25](/imgs/blogs/kaggle-neurogolf-2026-solutions-10.webp)

**What it bought.**

| Final bundle statistic | Value |
|---|---:|
| Local score | 8,142.02 (mean 20.355 per task, geometric-mean cost about 104) |
| Tasks at the perfect 25 | 9 (053, 067, 087, 129, 135, 140, 179, 241, 326) |
| One-node models | 224, of which 193 are a single `Einsum` |
| Models containing at least one `Einsum` | 349 of 400 |
| Total nodes | 5,747 |
| Largest model | task 023, 491 nodes, score 18.151 (cost about 943) |

Source: [4th-place writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup). The mean and geometric-mean cost are my arithmetic.

**Task 267 (cost 2, score 24.307).** One `Einsum` (`p` batch, `h,w` spatial, `k` the contracted input colour, `e` the output colour). Extra input operands with independent spatial indices sum to global colour counts, so routing depends on the pair (count of `k`, count of `e`) with no intermediate tensor. The only parameter tensor `T` holds two fp32 values stored as bits `0xC5BCCB9A` and `0x45BCCF43` (about -6041.450 and +6041.908), reused on axes `q` and `r` as the finite-difference selector; rounding cancels the unwanted colour routes. Cost is 2 parameters plus 0 memory, so the score is ${25 - \ln 2 = 24.307}$.

**Task 053 (cost 0, score 25).** One `LpPool` with p = 2, kernel height 2 and width 1, dilation 3, negative padding and row stride -2, reading input rows 2, 0 and 1 into output rows 0, 1 and 2. Input row 2 is always empty, so the node is a one-row downward shift; with p = 2 on a one-hot grid, the root of the sum of squares of one 1 and one 0 is 1, so values pass through unchanged. No initialisers, output written directly: cost 0. An operator used purely as addressing.

**Assessment:** The verified, searchable record is the durable contribution, more than any single trick. Tying every idiom vote and leaderboard status to a model hash turns hundreds of agent sessions into a queryable database. It is the best-engineered answer to "local clean is not hidden clean" outside 3rd place's consensus validation, which attacked it *before* submission. The idiom system is 1st place's cookbook made measurable; the summary-plus-own-comment rule is a context-budget idea that transfers to any multi-agent system. The ULP gate carries some of the very cheapest tasks (267 at cost 2), but it is fragile by construction: it depends on exact bit patterns, operand order and a runtime that does not reassociate, and robga reported that tricks of this family can fail on ARM. Pin the runtime. With no ablation or score history, how much of 8142.02 each part carries cannot be said, nor can 7th's finding that only about 29% of LLM-claimed gains were realised be checked here. The 79-point gap to 3rd is consistent with what the top 3 had and 4th did not show: explicit numeric targets and several deliberately different pipelines.

### 5th: claudex (8118.97)

Bình (binhdth), Bửu Phạm Quốc (buphmquc), Phạm Ngọc Thiên Ân (pntan17, who wrote the [writeup](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726691)), Hai (Tom) Nguyen Thien and Otter split into two sub-teams, and the split is the idea. The writeup's URL slug says "6th-place" but its title says "5th Place".

The team repo, [PNTAN17/neurogolf](https://github.com/PNTAN17/neurogolf), holds the whole working tree: all 400 final builders (`optimize_final/build_task001..400.py`), a 400-row score ledger, the exact Codex prompt, three Codex skills, a score-band operator library and a per-task dossier. It has no root licence file (only the vendored `ARC-GEN/` carries Google's Apache-2.0), so excerpts below are short and quoted for commentary.

The writeup's framing fits the metric: "MACs are free, while stored tensors, initializers, and charged intermediate memory are expensive. Most of our work was therefore representation search."

![claudex's two sub-teams each own 200 tasks and swap halves every one to two days, so every task gets a second team's fresh eyes](/imgs/blogs/kaggle-neurogolf-2026-solutions-11.webp)

**The range swap.** The 400 tasks were split into two blocks of 200, one per sub-team, with "slightly different strategies". "After one or two days, the teams swapped task ranges." The other group attacks each incumbent with different operators, dtypes and opsets: "a task that looked exhausted to one team was often improved by the other team." Asked by cdeotte whether it kept paying, pntan17 replied that it "was still working even until the very last minutes of the competition, we managed to gain more than 10 points."

Why it works: +1 point needs a ${2.72}\times$ cost cut, which comes from switching representation, and a team that has found its own best representation is the worst-placed searcher for the next one. Ten points (about 0.12% of the total) is the swap's only quantified number. It costs no compute, only handover discipline: 1st place bought diversity with prompt tournaments, claudex with people.

**Two streams per sub-team.** Inside each sub-team, a Codex stream and a web ChatGPT stream ran in parallel. The Codex [prompt](https://github.com/PNTAN17/neurogolf/blob/main/prompt.txt) names `optimize_v1` as "my current best builders (full template)" and `optimize_v2` as "teammate's solutions (bare make_onnx())", which usually differ in "ops, dtype (uint8/float16), opset (12-14), ir_version (8)". Excerpt quoted for commentary; the repo has no licence file ([prompt.txt](https://github.com/PNTAN17/neurogolf/blob/main/prompt.txt), lines 84 to 92):

```markdown
4. BASELINE-TO-BEAT conflict (the number you must improve on)
   -> Build and OFFICIALLY re-score BOTH optimize_v1/build_task<NNN>.py and
      optimize_v2/task<NNN>.py on the full public set.
      baseline_to_beat = max(
          score(re-scored valid optimize_v1),
          score(re-scored valid optimize_v2),
          score.csv.baseline_score )
```

Both members' "best" files are rebuilt and officially re-scored, so a stale or broken builder cannot set the bar. The `max` means the ledger (`score.csv`) only ratchets upward and a candidate must beat the better of the two people. This merge step makes the swap safe.

The ChatGPT stream left one dossier per task (`info_task/info_taskNNN.txt`, about 876 lines each, e.g. [info_task001.txt](https://github.com/PNTAN17/neurogolf/blob/main/info_task/info_task001.txt)) with train pairs, the ARC-GEN generator and "recorded HUMAN solution attempts", which the Codex prompt calls "frequently wrong/noise". Of the generator it says: "Treat it as a rule oracle, not a lookup."

**The Codex prompt and its target.** One CONFIG block parameterises every run; only the task number changes. It chains three skills: `$onnx-score-optimization` and `$neurogolf-task-requirements` always, and `$neurogolf-breakthrough-optimizer` "if ordinary graph shrinking stalls or the model is representation-bound". They live in [`.agents/skills/`](https://github.com/PNTAN17/neurogolf/tree/main/.agents/skills) with helper scripts. ONNX Runtime is pinned at 1.24.4 "[MUST HAVE]".

The target needs a correction. The writeup describes a **`target_base` of +0.1 to +0.5** relative to the current score; the repo prompt instead carries an absolute `TARGET_SCORE: >= 21.0`, with the fallback "If TARGET_SCORE is not realistic, produce the best validated, LB-safe improvement." Neither source says which version was used when. The skill's score-math crib explains why targets are phrased in points ([SKILL.md](https://github.com/PNTAN17/neurogolf/blob/main/.agents/skills/onnx-score-optimization/SKILL.md)):

| Score gain wanted | Cost reduction needed | Their note |
|---|---|---|
| +0.5 | about ${1.65}\times$ | |
| +1.0 | about ${2.72}\times$ | |
| +2.0 | about ${7.39}\times$ | |
| average 19.25 | | "about 7700 total points" |
| average 20.0 | | "8000" |

Source: [onnx-score-optimization/SKILL.md](https://github.com/PNTAN17/neurogolf/blob/main/.agents/skills/onnx-score-optimization/SKILL.md). The arithmetic is exact ($e^{0.5}$, $e^{1}$, $e^{2}$). Its job is to stop an agent celebrating a 10% cost trim, which is +0.1 points: "A solution around 7300 needs breakthrough-scale reductions, not minor cleanup." claudex's ledger averages 20.30 per task, a typical cost near 110. Like 1st place's numeric targets, it tells the agent the size of the step, not just the direction.

**Attempt logs as agent memory.** "Many of the high-level insights came from us, while Codex handled the implementation and explored the search space." Humans gave operator-family hints when the prompt was "too general for Codex", and kept "attempt logs, which prevent Codex from repeatedly trying operators that have already failed." Excerpt quoted for commentary; the repo has no licence file ([prompt.txt](https://github.com/PNTAN17/neurogolf/blob/main/prompt.txt), lines 107 to 137, middle elided):

```markdown
- One Markdown file per task: `attempt_log/task<NNN>.md`.
- Before optimizing TASK, read its attempt log if it exists.
...
## A01 - <short idea> - YYYY-MM-DD HH:MM
Source: <v1/v2/fresh/pattern> -> <candidate path>
Change: <1-2 lines describing the representation or graph change>
Result: valid=<yes/no> public=<train>/<test>/<arc-gen> fresh=<n/1000 or skip> score=<score> cost=<cost> delta=<delta>
Decision: <promote|keep|reject|revisit> because <short reason>
Next: <one concrete next step, or none>
```

Reading the log is a precondition of every run. Entries are five or six lines, small enough to read every time. `Source` records the lineage, which is how a swapped-in team sees what the other tried, and `Decision: reject` entries exist "so the next agent does not repeat them". Public grids and hashes are banned from it, so it cannot become a lookup table. With 3rd place's attempt ledger and 1st place's task notes, three of the top five converged on per-task negative memory.

**The score-band operator library.** [`patterns.md`](https://github.com/PNTAN17/neurogolf/blob/main/patterns.md) groups operator idioms by score band (18 to 19 up to 23 to 24, plus exact 25), each listing recurring ARC families, ONNX idioms, cost-saving rules and exemplars. Part of the exact-25 band, verbatim:

| Task | Score | Cost | Pattern |
|---|---|---|---|
| `task179` | 25.000000 | 0 | Fixed `3x3` main-diagonal reflection by terminal `Transpose`. |
| `task087` | 25.000000 | 0 | Fixed `3x3` rotate-180 by `LpPool` negative strides/pads. |
| `task326` | 25.000000 | 0 | Top-left `2x2` extraction by attribute-only `MaxPool`. |
| `task129` | 25.000000 | 1 | Exact mode-color fill by repeated-input underflow `Einsum`. |

And the bottom of the 18 to 19 band:

| Task | Score | Cost | Pattern |
|---|---|---|---|
| `task105` | 18.996113 | 405 | Sparse structure to compact renderer. |
| `task075` | 18.959745 | 420 | Template transfer and local motif stamping. |

Source: [patterns.md](https://github.com/PNTAN17/neurogolf/blob/main/patterns.md). The scores check against the metric (${25 - \ln 405 = 18.996}$). Exact-25 tasks are single attribute-only operators; the 18 to 19 band is described in terms of compact state. The writeup does not measure the library's effect.

**What the builders look like.** A grep over `optimize_final/` (my count, heuristic: a node built in a loop counts once) shows how far the Einsum habit went.

![Of claudex's 400 final builders, 336 use Einsum, 243 build exactly one node, and 213 are a single Einsum writing straight to the free output](/imgs/blogs/kaggle-neurogolf-2026-solutions-32.webp)

More than half of all tasks are one `Einsum` and nothing else: with one node, the only tensor is the free output, so cost is just the initializers.

Task 129 is the cleanest floating-point trick, at cost 1 (7th matched it). Excerpt quoted for commentary; the repo has no licence file ([build_task129.py](https://github.com/PNTAN17/neurogolf/blob/main/optimize_final/build_task129.py), lines 16 to 19 and 28 to 35, label setup elided):

```python
    K = 20
    # Calibrated so (2*a)^20 underflows to zero while (3*a)^20 remains positive.
    a = np.array([0.002548569824257297], dtype=np.float32)
    inits = [numpy_helper.from_array(a, name="a")]
...
    for p in pairs:
        inputs += ["input", "a"]
        terms += ["nc" + p, "z"]
    inputs += ["input"]
    terms += ["ndhw"]

    eq = ",".join(terms) + "->nchw"
    node = helper.make_node("Einsum", inputs, ["output"], equation=eq)
```

One scalar `a` is the whole budget: cost 1. Each term `nc<pq>` indexes the input with fresh height and width letters, so Einsum sums colour plane `c` into the count of colour `c`; pairing each with `a` and taking 20 copies gives $(a \cdot \text{count}_c)^{20}$. The last operand, `ndhw`, is 1 on every in-grid cell and 0 in the padding. So `output[c, h, w]` is $(a \cdot \text{count}_c)^{20}$ painted on the grid, positive only for colours whose count survives float32 underflow. That is 41 operands in one node, near Einsum's 52-letter limit, and exactly the kind of graph 10th place's harvester refuses to load because it hangs local ONNX Runtime.

![Task 129's underflow selector: (count times a) to the 20th power for counts 1 to 9 on a log scale; counts 1 and 2 fall below float32's smallest subnormal and become exactly 0, counts 3 and up stay positive](/imgs/blogs/kaggle-neurogolf-2026-solutions-31.webp)

With $a = 0.0025486$, a count of 2 gives $(2a)^{20} \approx 1.4 \times 10^{-46}$, about a tenth of float32's smallest subnormal (${1.4 \times 10^{-45}}$), so it rounds to 0; a count of 3 gives ${4.7 \times 10^{-43}}$, a positive subnormal and a full "on" under `output > 0`. It relies on the runtime honouring subnormals (robga found such tricks can fail on ARM) and on summation order inside a 41-operand contraction.

Task 067 is cost 0: `equation="nchw,ndwk->nchw"` with `input` as both operands ([build_task067.py](https://github.com/PNTAN17/neurogolf/blob/main/optimize_final/build_task067.py)). The second operand's sum says "is row `w` occupied", and multiplying crops a repeated tile to its square extent; counts instead of ones pass `> 0`.

**The validation gate.** The prompt lists every gate before promotion ([prompt.txt](https://github.com/PNTAN17/neurogolf/blob/main/prompt.txt), lines 192 to 217):

| Gate | Rule as written |
|---|---|
| Structure | `onnx.checker` full check, strict shape inference with concrete positive dims on every tensor |
| Banned | Loop, Scan, NonZero, Unique, Script, Function, Compress, Sequence ops; nested graphs; non-default domains; name collisions |
| Public correctness | exact `(output > 0.0)` one-hot match on every train, test and ARC-GEN example that fits 30 by 30 (not argmax) |
| Fresh data | 1,000 new ARC-GEN samples with seed = task number, zero failures |
| Size | file at most 1.44 MiB |

Promotion is monotone: only if valid, LB-safe and better than `baseline_to_beat` (or equal with better runtime, per the writeup), and `optimize_v1` stays unchanged "if the candidate caused a Kaggle processing error or a singleton 0.00". The 1,000-sample zero-tolerance check is the strictest fresh gate in the top 10 (10th used 30 samples at a 90% bar), run by the agent from the prompt, not a standalone script.

A second correction: this gate does not check conv bias length. georgymamarin noted in the comments that a Conv bias shorter than `out_channels` "passes onnx.checker, strict shape inference and an ORT 1.24.4 run, then silently reads past the buffer, so the same file can score differently run to run." pntan17 confirmed the symptom and "forgot to include it into our write-up", which was then edited to add a `W.shape[0]` bias check. Neither the repo prompt nor the skills include it.

**When the leaderboard disagrees.** A leaderboard 0.0, timeout or format failure went back into the next prompt: "the next prompt had to change operator family or add a task-specific warning. For risky tasks, we used singleton submissions." [requirement.md](https://github.com/PNTAN17/neurogolf/blob/main/requirement.md) catalogues processing errors on tasks 018, 022, 046, 076, 079, 089 and 178, 50-task diagnostic zips, and the rule "If LB score is lower than local estimate by approximately one task score, a hidden/private failure likely caused that task to score zero."

**Budgets and history.** [`score.csv`](https://github.com/PNTAN17/neurogolf/blob/main/score.csv) sums to 8119.50, 0.53 above the final 8118.97. Not published: model versions, tokens, dollars, hours, submission counts, score history, or any ablation.

**Assessment:** claudex's gain comes from process, not from a signature trick, and the repo shows the process is real: a monotone ledger, a two-source re-score before every attempt, per-task negative memory, a numeric target, and the strictest fresh gate in the top 10. The range swap is the one idea no other top team used, it cost nothing, and its only measurement (10+ points at the end) says it had not run out; how much of the total it carries is unknown. Tactically it was the shared toolbox pushed hard (213 single-Einsum tasks), plus floating point used as logic in task 129, with the portability risk that implies. What transfers to real work: re-score incumbents instead of trusting labels, keep a per-task "already failed" log the agent must read first, and rotate ownership when a search plateaus. Which of these mattered is unmeasured, so the honest ranking is a guess: ledger discipline and the fresh gate kept them from losing points, and human operator hints plus the swap found the new ones.

### 6th: Slow and Steady (8067.63)

David Austin, M Sato, yash bhaskar, Paritosh Kumar Tripathi and cg reached about 7200 with Codex, Claude Code and Gemini, then made **ChatGPT Web** the workhorse and M Sato's rulebook (68 rules by the end) the backbone. Paritosh posted the [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady) on 2026-07-16. Its URL slug says "7th-place", a leftover of the post-deadline removals; this post uses the API rank, 6th.

**What exists.** Neither the prompt file `NEUROGOLF_PROMPT.md` nor the rules file `onnx_golfing_expert_hints.md` is published, and there is no repo. Public: the writeup (quoting the prompt's seven-file guide and rule R36), a 14-comment thread, yash bhaskar's [pre-merge forum post](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704982), and yash's three April notebooks.

**Evolution.** The documented milestones:

| Phase | What changed | Score |
|---|---|---|
| April (yash, solo) | Public rule-based solver, hand-built ONNX builders | not stated |
| Early LLM phase | Codex, Claude Code and Gemini; "most of the gains came through GPT 5.5" | about 7200 |
| 2026-06-08, before merging | yash's team, [topic 704982](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704982) | LB 7377.02, local 7392.87 |
| Merge with Sato and Chaitanya | Sato's rules file "became the backbone" | not stated |
| Final workflow | ChatGPT Web core, later ported to Codex after David Austin joined | "8000+", final 8067.63 |

Sources: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady) and topic 704982.

On 2026-06-08 yash also published local scores per 50-task block, with "an unresolved ~15 point local-to-public gap":

| Tasks | Local score | Mean per task |
|---|---:|---:|
| 001-050 | 917.16 | 18.34 |
| 051-100 | 913.26 | 18.27 |
| 101-150 | 931.26 | 18.63 |
| 151-200 | 915.78 | 18.32 |
| 201-250 | 927.16 | 18.54 |
| 251-300 | 930.98 | 18.62 |
| 301-350 | 943.66 | 18.87 |
| 351-400 | 913.61 | 18.27 |

Source: [topic 704982](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704982) (per-task means are my arithmetic; blocks sum to 7392.87). The spread is flat, 0.6 points per task, so no block was a weak spot; the remaining 675 points to 8067.63 (about 1.7 per task) had to come from everywhere. The 15-point gap means a few tasks failed on hidden examples, the failure 4th bisected with leaderboard probes and 3rd prevented with consensus validation.

**The per-chat loop.** Every chat got two uploads, `NEUROGOLF_PROMPT.md` and a `taskXXX.zip`, sent to GPT 5.5 High on ChatGPT Web (later 5.6 Sol High). It returned builder, ONNX, validation output and SHA checksums packed as `package.zip`, because "chatgpt used to delete the /mnt/data as soon as the turn finished". Claude's job was to "verify, validate, merge and submit". It all ran on the 20 USD ChatGPT plan; no token, hour or submission counts were disclosed.

![Slow and Steady's per-chat loop: the prompt file plus a seven-file task zip go to ChatGPT Web (GPT 5.5 High, memory off), which returns package.zip with builder, ONNX and checksums; Claude verifies, merges and submits, and new tricks flow back into the rules file inside the zip](/imgs/blogs/kaggle-neurogolf-2026-solutions-30.webp)

**The seven-file zip.** Three of the prompt's seven file-guide rows, verbatim except one em dash replaced by a colon:

| File | What it is | How to use it |
|---|---|---|
| **`taskXXX.py`** | The **generator** = ground-truth rule. | **READ FIRST, line by line.** Derive the exact transformation and every *invariant* it enforces. Each invariant licenses a cheaper graph. |
| **`taskXXX.onnx`** | The **current baseline**: already valid, already golfed. | **This is the bar.** You must beat its `memory+params` with **zero correctness regressions**. Don't assume it's optimal: "at-floor" claims expire (R19). |
| **`onnx_golfing_expert_hints.md`** | Distilled transferable rules **R1–R57** from prior winning campaigns. | Your **primary toolkit**. Cite the rule numbers you apply. The "ULTIMATE FORMS" section (R36–R55) holds the biggest wins. |

The other four: `common.py`, the task JSON, the official scorer `neurogolf_utils.py`, and `onnx_operators_163.txt` (163 usable ops with opset caveats). Three choices are worth copying:

- **The generator is read first, as a licence.** Invariants such as "this path is always empty" permit a cheaper graph, as in 4th's task 053.
- **The baseline is the bar, with a rule against pessimism.** "'At-floor' claims expire (R19)", because agents declaring tasks optimal was the competition's most common failure (section 3).
- **Rule numbers must be cited**, showing which rules earn points.

A naming note: M Sato calls `NEUROGOLF_PROMPT.md` "the rulebook" and says the continuously updated knowledge base lives inside `taskXXX.zip`: "we ended up building 68 rules." So the prompt is fixed strategy and the hints file (R1–R57 in the writeup) is the growing trick store, "a skill.md file but for onnx golfing" in Paritosh's words.

**Rule R36, the one public rule.** Verbatim except three em dashes replaced by a colon, parentheses and a semicolon:

```markdown
### R36: Zero-intermediate networks: memory can be ZERO
The cost floor is NOT "one f32 entry tensor." If the entire function is expressible as ONE op (or a chain whose only outputs are `input`-derived frees) reading `input` (possibly MULTIPLE times) and writing `output` directly, there are no intermediate tensors and memory = 0; you pay params only. Proven: task110 = one 5-input Einsum `'nard,ab,nbjd,k,nkjc->nkrc'`(input, w[10,10], input, u[10], input) → cost 110 total (score 20.3!), down from 22871→7310→110. The Relu between the quadratic form and the render was eliminated by weight design (grading is (output>0), which absorbs sign structure). HUNT: any task whose output is a (multi)linear/polynomial functional of the input one-hot; Einsum supports arbitrarily many operands; input may appear repeatedly. Even partial wins count: every op you fuse into the final output-writing node deletes its intermediate tensor.
```

- **The claim:** memory can be zero if a single node reads `input` and writes `output`.
- **"Proven: task110":** in my reading, `input` appears three times as `[n, colour, row, col]`; the first two copies, joined through `w[10,10]` on column `d`, score how rows `r` and `j` agree colour by colour, and the third paints row `j`'s colours into row `r`, scaled by `u[10]`. Params 100 + 10 = 110, memory 0.
- **"The Relu ... was eliminated by weight design":** the grader only checks `output > 0`, so the clamp moves into the weights, the property 4th's ULP gate exploits.
- **"HUNT:":** where to apply it. Claim, proof, mechanism, target: that shape makes a rule reusable by a model that never saw the original task.

![Task 110 under the 6th-place rulebook: cost 22,871 to 7,310 to 110, and the score climbing from 14.96 to 20.30 as intermediates disappear](/imgs/blogs/kaggle-neurogolf-2026-solutions-12.webp)

In points: ${25 - \ln 22871 = 14.96}$, ${25 - \ln 7310 = 16.10}$, ${25 - \ln 110 = 20.30}$: +5.34 on one task, 4.20 of it from collapsing to a zero-memory `Einsum`.

**Multi-turn gains, and why memory was off.** Paritosh's comments describe the gain curve per chat:

| Point in a chat | Typical gain per task |
|---|---|
| First prompt | +0.01 to +0.10 |
| After the 2nd or 3rd follow-up | about +1 to +2 |
| Same, after the team reached about 7700 | about +0.5 |
| Final weeks | "barely had any improvement" |

Source: Paritosh's replies in the [writeup thread](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady). In the same thread Chris Deotte (1st) describes single-turn ChatGPT Pro that thinks "for 80 minutes, never fails" and gains +0.5 "like 33% of the time even when our score is already 8100+".

![Gain per task by point in a chat for Slow and Steady: +0.01 to +0.10 on the first prompt, +1 to +2 after two or three follow-ups, about +0.5 once the team passed 7700, near 0 in the final weeks; 1st place's single-turn Pro reached +0.5 on 33% of runs at 8100+](/imgs/blogs/kaggle-neurogolf-2026-solutions-29.webp)

The value is in the follow-ups, where the human pushes back, which makes the workflow human-bound: Paritosh "used to manually prompt chat gpt, repeated it for a week" before it was ported to Codex. The curve flattens as the score rises (at 7700 the easy factors of e were spent), while 1st's Pro runs still found +0.5 at 8100+, suggesting a long single think with a concrete target beats several short ones once easy wins are gone.

The memory finding is the writeup's cleanest causal claim. With ChatGPT memory on, the model "would simply refer its attempt from an older chat, and conclude improvement is not possible." With it off, thinking time per prompt rose from about 15 to about 45 minutes and results improved. A remembered failure becomes a reason to stop. Geremie Yeo of 2nd reports the same pessimism (task 350 stuck at "0m 330p" until a merge brought "0m 88p"). The general rule is in [agent memory taxonomy](/blog/machine-learning/ai-agent/agent-memory-taxonomy): store what was *tried*, not the verdict that it cannot be beaten.

**Validation and runtime.** Extra validation began at 1,000 ARC-GEN cases per task and was later left to ChatGPT, which used "anywhere from 50 to 50,000". For the slowest 20 tasks, a fresh session got the fast baseline and the slow improved model and was asked to speed up the latter.

**Where it started: the pre-LLM notebooks.** yash's April notebooks ([starter](https://www.kaggle.com/code/yash9439/neurogolf-2026-improved-starter-notebook), [cost optimisation](https://www.kaggle.com/code/yash9439/neurogolf-2026-cost-optimization), [ensembling](https://www.kaggle.com/code/yash9439/neurogolf-emsembling)) are public (Kaggle's default Apache 2.0). The solver loop, from [the cost-optimisation notebook](https://www.kaggle.com/code/yash9439/neurogolf-2026-cost-optimization) (cell 0):

```python
def solve_task(task_data, task_name="", time_budget=15.0):
    train_pairs = task_data.get("train", [])
    test_pairs = task_data.get("test", [])
    arc_gen = task_data.get("arc-gen", [])
    if not train_pairs: return make_identity_onnx()

    all_pairs = train_pairs + test_pairs + arc_gen
    info = analyze_transformation(train_pairs)
    best_model = None; best_cost = float('inf')
    t_start = time.time()

    def try_model(model, label=""):
        nonlocal best_model, best_cost
        if model is None: return False
        if check_model_correct(model, all_pairs):
            cost = estimate_model_cost(model)
            if cost < best_cost:
                best_cost = cost; best_model = model
            return True
        return False
```

The transformation is induced from `train_pairs` only, but `try_model` checks every candidate against train, test *and* ARC-GEN pairs, rejecting detectors that overfit, and keeps the cheapest correct model within 15 seconds. About 100 `detect_*` and `make_*` functions feed it: one hand-written builder per recognised pattern, so cost is whatever that builder produces. The LLM phase replaced this with per-task builders.

The same notebook has a fix labelled "EXACT SCORING (from public notebook: critical fix)":

```python
def exact_cost_via_utils(model):
    utils = _load_utils()
    if utils is None: return None
    fname = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            f.write(model.SerializeToString()); f.flush(); fname = f.name
        macs, mem, params = utils.score_network(fname)
        return int(macs + mem + params)
    except Exception:
        return None
```

It calls the official `score_network` instead of a home-made estimate. In April the cost still included MACs; after the May 6 reset they were free (section 2). The lesson: score with the grader's own code from day one.

**Regrets.** The team's: "we relied too much on ChatGPT Web and 5.5 High model"; Pro models on the web "consistently got 'Thinking Failed'"; and they wish they had copied 1st's H-ARC human-solution references and 3rd's all-400-task context.

**Assessment:** The rulebook carries this result. R36 alone is worth +5.34 on task 110 and applies to any task whose output is a polynomial of the one-hot input, and the R-number citation plus the claim, proof, mechanism, "HUNT:" format is the most reusable artifact any team published about a trick store. It is 1st's cookbook and 4th's idioms with better documentation and less measurement (no votes or applicability counts). The workflow is cheap (a 20 USD plan) but human-bound: gains came from manual follow-ups and flattened at about 7700, while 1st's single-turn Pro kept producing at 8100+. Turning memory off is a solid finding that transfers to any agent setup: remembered failure stops the search. No ablation separates rulebook, model and follow-up count, nothing measures how many claimed gains survived the leaderboard (7th's figure was about 29%), and the June 15-point gap shows validation weaker than 3rd's consensus proxy. The 74-point gap to 4th is about what you would expect from one model and one interface against teams running several independent pipelines.

### 7th: kluges clueless (8048.16)

Five people, two pipelines, one merged bank. fastlight2007 (on the leaderboard as mudesteven) and noobanot built a subscription-funded "factory" of LLM chats; NIkita Chervov, Ivan Gevorkov and alexeyshmelev ran a separate ChatGPT Pro plus Codex loop and joined late. HSE University's news item names Shmelev and Chervov as HSE genomics-lab researchers, Gevorkov as a 2025 HSE master's graduate, and the other two as "two students from the United States" ([HSE news, English](https://www.hse.ru/en/news/edu/1189861913.html); [Russian original](https://www.hse.ru/news/1188897148.html)).

The [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft) is titled "7th place writeup" though its URL reads `8th-place-writeup-draft`. An edit on 10 August 2026 added a second part covering the other three members, so summaries saying it "covers two members' pipeline" are out of date. The factory's final banked bundle is **8048.80 at version v202, across about 90 banked bundles**; the official score is 8048.16, and the writeup does not explain the 0.64-point gap.

#### Part 1: a 330-worker factory on flat-rate subscriptions

**The economics.** Everything follows from "no metered API calls". The fleet ran on 1 ChatGPT Pro plus 10 Plus accounts, about USD 300 a month, so the usual trade-off flips: "You do not prompt carefully to save money; you fire 330 chats and throw away the bad ones." Submissions are the scarce resource: "generation is free and certification is scarce". It is fragile because it rides on product-UI quota, not an API contract.

**Stage 1, the candidate factory.** The ChatGPT desktop app was driven over the Chrome DevTools Protocol. To isolate accounts they copied the app per account and binary-patched its native calls. **13 accounts were defined, about 11 enabled**, each with **30 background workers**, a ceiling of about **330 concurrent workers**. The prompt bans operators proven to score 0 on the hidden set (`Loop`, `Scan`, `NonZero`, `Unique`, `Compress`, `If`, Sequence ops, sparse initializers) and forbids fitting the shown examples. All six candidate sources, including a Codex CLI fallback fleet and search engines, funnel through **one CPU scorer**, so every cost number is leaderboard-exact.

**Stage 2, git as the blackboard.** Workers upload through ChatGPT's GitHub connector, allowed exactly two operations: `create_branch` and `create_file` at `taskNNN/vVERSION/attNNN/generate.py`. Restricting the surface "deleted an entire class of upload failure". A GitHub Action builds each branch with `python generate.py --out artifact.onnx --check` and commits the artifact to main, logging failures to `failed_builds.tsv`. Three details carried weight:

- **Read completion from main only.** Per-branch scanning once produced **532 HTTP 403s in two hours** against a 5,000 calls/hour budget shared by 11 accounts; disabling it cut calls about 40x for at most one cycle of lag.
- **`instructions/CURRENT.md`** is prepended to every prompt: "This is how you steer 330 workers in a single commit." Its first line, verbatim:

  > Do NOT submit a model whose main operator is a large multi-operand Einsum, more than ~15 comma-separated operands, unless you have actually RUN it to completion and confirmed correct output within a few seconds. [...] Your reported `Expected point gain` for such a model is NOT real.
- **Per-task version fast-track.** A task moves to v(X+1) as soon as vX is terminal, so a stuck task never holds the fleet; versions reached v204 while the bank sat at v202.

Volume: **about 24,371 launch rows, 19,038 build rows, 5,058 candidate branches and 14,771 commits**. If launches and builds map one to one, roughly 22% of launches never built (my arithmetic, not a team figure).

**Stage 3, the gate.** "Every gate below exists because skipping it cost us real points." Of its nine steps, two matter most: a static-cost gate tracing `Slice`, `Pad`, `Reshape`, `ConstantOfShape` and `TopK` shapes to the input, since a value-dependent shape makes local cost only a lower bound; and a runtime gate, because Kaggle times out the *whole bundle* at 30 minutes, dropping any swap earning under **0.05 points per added second**. The runtime gate's motivating case added **118 seconds for 0.036 points**, about 0.0003 points per second, some 165 times below threshold, and timed out an entire bundle.

**Probe economy.** A sparse probe is a bundle with only some tasks; absent tasks score 0 and scoring is deterministic per task, so:

```console
deficit = expected - actual = total points of included tasks that scored 0
```

The deficit *is* the overfit set. Probes are **additive**, so you bisect by probing one half and inferring the other by subtraction ("Never probe both halves"); they take **about 90 s** against **about 1,500 s** for a full bundle, but spend daily submissions. Why needed: a batch of **100 candidates scored zero wrong on the full local ARC-GEN** and a probe showed it had lost **about 20% of its projected points** to hidden overfits. "Local cleanliness is necessary and not sufficient. The only oracle is a submission."

![A toy sparse probe: a 6-candidate pool loses 38.20 points, and three different pairs (A+D, B+C, E+F) each sum to 38.20, so naive subset-sum cannot say which two overfit; dealing near-equal candidates onto opposite halves and probing one half gives deficits of 19.00 and 19.20 that each match exactly one candidate, D and A](/imgs/blogs/kaggle-neurogolf-2026-solutions-35.webp)

The team's decoding methods ([source: writeup, "Decoding which tasks overfit"](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft)):

| Method | Verdict | Note |
|---|---|---|
| Naive subset-sum | **failed** | Point values cluster at 18 to 20, so many subsets hit the same deficit. One ambiguous bank regressed **-74.79**. Rule now: enumerate *all* subsets within tolerance and require **exactly one**. |
| Alt-split bisection | **worked**, the default | Deal near-equal-point candidates onto *opposite* halves, so every deficit solves uniquely. |
| Region-residual consistency | **worked** on dense pools | Check which clean-set reconciles every region residual against genuine outside-pool tasks. Decoded a 128-task pool with deficit 453.62 at v189 for **+12.73**. |
| Local equivalence metric (random grids) | **failed as a positive signal** | Random grids are out of distribution; `0 of 0` is trustworthy, nonzero divergence proves nothing. |
| Overfit-history tie-break | **mixed** | A confirming probe overrides it; task289 had overfit history and came back clean. |

The failure is a property of the metric: every solved task is worth 18 to 20 points, so sums are non-unique. One inconsistency: the table credits the 128-task decode with +12.73 "at v189", while the gains table below lists +12.73 at **v100** and +10.19 at v189, unresolved in the writeup.

**Tricks that worked.**

**Single-Einsum collapse, 136 of 400 banked models.** When a cell's output colour is a multilinear function of the one-hot input's colour, position or self-relational structure, the transform collapses into one `Einsum` node plus tiny stored vectors: memory 0, cost 10 to 120. Part 2 independently calls Einsum "by far the most effective general-purpose optimization technique". At cost 10 to 120 a task scores about 20.2 to 22.7, so this is the bulk of the bank.

**`ConvTranspose` role-swap, task326, cost 30 to 4.** From the writeup's code ([writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft); no licence stated, quoted for commentary):

```python
S = np.array([[[[1.0, np.nan],
                [np.nan, 0.0]]]], dtype=np.float32)   # (1,1,2,2) -> 4 params

helper.make_node('ConvTranspose', ['S', 'input'], ['output'],
                 kernel_shape=[30, 30], strides=[2, 2],
                 dilations=[1, 1], pads=[0, 0, 2, 2])
```

`S` is the whole model: 4 parameters. It goes in the *data* slot and the grid `input` in the *weight* slot, so the input is a free 30x30 kernel. Each seed value stamps one copy of the input offset by the stride; the `1.0` copy is the input, the two `nan` copies poison every cell at row or column 2 and beyond, and `pads=[0,0,2,2]` trims to the mandatory `[1,10,30,30]`. The top-left 2x2 block survives; the rest reads empty because `nan > 0` is False. Cost 4 is worth ln(30/4), about 2.0 points.

![The ConvTranspose role-swap on task326 redrawn: a 2x2 seed of 1, nan, nan, 0 stamps four copies of the input grid offset by stride 2; the 1.0 copy keeps the top-left 2x2 block, the two nan copies blank every cell beyond it, so a 4-number model crops the grid at cost 4 instead of 30](/imgs/blogs/kaggle-neurogolf-2026-solutions-36.webp)

**Negative-pad convolution crops.** Kaggle runs an older onnx with ORT 1.24.4, whose shape inference does not enforce non-negative pads, so a negative pad acts as a free one-node crop, op-dependent ([source: writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft)):

| Op with neg-pad crop | Kaggle result | Verdict |
|---|---|---|
| `Conv` | scores (task118 = 12283) | **use** |
| `LpPool` / `ConvInteger` | LB 19.09 / 15.81 | **use** |
| `QLinearConv` | LB 15.83, needs a `Slice` after | works, prefer `Conv` |
| `MaxPool`, `AveragePool`, `Crop` | **hard-crash the grader, error the whole submission** | never bank |

The output must stay the standard `[1,10,30,30]`, or it passes locally and scores 0 hidden. The table's value is its bottom row.

**Float32 underflow as a free threshold.** Compute a statistic multilinearly, raise it to a high power, and let float32 underflow (below about 1.4e-45) zero the losers: a zero-parameter selector co-designed with the `> 0` decoder. task129 reached **cost 1**, the perfect 25.

**Einsum operand reorder.** ORT contracts N-ary Einsums left to right in file order, so reordering operands picks a cheaper path with identical cost and byte-identical output. task294 went from **39 s to 0.07 s**, task344 from **3.6 s to 0.23 s**, relieving the 30-minute bundle limit.

**What did not work.** The failure list doubles as an ablation of LLM claims.

![kluges clueless measured what an LLM's claim is worth: one round claimed +12.49 and delivered +6.49, about 29% of claimed gains were realised overall, and a clean local batch lost about 20% to hidden overfits](/imgs/blogs/kaggle-neurogolf-2026-solutions-13.webp)

| Evidence | Claimed or expected | Measured | Cause |
|---|---|---|---|
| One LLM round | +12.49 | +6.49 | huge multi-operand Einsums |
| All LLM-claimed gains | 100% | about 29% realised | flashiest claims worst |
| 100-candidate batch, clean on local ARC-GEN | 100% of projected | about 80% | hidden overfits |
| Safe-rewrite search engines | open-ended | plateau about +1.5 points | tight graphs have little dead structure |
| Large-pad "flaky" blanket drop | protect the bank | about 3 clean points abandoned | real cause: conv-family bias shorter than output-channel count |
| task209 reported cost | 346 | about 4,542 real | scorer returned `memory = None`, coerced to 0 |

Source for every row: the [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft), "What didn't work" and "Lessons".

Einsum blow-up tracks the **peak simultaneous index footprint**, not operand count, with peak RSS about **90 MB + 2.7 x footprint bytes**. The large-pad episode is the most instructive: the "flaky" reads were subset-sum mislocalisation, and a full-400 probe later scored 18 large-pad candidates with zero deficit. A bad decoder manufactured a false hypothesis that cost real points. The four search engines earned their keep by seeding stuck agents with structurally different starts through `candidate_library/`, because "a worker will shave the same structure forever when the cheaper form requires a *different* structure"; "Whether that handoff beats the direct fleet is still unresolved."

**Score history.** Largest banked gains ([source: writeup, "Numbers"](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft)):

| Version | Gain | What |
|---|---|---|
| v69 | **+83.99** | team merger |
| v99 | +43.20 | first pass with "sol 5.6 high" |
| v117 | +33.17 | second "5.6 sol" pass |
| v100 / v122 / v58 / v129 / v189 | +12.73 / +12.27 / +11.21 / +10.95 / +10.19 | mid-game aggregate-pool banks |

Single-task headliners: task135 cost 20 to 2 (+2.30), task097 910 to 143 (+1.85), task262 40 to 10 (+1.39). The merger (+83.99) beats the five mid-game banks combined (+57.35), and the two "sol 5.6 high" passes (read as GPT 5.6 Sol at high reasoning; the writeup gives only that shorthand) add +76.37: roughly a third of listed gains from pooling banks, another third from a new model tier.

#### Part 2: ChatGPT Pro, Codex, and task handoffs

Chervov and Gevorkov split the 400 tasks into **two disjoint sets of about 200**, worked each with **ChatGPT Pro plus Codex**, starting from the strongest public submission.

**The loop.** ChatGPT Pro inferred each task's rule, optimised the current ONNX and returned it with a report; Codex then iterated, re-validating **every five iterations, or immediately after a gain above about +0.3**. Each task kept **all versions, including failed ones**, because "invalid versions [...] often contained ideas that could later be reused".

Per-workflow results ([source: writeup, Part 2](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft)):

| Workflow stage | Reported effect |
|---|---|
| One ChatGPT Pro pass per task | about **+1.5 points** on average |
| Following Codex cycle, about 10 iterations | often about **+1 point** more; later cycles "rediscovered the same local variants" |
| `onnxsim` + `onnxoptimizer` cleanup | "very little effect" on golfed models |
| Claude as a third search direction | sometimes escaped converged GPT attempts; "GPT models were more effective overall" |
| Handing a stuck task to another teammate | "surprisingly useful" (no number given) |

The strongest line: "The important part was not necessarily the model itself, but the change in context." Long loops anchor on the current graph; a handoff forces a fresh look, the same diagnosis Part 1 reached with `candidate_library/` seeding.

**The autoresearch bot.** Alexey Shmelev's [autoresearch](https://github.com/alexeyshmelev/autoresearch) is the only code published (the factory repo is not public). It is a Telegram-controlled Codex CLI wrapper that runs a task as autonomous turns; the competition-era version is commit `e9afd4f` (9 June 2026).

The contract lives in the constitution template ([templates/constitution.md at e9afd4f](https://github.com/alexeyshmelev/autoresearch/blob/e9afd4f/templates/constitution.md); excerpt quoted for commentary; the repo has no licence file):

```markdown
<AUTORESEARCH_RESULT>
A concise but complete summary of what you did, important commands/results, files created or changed, submissions, benchmarks, and blockers.
</AUTORESEARCH_RESULT>

<NEXT_PROMPT>
The exact next-turn instruction you recommend. It must be self-contained and based on the current results.
</NEXT_PROMPT>

<STOP_REASON>
continue
</STOP_REASON>

Allowed STOP_REASON values: `continue`, `goal_done`, `blocked`, `needs_user`.
```

`NEXT_PROMPT` makes the model write its own next instruction, "self-contained" because the next turn rebuilds context from stored state, not a growing chat; `STOP_REASON` is the control signal.

The loop that consumes it ([autoresearch/worker.py at e9afd4f, lines 123 to 143](https://github.com/alexeyshmelev/autoresearch/blob/e9afd4f/autoresearch/worker.py#L123-L143); excerpt quoted for commentary; the repo has no licence file):

```python
            if result.stop_reason == "goal_done":
                task.status = TaskStatus.DONE.value
                self.storage.upsert_task(task, select=True)
                ...
                return
            if result.stop_reason in {"blocked", "needs_user"} or not result.ok:
                task.status = TaskStatus.PAUSED.value
                self.storage.upsert_task(task, select=True)
                ...
                return
            ...
            await asyncio.sleep(self.settings.loop_delay_seconds)

    async def _handle_result(self, task: TaskState, result: CodexRunResult) -> None:
        commit = self.storage.commit_workspace(task, f"checkpoint: codex turn {result.iteration}")
```

`blocked`, `needs_user` or a failed run pauses for Telegram input, so a stuck agent costs a notification rather than hours of quota. `_handle_result` commits the workspace after every turn as `checkpoint: codex turn N`, making every attempt restorable. The June version defaults to `gpt-5.5`. Not reported anywhere: total tokens, submissions, or hours.

**Comparison with the other top teams.** 1st place (Kaggle Agent) put its control *upstream* (numeric targets, a shared cookbook, prompt tournaments); 3rd place used [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) consensus as a correctness prior. kluges clueless put its control *downstream*: unlimited cheap generation, then a probe-gated bank. The 29% figure shows the trade: less reliable generators, absorbed by the gate.

**Assessment:** The factory is good engineering aimed at the right constraint. Its most transferable contributions are not ONNX tricks but evaluation discipline: one leaderboard-exact scorer for every source, a runtime exchange rate (0.05 points per second) that stops one greedy swap from zeroing a bundle, additive probes decoded only when the solution is unique, and an honest measured realisation rate of about 29% for LLM-claimed gains. The gains table says the merger (+83.99) and the two "sol 5.6 high" passes (+76.37) carried about three quarters of the gains listed in that table, so the factory's throughput mattered less than its gate's ability to bank big model-driven passes safely. Fragile parts: the subscription scraping and binary patching depend on product UI and terms that can change, and the negative-pad crop is a grader-version bug with zero transfer. The ConvTranspose role-swap and Einsum operand reorder are genuinely clever and cheap. Part 2's lesson, that changing the context (a teammate, a different model, a seeded structure) escapes local optima better than more iterations of the same loop, matches Part 1's own finding and is the idea most worth stealing for any long agent-driven optimisation run. What is missing is the factory code itself: the published repo is the Part 2 loop runner, so the gate, decoder and scrapers cannot be checked.

### 8th: Pavel & CroDoc (8038.62)

Two people who deliberately did *not* split tasks. Pavel Savchenkov and Andrija Miličević (CroDoc) each worked all 400 tasks with his own prompts and agents, then merged task by task: the higher verified score won, a tie went to the faster model ([writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-gold-pavel-and-crodoc)). Both published repos: CroDoc three snapshots ([CroDoc/neurogolf-2026](https://github.com/CroDoc/neurogolf-2026), Apache-2.0), Pavel his pipeline and a 400-task snapshot ([PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026), Apache-2.0).

**How the merge actually worked.** Pavel's prompt [`prompts/pull_andrija_solutions.txt`](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/prompts/pull_andrija_solutions.txt) keeps a CroDoc candidate only if it beats Pavel's DB best or ties within 1e-5, skips tasks at 25.0 and byte-identical models, verifies on Kaggle in batches, then submits to the local DB. CroDoc imported Pavel's sets as artifact batches (a task 076 note cites "`batch_12` has the Pavel `task076_gather_before_dcount_add` solution at 16.342349"). The final board draws its 400 models from:

| Source batch | Tasks taken | Batch local total |
|---|---:|---:|
| batch_01 | 340 | 8041.56 |
| batch_15 | 25 | 7935.06 |
| batch_11 | 22 | 7945.33 |
| batch_00 | 8 | 7785.47 |
| batch_12 (holds Pavel solutions) | 3 | 7870.73 |
| batch_02 | 2 | not listed |

Source: [`final/scores.csv`](https://github.com/CroDoc/neurogolf-2026/tree/main/snapshots/competition-end/final) and `docs/score_totals.md` in the competition-end snapshot.

batch_01 alone already totals 8041.56, the same as the merged board, so the 60 tasks from other batches added no score at the end (speed-won ties, or absorbed earlier; the repo does not say). The merge paid off earlier, as two independent searches feeding one board, not as a last-day jump.

![CroDoc's two-tier memory: a 200-line MEMORY.md every session loads, and a searchable archive behind it that is periodically de-duplicated](/imgs/blogs/kaggle-neurogolf-2026-solutions-14.webp)

#### CroDoc: agent sessions fed with history, memory and locks

**The session recipe.** Each agent session got the examples, the current ONNX and its builder, the task history, the scorer constraints and the shared notes. Several agents appear: Claude Code with `effortLevel: max`, GitHub Copilot instructions, and builders stamped `producer_name='codex_task067'`. Submissions, hours and dollars are not published. His early climb to 1st started from the top Code Golf 2025 Python solutions translated to ONNX (via a `PYTHON_TO_ONNX_TRANSLATION` prompt).

**Why the history matters.** Re-solving tasks from scratch failed: "most of them rediscovered the task rule, rebuilt an existing baseline, and repeated old failures", because "an ONNX file alone does not explain why it works or which tempting approaches have already failed." Major rewrites worked only when the session saw the current model and its notes, as at 1st and 3rd.

**Two-tier memory, as it really evolved.** The writeup describes `MEMORY.md`, a "roughly 200-line summary loaded into every session", plus `MEMORY_ARCHIVE.md` with everything, periodically merged, promoted and demoted. The snapshots show this was a stage, not a fixed design:

| Snapshot | Hot index | Long tail | Other indexes |
|---|---|---|---|
| 2026-05-24 | `docs/memory/MEMORY.md`, 199 lines | `MEMORY_ARCHIVE.md`, 1,426 lines; 1,551 `feedback_*.md` trick files | none |
| 2026-06-16 | `docs/tricks/score/indexes/MEMORY.md`, 165 lines | ARCHIVE 1,559 lines | EVIDENCE 1,801, INBOX 72 |
| competition end | no single MEMORY.md | 1,641 topic files | INBOX 2,334 lines, `BATCH_01_CANONICAL_TRICKS.md` 918 lines, separate `INFERENCE_TRICKS.md` |

Source: the three snapshot folders in [CroDoc/neurogolf-2026](https://github.com/CroDoc/neurogolf-2026).

The May hot index states its admission rule, "cited from `docs/PLAYBOOK.md` Score-20+ section, score crossings >= 19, or >= +0.5 single-step boost", and orders the agent to "Always try a Score-20+ pattern ... on every task BEFORE micro-optimising" ([MEMORY.md, 2026-05-24](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/2026-05-24/docs/memory/MEMORY.md)). The assessment: the cheapest technique in the writeup with the highest transfer value. A context-budgeted hot list with a measurable admission threshold is a curation policy, and it spared every session from re-reading 1,500 tricks. Its fragility shows too: the inbox reached 2,334 lines, so promotion was falling behind.

**What the memory actually contained.** Each hot-index entry carries a per-task before/after, the closest thing to an ablation this team published:

| Trick (hot-index name) | Task | Before | After | Delta |
|---|---|---:|---:|---:|
| Duplicate-input Einsum axis gate | 067 | 21.15 | 25.00 | +3.85 |
| Single Einsum to graph output, mem=0 | 007 | 16.76 | 20.16 | +3.40 |
| Row-marker Einsum | 312 | 16.35 | 22.00 | +5.65 |
| Fused multi-source Einsum | 293 | 18.19 | 19.75 | +1.56 |

Source: [MEMORY.md hot index, 2026-05-24](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/2026-05-24/docs/memory/MEMORY.md).

These wins were selected for size, so they say nothing about the average trick. They do show every big jump is the same move: delete the intermediates and let one `Einsum` write the free output. The fused multi-source entry carries the runtime warning that later hurt the team: "order small tensors first so max intermediate ≈180KB not 259GB".

The purest example is task 067 at a perfect 25.00 (cost 0), from [`batch_01/src/tasks/task067.py`](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/competition-end/batches/batch_01/src/tasks/task067.py):

```python
def build():
    inputs = [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])]
    outputs = [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])]
    initializers = []
    nodes = [helper.make_node('Einsum', ['input', 'input'], ['output'], name='output', equation='nchw,ndwq->nchw')]
    value_info = []
    graph = helper.make_graph(nodes, 'task067_einsum_rowmask', inputs, outputs, initializer=initializers, value_info=value_info)
    model = helper.make_model(graph, producer_name='codex_task067', opset_imports=[helper.make_opsetid('', 13)])
```

- No initializers, so parameters are 0; one `Einsum` writing straight to `output`, so charged memory is 0. Cost 0 means score 25.00.
- The input is H rows by 3H columns and the answer keeps columns `c < H`. The second operand, indexed `ndwq`, renames its row axis to `w` (the first operand's column axis), so output column `w` is multiplied by "how many coloured cells exist in row `w`", positive exactly when row `w` exists; columns beyond H are zeroed.
- `producer_name='codex_task067'` says a Codex session wrote this builder, even in Claude-heavy CroDoc's repo.

![Task 067 as a picture: a 3 by 9 input grid, the row-occupancy sums 9, 9, 9 for rows 0 to 2 and 0 for rows 3 to 8, used as a gate on columns 0 to 8, leaving only the left 3 by 3 block, all in one Einsum at cost 0 and score 25](/imgs/blogs/kaggle-neurogolf-2026-solutions-38.webp)

The trick leans on the scorer thresholding outputs at `> 0`, so magnitudes like 9 do not matter (failure mode, per the note: "Avoid when the duplicate-input reduction can be positive for positions that should be discarded"). It is "recompute instead of store" in extreme form.

Task 312 shows the sister pattern, "one paid basis, many roles": a 6-operand `Einsum` (`"p,p,p,Y,...YnQ,...pne->...pnQ"`) where one 10-float `sign` initializer is passed four times. Parameters 10, memory 0, score 25 minus ln 10, about 22.70 (up from 22.00 in May). One entry is `-1e-20` instead of `-1`, a deliberately tiny signed weight that biases ties for colour 5 without changing any other cell.

**Locks on the agents.** Agents may not edit `scripts/`, may not compute scores themselves ("Static/manual memory calculations ... are forbidden"), may probe Kaggle only one task at a time after reading its probe history, and may never submit the full 400-task zip. That last rule is enforced: a Claude Code `PreToolUse` hook ([`block-full-submit.py`](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/competition-end/.claude/hooks/block-full-submit.py)) flattens every string in any tool call and denies `kaggle competitions submit` or `scripts/submit_full.py`. Assessment: a few lines that remove a whole class of accidents (leaking the full score, burning submissions), the most portable idea in the repo for agents sharing a rate-limited resource.

#### Pavel: an autonomous Codex pipeline behind a submit-only database

**The database is the safety boundary.** Agents never wrote files into Pavel's local DB: "Agents communicated with it solely via submission API, so a chance of them ruining anything is minimised." The API takes the *generation script*, not a loose ONNX, rebuilds the model, and runs three gates. From [`code/local_db/operations.py`](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/code/local_db/operations.py#L161-L186):

```python
    if not stack:
        return True, "first accepted solution for task"

    best_cost, best_speed = _best_stack_cost_and_speed(stack)

    if local_cost < best_cost:
        return True, f"lower local_cost than DB best: {local_cost} < {best_cost}"
    if (
        local_cost == best_cost
        and train_test_examples_per_second >= 1.5 * best_speed
    ):
        return (
            True,
            "same best local_cost and at least 1.5x faster on train/test: "
            f"{train_test_examples_per_second:.6f} >= {1.5 * best_speed:.6f}",
        )
    return (
        False,
        "candidate is not lower cost than DB best and is not 1.5x faster at the best cost",
    )
```

- Strictly cheaper wins, whatever its speed.
- A tie is accepted only if it is at least 1.5x faster on train and test; the margin stops timing noise from churning the DB.
- The reason string goes back to the agent, so a rejected agent knows why.

This runs only after two correctness gates: every train/test example must pass, and the candidate must pass the fixed locally generated ARC-GEN examples (minus a per-task allowed-to-fail list) or at least every one the current best passes. Weaker evidence per task than 3rd's consensus validation, but fully automatic, which a two-month unattended run needs.

**The Codex CLI loop.** For roughly the first two months the pipeline ran with no human in the loop. Each task gets two fresh `codex exec` calls: a prep phase writing `prep/all_invariants.txt`, then an ONNX phase that reads `ideas_pool.jsonl`, the artifacts, recipes, hard rules and 185 per-op cards, and submits to the DB or queues a Kaggle probe. The invocation in [`codex_runner.py`](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/codex_runner.py#L145-L180) is `codex exec --json --dangerously-bypass-approvals-and-sandbox` with `-m gpt-5.6-sol` and `model_reasoning_effort=ultra` (earlier models undocumented). There is no session resume: the next run re-reads the task's ideas pool and artifacts. `runner.py` loops forever, skipping tasks at 25.0, under a supervisor with a 10 GiB RAM cap; three Codex accounts spread the load. Pavel recalls this was "enough for low gold at the time".

**The +1.0 target.** The writeup quotes the prompt as "Other people achieved [current]+1.0. Achieve it as well." That is Pavel's paraphrase. The shipped code, from [`runner.py`](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/runner.py#L149-L188), is softer:

```python
COMPETITIVE_TARGET_PROMPT = """
Achieved-public score reference: {target_score:.1f}.

Other participants have already achieved this score level on the public table for this task. Use it as evidence of real headroom, not as a hard promise. Preserve the closest eligible new candidate from this run under the DB, queue, and artifact rules above.
"""

def _competitive_target_score(current_score: float, current_cost: int) -> float:
    del current_cost
    return min(MAX_SCORE, current_score + COMPETITIVE_TARGET_SCORE_DELTA)
```

- The claimed public-table result does not exist: the target is the DB best plus 1.0, capped at 25.0.
- "Not a hard promise" and "preserve the closest eligible new candidate" turn the fiction into a search direction.

Why it worked, in Pavel's words: "This way it didn't spend time proving that improvements are impossible and was very persistent at cost optimization." +1.0 point means cutting cost by e, about 2.7x. Assessment: the same lever as 1st's numeric targets, except 1st's came from real numbers; Pavel's is invented, so on a truly optimal task it wastes a run. The cap and skip-at-25 rule limit that, and `web_response_antipatterns.txt` penalises the "Public-table dodge". It is a mild deception of the model, and teams should know that.

**ChatGPT Pro by hand.** After the Codex phase, Pavel ran 25 manual GPT 5.5 Pro sessions in a ChatGPT project holding the recipes and per-task logs, reaching about 7880 and 3rd place at the time. Each answer had to be one self-contained script exposing `build_model()` and was pasted into a task-local Codex session that validated it and submitted through the same DB API. 7th measured that only about 29% of LLM-claimed gains materialised; Pavel trusts nothing that has not passed the submit gates.

**The recipes appendix: why high-band models look the way they do.** Pavel's [`prompts/recipes.txt`](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/prompts/recipes.txt) ends with a census of 8,019 accepted DB entries at commit `00c04ac04f` (2026-07-01), the best quantitative description of a NeuroGolf model population in any writeup:

| Best model per task, band | Tasks | Median cost | Median charged memory | Median parameters | Median nodes | Zero-memory and one-node |
|---|---:|---:|---:|---:|---:|---:|
| `[19,20)` | 273 | 193 | 33 | 152 | 3 | 104 (38.1%) |
| `20+` | 200 | 70 | 0 | 60 | 1 | 159 (79.5%) |

| First crossing into band | Tasks | Median cost before, after | Median cost cut | Nodes | Charged memory | Parameters | Accepted steps |
|---|---:|---:|---:|---|---|---|---:|
| `19+` | 250 | 1,566, 321 | 5.76x | 17 to 4.5 | 1380 to 59 | 95.5 to 188 | 4 |
| `20+` | 145 | 1,664, 132 | 14.85x | 16 to 1 | 1445 to 0 | 90 to 116 | 7 |

Source: "Historical Evidence Appendix" in [`prompts/recipes.txt`](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/prompts/recipes.txt).

![Median first crossing into the 20+ band in Pavel's DB: charged memory falls from 1445 to 0 while parameters rise from 90 to 116, so total cost drops 14.85x from 1664 to 132, worth about 2.7 points](/imgs/blogs/kaggle-neurogolf-2026-solutions-39.webp)

A 5.76x median cost cut is worth ln 5.76, about 1.75 points; 14.85x is worth about 2.70. Almost all of it is memory: "Charged-memory removal supplied most of the saving in 230/250 first-19 and 135/145 first-20 transitions. Parameters often increased". Models got *bigger* in weights while getting cheaper. The ops most often deleted were Cast, Pad, Concat and Slice, pure plumbing. Terminal `Einsum` representatives had a median of 41 operand slots with only 4 unique inputs, repeated operands in 142 of 143: the task 312 pattern at scale. The appendix concludes: "The main lesson is not 'use `Einsum`.' High-band graphs usually move large work into a terminal renderer and keep only compact state before it." Low precision/quantization tags fall from 78 to 16 between the bands, a climbing technique the top band abandons.

#### What the models became

The writeup says 202 of 400 models are single-node and 273 end in `Einsum`. A count of the released ONNX files gives somewhat higher numbers (probably a slightly earlier set or a different counting rule); by either count, about half the models are one node and roughly 70% end in an `Einsum`.

| Model set | Local total | Single-node | Output written by Einsum | Next terminal ops |
|---|---:|---:|---:|---|
| CroDoc 2026-05-24 | 7564.39 | 139 | 169 | QLinearConv 71, ConvInteger 50, Conv 25 |
| CroDoc 2026-06-16 | 7793.96 | 181 | 229 | QLinearConv 65, ConvInteger 36 |
| Pavel `best_solutions_snapshot` | 8031.85 | 212 | 285 | QLinearConv 26, ConvInteger 25, ConvTranspose 21 |
| CroDoc `final_networks` (submitted) | 8038.62 (Kaggle) | 213 | 290 | ConvInteger 25, QLinearConv 23, ConvTranspose 21 |

Source: node counts from the ONNX files in both repos ([CroDoc](https://github.com/CroDoc/neurogolf-2026), [Pavel](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026)); totals from each set's `scores.csv`.

![CroDoc's local total rising from 7564.39 on May 24 to 7793.96 on June 16 to 8038.62 submitted, while single-node models rise from 139 to 181 to 213 and Einsum-terminal models from 169 to 229 to 290](/imgs/blogs/kaggle-neurogolf-2026-solutions-37.webp)

From May 24 to the end, quantized conv terminals (QLinearConv plus ConvInteger) fell from 121 to 48: the last 477 local points came largely from collapsing quantized graphs into terminal Einsums, "less like neural networks and more like tiny algebraic programs written in ONNX". The two members converged independently on the same shape, a sign the structure comes from the metric, not one person's prompts.

#### The runtime miss

"I also underestimated inference speed because it did not directly affect the score." The best local set (8041.20 in the writeup; `final/scores.csv` records 8041.56) missed Kaggle's time limit, so they submitted `final_networks` at 8038.62, about 3 points lost with 7th under 10 points away. Both repos ended with speed guides (Pavel's `speedup.txt`: "Main approach: reorder inside `Einsum`"). The 1.5x tie rule and the merge's speed tiebreak never make a slower-but-cheaper model lose, which is exactly what a 41-slot `Einsum` with a bad contraction order is.

**Assessment:** The score came from the same place as every top team's: moving all work into a terminal `Einsum` that writes the free output, with memory falling to zero while parameters were allowed to grow (Pavel's census pins this down: memory removal drove 230 of 250 first crossings into 19+). What this team did differently was engineering around the agents, and most of it transfers. The submit-only DB with script-based rebuilds and three gates let a fully unattended Codex loop run for two months without corrupting the board; the PreToolUse hook turned a policy into an enforcement; the budgeted hot memory with a +0.5-point admission rule kept every session's context small and dense. The "+1.0" target is the cheapest effort lever here and probably worth real points, but it is an invented claim rather than 1st's measured targets, and it relies on the cap and skip rules to avoid wasting runs on optimal tasks. Working the same 400 tasks twice was costly in compute, and the merge numbers suggest it contributed independent searches more than a final score bump. The one clear mistake, ignoring runtime until the end, cost about 3 points and is the lesson to copy: put a runtime budget into the acceptance gate from day one, not into a tiebreak.

### 9th: Timeout exceeded : ( (Yiheng Wang, solo, 8028.25)

Yiheng Wang finished 9th solo, earning Competitions Grandmaster. His writeup, [My NeuroGolf Pipeline and Key Tricks](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution), is a self-declared draft with no public repo, but he attached task 001's builder [`attack_t001.py`](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46787/attack_t001.py), memory note [`task-001.md`](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46788/task-001.md) and shipped [`task001.onnx`](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46789/task001.onnx).

**Where the design came from.** He cites the fourth-place Code Golf 2025 solution, [Parallel Sampling + Rule-Based Prompt Generation](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/parallel-sampling-rule-based-prompt-generation) (see our [Code Golf 2025 breakdown](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)): parallel Codex attempts, verify, keep the best. GPT-5.5 made it practical, so "my first move was not to optimize tasks one by one, but to build the system that would optimize them."

**Timeline.** He was already "adding constraints... to avoid relying on scoring loopholes" before the May 6 scoring change, so the reset did not wipe him out; he then held "a clear first place... for roughly 15 days". Under `cost = memory + parameters`, "computation was effectively free, while parameters and intermediate tensors were expensive."

![Yiheng's three-file task unit: the ONNX, its builder and its memory note are promoted together only when strictly cheaper, otherwise all three are restored; a five-day unattended run gained 59.77 with zero regressions](/imgs/blogs/kaggle-neurogolf-2026-solutions-15.webp)

#### The three-file unit and what a worker reads

Every task lives as three files promoted or restored together: `output/taskNNN.onnx`, the builder `attacks/attack_tNNN.py`, and the note `docs/task-NNN.md` (rule, architecture, cost history, failed paths, hidden-test risks). A model that sees only the old graph shaves parameters off it; one that sees builder and note knows *why* the graph has its shape and what already failed. **Assessment:** 1st's task notes with more discipline, and the piece most worth copying: version the artifact, its generator and its rationale as one atomic unit.

Each Codex turn also gets the shared playbooks, the search state (scores, turn summaries, failure logs) and `notebook_task_hints.py` output: the Code Golf solutions for that task as "alternative descriptions of the algorithm". The 400 tasks had been solved as minimal Python a year earlier, so this removes rule inference from each turn; 3rd used the same corpus as an oracle, Yiheng as a hint.

#### Pipeline 1: the multi-turn Codex scheduler

**What it is.** A bounded worker pool (size not published). Per task it keeps a session ID, accepted cost, no-improvement streak and best failed candidate; later turns are `codex exec resume <session_id>`, so the model remembers what it tried. Each turn is a transaction, "backup -> experiment -> validate -> promote or restore":

- the gate is the strict ONNX checker plus shape inference, correctness on every example, and the official cost;
- a candidate is promoted only if correct **and strictly cheaper**, otherwise the backup is restored;
- the next prompt depends on the outcome: a lower target after a win, a repair prompt after a near miss, a method rethink after a streak of nothing;
- state is checkpointed, so the run survives a crash.

**Why it worked here.** Any failing network scores 0, so a transactional gate that ships only correct, cheaper models makes the accepted set monotone by construction.

**The evidence.** A five-day unattended run while he was on vacation, May 22 to 26:

| Metric | Value |
|---|---|
| Last verified local snapshot before the run | 7516.01 |
| Verified local score at the May 26 commit | 7575.78 (LB 7575.83) |
| Verified gain | +59.77 |
| Strict cost reductions | 256 |
| Cost-neutral rewrites | 15 |
| Cost regressions kept | 0 |

Source: [9th-place writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution).

Local and leaderboard agree to 0.05, whereas 7th measured that only about 29% of LLM-claimed gains survived validation. 256 reductions for 59.77 points is about 0.23 points each, a typical cost cut of about 21%: shaving, not re-representation. **Assessment:** the scheduler carries the volume of his score, not its peaks: about 60 points in five days, roughly a sixth of the 357-point top-20 spread, at zero risk. Like any greedy loop it rarely crosses a representation boundary, hence pipeline 2.

#### The post-wave loop: online validation, then consolidation

After a wave he submits the changed tasks; if observed differs from expected, differential submissions, "effectively a binary search over the wave", find the culprit, which is reverted and noted. Only then does one serialized Codex step merge online-confirmed tricks into `docs/tricks.md`, failures as negative examples. **Assessment:** the most transferable idea here. Bisection turns one leaderboard total into per-task verdicts, and gating the playbook on online confirmation keeps a locally-valid trick from spreading to 400 tasks.

#### Pipeline 2: ChatGPT Pro for architecture

A ChatGPT Project held stable knowledge (scorer rules, ONNX patterns, known hidden-set failures, curated tricks). Per task he uploaded the builder, note, references and cost breakdown with an eight-step prompt: infer the rule, decide whether implementation or representation is wrong, find the dominant cost object, propose three or more architecture families, write and validate a candidate builder. He also ran five-task bucket chats aimed at the bucket totals Fritz Cremer published in [topic 708377](https://www.kaggle.com/competitions/neurogolf-2026/discussion/708377).

Big jumps need representation change (a full point needs the cost cut to 36.8%), and "ChatGPT webpage's Pro reasoning mode consistently outperformed Codex's highest ('xhigh') reasoning effort for this kind of open-ended architecture search"; Chris Deotte agreed. **Fragility:** the lane is manual; after GPT-5.6 he "frequently met the 'download fail', 'thinking fail' issues" and stopped relying on Pro. **Assessment:** a sound split, slow judgment where representation is wrong and cheap search elsewhere; 1st avoided the manual lane entirely with numeric targets and self-evolving prompts.

#### The tricks he names, with their numbers

| Task | Trick | Before to after cost |
|---|---|---|
| T001 | single 226-operand direct-output `Einsum` | 98 (memory 0 + params 98) |
| T017 | recompute the match relation instead of storing a `[10,k]` table | 60 to 10 |
| T061 | number-theoretic witness selectors instead of a multiplication table | 606 to 70 |
| T098 | dynamic-weight `ConvTranspose` (`input` as weight), replacing a depthwise stencil bank | 270 to 37 |
| T096 | one shared Fourier/coordinate basis used in several roles | 1364 (memory 820 + params 544) |
| T001 runtime | reordering contraction operands | runtime -13%, then -16% on a 274-operand version, same cost |

Source: [9th-place writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution).

![Before and after costs on a log axis for seven of Yiheng's named tasks: the re-representations T017, T061 and T098 each gain about 1.8 to 2.2 points, while the scheduler's shaves on T032, T142, T308 and T363 gain 0.2 to 0.4](/imgs/blogs/kaggle-neurogolf-2026-solutions-41.webp)

T017, T061 and T098 are representation changes worth ${\ln 6 \approx 1.79}$ to ${\ln(606/70) \approx 2.16}$ points each; the scheduler's shaves are worth 0.2 to 0.4. Still, "most accepted improvements still came from deleting or factoring an existing carrier."

#### Showcase: task 001 at cost 98

Task 001 is the ARC "fractal" task: the 3x3 input tiles a 9x9 output, block $(i,j)$ copying the input where cell $(i,j)$ is coloured, so output $(y,x)$ depends on outer cell $(\lfloor y/3 \rfloor, \lfloor x/3 \rfloor)$ and inner cell $(y \bmod 3, x \bmod 3)$. The final model is one `Einsum`, 98 parameters, zero memory, score 20.415. The note's failed-paths section (ordered here by cost) lists what it replaced:

| Design | Cost |
|---|---|
| UINT8-index / rank-5 broadcast pipeline | 1443 |
| RoiAlign crop + low-rank product Einsum | 765 (memory 360 + params 405) |
| grouped dynamic INT8 QLinearConv writer | 592 (memory 567 + params 25) |
| two-stage embedding + direct-output Einsum | 468 (memory 108 + params 360) |
| shared 3-feature direct recompute Einsum | 360 |
| dense 3x3 color_mix | 219 |
| shared bilinear color-factor direct Einsum | 130 |
| commit `75b82bbc`, 46 operands, about 0.64 s | 112 |
| 228-operand squared-source roots (runtime 53.39 s) | 98 |
| shipped: 226-operand, runtime-tuned | 98 (46.21 s over 268 examples) |

Source: [`task-001.md`](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46788/task-001.md), selected rows of its failed-paths section (19 designs in all).

![Task 001's cost lineage on a log axis: from a 1443-cost broadcast pipeline through 765, 592, 468 and 360 down to 130, 112 and finally 98, a 2.69-point gain, with the last three 98-cost designs differing only in runtime](/imgs/blogs/kaggle-neurogolf-2026-solutions-40.webp)

1443 to 468 is representation change; 468 to 130 is factoring; 130 to 98 is squeezing one node. Operands went *up* from 46 to 226 while cost fell: a 2-element operand costs 2 parameters, so many tiny factors beat a few tables. The last designs differ only in runtime, which mattered under the time limit.

How generator vectors become root factors, from [`attack_t001.py`](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46787/attack_t001.py) (excerpt quoted for commentary; no licence file):

```python
@lru_cache(maxsize=None)
def _representation(target: tuple[int, int]) -> tuple[str, ...]:
    """Return a shortest generator product with the target ratio."""
    queue = deque([((0, 0), ())])
    seen = {(0, 0)}
    while queue:
        state, path = queue.popleft()
        if state == target:
            return path
        for name, (exponent, negative) in GENERATOR_SPECS.items():
            nxt = (state[0] + exponent, state[1] ^ negative)
            if nxt[0] <= target[0] and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + (name,)))
    raise AssertionError(f"unrepresentable root {target}")
```

- `GENERATOR_SPECS` holds five signed dyadic vectors $[1, \pm 2^{-k}]$, 10 parameters in total. Multiplying generators adds exponents and XORs signs (the `nxt` line); BFS returns the shortest product, so each root uses the fewest operands, which is faster, not cheaper.
- Powers of two multiply without rounding, so a selector that should be zero is exactly zero, not 1e-11, the property robga found breaks on ARM when a design relies on cancellation.

The file also scales `power_15` by ${2^{-2}}$ so ORT's sequential accumulator does not overflow, and uses the colour core twice at ${2^{38}}$ to cancel the ${2^{-76}}$ exactly. Without that gauge, the squared-source variant "was algebraically finite and checker-valid at cost 98, but ORT produced NaNs."

```python
OPERANDS = tuple(
    _ro_x
    + _color_e
    + [("input", "...eUV")]
    + _ro_y
    + _ri_y
    + [("input", "...dRS")]
    + _ri_x
    + _color_d
)
EQUATION = ",".join(term for _, term in OPERANDS) + "->...cyx"
assert len(OPERANDS) == 226
```

- `input` appears twice: the outer copy `eUV` and the inner copy `dRS`. `_ro_*` tie `U`, `V` to $\lfloor y/3 \rfloor$, $\lfloor x/3 \rfloor$; `_ri_*` tie `R`, `S` to $y \bmod 3$, $x \bmod 3$; `_color_*` map both input colours to output colour `c`, written directly to the graph output.
- The order is deliberate: "the cheaper outer role first, column before row" is "faster in ORT's sequential Einsum kernel"; "several apparently symmetric orders timed out". So "contraction order therefore had to be preserved and validated like any other model parameter" (7th saw 39 s to 0.07 s on task 294).

`Einsum` allows at most 52 labels (as 2nd also found); the note budgets 38 root lanes and 14 semantic labels. Parameters: `axis` 60, generators 10, `color_affine` 20, `color_core` 8, total 98. The build closes with the mandatory gate:

```python
    node = oh.make_node(
        "Einsum", [name for name, _ in OPERANDS], ["output"], equation=EQUATION
    )
    ...
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])
    model.ir_version = 8
    model = toposort_model(model)
    onnx.checker.check_model(model, full_check=True)
    return model
```

Opset 18 and IR v8 are pinned, and `check_model(full_check=True)` runs before every save; `build()` also asserts in numpy that all 1,000 colour states have the right sign. Over all 268 examples the smallest wanted logit is 1.807e6 and the largest unwanted is exactly 0.0, which makes it platform-safe.

**Dead ends and gaps.** A `ConvTranspose(mask, W=input)` family cannot emit channel 0 and any fix lands at 400 or above; exponent-30 gauges "either left NaNs... or underflowed". Worker count, tokens and dollars are not reported.

**Assessment:** Yiheng's 9th is the best-documented solo system in the competition, and its strength is engineering hygiene rather than any one trick. The transactional scheduler gave a monotone, regression-free score (the five-day run: +59.77, 0 regressions, local and LB within 0.05), but its gains average about 0.23 points per task, so it explains breadth, not rank. The rank came from re-representations found in ChatGPT Pro (T017, T061, T098 at roughly 2 points each) and from extreme squeezing on showcase tasks like 001, where 19 recorded designs took the cost from 1443 to 98. The online-gap bisection before any trick enters the shared playbook is the piece that transfers most directly to real work: never let an unvalidated lesson propagate. The fragilities are the manual Pro lane, which failed him after GPT-5.6, and the operand-order sensitivity of giant `Einsum` nodes, which makes runtime a hidden parameter. Against 1st's numeric targets and self-evolving prompts, the gap is automation of the architecture lane, not quality of the gate.

### 10th: Kimura@SeSDA & OverfitOracle (8025.82)

Ryuhki Kimura (team leader), OverfitOracle, jazivxt, hwe owe and SOLID ACE. The [Kaggle writeup](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727156) is a stub. The **full writeup is in Kimura's GitHub repo**, [Kimurist2024/neurogolf-solution](https://github.com/Kimurist2024/neurogolf-solution), in Japanese: a 38 KB [README](https://github.com/Kimurist2024/neurogolf-solution/blob/main/README.md), orchestration doc, campaign log, error-pattern taxonomy, dated milestones with commit hashes, case studies and scripts. The repo has no licence ([THIRD_PARTY.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/THIRD_PARTY.md): viewing and verification only), so code below is paraphrased as pseudocode and the tables are my translations.

**Strategy: generator rules, not fitting.** They started from trained networks (total 6347.82, median cost 15,230) and switched to "translate the rule written in the generator directly into a computation", with examples as a check, "not something to fit". Final state: 8025.82, median cost 124.5, 174 of 400 tasks at cost 100 or less. A ${120}\times$ drop in median cost is about 4.8 points per typical task.

**Stage 1: whole-corpus rewrites, and why they stopped.** Behaviour-preserving passes over all 400 files (drop unused constants, dead `value_info`, no-op ops, shrink dtypes) gave "about +3 points in total" (README §3.4), judged the ceiling. A useful negative result: once each file is hand-built, nothing generic is left to remove.

**Stage 2: one agent per task.** A "factory": a queue sorted by cost descending, one agent per task with an auto-generated brief (grid images, current file, target cost). Waves 3a and 3b were each killed by a session restart, so they moved to a detached queue with 8 slots always filled. The [orchestration doc](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/orchestration.md) (2026-06-12) sets roles: **Fable (the main Claude Code session) proposes and reviews, Codex (GPT-5.5 via `codex exec`) is the first implementer, and Opus takes the hard implementations** (before that date Opus did everything, the Codex quota having run out). A separate Kimi lane shared only the result store; per task, the cheapest verified network across lanes wins.

The early campaign, from [campaign.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/golf/campaign.md):

| Wave | Targets | Promoted / tried | Local delta | Official LB | Note |
|---|---|---|---|---|---|
| pilot | 5 tasks | 5/5 | +5.09 | 6352.20 | 096 scored 0 on the hidden set, restored; net +2.73 |
| merge | submission (12) merge | 162 adopted | +31.2 | **6383.52** | best of both lineages merged |
| 2 | 10 tasks | 8/10 | +4.97 | **6388.50** | projection matched |
| 3a | 16 agents | 5/16 before restart | +8.30 | not submitted | |
| 3b | 11 agents | 5/11 before restart | +4.82 | **6409.44** | move to detached factory |
| opus-1 to 4 | top 26 tasks (cost 58k to 93k) + 285 | **17/26** | +11.74 | **6427.42** | engine switched to Opus; 18 consecutive projection matches |
| opus-5 to 10 | next 36 tasks (cost 35k to 57k) | **29/36** | +37.5 | **6458.68** | big: 224 (+2.65), 011 (+2.21), 128 (+2.17) |

Source: [docs/golf/campaign.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/golf/campaign.md). The biggest step is not an agent wave but the **merge** (+31.2). The Opus waves promoted 65% and 81% of targets and the local score predicted the leaderboard 18 times in a row, but they also ran on the highest-cost tasks, where gains are easiest. After the merge, agent waves moved the official score about 75 points; the other ~1,560 came later, from somewhere else.

**The score journey, and what cannot be attributed.** From [contribution-evidence](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/contribution-evidence.md):

| Date | Commit | Score | Decision at that point |
|---|---|---|---|
| 2026-06-28 | `f8ed7a8` `c4ead66` | 7769.17 | whole-corpus rewrites plateau at about +3; move to per-task rebuilds |
| 2026-07-02 | `54371e9` | 7837.18 | production-zero failures classified; diagnosis procedure written |
| 2026-07-11 | `e1b6a9b` | 7964.59 | candidate merge method fixed; adopt on measured score only |
| 2026-07-16 | `988202b` | 8025.43 | final submission frozen and published |
| 2026-08-02 | `7f5fce0` | **8025.82** | official final score recorded |

Source: [docs/contribution-evidence.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/contribution-evidence.md).

![Kimura's leaderboard path: agent waves moved 6383.52 to 6458.68, an un-itemised jump to 7769.17 by June 28 coincides with merging external candidate pools, then per-task work and harvesting add 256 points to 8025.82](/imgs/blogs/kaggle-neurogolf-2026-solutions-33.webp)

The +1,310 jump from 6458.68 to 7769.17 in June is not itemised anywhere. It coincides with `merge_external.py` and the `others/` pool of 214,922 candidate files from teammates, public bundles and AI outputs. So their own agents' share cannot be separated from re-scored outside networks: harvesting was legal and common, but it caveats any per-model conclusion here.

**Harvesting, with a hang-safe prefilter.** `harvest_others_safe.py` keeps the cheapest public-correct network per task, then sends it through the fresh gate. Paraphrased (logic from [harvest_others_safe.py](https://github.com/Kimurist2024/neurogolf-solution/blob/main/scripts/golf/harvest_others_safe.py)):

```python
# Pseudocode paraphrase, not the team's code.
SKIP_ZIPS = {two bundles that scored 0 on the grader}
for candidate in pool:
    if any Einsum node has >= 12 operands or an equation >= 60 chars:
        defer(candidate)              # these hang local ONNX Runtime
    lower_bound = total initializer elements   # cost >= params
    if lower_bound >= incumbent_cost[task]:
        skip(candidate)               # cannot win, do not score it
    else:
        score(candidate)              # whole run capped at 600 s
```

One hung process had stalled the whole pool (ORT stopped at 15+ operands), hence the cap of 12; the parameter lower bound means most files are never scored. The final merge projected 8025.43 and "matched exactly". The irony: claudex's (5th) cost-1 task 129 is a 41-operand Einsum, exactly what this filter defers.

**The single promotion path.** Every lane promotes through `try_candidate.py`; agents' self-reports cannot promote anything. Paraphrased (logic from [try_candidate.py](https://github.com/Kimurist2024/neurogolf-solution/blob/main/scripts/golf/try_candidate.py)):

```python
# Pseudocode paraphrase, not the team's code.
def try_candidate(path, task):
    if not valid_ops_and_shapes(path):           return REJECT
    ok, first_bad_grid = exact_match_all_public(path, task)
    if not ok:  print_as_text(first_bad_grid);   return REJECT
    if any raw output value in (0, 0.25):        return REJECT   # MARGIN = 0.25
    cost = official_style_cost(path)
    if cost >= best_of(pipeline_best, handcrafted_best)[task].cost:
        return NOT_PROMOTED
    copy(path, "artifacts/handcrafted/task{task:03d}.onnx")
```

A failed match prints the first wrong grid as text, the worker's next feedback. The margin gate answers cross-platform sign flips: 0.0001 is "on" under `> 0`, but one rounding change can make it 0. Strictly cheaper than both incumbents means the store only ratchets, like 5th's `baseline_to_beat` but enforced by one script.

**Scoring-time triage.** The grader is time-limited, so they measured every task's scoring time (README §3.6):

| Scoring time | Tasks |
|---|---|
| under 1 s | 313 |
| 1 to 10 s | 74 |
| 10 s or more | 11 |
| over 60 s, aborted | 2 |

Source: [README.md §3.6](https://github.com/Kimurist2024/neurogolf-solution/blob/main/README.md). The median is 0.20 s; the tail is all giant Einsums, and reordering operands changes runtime "by orders of magnitude", as 7th learned on task 294. Unmeasurable candidates were "not adopted", leaving two cheaper networks out of reach.

**Gap diagnosis: finding the task that scored zero.** A failing task scores 0, so the gap between projected and actual score approximately equals the culprit's new score. Paraphrased (logic from [diagnose_gap.py](https://github.com/Kimurist2024/neurogolf-solution/blob/main/scripts/golf/diagnose_gap.py)):

```python
# Pseudocode paraphrase, not the team's code.
changed = [t for t in tasks if bundle[t] != base[t]]       # byte compare
projected = base_lb + sum(score(bundle[t]) - score(base[t]) for t in changed)
gap = projected - actual_lb
if gap < 0.3:
    report("as projected")
else:
    suspects = sorted(changed, key=lambda t: abs(score(bundle[t]) - gap))
    report(suspects[:top])                                  # best match first
```

Only changed files can be guilty, and ranking by |new score minus gap| resolves a single culprit with no extra submissions. For several culprits it becomes subset-sum: "once the discrepancy fell below 50 points, we had Claude perform an exhaustive search", plus bisection by groups; the script implements only the single-suspect ranking. Worked cases (README §3.7.2):

| Gap | Matching score | Verdict | Outcome |
|---|---|---|---|
| 20.51 | one task at 20.51 | unique | found without a single probe submission; reverting restored the projection |
| 17.72 | one task at 17.72 | unique | the culprit had passed the fresh-data gate |
| not stated | 4 tasks near cost 400, scores within 0.01 | ambiguous | submitted each alone to find the one |

Source: [README.md §3.7.2](https://github.com/Kimurist2024/neurogolf-solution/blob/main/README.md). The last row is the limit: the log metric clusters similar-cost tasks at nearly identical scores. 3rd's grouped probes solve this from the other side, designing groups so the answer is identifiable.

**The fresh gate errs both ways.** Their [error-pattern log](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/golf/ERROR_PATTERNS.md) submitted rejected candidates alone:

| Task | Fresh k=30 result | Submitted alone | LB change |
|---|---|---|---|
| 118 | 2/30 failed | yes | +0.62 |
| 233 | 2/30 failed | yes | +0.24 |
| 18 | 1/30 failed | yes | +0.13 |
| 285 | 1/30 failed | yes | **-14.14** (6844.55 to 6830.41) |

Source: [docs/golf/ERROR_PATTERNS.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/golf/ERROR_PATTERNS.md). Over their full tally the gate made 8 false rejects for 1 true reject.

![Four candidates the fresh gate rejected, each submitted alone: three gained +0.62, +0.24 and +0.13, one lost 14.14 points, so the gate is usually wrong but the one case it catches outweighs all the false alarms](/imgs/blogs/kaggle-neurogolf-2026-solutions-34.webp)

They concluded "the only true judge is the LB", but the numbers argue for keeping the gate: three false rejects cost +0.99, the one true reject saved 14.14. With errors that asymmetric, probe the rejects rather than drop the gate. Their documents disagree on the gate itself (100 samples at 100%, at least 90%, or k=30); 5th ran 1,000 samples with zero failures allowed.

**Overfitting, measured.** Aggressive mid-band cuts on five tasks took one submission from 6830 to 6754.71 (-75). "Monster cuts" on tasks above cost 30k failed privately and were salvaged by dropping 18 of them. Task 096, fitted as a "case-split blob", passed every local check and scored 0 privately (about -15.4). After that, agents had to declare provenance (rule from the generator, or from examples), and constants not derivable from the generator were banned. That provenance rule is the most transferable idea in the repo: it makes "is this overfit?" a question answered before the test.

**Environment bugs.** README §3.8 documents zip-order sensitivity (ONNX Runtime reuses scratch memory, so a conv whose bias is shorter than its output channels corrupts later, correct tasks; first reported by robga in [discussion 699840](https://www.kaggle.com/competitions/neurogolf-2026/discussion/699840)), fixed by checking bias length and pinning a tail order of 33 files; Mac versus Linux sign flips on 6 tasks that fail locally but pass on Kaggle (trusting local would have cost about 8.6 points). The [case studies](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/key-case-studies.md) add rejected hypotheses: crop after collapsing 10 channels to 1, not before; int8 is "usable for storage, not for computation" in ONNX Runtime.

**Budgets.** Published: 10 to 16 agents per wave then 8 factory slots, gate limits of 30 s verification and 60 s total. Not published: hardware, tokens, dollars or hours.

**Assessment:** the agent work is the smallest measured part of 10th place's score. The campaign log credits about 75 points to eight agent waves; the ~1,310-point jump that followed coincides with merging a 214,922-file external pool, and the repo does not separate the two. What the repo does document better than any other top-10 team is the defensive layer: a single promotion script that ignores agents' self-reports, a margin gate against platform sign flips, a hang-safe harvester, gap arithmetic that finds a zero-scoring task without probing, a measured fresh-gate error rate (8 false rejects for 1 true reject, but -14.14 on the true one), and an honest overfitting ledger (-75, -15.4, a -102.6 "accident"). Compared with 7th place's finding that LLM-claimed gains realise about 29% of the time, Kimura's Opus waves with 18 consecutive projection matches show what a strict, score-only gate buys. What transfers: never promote on an agent's report, make agents declare where each rule came from, and when a measured total disagrees with the projection, do the arithmetic before you spend a probe.

## 8. Ranks 11 to 20

Three teams below the top 10 published, and each adds one idea.

**KOKOROMI (14th, 8012.12)** joined about 40 days out. Their autonomous Claude plus Codex harness made under 10 points a day, so they switched to **one task per ChatGPT Web chat** (about 7,780, then 7,878.26, then about 8,000 after revisiting "saturated" tasks). Lessons were **rewritten as constraints** in the task note, because verbatim history anchored the model, and each chat asked for three candidates: safe, maximum-cut, unconventional. Task 305 went from 19.1449 to 22.6974 (cost 10).

**Fususu (17th, solo, 7994.76)** ([writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/i-deleted-my-entire-project-6-days-before-the-dead); his title says 18th) joined with 21 days left, after a failed month on another ARC challenge. He reached about 6000 by hand, then built on a 7100 notebook that "Kojima generously shared", with leaders already above 7900. The turning point came when Claude (Opus at maximum effort) declared hard tasks "already optimal": he had it explain one "like I was seven", and it cracked the task two exchanges later. So he wrote rules for 250+ tasks in seven-year-old language and fed them to the agents, and added a childlike-question advisor that steps in when an agent is about to quit. His factory ran up to 64 concurrent agents racing on the same 400 tasks and sharing bests and notes (the design "borrows more from tournaments than from job queues"; details are kept private), with gates for out-of-bounds indexing, duplicate submissions and the 30-minute scoring timeout. His campaign table: 21 days, 330,924 candidate models, 2,345 Kaggle submissions, 5,452 manual attempts. "In my logs, rewrites beat tweaks ~10x", though he gives no breakdown. On July 9 an `rm -rf *` in `/home` deleted everything; he rebuilt in a day from his AI assistant's conversation memory ("my AI assistant's conversation memory became the backup"), the rebuild came back "cleaner", and it now snapshots to `.backup/`. About two days later he peaked at 13th, in the gold zone. Deadline night went badly: the VM crashed about every 30 minutes, a claim-flow bug told idle agents "YOU WIN!", and he picked targets by SQL (pass-rate filters, least-tried first, cost bands). He finished about 6 points short of gold with validated improvements unbanked: "Gold didn't slip out of reach. It slipped out of *time*." The lesson is operational rather than algorithmic: at 64 agents the bottleneck was backups, watchdogs and submission banking, not ideas. (We could not read the writeup's comment thread.)

**robga (19th, solo, 7958.58)** ([writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/21st-place-solution-representation-collapse); his title says 21st because it predates the removal of two teams above him, which he listed himself in the [medal-removal thread](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727985)) worked with "1 pro account and my day job macbook". He treated the graph representation as the goal and ONNX lowering as mechanical: ChatGPT Pro 5.5 (about 90% of the timeline) received a `packetNNN.zip` of compressed task history and reasoned only about memory representations ("I never directed it to build an onnx"); Codex then wrote a Python builder and only after that the ONNX. An early "think in MLIR" lowering harness "worked great but was too complex". A prompt library managed "pressure": guards against retreating to "floor" claims or "fingerprint" solutions, an insistence on "absolute confidence... of a 30% lower cost solution", and basin-jump phrases such as "semantic collapse" and "adversarial basis swap". Inside Codex ran an architecture advisor, a coordinator and "low ego" helpers, dedicated campaigns such as `Einsum` operand reordering, and a FastHTML plus cytoscape.js dashboard Codex built "in minutes"; he rejected any candidate Codex could not reorder to run in under 30 seconds. After GPT-5.6 he ran "5.6 Sol Ultra in Codex" managing six Codex CLIs and never went back to ChatGPT. He "only found 4 x 25" (four tasks at the maximum score). His sharpest finding came two days before the end, from a codex-cli on an old x86 Linux box: exact-cancellation tricks such as $(A - A) + (B - B) = 0$ hold on x86, but ARM evaluates $((A + B) - A) - B$ to a residue like +2.3e-11, and since outputs decode as `output > 0` "even +2.3e-11 is not harmless numerical noise. It becomes a false-positive output bit." Deliberate underflow, overflow, Inf and NaN tricks "failed broadly on ARM". On task 262 an exceptional-float trick saved 10 parameters (a `[10]` vector instead of a `[10,2]` colour basis); one candidate failed on his ARM Mac but passed the leaderboard, while `candidate_024`, at the same cost, passed on ARM and scored 0 on the leaderboard. His hindsight: "Diversity of representation mattered more than tuning one representation", he should have automated the Pro loop and run two independent repos, and the platform issue was "probably... more evident to teams and mysterious/invisible to solos." Georgy Mamarin added in the comments that a Conv-bias uninitialised-memory read decodes differently on ARM for a different reason: "Different cause, same decode boundary underneath."

**No writeup:** Carlos, Egor, Rubempre & Bill (11th); Sol (12th); Santa Neuro Club 10000 (13th, largely the 9th-place Code Golf 2025 team); carbonapi (15th); nmdcddwzml (16th); Token is my sugar daddy! (18th, includes calibrator, finder of the negative-memory exploit); Just A game on your lips (20th).

## 9. Beyond the top 20: 16 more writeups

A scan of all 289 forum topics found **29 writeups in total, all covered here**: 13 in the top 20 and 16 below. Ranks are those Kaggle attaches to each writeup; all 16 are linked in References.

**Autonomous agent loops (6).** Keisuke Ueda (143rd, 7468.12) found only 151 of 400 tasks had ever been independently attempted, because agents chased their own ROI estimates, so he locked each subagent to one task. Rundong Hua (36th, 7629.26) ran four lanes (reverse-engineer, audit, propose, adversarial evaluation); one-node rewrites took 9 tasks to 25. JB Bryant (71st, 7520.46) scheduled isolated 15-minute episodes bandit-style: "parallelize exploration, serialize commitment". Zihe Henry Zhang (204th, 7430.00) had read-only Opus "theorists" aim about 1,000 workers and banked 163 wins in the last two hours. The 26th-place team ran a Claude-orchestrated Codex supervisor in tmux and found self-validation leaked test data. Will Rice (78th, 7508.17) showed producer agents only the generator source, never the grids.

**Multi-model factories (4).** doge (22nd, 7910.92) fed Claude, Codex and audited public candidates into one referee and a per-task champion store, up from 7,187.29 in 12 days. Akira Imae (37th, 7621.91) broke a plateau with shared notes tagged by which model tried what. Bobber Cheng (34th, 7655.34) ran five agent products for 213.5 hours into a monotonic bank. Xman (196th) rotated Claude Code, DeepSeek, Doubao and ChatGPT around usage limits.

**ChatGPT Web on a budget (2).** Boltuzamaki (181st, 7440.82) paired USD 20 of ChatGPT Plus with USD 20 of Claude Code for an eight-step gate. janson's (185th) post is a one-line joke about prompting 5.6 Sol to "make better".

**Compiler-style and validation lessons (4).** Goldian (156th, 7457.93) built NumPy oracle, compact state, terminal `Einsum` (task 017 cost 6453 to 10), and saw two byte-identical zips score 7379.44 and 7361.83. Emre Cirak (159th, 7454.84) recovered rules from golfed Python and used quadratic colour classifiers, ${1 - (c-k)^2}$. Cacinie (180th, 7441.86) rewrote community models with `ScatterND` sparse updates and int8 coordinates. kokinnwakashuu (285th, 7396.89) adopted 144 public tasks behind an 11-step validation ladder and still lost about 17.5 points to hidden cases.

Every writeup at every rank drove LLM agents, and the ones that wrote about failure wrote about validation.

## 10. What the forum taught everyone

Tony Li showed that ChatGPT Plus at USD 20 a month, in many tabs, reached about 7600 with no API spend, the economics kluges clueless later industrialised. Jiwei Liu open-sourced NVIDIA's Kaggle agent skills, and Fritz Cremer's per-bucket score totals became Yiheng's targets.

Five teams used probe bisection. A broken network scores exactly 0, so a group's deficit (local claim minus leaderboard score) shows whether it hides one, and since probes are additive you submit only one half:

```python
# Illustrative toy, not any team's code: find hidden-broken models by
# grouped probes. A broken model scores exactly 0 on the hidden set, so a
# group's deficit (local claim minus leaderboard score) reveals it.
import random

random.seed(7)
tasks = list(range(64))
broken = set(random.sample(tasks, 2))         # unknown to us
claim = {t: 20.0 for t in tasks}              # local score of each model
probes = 0

def probe(group):                             # costs one submission
    global probes
    probes += 1
    lb = sum(0.0 if t in broken else claim[t] for t in group)
    return sum(claim[t] for t in group) - lb  # the deficit

def find(group, deficit):
    if deficit == 0:
        return []
    if len(group) == 1:
        return group
    mid = len(group) // 2
    left = probe(group[:mid])                 # probe one half...
    right = deficit - left                    # ...infer the other (additive)
    return find(group[:mid], left) + find(group[mid:], right)

found = find(tasks, probe(tasks))
print("broken:", sorted(broken), "found:", sorted(found), "probes:", probes)
```

```console
broken: [19, 41] found: [19, 41] probes: 12
```

Twelve submissions instead of 64 singletons. kluges clueless add a warning: naive subset-sum decoding of deficits fails when several subsets explain the same number (one ambiguous bank regressed by 74.79).

**No shake-up, but the board moved,** for three reasons. **Removals after the deadline:** robga's list names teams removed at 4th, 19th, 24th, 27th and lower; one investigation found 74 bit-identical graphs shared by two teams that shared a server and a ChatGPT account, and one member of each was banned (the evidence is disputed). **Post-deadline scoring:** a submission made before the deadline finished scoring about 28 minutes late and displaced nmdcddwzml, already emailed as 16th; Kaggle confirmed it valid. **Leaks:** a 7300+ and then a claimed 8100 public release in the last weeks triggered calls to freeze the board, and a dataset claiming a 7957 solution was the public baseline, encrypted.

## 11. What did not work

Aggregated across the writeups, with who reported it:

- **Trusting local validation:** about 20% of projected points lost to hidden overfits (7th); about 17.5 points lost by a fully validated public bundle (285th).
- **Huge multi-operand Einsums:** cheap on paper, but they time out (7th's +12.49 claim delivered +6.49; 4th's knapsack; 8th's lost 8041.20 set).
- **Grader traps:** generator ops (`ConstantOfShape`, `EyeLike`, `Range`) are charged as memory; negative-pad crops crash on `MaxPool`, `AveragePool` and `Crop`; dynamic-dimension intermediates look phantom-cheap; short conv biases give flaky scores (4th, 5th, 7th); ORT-GPU could not run about 30% of graphs (7th).
- **Agent management:** autonomous harnesses without targets (14th), accepting "floor" claims (five teams), from-scratch re-solves (8th), pasting full failure logs (14th), "Thinking Failed" Pro sessions (2nd, 6th), tuning one representation instead of several (19th).
- **Cross-CPU numerics:** exact-cancellation `Einsum` graphs pass on Kaggle's x86 and fail on ARM (19th).

## 12. Lessons that transfer

1. **Give agents targets, not time budgets** (1st; 7 of 13). With a logarithmic metric, make the target big enough that only a new representation can hit it.
2. **Keep memory outside the agent.** 13 of 13 kept per-task history and 12 of 13 a shared trick store. The session is disposable; the files are the asset.
3. **Summarise failures as constraints**, not transcripts (14th, 8th).
4. **Transfer every win.** Task 349's +3.161 came from five other tasks' ideas and moved task 367 with one prompt (3rd).
5. **Build a proxy the agent cannot fool:** ten-solver consensus (3rd), fresh generator samples (5th), probe bisection (5 of 13).
6. **Discount agent claims.** About 29% of LLM-claimed gains were realised at 7th; measure the gap in your own setup.

### If you enter a competition like this

- Work out what one point costs before writing any prompt, and put that arithmetic in the prompt.
- Create a per-task note file and a shared trick file on day one.
- Run at least two independent lanes and merge by verified score.
- Validate on fresh generated cases, keep a risk pool, budget submissions for bisection probes, and track runtime from day one.
- Ban "this is optimal" as an answer: require a floor with an argument, or a rewrite.
- Ask your agent to audit its own score for loopholes, and report what it finds to the host.

For the human side of agent fleets, see [running AI in a team](/blog/software-development/ai-assisted-development/running-ai-in-a-team). Related in this wave: the [Konwinski Prize](/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions) and the [NVIDIA Nemotron Reasoning Challenge](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions). Coming later: the ARC Prize 2026 post.

## References

Ranks and scores are the final leaderboard pulled from Kaggle's API on 2026-10-28 (the board was 100% public, so public and private ranks coincide); every other number is cited where it is used.

**Competition**

- [Overview](https://www.kaggle.com/competitions/neurogolf-2026)
- [NeuroGolf update for April 21st](https://www.kaggle.com/competitions/neurogolf-2026/discussion/693711)
- [The highest single task score is 25 (negative-memory exploit)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/693247)
- [Kaggle Agent's full automated agent trace](https://www.kaggle.com/competitions/neurogolf-2026/discussion/692571)
- [Honest audit of a 9538 submission](https://www.kaggle.com/competitions/neurogolf-2026/discussion/694772)
- [Host fix for dynamic shapes and Constant params](https://www.kaggle.com/competitions/neurogolf-2026/discussion/695230)
- [LB 9550 potential scoring loophole](https://www.kaggle.com/competitions/neurogolf-2026/discussion/696365)
- [LB 10000, convert any task into score 25](https://www.kaggle.com/competitions/neurogolf-2026/discussion/696377)
- [LB 9950, inflate each task score up to 25](https://www.kaggle.com/competitions/neurogolf-2026/discussion/697059)
- [The metric is half the battle (jazivxt)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/694914)
- [100 submissions per day request (jazivxt)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/691888)
- [Order sensitivity bug? (robga)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/699840)
- [ChatGPT Plus is all you need (Tony Li)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704942)
- [Token, Overfit, and Timeout (Tony Li)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704762)
- [Yiheng's runtime-reduction comment](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704762#3467761)
- [Looking for teammates (yash bhaskar)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704982)
- [Score by bucket (Fritz Cremer)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/708377)
- [Total submission count limit for teaming up](https://www.kaggle.com/competitions/neurogolf-2026/discussion/712432)
- [Competition report generated by NVIDIA Kaggle Agent skills](https://www.kaggle.com/competitions/neurogolf-2026/discussion/717854)
- [Runtime difference for same submissions (Geremie Yeo)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726893)
- [Someone took our spot after the deadline?](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726658)
- [The team that sold solutions should be banned](https://www.kaggle.com/competitions/neurogolf-2026/discussion/724778)
- [Neurogolf 7957 is a scam](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726541)
- [A gold medal team was stripped of their medal](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727985)
- [Internal investigation (NeuroSOLVers)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/729721)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Kaggle Agent | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/1st-place-kaggle-agent) · [pipeline](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726799) · [prompts](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726883) | [dashboard repo](https://github.com/daxiongshu/kaggle-agent-neurogolf-2026) | [dashboard](https://daxiongshu.github.io/kaggle-agent-neurogolf-2026/) · [session viewer](https://daxiongshu.github.io/kaggle-agent-session-example/) |
| 2nd | neurogolf team | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/work-in-progress-2nd-place-neurogolf-team) | [repo](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution) | none |
| 3rd | The Final Ensemble | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup) · [thread](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727356) | none | none |
| 4th | M & H & M & N & M | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup) | none | none |
| 5th | claudex | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/6th-place-solution-claudex) · [thread](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726691) | [repo](https://github.com/PNTAN17/neurogolf) | none |
| 6th | Slow and Steady | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady) | [starter notebook](https://www.kaggle.com/code/yash9439/neurogolf-2026-improved-starter-notebook) | none |
| 7th | kluges clueless | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft) | [autoresearch](https://github.com/alexeyshmelev/autoresearch) | [HSE news](https://www.hse.ru/en/news/edu/1189861913.html) · [Russian original](https://www.hse.ru/news/1188897148.html) |
| 8th | Pavel & CroDoc | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-gold-pavel-and-crodoc) | [CroDoc repo](https://github.com/CroDoc/neurogolf-2026) · [Pavel repo](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026) | none |
| 9th | Timeout exceeded : ( | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution) | [task 001 builder](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46787/attack_t001.py) | none |
| 10th | Kimura@SeSDA & OverfitOracle | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/11th-place-solution) · [thread](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727156) | [repo](https://github.com/Kimurist2024/neurogolf-solution) | [full Japanese writeup](https://github.com/Kimurist2024/neurogolf-solution/blob/main/README.md) |
| 14th | KOKOROMI | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/14th-place-writeup) | none | none |
| 17th | Fususu | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/i-deleted-my-entire-project-6-days-before-the-dead) | none | none |
| 19th | robga | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/21st-place-solution-representation-collapse) | none | none |
| 22nd | doge | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/25th-place-solution-documenting-12-days-of-grind) | none | none |
| 26th (title) | anonymous team | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/neurogolf-26th-place-solution-writeup) | none | none |
| 34th | Bobber Cheng | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/38th-place-solo-213-hours-of-autonomous-multi-mod) | none | none |
| 36th | Rundong Hua | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/neurogolf-as-program-synthesis-a-guarded-agent-lo) | none | none |
| 37th | Akira Imae | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/37th-place-silver-solo-the-improvement-loop) | none | none |
| 71st | JB Bryant | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/71st-place-solo-silver-a-multi-armed-banditins) | none | none |
| 78th | Will Rice | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/78th-place-a-week-long-autonomous-agent-campaign) | none | none |
| 143rd | Keisuke Ueda | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/155th-place-what-i-learned-about-managing-ai-codi) | none | none |
| 156th | Goldian | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/the-file-did-not-change-but-the-score-fell-17-61) | none | none |
| 159th | Emre Cirak | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/from-arc-rules-to-tiny-onnx-graphs-our-neurogolf) | none | none |
| 180th | Cacinie | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/neurogolf-2026-onnx-graph-optimization-and-valida) | none | none |
| 181st | Boltuzamaki | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/196th-place-solution-chatgpt-please-rest-now) | none | none |
| 185th | janson | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/solution7438) | none | none |
| 196th | Xman | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/building-an-400-onnx-tasks-automation-factory) | none | none |
| 204th | Zihe Henry Zhang | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/the-last-2-hours-a-solo-bronze-from-a-two-tier-ag) | none | none |
| 285th | kokinnwakashuu | [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/301st-place-solution-for-the-2026-neurogolf-champi) | none | none |

**Code and earlier work**

- [Kaggle Agent dashboard source (index.html)](https://github.com/daxiongshu/kaggle-agent-neurogolf-2026/blob/main/index.html)
- [NVIDIA nvidia-kaggle plugin](https://github.com/NVIDIA/nvidia-kaggle)
- [ARC human solution visualisations](https://arc-visualizations.github.io/)
- [2nd place: TRICKS.md](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/TRICKS.md)
- [2nd place: convert-to-0m-einsum skill](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/.claude/skills/neurogolf-convert-to-0m-einsum-v1/SKILL.md)
- [2nd place: auto_submit_onnx.py](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/auto_submit_onnx.py)
- [2nd place: evaluate.py](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/skills-offline/evaluate/scripts/evaluate.py)
- [2nd place: champion builders](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/tree/main/skills-offline/solutions_py)
- [2nd place: task048.py builder](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution/blob/main/skills-offline/solutions_py/task048.py)
- [Qgentic-AI (Geremie Yeo)](https://github.com/bogoconic1/Qgentic-AI)
- [Natalia Jaśkowska on GitHub](https://github.com/natalia-jaskowska)
- [Kaggle ARC 2020 8th-place solution (Maciej Sypetkowski)](https://github.com/maciej-sypetkowski/kaggle-arc-solution)
- [claudex: prompt.txt](https://github.com/PNTAN17/neurogolf/blob/main/prompt.txt)
- [claudex: requirement.md](https://github.com/PNTAN17/neurogolf/blob/main/requirement.md)
- [claudex: info_task001.txt](https://github.com/PNTAN17/neurogolf/blob/main/info_task/info_task001.txt)
- [claudex: Codex skills](https://github.com/PNTAN17/neurogolf/tree/main/.agents/skills)
- [claudex: onnx-score-optimization skill](https://github.com/PNTAN17/neurogolf/blob/main/.agents/skills/onnx-score-optimization/SKILL.md)
- [claudex: patterns.md](https://github.com/PNTAN17/neurogolf/blob/main/patterns.md)
- [claudex: score.csv](https://github.com/PNTAN17/neurogolf/blob/main/score.csv)
- [claudex: build_task067.py](https://github.com/PNTAN17/neurogolf/blob/main/optimize_final/build_task067.py)
- [claudex: build_task129.py](https://github.com/PNTAN17/neurogolf/blob/main/optimize_final/build_task129.py)
- [yash9439: cost optimization notebook](https://www.kaggle.com/code/yash9439/neurogolf-2026-cost-optimization)
- [yash9439: ensembling notebook](https://www.kaggle.com/code/yash9439/neurogolf-emsembling)
- [autoresearch: constitution template](https://github.com/alexeyshmelev/autoresearch/blob/e9afd4f/templates/constitution.md)
- [autoresearch: worker.py](https://github.com/alexeyshmelev/autoresearch/blob/e9afd4f/autoresearch/worker.py#L123-L143)
- [CroDoc: MEMORY.md, 2026-05-24](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/2026-05-24/docs/memory/MEMORY.md)
- [CroDoc: block-full-submit hook](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/competition-end/.claude/hooks/block-full-submit.py)
- [CroDoc: task067 builder](https://github.com/CroDoc/neurogolf-2026/blob/main/snapshots/competition-end/batches/batch_01/src/tasks/task067.py)
- [CroDoc: final merged board](https://github.com/CroDoc/neurogolf-2026/tree/main/snapshots/competition-end/final)
- [Pavel: recipes.txt](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/prompts/recipes.txt)
- [Pavel: runner.py target prompt](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/runner.py#L149-L188)
- [Pavel: codex_runner.py](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/codex_runner.py#L145-L180)
- [Pavel: local DB acceptance rule](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/code/local_db/operations.py#L161-L186)
- [Pavel: merge prompt](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026/blob/main/prompts/pull_andrija_solutions.txt)
- [Yiheng: task-001 memory note](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46788/task-001.md)
- [Yiheng: task001.onnx](https://storage.googleapis.com/kaggle-forum-message-attachments/3498851/46789/task001.onnx)
- [Code Golf 2025 4th place, parallel sampling (FuunAgent)](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/parallel-sampling-rule-based-prompt-generation)
- [Kimura: orchestration.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/orchestration.md)
- [Kimura: campaign.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/golf/campaign.md)
- [Kimura: key case studies](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/key-case-studies.md)
- [Kimura: ERROR_PATTERNS.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/golf/ERROR_PATTERNS.md)
- [Kimura: contribution evidence](https://github.com/Kimurist2024/neurogolf-solution/blob/main/docs/contribution-evidence.md)
- [Kimura: THIRD_PARTY.md](https://github.com/Kimurist2024/neurogolf-solution/blob/main/THIRD_PARTY.md)
- [Kimura: harvest_others_safe.py](https://github.com/Kimurist2024/neurogolf-solution/blob/main/scripts/golf/harvest_others_safe.py)
- [Kimura: try_candidate.py](https://github.com/Kimurist2024/neurogolf-solution/blob/main/scripts/golf/try_candidate.py)
- [Kimura: diagnose_gap.py](https://github.com/Kimurist2024/neurogolf-solution/blob/main/scripts/golf/diagnose_gap.py)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions)
- [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Konwinski Prize](/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions)
- [NVIDIA Nemotron reasoning challenge](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions)
- [Agent memory taxonomy](/blog/machine-learning/ai-agent/agent-memory-taxonomy)
- [Agent output validation](/blog/machine-learning/ai-agent/agent-output-validation)
- [Effective context engineering for AI agents](/blog/machine-learning/ai-agent/effective-context-engineering-for-ai-agents)
- [Memory importance and decay](/blog/machine-learning/ai-agent/memory-importance-and-decay)
- [Running AI in a team](/blog/software-development/ai-assisted-development/running-ai-in-a-team)
