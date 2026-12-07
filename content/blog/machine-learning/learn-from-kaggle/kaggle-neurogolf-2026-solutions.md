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
readTime: 29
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

![What one point costs: the share of cost you must keep to gain 0.1 to 3.161 points, and the 1st-place measurement that rewrites earned ten times more per task than optimisation](/imgs/blogs/kaggle-neurogolf-2026-solutions-4.webp)

Three constraints decided this competition, and none of them is "train a better model".

**The logarithm punishes incrementalism.** Kaggle Agent mined their per-task score histories: architectural rewrites averaged **+0.5 per task**, optimising an existing graph **+0.05**. An agent told to "improve this task for two hours" pruned for +0.05 to +0.2 per round, plateaued, and a later rewrite threw the pruning away.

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

![Kaggle Agent's trick-mining loop: single-task exploration feeds trace analysis, which updates a shared cookbook, which drives multi-task exploitation across clustered tasks](/imgs/blogs/kaggle-neurogolf-2026-solutions-7.webp)

Kaggle Agent ran Claude Code (Opus 4.8 and Fable 5), Codex, and ChatGPT Pro (5.6-Sol and 5.5); the method is spread over Chris's intro, Eduardo's pipeline post and Chris's post on prompts.

**The intuition.** Treat each agent session as a cheap, forgetful contractor: good at one task for one sitting, bad at remembering anything afterwards. Everything that should persist lives in files, and the humans' job is to write those files and choose what each contractor sees.

**Task notes.** Before any agent touched a task, the team pre-baked a note for it: number of pairs, grid shapes, palettes, symmetry probes, the baseline's cost, ops and initialisers, the task's archetype and its family's median cost, and a drafted rule with a confidence. Each worker appends what it tried and its dead ends. Agents also dump **builder scripts**, the Python that generates the ONNX, so a graph can be regenerated and edited rather than reverse-engineered.

**Targets, not time budgets.** This is the change Eduardo credits with saving the most tokens. Open-ended "improve this task for two hours" prompts produced the +0.05 to +0.2 per round plateau from section 3. They replaced them with concrete, "headstrong" targets: "improve this task by at least 1.5 points! It is possible and has been achieved by another competitor". Faced with a target that pruning cannot reach, agents first derived a theoretical maximum and only then started editing.

**The cookbook**, the "central pillar": every new trick goes into a shared file given to every worker, because a trick found on one task is worthless until it reaches the others.

**Two pipelines.** The vertical pipeline runs single-task, single-turn workers: `codex exec` spawned by a script, and ChatGPT Pro chats with a fixed template plus a task bundle (target, cookbook, prior notes, and human ARC solutions). The horizontal pipeline runs multi-task sessions that push one new trick across similar tasks, guided by a **task clustering report**. The loop is: explore single tasks, analyse the traces to mine tricks, update the cookbook, exploit across clusters, repeat.

**Self-evolving prompts.** Chris's post adds a tournament on top. Several agents run four-hour "mini contests" scored on "the most total onnx LB score gain". Humans mentor mid-run and agents self-review. After three rounds, the best-performing agent is promoted to manager of the others and writes the new `cookbook.md`. The asset being selected is the agent's *context*, the accumulated understanding in its session, not its weights.

**Validation.** Locally they checked the given pairs plus ARC-GEN pairs, and for colour-agnostic tasks sometimes random inputs and colour permutations. Kaggle Agent also published an agent-written "honest audit" of their own 9538 submission before the rules changed, examining dynamic-shape and `Constant`-parameter loopholes. That is a good habit to steal: make the agent argue against its own score.

None of this is specific to ONNX: task notes and a trick store are the episodic and procedural memory of the [agent memory taxonomy](/blog/machine-learning/ai-agent/agent-memory-taxonomy), and a justified target is [agent output validation](/blog/machine-learning/ai-agent/agent-output-validation).

## 7. Ranks 2 to 10, solution by solution

### 2nd: neurogolf team (8243.89)

jacekwl, Yuichiro Hirano, Chan Kha Vu, Geremie Yeo and Jin Niu ran **independent pipelines on purpose**, so that a local optimum one pipeline cannot leave is one another never entered, and pooled candidates in a private leaderboard Space where the best per task wins.

Jacek used Claude Code to drive ChatGPT 5.5 Pro Extended, which solved harder tasks from scratch, with Codex for verification, risk checks and transfers. He started from Code Golf 2025 solutions, then **removed them as references**, because short code is not a small graph. His TECHNIQUES.md grew to about 50,000 lines. One trick uses fp32 **subnormal underflow** as a counting threshold inside a single `Einsum`; another uses ONNX's `RNN` with ReLU as a static recurrence, because `Loop` and `Scan` are banned (task 138, cost 2505 to 2300, about +0.085).

![fp32 underflow as a free counter: the product of n copies of 1e-10 stays nonzero up to n = 4 and becomes exactly 0 at n = 5, a step function that costs no extra parameters](/imgs/blogs/kaggle-neurogolf-2026-solutions-9.webp)

Geremie found Claude Code "gives up way too easily", moved to Codex 5.5 xhigh, then built a **Claude Code skill that drives ChatGPT in the browser** and downloads the ONNX. His prompts force a zero-memory `Einsum`, TRICKS.md entries auto-delete after 14 days unused, graphs over `Einsum`'s 52-variable limit are split around a tiny intermediate, and a 24/7 Codex session reorders operands for runtime. In the README's pipeline, Claude Code round-robins ChatGPT sessions of 30 to 90 minutes, harvests files named `task{NNN}_m{memory}_p{params}.onnx` and auto-submits them, across five lanes: cost-golf, compress-einsum, convert-to-0-memory-einsum, runtime and a daily bundle.

**What it bought.** 8243.89, 22.62 ahead of 3rd. What did not pay: brute-force search, and GPT 5.6 Sol Pro sessions that often ended in "Thinking Failed".

### 3rd: The Final Ensemble (8221.27)

Dieter (Christof Henkel), matheus, Fritz Cremer, Diana and Tony Li used **Codex** as the main optimiser, one task per worker, plus the **ChatGPT UI** with a fresh chat per task inside a Project that held the scorer rules, technique libraries, a corpus and "negative knowledge". In the last week about 70% of gains came from Codex and 30% from the UI.

Each run got a warm-start bundle: the task data, its ARC-GEN generator, the RE-ARC verifier, the 2025 Code Golf solution, the current ONNX with its builder and a per-tensor cost view, an exact cost target, previous promotions, rejected branches, and similar solved tasks. Before optimising anything, the agent had to **price three rewrites**: a direct implementation, a finite certificate, and a design that re-reads the input at the output. Each had to end in a prototype, a price, or a failing case.

History came in four kinds: a per-task JSONL history, an attempt ledger (accepted and rejected, with reasons), a retry state (do-not-repeat, leads, forced rewrites), and `negative_knowledge.md`. Their headline example is task 349, cut from cost 4,839 to 205 (16.516 to 19.677, +3.161) by combining ideas from five other tasks. The same technique moved task 367 by +3.094 with one prompt.

![Two validation patterns: 3rd place keeps only generated rows all ten top Code Golf programs agree on, and grouped leaderboard probes narrow a bundle to its two broken tasks in 12 submissions](/imgs/blogs/kaggle-neurogolf-2026-solutions-18.webp)

Their most original idea is **consensus validation**. Sample new ARC-GEN examples, run the **top-10 Code Golf 2025 programs** on them, and keep only the examples all ten reproduce. The result is a 2,000-example proxy for the hidden test, built from ten independent solvers rather than one generator you might have misread.

### 4th: M & H & M & N & M (8142.02)

mrmldjr, Maciej Sypetkowski, MaxChen303, hongan and Natalia Jaśkowska never name their LLM. They describe a system that turns agent output into data.

**What they did.** An asynchronous loop per task, many in parallel. Each prompt carries a task description with a reference algorithm, the current best ONNX with its cost profile, a scorer reference and the idiom system; the agent's tools are "evaluate" and "vote on or add an idiom". Hints target the bottleneck: rethink after a plateau, repair after a failure, optimise runtime when slow.

**How.** A **task registry** keeps every model version by hash with score, eval time and leaderboard status (unknown, correct, broken), and rejects known hazards such as a conv bias shorter than its output channels. Agents vote and comment on an **idiom catalogue**; misleading idioms get disabled, and each prompt sees only its task's comment plus a summary, keeping context small. The "ULP-collision finite-difference selector" (fp32 rounding collisions as an exact equality gate) carried 89 confirmations against 8 failures. Grouped leaderboard probes bisect out broken models (the probe figure under 3rd place), and the bundle was assembled as a knapsack under total eval time, since some one-parameter `Einsum` graphs take hours.

![The 4th-place bundle as 400 squares: 193 tasks are a single Einsum, 31 more a single other node, 176 multi-node; 9 tasks reach the perfect 25](/imgs/blogs/kaggle-neurogolf-2026-solutions-10.webp)

**What it bought.** Nine perfect 25s and 5,747 nodes across 400 tasks. Task 267 is one `Einsum` with a two-element fp32 tensor whose rounding cancels unwanted colour routes (cost 2, 24.307); task 053 is one parameter-free `LpPool` with negative padding acting as a row gather (cost 0, 25).

### 5th: claudex (8118.97)

Bình, Bửu Phạm Quốc, Phạm Ngọc Thiên Ân, Hai (Tom) Nguyen Thien and Otter split in two, and the split is the idea.

![claudex's two sub-teams each own 200 tasks and swap halves every one to two days, so every task gets a second team's fresh eyes](/imgs/blogs/kaggle-neurogolf-2026-solutions-11.webp)

**What they did.** Each sub-team ran a Codex stream and a web ChatGPT stream on 200 tasks, then **swapped ranges every one to two days** to escape local maxima, which still gained 10+ points in the final minutes. Only strict improvements were promoted; leaderboard zeros and timeouts went back as task-specific warnings, and attempt logs stopped Codex retrying failed operators.

**How.** The Codex prompt opens with a config block: ONNX and Runtime versions, current score and best source, scorer and validation commands, task JSON, the ARC-GEN generator and a **`target_base` of +0.1 to +0.5**; a **score-band operator library** suggests operators common at the task's score band. Their gate checks static I/O, no sparse initializers, shape inference, conv bias length, exact public JSON and **1,000 fresh ARC-GEN samples**, with singleton submissions for risky tasks. The author is candid that humans supplied most high-level insights; swapping halves bought the diversity the top 3 got from five pipelines.

### 6th: Slow and Steady (8067.63)

David Austin, M Sato, yash bhaskar, Paritosh Kumar Tripathi and cg reached about 7200 with Codex, Claude Code and Gemini, found most gains came from GPT 5.5, then made **ChatGPT Web** the workhorse and M Sato's rulebook (68 rules by the end) the backbone.

**How.** Every chat got a prompt ("Expert ONNX Golfer") plus a seven-file zip: the ARC-GEN generator, to be read *first* for invariants that license cheaper graphs; a mass-simulation helper; task JSON; the current ONNX ("at-floor claims expire"); scorer utilities; 163 usable ops with caveats; the rulebook. ChatGPT memory was off, which lengthened thinking. A runtime pass gave a fresh session the fast and the slow model and asked for speed.

![Task 110 under the 6th-place rulebook: cost 22,871 to 7,310 to 110, and the score climbing from 14.96 to 20.30 as intermediates disappear](/imgs/blogs/kaggle-neurogolf-2026-solutions-12.webp)

**What it bought.** Rule R36, "zero-intermediate networks", made task 110 one five-input `Einsum`: cost 22,871 to 7,310 to 110, +5.3 points on one task. Their regrets: over-reliance on ChatGPT Web, Pro sessions ending in "Thinking Failed", and not copying 1st's H-ARC references or 3rd's all-400-task context.

### 7th: kluges clueless (8048.16)

mudesteven, NIkita Chervov, Ivan Gevorkov, alexeyshmelev and noobanot; the writeup covers the pipeline of two members.

**What they did.** No metered API: 1 ChatGPT Pro and 10 Plus accounts, about USD 300 a month, so model volume was free and submissions the bottleneck. Copies of the ChatGPT desktop app, driven by Playwright, ran about **330 concurrent chats**, beside a Codex CLI fallback fleet, three algorithmic search engines and a competitor-model scraper.

**How.** Git is the blackboard: workers upload builders through ChatGPT's GitHub connector, a GitHub Action builds and checks them, and `instructions/CURRENT.md`, prepended to every prompt, steers every worker with one commit (about 24,371 launches, 19,038 builds, 14,771 commits). The gate drops any swap earning under 0.05 points per added second of runtime (one swap added 118 s for 0.036 points and killed a bundle). Their tricks: single-`Einsum` collapse in 136 of 400 models; `ConvTranspose` with the input as its own weight (task 326, cost 30 to 4); operand reordering (task 294, 39 s to 0.07 s).

![kluges clueless measured what an LLM's claim is worth: one round claimed +12.49 and delivered +6.49, about 29% of claimed gains were realised overall, and a clean local batch lost about 20% to hidden overfits](/imgs/blogs/kaggle-neurogolf-2026-solutions-13.webp)

**What it measured.** The biggest jumps were the merger (+83.99) and two GPT 5.6 Sol High passes (+43.20, +33.17). The lasting contribution is honesty: LLM-claimed gains realised at about 29%, and search engines that plateaued at about +1.5 points but seeded stuck agents.

### 8th: Pavel & CroDoc (8038.62)

Two people who deliberately did *not* split tasks: both worked the same tasks with different prompts and merged by verified score.

![CroDoc's two-tier memory: a 200-line MEMORY.md every session loads, and a searchable archive behind it that is periodically de-duplicated](/imgs/blogs/kaggle-neurogolf-2026-solutions-14.webp)

**CroDoc** gave coding-agent sessions the examples, current ONNX and builder, task history and shared notes, with two-tier memory: `MEMORY.md` (about 200 lines, loaded every session) and a searchable archive. Gains came from representation changes, "recompute instead of store", and ending with an op that writes to the output (273 of 400 models end in `Einsum`). From-scratch re-solves failed; a major rewrite *while showing the current model and notes* worked.

**Pavel** ran about two months of an autonomous **Codex CLI** pipeline (recipes framed several ways, an append-only `ideas_pool.jsonl`, agents reaching a validated solution database only through a submit API) to low gold, then 25 manual GPT 5.5 Pro sessions to about 7880, 3rd at the time. His prompt: "Other people achieved [current]+1.0. Achieve it as well." Runtime bit them: the best local set, 8041.20, missed the time limit.

### 9th: Timeout exceeded : ( (Yiheng Wang, solo, 8028.25)

Yiheng adapted FuunAgent's Code Golf 2025 design (parallel Codex, verification, structured prompts) and built the system before chasing score; after the May 6 reset he held **1st for about 15 days**.

![Yiheng's three-file task unit: the ONNX, its builder and its memory note are promoted together only when strictly cheaper, otherwise all three are restored; a five-day unattended run gained 59.77 with zero regressions](/imgs/blogs/kaggle-neurogolf-2026-solutions-15.webp)

**How.** The unit of work is three files: `taskNNN.onnx`, its builder, and a memory note (rule, architecture, cost history, hidden-test risks), plus the Code Golf 2025 winning program as an alternative description. A scheduler keeps one persistent Codex session per task (`codex exec`, then `codex exec resume`) and runs each attempt as a transaction: back up, experiment, validate, promote only if strictly cheaper, else restore. After a wave he compares expected with observed online gain, bisects with differential submissions, and only then merges confirmed tricks into `docs/tricks.md`.

**What it bought.** A five-day unattended run on vacation: 7516.01 to 7575.78, 271 models changed, 0 regressions. For open-ended architecture search, ChatGPT Pro "consistently outperformed" Codex xhigh. Showcase: task 001 as one 226-operand `Einsum`, cost 98.

### 10th: Kimura@SeSDA & OverfitOracle (8025.82)

jazivxt, Ryuhki Kimura, OverfitOracle, hwe owe and SOLID ACE posted a stub with a diagram and a promise of more. Two stated keys: letting the model access its own memory ("memory-based reconstruction"), and analysing the evaluator's error handling. They bisected by score discrepancies of 200, 100 and 50 points, then had **Claude** exhaustively search subset combinations below 50 and cross-check them against tasks already known to fail, the same probe logic as the probe figure under 3rd place. Kimura's comment says the team found three competition bugs. The rest of the thread is an internal dispute about contributions, so this is all the method detail there is.

## 8. Ranks 11 to 20

Three teams below the top 10 published, and each adds one idea.

**KOKOROMI (14th, 8012.12)** joined about 40 days out. Their autonomous Claude plus Codex harness made under 10 points a day, so they switched to **one task per ChatGPT Web chat** (about 7,780, then 7,878.26, then about 8,000 after revisiting "saturated" tasks). Lessons were **rewritten as constraints** in the task note, because verbatim history anchored the model, and each chat asked for three candidates: safe, maximum-cut, unconventional. Task 305 went from 19.1449 to 22.6974 (cost 10).

**Fususu (17th, solo, 7994.76)** joined with 21 days left. When Claude declared hard tasks "already optimal", explaining one "like I was seven" cracked it, so he wrote rules for 250+ tasks in seven-year-old language and ran up to 64 concurrent agents (330,924 candidate models in three weeks). An `rm -rf *` six days out deleted everything; he rebuilt in a day.

**robga (19th, solo, 7958.58)** had ChatGPT Pro reason only about memory representations and Codex lower them to ONNX, and found exact-cancellation `Einsum` solutions give 0 on Kaggle's x86 but residues around 1e-11 on ARM.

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

**Competition**

- [NeuroGolf 2026, overview](https://www.kaggle.com/competitions/neurogolf-2026)
- Metric update and negative-memory exploit: [693711](https://www.kaggle.com/competitions/neurogolf-2026/discussion/693711), [693247](https://www.kaggle.com/competitions/neurogolf-2026/discussion/693247)
- Agent-found loopholes: [696365](https://www.kaggle.com/competitions/neurogolf-2026/discussion/696365), [696377](https://www.kaggle.com/competitions/neurogolf-2026/discussion/696377); [honest audit (694772)](https://www.kaggle.com/competitions/neurogolf-2026/discussion/694772)
- Forum tooling: [704942](https://www.kaggle.com/competitions/neurogolf-2026/discussion/704942), [717854](https://www.kaggle.com/competitions/neurogolf-2026/discussion/717854), [708377](https://www.kaggle.com/competitions/neurogolf-2026/discussion/708377)
- Integrity and board movement: [729721](https://www.kaggle.com/competitions/neurogolf-2026/discussion/729721), [727985](https://www.kaggle.com/competitions/neurogolf-2026/discussion/727985), [726658](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726658), [724778](https://www.kaggle.com/competitions/neurogolf-2026/discussion/724778), [726541](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726541)

**Writeups by rank**

- 1st, Kaggle Agent: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/1st-place-kaggle-agent); [pipeline](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726799); [prompts](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726883)
- 2nd, neurogolf team: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/work-in-progress-2nd-place-neurogolf-team)
- 3rd, The Final Ensemble: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup)
- 4th, M & H & M & N & M: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup)
- 5th, claudex: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/6th-place-solution-claudex)
- 6th, Slow and Steady: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady)
- 7th, kluges clueless: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft)
- 8th, Pavel & CroDoc: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-gold-pavel-and-crodoc)
- 9th, Timeout exceeded : (: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution)
- 10th, Kimura@SeSDA & OverfitOracle: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/11th-place-solution)
- 14th, KOKOROMI: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/14th-place-writeup)
- 17th, Fususu: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/i-deleted-my-entire-project-6-days-before-the-dead)
- 19th, robga: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/21st-place-solution-representation-collapse)

**Writeups beyond the top 20**

- 22nd, doge: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/25th-place-solution-documenting-12-days-of-grind)
- 26th (title), team writeup: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/neurogolf-26th-place-solution-writeup)
- 34th, Bobber Cheng: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/38th-place-solo-213-hours-of-autonomous-multi-mod)
- 36th, Rundong Hua: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/neurogolf-as-program-synthesis-a-guarded-agent-lo)
- 37th, Akira Imae: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/37th-place-silver-solo-the-improvement-loop)
- 71st, JB Bryant: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/71st-place-solo-silver-a-multi-armed-banditins)
- 78th, Will Rice: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/78th-place-a-week-long-autonomous-agent-campaign)
- 143rd, Keisuke Ueda: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/155th-place-what-i-learned-about-managing-ai-codi)
- 156th, Goldian: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/the-file-did-not-change-but-the-score-fell-17-61)
- 159th, Emre Cirak: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/from-arc-rules-to-tiny-onnx-graphs-our-neurogolf)
- 180th, Cacinie: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/neurogolf-2026-onnx-graph-optimization-and-valida)
- 181st, Boltuzamaki: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/196th-place-solution-chatgpt-please-rest-now)
- 185th, janson: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/solution7438)
- 196th, Xman: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/building-an-400-onnx-tasks-automation-factory)
- 204th, Zihe Henry Zhang: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/the-last-2-hours-a-solo-bronze-from-a-two-tier-ag)
- 285th, kokinnwakashuu: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/301st-place-solution-for-the-2026-neurogolf-champi)

**Code**

- [2nd place repo, neurogolf team (GitHub)](https://github.com/bogoconic1/neurogolf-2026-2nd-place-solution)
- [5th place repo, claudex (GitHub)](https://github.com/PNTAN17/neurogolf)
- [8th place repo, CroDoc (GitHub)](https://github.com/CroDoc/neurogolf-2026)
- [8th place repo, Pavel Savchenkov (GitHub)](https://github.com/PavelSavchenkov/kaggle-golf-8th-place-neurogolf-2026)

**Papers and other sources**

- [Kaggle Agent dashboard](https://daxiongshu.github.io/kaggle-agent-neurogolf-2026/)
