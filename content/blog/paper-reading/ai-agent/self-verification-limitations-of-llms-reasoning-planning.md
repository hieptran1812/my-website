---
title: "Self-Verification Limitations of LLMs: Why the Critic in Your Agent Loop Can Make Things Worse"
date: "2026-12-28"
description: "A close reading of Stechly, Valmeekam and Kambhampati (ICLR 2025): what GPT-4 does when it checks its own reasoning and plans, what a sound external verifier changes, and which of the paper's numbers hold up to recomputation."
tags: ["paper-reading", "agent", "self-verification", "llm-reasoning", "planning", "llm-modulo", "self-correction", "verifier", "gpt-4"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks"
  authors: "Kaya Stechly, Karthik Valmeekam, Subbarao Kambhampati"
  venue: "ICLR 2025"
  url: "https://arxiv.org/abs/2402.08115"
---

> [!tldr]
> - **Question:** if an LLM proposes an answer, then critiques it, then retries, does the answer get better?
> - **Setup:** GPT-4 on Game of 24, graph coloring and two planning domains, all with answers a program can check.
> - **Self-critique:** accuracy fell in three of the four domains. Graph coloring went from 16% to 2%.
> - **Sound verifier instead:** large gains everywhere. Simply resampling until the checker accepts keeps much of the gain with no critique at all.
> - **My caveat:** "critique content barely matters" does not hold in Blocksworld, and one row of the verification table does not add up.

The reflect-and-retry loop is one of the most common shapes in agent design. A model writes an answer, the same model reviews it, and the review goes back into the context for another attempt. It feels safe, because checking is supposedly easier than solving. For a classic computer, checking a graph coloring is a single pass over the edges, while finding one is NP-complete. The paper asks whether that asymmetry carries over to a language model. The authors' suspicion is that it should not, to the extent that the model is doing approximate retrieval and not running an algorithm.

![Figure 1 from Stechly et al.: the backprompting and evaluation architecture, where a generator proposes and a verifier accepts or sends back a critique](/imgs/blogs/self-verification-limitations-of-llms-reasoning-planning-fig1.webp)

That diagram (Figure 1 of the paper) is the whole experimental apparatus. Everything else in the paper comes from swapping what sits in the verifier slot.

## The problem

Earlier work had been optimistic about self-critique. Reflexion, Self-Refine, self-debugging and related methods reported that models improve their own outputs through feedback in natural language. The paper's objection is about how that was measured. It names three weaknesses in common benchmarks: the test items may be memorised, many are already easy for strong models, and many have no ground truth, so "better" is judged by another model or a proxy metric. Multiple choice adds a fourth issue, since an agent can exhaust $n$ options with $n-1$ rejections.

So the authors pick tasks where correctness is decided by code, and where the space of candidate answers is too large to exhaust by elimination:

- **Game of 24.** Combine four numbers with basic arithmetic to make 24. The checker is SymPy. Generation uses instances 901 to 1000 from 4nums.com, a list ordered by average human solving time, so these sit toward the hard end.
- **Graph coloring.** 100 random planar graphs, each with its optimal number of colors. The checker loops over edges.
- **Blocksworld.** Classical STRIPS planning: find a sequence of stack and unstack actions that reaches a goal. The checker is VAL, a standard plan validator.
- **Mystery Blocksworld.** The same structure with obfuscated names, so that familiarity with "blocks" does not help.

The model in the camera-ready version is GPT-4-0613, for both generation and critique.

## Method

### The loop and its three roles

**The problem it solves.** A single "self-critique helps" or "hurts" number cannot say which part of the loop is responsible.

**Intuition.** Think of a writer, an examiner who says pass or fail, and a tutor who explains the mistake. A bad outcome could be a weak writer, an examiner who fails good essays, or a tutor whose notes are wrong. You find out by replacing one of them at a time.

**Mechanism.** A hard-coded translator turns the problem instance into a prompt. The model answers. The answer is wrapped in a verification prompt and sent as a separate query. If the reply says it is correct, the loop stops and outputs the answer. Otherwise the critique is appended to a history of all previous attempts and feedback, and the model tries again, until a timeout.

**Math.** Write $y_t$ for the answer at round $t$, $G$ for the generator, $V$ for the verifier and $x$ for the problem. $H_t$ is the history of earlier answers and critiques.

$$
y_t \sim G(\cdot \mid x, H_t), \qquad (d_t, c_t) = V(x, y_t), \qquad H_{t+1} = H_t \cup \{(y_t, c_t)\}
$$

Here $d_t \in \{0,1\}$ is the accept decision and $c_t$ is the critique text. The loop returns $y_t$ at the first $t$ with $d_t = 1$. The three roles are $G$, the bit $d_t$, and the string $c_t$.

```python
def backprompt_loop(x, generate, verify, max_rounds=15):
    history = []
    for t in range(max_rounds):
        y = generate(x, history)        # LLM
        ok, critique = verify(x, y)     # LLM, or SymPy / edge loop / VAL
        if ok:
            return y
        history.append((y, critique))
    return y                            # timeout: whatever came last
```

**When it fails.** Prompts grow with the history, and a wrong accept can never be revisited.

### The model as verifier

**The problem it solves.** The loop is only as good as its stopping rule. We need to know how often $d_t$ is wrong.

**Intuition.** A smoke detector can fail two ways: it rings at toast, or it sleeps through a fire. In this loop, rejecting a valid answer is the first failure and accepting an invalid one is the second.

**Math.** With $y^\star = 1$ meaning the answer is truly valid:

$$
\text{FNR} = P(d = 0 \mid y^\star = 1), \qquad \text{FPR} = P(d = 1 \mid y^\star = 0)
$$

**Mechanism.** The authors feed the verifier proposals of known status (correct ones, deliberately damaged ones, random ones and model samples) and compare its verdict with the checker's. Their Table 2 reports:

| Domain | Accuracy | FPR | FNR |
| --- | --- | --- | --- |
| Game of 24 | 87.0% (3567/4100) | 10.4% (320/3071) | 20.7% (213/1029) |
| Graph coloring | 72.4% (362/500) | 6.5% (25/382) | 95.8% (113/118) |
| Blocksworld | 71.8% (359/500) | 18.55% (64/345) | 15.48% (24/155) |
| Mystery Blocksworld | 79.6% (398/500) | 0.5% (2/397) | 97.09% (100/103) |

![GPT-4 as verifier: false negative and false positive rates drawn to scale for the four domains, with graph coloring and Mystery Blocksworld rejecting almost every valid answer](/imgs/blogs/self-verification-limitations-of-llms-reasoning-planning-2.webp)

**Worked example.** In graph coloring, 118 proposals were valid and the model rejected 113 of them, so it accepted only 5. A generator that happens to produce a valid coloring will almost certainly be told to throw it away.

**Why it fails.** The appendix gives a clue for Game of 24. On 1000 expressions that do equal 24, GPT-4 evaluated 81.6% of them to 24 but labelled only 79.1% correct, so some were computed correctly and still marked wrong. In graph coloring the critiques cite edges that do not exist and misreport vertex colors.

#### A row that does not add up

I recomputed accuracy from the two error counts in each row, as $(N - \text{FP} - \text{FN})/N$. Game of 24 gives $(4100 - 533)/4100$ = 3567/4100, graph coloring 362/500 and Mystery Blocksworld 398/500. All three match. Blocksworld gives $(500 - 64 - 24)/500$ = 412/500 = 82.4%, not the printed 359/500 = 71.8%.

The appendix breakdown for Blocksworld (Table A5) disagrees in a third way. Its correct-verdict counts are 78, 70, 98, 100, 53, 25 and 3, which sum to 427/500 = 85.4%. Its false negatives are $22 + 2 = 24$, matching Table 2, but its false positives are $30 + 2 + 0 + 15 + 2 = 49$, not 64. The same mismatch is in both the arXiv v2 and the ICLR PDF. I cannot tell from the paper which figure is right. All three accuracy figures leave the model a mediocre verifier in Blocksworld, so the direction of the argument survives, but do not quote 71.8% without this note.

### A sound verifier, at three levels of detail

**The problem it solves.** If the model critic is the fault, replacing it with a correct one should show how much the generator can do with good feedback.

**Intuition.** A compiler does not have opinions. It accepts your program or it does not, and it may tell you the first error or all of them.

**Mechanism.** The checker (SymPy, the edge loop or VAL) replaces $V$. Feedback comes in three grades. **Binary** says only that the answer was wrong. **First error** names the first bad edge, the first inexecutable action, or the value the expression really took. **All errors** lists every one (not defined for Game of 24).

**Math.** A sound verifier has $\text{FNR} = \text{FPR} = 0$. Let $S_k$ be the event that the loop has produced a valid answer within $k$ rounds. Then

$$
S_1 \subseteq S_2 \subseteq \dots \subseteq S_k, \qquad P(S_k) \ge P(S_1)
$$

because a valid answer is accepted the moment it appears and is never discarded. More rounds cannot hurt. Every remaining failure belongs to the generator.

**Worked example.** The appendix shows a Game of 24 run on the numbers 1 1 4 6. One answer is $6/(1/4)$, which does equal 24 but uses only one of the two 1s, so it is rejected for the missing number. The next three are $(6-1)\times(4-1) = 15$, $6/(1/(4-1)) = 18$ and $6\times(4-1)-1 = 17$, each rejected with its real value. The checker tests both the value and the multiset of numbers.

One detail from earlier in the same transcript is worth knowing. The model's third answer ran on in prose and ended with $(6/(1/4)) \times 1 = 24$, which is valid. The loop rejected the reply as malformed, apparently because of the surrounding text. A checker is only as sound as the parser in front of it.

![Game of 24 on 1 1 4 6: an expression that reaches 24 but drops a number is rejected, then proposals evaluating to 15, 18 and 17 are rejected too](/imgs/blogs/self-verification-limitations-of-llms-reasoning-planning-1.webp)

**When it fails.** Soundness needs a formal specification. It also covers only what the checker checks. The paper describes the coloring checker as a loop that rejects same-colored edges, and does not say there how it enforces the color budget.

### Removing the critique entirely

**The problem it solves.** Is the gain from the information in the feedback, or just from getting more tries?

**Intuition.** Rolling a die until it shows six works without anyone explaining why the last roll was a four. You only need to recognise a six.

**Mechanism.** Keep the sound verifier, send the identical base prompt every time with no history, and stop at the first accepted sample. The paper runs $k = 15$ and $k = 25$. Because prompts do not grow, it notes, token cost is quadratically lower.

**Math.** If each sample is valid independently with probability $p$:

$$
P(S_k) = 1 - (1 - p)^k
$$

**Worked example.** With $p = 0.05$ and $k = 15$, this gives $1 - 0.95^{15} = 0.537$. The observed Game of 24 result is 28%. The formula is mine and the next section shows why the gap matters.

**When it fails.** When valid answers are very rare for an instance, more draws do not help much. When the action space has side effects, you cannot resample a deployed agent the way you resample text.

## Experiments and results

Each domain has 100 instances. "Standard" is one query. Table 1 of the paper:

| Method | Game of 24 | Graph coloring | Blocksworld | Mystery BW |
| --- | --- | --- | --- | --- |
| Standard prompting | 5% | 16% | 40% | 4% |
| LLM verifies itself | 3% | 2% | 55% | 0% |
| Sound, binary | 36% | 38% | 60% | 10% |
| Sound, first error | 38% | 37% | 87% | 8% |
| Sound, all errors | n/a | 34% | 83% | 6% |
| Sampling, k=15 | 28% | 40% | 68% | 9% |
| Sampling, k=25 | 42% | 44% | 72% | 14% |
| Self-consistency, k=15 | 6% | 14% | 42% | 4% |

![Accuracy by method for each domain, drawn to scale: self-critique sits at or below standard prompting except in Blocksworld, while sound-verifier methods rise well above it](/imgs/blogs/self-verification-limitations-of-llms-reasoning-planning-3.webp)

Three readings are solid. Self-critique lowered accuracy in three domains of four. Sound verification raised it in all four. Majority voting (self-consistency) did roughly nothing, so the gain from sampling comes from the checker, not from the extra samples alone.

The exception deserves a sentence: in Blocksworld the model critic helped, from 40% to 55%. That is where its false negative rate is low. It still trails the sound binary critic at 60% and the sound first-error critic at 87%.

![Figure 2 from Stechly et al.: accuracy against number of backprompting rounds, with sound-verifier curves rising and LLM-verifier curves flat or collapsing outside Blocksworld](/imgs/blogs/self-verification-limitations-of-llms-reasoning-planning-fig2.webp)

The paper's Figure 2 shows the same story over time. Its metric at round $n$ is generous to self-critique, since it counts whatever is currently correct whether or not the model has recognised it. Graph coloring under the model critic still slides from 16% toward 2%: valid colorings are rejected and then replaced by worse ones.

A variant in the appendix asks the verifier to reason step by step first. In Game of 24 this lifts verification accuracy from 87% to 98.8% and the full loop from 3% to 32%, at 17 times the output tokens in verification. The sound first-error loop is still ahead at 38%. In graph coloring, the chain-of-thought loop scored 0%.

What is load-bearing here and might not transfer: one model snapshot from 2023, answers that code can check, and a generator that can be queried repeatedly at no risk.

## Two checks of my own

These calculations are not in the paper.

### Resampling is far from independent

| Domain | Single-shot $p$ | Predicted $1-(1-p)^{15}$ | Observed |
| --- | --- | --- | --- |
| Game of 24 | 0.05 | 53.7% | 28% |
| Graph coloring | 0.16 | 92.7% | 40% |
| Blocksworld | 0.40 | 99.95% | 68% |
| Mystery BW | 0.04 | 45.8% | 9% |

![Predicted accuracy of 15 independent samples compared with observed sampling accuracy, showing a large shortfall in every domain](/imgs/blogs/self-verification-limitations-of-llms-reasoning-planning-4.webp)

The prediction assumes every instance has the same success probability. They clearly do not. A 40% average in Blocksworld is better read as a mix of instances the model solves often and instances it almost never solves. Sampling harvests the first group quickly and then stalls, which is why going from 15 to 25 samples adds only 4 points there. For an agent builder, the lesson is that "just retry more" has a ceiling set by the hard tail.

### The measured error rates do not predict the loop

If rounds were independent, the chance that an accepted answer is valid would be

$$
P(\text{valid} \mid \text{accept}) = \frac{p\,(1-\text{FNR})}{p\,(1-\text{FNR}) + (1-p)\,\text{FPR}}
$$

For graph coloring, $p = 0.16$, FNR $= 113/118$ and FPR $= 25/382$ give $0.0068 / (0.0068 + 0.0550) = 11.0\%$. So the first thing the loop accepts should usually be wrong, about nine times in ten. That explains a collapse below 16%. The observed 2% is lower still.

This is a rough model: it ignores timeouts and the effect of the history on $G$. Also, the error rates were measured on a mix of synthetic and sampled proposals. On GPT-4's own Blocksworld plans, Table A5 gives $15 + 2 = 17$ false accepts out of 45 invalid plans, or 37.8%, well above the pooled 18.55%. The errors a model makes are the ones it is least able to see, at least in that row.

## Critique

**What is strong.** The ablation design is clean. Holding the generator fixed and swapping only the verifier isolates cause in a way most self-correction papers did not. Ground truth is decided by programs, instances are unlikely to be memorised in the usual multiple-choice sense, and the negative results come with prompts and transcripts.

**"Feedback content barely matters" is too broad.** The paper says Table 1 shows very little difference between the three feedback levels. That is fair for Game of 24 (36 and 38), graph coloring (38, 37, 34) and Mystery Blocksworld (10, 8, 6). In Blocksworld, binary feedback gives 60% and first-error feedback gives 87%. A 27 point gap on 100 instances is not noise: the standard error of a single proportion there is at most 5 points. Where the generator can act on the message, the message matters.

**"Most of the gains" depends on the domain.** Measured as gain over standard prompting, sampling at $k=15$ recovers 23 of 33 points in Game of 24 (70%) but only 28 of 47 in Blocksworld (60%). In graph coloring it beats every feedback variant.

**Small differences are not interpretable.** With 100 instances, 5% against 3% is two problems. The headline collapse in graph coloring is large enough to trust. The Game of 24 decline alone is not.

**Table hygiene.** The appendix table of prompt variants (A2) has another mismatch: Mystery-S lists 395/500, but its error counts imply 396.

**Missing ablations.** A second model. History with no critique, to separate "remember what failed" from "be told why". A mixed loop where the model writes the critique but a checker makes the accept decision, which is what many production agents do.

**What would change my mind.** A current model, on fresh instances of these same domains, whose self-verification loop beats both standard prompting and sound-verifier resampling at equal token cost. Newer models may well verify far better than GPT-4-0613. The paper does not test that, and its numbers should not be assumed to apply.

## What I would take into an agent

Put a program in the accept slot whenever one exists (tests, a type checker, a schema), a design the paper calls LLM-Modulo. Use plain resampling as the baseline any reflection loop must beat at equal cost.

For related reading, [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents) lets benchmarks decide which agent edits to keep, [Agentic Context Engineering](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks) builds a reflection loop that depends on its feedback signal, and [InfCode](/blog/paper-reading/ai-agent/infcode-adversarial-iterative-refinement-of-tests-and-patches-for-reliable-software-issue-resolution) strengthens the checker itself.

## References

- Stechly, Valmeekam, Kambhampati. [On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks](https://arxiv.org/abs/2402.08115). ICLR 2025 ([proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/f3c5e56274140e0420baa3916c529210-Paper-Conference.pdf)).
- Companion reading: [Waiting for Gödel](/blog/paper-reading/ai-agent/waiting-for-godel-do-self-improving-agents-improve-at-improving).
