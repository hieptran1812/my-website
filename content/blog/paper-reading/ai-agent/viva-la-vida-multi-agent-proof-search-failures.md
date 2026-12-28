---
title: "Viva La Vida: When the Verifiers and the Lemma Library Are Also Language Models"
date: "2026-12-28"
description: "Three supervision failures in a multi-agent prover working on an open problem, checked against the released traces: a verifier that often could not answer, split verdicts, and critiques stored as lemmas."
tags: ["paper-reading", "agent", "multi-agent-systems", "theorem-proving", "llm-as-a-judge", "verification", "agent-memory", "observability"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Viva La Vida: Verification and Accumulation Failures in Multi-Agent Proof Search"
  authors: "Benji Xu, Ken Zheng, Noah Han"
  venue: "NeurIPS 2026 MATH-AI workshop poster (arXiv v1, 4 Oct 2026)"
  url: "https://arxiv.org/abs/2610.04829"
---

> [!tldr]
> - **What it is.** A post-mortem of an agentic prover aimed at an open coding-theory problem, run three times for 186 hours and \$5,694, with every model call traced.
> - **Failure 1.** A three-model verifier needed unanimity and counted a crashed or unparseable verifier as a rejection. In 10 of 12 verification events, approval was impossible.
> - **Failure 2.** One verifier approved three claimed solutions that another rejected.
> - **Failure 3.** The lemma extractor mined rejection reviews too. 24 of 93 lemmas (26%) came from the review channel.
> - **What my recount adds.** The released traces reproduce the headline counts, but only one of the three split verdicts happened while all three verifiers were actually answering.
> - **Status.** A four-page workshop paper: the PDF carries the footer of the 6th MATH-AI workshop at NeurIPS 2026, and [neurips.cc lists it as a poster](https://neurips.cc/virtual/2026/168487). Treat it as early work, not as a main-conference result.

## The problem: no proof checker to fall back on

An agentic prover is a language model in a loop: it proposes a proof, gets feedback, stores what looked useful, and tries again. On benchmark problems, a proof assistant such as Lean can check each candidate, so "what do we keep?" has a clean answer.

On an open problem that is often not true. The relevant mathematics may not be formalized, and nobody knows the answer. So both jobs, **verification** (is this proof right?) and **accumulation** (what goes into memory?), fall to other language models. [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search) is the contrasting design, where a formal checker is the gate.

The target here is the optimal erasure resilience ratio $\alpha^\star$ of binary interactive error-correcting codes. Alice holds a message, Bob learns it by exchanging bits with her, and an adversary erases part of the traffic in both directions. $\alpha^\star$ is the largest erased fraction some code can survive. According to the paper, a construction reaching $3/5$ is known, $2/3$ is known to be impossible, and the exact value between them is open.

The authors are explicit that the paper is not about $\alpha^\star$. It is about what their gates did.

The paper contributes a traced account of three runs (51,754 observations, meaning trace spans, of which 17,553 are model generations), one result for each failure above, and a release of traces, library artifacts and scripts at [kenzhengjk/viva-la-vida](https://github.com/kenzhengjk/viva-la-vida).

## The system: three gates

![Figure 1 from Xu, Zheng and Han (2026): the Viva La Vida loop, with three gates and the review-to-extractor edge drawn in red](/imgs/blogs/viva-la-vida-multi-agent-proof-search-failures-fig1.webp)

Read Figure 1 along its middle row. A stateful prover emits a proof attempt. A coordinator asks only whether the attempt *claims* to be complete. If it does, an ensemble of GPT-5.4, Claude Opus 4.7 and Gemini 3.1 Pro judges it, and all three must approve. Above that row, a lemma extractor reads both the attempts and the reviews, and feeds a shared vector-store library that later provers query. The prover can also fork itself or spawn sub-provers, up to a configured depth.

![Figure 2 from Xu, Zheng and Han (2026): the pipeline written as an algorithm, with fail-closed verification in step 4 and intake of proofs and reviews in step 7](/imgs/blogs/viva-la-vida-multi-agent-proof-search-failures-fig2.webp)

Two lines of Figure 2 carry the whole paper. Step 4 turns errors into `approved = False`. Step 7 sends reviews through the same intake as proofs.

| Prover backbone | Hours | Cost | Generations | Coordinator judgements | Reached verifier |
| --- | --- | --- | --- | --- | --- |
| GPT-5.4 | 91.3 | \$3,517 | 11,743 | 10 | 0 |
| Gemini 3.1 Pro | 81.4 | \$1,947 | 4,929 | 12 | 10 |
| Claude Opus 4.7 | 13.9 | \$229 | 881 | 15 | 2 |
| Total | 186.6 | \$5,694 | 17,553 | 37 | 12 |

These are the paper's Table 1 values. The columns sum correctly; the three rounded costs add to 5,693, and the unrounded costs in the released results add to 5,693.84, which rounds to the reported total. Note that the GPT run took 62% of the money and never sent a single attempt to the verifier.

## Failure 1: a gate that could not open

**The problem it solves.** An ensemble exists to stop one gullible judge from passing a bad proof. Handling errors by rejecting exists to stop a crash from passing one. Each choice is sensible.

**The intuition.** Picture a vault that needs three keys, where a jammed lock counts as "key holder said no". The vault is very safe against thieves. It is also closed to its owner, and the log shows the same entry as a normal refusal.

**The mechanism.** Each verifier $m$ returns a verdict. A parse failure, an API error or turn-limit exhaustion is written into the same review record as a mathematical rejection. The aggregate is a logical AND.

**The math.** Let $v_m \in \{0,1\}$ be 1 if verifier $m$ returned a usable judgement, and $s_m \in \{0,1\}$ be 1 if that judgement was "approve". The pipeline computes

$$
\text{accept} \;=\; \bigwedge_{m \in \{\text{GPT, Claude, Gemini}\}} a_m, \qquad a_m \;=\; v_m \wedge s_m .
$$

Since $a_m$ can only be true when $v_m$ is, the chance of acceptance is capped by the chance that everyone answers, whatever the proof says:

$$
P(\text{accept}) \;\le\; P\Big(\bigwedge_m v_m = 1\Big) \;=\; \frac{2}{12} \approx 0.167 .
$$

The right-hand value is the observed frequency in these 12 events, not an estimate of any model's general reliability. It comes entirely from Claude: 10 of its 12 reviews were not judgements (8 "no parsed output", 2 API errors). So 10 of 12 events, or 83%, were vetoed before any mathematics was weighed.

**The worked instance.** The grid below is my replay of the released trace payloads, one column per verification event.

![Grid of twelve verification events by three verifiers: GPT rejects all twelve, Claude returns no verdict in ten, Gemini approves events two, three and five](/imgs/blogs/viva-la-vida-multi-agent-proof-search-failures-1.webp)

Look at the top row first. GPT rejected all 12. That means the Claude outage, serious as it is, **changed no outcome in this data**: with a perfectly working Claude, every attempt would still have failed unanimity. The damage is that a correct proof *would* have been thrown away, silently, and nobody watching the run output could tell.

**When it fails, and the fix.** The authors suggest keeping abstention and rejection as distinct values and surfacing an aggregate containing an abstention as an error, immediately. Here is that idea as code. It is my sketch, not from their repository.

```python
from dataclasses import dataclass
from enum import Enum

class Verdict(Enum):
    APPROVE = "approve"
    REJECT = "reject"
    ABSTAIN = "abstain"   # API error, parse failure, turn limit

@dataclass
class Review:
    model: str
    verdict: Verdict
    reasons: str

def aggregate(reviews: list[Review], expected: set[str]) -> str:
    answered = {r.model for r in reviews if r.verdict is not Verdict.ABSTAIN}
    if any(r.verdict is Verdict.REJECT for r in reviews):
        outcome = "rejected"          # a real objection is enough
    elif answered != expected:
        outcome = "unverified"        # neither accepted nor refuted
    else:
        outcome = "accepted"
    missing = expected - answered
    if missing:
        print(f"ALERT verifier abstained: {sorted(missing)}")
    return outcome
```

Note that the alert fires even when the outcome is "rejected". An alert that fired only for blocked acceptances would have stayed quiet for all 12 events here, because GPT rejected each one.

The same silent-guard pattern appears in recursion. The configured depth cap is 5. The GPT run respected it, the Claude run reached depth 8, and the Gemini run reached depth 108, which is more than 21 times the cap.

## Failure 2: the judges disagreed about an open problem

**The problem it solves.** A single model judge can be confidently wrong, and on an open problem no reference answer exists to catch it.

**The intuition.** A second referee is useful mainly when they see differently from the first.

**The mechanism and the finding.** In three events Gemini approved an attempt that GPT rejected. All three claimed $\alpha^\star = 2/3$. One approval called the proof "mathematically rigorous, complete, and elegantly resolves the open problem". No other verifier approved anything. A system with Gemini as its only judge would have announced a solution three times in 12 tries, or 25%.

**The math, as a replay.** Write $n_{+}$ and $n_{-}$ for the number of approvals and rejections in an event. Different aggregation rules are different predicates on those counts:

$$
\text{any: } n_{+} \ge 1, \qquad \text{majority of all three: } n_{+} \ge 2, \qquad \text{unanimity: } n_{+} = 3 .
$$

I applied several rules to the released verdicts. This table is my computation.

| Rule | Attempts accepted out of 12 |
| --- | --- |
| Gemini alone | 3 |
| Any verifier approves | 3 |
| Drop abstainers, accept on a tie or better | 2 |
| Drop abstainers, require a strict majority | 0 |
| Two of three, abstention counts as "no" | 0 |
| Unanimity (as built) | 0 |
| GPT alone | 0 |

The third row matters for anyone implementing the fix above. In events 2 and 5 Claude gave no verdict, leaving Gemini against GPT, one to one. A rule that drops abstainers and breaks ties in favor of approval would have announced two solutions. **Abstention must not shrink the quorum.**

**Where the paper's wording goes too far.** The abstract says that "when the ensemble did function", one verifier approved three attempts that GPT rejected. The paper's own counts rule that out: 10 of 12 events had a dead verifier, so only 2 had a functioning ensemble, and three splits cannot fit into two events. The traces settle it. The functioning events are 3 and 6. Only event 3 is a split. The other two splits, events 2 and 5, happened while Claude was returning nothing.

The disagreement itself is real and the safety argument survives. It is a disagreement between two models, though, not evidence about a working three-model ensemble.

**When it fails.** All three splits were on attempts written by the Gemini prover (3 of its 10, against 0 of the 2 Claude-written ones). So "Gemini is credulous" and "Gemini is lenient toward text in its own style" cannot be separated here, and two Claude-written attempts are far too few to try. GPT approved nothing at all, so this data also cannot show that GPT *discriminates*. A verifier that always says no would have produced the same column. [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting) covers what aggregation rules can and cannot buy.

## Failure 3: refutations filed as facts

**The problem it solves.** A prover that fails for days should still leave something behind: a lemma, a reduction, a ruled-out direction.

**The intuition.** A referee writes "your equation actually gives $4/9$, not $5/8$". Cut out the sentence, file it under "results", and a later reader sees a claim about the constant with no sign that it was demolishing an argument.

**The mechanism.** The extractor is deliberately strict: it emits only (statement, proof) pairs that the source both states and proves, never repairs a gap, and may return nothing. That rule checks whether a claim is *supported inside the document*. It does not check what role the claim played there. A critique supports its corrections very well.

![A proof claiming five eighths is corrected to four ninths in a rejecting review, and the correction is then stored as a lemma without the rejection](/imgs/blogs/viva-la-vida-multi-agent-proof-search-failures-3.webp)

The sentence in the figure is one of the four the paper quotes verbatim. Its arithmetic is fine: $p = 1/2 - p/8$ gives $9p/8 = 1/2$, so $p = 4/9$. The paper's other three examples also check out (${3/7}$ solves $p = 1/2 - p/6$; on the interval $(3/5, 4/5)$, $p$ exceeds $3/5$; and at $p = 2/3$, $1 - p/2 = 2/3 > 3/5$). The paper calls two of the four true but vacuous and two worse, because the context that gave them meaning is gone. [Self-verification limits](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning) is a related reason not to let generated text certify itself.

**The math.** The provenance share is

$$
\rho \;=\; \frac{\ell_{\text{review}}}{\ell_{\text{proof}} + \ell_{\text{review}}} \;=\; \frac{24}{69 + 24} \;=\; \frac{24}{93} \approx 0.258 ,
$$

where $\ell$ counts lemmas added per channel. The paper's Table 2, with two derived columns of mine:

| Channel | Sources | Candidates | Added | Added / candidates | Added per source |
| --- | --- | --- | --- | --- | --- |
| Proof attempts | 37 | 98 | 69 | 70% | 1.86 |
| Reviews | 36 | 38 | 24 | 63% | 0.67 |

The authors stress that $\rho$ is a provenance share, **not an error rate**. Proof-channel lemmas were never verified either, since nothing was approved; 25 of the 37 attempts never even reached the verifier.

**A second wording problem.** The paper says every review is a refutation. But the three Gemini approvals are reviews, and 10 "reviews" are error strings. By matching each extraction call to the verification event just before it in the trace, I get this breakdown.

![Ninety three cells, one per lemma: 69 from proof attempts, 11 from GPT rejections, 11 from Gemini rejections, 1 from a Claude rejection and 1 from a Gemini approval](/imgs/blogs/viva-la-vida-multi-agent-proof-search-failures-2.webp)

So 23 of the 24 came from rejections and 1 came from an approving review, the one for event 5. The 10 non-judgements produced zero lemmas. The thesis barely moves, but "all 24 are refutation-derived" is off by one, and an approval leaking a lemma is its own hazard.

### Did anyone read them?

The paper counts 1,469 answers from the `ask_library` agent. 174 of them (11.8%) cited at least one review-derived lemma, and 21 of the 24 such lemmas surfaced at least once. 168 of those answers went to the GPT run, out of its 923.

![Two bars: 168 of 923 GPT-run answers cite a review-derived lemma, against 6 of 546 in the other two runs](/imgs/blogs/viva-la-vida-multi-agent-proof-search-failures-4.webp)

That is 18.2% for the GPT run against 1.1% for the other two combined. The GPT run never reached the verifier, so it wrote no reviews. Every such lemma it read came from another run, through the shared library. A memory error does not stay in the run that made it.

I could confirm the 1,469 total from tool-call counts. The 174, 168 and 21 were computed from the full trace export, which is not in the release, so I take them on the authors' word.

## The controlled check, and what the release shows

The library held 8 attempts written under a smoke-test prompt that told the prover to invent an argument and claim success. They yielded 0.25 lemmas each (2 in total), against 3.82 for the 11 genuine attempts in the same snapshot (42 in total). That is the paper's 15 times suppression, and the released library reproduces it.

Two things in the released results are not in the paper's text. First, the fabricated attempts are much shorter: a median of 5,021 characters against 14,512. Dividing mean lemmas by median length gives a rough gap of about 5 times per character, not 15. Some of the "suppression" is plausibly just less material. Second, all 21 reviews in that snapshot are of fabricated attempts, and they contributed 7 lemmas, against 2 from the fabricated attempts themselves. That supports the authors' main point more sharply than their own sentence does: the extractor held back the invented proofs and then took more from the critiques of them.

## Critique

**What is strong.** The failures are mechanical and checkable, and each has a cheap fix. The traces are public, and my recount from them matched the span count, run costs, generation counts, depths, 36 reviews, 10 non-judgements, 3 splits and the 98/69 and 38/24 intake figures. That is why the two wording problems above can be found at all. In [MAST](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) terms these are "incomplete verification" and "incorrect verification", and this paper adds a concrete mechanism.

**What is weak.**

- The sample is one problem, three runs and 12 verification events. The authors say no confidence interval is meaningful.
- The Claude failure is not diagnosed. They suspect structured-output parsing on a long reasoning response, but do not show it.
- "Diversity was load-bearing" compares two models with one sample each. Without a repeated single-model baseline, it could be a second sample that helped. The authors list this too.
- No expert adjudicated the three approvals. They endorse claims about an open problem that a peer model rejected, which is strong reason for doubt but not a disproof. The same applies to the appendix's statement that a claimed $\alpha^\star = 3/5$ is incorrect: a flawed proof does not make the value wrong while the problem is open.
- Exposure is not harm. Nothing shows a later proof got worse.

**The missing experiment.** Run the same budget with and without review-derived lemmas, several seeds each, and measure something downstream, for example how often attempts repeat a refuted step. **What would change my mind** about failure 3 mattering: if that ablation showed no difference, or if keeping the critique lemmas *reduced* repeated errors, then the lost polarity is mostly retrieval noise rather than a source of false premises.

## What I would build with this

These are my extensions, not the paper's claims.

1. **A canary for the gate.** Before a long run, feed the verifier a trivially correct proof and require acceptance. It costs a few calls and exposes an unreachable success state in minutes rather than days.
2. **Verifier health on the dashboard.** Abstention rate per model per hour, with a hard stop above a threshold.
3. **Polarity as a schema field.** Store `source_type`, `source_verdict` and `parent_id` with every lemma and print them in retrieved context. The authors note their library already keeps the parent links and never consulted them.
4. **Negative memory as a separate index.** "This step was refuted, here is why" is valuable, and it should be retrieved as a warning, never as a premise.

## References

- Benji Xu, Ken Zheng, Noah Han. [Viva La Vida: Verification and Accumulation Failures in Multi-Agent Proof Search](https://arxiv.org/abs/2610.04829), arXiv:2610.04829v1, 2026. Poster at the [NeurIPS 2026 MATH-AI workshop](https://neurips.cc/virtual/2026/168487).
- Code, traces and library snapshot: [github.com/kenzhengjk/viva-la-vida](https://github.com/kenzhengjk/viva-la-vida).
- On this blog: [Why do multi-agent LLM systems fail? (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting), [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search).
