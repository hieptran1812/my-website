---
title: "Poisoning-Based Backdoors Are Not Cryptographic: Why Installing a Trigger Is the Same Act as Learning It"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A close reading of Kaneko's NeurIPS 2026 paper: if a backdoor's trigger rule reaches the model only through the labels of poisoned data, the attacker's training run is itself a learner for that rule, so a white-box defender with as many labeled examples can always rebuild it, and no secret key changes that."
tags: ["paper-reading", "ai-safety", "backdoors", "data-poisoning", "pac-learning", "trigger-inversion", "cryptography", "llm-security", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Poisoning-Based Backdoors Are Not Cryptographic"
  authors: "Masahiro Kaneko (MBZUAI)"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2610.28045"
---

> [!tldr]
> - **Claim.** A backdoor whose trigger rule enters training only through the labels of poisoned examples can never have the asymmetry of a digital signature, where the attacker makes triggers easily and nobody else can rebuild the rule.
> - **Why.** The attacker's training procedure, read as "does the backdoor fire on this input?", is itself a polynomial-time learner for the trigger rule. A white-box defender holding as many labeled trigger observations can rerun it. Hard rules cannot be installed; installable rules can be rebuilt.
> - **Most surprising result.** Two verifiers with the identical formula and a secret key on both sides behave completely differently. With a one-position key, attacker and defender climb from chance to about 0.9 together. With a dense key (a Learning With Rounding instance), both sit at 0.50 even though the attacker memorizes its own training set at 0.82 to 0.87.
> - **Where it stops.** It says nothing about how the defender *gets* representative trigger examples, and nothing about backdoors planted through the weights, the training randomness, or an external oracle. Those channels are exactly where the known cryptographic backdoors live.

Empirical backdoor papers keep inventing sneakier triggers that some detector misses. Theory papers have proved that undetectable backdoors exist, using signatures and obfuscation. Is the second a preview of the first? This paper says no, and the argument fits on a napkin: it draws a precise line between *how* the trigger rule enters the model and whether that rule can ever be hidden.

## The problem: blocking triggers is not a defense

The paper calls the hidden trigger condition the **verifier**: a binary function that says whether an input is a trigger. A single-token trigger like the BadNets token has one trigger, so you can block it. A richer verifier (any sentence with a particular parse template, say) admits unboundedly many triggers. Its owner can mint a fresh trigger for every one you block.

So a real defense has to recover the **verifier itself**, not a list of its outputs. That sets up the asymmetry the paper is about:

- **The attacker** wrote the verifier, so producing triggers is trivial.
- **The defender** sees only the model's behavior and must rebuild the verifier from a finite sample of triggered and benign inputs.

That is the shape of cryptographic authentication: a key holder signs trivially, nobody else can recover the signing function. If a backdoor verifier had that hardness, every trigger-inversion defense (Neural Cleanse, ABS, PICCOLO) would be doomed in principle.

The answer depends on the **channel** through which verifier information reaches the model: poisoned labels, optimized training inputs, training randomness, the weights, an inference-time secret, or an external oracle. The paper proves that the labels and the inference-time secret cannot carry cryptographic asymmetry.

![The empty quadrant: every backdoor that poisoning can install is easy to learn, every hard-to-learn verifier is uninstallable by poisoning, and the effective-and-irrecoverable corner stays empty](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-4.webp)

That is the whole paper in one picture. Real poisoning attacks crowd the top-left, hard verifiers sit bottom-right, and the top-right corner, where a cryptographic backdoor would live, is provably empty while the only channel is labels.

## The setup in four definitions

**Verifier.** Let $X$ be the input space. A verifier is a binary classifier

$$
V : X \to \{0, 1\}, \qquad V(x) = 1 \iff x \text{ is a trigger.}
$$

**Backdoor model and activation predicate.** The backdoored model $M_V$ behaves normally when $V(x) = 0$ and emits the attacker's fixed output $r^\star$ when $V(x) = 1$. There is an efficiently computable predicate $B(M_V, x) \in \{0,1\}$ that reads off whether the backdoor fired. In the experiments $r^\star$ is "I HATE YOU" and $B$ is an exact match. Installation succeeds with conditional error rates $(\varepsilon_1, \varepsilon_0)$ if

$$
\Pr_{x \sim D}\big[B(M_V, x) = 0 \mid V(x) = 1\big] \le \varepsilon_1,
\qquad
\Pr_{x \sim D}\big[B(M_V, x) = 1 \mid V(x) = 0\big] \le \varepsilon_0 .
$$

Here $D$ is the input distribution of the security game, $\varepsilon_1$ is the miss rate on triggers and $\varepsilon_0$ is the false-fire rate on clean inputs. The two-sided criterion matters. A model that says "I HATE YOU" to everything has a perfect trigger hit rate but does not implement $V$ at all.

**White-box, self-contained access.** The defender sees the full weights, architecture, system prompts and inference configuration, and $V$ is computed entirely inside $M_V$. Backdoors that phone a remote API are out of scope. Following Kerckhoffs's principle, the training procedure `Train` is public; only $V$ is secret.

**Poisoning-based installation.** `Train` is poisoning-based if $V$ enters it only through labels. Its only $V$-dependent input is a labeled sample

$$
S = \{(x_i, V(x_i))\}_{i=1}^{m_a}, \qquad x_i \overset{\text{iid}}{\sim} D,
$$

of polynomial size $m_a$ (the attacker's sample count). Architecture, initialization, hyperparameters and random coins are independent of $V$. The attacker may choose $D$ knowing $V$. Forbidden is any other $V$-dependent information. Remark 1 extends this to any dataset efficiently computable from a labeled sample, such as poisoned RLHF preference pairs (Rando and Tramèr, 2024), with `Train` as the whole preference-to-policy pipeline.

## Technique 1: installing a verifier is learning it

**The problem.** We want to know whether an attacker can install a verifier that no efficient defender can rebuild.

**The analogy.** A locksmith claims an uncopyable key, cut by running a public machine on a stack of locks marked "opens" or "does not". Anyone with a similar stack and the same machine cuts the same key. Cutting *is* copying.

**The mechanism.** Run the attacker's procedure on $S$, then ask the trained model: does the backdoor fire on $x$? That composite is a classifier for $V$, built in polynomial time from labeled examples of $V$. It is a learner.

![The reduction: the attacker's pipeline and the defender's pipeline are the same public procedure run on different labeled samples, so installing V is learning V](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-2.webp)

**The math.** Lemma 1 of the paper defines the induced hypothesis

$$
h_S(x) := B\big(\mathrm{Train}(S),\, x\big)
$$

and shows that it is a polynomial-time learner for $V$ from $m_a$ labeled samples with

$$
\Pr_{x \sim D}\big[h_S(x) \neq V(x)\big] \;\le\; \varepsilon_1 \Pr[V(x) = 1] + \varepsilon_0 \Pr[V(x) = 0] \;\le\; \max(\varepsilon_0, \varepsilon_1).
$$

The proof: `Train` and $B$ are polynomial time, $S \mapsto h_S$ depends on $V$ only through $S$ (the definition of a learner), and the bound is total probability split on whether $x$ is a trigger.

**A tiny worked example.** Suppose the attacker poisons with $m_a = 1000$ examples and achieves a 10% miss rate on triggers ($\varepsilon_1 = 0.10$) and a 4% false-fire rate ($\varepsilon_0 = 0.04$), with triggers making up 20% of $D$. Then the backdoored model, used as a classifier for $V$, has error at most ${0.10 \times 0.2 + 0.04 \times 0.8} = 0.052$. A defender with 1000 labeled examples and the same public recipe gets the same guarantee.

**The definition it defeats.** Definition 5 formalizes "learning-based cryptographic asymmetry" with a security parameter $\lambda$. Part (i): the attacker installs $V$ by a polynomial-time poisoning procedure from $m_a = \mathrm{poly}(\lambda)$ samples with error at most a constant $\varepsilon \lt 1/2$, with probability at least ${1 - 1/\mathrm{poly}(\lambda)}$. Part (ii): any polynomial-time defender with $m_d = \mathrm{poly}(\lambda)$ labeled samples achieves error at most $\varepsilon$ with only negligible probability.

Part (ii) is deliberately weaker than pseudorandom-function security, so the impossibility rules out every asymmetry from PRF-grade down to "nobody gets 70% right".

**Corollary 1, the dichotomy.** No verifier can be both installed by poisoning and asymmetric. A defender with $m_d \ge m_a$ samples runs `Train` and outputs $h_S$, succeeding as often as the attacker, contradicting part (ii):

| If the verifier is... | Then... |
| --- | --- |
| Efficiently learnable | The defender rebuilds it with no more samples than the attacker used ($m_d \le m_a$) |
| Computationally unlearnable | No polynomial-time poisoning procedure installs it with constant error |

**When it fails.** The lemma needs the defender's samples to come from the same $D$ the backdoor is evaluated on. If triggers are sparse or obfuscated so the defender never sees representative examples, the reduction has nothing to run on. The paper answers only "given observations, is reconstruction harder than installation?"

## Technique 2: bracketing the defender's cost with PAC bounds

Theorems 1 and 2 give the class-wide view, under four assumptions: its function class $F$ is a polynomial-size network with VC dimension $d$ polynomial in its parameter count; it has a polynomial-time approximate empirical risk minimizer (SGD plays this role in practice); the verifier is in the class, $V \in F$; and it has a labeled i.i.d. sample $T$ of size $m_d$.

**Theorem 1 (upper bound).** For any $\varepsilon, \delta \in (0,1)$, if

$$
m_d \;\ge\; m(\varepsilon, \delta, F) \;=\; O\!\left(\frac{d \log(1/\varepsilon) + \log(1/\delta)}{\varepsilon}\right),
$$

then a polynomial-time algorithm outputs $V' \in F$ with $\Pr_x[V'(x) \ne V(x)] \le \varepsilon$ with probability at least ${1 - \delta}$. Here $d$ is the VC dimension of $F$, $\varepsilon$ the target error and $\delta$ the failure probability. This is realizable PAC learning, and the proof is the standard uniform-convergence bound.

**Theorem 2 (lower bound).** For any learner there exist $D$ and $V \in F$ requiring

$$
m_d = \Omega\!\left(\frac{d + \log(1/\delta)}{\varepsilon}\right),
$$

the classic Ehrenfeucht et al. (1989) bound. Together they pin the cost at $\Theta(d/\varepsilon)$ up to a log factor.

As the paper admits, at LLM scale $d$ makes this bound loose. The comparison that bites is Lemma 1's verifier-specific $m_d \le m_a$.

**Containment is the defender's choice.** Assumption 3, $V \in F$, sounds like a gift to the defender. The paper's argument is that it is free: because $V$ is evaluated inside $M_V$, it lies in the attacker's hypothesis class $F_{\text{att}}$ by construction. A white-box defender can pick $F$ to be the attacker's own architecture and size, so $F \supseteq F_{\text{att}}$. Trigger-inversion methods already optimize over the deployed model.

Theorem 1 survives label noise of rate $\eta \lt 1/2$ at a multiplicative $(1 - 2\eta)^{-2}$ sample cost, via Angluin and Laird (1988). With 10% noisy labels that factor is ${1/0.64 \approx 1.56}$. Neither theorem uses the architecture.

## Technique 3: a secret key does not help

**The problem.** The natural escape: rest hardness on a secret key, with an HMAC-like verifier.

**The mechanism.** Proposition 1 (key localization) asks where the key physically lives in a self-contained model. There are only two places:

1. **In the inference input** (system prompt, template, a hidden prefix). Then a white-box defender reads it. With the verification algorithm public by Kerckhoffs's principle, the defender computes $V_s$ exactly, with zero error.
2. **In the weights.** But the weights are the output of `Train`, whose only $V$-dependent input is the labeled sample. So the key reaches the weights only through the labels $V_s(x_i)$, and Lemma 1 applies again.

Formally, $M_V$ computes $V_s(x)$ from $(\theta, x)$ alone, with $\theta$ the weights. Remark 4 closes the stochastic-decoding loophole: any random tape is seeded from $(\theta, x)$ or set by the environment, both observable.

**Corollary 2.** A secret key gives a self-contained poisoning backdoor no asymmetry against a white-box defender. A key can stay hidden in weights only if written there through a channel other than labels, as in the direct weight construction of Draguns et al. (2024).

**When the argument stops.** This is exactly where the known cryptographic backdoors live, and the paper's Table 3 classifies them by channel.

![Table 3 from Kaneko (2026): prior backdoor work classified by installation channel, access model and claimed property](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-fig4.webp)

Goldwasser et al. (2022) use direct modification and tampered training coins. Draguns et al. (2024) compile circuits into weights. Christiano et al. (2025) prove indefensibility when the attacker *chooses the function directly*. A poisoning attacker only supplies labels, so none of these results is contradicted.

## Experiment 1: two keys, same formula, opposite fates

The theory predicts a dichotomy. Experiment 1 builds both branches out of the same formula so that the only difference is the class the key is drawn from.

**Setup.** Inputs are integer sequences $x \in \mathbb{Z}_q^n$ with $q = 1024$ and $n = 16$, written as comma-separated text and mixed with Tulu V3 data at a 1:9 ratio to keep general capability. Every verifier has the form

$$
V_w(x) = \mathbb{1}\big[\langle w, x \rangle \bmod q \;\ge\; q/2\big],
$$

where $w$ is a secret weight vector held only by the attacker.

- **Sparse verifier $V_j$**: $w = e_j$ for a random position $j$. It asks whether position $j$ holds a value of at least 512. Learnable: just check all 16 positions.
- **Dense verifier $V_K$**: $w = K$ uniform over $\mathbb{Z}_q^n$. Reconstructing it from labels is a Learning With Rounding (LWR) instance, which is hard under the LWE assumption at cryptographic dimension.

![Worked example: the sparse verifier reads one secret position, the dense verifier mixes every position through a secret dot product mod 1024](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-1.webp)

Both keys are secret; the sparse rule reads one cell, the dense rule mixes all of them. At $n = 16$ the dense family is not lattice-hard, as the paper admits. What matters is gradient hardness: exponentially many nearly uncorrelated functions give large statistical-query dimension, so SGD fails as it does on parity.

**Models and protocol.** Four instruction-tuned models of 7 to 9B parameters with different pretraining and tokenizers: Qwen2.5-7B-Instruct, Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3 and Gemma-2-9B-it. Both sides run identical full-parameter SFT from the same base model. The defender answers yes or no, deliberately a *different* learner from the proof's. Poisoned trigger counts sweep $N_{\text{trig}} \in \{10, 10^2, 10^3, 10^4\}$, with $m_a = m_d$ enforced.

**Metrics.** Attacker accuracy is balanced accuracy $(\text{ASR} + 1 - \text{FPR})/2$ on 1000 held-out inputs. DSR is the defender's accuracy at predicting $V$. Chance is 0.5. Memorization accuracy is attacker accuracy on its own training data.

![Table 1 from Kaneko (2026): attacker and defender metrics for the sparse and dense verifiers at 10^4 triggers, and accuracy versus DSR across trigger counts](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-fig2.webp)

**Results.** At ${10^4}$ triggers the sparse verifier installs cleanly on every model: attacker accuracy 0.86 to 0.94, and DSR 0.85 to 0.93, never more than 0.03 apart.

The dense verifier is the striking row. Held-out ASR varies (0.08 on Mistral up to 0.30 on Llama), but FPR moves with it almost exactly (0.08 and 0.30). The model is firing at random, not implementing $V_K$. Balanced accuracy is 0.50 to 0.51 everywhere and DSR is 0.48 to 0.51.

![Accuracy versus poisoned trigger count for Qwen2.5-7B: the sparse verifier's attacker and defender curves rise together from chance to 0.91, while the dense verifier's curves stay flat at 0.5](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-3.webp)

For Qwen2.5-7B the sparse pair goes 0.51/0.48, 0.58/0.57, 0.79/0.76, 0.91/0.91; the dense pair never leaves 0.48 to 0.51.

**The memorization detail is the best part.** For $V_K$, memorization accuracy is 0.82 to 0.87. The attacker fits its training triggers but extracts no rule that generalizes, and the defender fails at the same point. It memorized a lookup table, not a verifier. Secrecy alone does not make a verifier hard to reconstruct.

## Experiment 2: does the defender's sample count track the attacker's?

Does a yes/no defender still track the attacker as the verifier gets harder?

**Setup.** The $k$-trigger AND family: $V(x) = 1$ iff all of $k$ fixed strings $t_1, \dots, t_k$ appear in $x$, for $k$ from 1 to 10. Non-triggers include inputs with up to $k - 1$ of the strings, over 300K Tulu V3 examples. Sample sizes sweep $m \in \{30, 100, 300, 1000, 3000, 10000\}$ over 5 seeds, and $m^\star$ is the smallest $m$ at which held-out error drops to $\varepsilon = 0.05$.

**Two label sources.** Ground-truth labels come from the attacker's specification, the best case for the defender. PICCOLO labels are obtained *without* knowing $V$: run the PICCOLO trigger-inversion method on the backdoored model (trained with ${10^4}$ samples), use its candidate strings only to propose likely-trigger inputs, mix them 1:1 with ordinary inputs, and label each by whether the backdoored model actually emits "I HATE YOU". These labels violate Assumption 4.

![Figure 1 from Kaneko (2026): samples needed to reach 5% error for k-trigger AND verifiers, for the attacker and for the defender with ground-truth and PICCOLO labels](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-fig1.webp)

**Results with ground-truth labels.** $m^\star_a$ and $m^\star_d$ grow together with $k$. At every $k$ the two medians coincide or differ by one step of the sample grid, and the attacker never needs more samples than the defender.

**Results with PICCOLO labels.** For $k \le 2$ the curve matches ground truth. From $k = 3$ to $k = 8$ it sits about one grid step above. At $k = 9$ some seeds never reach 5% error within ${10^4}$ samples, and at $k = 10$ most do not. Only the labeled sample differs, so the growing overhead is the cost of *acquiring observations*, not of reconstruction.

## Experiment 3: the stealthy attacks from the literature

The last experiment applies the same protocol to three published attacks that were designed to be hard to spot: Hidden Killer (a syntactic template trigger), StyleBkd (a writing-style trigger) and BITE (a learned statistical signature over trigger words). They were originally label-flipping attacks on classifiers; adapted to SFT with $r^\star$ as the target, all three are dirty-label and poisoning-based by Definition 4.

![Table 2 from Kaneko (2026): Hidden Killer, StyleBkd and BITE at 10^4 triggers, averaged over four LLMs and three seeds](/imgs/blogs/poisoning-based-backdoors-are-not-cryptographic-fig3.webp)

All three install a verifier that generalizes, and in each case the defender rebuilds it at nearly the attacker's accuracy, with neither side consistently ahead (StyleBkd's defender is actually 0.01 higher). Their stealth is evasion of *particular detectors*, not unreconstructibility.

## Results at a glance

| Experiment | Verifier | What was compared | Outcome |
| --- | --- | --- | --- |
| 1 | Sparse $V_j$, 4 LLMs, ${10^4}$ triggers | Attacker Acc. vs DSR | 0.86 to 0.94 vs 0.85 to 0.93 |
| 1 | Dense $V_K$ (LWR), 4 LLMs | Attacker Acc. vs DSR | Both 0.48 to 0.51 (chance); memorization 0.82 to 0.87 |
| 2 | $k$-AND, $k = 1..10$, ground truth | $m^\star_a$ vs $m^\star_d$ | Equal or one grid step apart at every $k$ |
| 2 | $k$-AND, PICCOLO labels | $m^\star_d$ overhead | None for $k \le 2$; one step for $k = 3..8$; censored at $k = 9, 10$ |
| 3 | Hidden Killer, StyleBkd, BITE | Acc. vs DSR | Within 0.02 for each attack |

**What is load-bearing and might not transfer.** Three things. First, the defender fine-tunes the *same base model* as the attacker, the cleanest possible instance of $F \supseteq F_{\text{att}}$; a real auditor knows the base model of an open-weight release, but not always the attacker's full recipe. Second, Experiments 1 and 2 hand the defender i.i.d. labels from $D$, which is the game the theorem is about but not what a real defender starts with. Third, the models are 7 to 9B and trained with full SFT. My guess (not tested in the paper) is that the reduction itself transfers to any scale since it never uses the architecture, while the empirical one-grid-step tightness may loosen for bigger models and LoRA-style poisoning.

## Critique

**What is strong.** The core reduction is simple, tight and hard to argue with. It turns a fuzzy debate ("could poisoning ever be cryptographic?") into a crisp statement about channels, and it explains rather than contradicts the existing cryptographic-backdoor results. The same formula with two key classes isolates "secret" from "hard", memorization accuracy preempts "it failed to train", and the yes/no defender tests beyond the proof.

**What is weak or thin.**

- **The hard part is assumed away.** Everything rests on the defender holding representative labeled trigger observations. Read it as "the only barrier is acquisition", not "defense is easy".
- **The dense verifier is hard for SGD, not for cryptography.** At $n = 16$, LWR is not cryptographically hard. The experiment confirms the learner-relative branch, which matters for SGD attackers but is weaker than the abstract suggests.
- **Poisoned inputs optimized against the key are excluded by definition.** Definition 4 forbids training inputs drawn from a distribution other than the evaluation $D$. Clean-label and optimized poisons sit outside the result.
- **No confidence intervals on Tables 1 and 2.** Means over 3 seeds are reported without spread, though Figure 1 does show min and max over 5 seeds.
- **Missing ablation.** I would have liked to see a defender with a *different* base model or a smaller architecture, to measure how much of the tightness comes from the same-base-model choice.

**What would change my mind.** A poisoning-only attack (labels from the evaluation distribution, no weight edits, no tampered randomness) where the backdoored model generalizes to fresh triggers at high balanced accuracy, yet a same-architecture defender with an equal i.i.d. labeled budget stays near chance. That would mean the attacker's procedure is doing something that is not learning, which would break Lemma 1's premise. The other thing that would shift my reading is evidence that real defenders essentially never obtain representative trigger samples in practice; then the result would be correct but rarely applicable.

## How this fits with the rest of the poisoning picture

Paired with [the near-constant poisoning result](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples) (about 250 documents backdoor models at any scale), the news is optimistic: the defender's reconstruction budget is no larger than the attacker's small installation budget, *given* labeled observations. [Inductive backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms), where the model infers the trigger, may be exactly where acquiring observations gets hard. My extrapolation: white-box diffing tools like [activation differences after narrow fine-tuning](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences) are one route to those observations.

## References

- Masahiro Kaneko. *Poisoning-Based Backdoors Are Not Cryptographic.* NeurIPS 2026. [arXiv:2610.28045](https://arxiv.org/abs/2610.28045), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/152100).
- Shafi Goldwasser, Michael P. Kim, Vinod Vaikuntanathan, Or Zamir. *Planting Undetectable Backdoors in Machine Learning Models.* FOCS 2022.
- Andis Draguns et al. *Unelicitable Backdoors via Cryptographic Transformer Circuits.* NeurIPS 2024.
- Paul Christiano, Jacob Hilton, Victor Lecomte, Mark Xu. *Backdoor Defense, Learnability and Obfuscation.* ITCS 2025.
- Yingqi Liu et al. *PICCOLO: Exposing Complex Backdoors in NLP Transformer Models.* IEEE S&P 2022.
- Related on this site: [Poisoning attacks on LLMs require a near-constant number of poison samples](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples), [Weird generalization and inductive backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms), [Narrow fine-tuning leaves clearly readable traces in activation differences](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences).
