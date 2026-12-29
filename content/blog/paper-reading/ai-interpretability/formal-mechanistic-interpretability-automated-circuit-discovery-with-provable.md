---
title: "Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How neural network verifiers turn circuit faithfulness from a sampled score into a proof over a whole input region, what that buys, what it costs, and where the minimality theorems rest on a fragile assumption."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "circuit-discovery", "neural-network-verification", "robustness", "minimal-circuits", "activation-patching", "alpha-beta-crown", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees"
  authors: "Itamar Hadad, Guy Katz, Shahaf Bassan"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2602.16823"
---

> [!tldr]
> - **Claim.** Circuit discovery normally checks faithfulness on a handful of inputs. This paper replaces that check with a neural network verifier, so a circuit comes with a proof that it tracks the model over an entire continuous region of inputs, patch values, or both.
> - **Mechanism.** Stack the model and the candidate circuit into one "siamese" network, then ask an off-the-shelf verifier whether their logits can ever differ by more than a tolerance.
> - **Why it matters.** Under the same verifier, circuits found by the usual sampled check are robust to input changes only 9.5% to 46.5% of the time across four vision benchmarks. Certified circuits reach 100%, usually with a few more components.
> - **Most surprising result.** Patching over a continuous region is not just a stricter test. Under one extra condition it makes faithfulness monotonic, which upgrades plain greedy pruning to a much stronger minimality guarantee.
> - **Where it stops.** The networks have 8 to 72 components, one circuit takes minutes to an hour and a half, and I found no check that the monotonicity condition holds for the networks tested.

Imagine signing off on a bridge because three trucks crossed it safely. That is roughly how we accept circuits today. We find a small subgraph of a network, run a few inputs through it, see that its output matches the full model, and call it the mechanism.

Hadad, Katz and Bassan ask what a structural engineer would ask: what is the worst load inside the stated limits? Their tool is neural network verification, a field built to prove that classifiers do not flip under small perturbations. Here it answers a different question: does the circuit still agree with the model?

I read the arXiv version (v1, 18 February 2026), which carries the ICLR 2026 conference header, because the OpenReview PDF was not reachable from my tooling. Numbers I derived myself are marked "author-computed", meaning the author of this post.

## The problem: a circuit is only as good as its test

A **circuit** is a subgraph $C \subseteq G$ of a model's computation graph $G$. The nodes can be neurons, convolution filters or attention heads. Whatever is left out, the complement $\overline{C}$, gets its activations overwritten with something neutral. That overwriting is called **patching**.

To score a circuit, you compare its output with the model's. Two choices are hidden in that sentence, and both are usually made with samples:

- **Which inputs?** Typically a small batch. Agreement there says nothing binding about nearby inputs.
- **Which patch values?** Typically zero, a mean, or activations from a sampled counterfactual input. Zero may never occur in the real network, and a mean is one point out of a continuum.

Earlier work had already flagged the softness of this evidence. [Statistical tests of the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) ask whether a circuit beats random ones, and work on [identifiability](/blog/paper-reading/ai-interpretability/everything-everywhere-all-at-once-is-mechanistic-interpretability-identifiable) shows that many different circuits can pass the same test. This paper attacks a different weakness: even one circuit, on one input, may fail a hair's breadth away.

## Contributions

1. **Two robustness definitions**, over continuous inputs and continuous patch values, each reduced to a verifier query.
2. **A four-step ladder of minimality**, with algorithms matched to the rungs.
3. **A link between the two**: continuous patching can make faithfulness monotonic, which greedy search needs.
4. **A duality** between circuits and small "blocking sets", which bounds circuit size from below.
5. **Experiments** on MNIST, CIFAR-10, GTSRB (traffic signs) and TaxiNet (runway images) with the α,β-CROWN verifier.

## Input robustness: prove agreement over a ball

### The intuition

Suppose you check a photocopy by comparing one word. A forger who changed the next word is safe. Here the "words" are the infinitely many inputs around an example, so sampling can never finish the job.

A verifier works differently. It pushes a whole region of inputs through the network at once, tracking bounds on what each neuron can output. If the bounds on the final quantity stay within limits, every input in the region is covered. If they do not, the verifier splits the problem into pieces and tries again, a strategy known as branch and bound.

### The definition

Let $f_G(z)$ be the model's output on input $z$. Let $f_C(z \mid \overline{C} = \alpha)$ be the circuit's output when the non-circuit activations are fixed to $\alpha$. The circuit is **input-robust** when

$$
\forall z \in \mathcal{Z}: \quad \big\| f_C(z \mid \overline{C} = \alpha) - f_G(z) \big\|_p \le \delta .
$$

Here $\mathcal{Z}$ is a union of balls of radius $\epsilon_p$ around chosen data points, and $\delta$ is the tolerance. The patch $\alpha$ is one fixed vector, zero in these experiments.

### A tiny example

Take a one-input model with two hidden units:

$$
f_G(z) = 2\,\mathrm{ReLU}(z) + \mathrm{ReLU}(z - 0.5).
$$

Keep the first unit, zero out the second, and the circuit is $f_C(z) = 2\,\mathrm{ReLU}(z)$. At the sampled point $z = 0.5$ both output exactly 1.0. The measured gap is zero, a perfect score.

![Toy example: the model and circuit lines coincide up to the sampled point at 0.5, then fork, leaving a gap of 0.2 at the edge of the certified region](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-1.webp)

Now demand agreement within 0.1 for every $z$ from 0.3 to 0.7. The gap is $\mathrm{ReLU}(z - 0.5)$, which passes the tolerance after 0.6 and reaches 0.2 at 0.7. The sampled check removes the second unit. A verifier refuses, and the circuit must keep it. (This toy is mine, not the paper's.)

### The siamese trick

Verifiers expect one network and a property of its output. Our property compares two networks. The fix is to build a combined network: duplicate the circuit, stack it beside the full model, feed both from the same input, and concatenate their logits.

![Figure 1 from Hadad et al. (2026): the siamese encoding, with the full model on top, the circuit below, a shared input and concatenated logits](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-fig1.webp)

For a model with $d$ outputs, the stacked network maps the $n$-dimensional input to ${2d}$ outputs. The tolerance becomes a plain linear constraint on that output vector. For a ten-class problem with correct class $k$, the verifier checks that entry $k$ and entry $k + 10$ never differ by more than $\delta$.

Note what is being measured: only the correct class's logit. A circuit can satisfy this and still let a rival class overtake. The authors test two alternatives in an appendix, and we will come back to one of them.

## Patching robustness: prove agreement over a range of patches

### Why fixed patches are fragile

Zero-patching asks "does the circuit work if everything else goes silent?" The real network rarely looks like that. The honest question is whether the circuit survives when the rest of the network does **anything it plausibly could**.

### The definition

Write $\mathcal{H}_{\overline{C}}(\mathcal{Z})$ for the set of activations the non-circuit components can take as the input ranges over $\mathcal{Z}$. A circuit is **patching-robust** when, for each reference input $x_j$,

$$
\forall \alpha \in \mathcal{H}_{\overline{C}}(\mathcal{Z}): \quad \big\| f_C(x_j \mid \overline{C} = \alpha) - f_G(x_j) \big\|_p \le \delta .
$$

In the first definition the input moved and the patch stood still. Here it is the reverse.

The encoding is another siamese network, but the two halves no longer share an input. The full model runs on a free input $z$ inside the region, and its non-circuit activations are wired straight into the circuit copy, which runs on $x_j$. A three-branch version lets both the input and the patch move at once. That combined test is the one that matters for the theory below.

## Four meanings of "minimal"

We like small circuits because small things can be understood. But "minimal" is a slippery word, and the paper pins down four versions. Let $\Phi(C, G)$ be any yes/no faithfulness test.

| Notion | What it promises | What it still allows |
| --- | --- | --- |
| Quasi-minimal | At least one component is essential | Plenty of dead weight |
| Locally minimal | No **single** component can go | A pair might be removable together |
| Subset-minimal | No group of components can go | A smaller circuit elsewhere |
| Cardinally minimal | No smaller faithful circuit exists | Other circuits of equal size |

The paper's running example is a network of six components whose outputs are combined by XOR. They compute $v_1 = x_2$, $v_2 = v_3 = x_1$, $v_4 = v_5 = x_1 \oplus x_2$, and $v_6 = 0$. Repeated terms cancel, so the network computes $x_2$.

![The same six-component XOR network shown four times, with the components kept under each notion of minimality highlighted](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-2.webp)

The circuit of $v_1$, $v_2$, $v_3$ shows the trap. Remove any one of the three and the answer is wrong. Remove $v_2$ and $v_3$ **together** and it is right again, because they cancelled each other all along. A one-at-a-time pruning loop will never find that.

**A small correction.** The paper offers the first five components as its quasi-minimal example, and the appendix says only $v_1$ is essential there. I checked all the single removals: dropping any one of the five breaks the output, so by the paper's own Definition 4 that circuit is already locally minimal. All six components make a proper example, since $v_6$ can be dropped harmlessly, and that is what the figure shows.

## Monotonicity: what greedy search needs

### The algorithm

The basic search is one that circuit researchers already use in some form. Start with the whole network, walk through the components from output to input, and drop each one if the circuit stays faithful without it.

```python
def greedy_circuit(components, faithful):
    """Algorithm 1: one pass, one faithfulness query per component."""
    circuit = set(components)              # start from the full model
    for c in components:                   # e.g. reverse topological order
        if faithful(circuit - {c}):        # sampled check OR verifier proof
            circuit.remove(c)
    return circuit
```

The only thing the paper swaps out is `faithful`. With a verifier behind it, the robustness property is an invariant: it holds at the start, and every accepted removal preserves it. So the final circuit is certified by construction.

Minimality is another matter. In general, the paper shows that this loop, a repeated version of it, and a faster binary search can all get stuck on circuits with removable groups. There are infinitely many such cases.

| Search | Faithfulness queries | Guarantee for any test |
| --- | --- | --- |
| Binary search (Algorithm 4) | Logarithmic in graph size | Quasi-minimal |
| One greedy pass (Algorithm 1) | Linear | Visits a quasi-minimal circuit |
| Repeated passes (Algorithm 3) | Quadratic | Locally minimal |

### The missing property

The trouble in the XOR example is that adding a component can **break** a faithful circuit. The set $\{v_1\}$ works, and $\{v_1, v_2\}$ does not. A test without this pathology is called monotonic:

$$
C \subseteq C' \subseteq G \ \text{ and } \ \Phi(C, G) \quad \Longrightarrow \quad \Phi(C', G).
$$

Extra components never hurt. If that holds, one greedy pass gives a subset-minimal circuit. The argument is short:

1. Suppose the final circuit still contained a smaller faithful one, missing some component $c$.
2. When greedy examined $c$, the circuit at that moment, minus $c$, contained that smaller one.
3. By monotonicity it would have been faithful, so greedy would have dropped $c$. It did not, which is a contradiction.

The same cheap loop now rules out removable pairs, triples and every larger group, without ever testing them.

### Where monotonicity comes from

Zero-patching is not monotonic in general: turning on half of a cancelling pair does damage. The paper's most interesting theorem says that continuous patching can repair this.

The intuition runs like this. If a circuit is faithful for **every** allowed value of an outside component, then it is faithful in particular when that component takes its true value. So letting the component join the circuit is just one of the cases already covered.

Proposition 5 makes this precise. Require a circuit to be input-robust over $\mathcal{Z}$ and patching-robust over a region $\mathcal{Z}'$ at the same time, with

$$
\mathcal{Z} \subseteq \mathcal{Z}' \quad \text{and} \quad \mathcal{H}_G(\mathcal{Z}') \ \text{closed under concatenation}.
$$

Closed under concatenation means that if one group of components can take some values, and another group can take others, then the two sets of values can occur together. Under those conditions the test is monotonic, and greedy becomes subset-minimal. Hold on to that closure condition: I think it is the weakest plank in the paper.

## Blocking sets: a bound on the best possible circuit

Subset-minimal still is not smallest. To reach the global optimum, the paper flips the question. Instead of asking which components suffice, ask which groups are **impossible to lose**.

A **blocking set** is a group whose removal ruins every circuit. Any faithful circuit must therefore keep at least one member of every blocking set. A set that touches every member of a collection is a **hitting set**, and the paper proves that, for monotonic tests,

$$
\text{smallest faithful circuit} \;=\; \text{minimum hitting set of all blocking sets}.
$$

### Worked example

Here is a toy of my own. Five components, and a circuit works if it keeps both A and B, or all of C, D and E. Adding components never hurts, so the test is monotonic.

![A grid of six blocking pairs against five components, with columns A and B touching every row, compared with the three-component circuit found by greedy search](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-3.webp)

- **Greedy, starting with A.** Removing A is fine, because C, D and E remain. Then B goes. Greedy stops at size 3. That is subset-minimal, and it is not the best.
- **Blocking sets of size one.** There are none, so the bound so far is trivial.
- **Blocking sets of size two.** Removing one from A or B plus one from C, D or E kills both routes, which gives six pairs. The smallest set touching all six is A and B.
- **Final check.** A with B is faithful. Its size equals the lower bound, so it is provably optimal.

Finding a minimum hitting set is NP-hard, though modern MaxSAT solvers often handle it well. The heavier cost is listing the blocking sets, because each candidate needs a verifier call.

That is why the paper stops at groups of three. Stopping early still gives something useful: a hitting set of **some** blocking sets is a lower bound on the smallest circuit. If the set also passes the faithfulness test, it is optimal. If not, you know how far greedy might be from the best.

## Experiments and results

Most of the networks come from earlier verification and explainability studies; the authors trained the small MNIST one. Components are neurons for MNIST and filters for the rest. In the robustness experiments each circuit explains three correctly handled samples, from a single class in the classification tasks, and there are at least 100 such batches per dataset.

### Input robustness

This is Table 1 of the paper. The last column is author-computed from the component counts, using 34 for MNIST for reasons explained below.

| Dataset | Sampled: size | Sampled: robust | Certified: size | Certified: robust | Certified: time | Share of network kept |
| --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | 16.47 | 46.5% | 19.18 | 100% | 2,971 s | 27% |
| MNIST | 12.56 | 19.2% | 15.84 | 100% | 612 s | 47% |
| GTSRB | 28.91 | 27.6% | 29.59 | 100% | 991 s | 62% |
| TaxiNet | 5.77 | 9.5% | 6.82 | 100% | 180 s | 85% |

The certified circuits are only 2% to 26% larger (author-computed), a modest price for a proof. And sampled discovery takes a fraction of a second, so the proof costs thousands of times more compute.

The 100% itself is not a finding. The search only accepts removals the verifier has approved, so the result could hardly be otherwise. The informative column is the sampled one, which shows how often a standard circuit fails nearby.

### What happens as the region grows

![Two panels for MNIST: robustness of sampled circuits falls to zero as the radius grows, while certified circuits hold at 100 percent by growing from about 15 to 29 neurons](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-4.webp)

In this sweep from Table 8, at an input radius of 0.005, sampled MNIST circuits are robust 46% of the time. At 0.05 none are. The certified circuits hold throughout, but they swell from 14.51 to 28.75 neurons.

So robustness is bought with size. At the largest radius, the "circuit" is most of the network. I would read that as information: past a certain radius, this search finds no small part of the model that carries the behaviour.

### What the extra components do

![Figure 4 from Hadad et al. (2026): two CIFAR-10 circuits on a perturbed bird image; the sampled circuit answers deer, while the certified one keeps extra filters in green and answers bird](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-fig4.webp)

In this example, the sampled circuit mislabels a perturbed bird as a deer. The certified circuit retains one additional filter in the first layer. That filter responds positively over the lower part of the image, where the perturbation is concentrated, while the three shared filters respond negatively or weakly there. The authors call this suggestive, and it is one image.

### Do the two kinds of circuit overlap?

![Figure 7 from Hadad et al. (2026): overlap measures between certified and sampled MNIST circuits as the radius grows](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-fig7.webp)

Mostly, yes. The certified circuit contains nearly everything the sampled one found, and adds more. At radius 0.05 it has 16.11 components the sampled circuit lacks, against 0.13 the other way.

One detail in the text does not match the data. The paper says intersection over union (IoU) and Dice are both about 0.9 at the smallest radius. From Tables 8 and 11, I get an IoU of roughly 0.78 and a Dice score of roughly 0.88 (author-computed from averages). The plotted IoU curve also starts near 0.8.

### Patching robustness

| Dataset | Zero patch: robust | Mean patch: robust | Certified: size | Share of network kept |
| --- | --- | --- | --- | --- |
| CIFAR-10 | 46.4% | 33.3% | 65.6 | 91% |
| MNIST | 58.0% | 55.7% | 17.0 | 50% |
| GTSRB | 38.0% | 40.5% | 34.3 | 72% |
| TaxiNet | 57.1% | 63.3% | 5.4 | 68% |

The good news is that certified circuits are not always bigger. On MNIST they average 17.0 neurons against 20.0 for zero-patching. Realistic patches can be easier to live with than silence.

The bad news is CIFAR-10, where 65.6 of 72 filters stay. The paper uses a tight tolerance of 0.1 here, and all three methods keep about as many. A subgraph holding 91% of the network is hard to call an explanation.

### How close to optimal?

![Figure 5 from Hadad et al. (2026): circuit size against the hitting-set lower bound, and circuit size over the first ten minutes for three search strategies](/imgs/blogs/formal-mechanistic-interpretability-automated-circuit-discovery-with-provable-fig5.webp)

This experiment uses the combined input-and-patch test on 50 single MNIST examples. In the left panel, greedy circuits (green) sit close above the dashed lower bound, and some touch it. Binary search (blue) stays at about 25 or more neurons.

The stars are hitting sets that also passed the faithfulness test, so they count as proven optima, given monotonicity. So a simple greedy pass often lands near the best size.

## Critique

**What is strong.** The definitions are the right ones, and the siamese encoding is simple enough to reuse with other verifiers. The minimality ladder is useful vocabulary and fits well with [complexity results on circuit discovery](/blog/paper-reading/ai-interpretability/the-computational-complexity-of-circuit-discovery-for-inner-interpretability), which explain why the strongest rungs are expensive. A lower bound on circuit size is directly useful.

**The closure condition looks hard to satisfy.** Suppose two neurons both depend on the same input, with the second always twice the first. The pair (0.2, 0.4) can occur and so can (0.8, 1.6), but (0.2, 1.6) cannot. That breaks closure, and real networks are full of such dependencies. I found no check of this condition for the MNIST network, so the "lower bound" and "optimal" labels in Figure 5 are conditional on something unverified.

**The proof also seems to simplify patching.** It replaces the circuit's internal activations with the ones they have in the **unpatched** model. But a circuit neuron downstream of a patched one recomputes its value from the patched input. As I read it, the step is safe for components in parallel and needs more argument for deep chains.

There may be a repair, and this is my suggestion, not the paper's. Let each patched component vary independently inside an interval obtained by propagating bounds through the layers. Every recomputed value stays inside its interval, so adding a component is again a covered case. The price is a stricter test, and probably larger circuits.

**Timeouts blur "needed".** Each query gets 45 seconds of branch and bound (30 in the minimality study). If the verifier runs out of time, a sound search must keep the component, although nobody proved it necessary. The paper reports timeout rates for the final evaluation, as high as 31% for CIFAR-10 patching, but I found none for queries during discovery. Average CIFAR-10 time is about 41 seconds per filter for input robustness (author-computed), so I suspect the limit binds often. It also matters for hitting sets: a timeout wrongly counted as a blocking set would invalidate the lower bound.

**The baseline is soft.** "Sampling-based" here means testing on the clean input batch itself, with no perturbed samples. The obvious middle option is missing: run a quick adversarial attack inside the ball at each pruning step. That would give no proof, but it might recover much of the robustness far more cheaply.

**"Comparable size" depends on the metric.** Under the test that preserves half the winner's margin over the runner-up, sampled MNIST circuits have 5.18 neurons and are robust 73% of the time. Certified ones have 12.04, more than double.

**Two bookkeeping issues.** The paper lists 31 MNIST components in one table and 34 in another section. The layer sizes 13, 11 and 10 add up to 34, and Table 11's percentages use 34 too. And the introduction says "even infinitesimal perturbations" break sampled circuits, while the tables show 46% of MNIST circuits and 73.7% of CIFAR-10 circuits surviving the smallest radius tested.

**What would change my mind.** Three results would make me far more confident. First, an adversarially sampled baseline that still fails often at the same radius. Second, a monotonicity audit: take certified circuits, add random components, and count how often certification breaks. Third, discovery-time timeout counts, showing that kept components were mostly refuted and not merely undecided.

## What I'd build with this

These are my extrapolations.

- **A two-stage pipeline.** Prune with sampling and adversarial attacks, then spend verifier time only on the final circuit and on the components near the decision boundary.
- **Certified submodules in language models.** The authors note that transformers remain a major challenge for verifiers. A single MLP block or a small attention-only model, with the input region defined in activation space, seems a realistic first target. [Edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning) could supply the candidates.
- **Blocking sets as an interpretability object.** A small group that no circuit can live without is arguably a better handle on a mechanism than one sufficient circuit among many. It connects to [circuit completeness](/blog/paper-reading/ai-interpretability/rethinking-circuit-completeness-in-language-models-and-or-and-adder-gates).

You probably cannot certify your language-model circuit this year. You can state the region of inputs and patches over which you believe it holds, and then try hard to break it there.

## References

- Itamar Hadad, Guy Katz, Shahaf Bassan. *Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees.* ICLR 2026. [arXiv:2602.16823](https://arxiv.org/abs/2602.16823) · [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009290)
- Related on this site: [The computational complexity of circuit discovery](/blog/paper-reading/ai-interpretability/the-computational-complexity-of-circuit-discovery-for-inner-interpretability), [Finding transformer circuits with edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning)
