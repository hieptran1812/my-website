---
title: "From Tokens to Words: On the Inner Lexicon of LLMs"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How an LLM that only ever sees word fragments rebuilds whole words inside its early layers, the evidence that feed-forward layers do the lookup, and how to turn that into new vocabulary entries without touching the model's weights."
tags:
  - paper-reading
  - tokenization
  - inner-lexicon
  - detokenization
  - logit-lens
  - patchscopes
  - representation-learning
  - mechanistic-interpretability
  - large-language-models
  - iclr-2025-poster
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "From Tokens to Words: On the Inner Lexicon of LLMs"
  authors: "Guy Kaplan, Matanel Oren, Yuval Reif, Roy Schwartz"
  venue: "ICLR 2025, arXiv 2410.05864"
  url: "https://arxiv.org/abs/2410.05864"
---

> [!tldr]
> **Claim.** A language model fed sub-word fragments rebuilds the whole word inside its early and middle layers, and stores the result at the word's last token.
> **How it happens.** In two steps: attention in the first couple of layers copies the earlier fragments into the last one, then feed-forward layers write in a vector for the full word.
> **Strongest evidence.** Zeroing the roughly 5% of feed-forward updates that spell the word drops retrieval from 85% to 18%. Removing the same number of random updates does almost nothing.
> **Most surprising result.** Take the last-token vector of a three-token word, feed it back in as if it were one input embedding, and Llama2-7B can repeat the word in 64% of cases. It never saw such a vector as input in training.
> **Where it falls short.** About 23% of multi-token words are never recovered from any layer, and in Arabic only 16% of the attempted words can be turned into new vocabulary entries.

Type "unhappiness" into Llama2 and the model does not receive a word. In the paper's running example it receives three pieces: `un`, `h`, `appiness`.

Yet the model handles the word perfectly well. Somewhere between the input and the output, three meaningless chunks became one meaningful thing. This paper asks where that happens, which part of the network does it, and whether we can use the result.

The authors call the process **detokenization**: undoing, inside the network, the splitting that the tokenizer did outside it. Their bigger claim is that the model keeps an **inner lexicon**, a set of words it recognises that is larger than the tokenizer's official vocabulary.

## Background: two ideas you need

**Tokenizer.** Most models use byte-pair encoding (BPE), which keeps frequent words whole and cuts rare ones into smaller pieces. A word in the vocabulary has its own learned vector. A word outside it does not.

**Residual stream.** Each token has a running vector that passes through every layer. Each layer reads it, computes something, and adds the result back. For the last token of a word, one layer does this:

$$
h_\ell = h_{\ell-1} + a_\ell + m_\ell
$$

Here $h_\ell \in \mathbb{R}^d$ is the token's hidden state after layer $\ell$, and $d$ is the hidden size. The term $a_\ell$ is what attention adds (information from other tokens). The term $m_\ell$ is what the feed-forward network, or FFN, adds (information computed from this token alone). (The notation is mine.)

That split matters for the whole paper. Attention can *move* information between positions. The FFN cannot see other positions, so it can only *look something up* based on what is already there.

## The idea in one picture

Think of a librarian who receives a torn title slip in three pieces. First she lines the pieces up on one desk. Then she recognises the title and fetches the full catalogue card. After that she works from the card and ignores the scraps.

Lining up the pieces is attention. Fetching the card is the FFN, which adds a vector meaning "unhappiness". Ignoring the scraps is what attention does in later layers.

![Token grid showing the last sub-word's hidden state absorbing the earlier fragments and then turning into a single whole-word vector as depth increases](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-1.webp)

Read the right-hand column. The last token starts as a fragment, becomes a mixture, and ends as one coherent thing. The other columns never become the word, because a left-to-right model can only finish the word at its final piece.

In the authors' own version, the right half shows the test they use to prove it.

![Figure 1 from Kaplan et al. (2025): sub-word tokens are aggregated by attention, the word is retrieved by the FFN layers, and the resulting vector can be patched into another prompt](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-fig1.webp)

## Does the model know a word from a non-word?

**The setup.** If the model treats real words and junk the same way, there is no lexicon to look for. So the authors take 10,000 distinct words from the Gutenberg corpus that Llama2 splits into two, three or four tokens.

They then build fake words by shuffling the pieces. A piece that came from the end of a real word stays at the end of a fake one, so `ing` is still a suffix. This stops a classifier from winning just by noticing pieces in odd positions.

**The mechanism.** For each layer of Llama2-7B, take the hidden state of the last token. Classify it by looking at its four nearest neighbours among labelled examples and taking a vote. This is a k-nearest-neighbours probe with $k = 4$ and plain Euclidean distance, trained on 80% of the data and tested on the other 20%.

This probe has no weights to train, so if it works, the two groups already sit in different regions of the space.

![Figure 2 from Kaplan et al. (2025): how nonwords are built by shuffling word pieces, and probe accuracy per layer for the last token and the penultimate token](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-fig2.webp)

**What happens.** The curve has three parts:

- **First layers:** close to chance. The model has not combined the pieces yet.
- **Layers 2 to 6:** a sharp rise.
- **Layers 6 to 20:** a stable plateau, peaking at 89% at layer 13, then a small drop.

**The control that matters.** Maybe the probe just detects pieces that often appear together. To test this, the authors repeat the experiment on the *second-to-last* token of longer words. That token also follows its usual neighbours, but the word is not finished yet.

Accuracy there reaches only 61%. So the signal is mostly about a *completed* word, not about familiar neighbours.

The mistakes fit a lexicon with limited coverage. Real words labelled as junk tend to be rare, such as "Unitarianism". Junk labelled as real tends to look like a word, such as "nonwith".

This echoes a result I covered in [do language models know which entities they know](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models). Something similar happens here, one level down.

## Reading the word out: the logit lens, pointed backwards

**The problem.** "This is some real word" is weak. We want to know if the vector says *which* word. For that we need a way to translate a hidden state into a word.

**The intuition.** Every word in the vocabulary already has a reference vector: its input embedding. So take the hidden state and ask which reference vector it points at most closely. It is a paint sample held against a colour chart.

**The mechanism.** The standard tool is the **logit lens**. It compares a middle-layer hidden state with the *output* matrix, which tells you what the model would predict next. The authors want the *current* word, not the next one, so they compare with the *input* embedding matrix instead.

**The math.** Let $E \in \mathbb{R}^{V \times d}$ be the input embedding matrix, with one row $e_t$ for each of the $V$ vocabulary tokens. The lens reads out:

$$
\text{lens}(h_\ell) = \arg\max_{t \in V} \; e_t^\top h_\ell
$$

The dot product $e_t^\top h_\ell$ is large when the two vectors point the same way. The **rate of retrieval** at layer $\ell$ is the share of words for which the lens returns the right one. The authors also check cosine similarity, which ignores vector length, and get nearly identical curves.

**The trick for ground truth.** The lens can only name words that are in the vocabulary, and those are single tokens that need no detokenization. So the authors break them on purpose. They take `cats`, a single token, and feed it as `ca` + `ts`. If the model rebuilds the word, the state at `ts` should point at the embedding of `cats`.

**A tiny worked example.** These numbers are invented, in two dimensions. Take three embeddings:

- $e_{\text{cats}} = (1, 0.2)$
- $e_{\text{ts}} = (0.1, 1)$
- $e_{\text{dog}} = (-0.5, 0.5)$

Early on, the state at `ts` is $h = (0.2, 0.9)$. Its scores are 0.38 for `cats`, 0.92 for `ts` and 0.35 for `dog`. The lens says `ts`: still just a fragment.

Now an FFN layer adds the update $m = (0.9, -0.6)$. The state becomes $(1.1, 0.3)$, and the scores become 1.16, 0.41 and −0.40. The lens now says `cats`. The ablation later asks what happens if we delete $m$.

Here is the same measurement as a short sketch in code. It is mine, not the authors' release, and uses the cosine version.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "meta-llama/Llama-2-7b-hf"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).cuda()
E = model.get_input_embeddings().weight          # (V, d)

def lens_per_layer(context_ids, pieces):
    """Which vocabulary token does the last piece resemble at each layer?"""
    ids = context_ids + tok.convert_tokens_to_ids(pieces)
    with torch.no_grad():
        out = model(torch.tensor([ids]).cuda(), output_hidden_states=True)
    names = []
    for h in out.hidden_states[1:]:              # skip the raw embeddings
        sims = F.cosine_similarity(h[0, -1][None].float(), E.float(), dim=-1)
        names.append(tok.convert_ids_to_tokens(int(sims.argmax())))
    return names

# "cats" exists as one token; force the model to read it as two.
ctx = tok("The house was full of", add_special_tokens=True).input_ids
print(lens_per_layer(ctx, ["▁ca", "ts"]))        # look for "▁cats"
```

### What they find

![Figure 3 from Kaplan et al. (2025): rate of retrieval by layer for single-token words that were split or misspelled, and for naturally multi-token words](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-fig3.webp)

The left panel is the logit-lens experiment on Llama2-7B.

- **Artificial splits.** Retrieval climbs in the early layers and peaks above 80% around layers 15–17. Counting a word as found if *any* layer names it, 93.2% are recovered.
- **Typos.** Swapping, deleting or inserting a letter also shatters a word into odd pieces: "develpoment" becomes `de`, `vel`, `p`, `oment`. The model still lands on the correctly spelled word about 40% of the time at the peak, and 66% of the time in at least one layer.

No simple rule for gluing pieces together turns those fragments into `development`. The model must be mapping a damaged input to something it already knows.

**Why does it fade later?** Retrieval drops in the deeper layers. The authors' suggestion is that the model stops representing the current word and starts preparing its prediction of the next one. That fits a wider pattern in which [middle layers often hold the richest representations](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models).

## Words with no reference vector: Patchscopes

**The problem.** The logit lens needs a reference vector, and "unhappiness" has none. The colour chart has no entry for this paint.

**The intuition.** If you cannot look the vector up, ask the model. Hand it the vector as though it were a word and say "repeat this".

**The mechanism.** The tool is called **Patchscopes**, and here it takes three steps:

1. Run the multi-token word through the model with 100 tokens of context before it. Save the last token's hidden state at layer $\ell$.
2. Start a new run with the prompt `Repeat this word twice: 1) X 2)`. In place of the embedding of `X`, insert the saved vector.
3. Let the model generate. It counts as a success only if all of the original word's tokens come out.

$$
\text{retrieved}_\ell(w) = \mathbb{1}\big[\, \text{generate}(P[X \leftarrow h_\ell(w)]) = w \,\big]
$$

Here $P$ is the prompt, $h_\ell(w)$ is the saved state for word $w$, and $\mathbb{1}[\cdot]$ is 1 when the condition holds and 0 otherwise.

This is a demanding test: the vector comes from the middle of the network, is placed at the bottom, and must yield every token of the word on its own.

**The result.** In the right panel of Figure 3, vectors from layers 5 to 7 are repeated correctly 64% of the time. Over all layers, 77.4% of words work in at least one.

**When it fails.** The other 22.6% are never recovered from any layer. The authors read this as the edge of the lexicon: words the model does not store as a unit. Plausible, but a failure could also mean the prompt did not work on that vector.

The authors report similar trends for Llama3-8B, Mistral-7B and Yi-6B.

## Stage 1: attention gathers the pieces

Now for *how* the word appears. Since the FFN cannot see other tokens, attention has to go first and carry the fragments over.

**The measurement.** The authors take 5,571 two-token words from WikiText-103. At each layer they measure how strongly the second piece attends to the first. The comparison group is ordinary single-token words and how strongly they attend to whatever word came before.

All tokens look at their neighbour in early layers, so the useful question is whether a fragment does it *more*.

![Strip of 32 layer cells showing where a sub-word attends to its prefix more than a single-token word attends to its previous word, with the first case in layers 1 and 2 and the reverse in layers 3 to 17](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-2.webp)

I drew this strip from the paper's table of significance tests. The pattern is clean where it should be:

- **Layers 1 and 2:** the fragment looks back at its prefix significantly more than an ordinary word looks at its neighbour.
- **Layers 3 to 17:** the reverse, at every layer. The fragment now looks back *less*.
- **Layers 18 to 31:** mixed. The authors do not see a coherent story there and say so.

In the authors' figure, attention to the prefix falls by up to about 90% after the early peak. The librarian has thrown away the scraps.

**A caution.** Attention weights show where a head looks, not whether what it copied mattered. The authors do not block this attention to see if words stop forming, so this stage has weaker support than the next.

## Stage 2: the feed-forward layers fetch the word

**The intuition.** Earlier work describes FFN layers as a **key-value memory**. A key is a pattern the layer recognises in the input. The matching value is a vector that gets added to the stream. Words could be stored this way too: the key is "these fragments together", and the value is "this word".

**The mechanism.** Apply the lens not to the running state $h_\ell$, but to the FFN's own contribution $m_\ell$:

$$
\text{lens}(m_\ell) = \arg\max_{t \in V} \; e_t^\top m_\ell
$$

If the FFN is the source of the word, its update should name the word *before* the running state does. In the toy example, $m = (0.9, -0.6)$ scores 0.78 for `cats` and −0.51 for `ts`.

![Figure 4 from Kaplan et al. (2025): word retrieval from FFN updates and from hidden states, per layer and cumulatively](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-fig4.webp)

On the typo dataset:

- The word shows up in the FFN updates a few layers *before* it shows up in the hidden state.
- At its best single layer, the FFN rate is *lower* than the hidden state's best.
- Counted cumulatively, the FFN updates name the right word at some layer 70% of the time, ahead of the hidden state.

The last two points fit together if different words are fetched at different layers. The authors call this a **soft lexicon**: a word may be built from several vectors, in more than one layer.

### The ablation

Timing is only a hint. To show cause, you have to remove the updates.

**The setup.** Take single-token words ending in "ing", "ion" or "est", and split them at the suffix: "eating" becomes `eat` + `ing`. Use the lens to find the FFN updates that name the full word, which is about 5% of the layers. Set those updates to zero. As a control, zero the same number of randomly chosen updates.

$$
h_\ell = h_{\ell-1} + a_\ell + (1 - z_\ell)\, m_\ell, \qquad z_\ell = \mathbb{1}\big[\text{lens}(m_\ell) = w\big]
$$

The switch $z_\ell$ is 1 when the update names the target word $w$, which deletes it, and 0 otherwise. (My notation; the paper uses words.)

![Bar charts of the FFN ablation: word retrieval falls from 85 to 18 percent, and capital-city recall falls from 88 to 41 percent under the targeted ablation against 74 percent for random](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-3.webp)

Retrieval drops from 85% to 18%. The random control has little to no effect.

**Does the model care?** To check, the authors ask a factual question: "The capital of [COUNTRY] is". They split single-token country names in two and run the same ablation.

| Condition | Correct capital |
| --- | --- |
| Country name not split | 95% |
| Split, no ablation | 88% |
| Split, random FFN updates removed | 74% |
| Split, country-naming updates removed | 41% |

Splitting the name costs 7 points, so detokenization is good but not free. From that 88%, random removal costs 14 points, probably because it also damages fact recall, and targeted removal costs 47. The 33-point gap between the last two rows is the part we can credit to the word itself.

**When this argument weakens.** The first ablation is partly circular: the lens picks the updates that point at `cats`, we delete them, and then the same lens finds less `cats`. Some drop is guaranteed by construction. The capital-city test is the real evidence, because it scores the model's answer and not the lens.

## Vocabulary expansion: turning the finding into a tool

If the model already builds a one-vector version of "unhappiness", why keep sending three tokens? Add the vector to the vocabulary and send one.

**The problem.** The input table and the output table each have their own geometry. A mid-layer vector has to be translated before it fits either one.

**The intuition.** Imagine two maps of the same city, one turned sideways. Find landmarks that appear on both, work out the rotation, and you can transfer *any* new point. Here the landmarks are the words already in the vocabulary.

![Two-panel sketch: known words' hidden states are rotated onto their embeddings, and the same rotation carries the new word's vector to a new entry in embedding space](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-4.webp)

**The mechanism**, in three steps:

1. **Extract.** Run the word through the model. Use Patchscopes to find the earliest layer whose state decodes to the full word. Call that state $r$. If no layer works, skip the word.
2. **Map.** Learn one rotation from layer $\ell$ to the input embeddings and another to the output embeddings, using existing vocabulary only. Apply both to $r$.
3. **Refine.** Train a small correction on top, with the whole model frozen.

**The math.** Step 2 is an *orthogonal Procrustes* problem:

$$
T_{\ell,E} = \arg\min_{T} \sum_{t \in V} \lVert T\, h_\ell(t) - e_t \rVert^2 \quad \text{subject to} \quad T^\top T = I
$$

Here $h_\ell(t)$ is the layer-$\ell$ state of vocabulary token $t$ passed in alone, $e_t$ is its embedding, and $T \in \mathbb{R}^{d \times d}$ is the map. The constraint $T^\top T = I$ allows only rotations and reflections, so lengths and angles survive. The output map $T_{\ell,U}$ is the same with the output vectors $u_t$ in place of $e_t$.

Vectors are first divided by their root-mean-square size, and results are scaled back to the typical size of the target table.

Step 3 then adds a learned correction:

$$
e = \hat{e} + W_E\, \hat{e}, \qquad u = \hat{u} + W_U\, \hat{u}
$$

The hats mark the mapped vectors from step 2. $W_E$ and $W_U$ are $d \times d$ matrices that start at zero.

**A tiny worked example.** Again invented numbers. Suppose `cat` has hidden state $(1, 0)$ and embedding $(0, 1)$, and `run` has hidden state $(0, 1)$ and embedding $(-1, 0)$. A quarter turn fits both perfectly.

Now a new word has $r = (0.6, 0.8)$. The same quarter turn sends it to $(-0.8, 0.6)$. Its similarity to `cat` was 0.6 before and is 0.6 after. The word's relations to its neighbours moved with it.

**When it fails.** One rotation per layer assumes the two spaces have roughly the same shape. That is optimistic: there is evidence that [token embedding spaces are quite irregular](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis). The paper does not report results without the refinement step, so we cannot tell how much it repairs.

### Does it work?

The authors expand Llama2-7B on three datasets and measure next-token accuracy. The baseline, **Mean Embed.**, sets the new entry to the average of the word's piece embeddings and then follows the same pipeline.

![Table 1 from Kaplan et al. (2025): token-level accuracy of vocabulary expansion on WikiText-103, PubMed and Arabic Wiki40B](/imgs/blogs/from-tokens-to-words-on-the-inner-lexicon-of-llms-fig5.webp)

- **Overall accuracy is almost unchanged**, down 0.003 to 0.006 against the original model. The averaging baseline loses far more, and collapses on Arabic (0.535 to 0.211).
- **The model uses the new entries.** It predicts the new token correctly 17.1% of the time on WikiText, 18.0% on PubMed and 40.2% on Arabic. The baseline manages 7.1%, 12.3% and 11.7%.
- **The baseline comparison is the point.** Averaging the pieces gives you the scraps. The detokenized state gives you the card.

The payoff is shorter input:

| Dataset | Tried | Added | Token reduction |
| --- | --- | --- | --- |
| WikiText-103 | 14.1k | 10.1k | 10.5% |
| PubMed | 9.5k | 5.4k | 13.5% |
| Wiki40B Arabic | 4.4k | 0.7k | 14.5% |

In Arabic, only 16% of the attempted words made it in, yet it has the largest saving. Each had to appear at least 50 times in the test set, so it is used often.

## What is strong, and what is not

**Strong: many independent angles.** A probe, a lens, a generation test, an attention comparison, an ablation and an application all point to the same story and roughly the same layers. The penultimate-token test and the random ablation each rule out an easy alternative.

**Weak: the missing non-word test.** This is my main objection. The vector contains enough to regenerate "unhappiness". But does it hold a *word*, or just a compressed list of three pieces?

The authors already have the right data to find out: their shuffled non-words. If the model can repeat those from one vector just as well, then "lexicon" is the wrong name for much of this, and "short-term buffer" would be closer. I could not find that test in the paper.

**Weak: numbers that do not line up.** The introduction says an FFN update promotes the full word in 85% of evaluated words. The section that reports the experiment says 70%. The introduction also says performance "even slightly improves" after expansion, but overall accuracy in Table 1 dips slightly on all three datasets. I would quote the numbers in the body.

**Overstated: "finetuning-free".** The original weights are frozen, which is a real benefit. But $W_E$ and $W_U$ are trained on 20M tokens for up to 30 minutes on one GPU. With Llama2-7B's hidden size of 4,096, my arithmetic gives ${2 \times 4096^2}$, about 33.6 million trained values. Cheap, but not zero training.

**Unmeasured: speed.** The paper reports fewer tokens, not latency.

**Possibly optimistic: how words were chosen.** The words to add are those appearing at least $m$ times in the *test* set. A real deployment must pick words before seeing the traffic, and would probably save less.

**What would change my mind.** Three results would:

- If Patchscopes repeated shuffled non-words at close to 64%, I would drop the lexicon reading and call this compression.
- If blocking last-token attention to the prefix in layers 1 and 2 did *not* stop words forming, I would drop the gather-then-fetch order.
- In the other direction, if words added this way kept their meaning on tasks such as question answering, not only next-token accuracy, I would trust the method in production.

## What I would take from this

**If you do interpretability,** read a multi-token word at its *last* token, and not in the first few layers. Anywhere else you are reading a scrap.

**If you serve a specialised domain or a badly tokenized language,** try the expansion method, but check the acceptance rate first: 72.9% on English Wikipedia and 16.0% on Arabic are very different projects.

We treat the tokenizer's list as the set of words a model knows. This paper makes a good case that the list is only the front door, and that the model keeps a larger one inside.

## References

1. Guy Kaplan, Matanel Oren, Yuval Reif, Roy Schwartz. [From Tokens to Words: On the Inner Lexicon of LLMs](https://arxiv.org/abs/2410.05864). ICLR 2025.
2. Code: [schwartz-lab-NLP/Tokens2Words](https://github.com/schwartz-lab-NLP/Tokens2Words).
3. Asma Ghandeharioun et al. [Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models](https://arxiv.org/abs/2401.06102). ICML 2024.
4. nostalgebraist. [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong, 2020.
5. Sheridan Feucht et al. [Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs](https://aclanthology.org/2024.emnlp-main.543/). EMNLP 2024. Concurrent evidence for an implicit vocabulary.
6. On this site: [Do I Know This Entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), [Layer by Layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models), [Token Embeddings Violate the Manifold Hypothesis](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis).
