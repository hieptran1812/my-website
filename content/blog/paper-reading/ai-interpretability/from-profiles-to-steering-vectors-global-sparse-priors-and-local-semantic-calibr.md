---
title: "From Profiles to Steering Vectors: How GLASS Personalizes Text With Two Activation Offsets"
publishDate: "2026-12-30"
date: "2026-12-30"
description: "How GLASS turns a user's writing history into one SAE-averaged vector and a bank of contrastive per-scenario vectors, what its tables support, and where the paper disagrees with itself."
tags:
  [
    "paper-reading",
    "ai-interpretability",
    "activation-steering",
    "sparse-autoencoders",
    "personalization",
    "text-generation",
    "representation-engineering",
    "llama-3",
    "emnlp-2026",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "From Profiles to Steering Vectors: Global Sparse Priors and Local Semantic Calibration for Personalized Text Generation"
  authors: "Liuji Chen, Zeyu Zhang, Xinyuan Zhang, Shuai Nie, Qiang Liu, Shu Wu, Liang Wang"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.438/"
---

> [!tldr]
> - **The goal:** make a frozen LLaMA-3-8B write like a specific user, with no training and no history pasted into the prompt.
> - **The method (GLASS):** one *global* vector, built by averaging sparse autoencoder codes over the user's past answers, plus one *local* vector per scenario cluster, built as a positive-minus-negative difference of activations. Both are added to the residual stream during generation.
> - **The headline:** first place on 11 of 12 metric cells across four LaMP and LongLaMP tasks. The margin over the best other method is large on short tasks and close to zero on one long task.
> - **The catch:** only the global vector touches a sparse autoencoder, the decoded average is close to a plain mean of reconstructions, and the appendix layer table runs in the opposite order to the paper's own analysis.

Ask a language model for a headline and you get a competent, generic headline. Ask a particular journalist and you get *their* headline: their capitalization, their length, their habit of leading with the company name. Personalized text generation is the attempt to close that gap from the user's past writing.

Three families of methods compete for the job. Retrieval pastes past examples into the prompt, which costs latency and drags in their topics. Per-user fine-tuning (LoRA-style adapters) learns the style into weights, which means training and storing something for every user. Activation steering computes a vector from the history and adds it to the model's hidden state while it writes, which is cheap on both counts.

The paper, by Chen, Zhang and colleagues, starts from a complaint about that third family. A steering vector built from a user's history carries the *content* of that history along with the style. A reviewer who mostly reviews bathroom fittings hands you a vector that knows about towel bars. The authors call this leftover content "semantic residue", and their answer is GLASS (Global and Local Activation Steering with Sparse priors).

This is a reading of the EMNLP 2026 proceedings PDF (21 pages). Numbers marked as mine are computed from the paper's tables and are not stated by the authors.

## Background in three ideas

**Residual stream.** A transformer keeps one running vector per token, and each layer reads it and adds to it. In the paper's notation $h_l$ is that vector at layer $l$. For LLaMA-3-8B it has a few thousand dimensions and there are 32 layers.

**Activation steering.** At inference time you add a fixed vector to the running state:

$$
h'_l = h_l + \alpha \, v
$$

Here $v$ is the steering vector and $\alpha$ is a scalar strength. Nothing is trained. The whole art lies in choosing $v$, the layer $l$, and $\alpha$. It is like turning one knob on a mixing desk: the song stays the same, but one quality gets louder.

**Sparse autoencoder (SAE).** A dense activation mixes many concepts in the same numbers. An SAE is a small network that rewrites it as a much longer list of mostly zero "features", then rebuilds the original from the ones that fired:

$$
f = \mathrm{ReLU}(W_e h + b_e), \qquad \hat h = W_d f + b_d
$$

The encoder weights $W_e$ and bias $b_e$ produce the sparse code $f$. The decoder $W_d$ and $b_d$ turn it back into an approximate activation $\hat h$. Training minimizes reconstruction error plus an L1 penalty on $f$, which is what pushes most entries to zero. The bet is that individual features are cleaner than raw coordinates. That bet is only partly safe: features can split, absorb each other or fire densely, as covered in the posts on [feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) and [dense SAE latents](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs).

## The motivating experiment

Before presenting the method, the authors perturb user histories on LaMP-4 in two ways: change the length of the history, or change its topic. Then they measure how much downstream performance drops when style vectors come from the perturbed data. A method that captures pure style should barely notice.

![Radar chart of performance drop in percent under length shift and cross-topic shift for activation, contrastive and SAE steering](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-fig2.webp)

*Figure 1 of the paper: performance drop under distribution shift on LaMP-4, lower is better. Credit: Chen et al., EMNLP 2026.*

The SAE-based vectors (dark squares) sit near the centre. They drop 0.35% on ROUGE-1 under length shift against 3.66% for plain activation steering and 1.80% for contrastive steering. Under cross-topic shift the SAE drop on ROUGE-1 is 0.03%.

Two cautions. All three methods drop by less than 4%, so this is a contest among small numbers. And the introduction points to Section 4.5.1 for the perturbation setup, but that section discusses the result without describing how the positive and negative pairs were built or sized. I could not reconstruct the experiment from the text.

## The pipeline

![Overview diagram of GLASS offline style-vector bank construction with global sparse averaging and local contrastive extraction](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-fig1.webp)

*Figure 2 of the paper: offline construction of the style-vector bank. Credit: Chen et al., EMNLP 2026.*

GLASS has an offline stage and an online stage. Offline, for each user, it builds one global vector $v_G$ and a set of local vectors $v_C^{(k)}$, one per scenario cluster $k$. Online, it routes a new request to the nearest cluster and adds $v_G$ and that cluster's $v_C$ at two different layers.

The split mirrors how people write. Some habits travel everywhere (sentence length, hedging, favourite phrases). Others depend on the occasion, such as a formal email against a forum rant.

## The global vector: average the codes, then decode

The user's history is a set of pairs $D_u = \{(x_i, y_i)\}$, where $x_i$ is a task prompt and $y_i$ is what the user actually wrote. Each pair is fed through the model with teacher forcing, meaning the model is made to read the user's real answer token by token. At layer $L_G$ GLASS grabs the hidden state $h_{i,j}$ for every answer token $j$, encodes it, and averages:

$$
z_{i,j} = \mathrm{ReLU}(W_e h_{i,j} + b_e), \qquad \bar z_G = \frac{1}{N_{token}} \sum_{i} \sum_{j} z_{i,j}, \qquad v_G = W_d \bar z_G + b_d
$$

$N_{token}$ is the total number of answer tokens across the history. So the recipe is: encode every token, average the sparse codes, decode the average once. The analogy is averaging each ingredient across many recipes before cooking a single dish.

Here is the part worth slowing down on. The decoder is affine, meaning a matrix multiply plus an offset, and an affine map commutes with averaging:

$$
v_G = W_d \Big( \frac{1}{N} \sum_t z_t \Big) + b_d = \frac{1}{N} \sum_t \big( W_d z_t + b_d \big) = \frac{1}{N} \sum_t \hat h_t
$$

This is my algebra, not a statement in the paper. It says $v_G$ is exactly the mean of the SAE *reconstructions* of the user's answer tokens. A tiny example makes it concrete. Take three decoder directions A = (2, 0), B = (0, 1), C = (1, 1) and offset (1, 1). Three tokens fire A once, B twice and C once, which reconstruct to (3, 1), (1, 3) and (2, 2). Their mean is (2, 2). Decoding the mean code (1/3, 2/3, 1/3) gives (2, 2) too.

![Toy geometry showing that decoding the average sparse code lands on the average of the decoded token points](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-1.webp)

*Redrawn toy example (mine): each token uses one feature, but the averaged code uses all three, and the decoded result is just the centroid of the reconstructions.*

Two consequences follow. First, the sparsity is gone by the time the vector is used: the averaged code switches on every feature that fired anywhere. Nothing selects "style features" and discards "topic features". Second, whatever the SAE does to remove content must happen inside reconstruction, by dropping the part of $h$ the dictionary cannot express. That residual error is what separates $v_G$ from a plain mean of activations.

The difference is real but modest on the one task where the paper isolates it. On LaMP-5, replacing SAE mean pooling with a dense mean moves ROUGE-1 from 0.4620 to 0.4403, and ROUGE-L from 0.4064 to 0.3829 (Table 10). The same table shows max pooling at 0.0308 ROUGE-1 and last-token pooling at 0.0001, which the authors read as averaging being essential. My reading: values that close to zero look like broken generations, probably because max pooling inflates the decoded vector's norm. The paper reports no norms, so that is a guess.

## The local vector: scenarios and contrast

### Clustering

Prompts $x_i$ are embedded with TF-IDF (word counts weighted by rarity) and grouped by K-means. The number of clusters $K$ is chosen to maximize the silhouette score, a measure of how tight and separated the clusters are. At test time the new prompt goes to the nearest centroid.

This is deliberately simple. TF-IDF clusters by vocabulary, so a "scenario" here is closer to a topic than to a register. Adaptive $K$ beats a fixed $K$ on LongLaMP-3, 17.42 against 16.35 ROUGE-1 (Table 9, values scaled by 100).

### Priming

Before mining local directions, GLASS nudges the model toward the user with the global vector it just built:

$$
\tilde h_{L_G} = h_{L_G} + \gamma \, v_G
$$

The primed model is written $\tilde M$. The intent is that candidate examples are ranked, and positive activations are read, from a model that already leans toward the user's voice.

### Positive and negative contexts

Each cluster is split into anchors (held-out targets) and candidates. For an anchor prompt $x_a$, every candidate from the same cluster is tried as a one-shot demonstration on the primed model, scored by ROUGE-L against the user's real answer $y_a$. The top $n$ candidates form the positive context $S^+$. The negative context $S^-$ is $n$ random examples from *other* users, with no cluster constraint.

An anchor survives only if its positive context beats its negative one, $s_a^+ \gt s_a^-$. This is a sensible noise filter: if the user's own examples do not help, there is no style signal to read for that anchor.

### The subtraction

For positives, the primed model reads the user's real answer and GLASS records layer $L_C$. For negatives, the *unprimed* model generates its own answer from $S^-$, and GLASS records layer $L_C$ on those generated tokens. Each side is mean-pooled over its answer tokens, and the cluster vector is the average difference:

$$
v_C^{(k)} = \mathbb{E}_{(x_a, y_a) \sim A_k} \big[ \bar h_a^+ - \bar h_a^- \big]
$$

Note what this vector is made of. It is a dense activation difference. **No sparse autoencoder appears in it**, so the paper's "sparse priors" reach the local vector only through the priming add.

![Side by side comparison showing the positive and negative sides of the local vector differ in demonstrations, model and answer text](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-2.webp)

*Redrawn (mine): the two sides of the subtraction differ in three ways at once, so the difference is not a pure "this user against other users" direction.*

A clean contrast changes one thing. This one changes three: whose demonstrations are in the prompt, whether $v_G$ was added, and whose words are being read (the human's real text against the model's own output). Since both sides answer the same $x_a$, the topic of the task largely cancels, which is the authors' argument. But the gap between human prose and model prose stays in, and so does some propagated effect of the priming. That may well help generation. It does make "local style" a generous name for the result.

## Inference: two adds, two layers

The online stage is short. Assign the request to cluster $C^*$, fetch $v_C^*$, and add both vectors at every decoding step:

$$
\tilde h_{L_G} = h_{L_G} + \alpha \, v_G, \qquad \tilde h_{L_C} = h_{L_C} + \beta \, v_C^{*}
$$

No demonstrations go into the prompt. The settings are chosen per task on validation data (Table 4):

| Task | What the user writes | Max tokens | Global layer, strength | Local layer, strength |
| --- | --- | --- | --- | --- |
| LaMP-4 | news headline | 100 | 19, 0.8 | 23, 0.2 |
| LaMP-5 | paper title | 150 | 19, 0.4 | 23, 0.6 |
| LongLaMP-3 | product review | 450 | 19, 0.4 | 23, 0.8 |
| LongLaMP-4 | Reddit post | 400 | 19, 0.4 | 23, 0.7 |

Keep the layer columns in mind. We return to them.

## Results

The backbone is LLaMA-3-8B with a pretrained EleutherAI SAE. Each dataset is evaluated on 200 users with history size ${k=5}$ for every method. Metrics are ROUGE-1, ROUGE-L (word and word-sequence overlap with the user's real text) and a GPT-5 judge scoring five personalization criteria from 1 to 5.

![Table 1 of the paper comparing GLASS against retrieval, fine-tuning and steering baselines on four LaMP and LongLaMP tasks](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-fig3.webp)

*Table 1 of the paper: ROUGE and judge scores for all methods. Credit: Chen et al., EMNLP 2026.*

GLASS is first in 11 of 12 cells. The exception is LongLaMP-3 ROUGE-1, where Fints reaches 0.2034 and GLASS 0.1742, fourth place. The useful question is how far ahead GLASS is, so here are ROUGE-L gaps against the best *other* method (percentages are my computation).

![Bar chart of ROUGE-L for GLASS against the best other method on four datasets, with the lead shrinking to almost nothing](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-3.webp)

*Redrawn from Table 1: the lead is 7.6% on LaMP-4, 5.4% on LaMP-5, 3.3% on LongLaMP-3 and 0.3% on LongLaMP-4.*

On LongLaMP-4 the R-L score is 0.0947 against 0.0944 for OPPU, a per-user fine-tuning method. With 200 users and no confidence intervals or significance tests anywhere in the paper, that is a tie. The honest summary is "clearly ahead on short outputs, level with fine-tuning on long ones, at far lower cost".

That last part is the strongest practical case. Table 12 reports about 30 seconds and under 0.01 MB per user for GLASS, against about 140 seconds and 18 MB for personalized LoRA. One small wrinkle of my own arithmetic: one dense vector of 4,096 values in 16-bit precision is about 8 KB, so the storage bound leaves room for roughly one vector, not a global vector plus $K$ local ones. The savings remain large either way, but the exact figure looks optimistic. (The 4,096 width is LLaMA-3-8B's, not a number from this paper.)

The baselines deserve a look too. In-context learning and RAG score *below* the no-personalization run on ROUGE for LaMP-4 and far below it on LaMP-5 (0.1618 against 0.4433 ROUGE-1 for ICL). Showing a model the user's own titles should not make its titles that much worse, unless the few-shot prompt format or the base-versus-instruct choice went wrong. The paper does not discuss it, so treat the retrieval rows with caution.

The judge scores also sit low on the scale. GLASS averages 2.09, 2.16, 2.13 and 1.99 out of 5. It wins, but the judge does not think the text sounds much like the user.

## Ablations: which vector does the work

![Bar charts of ROUGE-1 on LaMP-4 and LaMP-5 for no personalization, without global vector, without local vector and full GLASS](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-4.webp)

*Redrawn from Tables 1 and 2: removing the global vector costs more than removing the local one on both datasets.*

Table 2 removes one vector at a time. Set against the unpersonalized baseline, the picture is sharper than the raw numbers suggest (shares are mine):

| Setup | LaMP-4 ROUGE-1 | Share of gain kept | LaMP-5 ROUGE-1 | Share of gain kept |
| --- | --- | --- | --- | --- |
| No personalization | 0.1547 | 0% | 0.4433 | 0% |
| Without global vector | 0.1624 | 24% | 0.4447 | 3% |
| Without local vector | 0.1772 | 69% | 0.4670 | 54% |
| Full GLASS | 0.1872 | 100% | 0.4875 | 100% |

The global vector carries most of it. The local vector alone does almost nothing on LaMP-5, yet the two together beat the sum of their separate effects there. That fits the idea that the global vector sets the user's register and the local one adjusts within it.

The paper then says that "removing SAE leads to the largest performance drop" and cites Table 2 as evidence. Table 2 does not remove the SAE. It removes $v_G$, which is the vector that happens to use the SAE. The test that would support the sentence is $v_G$ built from a dense mean versus $v_G$ built through the SAE, which appears only in Table 10 (LaMP-5) and Table 3 (LongLaMP).

A separate ablation drops the negative branch entirely, building $v_C$ from positive activations only. On LongLaMP-3 ROUGE-1 falls from 17.42 to 12.92 and ROUGE-L from 12.88 to 10.92 (Figure 4). So the subtraction matters a lot, even if what it subtracts is mixed.

Table 3 swaps SAEs: two 64× dictionaries perform alike (0.1778 and 0.1771 on LongLaMP-3), an 8× one does worse (0.1467), and no SAE gives 0.1148. Two things do not line up. The caption says these are ROUGE-L values, but GLASS's ROUGE-L on LongLaMP-3 is 0.1288 in Table 1, so they look like ROUGE-1. And Section 4.1.3 says the default is a 32× EleutherAI SAE, while Table 3 lists an EleutherAI SAE at 64×.

## Layers and strengths: where the paper disagrees with itself

![Grid of line charts showing ROUGE against steering layer and strength for global-only and local-only vectors on LaMP-4 and LaMP-5](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-fig4.webp)

*Figure 6 of the paper: layer and strength sweeps for each vector alone. Credit: Chen et al., EMNLP 2026.*

The sweeps show the familiar steering pattern. Shallow layers are unreliable, strength is non-monotonic, and too large a coefficient at an early layer can wreck the output, most visibly for $v_G$ on LaMP-5. The same lesson appears in geometric studies of [trait steering interference](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

The interpretation is where it gets odd. The main text says the global vector works better in upper layers and the local one complements it at intermediate layers. Appendix D.8 is specific: the best pairwise region has the global vector around layer 21 and the local one around layer 15, with ROUGE-L 0.162 in Figure 7. Table 4, the configuration actually used, puts the global vector at layer 19 and the local vector at layer 23, the reverse order.

![Two layer ladders comparing the analysis order, local below global, with the configuration table order, global below local](/imgs/blogs/from-profiles-to-steering-vectors-global-sparse-priors-and-local-semantic-calibr-5.webp)

*Redrawn (mine): the appendix analysis and the final configuration table order the two vectors differently.*

There may be a benign explanation: Figures 7 and 8 do not name their dataset, and the final values were picked per task on validation data after accounting for interactions. But Table 4 uses the same pair of layers for all four tasks, and the pairwise grid never evaluates 19 with 23. The design story "coarse profile high, fine calibration in the middle" is not what was run.

The same table puts the priming add at layer 23 as well, although the priming equation writes it at $L_G$, the global layer. If priming really happens at layer 23 and positives are read after the add, then $\bar h^+$ contains $\gamma v_G$ literally, and $v_C$ carries a copy of the global vector (with $\gamma$ equal to 1.0 on LaMP-5). I cannot tell from the paper where the hook sits. The released code at the authors' GitHub repository would settle it.

## Smaller things worth knowing

**History size.** Table 11 reports LaMP-4 ROUGE-L of 15.83 at one history item, against 16.40 at five and 16.21 at ten, so more history does not help monotonically. It also raises a puzzle: with a single item there is no way to have both an anchor and a candidate in the same cluster, so it is unclear what the local vector is at ${k=1}$.

**Latency.** Figure 5 lists GLASS at 0.88 seconds per LaMP-4 query and the unsteered model at 1.22, and 1.63 against 3.65 on LaMP-5. Adding vectors cannot make a forward pass cheaper. The likeliest cause is that steered outputs are shorter, which the paper does not report, so these are not like-for-like speed numbers.

**Case studies.** Appendix F shows GLASS picking up real habits, such as a reviewer's "One must consider" phrasing. It also shows the steered Reddit post opening with "I have previously tried to use the hide mechanic vs. AI a lot", a personal history that the input gives no basis for. Imitating a voice can mean inventing that person's experiences, which matters for any product that writes under someone's name.

## How it compares

| Approach | Per-user cost | Where style lives | Main weakness |
| --- | --- | --- | --- |
| Retrieval or ICL | Stored history, longer prompts | Demonstrations | Copies topics, adds latency |
| Per-user LoRA | Training run and adapter weights | Weights | Scales poorly with users |
| [Contrastive activation steering](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering) (StyleVector) | One vector | One dense difference | One register for everything |
| GLASS | About ${K+1}$ vectors | SAE-averaged profile plus per-cluster differences | More layers and strengths to tune |

StyleVector is the closest relative: it contrasts the user's text with the model's own text, which is also the heart of GLASS's local vector. GLASS adds the cluster routing and the second stream. For a different take on whether a learned direction is a reusable "trait", see the post on [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models).

## When it fails, and what to copy

The method inherits the limits of steering. Strength and layer are tuned per task on validation data, which a new deployment may not have. A new user has too little history to cluster. And a user who writes in clashing registers is only as well served as TF-IDF can separate them.

The idea I would lift is the structure, a stable profile vector plus a routed situational correction. It is cheap to try: compute a mean-difference vector per user, then add a second one per scenario, and check the second still helps after the first. The SAE step is the part I would ablate first, since it is the piece with the thinnest direct evidence.

**What would change my mind.** Three experiments would move me. First, the full GLASS with $v_G$ built from a dense mean instead of SAE reconstructions, on all four datasets: if the gap matches Table 3's large drop everywhere, the sparse prior is doing real work. Second, confidence intervals over users for Table 1, since two of the four margins are small. Third, a content-leakage measure (topic overlap between output and history) showing that GLASS copies less than dense steering, because that is the actual claim and ROUGE cannot test it.

## References

- Liuji Chen, Zeyu Zhang, Xinyuan Zhang, Shuai Nie, Qiang Liu, Shu Wu, Liang Wang. *From Profiles to Steering Vectors: Global Sparse Priors and Local Semantic Calibration for Personalized Text Generation.* EMNLP 2026, pages 10062 to 10082. [https://aclanthology.org/2026.emnlp-main.438/](https://aclanthology.org/2026.emnlp-main.438/)
- Code released by the authors: [https://github.com/zzFestinaLente/GLASS](https://github.com/zzFestinaLente/GLASS)
- Related on this site: [Personalized text generation with contrastive activation steering](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering)
