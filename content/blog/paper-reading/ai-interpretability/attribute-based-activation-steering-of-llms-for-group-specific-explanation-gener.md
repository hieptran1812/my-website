---
title: "Attribute-Based Activation Steering: Explaining One Question to Eleven Kinds of Reader"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Fichtel et al. turn Stack Exchange answers into natural-language attributes, turn those into steering vectors, and what their tables and released code say about specificity, factuality and prompting."
tags: ["paper-reading", "activation-steering", "interpretability", "personalization", "explanation-generation", "steering-vectors", "factuality", "large-language-model", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-fig1.webp"
excerpt: "Steering a model with ten named attributes instead of one blunt group direction tailors explanations more gently. Whether that beats a prompt depends on which model you ask."
paper:
  title: "Attribute-Based Activation Steering of LLMs for Group-Specific Explanation Generation"
  authors: "Leandra Fichtel, Janek Prange, Henning Wachsmuth"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.127/"
---

> [!tldr]
> **Claim.** You can learn how a group of people (game developers, philosophers, pilots and eight others) likes things explained from text its members wrote, express that as short natural-language attributes, and turn those attributes into a steering vector. No training is needed.
>
> **Why it matters.** The vector is assembled from readable parts such as "You include code snippets", so you can see what you are adding and edit it.
>
> **Most surprising result.** On Llama 3.1 8B, putting the extracted attributes into the prompt, with no steering at all, has a better specificity and factuality balance than any steered variant.
>
> **Where it breaks.** Every method that tailors more is less factual. The "best balance" result holds on Qwen only, and the human study gives the attribute prompt to the proposed method and not to its baselines.

Ask a model "How does DNA work?" and tell it the reader is a game developer. A plain prompt tends to return the textbook answer with one sentence about games stapled to the end. Push harder with a strong steering vector and you may get a C# class called `DNA` with a list of 2D points, which is very game-developer and explains nothing.

That gap between "barely tailored" and "no longer an explanation" is the subject of this paper. I read the ACL Anthology version (pages 2929 to 2959, appendices included) and the authors' released code. Numbers I computed myself are marked as author-computed, where "author" means me.

## The problem: there is no data for how to explain to a philosopher

The task has a simple statement. Given a question and a target group $g$, generate an explanation that members of $g$ would find tailored to them, without giving up factual accuracy.

The obvious tools each fail in a specific way:

| Tool | What goes wrong |
| --- | --- |
| Prompt: "explain for game developers" | Prior work cited by the authors finds prompting sensitive to wording and weak at fine-grained adaptation |
| Fine-tuning | Explanation datasets rarely record who the explanation was for |
| Text style transfer | Changes how something is said, not what background it assumes |
| Sparse autoencoder features | Recover latent features that still need a human label |

The authors' bet is that a group's background and abilities show up implicitly in how its members write and what they write about. Stack Exchange is a convenient source: each forum covers one domain, and the paper makes the stated simplifying assumption that whoever answers on the game development forum is a game developer.

Activation steering is the delivery mechanism. A transformer passes a vector (the **activation**) from layer to layer for every token. Add a fixed vector to it during generation and the output shifts in a consistent direction. Think of a tone knob on an amplifier: the song stays the same, the sound changes, and if you turn it far enough you get distortion.

If steering vectors are new to you, the [persona vectors post](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) builds the idea from scratch. The twist here is where the vector comes from.

## The pipeline: from forum answers to ten named attributes

![Figure 2 from Fichtel et al. (2026): explanations from a target group are reduced to style and knowledge attributes, each attribute becomes one activation vector, and the vectors are combined into a steering vector](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-fig1.webp)

The figure shows three steps. Extract attributes, make one vector per attribute, combine them. Most of the engineering is in the first step.

### Extraction is two prompts per description

The method extends Patel et al. (2023), who built interpretable style embeddings by interrogating an LLM. For each sampled answer, a first prompt asks for a paragraph describing one aspect of the writing. A second prompt rewrites that paragraph into short sentences of the form "The author ..."

The authors reuse 92 of Patel's style prompts and write 18 new ones for six types of knowledge: factual, conceptual, procedural, metacognitive, situational and conventional. That is 110 prompts per answer.

Extraction uses 500 answers per group, so 5,500 answers in total. At two inference steps per prompt that is 1.21 million calls to Qwen2.5 7B, which produced 605,000 lists of attributes.

### Filtering shrinks a million phrasings to 1,250

Raw output is noisy and repetitive, so there is a funnel:

1. A larger model (Qwen2.5 72B) labels every sentence as knowledge, style, both or none. Sentences labelled "both" are reassigned to one side, and "none" is dropped. About 190,000 unique style candidates and 1.4 million knowledge candidates survive.
2. Sentences are embedded and clustered at a cosine similarity threshold of 0.85, giving about 31,000 style clusters and 470,000 knowledge clusters.
3. Clusters predicted for more than seven of the eleven groups are too generic and are removed. Clusters seen in fewer than six answers are too rare and are removed.
4. The survivors are taken by frequency, skipping any with cosine similarity above 0.7 to one already chosen.

The result is a shared vocabulary of 1,250 attributes: 340 about style and 910 about knowledge. Every text can now be described as a binary vector $v \in \{0,1\}^{1250}$, one bit per attribute. Averaging those bits over a group gives its **profile** $\bar v_g \in [0,1]^{1250}$, the share of the group's answers that show each attribute.

### Picking the attributes that mark a group

For each group and each attribute, the method computes the **point-biserial correlation**, which is the ordinary Pearson correlation between a yes or no variable (is this answer from group $g$?) and the attribute bit. It keeps the top $m$ style and top $m$ knowledge attributes, with $m$ equal to 3, 5 or 10. The main experiments use 5.

The top picks are recognisable. Game developers get "The author understands game development" at a correlation of 0.68 and "The author includes code snippets" at 0.31. Politicians get "The author understands political dynamics" at 0.59.

Some picks are less flattering. Chemists' second style attribute is the use of the `\ce{}` command, which is a LaTeX macro for chemical formulas. Game developers get "uses // for comments" and computer scientists get "uses backslashes before certain symbols". These are Stack Exchange markup habits, and they are now part of what "explaining like a chemist" means. The electrical engineers' top five style correlations run from 0.148 down to 0.047, which is close to no signal.

### Are the group profiles sensible?

![Figure 3 from Fichtel et al. (2026): pairwise Pearson correlation between group profiles, style in the lower triangle and knowledge in the upper triangle](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-fig2.webp)

Read the two triangles separately. Style correlations (lower left) run from 0.41 to 0.96, while knowledge correlations (upper right) sit much lower and spread wider. Software engineers and game developers share knowledge (0.91), as do politicians and historians (0.93). Electrical engineers and historians are essentially uncorrelated (minus 0.08).

That pattern is what you would hope for: people write explanations in broadly similar ways but know different things. It is a sanity check on the profiles, though, not evidence that a profile captures what a reader needs.

## Turning a sentence into a vector

This is the part that makes the method a steering method and not a prompt builder.

### The contrast pair

**The problem.** A sentence like "The author includes code snippets" is text. Steering needs a direction in activation space.

**The idea.** Show the model the instruction and its negation, and take the difference. Whatever the two share (grammar, the topic of code) cancels, and what is left should point toward "do this". It is the same move as weighing a container empty and full to find the weight of the contents.

**The mechanism.** Style attributes are rewritten in the second person ("You include code snippets"), so they read as instructions. Knowledge attributes are rewritten in the first person ("I understand game development"), the way a user would describe themselves. Each gets a negated twin ("You do NOT include code snippets"). For layer $i$:

$$
a_j^{(i)} = a_j^{+(i)} - a_j^{-(i)}
$$

Here $a_j^{+(i)} \in \mathbb{R}^{d}$ is the activation at layer $i$ for attribute $j$, $a_j^{-(i)}$ is the same for its negation, and $d$ is the hidden size of the model.

The paper does not say which token's activation is read. The released code does: the sentence is wrapped in the model's chat template with an empty system message, and the activation is taken at the **last token** of that templated prompt, from the output of each decoder layer.

![Where the released code reads each attribute vector and where it adds the weighted sum back into the model](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-2.webp)

The figure also shows something the paper's equations do not. The vector is read from the layer's output, the residual stream, but it is added at the output of that layer's **MLP block** (the feed-forward sublayer), by wrapping the module. It applies at every token position, both while reading the prompt and while generating. Adding to the MLP output does reach the residual stream, so this is a reasonable implementation, but anyone reimplementing from the text alone would likely hook the whole layer and might find different best values of the strength and layer range.

### Combining ten vectors into one

The group's steering vector is a weighted combination over its selected attributes $F_{m_g}$:

$$
s_g^{(i)} = \sum_{f_j \in F_{m_g}} \operatorname{softmax}(\bar v_g)_j \; a_j^{(i)}
$$

and at inference it is added with a strength $\lambda$:

$$
\hat a^{(i)}(x) = a^{(i)}(x) + \lambda \, s_g^{(i)}
$$

The symbols: $x$ is the input question, $a^{(i)}(x)$ is the original activation at layer $i$, $\lambda$ is the steering factor, searched from 0.25 to 2.5, and the softmax turns the selected attributes' profile values into positive weights that sum to one.

The paper calls $s_g$ a sum. Because the weights sum to one, it is really a weighted average, which the code confirms: it sets every unselected entry to minus infinity before the softmax.

**How much does the weighting do?** Very little. This is an author-computed bound, not a result from the paper. Softmax is applied to frequencies that all lie between 0 and 1, so the ratio between the largest and smallest weight is at most $e^{1} \approx 2.72$. For two attributes present in 60% and 10% of answers, the ratio is $e^{0.5} \approx 1.65$.

![Illustrative attribute frequencies on top and the softmax weights they produce below, compared with a uniform weight of ten percent](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-1.webp)

So in the illustration, an attribute that shows up six times as often gets only 1.65 times the say. The vector is close to a plain mean of ten contrasts. An ablation with uniform weights would tell us whether the weighting earns its place, and the paper does not report one.

A second consequence is my own hypothesis. All ten contrasts share the same syntactic flip, affirmative minus "NOT". Averaging tends to keep what vectors share and dilute what differs between them. Part of $s_g$ may therefore be a generic "do comply" direction, with the attribute content riding on top. The paper also puts the same attributes into the prompt in one of its two settings, which makes the two effects harder to separate.

## The baselines and how things are scored

The comparison has two baselines, each run with two prompts.

- **Prompting.** A system prompt naming the group ("group"), optionally followed by the $m$ attributes ("group + attributes"). Answers are capped at 200 words by instruction.
- **Mean-difference steering** (Konen et al., 2024). Average the activations of 500 whole answers from the group, subtract the average over all other groups, and add that.

The steering methods search every window of three consecutive layers and ten values of $\lambda$. For Qwen 7B that is 26 windows times 10 strengths, or 260 configurations, each run on 100 validation questions for 11 groups (author-computed from the stated setup and the code's layer count).

Test questions come in two sets: 600 from the ELI5 ("explain like I'm five") benchmark, and 97 science questions from Rooein et al. (2023).

### Specificity is a classifier's opinion

A classifier reads the attribute vector of a generated explanation and guesses which of the eleven groups it was written for. **Specificity** is the probability it gives the intended group:

$$
\text{specificity} = \operatorname{softmax}(c(v))_g
$$

where $c$ maps a 1,250-long attribute vector to eleven scores. Chance is 1 in 11, about 0.09. The classifier reaches 0.852 accuracy on held-out human answers, with an average specificity of 0.801.

Note the loop. The thing being steered (attributes) is also the thing being measured (attributes, predicted from the output by a DeBERTa model). Any method that makes the output exhibit the selected attributes will score well, whether or not the text explains anything.

**Factuality** is FActScore: break the explanation into atomic claims, check each against Wikipedia, and report the share supported. It is computed only on the science questions, which map to Wikipedia titles, and the authors say to read it as a relative measure since an LLM does the checking.

The two are combined with a harmonic mean, $2sf / (s + f)$, which is dragged down by whichever of the two is small.

## Results: specificity is bought with factuality

![Table 1 from Fichtel et al. (2026): specificity, factuality and harmonic mean on the science questions for three models](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-fig3.webp)

The table is dense, so here are the harmonic means alone, with the winner of each column in bold:

| Method (prompt / vector) | Qwen 7B | Llama 8B | Ministral 8B |
| --- | --- | --- | --- |
| group / none | 0.183 | 0.261 | 0.171 |
| group + attributes / none | 0.257 | **0.316** | 0.246 |
| group / mean-difference | 0.213 | 0.285 | **0.274** |
| group + attributes / mean-difference | 0.171 | 0.244 | **0.274** |
| group / attribute vector | **0.313** | 0.289 | 0.188 |
| group + attributes / attribute vector | 0.299 | 0.291 | 0.260 |

The attribute vector is clearly best on Qwen. On Llama it comes second to a prompt, and on Ministral it comes behind the mean-difference baseline. The paper says as much in its results section, but the abstract and conclusion say the approach keeps "the best specificity-factuality balance" without the qualifier.

The Llama rows are worth a closer look. The attribute prompt alone scores 0.410 specificity and 0.258 factuality. Adding the attribute vector on top moves that to 0.448 and 0.215: a small gain in one and a larger loss in the other.

![Specificity against factuality for all eighteen model and method combinations in Table 1, with curves of equal harmonic mean; two nearly coincident points are nudged sideways so both stay visible](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-3.webp)

Plotted together, the eighteen rows trace one downward band. Mean-difference steering sits far right and low: up to 0.803 specificity on Qwen at a factuality of 0.096. Prompting sits upper left. The attribute vector lands between them.

That 0.803 deserves a pause. It matches the 0.801 the classifier gives real human answers on its test set, while the paper's own samples from this method include code with no explanation and a paragraph of circular philosophy about enzymes. A specificity score at the human level says the markers are there, not that the text works.

The paper reports significance with a Wilcoxon signed-rank test. The attribute vector's specificity is significantly above prompting, and its factuality significantly above mean-difference steering. It is not claimed to beat mean-difference steering on specificity, and it does not.

![Figure 4 from Fichtel et al. (2026): per-group harmonic mean for Qwen 7B under prompting, mean-difference steering and the attribute vector](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-fig4.webp)

Per group, the green polygon (attribute vector) encloses the others for most of the eleven groups on Qwen. Prompting is competitive for physicists and biologists, whose style the base model may already produce, and falls to near zero for computer scientists.

### Smaller checks

- **Number of attributes.** Going from 3 to 10 changes little on Qwen (harmonic mean 0.313 to 0.318 with the group prompt), so 5 is not a sensitive choice.
- **A bigger model.** On Qwen 32B, the attribute vector with the group prompt scores 0.249, below the 32B attribute prompt alone at 0.255. With both it reaches 0.342.
- **Who extracts the attributes.** Vectors built from Llama or Ministral extractions have cosine similarity 0.81 to 0.96 with the Qwen-built ones. This compares vectors only, not generated text.

One sentence in the appendix is stronger than its table. It says a larger model raised specificity on ELI5, but with 10 attributes and the group prompt the value drops from 0.379 on 7B to 0.213 on 32B, while the two-component setting rises only slightly (0.458 to 0.480).

### What the released files add

The authors' repository ships per-condition result files. I recomputed the headline specificity and factuality means for the science questions from them, and they match Table 1.

The files also contain a second specificity column the paper does not report, which subtracts two points for repetition or characters outside Latin-1 and one point for a length outside 100 to 300 words. This is the same score used to choose layers and strength. On Qwen science questions with attributes in the prompt, mean-difference steering falls from 0.803 to 0.323 while the attribute vector goes from 0.442 to 0.312. The large specificity lead mostly vanishes once output hygiene counts.

Do not read this as a clean quality score. The penalty also fires often on plain prompting (which goes negative on Qwen), so it mixes degeneration with length drift and unusual characters.

## The human study, and its missing cell

Nine experts hired on Upwork (three biologists, three game developers, three philosophers) rated explanations for their own field on 50 questions, on a scale from 1 to 5.

| Condition | Tailoring | Plausibility | Helpfulness |
| --- | --- | --- | --- |
| Prompt: group | 3.12 | **4.56** | **4.03** |
| Mean-difference vector | 3.46 | 2.75 | 2.70 |
| Attribute vector, group + attributes prompt | **4.17** | 3.87 | 3.64 |

The attribute method is rated significantly better tailored than both. It is also rated 0.69 points less plausible and 0.39 points less helpful than the plain prompt. The paper's combined score puts it first, 3.88 against 3.81, a margin of 0.07 that carries no significance test.

The design problem is that the proposed method got the five attributes in its prompt **and** the vector. The prompting baseline got only the group name. The extra tailoring could come from either.

![A grid of prompt type against steering vector type showing which of the six Qwen conditions the human raters saw](/imgs/blogs/attribute-based-activation-steering-of-llms-for-group-specific-explanation-gener-4.webp)

The grid shows what is missing: the attribute prompt with no vector. That condition was run for the automatic metrics, so the generations exist. Given that it is the best Llama condition, it is the comparison I most want to see.

Agreement between raters is low. The main text gives Krippendorff's alpha (1 means perfect agreement, 0 means chance) as ranging from 0.178 to 0.489, but the appendix tables contain 0.139 and 0.161, so the true floor is lower than stated. Low agreement is expected for a subjective judgment, and three raters per group is a small panel.

## Critique

**What is strong.** The vector is made of parts you can read, which is rare. You can inspect why game developers get code, delete an attribute you dislike, or let a user choose attributes with a slider, which the authors suggest. Nothing is trained, and the paper reports the cases where its method loses. The code and result files are public, which is why the details above could be checked at all.

**What is weak.**

- The comparison with mean-difference steering changes three things at once: what text is read (instructions against whole answers), what is subtracted (negation against other groups) and how the pieces are weighted.
- There is no control using random or wrong-group attributes. Without it, we cannot tell how much of the effect is the selected content.
- Specificity is measured in the same attribute space used to build the intervention.
- The "groups" are forum populations. Markup habits leak into the profiles, and the authors themselves flag the stereotyping risk.
- Helpfulness, the thing explanations are for, never improves over the plain prompt in the human study.

**What would change my mind.** Three runs would settle most of this. First, steer with the contrasts of another group's attributes, or random ones, at the same strength: if specificity for the intended group drops to the prompting level, the content matters. Second, rate the attribute prompt without a vector in the human study: if the vector still wins on tailoring at equal plausibility, steering adds something a prompt cannot. Third, show a task-based measure, such as readers from each group answering comprehension questions, where the tailored text beats the generic one.

## What to take from it as a builder

If you want group-adapted explanations today, start with the cheap half of this paper. Extract what marks your audience, write it into the system prompt, and measure factuality next to tailoring.

Reach for the vector when the prompt leaves you short of tailoring and you have a validation set to choose layers and strength, and check your particular model: the ranking here changed with each of the three families. For other work on combining several steering targets, see [multi-attribute steering with targeted intervention](/blog/paper-reading/ai-interpretability/multi-attribute-steering-of-language-models-via-targeted-intervention) and [personalized generation with contrastive activation steering](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering).

The idea worth keeping is the middle representation. A list of sentences between the data and the vector gives you something to audit. In this paper that audit already turns up LaTeX macros posing as explanatory style, which a single averaged activation would have hidden.

## References

- Leandra Fichtel, Janek Prange, Henning Wachsmuth. *Attribute-Based Activation Steering of LLMs for Group-Specific Explanation Generation.* EMNLP 2026. [aclanthology.org/2026.emnlp-main.127](https://aclanthology.org/2026.emnlp-main.127/)
- Code and result files: [github.com/webis-de/emnlp26-group-specific-explanations](https://github.com/webis-de/emnlp26-group-specific-explanations)
- Ajay Patel et al. *Learning Interpretable Style Embeddings via Prompting LLMs.* Findings of EMNLP 2023.
- Kai Konen et al. *Style Vectors for Steering Generative Large Language Models.* Findings of EACL 2024.
- [Persona vectors: monitoring and controlling character traits](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
- [Personalized text generation with contrastive activation steering](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering)
