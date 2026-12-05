---
title: "Kaggle LLM 20 Questions: the LLM was the weakest part of the winning agent"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the top writeups from Kaggle's LLM 20 Questions (2024, 832 teams): how a cooperative 2v2 format let answerers agree on an alphabetical-bisection protocol, how the winner weighted that bisection by the probability of each keyword and backed it with an entropy-minimising question table built offline from three LLMs, how 2nd and 3rd place layered the same protocol over online and offline LLM agents, and what transfers to any game where the protocol is the strategy."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "llm", "20-questions", "information-theory", "bayesian-inference", "cooperative-games"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** Kaggle's LLM 20 Questions (May 16 to August 30, 2024, **832 teams**, 50,000 USD in prizes) was meant to test how well language models ask and answer questions. It was won by a protocol. Because two bots were scored *together*, an answerer could agree to handle a machine-checkable question ("Does the keyword precede 'shoes' in alphabetical order?"), and the questioner could binary-search a dictionary. That alphabetical bisection, made public by the eventual 3rd-place finisher loh-maa, "finally dominated the top 20". The winner, **c-number** (score 1259.9), opened every game with the handshake "Is it Agent Alpha?", bisected **probability mass** instead of word count over 116,937 nouns, and fell back to entropy-minimising questions from a 455-million-cell table that three LLMs filled in offline for about 500 USD. All 20 published writeups are covered below. **The lesson:** in a cooperative game, the protocol is the strategy, and an LLM earns its place as a component, not as the player.

![Approach strip with Search lit: LLM 20 Questions was won by protocol-driven Bayesian search, not by LLM reasoning](/imgs/blogs/kaggle-llm-20-questions-solutions-1.webp)

The strip is the series frame from the orientation post, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work): five families of approach, one lit per competition. LLM 20 Questions lights **Search**, because the points that decided the top three came from bisection and Bayesian question selection over a fixed candidate list; the LLMs answered questions and filled tables, but no LLM chose the winner's moves in the games that mattered. (For how Kaggle runs notebook-and-GPU LLM contests in general, see [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).)

## The game in 60 seconds

In the parlour game, one person thinks of a thing and the other gets twenty yes/no questions to name it. Kaggle's version seats four bots. Each team submits one agent that plays both roles. A game pairs it with another team's agent of similar rating; within each pair one bot asks and the other answers, and two such pairs race on the same secret keyword. Both pairs see their own questions and answers; only the answerers see the keyword.

![Game card: two cooperating pairs race to name the same secret keyword within 20 rounds, under a 60-second per-round budget on a single T4 GPU](/imgs/blogs/kaggle-llm-20-questions-solutions-2.webp)

Each round, the questioner asks one yes/no question (at most 750 characters), the answerer must reply "yes" or "no" (anything else loses), and the questioner guesses (at most 100 characters). The first pair to guess correctly wins; correct guesses in the same round, or twenty rounds without one, give a tie. The clock allows 60 seconds per round plus 300 seconds of overage for the whole game, and any timeout ends the game. The hardware is one T4 GPU, 16 GB of RAM and 100 GB of disk: room for one 8B model in reduced precision. Each team kept two active submissions.

The final evaluation drew from a private keyword list similar to the public one; per the 3rd-place writeup it held **1,798 keywords**.

## What made it hard: your teammate is a stranger

**First, the reward is shared.** You play *with* the answerer and are rated by the result of the pair, so its reliability is part of your score. An 8B model that answers correctly 90% of the time is a noisy channel, and ten noisy answers are worth far less than ten clean bits. The 2nd-place writeup measured exactly this: its pure LLM questioner won 12% of competitive games, and its LLM answerer 11%.

![Per-answer accuracy compounds over twenty rounds: at 90% per answer only 12% of games get a clean run of answers, while an exact string comparison gets all of them](/imgs/blogs/kaggle-llm-20-questions-solutions-8.webp)

A game is a chain of answers, so per-answer accuracy is raised to the power of the number of rounds: ${0.9^{20}}$ is 0.12, ${0.99^{20}}$ is 0.82. The 9th-place writeup makes the same point with a "reduction factor" per round raised to the 20th power.

**Second, the rules said nothing about what a question must mean.** Anything under 750 characters that the answerer could answer yes or no was legal. So a question like "Does the keyword (in lowercase) precede 'shoes' in alphabetical order?" is legal, and if the answerer evaluates it with a string comparison instead of an LLM, it is also *exact*. Twenty exact bits identify one item among ${2^{20}}$, about a million. A dictionary of every plausible "thing" in English is around a hundred thousand words.

![Expected round of the correct guess against vocabulary size: twenty exact yes/no rounds cover about a million equally likely words, so the top teams' 60k to 120k vocabularies fit with rounds to spare](/imgs/blogs/kaggle-llm-20-questions-solutions-4.webp)

With $N$ equally likely candidates, bisection finds the keyword around round ${1 + \log_2(N/2)}$, the 3rd-place writeup's own formula: 15.87 rounds for its 60,008 words, about one more for the 117k and 120k lists of 1st and 2nd place. All fit under twenty rounds.

The catch is the word *if*. Bisection only works when the answerer is in on it. The answerer is a random bot of similar rating, and most bots, especially in the lower ranks, were plain LLM answerers that would happily mangle an alphabetical comparison. So a questioner needs a way to ask "do you speak this protocol?" and a fallback for when the answer is no. And because pairing is by rating, the protocol spreads unevenly: in the low-rated "pit", as the winner called it, few answerers support it, so a protocol-only agent that starts at the bottom stays there. In the language of [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals), this is a common-payoff coordination game.

## The scorecard

| Rank | Team | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | c-number | Search (protocol + Bayesian) | Handshake; bisection by probability mass over 116,937 nouns; entropy-minimising fallback over a precomputed answer table | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) |
| 2 | Tricksy Hobbitses | Hybrid | Alphabetical search over 120k unigrams plus LLM phrase extension; online Llama 3.1 8B for non-alpha partners | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/tricksy-hobbitses-2nd-place-solution-for-the-llm-2) |
| 3 | agent alpha (loh-maa) | Search (protocol + Bayesian) | Published the protocol; Alpha bisection, then "Omega" offline Bayesian policy, then Llama | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution) |
| 4 | Oxford Kaggle Club | Search (protocol + prior) | Alpha bisection over an LLM-generated list, priors from regeneration counts; regex, then Mistral-7B with three voting prompts | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution) |
| 5 | yukky_maru | Search (protocol + coding) | No handshake; alphabetical bisection, then Huffman-style "one of these?" questions; hand-coded answerer | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/yukky-maru-5th-place-solution) |
| 6 | Rist bot | no writeup | | no writeup |
| 7 | Ilmari Vahteristo | no writeup | | no writeup |
| 8 | Jaja | no writeup | | no writeup |
| 9 | ISAKA Tsuyoshi | Search (protocol + offline table) | 2,046-word primary alpha list; offline table with a "tie" answer; Wikipedia-fed Llama 3.1 answerer | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/isaka-tsuyoshi-9th-place-solution-llm-20-questions) |
| 10 | Full Power Agent | Search (protocol + coverage) | No handshake, 2M-word tiered list; Phi-3-medium answerer with a step-by-step prompt | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/full-power-agent-10th-place-solution-a-90-coverage) |

Final ratings for places 1 to 10 ran from 1259.9 down to 1140.9, with 4th to 10th inside 30 points of each other. Prize money was 12k, 10k, 10k, 10k and 8k USD for places 1 to 5. The winner's second submission scored 1228.2, which the writeup calls "equivalent to 4th place", and as we will see it differed from the first in essentially one design choice. Every team in the top 10 that published a writeup used alphabetical bisection; no reinforcement-learning solution appears in any of them.

**Coverage.** Searching the leaderboard's linked writeups and the competition forum (including the community thread [All Solutions in One Place](https://www.kaggle.com/competitions/llm-20-questions/discussion/530995)) turns up **20 published solution writeups**, at ranks 1, 2, 3, 4, 5, 9, 10, 11, 20, 21, 26, 45, 52, 58, 65, 88, 93, 108, 181 and 611. All 20 are covered below: the seven top-10 writeups in their own sections, the other thirteen grouped by approach.

## The winning solution, explained

### Intuition: a librarian, a card catalogue and a bet on what is likely

Picture a librarian finding one card among a hundred thousand by asking "is it before this card?". The naive one splits the drawer in half by card count. A smarter one knows "towel" is far likelier than "celastrus" (a vine), so she splits where half the *probability* lies. She needs fewer questions for common words, which are the ones the organisers picked. c-number built that librarian, plus a second one for partners who do not speak the protocol.

### The handshake

Every game starts with the same question: "Is it Agent Alpha?". An answerer that implements loh-maa's public protocol replies "yes"; a plain LLM answerer replies "no" (there is no keyword called Agent Alpha). One round buys the questioner certainty about which engine to run for the next nineteen.

A "Force Agent Alpha" variant would save that round. c-number kept the handshake because of the pit: an agent that starts low meets mostly non-alpha answerers, and "losing when at the top of the leaderboard but paired with a low-scoring agent results in a substantial point loss". In hindsight, he writes, forcing the mode "might have been viable, given the final competition landscape". Under ladder rating, the opening move is priced by who you are likely to meet, not by who is best.

### Alpha mode: bisect the probability, not the list

The keyword list was **116,937 nouns** from Python's NLTK library, nouns only because the rules said keywords were "things". Each keyword got a probability of being in the private list, built from three signals:

1. the number of words in the keyword;
2. its English frequency, from a public word-frequency dataset;
3. a "thing-ness" probability: GPT-4o mini was asked "Would the word '{keyword}' generally be considered a thing?" and the probability of the next token being "Yes" was read off.

Calibrated against the public keyword list, which resembled the private one, these became a smoothed probability per keyword. The writeup prints a few: towel 0.222, titanium 0.130, chocolate egg 0.050, axis 0.046, mindset 0.012, banana boat 0.005, toolmaker 0.002, celastrus 0.002, ticktacktoo 0.002.

![Count bisection against mass bisection on the nine example keywords from the 1st-place writeup: the count cut leaves 22% of the probability on one side, the mass cut splits it 52 to 48](/imgs/blogs/kaggle-llm-20-questions-solutions-3.webp)

Put those nine words in alphabetical order and ask where to cut. Halving the *count* puts the cut between "chocolate egg" and "mindset": four words on the left, five on the right, but the left side holds only 22% of the probability. A "yes" there is cheap news; a "no" barely moves you. Halving the *mass* puts the cut between "titanium" and "toolmaker": seven words left, two right, 52% against 48%. Either answer now removes half of what you are unsure about, which is the definition of one full bit of information.

The guess in each round follows the same logic: guess the most probable keyword still inside the bounds. Because the private list turned out to favour simple, common words, the probability-weighted agent found them earlier. The writeup credits the gap between its two submissions to this: the 1st-place agent used the biased probabilities, the 4th-equivalent one "assumes equal probability for every keyword".

### Fallback mode: an LLM turned into a lookup table

When the partner says "no, I am not Agent Alpha", the questioner has to ask natural-language questions and live with LLM answers. c-number's approach follows the solution posted by the [majimekun team (11th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/majimekun-11th-place-solution-majimekun): choose the question that minimises the expected entropy of the posterior over keywords, then update the posterior with Bayes' rule when the answer arrives.

![The 1st-place agent: a handshake routes to probability-weighted bisection or to entropy-minimising questions over a precomputed table; the answerer routes letter questions to a math model](/imgs/blogs/kaggle-llm-20-questions-solutions-5.webp)

What makes this fit in 60 seconds on a T4 is that every LLM call happened before the competition. The candidates were the top **~35,000 keywords** by estimated probability. The questions came from three sources: **26** letter questions ("Does the keyword begin with the letter 'a'?"), **~3,000** questions mined from winning games on the public leaderboard, and **~10,000** generated by GPT-4o mini, which was shown simulated candidate sets and asked for a question that would split them in half ("Is the fruit typically yellow when ripe?" for apple, banana, orange, mango). For each keyword-question pair, three models, Meta-Llama-3-8B-Instruct, Phi-3-small-8k-instruct and gemma-7b-it, were prompted "The keyword is {keyword}. {question} Answer the question above with 'Yes' or 'No'.", and the next-token probability of "Yes" was averaged across the three.

That table has about ${35{,}000 \times 13{,}000 = 455}$ million cells. He filled it with vLLM, first on one local RTX 4090, then on a rented 8x RTX 4090 machine for the final week, for about 500 USD. At play time the agent does arithmetic on a matrix; no model runs in the questioner's loop.

Averaging three models is a sharp choice: the table predicts what *an unknown partner's* LLM will say, not what is true, and most partners ran 8B-class open models.

### The answerer: send letters to a math model

When c-number's bot is the answerer, it uses Meta-Llama-3-8B-Instruct for general questions and **DeepSeek-Math** for questions about letters and counting ("Does the keyword contain the letter 'a'?", "Does the keyword have two or more vowels?"). DeepSeek-Math, popular after the [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions), writes a small Python program for such questions instead of guessing from tokens. The choice between the two models was a rule: the presence of words like "letter" in the question. The writeup does not describe how the answerer handles alpha questions; that lives in the linked code.

### A toy you can run

The toy below is written for this post, not c-number's code (his is linked in References). Part (a) computes both cuts on the nine example keywords. Part (b) runs the fallback engine on eight candidates with a hand-made answer table, choosing each question by expected entropy and updating with an answer reliability of 0.9.

```python
# Illustrative toy, not any team's code.
import math

# (a) Count bisection vs mass bisection, on the nine example keywords and
# probabilities printed in the 1st-place writeup (sorted alphabetically).
words = {"axis": .046, "banana boat": .005, "celastrus": .002, "chocolate egg": .050,
         "mindset": .012, "ticktacktoo": .002, "titanium": .130, "toolmaker": .002,
         "towel": .222}
keys = sorted(words)
total = sum(words.values())
def best_cut(weight):
    best = None
    for i in range(1, len(keys)):
        left = sum(weight(k) for k in keys[:i])
        right = sum(weight(k) for k in keys[i:])
        if best is None or abs(left - right) < best[0]:
            best = (abs(left - right), i)
    return best[1]
for name, w in [("count", lambda k: 1), ("mass", lambda k: words[k])]:
    i = best_cut(w)
    lm = sum(words[k] for k in keys[:i]) / total
    print(f"{name:5s} cut before {keys[i]!r:15s} left={i} words, {lm:.0%} of mass")

# (b) Entropy-minimising question choice + Bayesian update with answer reliability.
cands = ["apple", "banana", "carrot", "hammer", "towel", "piano", "bicycle", "cloud"]
table = {  # P(an answerer LLM says "yes" | keyword, question): toy numbers
    "Is it edible?":            [.98, .98, .95, .02, .03, .02, .02, .05],
    "Is it bigger than a chair?": [.02, .02, .02, .05, .10, .97, .80, .95],
    "Is it a fruit?":           [.97, .95, .30, .01, .01, .01, .01, .01],
    "Is it made by people?":    [.05, .05, .05, .98, .95, .98, .98, .03],
}
def H(p): return -sum(x * math.log2(x) for x in p if x > 0)
def update(prior, q, ans, r=0.9):
    t = table[q]
    like = [r * ti + (1 - r) * (1 - ti) if ans else r * (1 - ti) + (1 - r) * ti for ti in t]
    post = [a * b for a, b in zip(prior, like)]
    z = sum(post)
    return [x / z for x in post]
def expected_H(prior, q, r=0.9):
    t = table[q]
    py = sum(p * (r * ti + (1 - r) * (1 - ti)) for p, ti in zip(prior, t))
    return py * H(update(prior, q, True, r)) + (1 - py) * H(update(prior, q, False, r))
p = [1 / len(cands)] * len(cands)
secret = cands.index("banana")
asked = set()
for _ in range(3):
    q = min((q for q in table if q not in asked), key=lambda q: expected_H(p, q))
    asked.add(q)
    ans = table[q][secret] > 0.5          # an honest answerer
    p = update(p, q, ans)
    print(f"ask {q!r:28s} -> {'yes' if ans else 'no '} | H={H(p):.2f} bits | "
          + " ".join(f"{c}={x:.2f}" for c, x in zip(cands, p)))
```

```console
$ python3 -I toy.py
count cut before 'mindset'       left=4 words, 22% of mass
mass  cut before 'toolmaker'     left=7 words, 52% of mass
ask 'Is it made by people?'      -> no  | H=2.54 bits | apple=0.22 banana=0.22 carrot=0.22 hammer=0.03 towel=0.04 piano=0.03 bicycle=0.03 cloud=0.22
ask 'Is it edible?'              -> yes | H=1.96 bits | apple=0.31 banana=0.31 carrot=0.30 hammer=0.01 towel=0.01 piano=0.01 bicycle=0.01 cloud=0.05
ask 'Is it a fruit?'             -> yes | H=1.57 bits | apple=0.42 banana=0.41 carrot=0.16 hammer=0.00 towel=0.00 piano=0.00 bicycle=0.00 cloud=0.01
```

![Toy Bayesian update over eight candidates: each answer reshapes the distribution, and the 0.9 reliability term keeps carrot at 0.16 after "Is it a fruit? yes"](/imgs/blogs/kaggle-llm-20-questions-solutions-6.webp)

Two things are worth seeing in the output. First, the engine picks "Is it made by people?" before "Is it edible?", because with eight equally likely candidates the man-made question splits them closest to four and four. Nobody wrote a decision tree; the table and the entropy formula produce a sensible order on their own. Second, carrot keeps 16% after "Is it a fruit? yes". The table says an LLM answers that question "yes" for carrot 30% of the time, and the reliability term says any answer may be wrong. A questioner that zeroed carrot would be unbeatable against perfect answerers and helpless against real ones.

## Places 2 to 10: one protocol, six different bets

Every top-10 writeup after the winner shares his skeleton: an alphabetical search when the partner cooperates, something else when it does not. What separates them is where each team put its effort: the dictionary, the prior, the coding scheme, the fallback, or the answerer.

### 2nd place, Tricksy Hobbitses: a long-tail dictionary and an LLM that keeps notes

The 2nd-place author, jademonk, built a pure LLM agent first and added alphabetical search "quite late", once it was clear "there would be a cluster of high win-rate alpha agents at the top". He adopted the same handshake.

The dictionary is different. He started from a public list of 333,333 English unigrams and filtered it to **120k** with two LLM questions ("is it a valid English word which is not an acronym or abbreviation?" and "Is it familiar to a layman?"), leaving the frequency order in place. The search first looks for the keyword's *first word*, always guessing the highest-frequency unused word inside the bounds, so that it would name a common keyword before rival alpha agents. Once the first word is pinned down, Llama proposes noun phrases that start with it: "fabric" led to "fabric glue". Truncating the list to 65k or 32k words to leave rounds for phrases did worse than keeping the long tail. The writeup reports an **89% keyword find rate** in private-leaderboard alpha matches.

![2nd place in two stages: bisection over 120k frequency-ordered unigrams pins down the first word, "fabric", and the LLM then proposes phrases that start with it until "fabric glue" lands](/imgs/blogs/kaggle-llm-20-questions-solutions-9.webp)

The two stages split the work by what each tool is good at: string comparison finds the first word exactly, and the LLM is only asked to do what it does well, name plausible phrases that start with a given word.

For non-alpha partners the agent is the most LLM-native in the top three: Llama 3.1 8B in 8-bit, no fine-tuning, no precomputed questions, cycling through *category* splits, *location*, *size*, and *enumerate and split* (list 30 candidates, ask for a question that halves them). The guesser keeps a running paragraph summary, rewritten after each answer, which "often allowed my guesser to recover from incorrect answers provided by unreliable answerers". His answerer substitutes the keyword back into the question before answering, which he calls "a very important finding" for accuracy, and answers spelling, list and alphabetical questions with code.

His code is a [public Kaggle notebook](https://www.kaggle.com/code/jademonk/tricksy-hobbitses-llm-20-questions-solution).

### 3rd place, loh-maa: publish the exploit, then out-engineer it

loh-maa's writeup opens with the controversy. The alphabetical approach "didn't fit the original concept of the competition", and he saw that it could be used "either openly or in cahoots". He judged that "the best way to prevent any secret collusion is to bring it up openly", published the protocol and an [Agent Alpha notebook](https://www.kaggle.com/code/lohmaa/llm20-agent-alpha), and then competed with it. As in [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law), someone found a gap in the objective; here the finder made it common knowledge, turning a covert edge into a public convention.

His questioner has three layers tried in order: **Alpha**, bisection over **60,008** keywords gathered from Llama-generated lists, research word lists and product categories; **Omega**, an offline policy of entropy minimisation and Bayesian updates over about **95 questions** and **5,294** top-ranked keywords, with Llama 3 answers stored as a *degree of truth* in [0, 1] and a per-question reliability estimated against Llama 3.1; and **Llama** as a last resort. When the alpha vocabulary runs out, an extension asks Llama for words between the final bounds (his example: between "tow truck" and "towel"), and he estimates it finishes the search about 40% of the time.

<figure class="blog-anim">
<svg viewBox="0 0 760 330" role="img" aria-label="Alphabetical bisection on a sorted list of 60,008 keywords: each yes/no answer to a 'does it precede this word' question halves the window, from 60,008 to 30,004 to 15,002 to 7,501 candidates, and sixteen cuts leave about one" style="width:100%;height:auto;max-width:860px">
<style>
.ab-t{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.ab-s{font:14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.ab-l{font:600 15px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.ab-bar{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.ab-w{fill:#1971c2;opacity:0}
.ab-q{opacity:0}
.ab-static{opacity:0}
@keyframes ab-k1{0%,18%{opacity:.55}20%,100%{opacity:0}}
@keyframes ab-k2{0%,18%{opacity:0}20%,38%{opacity:.55}40%,100%{opacity:0}}
@keyframes ab-k3{0%,38%{opacity:0}40%,58%{opacity:.55}60%,100%{opacity:0}}
@keyframes ab-k4{0%,58%{opacity:0}60%,78%{opacity:.55}80%,100%{opacity:0}}
@keyframes ab-k5{0%,78%{opacity:0}80%,98%{opacity:.85}100%{opacity:0}}
@keyframes ab-x1{0%,18%{opacity:1}20%,100%{opacity:0}}
@keyframes ab-x2{0%,18%{opacity:0}20%,38%{opacity:1}40%,100%{opacity:0}}
@keyframes ab-x3{0%,38%{opacity:0}40%,58%{opacity:1}60%,100%{opacity:0}}
@keyframes ab-x4{0%,58%{opacity:0}60%,78%{opacity:1}80%,100%{opacity:0}}
@keyframes ab-x5{0%,78%{opacity:0}80%,98%{opacity:1}100%{opacity:0}}
.ab-w1{animation:ab-k1 15s ease-in-out infinite}
.ab-w2{animation:ab-k2 15s ease-in-out infinite}
.ab-w3{animation:ab-k3 15s ease-in-out infinite}
.ab-w4{animation:ab-k4 15s ease-in-out infinite}
.ab-w5{animation:ab-k5 15s ease-in-out infinite}
.ab-q1{animation:ab-x1 15s ease-in-out infinite}
.ab-q2{animation:ab-x2 15s ease-in-out infinite}
.ab-q3{animation:ab-x3 15s ease-in-out infinite}
.ab-q4{animation:ab-x4 15s ease-in-out infinite}
.ab-q5{animation:ab-x5 15s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.ab-w,.ab-q{animation:none;opacity:0}.ab-static{opacity:1}}
</style>
<text class="ab-t" x="40" y="32">Alphabetical bisection: one exact bit per round (secret keyword: towel)</text>
<text class="ab-s" x="40" y="58">60,008 candidate keywords sorted A to Z (3rd-place vocabulary size)</text>
<rect class="ab-bar" x="40" y="80" width="680" height="54" rx="6"/>
<rect class="ab-w ab-w1" x="40" y="80" width="680" height="54" rx="6"/>
<rect class="ab-w ab-w2" x="380" y="80" width="340" height="54" rx="6"/>
<rect class="ab-w ab-w3" x="550" y="80" width="170" height="54" rx="6"/>
<rect class="ab-w ab-w4" x="550" y="80" width="85" height="54" rx="6"/>
<rect class="ab-w ab-w5" x="606" y="74" width="4" height="66" rx="1"/>
<text class="ab-s" x="40" y="156">a</text>
<text class="ab-s" x="372" y="156">m</text>
<text class="ab-s" x="543" y="156">s</text>
<text class="ab-s" x="626" y="156">tr</text>
<text class="ab-s" x="708" y="156">z</text>
<text class="ab-l ab-q ab-q1" x="40" y="200">Round 1: "Is it Agent Alpha?" yes. Window: all 60,008</text>
<text class="ab-l ab-q ab-q2" x="40" y="200">Round 2: "Does the keyword precede 'm...' in alphabetical order?" no. 30,004 left</text>
<text class="ab-l ab-q ab-q3" x="40" y="200">Round 3: "...precede 's...'?" no. 15,002 left</text>
<text class="ab-l ab-q ab-q4" x="40" y="200">Round 4: "...precede 'tr...'?" yes. 7,501 left</text>
<text class="ab-l ab-q ab-q5" x="40" y="200">After 16 cuts: 60,008 / 65,536 is under one word. Guess it.</text>
<text class="ab-l ab-static" x="40" y="200">Each answer halves the window: 60,008, 30,004, 15,002, 7,501 ... about 1 after 16 cuts</text>
<text class="ab-s" x="40" y="240">Each round also spends its guess on the most likely word still inside the window.</text>
<text class="ab-s" x="40" y="264">The answerer replies with a string comparison, not an LLM, so every bit is exact.</text>
<text class="ab-s" x="40" y="300">Window boundaries are illustrative; the halving counts are exact.</text>
</svg>
<figcaption>Alphabetical bisection over a sorted vocabulary. With a cooperating answerer each round removes exactly half the candidates, so a 60,008-word list needs about sixteen questions.</figcaption>
</figure>

His writeup also holds the competition's most useful self-criticism. The vocabulary carried a ranking score for each keyword, and he "forgot to apply" it to the guessing order: "undoubtedly the **biggest flaw** of my solution". He quantifies it. Of the 1,798 private keywords, 1,468 were in his vocabulary. Guessing uniformly, the keyword is found around round ${1 + \log_2(30{,}004) = 15.87}$; with the ranking, the secret's average position would have been 6,123.2 and the round ${1 + \log_2(6{,}123.2) = 13.58}$. That is 2.3 rounds sooner in ${1{,}468 / 1{,}798 = 82\%}$ of games. All three numbers recompute exactly. It is the same idea that separated c-number's 1st-place agent from his 4th-equivalent one, measured from the other side.

![3rd place's forgotten ranking: in the 60,008-word list the secret sits at position 30,004 on average under uniform guessing (15.87 rounds) but at 6,123.2 under the ranking he forgot to apply (13.58 rounds)](/imgs/blogs/kaggle-llm-20-questions-solutions-10.webp)

His two submissions tested the handshake: one "actively alpha", always offering it, the other "a shy Omega", accepting but never offering. The active agent lagged at first in the pit and then "fared much better once it met other alphas and half-alphas".

### 4th place, Oxford Kaggle Club: ask the LLM five times, count what comes back

The four-person Oxford team switched to the alpha protocol "one day before the deadline" and submitted the final agent "with only 20 minutes to spare" ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution)). The questioner keeps the handshake ("losing one turn was a little price to pay" for an exact answerer), bisects a keyword list and always guesses the most probable survivor.

The probabilities are the idea worth stealing. They split the public keywords 50/50 into training and validation, sorted the training half into 12 categories, then subcategories, then about 1,700 third-level leaves (Home and Living, Furniture, Seating). An LLM wrote 100 candidate keywords per leaf, with training keywords as examples, and the whole generation ran five times. A word's probability is how often it came back. If the host also built its list with an LLM, the words an LLM writes every time are the likeliest draws. Common English nouns were added with counts from their frequency, and countries and cities at low probability "just in case". The [keyword-generation code](https://github.com/vassiliphilippov/oxfordkaggleclub-20questions-keywords) is public.

![Generate-and-count prior: the taxonomy narrows to one leaf such as Seating, the LLM writes 100 keywords for it five times, and a word's count across the five runs becomes its prior probability](/imgs/blogs/kaggle-llm-20-questions-solutions-12.webp)

The answerer runs 22 regex functions before any model; one of them catches alpha questions with patterns like `.*(lexicographic|alphabetic|in the dictionary).*`. The team counted where its answerer wins came from: 10 through the alphabetical pipeline, 1.5 through first-letter-then-list questions, 7.5 through the LLM. That LLM is Mistral-7B, chosen over Gemma 2, Qwen 2, Llama 3 and Llama 3.1 on about 1,300 validation questions for a quirk: its mistakes were mostly false "no"s, so a list question only needed a check for whether the keyword appears in it. Three prompts vote. The best of about ten candidates scored 91% (the others 85% to 88%), and the other two were picked to disagree with it as much as possible, by minimising the dot products of their yes/no vectors.

![4th place's answerer wins by source: 10 through the alphabetical regex, 1.5 through first-letter-then-list questions, 7.5 through Mistral-7B with three voting prompts](/imgs/blogs/kaggle-llm-20-questions-solutions-11.webp)

The team calls the gap between 4th and 11th "purely luck"; places 4 to 11 sit within 29 rating points.

### 5th place, yukky_maru: treat the game as a code, use Huffman

yukky_maru ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/yukky-maru-5th-place-solution), [code](https://github.com/yukimaru77/llm-20q-5th-opensource-repository)) states the theory most cleanly. With a cooperating answerer, every keyword is assigned a bit string, so the questioner is choosing a code. If all keywords are equally likely, a balanced binary tree minimises the expected number of questions; if they are not, a Huffman tree does.

![Huffman against a balanced tree on four illustrative words with probabilities 0.5, 0.25, 0.125 and 0.125: the balanced tree always needs 2 questions, the Huffman tree 1.75 on average](/imgs/blogs/kaggle-llm-20-questions-solutions-13.webp)

His agent skips the handshake and bisects alphabetically against every partner, betting that many answerers had hard-coded alphabetical comparison, as two well-known public notebooks did. Once the remaining candidates total about 1,400 characters, alphabetical cuts get wasteful, so he switches to "Is the keyword one of the following? {top1}, {top2}, ..." with candidates in word-frequency order, which approximates a Huffman split. The vocabulary is nouns from image-caption datasets (Conceptual Captions, COCO) and Amazon reviews, filtered 100 at a time by Gemini Flash, plus WordNet nouns; the guess is always the highest-frequency survivor. The answerer is "painstakingly hard-coded": every public-replay question containing quotes or commas was split into patterns and matched by regex (letter ranges, nth character, list membership, lexicographic comparison), with Llama-3.1-SauerkrautLM-8b-Instruct for everything else.

### 6th to 8th place: no writeup

Rist bot (6th, 1158.5), Ilmari Vahteristo (7th, 1153.6) and Jaja (8th, 1144.6) published no writeup, so this post says nothing about their methods.

### 9th place, ISAKA Tsuyoshi: a tested offline machine with a tie answer

ISAKA Tsuyoshi ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/isaka-tsuyoshi-9th-place-solution-llm-20-questions), [GitHub](https://github.com/Isaka-code/llm-20-questions)) built the most engineered solo agent of the top 10: more than ten loosely coupled scripts and nearly a hundred test cases.

His alpha mode is a small piece of arithmetic. If each turn asks one bisection question and makes one wrong guess, the guess removes one more candidate, so ${i}$ turns can exhaust ${2^{i+1} - 2}$ words. He sized his primary list at **2,046** words so it empties in exactly ten turns, then searched a supplementary list of about 100,000, and if that failed fell back to natural questions, assuming the partner was a "false Agent Alpha". The small primary list wins mirror matches against other alpha agents fast.

![9th place's 2,046-word primary list: each turn halves the candidates and the wrong guess removes one more, 2,046 to 1,022 to 510 down to 0 in exactly ten turns](/imgs/blogs/kaggle-llm-20-questions-solutions-14.webp)

The non-alpha engine is an offline matrix of **15,113 keywords x 521 questions**, answered by an LLM with three labels: yes, no and *tie* ("unsure" or "irrelevant"). Questions were kept for clarity (stable answers), independence (low correlation with each other) and information gain, and the next question maximises a score E: the expected number of candidates eliminated, with tiebreakers that prefer fewer ties. He notes that the reduction factor for a question answered "yes" a fraction ${p}$ of the time is ${p^2 + (1-p)^2}$, best at 0.5. The guesser does not eliminate; it scores. Strict consistency "often exhausts keyword candidates by Round 10", so each keyword starts at a tier score (0, -0.5, -1, -1.5 for tiers 1 to 4), gains 1 per matching answer, and the top score is guessed. His answerer stacks 23 rule-based protocols (about 15% of answers), a table of predefined keyword-question pairs (about 5%) and Llama 3.1 8B with a Wikipedia passage about the keyword in context (about 80%). The retrieval lifted his cross-validation score from 17.1% to 31.4%.

### 10th place, Full Power Agent: buy coverage

Full Power Agent ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/full-power-agent-10th-place-solution-a-90-coverage)) joined eight days before the end and spent most of it on one variable: how many private keywords the list contains. Measured on the 1,800 private keywords from loh-maa's collected games, a 1M-word list covered 86.56% exactly and a 2M list 87.28%, or 88.65% under the competition's matching rule.

![Coverage saturates: 3rd place's 60,008 words cover 81.6% of the private keywords, 10th place's 1M words 86.56% and its 2M words 87.28% (88.65% with the competition's matching)](/imgs/blogs/kaggle-llm-20-questions-solutions-15.webp)

Skipping the handshake gives twenty bisection rounds, ${2^{20}}$ or about 1.05M words; counting the guess-removal effect, ${2^{21} - 2 = 2{,}097{,}150}$. The writeup prints "2.046M" for that formula; the recomputed figure is 2.10M, and the 2M list fits under either. The keywords were treated as supervised learning: an 80/20 split of the public keywords, GPT-4o mini generating candidates and assigning each a tier from 1 to 10, Wikipedia unigrams and bigrams added, and the guess always the highest-tier survivor. The ranked submission skipped the handshake and used the 2M list (1140.9, 10th); the sibling that kept the handshake with the 1M list scored 1108.3.

The answerer is Phi-3-medium with a chain-of-thought prompt that spells both words out letter by letter and compares them, which gave 80% to 90% accuracy on alphabetical comparisons in local tests. The same prompt did not help Llama 3 or 3.1, which the team suspects is why their agent won only twice once the handshake was refused. A hard time guard answers "no" when less than 60 seconds of overage remain.

### The best contrasting approach: the best agents that did not lean on the protocol

The natural contrast is not RL (none was reported) but the agent the competition was *designed* for: a language model that asks good questions. loh-maa's shy Omega, which never initiated the protocol, scored **1081.7**, which he reports as the highest among half- and non-alpha agents; next was YOLO (manh152924) at **1036.7**, both far below the winner's 1259.9. jademonk's LLM-only configuration peaked at **#7 on the public leaderboard** and ranked 7th by his own metric for LLM-only matches.

Even the best non-alpha agent, Omega, was a table of LLM opinions searched by Bayes, not an LLM reasoning live.

## The other thirteen writeups, grouped by approach

**Offline policy, no live LLM questioner.** [majimekun (11th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/majimekun-11th-place-solution-majimekun) wrote the entropy formulation the winner borrowed: about 32,000 LLM-generated keywords (kept if generated at least twice, with priors from the counts), about 1,000 questions, and a probability table averaged over four LLMs; its answerer is a majority vote of three 4-bit models (Gemma 9B, Llama 3.1 8B, Mistral 7B), loaded in a rotating order so each turn needs two model loads instead of three. Its alpha mode used a flat 173,000-word list, which the team names as its main regret.

**Alpha with a short LLM fallback.** [KKY (20th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/kky-20th-a-simple-solution-attempts-and-thinking) joined in the last week, found open models agreed with GPT-4o only 70% to 80% of the time, and shipped alpha over 30K DeepSeek-generated keywords plus fixed questions and a self-consistency chain-of-thought asker.

**LLM players steered by a fixed opening.** [Joonas Maanonen (21st)](https://www.kaggle.com/competitions/llm-20-questions/writeups/joonas-maanonen-21st-back-to-basics) hard-coded the first 5 to 10 rounds as a question tree so Llama 3 starts from a clean history, and used chain-of-thought to pass 90% of his answerer tests ([code](https://github.com/JoonasMaanonen/kaggle-llm-20-questions)). [Azat Akhtyamov (26th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/azat-akhtyamov-26th-3rd-in-non-alpha-group), by his account the 3rd-best agent without alpha logic, had the answerer write a one-sentence definition of the keyword first (so "bat" means one thing) and built an opening tree whose split questions came from Llama-405B. [kei hasegawa (58th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/kei-hasegawa-58th-solution-simple-rephrase-agent) shuffled and rephrased the history before each guess to widen the model's vocabulary and voted ten answers per question. [(AI)kinator (88th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/ai-kinator-88th-place-9th-on-public-lb-pure-llm-so) chose a depth-7 opening tree by Monte Carlo simulation, then fine-tuned Mistral Nemo 12B with QLoRA on about 300 GPT-4o self-play games.

**Distil a frontier model into an 8B one.** [Kirill Yakunin (65th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/kirill-yakunin-65th-place-solution-fine-tuning-kno) generated GPT-4o games, including ones with keyword hints, and fine-tuned on them ([code](https://github.com/KindYAK/kaggle_20q)). [Behavior Cloners (93rd)](https://www.kaggle.com/competitions/llm-20-questions/writeups/behavior-cloners-93rd-place-solution-cloning-gpt-4) followed [Zhang, Lu and Jaitly's 20-questions paper](https://arxiv.org/abs/2310.01468): fine-tune Llama 3.1 8B on GPT-4o's successful games only.

**Pure prompting.** [Just Be Better (45th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/just-be-better-45th-place-not-bad-as-for-first-com) and the [181st-place team](https://www.kaggle.com/competitions/llm-20-questions/discussion/531047) shared prompt-only Llama notebooks; [torino (52nd)](https://www.kaggle.com/competitions/llm-20-questions/writeups/torino-52th-place-solution-prompt-control-system) a "prompt control system" built on the public Llama 3 starter notebooks; [GizMonic Mattstitute (108th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/gizmonic-mattstitute-108th-place-full-llm-solution) a zero-shot ensemble of research-backed prompting ideas, with the Outlines library forcing well-formed output; and [AlphaBot Assassin (611th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/alphabot-assassin-611th-place-full-llm-solution-i-) a Llama 3 tree-of-thought agent whose final version, its author says, missed submission in a server overload.

The gradient is clean: every writeup in the top 20 uses alpha, the best non-alpha ones lean on fixed openings or offline tables, and pure-LLM and distillation agents cluster from the 40s down.

## The technique matrix

![Technique matrix for the seven top-10 teams with writeups: alphabetical bisection is the only row filled in every column, a keyword prior is used by six of seven, and only 2nd place relies on an LLM asking live](/imgs/blogs/kaggle-llm-20-questions-solutions-7.webp)

Read it by rows. Alphabetical bisection is universal, and the keyword prior is nearly so (only 3rd place lacked it, by his own account by accident). Everything below those two rows is where teams diverged: offline tables (1st, 3rd, 9th) against an online LLM (2nd), voting (4th) against retrieval (9th) and chain of thought (10th). The rule-based answerer row is effectively full too: every top-10 team took letter and order questions away from the language model.

## What did not work (from the writeups)

- **LLM-generated questions at play time (3rd).** loh-maa tried letting Llama ask questions and found them "too often erratic"; Omega also could not use them, because they were not in its table. His Llama fallback took the last 4 of 20 rounds and finished roughly 1 game in 10.
- **Deduplicating plurals for the alphabetical search (3rd).** If the vocabulary holds only "shoes", the question "precede 'shoes'?" excludes "shoe" as if it were a different word. Removing singular/plural duplicates helped Omega and hurt Alpha.
- **LLMs on letters and spelling (every top-10 writeup).** All seven routed spelling, letter and order questions away from the LLM: regex in 2nd to 10th, DeepSeek-Math in 1st. 10th place's step-by-step prompt got Phi-3-medium to 80% to 90% on comparisons, and did nothing for Llama.
- **An offline question bank, for one team (2nd).** jademonk built an offline asker and found his online LLM better, so he shipped the online one. That runs against 1st and 3rd, whose offline tables were central; treat it as a result about one design, not a law.
- **A question tree for LLM answerers (4th).** Oxford built a tree whose splits an LLM chose for balance and consistency, then dropped it because "many of the other bots' LLMs had very low quality of answers".
- **Context and logit tricks on the answerer (4th, 11th).** Oxford found no gain from Wikipedia chunks or from nudging "yes" when its probability was close; 9th place, with longer passages, did gain. majimekun found summed token probabilities worse than plain majority voting.
- **A stable leaderboard (everyone).** c-number writes that the leaderboard "remained somewhat unstable until the end, and any competitor in the gold zone could have potentially secured the win". Read the top five as a cluster, not an ordering.

## Lessons that transfer

1. **In a cooperative game, the protocol is the strategy.** An agreed, machine-checkable convention beat smarter solo play in every top-10 writeup. The [game-theory post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) has the vocabulary: it is an equilibrium selection problem, and a published focal point wins it.
2. **Put the prior on the hidden target, not on the candidate count.** c-number's two agents differed in this one choice and landed at 1st and 4th-equivalent; loh-maa's forgotten ranking cost him an estimated 2.3 rounds. Information is measured in probability mass.
3. **Precompute the LLM, then search at play time.** A keyword-by-question table turns a slow, noisy model into a lookup that fits a 60-second clock on a T4 (1st and 3rd).
4. **Model your partner's model, not the truth.** Averaging three 8B-class models (1st) and preferring Llama 3 over a stronger model for "compatibility" (3rd) both forecast what the other bot will say; a reliability term keeps one wrong answer from zeroing the truth.
5. **Route the sub-tasks LLMs fail at to tools.** Letters, spelling, counting and alphabetical order went to regex, code or a math model in every top-10 answerer.
6. **When you find a hole in the rules, publishing it can be the robust play.** loh-maa's disclosure turned a possible covert cartel into a public convention, and he still took 3rd.

For the questioner's trade-off in general terms, see [exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension). The [Rock, Paper, Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) post is this one's adversarial mirror: there you model the field to exploit it, here to cooperate with it. The rest of this wave returns to adversarial games: *Hungry Geese*, *Lux AI Season 1*, *Kore 2022*, *Lux AI Season 2* and *Efficient Chess AI*.

## References

**Competition**

- [Competition overview and rules](https://www.kaggle.com/competitions/llm-20-questions/overview)
- [Final leaderboard](https://www.kaggle.com/competitions/llm-20-questions/leaderboard)

**Writeups by rank (20 found, all covered)**

- 1st, c-number: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution)
- 2nd, Tricksy Hobbitses: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/tricksy-hobbitses-2nd-place-solution-for-the-llm-2)
- 3rd, agent alpha (loh-maa): [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution)
- 4th, Oxford Kaggle Club: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution)
- 5th, yukky_maru: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/yukky-maru-5th-place-solution)
- 9th, ISAKA Tsuyoshi: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/isaka-tsuyoshi-9th-place-solution-llm-20-questions)
- 10th, Full Power Agent: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/full-power-agent-10th-place-solution-a-90-coverage)
- 11th, majimekun: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/majimekun-11th-place-solution-majimekun)
- 20th, KKY: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/kky-20th-a-simple-solution-attempts-and-thinking)
- 21st, Joonas Maanonen: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/joonas-maanonen-21st-back-to-basics)
- 26th, Azat Akhtyamov: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/azat-akhtyamov-26th-3rd-in-non-alpha-group)
- 45th, Just Be Better: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/just-be-better-45th-place-not-bad-as-for-first-com)
- 52nd, torino: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/torino-52th-place-solution-prompt-control-system)
- 58th, kei hasegawa: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/kei-hasegawa-58th-solution-simple-rephrase-agent)
- 65th, Kirill Yakunin: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/kirill-yakunin-65th-place-solution-fine-tuning-kno)
- 88th, (AI)kinator: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/ai-kinator-88th-place-9th-on-public-lb-pure-llm-so)
- 93rd, Behavior Cloners: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/behavior-cloners-93rd-place-solution-cloning-gpt-4)
- 108th, GizMonic Mattstitute: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/gizmonic-mattstitute-108th-place-full-llm-solution)
- 181st: [forum writeup](https://www.kaggle.com/competitions/llm-20-questions/discussion/531047)
- 611th, AlphaBot Assassin: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/alphabot-assassin-611th-place-full-llm-solution-i-)
- Places 6, 7 and 8 (Rist bot, Ilmari Vahteristo, Jaja): no writeup
- Community index: [All Solutions in One Place](https://www.kaggle.com/competitions/llm-20-questions/discussion/530995)

**Code and data**

- 1st, c-number: [final submissions dataset](https://www.kaggle.com/datasets/cnumber/llm-20-questions-final-submissions)
- 2nd, Tricksy Hobbitses: [full solution notebook](https://www.kaggle.com/code/jademonk/tricksy-hobbitses-llm-20-questions-solution)
- 3rd, agent alpha (loh-maa): [Agent Alpha public notebook](https://www.kaggle.com/code/lohmaa/llm20-agent-alpha); [collected evaluation games](https://www.kaggle.com/datasets/lohmaa/llm20-evaluation-games-collected)
- 4th, Oxford Kaggle Club: [keyword-generation code](https://github.com/vassiliphilippov/oxfordkaggleclub-20questions-keywords); [final submission notebook](https://www.kaggle.com/code/karamalrobaie/final-submission-2)
- 5th, yukky_maru: [repository](https://github.com/yukimaru77/llm-20q-5th-opensource-repository)
- 9th, ISAKA Tsuyoshi: [repository](https://github.com/Isaka-code/llm-20-questions); [final submission notebook](https://www.kaggle.com/code/isakatsuyoshi/final-submission-llm-20-questions); [reduction-factor analysis](https://www.kaggle.com/competitions/llm-20-questions/discussion/520021)
- 21st, Joonas Maanonen: [repository](https://github.com/JoonasMaanonen/kaggle-llm-20-questions)
- 65th, Kirill Yakunin: [repository](https://github.com/KindYAK/kaggle_20q)

**Papers**

- Zhang, Lu and Jaitly, [Probing the Multi-turn Planning Capabilities of LLMs via 20 Question Games](https://arxiv.org/abs/2310.01468) (the basis of 93rd place)
