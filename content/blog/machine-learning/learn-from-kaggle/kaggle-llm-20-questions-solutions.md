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
readTime: 18
---

> **TL;DR.** Kaggle's LLM 20 Questions (May 16 to August 30, 2024, **832 teams**, 50,000 USD in prizes) was meant to test how well language models ask and answer questions. It was won by a protocol. Because two bots were scored *together* as a cooperating pair, an answerer could agree to handle a machine-checkable question ("Does the keyword precede 'shoes' in alphabetical order?"), and a questioner could then binary-search a dictionary. That alphabetical bisection, made public by the eventual 3rd-place finisher loh-maa, "finally dominated the top 20". The winner, **c-number** (score 1259.9), opened every game with the handshake "Is it Agent Alpha?", bisected **probability mass** instead of word count over 116,937 nouns, and fell back to entropy-minimising questions from a 455-million-cell table that three LLMs filled in offline for about 500 USD. **The lesson:** in a cooperative game, the protocol is the strategy, and an LLM earns its place as a component, not as the player.

![Approach strip with Search lit: LLM 20 Questions was won by protocol-driven Bayesian search, not by LLM reasoning](/imgs/blogs/kaggle-llm-20-questions-solutions-1.webp)

The strip is the series frame from the orientation post, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work): five families of approach, one lit per competition. LLM 20 Questions lights **Search**, because the points that decided the top three came from bisection and Bayesian question selection over a fixed candidate list; the LLMs answered questions and filled tables, but no LLM chose the winner's moves in the games that mattered. This is the only game in the series whose rules are written in natural language, and the most interesting thing the top teams did was to find the part of it that was not. (For how Kaggle runs notebook-and-GPU LLM contests in general, see [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).)

## The game in 60 seconds

In the parlour game, one person thinks of a thing and the other gets twenty yes/no questions to name it. Kaggle's version seats four bots. Each team submits one agent that plays both roles. A game pairs your agent with another team's agent of similar rating; within each pair one bot asks and the other answers, and two such pairs race on the same secret keyword. Both pairs see their own questions and answers; only the answerers see the keyword.

![Game card: two cooperating pairs race to name the same secret keyword within 20 rounds, under a 60-second per-round budget on a single T4 GPU](/imgs/blogs/kaggle-llm-20-questions-solutions-2.webp)

Each round, the questioner asks one yes/no question (at most 750 characters), the answerer must reply "yes" or "no" (anything else loses), and the questioner guesses (at most 100 characters). The first pair to guess correctly wins; correct guesses in the same round, or twenty rounds without one, give a tie. The clock allows 60 seconds per round plus 300 seconds of overage for the whole game, and any timeout ends the game. The hardware is one T4 GPU, 16 GB of RAM and 100 GB of disk, which is enough for an 8-billion-parameter model in reduced precision and not much more. Each team kept two active submissions.

As a decision problem, the questioner's state is the history of questions and answers, its action is the next question plus a guess, and the reward arrives once, at the end, for the pair. The answerer is a function from (keyword, question) to one bit. The final evaluation drew from a private keyword list similar to the public one; per the 3rd-place writeup it held **1,798 keywords**.

## What made it hard: your teammate is a stranger

Two facts decided the competition, and neither is about how clever a language model is.

**First, the reward is shared.** You play *with* the answerer and are rated by the result of the pair, so its reliability is part of your score. An 8B model that answers correctly 90% of the time is a noisy channel, and ten noisy answers are worth far less than ten clean bits. The 2nd-place writeup measured exactly this: its pure LLM questioner won 12% of competitive games, and its LLM answerer 11%.

**Second, the rules said nothing about what a question must mean.** Anything under 750 characters that the answerer could answer yes or no was legal. So a question like "Does the keyword (in lowercase) precede 'shoes' in alphabetical order?" is legal, and if the answerer evaluates it with a string comparison instead of an LLM, it is also *exact*. Twenty exact bits identify one item among ${2^{20}}$, about a million. A dictionary of every plausible "thing" in English is around a hundred thousand words.

![Expected round of the correct guess against vocabulary size: twenty exact yes/no rounds cover about a million equally likely words, so the top teams' 60k to 120k vocabularies fit with rounds to spare](/imgs/blogs/kaggle-llm-20-questions-solutions-4.webp)

With $N$ equally likely candidates, bisection finds the keyword around round ${1 + \log_2(N/2)}$, the 3rd-place writeup's own formula: 15.87 rounds for its 60,008 words, about one more for the 117k and 120k lists of 1st and 2nd place. All fit under twenty rounds.

The catch is the word *if*. Bisection only works when the answerer is in on it. The answerer is a random bot of similar rating, and most bots, especially in the lower ranks, were plain LLM answerers that would happily mangle an alphabetical comparison. So a questioner needs a way to ask "do you speak this protocol?" and a fallback for when the answer is no. And because pairing is by rating, the protocol spreads unevenly: in the low-rated "pit", as the winner called it, few answerers support it, so a protocol-only agent that starts at the bottom stays there.

This is a common-payoff coordination game, in the language of the [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) post: agreeing on a convention is worth more than being individually smart.

## The scorecard

| Rank | Team | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | c-number | Search (protocol + Bayesian) | Handshake; bisection by probability mass over 116,937 nouns; entropy-minimising fallback over a precomputed answer table | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) |
| 2 | Tricksy Hobbitses | Hybrid | Alphabetical search over 120k unigrams plus LLM phrase extension; online Llama 3.1 8B for non-alpha partners | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/tricksy-hobbitses-2nd-place-solution-for-the-llm-2) |
| 3 | agent alpha (loh-maa) | Search (protocol + Bayesian) | Published the protocol; Alpha bisection, then "Omega" offline Bayesian policy, then Llama | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution) |
| 4 | Oxford Kaggle Club | not covered | writeup exists, not read for this post | no writeup |
| 5 | yukky_maru | not covered | writeup exists, not read for this post | no writeup |
| 9 | ISAKA Tsuyoshi | not covered | writeup exists, not read for this post | no writeup |
| 10 | Full Power Agent | not covered | writeup titled "a 90% coverage..." | no writeup |

Prize money was 12k, 10k, 10k, 10k and 8k USD for places 1 to 5. The winner's second submission scored 1228.2, which the writeup calls "equivalent to 4th place", and as we will see it differed from the first in essentially one design choice. No reinforcement-learning solution appears in any writeup we found.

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

He then checked these signals against the public keyword list, which looked like the private one, and turned them into a smoothed probability per keyword. The writeup prints a few: towel 0.222, titanium 0.130, chocolate egg 0.050, axis 0.046, mindset 0.012, banana boat 0.005, toolmaker 0.002, celastrus 0.002, ticktacktoo 0.002.

![Count bisection against mass bisection on the nine example keywords from the 1st-place writeup: the count cut leaves 22% of the probability on one side, the mass cut splits it 52 to 48](/imgs/blogs/kaggle-llm-20-questions-solutions-3.webp)

Put those nine words in alphabetical order and ask where to cut. Halving the *count* puts the cut between "chocolate egg" and "mindset": four words on the left, five on the right, but the left side holds only 22% of the probability. A "yes" there is cheap news; a "no" barely moves you. Halving the *mass* puts the cut between "titanium" and "toolmaker": seven words left, two right, 52% against 48%. Either answer now removes half of what you are unsure about, which is the definition of one full bit of information.

The guess in each round follows the same logic: guess the most probable keyword still inside the bounds. Because the private list turned out to favour simple, common words, the probability-weighted agent found them earlier. The writeup credits the gap between its two submissions to this: the 1st-place agent used the biased probabilities, the 4th-equivalent agent "assumes equal probability for every keyword", and a per-agent analysis by loh-maa showed the difference in average win reward as guesser.

### Fallback mode: an LLM turned into a lookup table

When the partner says "no, I am not Agent Alpha", the questioner has to ask natural-language questions and live with LLM answers. c-number's approach follows the solution posted by the maejimakun team: choose the question that minimises the expected entropy of the posterior over keywords, then update the posterior with Bayes' rule when the answer arrives.

![The 1st-place agent: a handshake routes to probability-weighted bisection or to entropy-minimising questions over a precomputed table; the answerer routes letter questions to a math model](/imgs/blogs/kaggle-llm-20-questions-solutions-5.webp)

What makes this fit in 60 seconds on a T4 is that every LLM call happened before the competition. The candidates were the top **~35,000 keywords** by estimated probability. The questions came from three sources: **26** letter questions ("Does the keyword begin with the letter 'a'?"), **~3,000** questions mined from winning games on the public leaderboard, and **~10,000** generated by GPT-4o mini, which was shown simulated candidate sets and asked for a question that would split them in half ("Is the fruit typically yellow when ripe?" for apple, banana, orange, mango). For each keyword-question pair, three models, Meta-Llama-3-8B-Instruct, Phi-3-small-8k-instruct and gemma-7b-it, were prompted "The keyword is {keyword}. {question} Answer the question above with 'Yes' or 'No'.", and the next-token probability of "Yes" was averaged across the three.

That table has about ${35{,}000 \times 13{,}000 = 455}$ million cells. He filled it with vLLM, first on one local RTX 4090, then on a rented 8x RTX 4090 machine for the final week, for about 500 USD. At play time the agent does arithmetic on a matrix; no model runs in the questioner's loop.

Averaging three models is a sharp choice: the table predicts what *an unknown partner's* LLM will say, not what is true, and most partners ran 8B-class open models.

### The answerer: send letters to a math model

When c-number's bot is the answerer, it uses Meta-Llama-3-8B-Instruct for general questions and **DeepSeek-Math** for questions about letters and counting ("Does the keyword contain the letter 'a'?", "Does the keyword have two or more vowels?"). DeepSeek-Math, popular after the [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions), writes a small Python program for such questions instead of guessing from tokens. The choice between the two models was a rule: the presence of words like "letter" in the question. The alpha protocol itself is answered by plain string comparison.

### A toy you can run

The toy below is an illustration written for this post, not c-number's code (his code is linked as a Kaggle dataset, see Sources). Part (a) computes both cuts on the nine example keywords. Part (b) runs the fallback engine on eight candidates with a hand-made answer table, choosing each question by expected entropy and updating with an answer reliability of 0.9.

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

## Runners-up and the best contrasting approach

### 2nd place, Tricksy Hobbitses: a long-tail dictionary and an LLM that keeps notes

The 2nd-place author, jademonk, built a pure LLM agent first and added alphabetical search "quite late", once it was clear "there would be a cluster of high win-rate alpha agents at the top". He adopted the same handshake.

The dictionary is different. He started from a public list of 333,333 English unigrams and filtered it to **120k** with two LLM questions ("is it a valid English word which is not an acronym or abbreviation?" and "Is it familiar to a layman?"), leaving the frequency order in place. The search first looks for the keyword's *first word*, always guessing the highest-frequency unused word inside the bounds, so that it would name a common keyword before rival alpha agents. Once the first word is pinned down, Llama proposes noun phrases that start with it: "fabric" led to "fabric glue". Truncating the list to 65k or 32k words to leave rounds for phrases did worse than keeping the long tail. The writeup reports an **89% keyword find rate** in private-leaderboard alpha matches.

For non-alpha partners the agent is the most LLM-native in the top three: Llama 3.1 8B in 8-bit, no fine-tuning, no precomputed questions, cycling through *category* splits, *location*, *size*, and *enumerate and split* (list 30 candidates, ask for a question that halves them). The guesser keeps a running paragraph summary, rewritten after each answer, which "often allowed my guesser to recover from incorrect answers provided by unreliable answerers". His answerer substitutes the keyword back into the question before answering, which he calls "a very important finding" for accuracy, and answers spelling, list and alphabetical questions with code.

The bank recorded his code link as not captured; the writeup links it as a [public Kaggle notebook](https://www.kaggle.com/code/jademonk/tricksy-hobbitses-llm-20-questions-solution).

### 3rd place, loh-maa: publish the exploit, then out-engineer it

loh-maa's writeup opens with the controversy. The alphabetical approach "didn't fit the original concept of the competition", and he saw that it could be used "either openly or in cahoots". He judged that "the best way to prevent any secret collusion is to bring it up openly", published the protocol and an [Agent Alpha notebook](https://www.kaggle.com/code/lohmaa/llm20-agent-alpha), and then competed with it. The [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) post describes what happens when an optimiser finds a gap in an objective; here a human found it and chose to make it common knowledge, which turned a covert edge into a public convention that anyone could join.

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

His writeup also contains the most useful self-criticism of the competition. The vocabulary carried a ranking score for each keyword, and he "forgot to apply" it to the guessing order: "undoubtedly the **biggest flaw** of my solution". He quantifies it. Of the 1,798 private keywords, 1,468 were in his vocabulary. Guessing uniformly, the keyword is found around round ${1 + \log_2(30{,}004) = 15.87}$; with the ranking, the secret's average position would have been 6,123.2 and the round ${1 + \log_2(6{,}123.2) = 13.58}$. That is 2.3 rounds sooner in ${1{,}468 / 1{,}798 = 82\%}$ of games. All three numbers recompute exactly. It is the same idea that separated c-number's 1st-place agent from his 4th-equivalent one, measured from the other side.

His two submissions tested the handshake: one "actively alpha", always offering it, the other "a shy Omega", accepting but never offering. The active agent lagged at first in the pit and then "fared much better once it met other alphas and half-alphas".

### The best contrasting approach: the best agents that did not lean on the protocol

The natural contrast is not RL (none was reported) but the agent the competition was *designed* for: a language model that asks good questions. loh-maa's shy Omega, which never initiated the protocol, scored **1081.7**, which he reports as the highest among half- and non-alpha agents; next was YOLO (manh152924) at **1036.7**, both far below the winner's 1259.9. jademonk's LLM-only configuration peaked at **#7 on the public leaderboard** and ranked 7th by his own metric for LLM-only matches.

A well-built LLM questioner competed while few answerers spoke the protocol, and lost its place once enough did. Even the best non-alpha agent, Omega, was a table of LLM opinions searched by Bayes, not an LLM reasoning live.

## What did not work (from the writeups)

- **LLM-generated questions at play time (3rd).** loh-maa tried letting Llama ask questions and found them "too often erratic"; Omega also could not use them, because they were not in its table. His Llama fallback took the last 4 of 20 rounds and finished roughly 1 game in 10.
- **Deduplicating plurals for the alphabetical search (3rd).** If the vocabulary holds only "shoes", the question "precede 'shoes'?" excludes "shoe" as if it were a different word. Removing singular/plural duplicates helped Omega and hurt Alpha.
- **LLMs on letters and spelling (all three).** Every top answerer routed spelling, letter and list questions away from the LLM: regex in 3rd, LLM extraction plus code in 2nd, DeepSeek-Math in 1st.
- **An offline question bank, for one team (2nd).** jademonk built an offline asker and found his online LLM better, so he shipped the online one. That runs against 1st and 3rd, whose offline tables were central; treat it as a result about one design, not a law.
- **A stable leaderboard (everyone).** c-number writes that the leaderboard "remained somewhat unstable until the end, and any competitor in the gold zone could have potentially secured the win". Read the top five as a cluster, not an ordering.

## Lessons that transfer

1. **In a cooperative game, the protocol is the strategy.** An agreed, machine-checkable convention beat smarter solo play for all of the top three. The [game-theory post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) has the vocabulary: it is an equilibrium selection problem, and a published focal point wins it.
2. **Put the prior on the hidden target, not on the candidate count.** c-number's two agents differed in this one choice and landed at 1st and 4th-equivalent; loh-maa's forgotten ranking cost him an estimated 2.3 rounds. Information is measured in probability mass.
3. **Precompute the LLM, then search at play time.** A keyword-by-question table turns a slow, noisy model into a lookup that fits a 60-second clock on a T4 (1st and 3rd).
4. **Model your partner's model, not the truth.** Averaging three 8B-class models (1st) and preferring Llama 3 over a stronger model for "compatibility" (3rd) both forecast what the other bot will say; a reliability term keeps one wrong answer from zeroing the truth.
5. **Route the sub-tasks LLMs fail at to tools.** Letters, spelling, counting and alphabetical order went to regex, code or a math model in all three top answerers.
6. **When you find a hole in the rules, publishing it can be the robust play.** loh-maa's disclosure turned a possible covert cartel into a public convention, and he still took 3rd.

### If you enter a competition like this

- Read the rules for what they leave unsaid: what a valid message is, who shares your reward, whether partners can coordinate.
- If reward is shared with a random partner, design a cheap handshake and a full fallback; price the handshake by who you will meet at your rating, not at the top.
- Estimate the prior over hidden targets from whatever public sample exists, and use it everywhere: in the split, in the guess order, in the vocabulary.
- Move expensive model calls offline, and budget the play-time clock for lookups and arithmetic.
- Expect a noisy final ladder; two submissions with one controlled difference tell you more than one tuned submission.

For the questioner's trade-off in general terms, see [exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension). The [Rock, Paper, Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) post is this one's adversarial mirror: there you model the field to exploit it, here to cooperate with it. The rest of this wave returns to adversarial games: *Hungry Geese*, *Lux AI Season 1*, *Kore 2022*, *Lux AI Season 2* and *Efficient Chess AI*.

## References

**Competition**

- [Competition overview and rules](https://www.kaggle.com/competitions/llm-20-questions/overview)
- [Final leaderboard](https://www.kaggle.com/competitions/llm-20-questions/leaderboard)

**Writeups by rank**

- 1st, c-number: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution)
- 2nd, Tricksy Hobbitses: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/tricksy-hobbitses-2nd-place-solution-for-the-llm-2)
- 3rd, agent alpha (loh-maa): [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution)
- Places 4, 5, 9 and 10 published writeups that this post did not read beyond their titles.

**Code**

- 1st, c-number: [final submissions dataset](https://www.kaggle.com/datasets/cnumber/llm-20-questions-final-submissions) (linked at the end of the writeup; the series bank had recorded "none linked")
- 2nd, Tricksy Hobbitses: [full solution notebook](https://www.kaggle.com/code/jademonk/tricksy-hobbitses-llm-20-questions-solution) (linked in the writeup as "Full code available here")
- 3rd, agent alpha (loh-maa): [Agent Alpha public notebook](https://www.kaggle.com/code/lohmaa/llm20-agent-alpha)
