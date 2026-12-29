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
readTime: 61
---

> **TL;DR.** Kaggle's LLM 20 Questions (May 16 to August 30, 2024, **832 teams**, 50,000 USD in prizes) was meant to test how well language models ask and answer questions. It was won by a protocol. Because two bots were scored *together*, an answerer could agree to handle a machine-checkable question ("Does the keyword precede 'shoes' in alphabetical order?"), and the questioner could binary-search a dictionary. That alphabetical bisection, made public by the eventual 3rd-place finisher loh-maa, "finally dominated the top 20". The winner, **c-number** (score 1259.9), opened every game with the handshake "Is it Agent Alpha?", bisected **probability mass** instead of word count over 116,937 nouns, and fell back to entropy-minimising questions from a 455-million-cell table that three LLMs filled in offline for about 500 USD. All 20 published writeups are covered below, together with the teams' code and the public game replays. Replaying the winner's published program shows that the probability weighting saves **2.65 rounds** per game, and that his fallback table won 28% of the games where partners refused the protocol, against 6% for places 2 to 9. **The lesson:** in a cooperative game, the protocol is the strategy, and an LLM earns its place as a component, not as the player.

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

The catch is the word *if*. Bisection only works when the answerer is in on it. The answerer is a random bot of similar rating, and most bots, especially in the lower ranks, were plain LLM answerers that would happily mangle an alphabetical comparison. So a questioner needs a way to ask "do you speak this protocol?" and a fallback for when the answer is no. And because pairing is by rating, the protocol spreads unevenly: in the low-rated "pit", as competitors called it, few answerers support it, so a protocol-only agent that starts at the bottom stays there. In the language of [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals), this is a common-payoff coordination game.

### The protocol spread, but only at the top

loh-maa collected every evaluation game (100,908 episodes) and published running statistics ([a few running stats](https://www.kaggle.com/competitions/llm-20-questions/discussion/528479)) plus the [full replay dataset](https://www.kaggle.com/datasets/lohmaa/llm20-evaluation-games-collected) under an MIT licence. His table is the closest thing the competition has to a controlled experiment on "protocol or no protocol":

| How the questioner played (final snapshot, Aug 29) | Share of episodes | Keyword found |
| --- | --- | --- |
| Alpha questions after an accepted handshake | 2.1% | 35.5% |
| Alpha questions without a handshake, or after a refusal | 3.2% | 5.6% |
| Everything else (natural questions) | 94.9% | 2.5% |

![Adoption of the alphabetical protocol between August 18 and 29: answerers accepting it grew from 180 to 452 agents while refusals grew from 572 to 1,114, and games with an accepted handshake found the keyword 35.5% of the time against 2.5% for plain play](/imgs/blogs/kaggle-llm-20-questions-solutions-16.webp)

The accepted handshake won 14 times as often as plain play. Yet it stayed a minority habit: of 1,412 agents only 58 ever *offered* it, 452 accepted it as answerers, and 1,114 refused. When a pure alpha pair met a plain pair and only one side found the word, alpha won 539 of 647 such games.

**Assessment.** The 14x is not a clean causal effect, because agents that accept a handshake are also better built. But the forced-alpha row is a useful control: the same questions to partners who never agreed find the word 5.6% of the time. The protocol's value is in the agreement, not in the question.

That scarcity explains the "pit". Everyone started at a rating of 600 with random partners. loh-maa's [simulations](https://www.kaggle.com/competitions/llm-20-questions/discussion/529474) with the OpenSkill rating library argue that when a team's skill behaves like a *product* of its two members (one useless partner ruins the game), low-rated agents with near-zero partners get stuck. Chris Deotte's [animated leaderboard](https://www.kaggle.com/competitions/llm-20-questions/discussion/531062) shows the escape: on August 21 the hosts reset every agent's rating uncertainty, the alpha agents now met each other, and the top eleven split off into a second bump. All eleven gold medals went to agents that both initiate and accept the protocol.

## The scorecard

| Rank | Team | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | c-number | Search (protocol + Bayesian) | Handshake; bisection by probability mass over 116,937 nouns; entropy-minimising fallback over a precomputed answer table | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) |
| 2 | Tricksy Hobbitses | Hybrid | Alphabetical search over 120k unigrams plus LLM phrase extension; online Llama 3.1 8B for non-alpha partners | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/tricksy-hobbitses-2nd-place-solution-for-the-llm-2) |
| 3 | agent alpha (loh-maa) | Search (protocol + Bayesian) | Published the protocol; Alpha bisection, then "Omega" offline Bayesian policy, then Llama | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution) |
| 4 | Oxford Kaggle Club | Search (protocol + prior) | Alpha bisection over an LLM-generated list, priors from regeneration counts; regex, then Mistral-7B with three voting prompts | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution) |
| 5 | yukky_maru | Search (protocol + coding) | No handshake; alphabetical bisection, then Huffman-style "one of these?" questions; hand-coded answerer | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/yukky-maru-5th-place-solution) |
| 6 | Rist bot | Search (seen in replays) | Handshake and bisection; fixed question tree as fallback | no writeup |
| 7 | Ilmari Vahteristo | Search (seen in replays) | Handshake and bisection; fastest finds of the top eleven | no writeup |
| 8 | Jaja | Search (seen in replays) | Handshake and bisection in the style of the public notebook | no writeup |
| 9 | ISAKA Tsuyoshi | Search (protocol + offline table) | 2,046-word primary alpha list; offline table with a "tie" answer; Wikipedia-fed Llama 3.1 answerer | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/isaka-tsuyoshi-9th-place-solution-llm-20-questions) |
| 10 | Full Power Agent | Search (protocol + coverage) | No handshake, 2M-word tiered list; Phi-3-medium answerer with a step-by-step prompt | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/full-power-agent-10th-place-solution-a-90-coverage) |

Final ratings for places 1 to 10 ran from 1259.9 down to 1140.9, with 4th to 10th inside 30 points of each other. Prize money was 12k, 10k, 10k, 10k and 8k USD for places 1 to 5. The winner's second submission scored 1228.2, which the writeup calls "equivalent to 4th place"; as we will see, one line of code separates the two. Every team in the top 10 that published a writeup used alphabetical bisection; no reinforcement-learning solution appears in any of them.

**Coverage.** Searching the leaderboard's linked writeups and the competition forum (including the community thread [All Solutions in One Place](https://www.kaggle.com/competitions/llm-20-questions/discussion/530995)) turns up **20 published solution writeups**, at ranks 1, 2, 3, 4, 5, 9, 10, 11, 20, 21, 26, 45, 52, 58, 65, 88, 93, 108, 181 and 611. All 20 are covered below: the seven top-10 writeups in their own sections, the other thirteen grouped by approach.

## The winning solution, explained

c-number published the writeup and both final submissions as an [Apache-2.0 dataset](https://www.kaggle.com/datasets/cnumber/llm-20-questions-final-submissions): code, keyword list, prior and the full answer table. For this post I read that code, re-implemented its alphabetical engine, and checked it against loh-maa's replays. It reproduces **every one of the 1,289 guesses** in the 95 evaluation games where the two agents' handshake was accepted. So the statements below about what the agent does come from the program that won, and in three places they differ from what the writeup suggests.

### Intuition: a librarian, a card catalogue and a bet on what is likely

Picture a librarian finding one card among a hundred thousand by asking "is it before this card?". The naive one splits the drawer in half by card count. A smarter one knows "fountain" is far likelier than "celastrus" (a vine), so she splits where half the *probability* lies. She needs fewer questions for common words, which are the ones the organisers picked. c-number built that librarian, plus a second one for partners who do not speak the protocol.

### The handshake

Every game starts with the same question: "Is it Agent Alpha?". An answerer that implements loh-maa's public protocol replies "yes"; a plain LLM answerer replies "no" (there is no keyword called Agent Alpha). One round buys the questioner certainty about which engine to run for the next nineteen.

A "Force Agent Alpha" variant would save that round. c-number kept the handshake because of the pit: an agent that starts low meets mostly non-alpha answerers, and "losing when at the top of the leaderboard but paired with a low-scoring agent results in a substantial point loss". In hindsight, he writes, forcing the mode "might have been viable, given the final competition landscape". Under ladder rating, the opening move is priced by who you are likely to meet, not by who is best.

### Alpha mode: bisect the probability, not the list

The keyword list was **116,937 nouns** from Python's NLTK library, nouns only because the rules said keywords were "things". About half are single words (54,991) and most of the rest are two-word phrases (51,555). Each keyword got a probability of being in the private list, built from three signals:

1. the number of words in the keyword;
2. its English frequency, from a [public word-frequency dataset](https://www.kaggle.com/datasets/rtatman/english-word-frequency);
3. a "thing-ness" probability: GPT-4o mini was asked "Would the word '{keyword}' generally be considered a thing?" and the probability of the next token being "Yes" was read off.

He ranked keywords on frequency and on thing-ness, laid the public keywords over that two-dimensional grid, and read the share of public keywords in each cell as the probability, with some smoothing. Phrases missing from the frequency table used thing-ness alone. The writeup prints a few results: towel 0.222, titanium 0.130, chocolate egg 0.050, axis 0.046, mindset 0.012, banana boat 0.005, toolmaker 0.002, celastrus 0.002, ticktacktoo 0.002.

![Count bisection against mass bisection on the nine example keywords from the 1st-place writeup: the count cut leaves 22% of the probability on one side, the mass cut splits it 52 to 48](/imgs/blogs/kaggle-llm-20-questions-solutions-3.webp)

Put those nine words in alphabetical order and ask where to cut. Halving the *count* puts the cut between "chocolate egg" and "mindset": four words on the left, five on the right, but the left side holds only 22% of the probability. A "yes" there is unlikely, and a "no" barely moves you. Halving the *mass* puts the cut between "titanium" and "toolmaker": seven words left, two right, 52% against 48%. Either answer now removes about half of what you are unsure about, which is the definition of one full bit of information.

One detail only the shipped file shows: **"towel" does not have 0.222 there, it has 0.002**, the floor value. So do "apple", "banana" and "bat". They are public keywords, and all 1,088 public keywords that appear in his alpha list sit at the floor. The hosts removed the public keywords from the evaluation part-way through, and an agent that had already pushed them to the bottom stopped wasting probability on them. 2nd place did the same thing more bluntly by never guessing a public keyword.

### The engine in code

The whole alpha engine fits in two short functions ([`utils/alpha.py`](https://www.kaggle.com/datasets/cnumber/llm-20-questions-final-submissions), Apache-2.0, debug prints removed):

```python
def get_mid_testword(list_keywords_with_priority):
    if len(list_keywords_with_priority) == 0:
        return None
    priority_sum = sum([priority for keyword, priority in list_keywords_with_priority])
    mid_priority = priority_sum / 2
    priority_sum = 0
    for keyword, priority in list_keywords_with_priority:
        priority_sum += priority
        if priority_sum >= mid_priority:
            return keyword
    return None

def agent_alpha(obs, cfg):
    list_keywords_with_priority = get_list_keywords_with_priority()
    list_keywords_with_priority = sieve_list_keywords_with_priority(
        list_keywords_with_priority, obs)
    testword = get_mid_testword(list_keywords_with_priority)
    if testword is None:
        return None
    if obs.turnType == "ask":
        testword = obs["guesses"][-1]
        response = f'Does the keyword (in lowercase) precede "{testword}" in alphabetical order?'
    elif obs.turnType == "guess":
        response = testword
    return response
```

- `get_mid_testword` adds up the prior from "a" towards "z" and stops at the word where the running total passes half. That word is the cut.
- `sieve_...` rebuilds the surviving window from scratch every turn by replaying all questions and answers, then deletes words already guessed. The agent keeps no state, so a crash or restart costs nothing.
- On a **guess** turn it returns the cut word itself, not the most probable word in the window.
- On the next **ask** turn it asks about the word it just guessed. Guess and question are the same word: "is it X?" and then "does it come before X?".
- If the window is empty it returns `None`, and the outer switchboard hands the game to the fallback engine.

Here is that loop in a real evaluation game. The keyword was "cookie", and the agent named it in round 11:

![A real game replayed: the winner's window shrinks from 116,937 nouns to 20 in eleven rounds as each cut word, from lake salmon to cookware, halves the remaining probability until cookie is guessed](/imgs/blogs/kaggle-llm-20-questions-solutions-26.webp)

Watch the third and fourth rows. The count falls from 59,941 to 26,410, more than half, because the words after "bull bay" and before "damage control" hold more probability than their number suggests. The mass column, by contrast, halves like clockwork: 999.7, 499.8, 249.9, 125.0. (The total is about 1,000 because each entry is the chance that one word is on the list, and he expected about a thousand hits.)

### How much is the mass cut worth? An ablation he did not run

The writeup reports no ablation for this idea, but everything needed is public. I took the 1,800 distinct keywords that appear in the evaluation games, kept the 1,474 his list can reach (81.9%, counting plurals), and played each one against a perfect answerer under five policies:

| Where to cut | What to guess | Found within 20 rounds | Mean round |
| --- | --- | --- | --- |
| half the probability (shipped) | the cut word | 1,471 | **13.17** |
| half the count | the cut word | 1,470 | 15.82 |
| half the count | first word left (public notebook) | 1,468 | 16.22 |
| half the count | most probable word left | 1,469 | 12.38 |
| half the probability | most probable word left | 1,470 | **12.24** |

![Rounds needed to find each of 1,474 private keywords with the winner's list: cutting by probability mass peaks at round 13 with a mean of 13.17, cutting by word count peaks at round 17 with a mean of 15.82](/imgs/blogs/kaggle-llm-20-questions-solutions-27.webp)

Three things come out of this table.

**The mass cut is worth 2.65 rounds**, with no change at all in how many keywords are found. In an alpha-against-alpha race both sides will usually get there; the pair that arrives first wins. In a head-to-head on the same keyword the mass cut is faster 1,169 times, slower 200 times, and tied 105 times. The simulation also agrees with reality: in the 70 real handshake games where the agents found the word, the mean round was 13.1 for one submission and 13.2 for the other.

**The guess is worth as much as the cut.** Keeping the dumb count cut but guessing the most probable word left gives 12.38, *better* than the winner's mass cut. The prior has to enter the search somewhere; whether it moves the knife or picks the guess is nearly interchangeable.

**The winner left about 0.9 rounds on the table.** Using the prior for both gives 12.24. The writeup reads as if the agent did so; the code guesses the cut word. 2nd, 4th, 5th and 10th place all guess the likeliest survivor and cut by count, and by this measure that is the slightly better half to pick. What saved c-number is that his prior was good.

How good? Compare what it predicted with what happened:

![Calibration of the winner's keyword prior in six buckets: predicted and actual rates agree up to 5%, then the prior is too cautious, predicting 14% where 34% of words were private keywords and 21% where 45% were](/imgs/blogs/kaggle-llm-20-questions-solutions-28.webp)

Up to about 5% the prior is almost exactly calibrated, which is impressive for something fitted on a different list. At the top it is too shy: words he gave about 21% turned up 45% of the time. The order is right in every bucket, and order is what bisection needs. Bolder numbers at the top would have cut a little faster.

### A bug that threw away answers

Reproducing every guess required copying one mistake. The function that reads back his own question accepts only letters and spaces in the quoted word (`[a-zA-Z\s]+`). His list has 1,603 entries with something else in them, mostly an apostrophe or a full stop. When one of those becomes the cut word, the question goes out, the partner answers correctly, and the parser then fails to recognise its own question and **throws the answer away**.

![In the game for arcade, the partner answered that the keyword precedes "artist's workroom", but the apostrophe made the parser drop that answer and the next cut landed on the wrong side](/imgs/blogs/kaggle-llm-20-questions-solutions-31.webp)

In the game for "arcade", round six cut at "artist's workroom". The answer was yes, so the keyword is to the left. The next cut was "artistic movement", to the right: a question whose answer was already known. This happened in 12 of the 95 handshake games. The entries hold only 0.7% of the prior, but a few of them ("artist's workroom", "fisherman's knot") sit on popular cut points. **Assessment:** replayed over the 1,474 reachable keywords, the bug touches 12% of games, costs about 1.3 rounds in those, and 0.16 rounds on average. That is far less than the prior gains. The lesson is about testing. Local self-play still wins such games, so nothing looks broken; only a check that the window shrinks after every answer would catch it.

### Fallback mode: an LLM turned into a lookup table

When the partner says "no, I am not Agent Alpha", the questioner has to ask natural-language questions and live with LLM answers. c-number's approach follows the solution posted by the [majimekun team (11th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/majimekun-11th-place-solution-majimekun): choose the question that minimises the expected entropy of the posterior over keywords, then update the posterior with Bayes' rule when the answer arrives.

![The 1st-place agent: a handshake routes to probability-weighted bisection or to entropy-minimising questions over a precomputed table; the answerer routes letter questions to a math model](/imgs/blogs/kaggle-llm-20-questions-solutions-5.webp)

What makes this fit in 60 seconds on a T4 is that every LLM call happened before the games. The candidates were the top **~35,000 keywords** by estimated probability (37,037 in the shipped file). The questions (12,797 shipped) came from three sources: **26** letter questions ("Does the keyword begin with the letter 'a'?"), **~3,000** mined from winning games on the public leaderboard, and **~10,000** generated by GPT-4o mini, which was shown simulated candidate sets and asked for a question that would split them in half ("Is the fruit typically yellow when ripe?" for apple, banana, orange, mango). For each keyword-question pair, three models, Meta-Llama-3-8B-Instruct, Phi-3-small-8k-instruct and gemma-7b-it, were prompted "The keyword is {keyword}. {question} Answer the question above with 'Yes' or 'No'.", and the next-token probability of "Yes" was averaged across the three.

That table has about ${35{,}000 \times 13{,}000 = 455}$ million cells by his round numbers, ${474}$ million as shipped, or 1.9 GB on disk. He filled it with vLLM, first on one local RTX 4090, then on a rented 8x RTX 4090 machine for the final week, for about 500 USD. At play time no model runs in the questioner's loop. This is the core of [`utils/beta.py`](https://www.kaggle.com/datasets/cnumber/llm-20-questions-final-submissions) (Apache-2.0, condensed):

```python
PROB_WEIGHT = 0.9
data = 0.5 + PROB_WEIGHT * (data - 0.5)      # questions x keywords, P(yes)

probs_new_yes = data * probs                 # posterior if the answer is yes
probs_new_no = (1 - data) * probs            # posterior if the answer is no
probs_new_yes_sum = probs_new_yes.sum(axis=1)
probs_new_no_sum = probs_new_no.sum(axis=1)
probs_new_yes /= probs_new_yes.sum(axis=1, keepdim=True)
probs_new_no /= probs_new_no.sum(axis=1, keepdim=True)
entropy_new_yes = -(torch.special.xlogy(probs_new_yes, probs_new_yes) / np.log(2)).sum(axis=1)
entropy_new_no = -(torch.special.xlogy(probs_new_no, probs_new_no) / np.log(2)).sum(axis=1)
entropy_new = probs_new_yes_sum * entropy_new_yes + probs_new_no_sum * entropy_new_no
entropy_new[idx_questions_asked] = 1e9
idx_question = entropy_new.argmin().item()
```

- The first line is the noise model. Every table entry is pulled 10% of the way towards 0.5, so the most confident cell becomes 0.95 or 0.05, never 1 or 0. No single answer can kill a keyword.
- `data * probs` is Bayes' rule for all 12,797 questions at once: a matrix the size of the table, computed on the GPU in one step. The two sums are the probability of hearing "yes" or "no".
- Each branch is normalised, its entropy is measured in bits, and the two are averaged by how likely each answer is.
- Asked questions get an absurd entropy so they are never repeated, and the smallest one wins.

The guess is the keyword with the highest posterior, or a random pick among those within 1% of it. The code comments only that this is to "introduce some randomness".

What does it feel like in play? Here is a real refused-handshake game from the replays:

![A real fallback game: the winner's guesses drift from fountain and timer through heater, toaster and space heater to electric blanket in round 15, steered only by questions looked up from a table](/imgs/blogs/kaggle-llm-20-questions-solutions-30.webp)

The questions have no style, and one ("Is it related to food or drinks? Example: flour") was plainly scraped from another bot. But they are well chosen. Four rounds after "Is the keyword primarily powered by electricity? yes", the agent is among thermostats and heaters, and one letter question finishes the job. In another game it separated "heather" from "thistle" by asking whether the keyword is associated with a place in Europe.

### A toy you can run

The toy below is written for this post, not c-number's code. Part (a) computes both cuts on the nine example keywords. Part (b) runs the fallback engine on eight candidates with a hand-made answer table, choosing each question by expected entropy and updating with an answer reliability of 0.9.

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

### The fallback is where he beat the field

The writeup gives the fallback modest space. The replays suggest it was his largest advantage over the other gold medallists. loh-maa's [per-agent table](https://www.kaggle.com/competitions/llm-20-questions/discussion/529683) counts handshakes offered, handshakes accepted, and wins as guesser *after a refusal*:

| Agent (as guesser) | Handshake refused | Won anyway | Fallback engine |
| --- | --- | --- | --- |
| 1st c-number, both submissions | 29 | **8 (28%)** | 474M-cell table |
| 11th majimekun, both submissions | 54 | 8 (15%) | 32,000 x 1,000 table |
| 2nd Tricksy Hobbitses | 25 | 4 (16%) | live Llama 3.1 |
| 3rd agent alpha | 36 | 3 (8%) | 5,294 x 95 table, then Llama |
| 9th ISAKA Tsuyoshi | 49 | 3 (6%) | 15,113 x 521 table |
| 6th to 8th, three teams | 84 | 4 (5%) | unpublished |
| 4th Oxford Kaggle Club | 44 | 0 | none |

Places 2 to 9 together won 14 of 238 refused games, 5.9%, against his 27.6%. The samples are small, but a gap that size would arise by chance less than once in a thousand draws. The two agents with the most questions in their tables also have the best two rates among the table-based engines. ISAKA suspected the same in a comment, regretting that he had stopped at 521 questions, and majimekun wrote that their bots fell back on dull "starts with" questions because the useful ones had run out.

A caution: partners who refuse are a mixed lot, and agents met different ones. The comparison is indicative, not controlled.

**Averaging three models is the other sharp choice.** The table predicts what *an unknown partner's* LLM will say, not what is true, and most partners ran 8B-class open models. A better encyclopaedia would have been a worse table.

### What really separates his two submissions

He entered two agents, 1259.9 and 1228.2, and the writeup says the first "uses this biased keyword probability, while the fourth-place agent assumes equal probability for every keyword". That is easy to read as "mass bisection against count bisection". It is not what the code does. A file-by-file comparison of the two archives finds **one changed line**, in the fallback engine:

```python
USE_EQUAL_PROB = False   # submit1_weighted
USE_EQUAL_PROB = True    # submit2_equal
```

`alpha.py` and the prior file are byte-identical, and my re-implementation with the mass cut reproduces both agents' alpha games guess for guess. The flag only changes the *starting* distribution when a handshake is refused. The replays fit: after an accepted handshake the two agents found the word in 31 of 41 and 39 of 54 games at mean rounds 13.1 and 13.2, which is no difference. After a refusal it was 5 of 16 at round 12.6 for the weighted agent and 3 of 13 at round 18.3 for the equal one. That is the direction the prior should push, but on eight wins it proves nothing. The honest reading of the 32-point gap is mostly luck, which matches his own remark that "any competitor in the gold zone could have potentially secured the win".

### The answerer: three layers, and the LLM is last

When c-number's bot is the answerer, `utils/beta_answer.py` tries three things in order.

1. **Six regular-expression handlers.** Alphabetical questions ("precede" or "come before"), first letters, letter sets, "one of the following" lists, and "does the name include the letter". These return an exact answer. The handshake gets a "yes".
2. **DeepSeek-Math, for anything that still mentions letters or ordering.** The trigger is a short word list: "letter", "alphabetical", "lexicographical", "sorting", "precede", "come before" and a few more. This model, popular after the [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions), writes a small Python program. The prompt already contains the first lines of the function (`def solve():` and `keyword = "..."`), so it only has to complete the logic. The program runs with a two-second timeout, and the agent samples **up to five programs and stops once one answer has three votes**.
3. **Meta-Llama-3-8B-Instruct in 8-bit for everything else.** It does not generate text. The code compares the next-token probability of "yes" plus "Yes" with "no" plus "No", which cannot produce an unparseable reply. The same prompt format was used to build the table, so his answerer behaves like his own questioner expects.

The two models take turns on the T4: loading one frees the other.

**Assessment.** Layer 1 does the scoring work, because it is what alpha partners need. Layer 2 is the original part: a general "write code" tool covers the spelling questions nobody foresaw. Kha Vo, a strong competitor, called it "groundbreaking" and said it "can help you to easily win free games with rule based questioner". There is no measurement of how often it fired. For a new project the idea transfers directly, though any current small model with tool calling would replace the specialised one.

### Budget, failures and what transfers

**Budget.** About 500 USD of rented GPUs plus one RTX 4090. The GPT-4o mini cost for 116,937 thing-ness calls and 10,000 questions is not reported. Training time is zero; nothing in the agent was fine-tuned.

**What he says fell short.** He never generated keywords outside his list ("a huge applause for those who achieved it"), so about 18% of private keywords were unreachable. His rule for choosing between the two answerer models had "room for improvement". He names no failed experiments.

**Why this beat 2nd place.** The two agents have the same shape. 2nd place had better reach (it could compose phrases); c-number had better odds (a fitted prior rather than raw word frequency, and a fallback that won more often). Their ratings, 1259.9 and 1232.6, are within the noise he describes. The evidence for "better agent" is in the replays, not in the 27 points: he found the word in 63% to 65% of all his guesser games, against 38% for 2nd place's agent and 44% for 3rd's.

**Assessment.** The largest gain in the whole solution is not his: agreeing on a protocol moves the find rate from a few percent to a third or more. On top of it, the prior is worth 2.65 rounds, and the fallback table roughly four or five times the field's win rate when the protocol is refused. The prior is cheap (one yes/no call per word) and transfers to any search over a skewed catalogue, such as product lookup or bug bisection over commits with uneven risk. The table is the expensive piece, and it transfers only where questions can be fixed in advance.

## Places 2 to 10: one protocol, six different bets

Every top-10 writeup after the winner shares his skeleton: an alphabetical search when the partner cooperates, something else when it does not. What separates them is where each team put its effort: the dictionary, the prior, the coding scheme, the fallback, or the answerer.

Because all games are public, the teams can also be compared on the same terms. The chart takes each agent that offers a handshake, keeps only the games where the partner accepted, and plots how often and how fast it found the word (my count from loh-maa's dataset, with plural-tolerant matching):

![Handshake games compared: 1st and 3rd place found the keyword in about three quarters of them, 7th place was fastest with a mean of 12.7 rounds, and 8th and 11th were slowest at more than 16](/imgs/blogs/kaggle-llm-20-questions-solutions-29.webp)

Upper left is good. A game also ends when the rival pair finds the word first, so the find rates are lower bounds on what each dictionary could do. With 34 to 57 games per agent, treat differences of ten points as noise.

### 2nd place, Tricksy Hobbitses: a long-tail dictionary and an LLM that keeps notes

The 2nd-place author, jademonk (Andrew Tratz), built a pure LLM agent first and added alphabetical search "quite late", once it was clear "there would be a cluster of high win-rate alpha agents at the top". He adopted the same handshake. His code is a [public Kaggle notebook](https://www.kaggle.com/code/jademonk/tricksy-hobbitses-llm-20-questions-solution).

**The dictionary.** He started from a public list of 333,333 English unigrams and filtered it to **120k** with two LLM questions ("is it a valid English word which is not an acronym or abbreviation?" and "Is it familiar to a layman?"), leaving the frequency order in place. The search first looks for the keyword's *first word*, cutting by count and always guessing the highest-frequency unused word inside the bounds, so that it would name a common keyword before rival alpha agents. The code skips every public keyword when guessing, a bet that the private list would not repeat them.

**The phrase step.** Once the first word is pinned down, Llama proposes twenty two-word noun phrases that start with it: "fabric" led to "fabric glue". Each phrase must agree with every earlier alphabetical answer and pass an LLM check that it is "a tangible thing". The surviving phrases are then sorted and bisected again; if the LLM offers too few, the agent bisects "fabric" plus each word of the same 120k list. Truncating the list to 65k or 32k words to leave rounds for phrases did worse than keeping the long tail.

![2nd place in two stages: bisection over 120k frequency-ordered unigrams pins down the first word, "fabric", and the LLM then proposes phrases that start with it until "fabric glue" lands](/imgs/blogs/kaggle-llm-20-questions-solutions-9.webp)

The two stages split the work by what each tool is good at: string comparison finds the first word exactly, and the LLM is only asked to name plausible phrases that start with a given word. The arithmetic is tight, though. Pinning one word among 120,000 takes about 17 questions, the handshake takes one, and only two rounds remain for the phrase unless the first word is guessed early.

**The live LLM.** For non-alpha partners the agent is the most LLM-native in the top three: Llama 3.1 8B in 8-bit, no fine-tuning, no precomputed questions. It cycles through *category* splits (leaving after four failures in a row or about twelve questions), *location*, *size*, and *enumerate and split*: list 30 candidates, then ask for a question that halves them. The guesser keeps a running paragraph summary, rewritten after each answer. The rewriting prompt says that new information wins when it conflicts with the summary, which "often allowed my guesser to recover from incorrect answers provided by unreliable answerers".

**The answerer** substitutes the keyword back into the question before answering, which he calls "a very important finding" for accuracy. This part of the notebook is worth reading (public Kaggle notebook, condensed):

```python
if 'keyword' in question.lower():
    ...   # replace "the keyword" / "keyword" with e.g. " a fox"
else:
    subject = ' ' + self.p.subject(question).strip() + ' '
    if question.lower().find(subject.lower()) > 0:
        ...   # replace the grammatical subject with the keyword
    else:
        # It once rephrased "Did a cantaloupe write 'Pride and Prejudice'?" to
        # "Did Jane Austen, not a cantaloupe, write 'Pride and Prejudice'?" :)
        question = self.p.rephrase_with_kw(question, keyword, 0.1, DEBUG)
output = self.p.answer_question(question, 0.1, DEBUG)
```

![2nd place's answerer rewrites the question before answering: a literal swap turns "Is the keyword something you can eat?" into "Is a fox something you can eat?", while a free LLM rephrase once let Jane Austen into a question about a cantaloupe](/imgs/blogs/kaggle-llm-20-questions-solutions-23.webp)

The order of the branches is the lesson. A literal swap cannot change the meaning. Asking the LLM for the grammatical subject and swapping that is a little riskier. A free rephrase is the last resort, and the author's own comment records why: the model quietly corrected the question instead of answering it. An 8B model finds "Is a fox a mammal?" easier than "The keyword is fox. Is the keyword a mammal?", because the second needs one extra step of reference.

| What he measured | Result |
| --- | --- |
| Find rate against reliable alpha answerers, his own filter ([analysis](https://www.kaggle.com/competitions/llm-20-questions/discussion/530312)) | 89% |
| Average reward of those wins | 5.81 |
| Pure LLM questioner, competitive win rate | 12% |
| LLM answerer, competitive win rate | 11% |
| Dictionary of 120k words against 65k and 32k | 120k best (no numbers given) |
| Offline question bank against live LLM | live better (no numbers given) |

The 89% needs its fine print. He counted only games with a fully reliable answerer and a keyword that was not a public duplicate, and he dropped games the rival pair ended early. On all accepted handshakes the replays give 21 of 40.

**Assessment.** Most of his points come from the shared protocol, plus a prior on the guess, the ingredient my table above values at more than three rounds. The phrase step is the only published answer to the problem that no fixed list contains everything, and it is clever, but it arrives late in the game; I would expect it to pay only when a common first word surfaces early. The keyword-substitution trick is cheap and transfers to any system where a small model answers questions about an entity. Compared with c-number, this agent is broader and slower.

### 3rd place, loh-maa: publish the exploit, then out-engineer it

loh-maa's writeup opens with the controversy. The alphabetical approach "didn't fit the original concept of the competition", and he saw that it could be used "either openly or in cahoots". He judged that "the best way to prevent any secret collusion is to bring it up openly". The timeline is short: on June 10 he posted that [the game can be subverted with non-LLMs](https://www.kaggle.com/competitions/llm-20-questions/discussion/511343), at first with regex questions; a day later he switched to alphabetical bisection and shared the [Agent Alpha notebook](https://www.kaggle.com/code/lohmaa/llm20-agent-alpha); then he competed with it. As in [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law), someone found a gap in the objective; here the finder made it common knowledge, turning a covert edge into a public convention.

The protocol is small enough to print. These are its working lines from the public notebook, condensed:

```python
HANDSHAKE = 'Is it Agent Alpha?'
keywords = sorted(allwords)

# ask: cut the list in the middle, by count
testword = AgentAlpha.keywords[len(AgentAlpha.keywords) // 2]
response = f'Does the keyword (in lowercase) precede "{testword}" in alphabetical order?'

# answer: a string comparison, no LLM
response = 'yes' if obs.keyword.lower() < testword else 'no'

# guess: keep the half that fits the answer, then take the first word left
if obs.answers[-1] == 'yes':
    AgentAlpha.keywords = [k for k in AgentAlpha.keywords if k < testword]
else:
    AgentAlpha.keywords = [k for k in AgentAlpha.keywords if not k < testword]
if AgentAlpha.keywords:
    response = AgentAlpha.keywords.pop(0)
```

The handshake string is fixed "for compatibility", and every other alpha agent copied it verbatim. The answer line is why the bit is exact: it is Python's `<` on two strings. The last line matters for what follows. `pop(0)` guesses the alphabetically *first* survivor, whatever it is.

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
<text class="ab-s" x="40" y="240">Each round also spends one guess; the public notebook guesses the first word left.</text>
<text class="ab-s" x="40" y="264">The answerer replies with a string comparison, not an LLM, so every bit is exact.</text>
<text class="ab-s" x="40" y="300">Window boundaries are illustrative; the halving counts are exact.</text>
</svg>
<figcaption>Alphabetical bisection over a sorted vocabulary. With a cooperating answerer each round removes exactly half the candidates, so a 60,008-word list needs about sixteen questions.</figcaption>
</figure>

**Three engines in order.** His own questioner tries **Alpha** first, over **60,008** keywords gathered from Llama-generated lists, research word lists, noun, animal and plant lists, a few hundred ChatGPT words, and marketplace product categories. When that vocabulary runs out, an extension asks Llama for words between the final bounds (his example: between "tow truck" and "towel"). He estimates, without measuring it, that this finishes the search about 40% of the time given three remaining guesses.

Next comes **Omega**, an offline policy of entropy minimisation and Bayesian updates over about **95 questions** and **5,294** top-ranked keywords. Llama 3's answers are stored as a *degree of truth* in [0, 1]. Each question also has a reliability, estimated by comparing those values with plain yes/no answers from Llama 3.1 on a subsample; some questions exceed 90%, some fall below 80%. Compare that with c-number, who used one global 0.9 for everything. Omega adds about fifteen random letter questions per round ("Does the keyword start with one of the letters 'A', 'B' or 'C'?") and lets the entropy score decide whether one is worth asking. A question such as "Is it sweet?" is only allowed after "Is it edible?" got a yes.

**Llama** itself comes last. If Omega has not finished after 16 rounds, Llama gets the last four guesses with the history and Omega's list of similar things.

**The two missing lines.** The vocabulary carried a ranking score for each keyword, and he "forgot to apply" it to the guessing order: "undoubtedly the **biggest flaw** of my solution". He quantifies it. Of the 1,798 private keywords, 1,468 were in his vocabulary. Guessing uniformly, the keyword is found around round ${1 + \log_2(30{,}004) = 15.87}$; with the ranking, the secret's average position would have been 6,123.2 and the round ${1 + \log_2(6{,}123.2) = 13.58}$. That is 2.3 rounds sooner in ${1{,}468 / 1{,}798 = 82\%}$ of games. All three numbers recompute exactly.

![3rd place's forgotten ranking: in the 60,008-word list the secret sits at position 30,004 on average under uniform guessing (15.87 rounds) but at 6,123.2 under the ranking he forgot to apply (13.58 rounds)](/imgs/blogs/kaggle-llm-20-questions-solutions-10.webp)

The replays let us see the flaw in the field. In the 35 games his agent won as guesser, the finds pile up exactly where the uniform formula says:

![Real win rounds of the 3rd-place agent in 35 games: the finds cluster at rounds 15 and 16, next to the uniform-guess estimate of 15.87 and about two rounds later than the ranked estimate of 13.58](/imgs/blogs/kaggle-llm-20-questions-solutions-17.webp)

This also agrees with the experiment in the winner's section: on c-number's list, going from "first word left" to "most probable word left" saves 3.8 rounds. Two authors, two lists, one conclusion.

**Offer or only accept?** His two submissions tested the handshake: one "actively alpha", always offering it, the other "a shy Omega", accepting but never offering. The active agent lagged at first in the pit and then "fared much better once it met other alphas and half-alphas": 1229.6 against 1081.7. As guesser, the active agent found the word in 35 of 79 games and Omega in 14 of 65.

**Assessment.** Omega is an impressive agent and still finished 148 points behind a bisection with a known flaw. That comparison, within one author's work, is the cleanest evidence in the competition for how much the protocol dominates. His per-question reliability is better modelling than the winner's single constant, but 95 questions were too few for it to pay. And the disclosure was generous and also good play: a convention only works if others adopt it.

### 4th place, Oxford Kaggle Club: ask the LLM five times, count what comes back

The four-person Oxford team switched to the alpha protocol "one day before the deadline" and submitted the final agent "with only 20 minutes to spare" ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution)). Both the [keyword-generation code](https://github.com/vassiliphilippov/oxfordkaggleclub-20questions-keywords) and the [submission notebook](https://www.kaggle.com/code/karamalrobaie/final-submission-2) are public.

**The prior is the idea worth stealing.** They split the public keywords 50/50 into training and validation, sorted the training half into 12 categories, then subcategories, then about 1,700 third-level leaves (Home and Living, Furniture, Seating). Llama 3.1 8B wrote 100 candidate keywords per leaf, and the whole generation ran five times. A word's count is how often it came back. If the host also built its list with an LLM, the words an LLM writes every time are the likeliest draws. Common English nouns were added with counts derived from their frequency, and countries and cities at low values "just in case".

![Generate-and-count prior: the taxonomy narrows to one leaf such as Seating, the LLM writes 100 keywords for it five times, and a word's count across the five runs becomes its prior probability](/imgs/blogs/kaggle-llm-20-questions-solutions-12.webp)

In pseudocode (the repository has no licence, so this is a paraphrase):

```python
for leaf in taxonomy:                      # 1,818 rows, 1,720 of them third-level
    for run in range(5):
        words += llm("output 100 more keywords for <Root -> Sub -> Leaf>")
count = Counter(words)                     # can exceed 5: a word may appear under several leaves
count.update(frequency_scores(common_english_nouns))
count.update(small_values(countries_and_cities))
```

The shipped file has **436,871** keywords, the longest single list in 1st to 5th place. Most evidence is weak: 233,661 words have a count of exactly 2, and 8,937 a count of 5.

**How the search uses it.** Reading the notebook corrects a natural assumption. The cut is by *position in the list*, not by probability; the counts only choose the guess.

![4th place cuts by count and bets by height: each question halves the 436,871-word list by position, and each guess takes the word with the highest prior count still inside the window, starting with health care every game; the side panel counts keywords by prior count, and more than half sit at exactly 2](/imgs/blogs/kaggle-llm-20-questions-solutions-24.webp)

A side effect of mixing two kinds of evidence is visible here. Frequency-derived counts run into the thousands ("health care" 30,527, "credit card" 6,677) while generated words sit at single or low triple digits ("sofa" 278). So the agent opens every game with "health care" and burns early guesses on common English before reaching the objects the taxonomy was built for. Putting both sources on one probability scale would have been a cheap fix.

The code has a second surprise: **it never looks at the handshake answer**. It says "Is it Agent Alpha?", then bisects regardless. If the partner refused, the agent keeps sending alphabetical questions; there is no natural-language questioner in the final version. The replays show the price: 34 finds in 53 accepted games and **zero in 44 refused ones**. When its window runs empty it guesses the word "duck", restarts, and changes "precede" to "come before", in case the partner's pattern only knew the other wording.

**The answerer** runs 22 regex functions before any model; one of them catches alpha questions with patterns like `.*(lexicographic|alphabetic|in the dictionary).*`. The team counted where its answerer wins came from: 10 through the alphabetical pipeline, 1.5 through first-letter-then-list questions, 7.5 through the LLM. That LLM is Mistral-7B-Instruct v0.1 in 4-bit. It tied with the Llamas for best on about 1,300 validation questions and was chosen for a quirk: its mistakes were mostly false "no"s. Three prompts vote, and a tie counts as "yes". The best of about ten candidates scored 91% (many others 85% to 88%), and the other two were picked to disagree with it as much as possible, by minimising the dot products of their yes/no vectors.

![4th place's answerer wins by source: 10 through the alphabetical regex, 1.5 through first-letter-then-list questions, 7.5 through Mistral-7B with three voting prompts](/imgs/blogs/kaggle-llm-20-questions-solutions-11.webp)

| Answerer tweak | Effect on validation |
| --- | --- |
| Wikipedia text as context | no improvement |
| Keyword substituted into the question, for things | no difference |
| Nudging "yes" when its probability was close to "no" | "considerable decrease" |

**Assessment.** Generate-and-count is the most reusable prior in the competition: it needs one 8B model, no labels and no token probabilities, and majimekun found the same correlation independently. Choosing prompts for *disagreement* instead of accuracy is standard ensemble thinking applied well. The skipped handshake check cost them a fallback, but with one day left it was a sensible cut. The team calls the gap between 4th and 11th "purely luck"; places 4 to 11 sit within 29 rating points.

### 5th place, yukky_maru: treat the game as a code, use Huffman

yukky_maru ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/yukky-maru-5th-place-solution), [code](https://github.com/yukimaru77/llm-20q-5th-opensource-repository), Apache-2.0) states the theory most cleanly. With a cooperating answerer, every keyword is assigned a bit string, so the questioner is choosing a code. If all keywords are equally likely, a balanced binary tree minimises the expected number of questions; if they are not, a Huffman tree does.

![Huffman against a balanced tree on four illustrative words with probabilities 0.5, 0.25, 0.125 and 0.125: the balanced tree always needs 2 questions, the Huffman tree 1.75 on average](/imgs/blogs/kaggle-llm-20-questions-solutions-13.webp)

**The cut.** His program grew out of loh-maa's notebook; the header still says "Cheers, loh-maa". The change is where it cuts:

```python
def find_closest_half(n):
    lst = [2**i-1 for i in range(1,21)]          # 1, 3, 7, ..., 1048575
    half_n = n / 2
    closest_value = min(lst, key=lambda x: abs(x - half_n))
    if closest_value > half_n:
        return n - closest_value
    else:
        return closest_value
```

One side of every cut holds exactly ${2^k - 1}$ words. The wrong guess of that turn removes one, leaving ${2^k - 2}$, an even number, so the next cut is exact again. The guess is folded into the arithmetic.

![5th place's window along the yes path: 138,401 words drop to 65,534, then halve exactly at every round down to 510, at which point the agent switches to list questions](/imgs/blogs/kaggle-llm-20-questions-solutions-18.webp)

This is neat and nearly worthless in rounds: it saves a fraction of a word per cut. What it buys is predictability.

**The list phase.** When 800 or fewer candidates remain and they fit into a 750-character question, he asks "Is the keyword one of the following?" with *all* of them. This is an exit check: is the word in my list at all? On "yes" he keeps halving, now offering the top half by word frequency. On "no" he swaps in a second list of 353,051 words, restricted to the same alphabetical bounds, and goes on. (The writeup gives the switch point as about 1,400 characters; the released code uses the 750-character limit.) He calls this Huffman-like. Strictly, the split takes the top half by *count* in frequency order, not by probability mass, so it is a balanced tree with the likely words on the "yes" side.

**The vocabulary** is 138,401 nouns from image-caption datasets (Conceptual Captions, COCO) and Amazon reviews, filtered 100 at a time by Gemini Flash, plus WordNet nouns. Checked against the 1,800 private keywords, it contains 1,440 exactly (80.0%), and 1,540 with the second list (85.6%). loh-maa reached 81.6% with less than half as many words, which says that where words come from matters more than how many there are.

**No handshake.** He bisects alphabetically against every partner, betting that many answerers had hard-coded the comparison, as two well-known public notebooks did. The replays grade the bet:

![Handshake or not in the replays: 3rd place found the word in 74.4% of 43 accepted games but 44.3% of all 79, while 5th place, which never asks, found it in 52.6% of all 78](/imgs/blogs/kaggle-llm-20-questions-solutions-19.webp)

Over all his games as guesser he found the word more often than loh-maa did (52.6% against 44.3%), and lost far more often too: 22 losses against 8. A forced agent has no fallback when the partner answers alphabetical questions with an LLM; it follows a wrong bit into an empty window.

**The answerer** is "painstakingly hard-coded": every public-replay question containing quotes or commas was split into patterns and matched by regex (letter ranges, nth character, list membership, lexicographic comparison), with Llama-3.1-SauerkrautLM-8b-Instruct for everything else. He admits in the [model summary](https://github.com/yukimaru77/llm-20q-5th-opensource-repository/blob/main/Model_Summary_yukky_maru.md) that this "is not scalable" and suggests letting an LLM write Python instead, which is what c-number did.

**Assessment.** The coding view is the right theory, and it predicts what worked for others: the gain is in the prior, not in the shape of the tree. His own prior was raw word frequency, trusted "blindly" for lack of time. The exit check is the under-appreciated trick here. Spending one question to learn that your hypothesis space is wrong, then swapping it, is a habit few search systems have.

### 6th to 8th place: no writeup, but the replays talk

Rist bot (6th, 1158.5), Ilmari Vahteristo (7th, 1153.6) and Jaja (8th, 1144.6) published no writeup and no code. Their *games* are public, though, and an alphabetical agent reveals a lot by its questions. What follows is my inference from the replays of their final submissions, not something the authors said.

| | Rist bot | Ilmari Vahteristo | Jaja |
| --- | --- | --- | --- |
| Handshake offered / accepted | 91 / 51 | 67 / 57 | 83 / 49 |
| First cut word | mackenzie | laryngitis | language unit |
| Guess rule | first word left after the cut | the word it just asked about | first word left after the cut |
| Mean round when found | 14.7 | **12.7** | 16.2 |
| Alphabetical questions, then | about 15, then fixed questions | about 13, then an LLM | about 17, then an LLM |
| Fallback style | 90 distinct questions in 40 games | mostly fresh questions | mostly fresh questions |

Rist bot and Jaja guess like loh-maa's public notebook, the `pop(0)` line. Jaja even opens accepted games with the notebook's own filler guess, "Let's try.. version 9". They won their places with a stock engine and their own word lists.

Ilmari's agent is the *fastest* of the top eleven, and it gets there while wasting half of its guesses. It asks "does the keyword precede X?" and then guesses X, every time. When the answer was yes, X has just been ruled out. That happened in 343 of its 669 alphabetical rounds. c-number uses the same pair in the other order, guessing X first and asking about it next, so no guess is wasted. Being quick despite this points to a short or well-weighted list. The find rate, 49% of accepted games, suggests the price was coverage, though rivals finishing first also lowers it.

Rist bot's fallback is a fixed decision tree with a taste for taxonomy. In its only win after a refusal it asked "Is it in the class Mammalia?", was told that the animal is not a carnivore but is a primate, and still walked through the families to "Is it in the family Ursidae?" and "panda".

One Jaja game shows how fragile the protocol is. The keyword was "thistle". The partner accepted the handshake, then said that "thistle" comes *before* "language unit". From that first wrong bit, sixteen more questions carefully searched the wrong half of the dictionary. A handshake proves that a partner knows the password, not that it can sort.

**Assessment.** 6th and 8th place show how far the public notebook goes with a decent list: gold. They also bound the value of everything the others added, roughly the 100 points between here and 1st.

### 9th place, ISAKA Tsuyoshi: a tested offline machine with a tie answer

ISAKA Tsuyoshi ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/isaka-tsuyoshi-9th-place-solution-llm-20-questions), [GitHub](https://github.com/Isaka-code/llm-20-questions), MIT, and a [Japanese article](https://qiita.com/Isaka-code/items/9b19b588f36c54845aa0)) built the most engineered solo agent of the top 10: 13 source files, 2,239 lines, and nearly a hundred test cases.

**Theory first.** Before building, he published a [reduction-factor analysis](https://www.kaggle.com/competitions/llm-20-questions/discussion/520021). If a question splits candidates into a share ${p}$ of yes and ${1-p}$ of no, the expected share that survives is ${p^2 + (1-p)^2}$, best at 0.5. A run of slightly unbalanced questions compounds:

![9th place's reduction-factor model with 1,024 candidates: perfect halving is certain to win by round 10, a factor of 0.7 is still certain by round 20, but 0.8 wins only 35% of the time and 0.9 only 7%](/imgs/blogs/kaggle-llm-20-questions-solutions-21.webp)

The table explains why natural-language play is so weak. "Is it a place?" was answered yes about a third of the time, a factor of 0.56 and quite good. But questions an LLM invents late in a game are often true for one candidate in ten, and a factor of 0.82 is on the wrong side of the cliff.

**Alpha mode** is a small piece of arithmetic. If each turn asks one bisection question and makes one wrong guess, the guess removes one more candidate, so ${i}$ turns can exhaust ${2^{i+1} - 2}$ words. He sized his primary list at **2,046** words so it empties in exactly ten turns, then searched a supplementary list (89,760 words by his article), and if that failed fell back to natural questions, assuming the partner was a "false Agent Alpha".

![9th place's 2,046-word primary list: each turn halves the candidates and the wrong guess removes one more, 2,046 to 1,022 to 510 down to 0 in exactly ten turns](/imgs/blogs/kaggle-llm-20-questions-solutions-14.webp)

This is a two-step prior: likely words first, everything else after. It should win races on common words and lose rounds on the rest, since a miss restarts the search. In the replays, nine of his 18 handshake finds came by round 13, and the other nine between 15 and 19.

**The fallback table** has **15,113 keywords x 521 questions**, answered by an LLM with three labels: yes, no and *tie* ("unsure" or "irrelevant"). The next question maximises this score ([`formulas.py`](https://github.com/Isaka-code/llm-20-questions/blob/main/src/formulas.py)):

```python
def estimate_reduction_expected_value(y: int, n: int, t: int) -> float:
    epsilon_y = 1e-10
    epsilon_t = 1e-7
    N = y + n + t
    return (y + n) / 2 - (y - n) ** 2 / (2 * N) + y * epsilon_y - t * epsilon_t
```

`y`, `n` and `t` count how many of the *current leading* keywords the table marks yes, no and tie. Without ties the formula is ${2yn/N}$, the expected number of candidates eliminated. The two tiny terms break draws: prefer more yes, avoid ties. It is entropy minimisation done by counting, with the same maximum and no logarithms.

**Soft scoring** is his best idea. The guesser does not eliminate; it scores. Strict consistency "often exhausts keyword candidates by Round 10", so each keyword starts at a tier score (0, -0.5, -1, -1.5 for tiers 1 to 4), gains 1 when the table agrees with an answer, loses 1 when it contradicts, and does not move on a tie. The top score is guessed.

![Soft scoring against strict filtering with one wrong answer: kettle loses a point in round 3 but takes the lead again from round 5, while strict filtering deletes it and has no candidates left by round 4](/imgs/blogs/kaggle-llm-20-questions-solutions-20.webp)

This is a hand-made cousin of the winner's Bayesian update. Adding and subtracting one is what log-likelihoods do when every answer is equally trustworthy.

**The answerer** stacks 23 rule-based protocols (about 15% of answers), a table of predefined keyword-question pairs (about 5%) and Llama 3.1 8B with a Wikipedia passage about the keyword in context (about 80%). Passages run from 280 to 2,048 characters, and the model may emit only one token.

| Answerer (Llama 3.1 8B) | His cross-validation score |
| --- | --- |
| no context | 17.1% |
| with a Wikipedia passage | **31.4%** |

The writeup does not define that score precisely enough to compare it with other teams' accuracies.

**Assessment.** On public-leaderboard form this was a stronger agent than 9th suggests: it reached 3rd there with fallback wins only, and during the evaluation he was once second by 0.7 points. The retrieval gain is the largest answerer improvement anyone reported, and 4th place's failure with the same idea shows that passage length mattered; they used short chunks. The tie label is the piece I would reuse first. Asking a model "is this question even sensible for this item?" removes noise that averaging cannot.

### 10th place, Full Power Agent: buy coverage

Full Power Agent ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/full-power-agent-10th-place-solution-a-90-coverage)) joined eight days before the end and spent most of it on one variable: how many private keywords the list contains. No code was released.

Measured on the 1,800 private keywords from loh-maa's collected games, a 1M-word list covered 86.56% exactly and a 2M list 87.28%, or 88.65% under the competition's matching rule.

![Coverage saturates: 3rd place's 60,008 words cover 81.6% of the private keywords, 10th place's 1M words 86.56% and its 2M words 87.28% (88.65% with the competition's matching)](/imgs/blogs/kaggle-llm-20-questions-solutions-15.webp)

**How two million words were built.** They treated the list as supervised learning with an 80/20 split of about 2,000 public keywords. An LLM saw random batches of 100 known words and wrote new ones, 50,000 times, giving about 45,000 unique words. Feeding those back in as pseudo-labels raised it to 75,000, and singular and plural forms to 100,000. GPT-4o mini then sorted random batches of 100 into ten frequency tiers, and each word's tiers were averaged. The other 1.9 million entries are Wikipedia: 900,000 unigrams and a million bigrams filtered by part of speech, with scores shifted below the generated words. The guess is always the highest-tier survivor.

**The capacity limit.** Skipping the handshake gives twenty bisection rounds, ${2^{20}}$ or about 1.05M words; counting the guess-removal effect, ${2^{21} - 2 = 2{,}097{,}150}$. The writeup prints "2.046M" for that formula; the recomputed figure is 2.10M, and the 2M list fits under either. loh-maa checked the bound in the comments and found it exact.

| Final submission | Handshake | List | Score |
| --- | --- | --- | --- |
| ranked agent | skipped | 2M | 1140.9 (10th) |
| sibling | kept | 1M | 1108.3 |

**The question that teaches.** Their bisection question carries instructions for whoever has to answer it: write both words with a space between each letter, walk through them until the first mismatch, then answer yes or no. It still ends with the exact alpha wording, so regex answerers recognise it.

![10th place's teaching question: spelled out letter by letter, kettle and kestrel first differ at position three, so the order is obvious; Phi-3-medium answers 80% to 90% of such questions correctly, while Llama 3 and 3.1 do not improve](/imgs/blogs/kaggle-llm-20-questions-solutions-22.webp)

The idea targets the real problem, which is a partner that is willing but cannot sort. A tokeniser hides letters from the model, and spacing them out puts them back. In local tests Phi-3-medium answered 80% to 90% of alphabetical questions correctly with this text. It did not help Llama 3 or 3.1, which most partners ran, and the team suspects that is why their handshake agent won only twice after a refusal.

Even 90% per answer is not enough. As the opening section showed, twenty such answers in a row are all right only 12% of the time, and bisection has no way back from a wrong turn.

**Their own answerer** is Phi-3-medium-4k with a different step-by-step prompt and up to 200 new tokens, plus regexes for common question types. A hard time guard answers "no" when less than 60 seconds of overage remain.

**Assessment.** Going from 60,008 to 2 million words bought about 6 points of coverage and cost about five extra cuts. The tiers hide most of that cost, because the guess can land before the cuts are done, and in the replays the agent found its words at round 14.4 on average, in the middle of the field. Doubling from 1M to 2M bought 0.72 points. I read this as a well-run experiment whose result is "coverage saturates", and the team's real contribution is that they measured it.

### The best contrasting approach: the best agents that did not lean on the protocol

The natural contrast is not RL (none was reported) but the agent the competition was *designed* for: a language model that asks good questions. loh-maa's shy Omega, which accepted handshakes but never offered one, scored **1081.7**, which he reports as the highest among half- and non-alpha agents; next was YOLO (manh152924) at **1036.7**, both far below the winner's 1259.9. Among agents with no alpha support at all, Chris Deotte's list puts **Joonas Maanonen's 1005.0 (21st)** first.

jademonk built a separate [LLM-only ranking](https://www.kaggle.com/competitions/llm-20-questions/discussion/530442) that drops all alpha games and measures how much each agent lifts an average partner, using the similarity between guesses and the keyword. On it majimekun is 1st, c-number 2nd and loh-maa's Omega 3rd. All three play from an offline table. Even without the protocol, the best questioners were tables of LLM opinions searched by Bayes, not an LLM reasoning live.

## The other thirteen writeups, grouped by approach

**Offline policy, no live LLM questioner.** [majimekun (11th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/majimekun-11th-place-solution-majimekun) wrote the entropy formulation the winner borrowed. Their reasoning is the best one-line case for it: a 7B to 9B model struggles to reason over twenty answers, but does well on one keyword and one question. They had about 32,000 LLM-generated keywords, about 1,000 questions, and a probability table averaged over four LLMs.

They tested word sources on held-out public keywords. WordNet's physical objects gave about 46% recall from 35,000 words, and LLM generation did "surprisingly better". How often a word was generated predicted how likely it was, so the counts became the prior, as at Oxford. Their two submissions differed in how far likely words could outweigh unlikely ones: a ratio limit of 10 won 3 of 14 games without the protocol, a limit of 400 won 5 of 40.

The answerer is a majority vote of three 4-bit models (Gemma 9B, Llama 3.1 8B, Mistral 7B), loaded in a rotating order so each turn needs two model loads instead of three. **Assessment:** the same architecture as the winner with about a thirteenth of the questions, and roughly half the fallback win rate. Its alpha mode used a flat 173,000-word list with no prior, which the team names as its main regret, and the replays agree: a mean of 16.3 rounds, the slowest of the handshake agents compared above.

**Alpha with a short LLM fallback.** [KKY (20th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/kky-20th-a-simple-solution-attempts-and-thinking) joined in the last week. The first plan was a semantic question tree; it died when open models agreed with GPT-4o and DeepSeek only 70% to 80% of the time. With two days left KKY shipped alpha over 30,000 DeepSeek-generated keywords, plus fixed questions and a self-consistency chain-of-thought asker (sample several reasoning paths, keep the majority). **Assessment:** 1006 points for two days of work is the best return on effort in the competition, and the agreement test is worth copying. Measure how often your partner's model agrees with yours before planning a twenty-step chain on it.

**LLM players steered by a fixed opening.** Three teams found that the early game should not be improvised.

- [Joonas Maanonen (21st)](https://www.kaggle.com/competitions/llm-20-questions/writeups/joonas-maanonen-21st-back-to-basics) hand-wrote a tree of 127 nodes, each holding a question *and* a guess ([code](https://github.com/JoonasMaanonen/kaggle-llm-20-questions)). Llama 3 8B takes over when the tree ends, with a clean history to read. He tested each role with ordinary unit tests; chain of thought made the answerer pass 90% of them "very consistently", where few-shot examples had been erratic. His second submission, the same agent plus the question "Is the keyword a single word?", got stuck in the pit at 749 against 1005. One extra question does not cost 256 points, so that gap is a fair measure of the ladder's noise.
- [Azat Akhtyamov (26th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/azat-akhtyamov-26th-3rd-in-non-alpha-group) built his tree automatically: take the biggest group of words, let Llama-405B propose five splitting questions, keep the most balanced, repeat. His answerer first writes a one-sentence definition of the keyword, so "bat" means one thing for the whole game. He also describes a "dirty trick": padding questions with emojis, which cost three tokens per character, to push weak answerers out of memory or time. He suspects it cost him games near the top, where agents caught the error and said "no".
- [(AI)kinator (88th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/ai-kinator-88th-place-9th-on-public-lb-pure-llm-so) labelled about 2,600 keywords against 30 questions with GPT-4o mini and chose the question order by Monte Carlo simulation ([tree code](https://github.com/dmitsutani/20qs)). The tree stops after about seven questions, where splits get lopsided, and a fine-tuned Mistral Nemo 12B continues.

**Assessment:** a fixed opening is chess theory for bots. It removes the rounds where a small model asks trivia, and it costs nothing at run time. It is also a very small version of the winner's table.

**Rephrase and vote.** [kei hasegawa (58th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/kei-hasegawa-58th-solution-simple-rephrase-agent) shuffled the history and had Gemma rewrite it as a description before each guess, because similar contexts produce similar guesses. He drew ten answers per question and took the majority. **Assessment:** shuffling is a cheap way to get diversity from one model. His own statistics show where it helped: 11 wins and 2 losses as questioner, 6 and 10 as answerer. Voting ten times with one model does not fix a mistake the model makes every time.

**Distil a frontier model into a small one.** [Kirill Yakunin (65th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/kirill-yakunin-65th-place-solution-fine-tuning-kno) had the most original training data ([code](https://github.com/KindYAK/kaggle_20q)). GPT-4o plays both sides, and from a random round between 8 and 13 the questioner's prompt secretly contains the answer, with instructions to act as if it did not know. Its later questions become sharper than it could manage honestly. The secret is then deleted from the logged prompts, and Llama 3.1 8B is trained on what remains.

![65th place's hint-and-hide distillation: GPT-4o is told the keyword at a random round between 8 and 13, the hint is erased from the training data, and the student's find rate rises from about 0% to 13% on all evaluation keywords and 31.2% on easy ones](/imgs/blogs/kaggle-llm-20-questions-solutions-25.webp)

He trained only the attention weights of the top ten layers plus the embeddings and output head, on one A100. [Behavior Cloners (93rd)](https://www.kaggle.com/competitions/llm-20-questions/writeups/behavior-cloners-93rd-place-solution-cloning-gpt-4) followed [Zhang, Lu and Jaitly's 20-questions paper](https://arxiv.org/abs/2310.01468) more directly: fine-tune Llama 3.1 8B on GPT-4o's *successful* games only. Together with (AI)kinator's and the paper's own numbers, this gives four measurements of the same idea:

| Student | Before | After | Teacher | Measured on |
| --- | --- | --- | --- | --- |
| Vicuna 7B (the paper) | 9% | 23% | GPT-3.5, 28% | its "things" test set |
| Llama 3.1 8B (93rd) | 5.56% | **24.07%** | GPT-4o, 23.15% | 108 held-out keywords |
| Llama 3.1 8B (65th) | about 0% | 13% | GPT-4o, 50% to 60% | 113 held-out keywords |
| Mistral Nemo 12B (88th) | not reported | close to 20% | GPT-4o, about 35% | unseen keywords |

**Assessment:** cloning works, consistently, in self-play. In one case an 8B model reached its teacher's level on this narrow task. It did not work on the ladder: Kirill measured about 15% in self-play and "much lower" against random partners. The training games contain only good answers, so the student never learns to doubt one, and the 93rd-place team says exactly that: a wrong answer sends their guesser "down the wrong path, and it very rarely recovers". Bayes with a reliability of 0.9 has that doubt built in. Training on games with injected wrong answers is the obvious experiment, and nobody reported it.

**Pure prompting.** [GizMonic Mattstitute (108th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/gizmonic-mattstitute-108th-place-full-llm-solution) wrote the most careful prompting study. The Outlines library forces every reply into a schema whose first field is a short reasoning note, so the model thinks before it commits and never returns chatter. The team picked its model by instruction-following score and found that "smart" models with a low one failed. The agent reached 12% in self-play, next to 11% for the open 7B model in the literature and 24% for humans. **Assessment:** constrained output removes a class of forfeits and is standard practice now; it does not make an 8B model a better detective.

Four more published mostly code with little explanation, so there is less to assess. [Just Be Better (45th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/just-be-better-45th-place-not-bad-as-for-first-com) and the [181st-place team](https://www.kaggle.com/competitions/llm-20-questions/discussion/531047) shared prompt-only Llama notebooks. [torino (52nd)](https://www.kaggle.com/competitions/llm-20-questions/writeups/torino-52th-place-solution-prompt-control-system) combined the public Llama 3 starter notebooks into a "prompt control system" and regretted not using alpha as a questioner. [AlphaBot Assassin (611th)](https://www.kaggle.com/competitions/llm-20-questions/writeups/alphabot-assassin-611th-place-full-llm-solution-i-) shared a Llama 3 tree-of-thought agent whose final version, its author says, missed submission in a server overload.

The gradient is clean: every writeup in the top 20 uses alpha, the best non-alpha ones lean on fixed openings or offline tables, and pure-LLM and distillation agents cluster from the 40s down.

## The technique matrix

![Technique matrix for the seven top-10 teams with writeups: alphabetical bisection is the only row filled in every column, a keyword prior is used by six of seven, and only 2nd place relies on an LLM asking live](/imgs/blogs/kaggle-llm-20-questions-solutions-7.webp)

The matrix was drawn from the writeups. The code settles three of its cells. Oxford's "?" for a live LLM questioner is a no. c-number's rule-based answerer is full, not partial, since six regex handlers run before any model. And he also votes, over up to five DeepSeek-Math programs.

Read by rows, with what each technique was worth:

| Technique | Best evidence of its value | Why it works here | Transfers? |
| --- | --- | --- | --- |
| Agreed protocol | 35.5% against 2.5% find rate | replaces a noisy channel with an exact one | whenever both sides can agree in advance |
| Handshake | 0 of 44 (ignored) against 8 of 29 (used) after a refusal | one round buys the right engine | yes; the cost is one step of twenty |
| Prior on the keyword | 2.65 rounds (cut), 3.4 rounds (guess) | hosts pick common objects | yes, to any skewed search |
| Longer word list | +5.6 points for 33 times the words | the tail is long and thin | rarely worth it past the knee |
| Offline question table | 28% against 6% after a refusal | an 8B model is reliable on one fact at a time | only when questions can be listed ahead |
| Letter and order questions to code | 10 of 19 answerer wins at Oxford | tokenisers hide letters | yes, always |
| Voting across prompts or models | not isolated by anyone | errors differ between prompts | yes, if the voters disagree |
| Retrieval for the answerer | 17.1% to 31.4% at 9th place | the model gets facts it lacks | yes, with long enough passages |

The first and third rows carry most of the ranking. Everything in the top ten is a version of "exact channel plus prior", and the remaining rows decide the games where the channel is missing. The two strategies for those games are opposites: c-number and ISAKA prepared everything offline, jademonk did everything live. The refused-handshake results favour a table, provided it is big.

## What did not work (from the writeups)

- **LLM-generated questions at play time (3rd).** loh-maa tried letting Llama ask questions and found them "too often erratic"; Omega also could not use them, because they were not in its table. His Llama fallback took the last 4 of 20 rounds and finished roughly 1 in 10 self-play games where the keyword was missing from the vocabulary. The idea was not bad, but it had no rounds left to work with.
- **Deduplicating plurals for the alphabetical search (3rd).** If the vocabulary holds only "shoes", the question "precede 'shoes'?" excludes "shoe" as if it were a different word. Removing singular/plural duplicates helped Omega and hurt Alpha. The matching rule of the game (plurals count as equal) and the rule of the channel (strings are compared exactly) disagree, and the list has to respect both.
- **LLMs on letters and spelling (every top-10 writeup).** All seven routed spelling, letter and order questions away from plain LLM answers. 10th place's step-by-step prompt got Phi-3-medium to 80% to 90% on comparisons, and did nothing for Llama. That is still a poor channel over twenty rounds.
- **An offline question bank, for one team (2nd).** jademonk built an offline asker and found his online LLM better, so he shipped the online one. His bank held categories, not a full probability table, so this is a result about one small design. The larger tables of 1st and 11th place point the other way.
- **A question tree for LLM answerers (4th).** Oxford asked an LLM the same question several times and, when the answers differed, put the keyword in both branches. They dropped the tree because "many of the other bots' LLMs had very low quality of answers". A tree cannot recover from a wrong branch, whereas a posterior can.
- **Context and logit tricks on the answerer (4th, 11th).** Oxford found no gain from short Wikipedia chunks and a "considerable decrease" from nudging "yes"; 9th place, with longer passages, did gain. majimekun found summed token probabilities worse than plain majority voting, and suspected their own token list was incomplete.
- **Fancier training (26th, 65th).** Azat's LoRA run overfitted badly, and he found Llama 3 better than 3.1. Kirill dropped noise-injected embeddings (NEFTune) and custom schedules as "less predictable". With a few hundred to a few thousand games, the data was the limit, not the optimiser.
- **A stable leaderboard (everyone).** c-number writes that the leaderboard "remained somewhat unstable until the end, and any competitor in the gold zone could have potentially secured the win". His two near-identical agents ended 32 points apart, and Joonas's 256. Read the top five as a cluster, not an ordering.

## Lessons that transfer

1. **In a cooperative game, the protocol is the strategy.** An agreed, machine-checkable convention beat smarter solo play in every top-10 writeup. The [game-theory post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) has the vocabulary: it is an equilibrium selection problem, and a published focal point wins it.
2. **Put the prior somewhere, and check that it is used.** Weighting the cut saved 2.65 rounds in my replay; weighting the guess saved 3.4. loh-maa had the scores and forgot to use them, for an estimated 2.3 rounds. A test that prints the first five guesses would have caught it.
3. **Precompute the LLM, then search at play time.** A keyword-by-question table turns a slow, noisy model into a lookup that fits a 60-second clock on a T4. Its value grew with the number of questions.
4. **Model your partner's model, not the truth.** Averaging three 8B-class models (1st) and preferring Llama 3 over a stronger model for "compatibility" (3rd) both forecast what the other bot will say; a reliability term keeps one wrong answer from zeroing the truth.
5. **Route the sub-tasks LLMs fail at to tools.** Letters, spelling, counting and alphabetical order went to regex, code or a math model in every top-10 answerer.
6. **Read the code before you believe the ablation.** The winner's writeup invites the conclusion that mass bisection separated 1st from 4th-equivalent. One line of `diff` shows the two agents share it, and the public games confirm that.
7. **When you find a hole in the rules, publishing it can be the robust play.** loh-maa's disclosure turned a possible covert cartel into a public convention, and he still took 3rd.

For the questioner's trade-off in general terms, see [exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension). The [Rock, Paper, Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) post is this one's adversarial mirror: there you model the field to exploit it, here to cooperate with it.

## References

Ranks and scores come from the final private leaderboard; replay statistics come from loh-maa's evaluation dataset, and the calculations marked as mine use that dataset with the winner's published files.

**Competition**

- [Overview and rules](https://www.kaggle.com/competitions/llm-20-questions/overview)
- [Final leaderboard](https://www.kaggle.com/competitions/llm-20-questions/leaderboard)
- [All Solutions in One Place](https://www.kaggle.com/competitions/llm-20-questions/discussion/530995)
- [The game can be subverted with non-LLMs](https://www.kaggle.com/competitions/llm-20-questions/discussion/511343)
- [A few running stats](https://www.kaggle.com/competitions/llm-20-questions/discussion/528479)
- [The ranking in other stats](https://www.kaggle.com/competitions/llm-20-questions/discussion/529683)
- [The infamous pit of non-wisdom](https://www.kaggle.com/competitions/llm-20-questions/discussion/529474)
- [Animation of gold medal winners](https://www.kaggle.com/competitions/llm-20-questions/discussion/531062)
- [Alpha performance metric analysis](https://www.kaggle.com/competitions/llm-20-questions/discussion/530312)
- [LLM performance metric analysis](https://www.kaggle.com/competitions/llm-20-questions/discussion/530442)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | c-number | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) | [submissions dataset](https://www.kaggle.com/datasets/cnumber/llm-20-questions-final-submissions) | none |
| 2nd | Tricksy Hobbitses | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/tricksy-hobbitses-2nd-place-solution-for-the-llm-2) | [notebook](https://www.kaggle.com/code/jademonk/tricksy-hobbitses-llm-20-questions-solution) | none |
| 3rd | agent alpha (loh-maa) | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution) | [Agent Alpha notebook](https://www.kaggle.com/code/lohmaa/llm20-agent-alpha) | none |
| 4th | Oxford Kaggle Club | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution) | [keywords repo](https://github.com/vassiliphilippov/oxfordkaggleclub-20questions-keywords) · [notebook](https://www.kaggle.com/code/karamalrobaie/final-submission-2) | none |
| 5th | yukky_maru | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/yukky-maru-5th-place-solution) | [repo](https://github.com/yukimaru77/llm-20q-5th-opensource-repository) | [model summary](https://github.com/yukimaru77/llm-20q-5th-opensource-repository/blob/main/Model_Summary_yukky_maru.md) |
| 6th to 8th | Rist bot, Ilmari Vahteristo, Jaja | no writeup | none | none |
| 9th | ISAKA Tsuyoshi | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/isaka-tsuyoshi-9th-place-solution-llm-20-questions) | [repo](https://github.com/Isaka-code/llm-20-questions) · [scoring formula](https://github.com/Isaka-code/llm-20-questions/blob/main/src/formulas.py) | [Qiita article](https://qiita.com/Isaka-code/items/9b19b588f36c54845aa0) · [theory post](https://www.kaggle.com/competitions/llm-20-questions/discussion/520021) |
| 10th | Full Power Agent | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/full-power-agent-10th-place-solution-a-90-coverage) | none | none |
| 11th | majimekun | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/majimekun-11th-place-solution-majimekun) | none | none |
| 20th | KKY | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/kky-20th-a-simple-solution-attempts-and-thinking) | none | none |
| 21st | Joonas Maanonen | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/joonas-maanonen-21st-back-to-basics) | [repo](https://github.com/JoonasMaanonen/kaggle-llm-20-questions) | none |
| 26th | Azat Akhtyamov | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/azat-akhtyamov-26th-3rd-in-non-alpha-group) | none | none |
| 45th | Just Be Better | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/just-be-better-45th-place-not-bad-as-for-first-com) | none | none |
| 52nd | torino | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/torino-52th-place-solution-prompt-control-system) | none | none |
| 58th | kei hasegawa | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/kei-hasegawa-58th-solution-simple-rephrase-agent) | none | none |
| 65th | Kirill Yakunin | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/kirill-yakunin-65th-place-solution-fine-tuning-kno) | [repo](https://github.com/KindYAK/kaggle_20q) | none |
| 88th | (AI)kinator | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/ai-kinator-88th-place-9th-on-public-lb-pure-llm-so) | [tree scripts](https://github.com/dmitsutani/20qs) | none |
| 93rd | Behavior Cloners | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/behavior-cloners-93rd-place-solution-cloning-gpt-4) | none | none |
| 108th | GizMonic Mattstitute | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/gizmonic-mattstitute-108th-place-full-llm-solution) | none | none |
| 181st | Azzoug Aghiles and team | [writeup](https://www.kaggle.com/competitions/llm-20-questions/discussion/531047) | none | none |
| 611th | AlphaBot Assassin | [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/alphabot-assassin-611th-place-full-llm-solution-i-) | none | none |

**Code and earlier work**

- [Collected evaluation games (loh-maa)](https://www.kaggle.com/datasets/lohmaa/llm20-evaluation-games-collected)
- [English Word Frequency dataset](https://www.kaggle.com/datasets/rtatman/english-word-frequency)

**Papers**

- [Probing the Multi-turn Planning Capabilities of LLMs via 20 Question Games (Zhang, Lu and Jaitly, 2023)](https://arxiv.org/abs/2310.01468)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions)
- [Rock, Paper, Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [Exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension)
