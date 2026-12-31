---
title: "What 120 Crypto Pumps Have in Common, and Why the Pattern Still Loses Money"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "We ranked the five biggest gainers and losers on Binance Futures for every month of 2025 and 2026, looked for shared traits, then tested whether a screen or a chart indicator could have traded them. The traits are real, and they predict crashes as well as they predict pumps."
tags:
  [
    "crypto",
    "binance-futures",
    "altcoins",
    "short-squeeze",
    "funding-rate",
    "pump-and-dump",
    "supertrend",
    "donchian-channel",
    "backtesting",
    "volatility",
    "risk-management",
  ]
category: "trading"
subcategory: "Crypto"
author: "Hiep Tran"
featured: true
readTime: 14
substackUrl: "https://halleytech.substack.com/p/what-120-crypto-pumps-have-in-common"
---

> [!important]
> **TL;DR:** the biggest crypto pumps share a clear profile, but the profile tells you a token will move violently, not which way.
>
> - We measured 120 monthly top-five gainers and 120 top-five losers on Binance Futures from January 2025 to December 2026. The median winner rose 678% from its low to its peak.
> - 97 of the 120 winners then lost at least half their value within the next 30 days. 56 of them did it by the following day.
> - Winners and losers look alike: 77% and 79% were Binance Alpha tokens, against 35% of the whole market.
> - A breakout on triple volume lifts the chance of touching +50% within 14 days from 7.6% to 19.9%. It also lifts the chance of touching −30% from 10.8% to 25.8%.
> - Every indicator rule we tested on altcoins lost money after costs over the full two years. The best one gained 98 cents for each dollar it lost.

In April 2026 a token called RAVE closed at \$0.32 on the 8th and at \$21.94 on the 17th. Two days later it closed at \$0.64. Anyone who saw the chart afterwards asked the same question: could you have spotted it early?

So we took the question literally. We ranked the largest rises and falls on Binance Futures for all 24 months of 2025 and 2026, listed what the tokens had in common, then checked whether those traits would have made money. The chart below is the mental model for everything that follows: a slow start, a vertical middle, and an exit that lasts about two candles.

![RAVE daily closing price in April 2026, rising from 32 cents to almost 22 dollars and collapsing within two days](/imgs/blogs/what-120-crypto-pumps-have-in-common-8.webp)

This is a study of past data. It is educational, not financial advice, and none of the tokens named here is a recommendation.

## Foundations: the five terms you need

**Perpetual future.** A contract that tracks a token's price and never expires. You can bet on a rise (*go long*) or on a fall (*go short*) without owning the token. All prices in this post come from Binance's dollar-settled perpetuals.

**Leverage and margin.** Margin is the deposit you put up. Leverage is how much bigger your position is than that deposit. With \$200 of margin and 5x leverage you control a \$1,000 position.

**Liquidation.** When losses eat the margin, the exchange closes your position for you. Closing a short means *buying*. That detail drives most of this story.

**Funding rate.** A periodic payment between longs and shorts that keeps the contract near the real price. When the rate is negative, [shorts pay longs](https://www.binance.com/en/support/faq/detail/360033525031). A deeply negative rate is a sign that shorts are crowded.

**Binance Alpha and spot.** *Spot* is the ordinary market where you buy the token itself. *Binance Alpha* is Binance's area for early-stage tokens. Many Alpha tokens have a futures contract but no listing on Binance's main spot market, so leveraged bets can be large while the pool of tokens actually for sale is small.

## How we measured a pump

For each month we took each token's lowest hourly close and the highest price reached *after* it. That gives the largest rise before the turn. For losers we did the reverse, using hourly closes. We covered 685 contracts, including many that were later delisted, because leaving out dead tokens would flatter every result.

We removed one token, BABY in June 2026. A single price spike showed a rise of nearly 11,000%, but its hourly closes had only risen 73%.

The largest rises were extreme:

| Token | Month | Low to peak | Fall within 30 days of the peak |
| --- | --- | --- | --- |
| RAVE | Apr 2026 | +12,262% | −98% |
| COAI | Oct 2025 | +9,979% | −97% |
| ALPACA | Apr 2025 | +4,975% | −26%, then delisted |
| MAGMA | Dec 2026 | +4,347% | −64% by Dec 31 |
| AKE | Jul 2026 | +3,727% | −53%, then a new high |

Two warnings about this table. The low and the peak are only known in hindsight, so nobody earned these numbers. And MAGMA peaked on December 30, 2026, so its 30-day window has barely started.

Here is how four of these runs look on TradingView, on a log scale. The steepest part takes only days. The aftermath varies more than you might expect: LAB held near its highs for a month before it collapsed.

![TradingView daily candles for COAI, SIREN, LAB and MAGMA perpetuals, each showing a near-vertical rise](/imgs/blogs/what-120-crypto-pumps-have-in-common-6.webp)

*Charts: TradingView, Binance perpetuals, captured December 31, 2026. The figures in each top-left legend are that day's, not the peak's. ALPACA's chart is no longer available after its delisting.*

#### Worked example: what the median pump does to \$1,000

The median winner rose 678%, and the median fall afterwards was 75%. Combine the two medians as an illustration, starting with a perfectly timed \$1,000:

1. At the peak: \$1,000 × 7.78 = \$7,780.
2. After a 75% fall: \$7,780 × 0.25 = \$1,945.
3. Now suppose you bought halfway up, when the price was already 4x the low. Your \$1,000 peaks at \$1,945 and ends at about \$486.

In a pump, your entry price matters more than the token.

## The traits winners share, and losers share too

We compared the 240 cases with every futures token trading at the time. Four traits stood out. (Alpha and spot status use the lists as of December 31, 2026, not the status on each past date.)

![Grouped bars showing that top gainers and top losers have nearly identical traits while the whole market differs](/imgs/blogs/what-120-crypto-pumps-have-in-common-9.webp)

Look at the green and red bars. They are almost the same height in every group. A token on Alpha, without a Binance spot market, recently listed, and already swinging 9% a day is a candidate for *both* lists.

The monthly odds say the same thing. A token that was on Alpha, had no spot listing and was already volatile had a 4.1% chance of making the top five gainers in a given month, against 0.25% for a token with none of those traits. That looks like a 16-fold edge until you see the other column: the same tokens had a 4.9% chance of making the top five *losers*.

One link between the two lists is almost mechanical. Of the biggest losers, 71% had already risen 200% or more in the previous two months or so. For other tokens the figure was 11%. The crash list is largely last month's pump list.

## The engine: a short squeeze

Why do these tokens go vertical? In most cases the fuel was other people's losing bets.

![Filmstrip of a short position losing its margin as price rises until the exchange is forced to buy](/imgs/blogs/what-120-crypto-pumps-have-in-common-10.webp)

#### Worked example: a short squeeze in four steps

Suppose you short 1,000 tokens at \$1.00 with \$200 of margin. We ignore fees and the exchange's safety buffer.

1. At \$1.00 the position is worth \$1,000 and you have lost nothing.
2. At \$1.10 you owe an extra 10 cents on each token: 1,000 × \$0.10 = \$100. Half your margin is gone.
3. At \$1.20 the loss is 1,000 × \$0.20 = \$200. The margin is gone and the exchange buys 1,000 tokens to close you out.
4. That purchase lifts the price, say to \$1.40, which wipes out the next trader who shorted at \$1.15.

A rising price creates forced buyers, and forced buyers do not care about price. That is why the move gets steeper instead of slowing down.

The data fits this picture. We compared the 120 winners with 120 random tokens at the same dates:

| Sign | Big winners | Random tokens |
| --- | --- | --- |
| Peak daily volume at least 10x normal | 101 of 113 | 20 of 120 |
| More accounts short than long at the peak | 100 of 120 | 23 of 120 |
| Funding fell to −0.5% or lower | 53 of 120 | 5 of 120 |
| Price halved within 7 days of the peak | 93 of 120 | 2 of 120 |

The last leg is the violent one. In 85 of the 120 cases the price at least doubled in the final three days alone.

A squeeze needs few tokens for sale. In April 2026 [CryptoSlate described the setup](https://cryptonews.net/news/analytics/32744253/) for RAVE: an estimated 85% of the supply could not realistically trade, leaving a tradable float of about \$93.8 million under \$105.7 million of open futures bets.

## Does the news explain it?

We read up on 22 of the most extreme movers. Three groups appeared, and news alone rarely explained the size of the move.

**Disputes over who holds the supply.** On-chain investigator ZachXBT alleged that insiders may control more than 90% of RAVE's supply. Binance and Bitget said they were looking into the trading, and [RaveDAO denied any role](https://cointelegraph.com/news/ravedao-denies-manipulation-binance-bitget-probe-rave-trading) in the price action (Cointelegraph, April 19, 2026). We found similar allegations around several other names. They remain allegations, so we do not repeat them here.

**Bad news that caused a rally.** On April 24, 2025 Binance announced it would delist ALPACA. The price dipped, then [jumped about 195% within an hour](https://www.chaincatcher.com/en/article/2178972). Traders had piled into shorts because the outcome looked certain. Binance also moved funding to an hourly schedule, and the rate reached −2%, so waiting became very expensive.

**Real news, oversized reaction.** Some tokens did have a listing, a product launch or a migration plan. The price often moved well before the news, and by far more than the news seemed to justify.

#### Worked example: the cost of being right too early

Suppose you short \$1,000 of a token because it is about to be delisted, and funding is −2% every hour.

1. Each hour you pay \$1,000 × 2% = \$20.
2. After 10 hours you have paid \$200, even if the price has not moved.
3. If \$200 was your whole margin, you are liquidated without the price rising at all.

You can be correct about where a token ends up and still lose everything on the way there.

## Turning the traits into a screen

Each week we picked tokens that met three conditions using only past prices: at least three of four traits (on Alpha, no spot, swinging 9% a day, a 200% run in the last 90 days), three-day volume at least double normal, and a price no more than 60% above its 30-day low. Then we waited 30 days.

| Next 30 days, 2026 | Screened tokens | All tokens |
| --- | --- | --- |
| Doubled at some point | 22.3% | 7.2% |
| Halved at some point | 15.1% | 6.0% |
| Median result | −9.8% | −8.3% |

The screen found three times as many doublers. The typical pick still lost slightly more than the typical token. More of the 2026 picks hit −30% first (36.9%) than hit +50% first (34.3%).

Those numbers are probably flattering, too. We tried several screens and kept the best one, and we used today's Alpha and spot lists for past dates because we had no historical version. Both choices tilt results upwards, for the reasons covered in [backtesting without fooling yourself](/blog/trading/technical-analysis/backtesting-without-fooling-yourself).

## Can a chart indicator do better?

Next we tested common daily indicators on 655 altcoin contracts. First question: what happens in the 14 days after a signal?

![Four grids of 100 squares comparing how often a volume breakout and an ordinary day reach plus 50 or minus 30 percent](/imgs/blogs/what-120-crypto-pumps-have-in-common-11.webp)

| Signal | Touched +50% | Touched −30% |
| --- | --- | --- |
| Any day (baseline) | 7.6% | 10.8% |
| New 20-day high on 3x volume | 19.9% | 25.8% |
| RSI crosses above 70 | 18.9% | 21.9% |
| Supertrend turns up | 14.1% | 17.4% |
| Bollinger squeeze breaks upward | 11.5% | 10.1% |
| MACD crosses up | 8.9% | 15.3% |
| RSI recovers above 30 | 8.0% | 10.2% |

The strongest signal for a surge is also the strongest signal for a crash. "Overbought" RSI, often taught as a reason to sell, was one of the better surge detectors. Only the Bollinger squeeze, a [breakout after unusually narrow bands](/blog/trading/technical-analysis/bollinger-bands-and-volatility), raised the upside odds without raising the crash odds.

Second question: what if you simply traded each rule? Buy at the next day's open, sell on the opposite signal, pay 0.15% per round trip. *Profit factor* is total gains divided by total losses, so anything under 1.0 loses.

![Bars of profit factor for eight rules, all stopping short of the break-even line at 1.0](/imgs/blogs/what-120-crypto-pumps-have-in-common-12.webp)

No rule reached 1.0 over the two years. Results also swung by year: Supertrend scored 0.57 for trades opened in 2025 and 1.26 for those opened in 2026. A rule that works in one year out of two is a description of that year.

The win rates explain the discomfort. Supertrend won 23% of its 3,315 trades and its median trade lost 13%. Its results depended on a minority of very large winners, which is a hard thing to sit through with real money.

#### Worked example: the same RAVE signal, two exits

![TradingView daily chart of RAVE with Supertrend and a 20-day Donchian channel around the April 2026 peak](/imgs/blogs/what-120-crypto-pumps-have-in-common-7.webp)

*Chart: TradingView, RAVE perpetual on Binance. Green and red lines are Supertrend (10, 3). The blue lines are a 20-day Donchian channel, the highest high and lowest low of the last 20 days.*

Both the volume breakout and Supertrend fired on April 9, 2026. A buyer at the next open paid \$0.998. Put in \$1,000, before costs:

1. At the April 18 high of \$28.30, the position showed about \$28,370.
2. The Supertrend rule sold at the April 19 open of \$2.93: about \$2,930, a gain of 193%.
3. The breakout rule waited for a close below the 10-day low and sold on May 2 at \$0.673: about \$675, a loss of 33%.

The entry was identical, and one of the largest rallies in two years still produced a loss under one of the two exits. The exit decided the result.

## Common misconceptions

**"If I find the traits, I find the winners."** The traits find *volatility*. The same profile had a slightly higher chance of landing on the loser list than on the winner list.

**"It has gone up too far, so shorting is safe."** At the peak, 100 of 120 winners had more accounts short than long. Those shorts were the fuel. Many were right about the crash and were liquidated before it came.

**"A strong indicator signal means a good trade."** The volume breakout had the best surge rate of all and a profit factor of 0.78. How often a signal is followed by a spike says little about what you keep. Stacking signals rarely fixes that: see [the indicator trap](/blog/trading/technical-analysis/the-indicator-trap).

**"I will sell when it starts falling."** 56 of the 120 winners had lost half their value by the next day. RAVE opened at \$21.94 on April 18 and closed at \$2.93.

## How it showed up in December 2026

December tested whether the profile was stable, and part of it was not. Bitcoin fell from about \$60,000 at the start of the month to \$40,797 in the crash of December 4 and 5, then recovered to about \$51,200 by December 31.

We looked at the 20 strongest runs among 520 tokens. As before, most were Alpha tokens (75%) with no Binance spot market (65%). But only 20% had been listed for less than a year, against 74% across the full two years. The leaders were mostly older tokens bouncing from a washout: 14 of the 20 hit their low between December 4 and 6.

The squeeze signature was weaker as well. Only 10 of the 20 had more shorts than longs at the peak. What did not change was the ending: 11 of the 20 had already lost at least half their peak value by December 31.

It is one unusual month, not proof of a new regime, but it shows how quickly a "pattern" can lose a leg.

## When this matters to you

If you trade these markets, the useful lesson is about size and exits. The data supports a few modest habits:

- Treat the profile as a **risk label**. Alpha token, no spot market, 9% daily swings: expect both tails.
- Use volume and a 20-day high to notice that something is happening, and a trend line such as Supertrend to define in advance where you leave.
- Check funding before shorting. A deeply negative rate means you are paying to stand in a crowded doorway.
- Decide the loss you can accept first, then work back to the position. [Position sizing](/blog/trading/technical-analysis/position-sizing-and-kelly-criterion) matters more here than the choice of indicator.

If you do not trade them, remember this: the screenshot of a 12,000% gain is real, and so is the chart two days later.

## Sources & further reading

- Price, volume, funding and long/short account data: Binance USD-margined futures public data, January 1, 2025 to December 31, 2026. All statistics without a link are our own calculations from it. December 2026 figures are as of the afternoon of December 31.
- [Binance: introduction to funding rates](https://www.binance.com/en/support/faq/detail/360033525031)
- [CryptoSlate, via CryptoNews: thin floats and forced buying in RAVE, SIREN and ARIA](https://cryptonews.net/news/analytics/32744253/), April 22, 2026
- [Cointelegraph: RaveDAO denies manipulation as Binance and Bitget look into RAVE](https://cointelegraph.com/news/ravedao-denies-manipulation-binance-bitget-probe-rave-trading), April 19, 2026
- [ChainCatcher: the ALPACA delisting squeeze](https://www.chaincatcher.com/en/article/2178972), 2025
- Related on this blog: [breakouts versus fakeouts](/blog/trading/technical-analysis/breakouts-vs-fakeouts) and [reading a crypto blow-off top](/blog/trading/technical-analysis/case-study-crypto-blow-off-top)
