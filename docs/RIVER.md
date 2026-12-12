# River findings

Discovery data only: 588,706 heads-up rivers with a bet or an in-position check-back, NL5 to NL100, 15.6 million player-hands, December 2024 to February 2025, after rake. Seven claims from this page were then tested on the holdout hands and passed, see the [playbook](PLAYBOOK.md).

## The pool folds the river too much

In position, checked to, holding no pair. Betting 41-80% pot instead of checking back, by what happened before:

| Flop, then turn | n | Gain per spot | bb/100 (95% range) |
|---|---|---|---|
| x/x, x/x | 47,559 | 0.84 bb | +0.26 (+0.23 to +0.28) |
| hero bet, x/x | 15,998 | 1.15 bb | +0.12 (+0.09 to +0.14) |
| villain bet, x/x | 4,616 | 2.20 bb | +0.07 (+0.05 to +0.08) |
| x/x, villain bet | 8,119 | 1.06 bb | +0.06 (+0.04 to +0.07) |
| villain bet, villain bet | 2,088 | 3.95 bb | +0.05 (+0.04 to +0.07) |
| x/x, hero bet | 6,678 | 0.86 bb | +0.04 (+0.02 to +0.05) |
| hero bet, hero bet | 6,854 | 0.51 bb | +0.02 (-0.00 to +0.05) |
| villain bet, hero bet | 1,420 | 0.41 bb | +0.00 (-0.01 to +0.01) |

All lines together: +0.65 (+0.59 to +0.72), n = 95,858. The lines where villain already called a turn bet are worth little.

**By stake** the gain shrinks as stakes rise, and the difference is unlikely to be chance (p = 0.0002): NL5 +1.03, NL10 +0.84, NL25 +0.71, NL50 +0.62, NL100 +0.53.

**By player** most of it comes from regulars: +0.51 of the +0.65.

**Does the fold rate carry over to extra bluffs?** Cards villains turned over after hero checked back air say yes. After x/x, x/x they had no pair 66-67% of the time and top pair or better 6%. The fold rate re-estimated for those hands is slightly higher than the one used here in most lines, so the assumption is not flattering the result.

## Overfolding helps in a few places and costs a lot elsewhere

Replacing the pool's one-pair calls with folds:

| River bet | n | bb/100 (95% range) |
|---|---|---|
| over 120% | 3,748 | +0.15 (+0.11 to +0.19) |
| 81-120% | 11,584 | +0.06 (-0.00 to +0.11) |
| 41-80% | 45,556 | -1.00 (-1.09 to -0.91) |
| up to 40% | 26,509 | -0.99 (-1.04 to -0.94) |

Second pair or worse also gains by folding to 81-120% bets: +0.08 (+0.05 to +0.12), n = 5,925. Stake makes no visible difference here. Against regulars alone, folding one pair gains +0.16 over all sizes. Against players with under 300 hands it loses 1.47.

## Correction to the first report

It sized bets by the chips put in, even when the caller had less behind, so 17% of called low-stakes overbets were really smaller bets. With effective sizes, calling an out-of-position overbet at NL5-25 with a hand that beats only bluffs costs 1.05 pots, not 1.44. The direction holds: big bets are under-bluffed at every stake. Smaller bets are close to balanced.
