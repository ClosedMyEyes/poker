# River findings

**Status: nothing here is confirmed yet.** The first version of this page used a method that was too generous (see [METHOD.md](METHOD.md)), and its seven claims are withdrawn until they are registered and tested again. The numbers below use the current method on an older extract of the discovery database: 665,563 heads-up rivers, NL5 to NL100, before rake. They will be replaced by a run on the full database.

Gains are in bb per spot, for a typical regular in hero's seat, with 95% ranges.

## Bluffing when checked to in position

Betting 41-80% pot with no pair instead of checking back: +0.70 (+0.44 to +0.96), n = 20,471. It does not work everywhere.

| | n | Gain per spot | Points of fold rate to spare |
|---|---|---|---|
| **Line** (flop, then turn) | | | |
| x/x, x/x | 10,020 | +0.87 (+0.63 to +1.11) | 9.0 |
| villain bet, villain bet | 439 | +4.64 (+2.28 to +6.99) | 9.2 |
| villain bet, x/x | 884 | +1.88 (+0.24 to +3.52) | 6.5 |
| hero bet, x/x | 4,302 | +0.25 (-0.41 to +0.91) | 1.1 |
| x/x, hero bet | 1,367 | +0.51 (-0.33 to +1.35) | 2.0 |
| x/x, villain bet | 1,503 | +0.07 (-0.92 to +1.05) | 0.2 |
| hero bet, hero bet | 1,549 | +0.11 (-1.30 to +1.51) | 0.2 |
| **Villain** | | | |
| regular | 6,841 | +1.68 (+1.20 to +2.17) | 7.4 |
| loose-passive | 2,115 | +1.31 (+0.58 to +2.03) | 6.9 |
| under 300 hands | 10,866 | -0.02 (-0.35 to +0.30) | -0.1 |
| **River card** | | | |
| overcard | 2,029 | +1.76 (+1.05 to +2.48) | 8.8 |
| completes a flush | 3,429 | +1.15 (+0.61 to +1.69) | 5.8 |
| pairs the board | 5,277 | -0.31 (-0.85 to +0.24) | -1.4 |
| **Pot before the bet** | | | |
| under 6 bb | 7,881 | +0.90 (+0.75 to +1.06) | 12.7 |
| 6-12 bb | 6,103 | +0.48 (+0.18 to +0.78) | 3.3 |
| 12-25 bb | 3,971 | +0.49 (-0.09 to +1.07) | 1.8 |
| over 25 bb | 2,516 | +0.94 (-0.62 to +2.51) | 1.4 |

## Folding one pair

Folding instead of calling helps the players who call too much. With a regular in the seat no size shows a gain, so there is nothing here yet for someone who plays like one.

| River bet | Regular in the seat | Under 300 hands in the seat |
|---|---|---|
| up to 40% | -9.28 (± 0.73), n = 5,428 | -5.71 (± 0.39), n = 18,813 |
| 41-80% | -6.97 (± 0.71), n = 9,243 | -3.56 (± 0.39), n = 32,527 |
| 81-120% | -4.73 (± 1.94), n = 2,272 | +0.90 (± 0.92), n = 8,310 |
| over 120% | -1.89 (± 4.84), n = 560 | +6.49 (± 1.92), n = 2,932 |

Against overbets the range for regulars still covers both a gain and a loss. It needs more hands.

## Correction to the first report

It sized bets by the chips put in, even when the caller had less behind, so 17% of called low-stakes overbets were really smaller bets. With effective sizes, calling an out-of-position overbet at NL5-25 with a hand that beats only bluffs costs 1.05 pots, not 1.44. The direction holds: big bets are under-bluffed at every stake. Smaller bets are close to balanced.
