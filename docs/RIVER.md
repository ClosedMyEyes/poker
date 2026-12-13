# River findings

**Status: nothing here is confirmed yet.** The first version of this page used a method that was too generous (see [METHOD.md](METHOD.md)), and its seven claims are withdrawn until they are registered and tested again. The numbers below use the current method on an older extract of the discovery database: 665,563 heads-up rivers, NL5 to NL100, before rake. They will be replaced by a run on the full database.

That extract labels player types at NL5-25 only, so "regular" means a labelled regular at those stakes. NL50-100 players are split by how many heads-up rivers they played instead.

Gains are in bb per spot, with 95% ranges.

## Bluffing when checked to in position

Betting 41-80% pot with no pair instead of checking back:

| Hero | n | Gain per spot |
|---|---|---|
| Regular, NL5-25 | 18,290 | +0.70 (+0.42 to +0.98) |
| 300+ rivers, NL50-100 | 14,781 | +0.42 (+0.11 to +0.73) |
| Under 26 rivers, NL50-100 | 10,682 | +0.27 (0.00 to +0.54) |

It does not work everywhere. For a regular at NL5-25:

| | n | Gain per spot | Points of fold rate to spare |
|---|---|---|---|
| **Line** (flop, then turn) | | | |
| x/x, x/x | 9,076 | +0.88 (+0.64 to +1.13) | 9.2 |
| villain bet, villain bet | 394 | +4.29 (+1.81 to +6.77) | 8.6 |
| villain bet, x/x | 789 | +1.66 (-0.10 to +3.42) | 5.7 |
| x/x, hero bet | 1,210 | +0.76 (-0.10 to +1.63) | 3.0 |
| hero bet, x/x | 3,772 | +0.21 (-0.52 to +0.93) | 0.9 |
| x/x, villain bet | 1,346 | +0.27 (-0.77 to +1.30) | 1.0 |
| hero bet, hero bet | 1,349 | +0.02 (-1.51 to +1.54) | 0.0 |
| **Villain** | | | |
| regular | 6,699 | +1.67 (+1.18 to +2.16) | 7.4 |
| loose-passive | 2,089 | +1.30 (+0.56 to +2.03) | 6.8 |
| under 300 hands | 8,874 | -0.16 (-0.53 to +0.21) | -0.8 |
| **River card** | | | |
| overcard | 1,822 | +1.87 (+1.10 to +2.65) | 9.3 |
| completes a flush | 3,049 | +1.11 (+0.54 to +1.68) | 5.7 |
| pairs the board | 4,721 | -0.29 (-0.87 to +0.30) | -1.3 |
| **Pot before the bet** | | | |
| under 6 bb | 7,064 | +0.89 (+0.73 to +1.06) | 12.6 |
| 6-12 bb | 5,464 | +0.50 (+0.18 to +0.81) | 3.4 |
| 12-25 bb | 3,536 | +0.53 (-0.10 to +1.15) | 1.9 |
| over 25 bb | 2,226 | +0.86 (-0.85 to +2.56) | 1.3 |

## Folding to big bets

Folding instead of calling helps the players who call too much. Those are the ones with few hands. Frequent players already pick these calls about right, at both stake levels, so there is nothing here yet for someone who plays like a regular.

| Hero | One pair, bet over 80% pot | One pair, bet over 120% pot | Second pair or worse, bet over 80% pot |
|---|---|---|---|
| Regular, NL5-25 | -4.42 (-6.38 to -2.45), n = 2,512 | -3.27 (-8.51 to +1.97), n = 493 | +0.05 (-2.24 to +2.34), n = 1,074 |
| Under 300 hands, NL5-25 | +4.79 (+3.43 to +6.15), n = 3,436 | +10.03 (+7.01 to +13.04), n = 908 | +4.81 (+3.32 to +6.30), n = 1,926 |
| 300+ rivers, NL50-100 | -3.69 (-5.74 to -1.63), n = 2,354 | +1.06 (-4.22 to +6.34), n = 509 | -1.23 (-3.55 to +1.08), n = 1,138 |
| Under 26 rivers, NL50-100 | +6.22 (+4.59 to +7.86), n = 1,965 | +9.03 (+5.47 to +12.60), n = 545 | +5.90 (+4.07 to +7.74), n = 1,088 |

## Correction to the first report

It sized bets by the chips put in, even when the caller had less behind, so 17% of called low-stakes overbets were really smaller bets. With effective sizes, calling an out-of-position overbet at NL5-25 with a hand that beats only bluffs costs 1.05 pots, not 1.44. The direction holds: big bets are under-bluffed at every stake. Smaller bets are close to balanced.
