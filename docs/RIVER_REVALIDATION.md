# Check of the first river report

Source: the earlier extract, NL5-25 only, 257,362 heads-up rivers, 6,903,559 player-hands. Discovery data, before rake. Nothing here is confirmed on the holdout.

**The overbet finding was overstated.** The report sized bets by the chips put in, even when the caller had less behind. Of called bets labelled overbets, 17% were really smaller. With effective sizes, calling with a hand that beats only bluffs costs:

| Bettor | Size | n | Air | Balanced | EV in pots, report | EV in pots, corrected |
|---|---|---|---|---|---|---|
| In position | 81-120% | 3,578 | 24.5% | 33.0% | -0.27 | -0.25 |
| In position | over 120% | 1,225 | 26.1% | 38.0% | -0.85 | -0.63 |
| Out of position | 81-120% | 5,061 | 21.0% | 33.0% | -0.36 | -0.36 |
| Out of position | over 120% | 1,980 | 20.3% | 38.4% | -1.44 | -1.04 |

The direction holds: big bets are under-bluffed. Smaller bets are close to balanced.

**In bb/100** (95% interval), replacing the pool's one-pair calls with folds:

| River bet | n | bb/100 |
|---|---|---|
| over 120% | 1,544 | +0.12 (+0.06 to +0.18) |
| 81-120% | 5,132 | -0.03 (-0.12 to +0.05) |
| 41-80% | 19,090 | -1.13 (-1.26 to -1.00) |
| up to 40% | 11,289 | -1.11 (-1.19 to -1.03) |

So river overfolding pays only against overbets, and little. These rows cover all one-pair hands together; weak pairs alone may do better against large bets.

**The larger lead is the other side: the pool folds the river too much.** In position, checked to, betting 41-80% pot with air instead of checking back models at +0.76 bb/100 (+0.67 to +0.85, n = 44,751). The pool folds 59.0% to that size and a bluff needs 38.0%. This is modelled (see METHOD.md), so it needs the holdout test.
