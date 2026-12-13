# Method

What a number in this repo means, what could make it too high, and what stops that.

## What is measured

**Gain.** Each play changes one action, such as folding where the pool called. The gain is what that change would have won in every hand where the spot came up, after rake, divided by all hands dealt, times 100.

**Against whom.** A gain is always measured against what somebody does now. The default is a typical regular (`--seat reg`): 300+ hands, VPIP under 32 and PFR at least 0.6 of VPIP. Measured against the whole pool, plays look better than they are for anyone who already plays well.

**Count on.** Every number has a 95% range. The playbook lists its low end as "count on". Plan with that one.

**Observed or modelled.** Folding gains are observed: a called river bet shows both hands, so what the call lost is known. Bluffing gains are modelled: the pool checked, so the result of a bet has to come from matching spots where somebody did bet.

## What could make a number too high

The evidence comes from 665,563 real heads-up rivers of the discovery database (an older extract, before rake).

| Risk | What is done about it | Evidence |
|---|---|---|
| The gain comes from weak players in your seat | Measured against regulars only | Folding one pair to river overbets at NL5-25 gains 10.0 bb per spot (± 3.0) with an under-300-hands player in the seat, and -3.3 (± 5.2) with a regular |
| Bets were made in easier spots than the ones checked | Each checked spot is priced from bets with the same pot size, stacks, board, line, positions, stake and player types (`mda/matching.py`) | Made-up villains with a known fold rate: the old formula said 1.21 bb where the truth was 0.96. This one says 0.98 where the truth is 0.98, and -0.03 where it is 0 |
| Your own cards change how often villain folds | 1.5 points are taken off the fold rate | Dealing every villain hand on real boards gives 0.7 to 1.2 points |
| The stack is too short for the bet | Those hands are left out | |
| Villains fold less to people who bluff a lot | Not corrected, only checked | Same spots, same size: 59% folds to players who bet 29% of the time, 58% to players who bet 48% |
| The model is wrong in a way nobody thought of | A second estimate that uses only money won, no cards and no fold rates | Players who bet more often when checked to win 0.15 pots (± 0.06) more per extra bet. The model says 0.13 for no-pair hands, before the 1.5 points |
| Cards stay hidden when a hand loses | Nothing to correct | Both hands are known in 100% of river showdowns |
| A few players decide the result | Ranges are clustered on villain and hero, and widen when few players carry the result (`eff_players`) | |
| Enough searching always finds something | False discovery control in the search, then a test on hands that were not searched | 1,000 claims worth exactly nothing, the ten best of each search: 2.1% were confirmed, 2.5% is allowed |
| The winner of a search is partly luck | Holdout numbers replace discovery numbers, and "count on" is what gets used | Planted gains: search results 25-32% too high, confirmed ones 2-10% too high. Real hands split in three parts, with the third as the truth: search 3-29% too high, confirmed anywhere from 4% too low to 19% too high, and 0-2% too high for the river bluff with a regular in the seat. "Count on" averaged 0.36 to 0.60 of the true gain |
| The same hands get tested until something passes | See the holdout rules | |
| Overlapping plays are added up | The exam counts each hand once | |

Repeat the checks with `python -m mda audit fake`, `worthless` and `rehearse`, and `python -m mda.modules.river_checks`. `python -m mda audit money` checks that pots, bets, rake and winnings add up hand by hand.

## Holdout rules

1. A claim is committed before it is tested. Edited files are refused, so a changed idea needs a new id.
2. Hands that also exist in discovery are removed by hand number.
3. A claim is only tested on hands that were unopened in its area when it was committed. Register every claim for an area before testing the first one. Later ideas wait for new hands.
4. `confirm` first counts hands only. If the test has under 80% power, planning on 70% of the discovery effect, it stops without looking.
5. Retests get stricter: look k uses alpha 0.05 / (k(k+1)). The playbook reports all looks together, not just the one that passed.
6. Every test is logged, pass or fail. The playbook also needs a 10% false discovery rate over all claims tested.
7. Hands dated from `exam_from` on stay closed. `python -m mda exam` opens them once, when the playbook is finished, and prices all confirmed plays as one strategy.

The lock prevents accidents. It cannot stop someone from opening the holdout files directly, so don't.

## Streets before the river

Most hands never show their cards, so a play may only be priced in one of these ways:

- **Money.** When the other option is folding, the result of continuing is known from money won, whatever the cards were. If regulars lose money on average by calling somewhere, that loss is the gain of folding.
- **Floor.** A bluff counts as lost whenever it is not folded to, and it has to beat what the average checked hand wins in matching spots. A bluffing hand is weaker than that average, so the real gain is higher.
- **Habit.** Players who take an action often are compared with players who rarely do, in matching spots, by money won. This also catches what happens on later streets.

## What this cannot prove

- That opponents keep folding once you, or many others, change how you play.
- That it holds on another site, or years from now. The holdout is the same site a few weeks later, with many of the same regulars.
- That you play like the typical regular. If you already do better in a spot, you gain less.
- That you can label a villain as well as the database can. Labels use every hand a player has, and at the table you may have fifty.
- That regulars did not pick their bluffs using something the hand history does not show, such as timing or notes. The habit check speaks against a large effect.

## Names used in slices

- **Hero** is you in the spot. **Villain** is the player being exploited.
- **Line** is flop, then turn: `xx` checked through, `hero` hero bet and villain called, `villain` the reverse, `raised` any raise, `other` a third player bet. `hero-xx` means hero bet the flop and the turn was checked through.
- **pfr** is who raised last before the flop. **matchup** is hero's position, then villain's: `BTNvBB`.
- **Size** is the bet against the pot, counting only chips the other player could match: `small` up to 40%, `medium` 41-80%, `large` 81-120%, `overbet` above.
- **depth** is the stack behind divided by the pot at the start of the river (`spr`). **pot_size** is that pot in big blinds.
- **margin_pts** is how many percentage points less villains could fold before a modelled play stops paying.
- **Pools.** `unknown` is under 300 hands. Others use VPIP and PFR over all stakes: `fish` VPIP 40+, `nit` VPIP under 15, `reg` VPIP under 32 with PFR/VPIP of 0.6+, the rest `loose_passive`.
