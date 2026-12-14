# Method

What a number in this repo means, what could make it too high, and what stops that.

## What is measured

**Gain.** Each play changes one action, such as folding where the pool called. The gain is what that change would have won in every hand where the spot came up, after rake, per 100 times the spot came up.

**Against whom.** A gain is always measured against what somebody does now. The default is a typical regular (`--seat reg`): 300+ hands, VPIP under 32 and PFR at least 0.6 of VPIP. Measured against the whole pool, plays look better than they are for anyone who already plays well.

**Count on.** Every number has a 95% range. The playbook lists its low end as "count on". Plan with that one.

**Observed or modelled.** Folding gains are observed: a called river bet shows both hands, so what the call lost is known. Betting gains are modelled: the pool checked, so nobody saw whether villain would have called.

**bb/100 is about the exact spot.** +300 bb/100 means 3 bb more every time you are in that spot and make the change. How often the spot comes up is shown next to it, and never decides whether a play is kept. A spot that comes up once in 2,000 hands and wins 20 bb is a good play. When a number is per 100 hands dealt instead, it says so.

**Swings.** A bigger bet has to earn its swings. It is only used when it wins clearly more than a smaller bet in the same spots: at least 5 bb back per 100 bb of extra chips bet, at the low end of the range.

## How a bet nobody made is priced

When the river is checked back, both hands are shown. The result of a bet is then known except for one thing: would villain have called? That is worked out hand by hand (`mda/answers.py`).

1. Villain does not know what you are about to do. So in the same spot villain holds the same hands whether you then bet or check.
2. The chance that a hand calls is therefore how often it shows up among the callers, divided by how often it shows up when the river is checked back.
3. Both sides have to be the same spots first. The bets are weighted until they match the checked hands on stake, player types, positions, line, earlier bet sizes, pot, stacks and what the board allows.
4. Players bet good hands far more often than bad ones, and those good hands hold cards villain then cannot have. The real number of combinations corrects that.
5. Every estimate is then tested against real hands, and what it gets wrong is taken out of the price.

A raise counts as a lost bet, whatever you hold.

**Spots where almost nobody bets are left out** (`answers.common`). Where a size is bet five times less often than usual, one real bet would have to speak for hundreds of checked hands. Most of these are leads into a player who just bet the turn. No bet counts for more than four times what the first matching step gives it.

**Calling instead of folding** uses the same trick from the other side. Hands that fold are never shown, but the same hands show up in the same spots when nobody bets. Take away the ones that called or raised, and what is left folded. What a call would win comes from the bets that did get called: those show what the bettor had, and the bettor does not know your hand either.

**In the other seat** some hands stay hidden after a check too, because the player in position bets and takes the pot. Every bet that did get called then stands for the ones that were not seen (`answers.stands_for`).

## What could make a number too high

All checks use the discovery database: 15.6 million hands dealt, 588,706 heads-up rivers.

| Risk | What is done about it | Evidence |
|---|---|---|
| The gain comes from weak players in your seat | Measured against regulars only | It matters, in both directions. Overbetting air at a regular wins a regular 444 bb/100 in position and a typical player 289. Betting 41-80% with air at an unknown player wins 85 and 93 |
| Bets were made in easier spots than the ones checked | Weighted to match, then corrected (steps 3 and 5) | Made-up villains on the real cards, 41-80% bets in position, two rounds. Betting: 57 of 60 ranges held the true gain, air came out 0.05 bb too low. Calling: 45 of 51 held it. Calls with weak pairs came out 0.4 bb per spot too high and with second pair 0.3, so small gains from calling are not trusted. Other sizes: overbets held the truth in 30 of 30 ranges, bets up to 40% in 25 of 30. Every miss at up to 40% said too little, by about 0.2 bb. Calls against overbets came out 3 to 5 bb too high, so none are used |
| One rare bet decides the price | Spots where almost nobody bets are left out | Before that, one NL5 hand made up most of the uncertainty of small bets when acting first. Without those spots that uncertainty is half as big, and the gain against regulars is 266 bb/100 instead of 376 |
| Good hands block the hands that would call | Step 4 | Without it, bets with made hands come out 0.2 to 0.4 bb per spot too high |
| Players picked their bets using something the hand history does not show, such as timing or notes | Not corrected, only checked. Nobody folds the best hands, so for those the chance to call or raise has to come out at 100% | Top 10% of hands against bets in position: 105, 101, 100 and 100% for the four sizes, each ± 5 to 13. Acting first: 99, 99, 97 and 88%, and 79% for regulars against overbets. So overbets when acting first were made in easier spots than the price knows. That is one reason why play 2 in [RIVER.md](RIVER.md) is a small bet, not an overbet |
| Bets win less often when called than the price says | Not corrected, only checked. Every real bet that got called shows both hands, so the share that was ahead is known | Price minus reality per called bet: air within 0.1 bb at every size in both seats, no pair with the best card within 0.16, weak pairs within 0.32. Bets with second pair or better can be 1 to 5 bb off, so those prices are not used |
| The model itself is wrong | A second estimate uses only money won: no cards, no model of who calls | In pots won per extra bet. Overbets: +0.21 ± 0.13 in position, +0.15 ± 0.11 acting first. Smaller bets: +0.13 ± 0.07 in position, -0.02 ± 0.05 acting first |
| Rake | Real rake where a pot was played. 5% for bets nobody made, plus the 1 bb jackpot fee for pots of 30 bb or more | With that fee, pots, bets, rake and winnings add up in 98.6% of hands. Without it, 74.6% |
| The stack is too short for the bet | Those hands are left out | |
| Villains fold less to people who bet a lot | Not corrected, only checked | Players were split in four groups by how often they overbet. In position the folds were 75.4, 75.3, 75.3 and 75.2%, acting first 70.3, 71.4, 70.0 and 72.4% |
| Cards stay hidden when a hand loses | Nothing to correct | Both hands are known in 100% of river showdowns |
| A few players decide the result | Ranges are clustered on villain and hero, and widen when few players carry the result (`eff_players`) | |
| Enough searching always finds something | False discovery control in the search, then a test on hands that were not searched | 800 claims worth exactly nothing, the ten best of each search: 2.6% were confirmed, 2.5% is allowed |
| The winner of a search is partly luck | Holdout numbers replace discovery numbers, and "count on" is what gets used | Planted gains: search results 10-24% too high, confirmed ones between 2% too low and 3% too high. Count on was higher than the truth in 1-3% |
| The same hands get tested until something passes | See the holdout rules | |
| Overlapping plays are added up | The exam counts each hand once | |

Repeat the checks with `python -m mda audit money`, `fake`, `worthless` and `rehearse`, and `python -m mda.modules.river_checks`.

## Holdout rules

1. Mark reviews the wording before a claim is committed. Each claim lists where it fails: board, action before the river, stake and player type. Spots with too few hands are left out.
2. A claim is committed before it is tested. Edited files are refused, so a changed idea needs a new id.
3. Hands that also exist in discovery are removed by hand number.
4. A claim is only tested on hands that were unopened in its area when it was committed. Register every claim for an area before testing the first one. Later ideas wait for new hands.
5. `confirm` first counts hands only. If the test has under 80% power, planning on 70% of the discovery effect, it stops without looking.
6. Retests get stricter: look k uses alpha 0.05 / (k(k+1)). The playbook reports all looks together, not just the one that passed.
7. Every test is logged, pass or fail. The playbook also needs a 10% false discovery rate over all claims tested.
8. `python -m mda recheck` is the one exception to rule 4. It tests a committed claim once on holdout hands that earlier claims already used. Mark asked for it on 2026-12-13, because new hands were weeks away. Those results carry an asterisk everywhere, never count as confirmed, and don't use up one of the claim's own looks. New hands still have to confirm them. Next to the gains, only one more thing was read from those hands: how often the same real bets were folded to and the same real calls won.
9. Hands dated from `exam_from` on stay closed. `python -m mda exam` opens them once, when the playbook is finished, and prices all confirmed plays as one strategy.

The lock prevents accidents. It cannot stop someone from opening the holdout files directly, so don't.

## Streets before the river

Most hands never show their cards, so a play may only be priced in one of these ways:

- **Money.** When the other option is folding, the result of continuing is known from money won, whatever the cards were. If regulars lose money on average by calling somewhere, that loss is the gain of folding.
- **Floor.** A bluff counts as lost whenever it is not folded to, and it has to beat what the average checked hand wins in matching spots. A bluffing hand is weaker than that average, so the real gain is higher. River example: leading into a player who bet the turn (`lead_into_bettor`). Only 1 in 8 such spots sees a lead, so bets in other spots say little about it. Check card removal first: real leads often hold the cards that make villain fold.
- **Habit.** Players who take an action often are compared with players who rarely do, in matching spots, by money won. This also catches what happens on later streets.

## What this cannot prove

- That opponents keep folding once you, or many others, change how you play.
- That it holds on another site, or years from now. The holdout is the same site a few weeks later, with many of the same regulars.
- That you play like the typical regular. If you already do better in a spot, you gain less.
- That you can label a villain as well as the database can. Labels use every hand a player has, and at the table you may have fifty.
- That players never picked a bet using something the hand history does not show, such as timing or notes. The two checks above speak against a large effect.

## Names used in slices

- **Hero** is you in the spot. **Villain** is the player being exploited.
- **Line** is flop, then turn: `xx` checked through, `hero` hero bet and villain called, `villain` the reverse, `raised` any raise, `other` a third player bet. `hero-xx` means hero bet the flop and the turn was checked through.
- **pfr** is who raised last before the flop. **matchup** is hero's position, then villain's: `BTNvBB`.
- **Size** is the bet against the pot, counting only chips the other player could match: `small` up to 40%, `medium` 41-80%, `large` 81-120%, `overbet` 121-250%, `huge` above.
- **depth** is the stack behind divided by the pot at the start of the river (`spr`). **pot_size** is that pot in big blinds.
- **margin_pts** is how many percentage points less villains could fold before a bluff stops paying.
- **Pools.** `unknown` is under 300 hands. Others use VPIP and PFR over all stakes: `fish` VPIP 40+, `nit` VPIP under 15, `reg` VPIP under 32 with PFR/VPIP of 0.6+, the rest `loose_passive`.
