# River findings

**Status: frozen, and tested once on reused holdout hands\*. Six of seven pass there. Nothing is confirmed until new hands say so.** The seven claims of the first version are withdrawn. The method was too generous then (see [METHOD.md](METHOD.md)).

Numbers are from the discovery database unless they carry an asterisk: 2,883,185 hands, NL5 to NL100, heads-up rivers. Every gain is in bb per 100 times the exact spot comes up, for a typical regular in your seat, with a 95% range. "Last" means villain checked to you, "first" means you act first.

## Plays

| # | Play | Gain | Nothing skipped | n | Once in |
|---|---|---|---|---|---|
| 1 | Bet 121-250% pot with nothing, ace high or third pair or worse, against a regular, last | +409 (+313 to +505) | +317 (+241 to +392) | 15,984 | 606 hands |
| 2 | Bet up to 40% with the same hands, against a regular, first, after the turn was checked | +168 (+142 to +194) | +177 (+145 to +208) | 14,818 | 456 hands |
| 3 | Bet 41-80% pot with nothing, against an unknown, fish or loose-passive player, last | +148 (+125 to +170) | +114 (+88 to +141) | 8,746 | 1,108 hands |
| 4 | Bet up to 40% with nothing, against the same players, first | +103 (+85 to +122) | +109 (+82 to +136) | 7,927 | 829 hands |
| 5 | Call a 41-80% bet with second pair against an unknown player or a fish, after you check | +640 (+466 to +814) | +502 (+381 to +623) | 985 | 17,341 hands |
| 6 | The same, when they bet first | +472 (+316 to +628) | +392 (+279 to +504) | 1,342 | 12,748 hands |
| 7 | Bet 41-120% pot with nothing into a regular who bet the turn, first, when the river is the third card of a suit | +554 (+412 to +697) | +478 (+350 to +606) | 1,170 | 28,400 hands |

+409 means 4.09 bb more each time the spot comes up. The skipped spots were picked on the same hands, so the first column can be a little too high.

**Hands.** Only a pair made with your own cards counts. A pair on the board never makes "a pair" or "two pair": Q9 on KQ552 is second pair, JT there is nothing. Paired boards are in every play. "Ace high" means king high when the board has an ace.

Plays 5 and 6 may be 35 to 45 too high: calls with second pair came out that much too high on made-up players with a known answer.

## Test on reused holdout hands\*

\* About 1.27 million hands that were not searched. Earlier river claims had been tested on them, so this is a cross-check and not proof. The claims were committed first (1da6f3a). Each was tested once and every result is here. A pass needs p < 0.025, one-sided.

| # | Claim | Gain\* | n | NL5-25\* | NL50-100\* | Passed\* | Folded or won\* | Needed |
|---|---|---|---|---|---|---|---|---|
| 1 | `river-probe-overbet-last` | +180 (-3 to +362) | 6,656 | +145 (-102 to +392) | +243 (-81 to +567) | **No**, p = 0.027 | 77% ± 3 of 1,019 | 60% |
| 2 | `river-small-first-reg` | +196 (+148 to +243) | 6,042 | +160 (+102 to +218) | +249 (+163 to +334) | Yes | 51% ± 1 of 5,589 | 23% |
| 3 | `river-air-medium-last` | +148 (+114 to +182) | 3,609 | +150 (+108 to +191) | +143 (+82 to +205) | Yes | 62% ± 1 of 10,898 | 38% |
| 4 | `river-air-small-first` | +103 (+68 to +137) | 2,997 | +137 (+86 to +189) | +55 (+6 to +104) | Yes | 40% ± 1 of 7,384 | 23% |
| 5 | `river-call-second-pair-after-check` | +366 (+98 to +634) | 442 | +410 (+83 to +738) | +271 (-224 to +766) | Yes | 48% ± 5 of 442 | 27% |
| 6 | `river-call-second-pair-last` | +429 (+173 to +685) | 584 | +494 (+192 to +797) | +297 (-213 to +807) | Yes | 46% ± 4 of 584 | 27% |
| 7 | `river-lead-flush-card-reg` | +249 (+44 to +455) | 465 | +443 (+185 to +701) | -124 (-473 to +224) | Yes | 54% ± 5 of 465 | 41%, 44% after rake |

Play 1 stays out until new hands decide. Play 7 only won at NL5-25 here, after +551 at NL50-100 in discovery, so treat it as a small-stakes play for now. "Folded or won" counts real bets by anyone, and real calls by regulars.

## Where each play is proven

Lines are flop, then turn, from your side (see [METHOD.md](METHOD.md#names-used-in-slices)). A line that is not listed is skipped because the result is uncertain or too few people really made the bet, not because it is proven to lose.

| # | Lines | Also skipped |
|---|---|---|
| 1 | xx-xx, hero-xx, villain-xx, xx-hero, hero-hero, villain-hero | limped pots, regulars who call more rivers than average, boards that show trips or two pair on their own |
| 2 | xx-xx, hero-xx, villain-xx | limped pots, boards that show trips or two pair on their own |
| 3 | xx-xx, hero-xx, villain-xx, xx-hero, xx-villain, villain-villain | boards that show trips or two pair on their own |
| 4 | xx-xx, hero-xx, villain-xx, xx-hero | boards that show trips or two pair on their own |
| 5 | xx-xx, villain-xx, xx-villain, villain-villain, hero-villain, hero-hero | boards with four to a flush or straight, boards that show trips or two pair on their own |
| 6 | hero-xx, xx-villain, villain-villain | the same as 5 |
| 7 | xx-villain, villain-villain | limped and 4-bet pots, boards that show trips or two pair on their own |

## Leading into the player who bet the turn

Only play 7 does this. With nothing, 41-120% pot, by river card. n is the number of real leads. These rows still include the lines and boards that play 7 skips, except trips or two pair on the board.

| River card | Against a regular | Against an unknown, fish or loose-passive player |
|---|---|---|
| Third card of a suit | +492 (+349 to +635), n 1,225 | +8 (-158 to +173), n 910 |
| Straight card | +87 (-101 to +276), n 773 | -4 (-217 to +210), n 513 |
| Pairs the board | +43 (-141 to +228), n 784 | +58 (-136 to +253), n 553 |
| Overcard | +10 (-285 to +304), n 419 | -145 (-468 to +179), n 294 |
| Blank | +31 (-124 to +187), n 1,196 | -61 (-283 to +160), n 778 |

Play 7 is a floor: every lead that isn't folded to counts as lost. It is measured against what every player who checks nothing wins there, not only regulars, because regulars alone are too few. With only regulars in your seat it is higher (+862, n 265). On flush rivers regulars folded 56.2% to these leads. With no card of the suit in your hand that becomes 56.0%, and 42% is needed.

## Bigger or smaller

A bigger bet is only used when it wins clearly more than a smaller one in the same spots: at least 5 bb back per 100 bb of extra chips bet, at the low end of the range.

| # | Up to 40% | 41-80% | 81-120% | 121-250% | n |
|---|---|---|---|---|---|
| 1 | +130 (+77 to +184) | +197 (+157 to +237) | +228 (+145 to +311) | **+424 (+323 to +525)** | 15,170 |
| 2 | **+172 (+142 to +201)** | +169 (+140 to +198) | +229 (+157 to +301) | +265 (+190 to +340) | 13,261 |
| 3 | +119 (+82 to +155) | **+188 (+155 to +221)** | +187 (+119 to +256) | +235 (+147 to +323) | 5,756 |
| 4 | **+100 (+81 to +119)** | +115 (+97 to +132) | +63 (+28 to +99) | +44 (-5 to +94) | 7,817 |

Play 2 used to be an overbet. It wins 95 bb/100 more than the small bet (+17 to +173), for 13.3 bb more risk each time. Its price is also the least certain: regulars held fewer strong hands than expected where players really overbet first to act. For small bets that check comes out right (97% ± 8).

## What real bets and calls did

| # | Result | Needed |
|---|---|---|
| 1 | Folded 80% ± 2, n 1,610 | 60% |
| 2 | Folded 52% ± 1, n 6,102 | 23% |
| 3 | Folded 62% ± 1, n 13,750 | 39% |
| 4 | Folded 39% ± 1, n 9,772 | 22% |
| 5 | Won 49% ± 3, n 985 | 27% |
| 6 | Won 50% ± 3, n 1,342 | 27% |
| 7 | Folded 57% ± 3, n 1,170 | 44% |

## By stake

| # | NL5 | NL10 | NL25 | NL50 | NL100 |
|---|---|---|---|---|---|
| 1 | +496 (+333 to +659) | +339 (-449 to +1127) | +507 (+288 to +727) | +501 (+341 to +661) | +330 (+180 to +481) |
| 2 | +213 (+133 to +293) | +146 (+84 to +208) | +147 (+73 to +221) | +143 (+84 to +201) | +183 (+138 to +227) |
| 3 | +189 (+142 to +237) | +181 (+128 to +235) | +110 (+56 to +164) | +153 (+92 to +214) | +119 (+78 to +159) |
| 4 | +232 (+179 to +285) | +114 (+80 to +148) | +114 (+58 to +170) | +96 (+30 to +162) | +61 (+35 to +87) |
| 5 | +374 (+82 to +666) | +458 (+104 to +812) | +954 (+380 to +1527) | +937 (+433 to +1441) | +611 (+269 to +953) |
| 6 | +541 (+208 to +874) | +526 (-63 to +1115) | +456 (+112 to +801) | +531 (+210 to +852) | +390 (+109 to +670) |
| 7 | +622 (+251 to +994) | +510 (+152 to +868) | +540 (-5 to +1084) | +477 (+131 to +823) | +587 (+376 to +797) |

## What loses

| Play | Result | n |
|---|---|---|
| Play 1's bet against an unknown player | -96 (-175 to -17) | 23,856 |
| The same bet, first | -124 (-205 to -44) | 21,317 |
| Bet 41-80% with no pair and the best card against an unknown player, last | -42 (-80 to -3) | 8,445 |
| Call second pair against a regular's 41-80% bet, after you check | -280 (-408 to -152) | 822 |
| The same, when the regular bets first | -287 (-443 to -131) | 1,033 |

Folding second pair or worse to a regular's overbet looks good at +834 (+324 to +1344), but 316 calls are too few.

## What is next

The same seven claims get one more test on new hands (`python -m mda confirm`). About 1.3 million new hands gives each play an 80% chance to pass, even if its true gain is 30% smaller than in discovery.
