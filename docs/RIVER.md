# River findings

**Status: waiting for Mark's review. Nothing here is frozen or confirmed.** The seven claims of the first version are withdrawn. The method was too generous then (see [METHOD.md](METHOD.md)).

Discovery database: 2,883,185 hands, NL5 to NL100, heads-up rivers. Every gain is in bb per 100 times the exact spot comes up, for a typical regular in your seat, with a 95% range. "Last" means villain checked to you, "first" means you act first.

## Plays

| # | Play | Gain | Nothing skipped | n | Once in |
|---|---|---|---|---|---|
| 1 | Bet 121-250% pot with no pair or a pair below second pair, against a regular, last | +409 (+313 to +505) | +317 (+241 to +392) | 15,984 | 606 hands |
| 2 | The same, first | +283 (+208 to +357) | +252 (+160 to +345) | 13,790 | 479 hands |
| 3 | Bet 41-80% pot with no pair and no best card, against an unknown, fish or loose-passive player, last | +147 (+125 to +170) | +114 (+88 to +141) | 8,779 | 1,104 hands |
| 4 | The same, first | +111 (+93 to +129) | +102 (+79 to +125) | 9,686 | 681 hands |
| 5 | Call a 41-80% bet with second pair against an unknown player or a fish, after you check | +604 (+453 to +754) | +502 (+381 to +623) | 1,394 | 12,811 hands |
| 6 | The same, when they bet first | +489 (+345 to +633) | +392 (+279 to +504) | 2,002 | 8,961 hands |

The skipped spots were picked on the same hands, so the first column is a little too high.

Play 2 is the least certain. Regulars held fewer strong hands than expected where players really overbet, so those may have been easier spots. If that goes for every calling hand, it is worth about +110. The estimate from money won alone, without cards, is +0.29 pots per overbet (+0.11 to +0.48).

Plays 5 and 6 may be 35 to 45 too high: calls with second pair came out that much too high on made-up players with a known answer.

- **Plays 1 and 2 skip** boards that show trips or two pair on their own, a villain who bet the turn, any raise on the flop or turn, limped pots, and regulars who call more rivers than average.
- **Plays 3 and 4 skip** boards that show trips or two pair on their own, any raise on the flop or turn, and spots where you bet the turn after someone bet the flop.
- **Plays 5 and 6 skip** boards with four to a flush or straight, and boards that show trips or two pair on their own.

## What real bets and calls did

| # | Result | Needed |
|---|---|---|
| 1 | Folded 80% ± 2, n 1,610 | 60% |
| 2 | Folded 79% ± 2, n 2,474 | 60% |
| 3 | Folded 62% ± 1, n 14,044 | 39% |
| 4 | Folded 56% ± 1, n 18,410 | 39% |
| 5 | Won 48%, n 1,394 | 27% |
| 6 | Won 49%, n 2,002 | 27% |

## By stake

| # | NL5 | NL10 | NL25 | NL50 | NL100 |
|---|---|---|---|---|---|
| 1 | +496 (+333 to +659) | +339 (-449 to +1127) | +507 (+288 to +727) | +501 (+341 to +661) | +330 (+180 to +481) |
| 2 | +222 (-254 to +698) | +215 (+2 to +429) | +388 (+115 to +661) | +134 (-49 to +316) | +366 (+264 to +468) |
| 3 | +186 (+138 to +234) | +177 (+123 to +231) | +104 (+50 to +159) | +154 (+93 to +215) | +123 (+83 to +164) |
| 4 | +147 (+104 to +191) | +114 (+61 to +166) | +49 (+3 to +95) | +129 (+91 to +166) | +108 (+74 to +141) |
| 5 | +309 (-35 to +652) | +357 (+57 to +657) | +859 (+378 to +1341) | +856 (+485 to +1227) | +622 (+345 to +900) |
| 6 | +436 (+110 to +762) | +593 (+121 to +1065) | +515 (+184 to +846) | +573 (+261 to +885) | +403 (+141 to +666) |

## What loses

| Play | Result | n |
|---|---|---|
| Play 1's bet against an unknown player | -96 (-175 to -17) | 23,856 |
| Play 2's bet against an unknown player | -124 (-205 to -44) | 21,317 |
| Bet 41-80% with no pair and the best card against an unknown player, last | -42 (-80 to -3) | 8,445 |
| Call second pair against a regular's 41-80% bet, after you check | -280 (-408 to -152) | 822 |
| The same, when the regular bets first | -287 (-443 to -131) | 1,033 |

Folding second pair or worse to a regular's overbet looks good at +834 (+324 to +1344), but 316 calls are too few.

## What is next

The river hands in the holdout database were opened by the first seven claims. After the review these plays need about 1 million new hands for a fair test.
