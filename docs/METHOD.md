# Method

**Gain.** Each play changes one action, such as folding where the pool called. The gain is the difference in bb against what the average player in the pool did, summed over every occurrence, divided by all hands dealt at those stakes, times 100. It is your gain only as far as you currently play that spot like the pool does. Rake is taken from the hand itself.

**Observed or modelled.** When a river bet is called both hands are seen, so what a fold would have saved is observed. Bluffing plays are modelled: they apply the fold rate the pool showed in the same pot type, line and river card to hands that were checked back, and count every bluff that is not folded to as losing the whole bet.

**Checking the fold-rate assumption.** Villains might fold less to extra bluffs than to the bets the pool already makes, which include many value hands. `python -m mda.modules.river_blockers` re-estimates the fold rate for exactly the hands that were checked back, using the cards villains turned over.

**Uncertainty.** Ranges are 95% and clustered on the player being exploited, because hands from one regular are not independent. `top_player_share` is how much of the uncertainty comes from a single player.

**Many slices.** A scan tries every combination of up to two dimensions and reports how many it tried. `q` is the Benjamini-Hochberg false discovery rate over that scan. `stable` counts the cuts with the same sign: older and newer hands, two halves of the players, and each stake tier. These are screens, not proof.

**Holdout rules.**
1. A claim is committed before it is tested. Edited files are refused, so a changed idea needs a new id.
2. Hands that also exist in discovery are removed by hand number.
3. `confirm` first counts hands only. If the test has under 80% power, planning on 70% of the discovery effect, it stops without looking.
4. The holdout grows, so retests are allowed but get stricter: look k uses alpha 0.05 / (k(k+1)).
5. Every test is logged, pass or fail. The playbook also needs a 10% false discovery rate over all claims tested.

The lock prevents accidents. It cannot stop someone from opening the holdout files directly, so don't.

**Not covered.** Opponents adapting, differences between you and the pool, and gains from overlapping plays, which do not add up. Regulars who appear in both databases count in both, so a confirmed claim is proven for this pool and not for a different site.

## Names used in slices

- **Hero** is you in the spot. **Villain** is the player being exploited.
- **Line** is flop, then turn: `xx` checked through, `hero` hero bet and villain called, `villain` the reverse, `raised` any raise, `other` a third player bet. `hero-xx` means hero bet the flop and the turn was checked through.
- **pfr** is who raised last before the flop. **matchup** is hero's position, then villain's: `BTNvBB`.
- **Size** is the bet against the pot, counting only chips the other player could match: `small` up to 40%, `medium` 41-80%, `large` 81-120%, `overbet` above.
- **depth** is the stack behind divided by the pot at the start of the river (`spr`).
- **Pools.** `unknown` is under 300 hands. Others use VPIP and PFR over all stakes: `fish` VPIP 40+, `nit` VPIP under 15, `reg` VPIP under 32 with PFR/VPIP of 0.6+, the rest `loose_passive`.
