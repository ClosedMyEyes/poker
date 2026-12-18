# Shared rules

Every thread prices and judges plays the same way, so that a number from one spot can be put next to a number from another. The code
is `mda/rules.py` (and `mda/rake.py` for rake). New pricing code imports from there instead of writing its own. A claim frozen before
these rules (`hypotheses/*.toml`) keeps the windows it was frozen with, because changing them would make it a new claim.

## Money

- **Rake** is measured from the hands (`mda/rake.py`): 5% of the pot once there is a flop, capped per pot at 10bb at NL5 and NL10, 8bb
  at NL25 and NL50 and 5bb at NL100 with five or six players dealt in (three quarters of that with four, half with three). On top,
  GGPoker takes a 1bb jackpot fee from every pot of 30bb or more. Real pots use the rake PokerTracker recorded.
- **Whole-hand results** come from `rules.net_won()`, not PokerTracker's `amt_won` alone. In a walk at NL5 to NL50, PT4 gives the big
  blind his own blind back on top, so the hand adds up to +1bb instead of 0 (half of all walks, about 13% of hands at NL5-NL25). Left
  in, every player's win rate looks about 2bb per 100 hands better at NL5-NL25 and 0.8 at NL50. Flop, turn and river decisions never
  come from walks. Found by the skeptic thread, 2026-12-15.
- **bb/100 means per 100 times that exact spot comes up**, never per 100 hands dealt unless it says so. In words: "+361 bb/100, so
  3.61bb each time".
- **A gap from GTO is not money.** A play counts only once it is priced in bb against the best other option in the same spot (check,
  call, fold or another size), after rake.
- **Cautious prices.** A value bet that makes a better hand fold counts as winning nothing more than checking. A bluff is compared with
  giving up. Where a price leans on made-up hands, the play says so.

## Players

Types come from VPIP and PFR over every stake a player played in the search hands (`mda/players.py`):

| Type | Rule |
| --- | --- |
| under 300 hands | fewer than 300 hands |
| fish | VPIP 40% or more |
| nits | VPIP under 15% |
| regulars | PFR at least 60% of VPIP, and VPIP under 32% |
| loose-passive | everyone else |

"Weak players" are fish, loose-passive and under 300 hands together. There is **no balancing against anyone but regulars** (Mark,
2026-12-15): value and bluff sizes are each priced on their own and each takes its best size. Against regulars a play says when it
leaves a sizing tell they could use.

## Sizes

- Bets, in % of the pot before the bet: up to 40%, 40-60%, 60-85%, 85-115%, 115-160%, 160-250%, over 250%. 60-85% (3/4 pot) is the base
  other sizes are compared with. A coarser table may join neighbouring windows but never split one.
- Raises, in times the bet faced: under 2.6x, 2.6-3.6x, 3.6-5x, over 5x.
- 3-bets, in times the open: under 2.7x, 2.7-3.3x, 3.3-3.8x, 3.8-4.4x, 4.4-5.2x, over 5.2x.
- Against a GTO Wizard size after the flop: each pool bet goes with the nearest GTO size (`gto.size_class`: up to 41.5%, 41.5-62%, 62-95%,
  over 95%, the points between the solver's 33, 50, 75 and 125%). That is a matching rule, not a pricing window, so it may cut across
  the windows above.
- Against a GTO Wizard size before the flop see `gto.size_window()`: opens 0.25bb
  either way (the CO 2.3bb chart takes 2bb to 2.55bb), 3-bets 1bb either way from 10bb up and 0.5bb below,
  4-bets (18bb and up) 3bb either way.
- Sizes are compared in the same spots: same seat, pot type, line, board group, high card and stack to pot.

## Which hands

- Pricing: four or more players dealt in, 20bb or more behind. Comparisons with GTO Wizard (100bb solves): three or more dealt in, 40bb
  or more behind. Every play states its filters. The flop and turn threads used 40bb or more for their GTO work, and that stays.
- "Pair" means a pair made with your own cards. Q9 on KQ552 is one pair.

## How sure

- 95% ranges, with all of one player's decisions kept together. Scans over many cells use Benjamini-Hochberg at q < 0.05.
- Every play must point the same way in both halves of the hands: odd and even days of the month.
- **Swings:** a bigger bet, raise or call than the base must win at least 5bb back for every 100bb of extra chips it puts in, at the low
  end of its range (Mark, 2026-12-13: a 200bb check-raise that makes 1bb more is not worth it).
- Rows with fewer than 200 decisions are not shown. A "skip when" split needs 300. Too few hands means wait, never drop.
- "Skip when" is always exact: by board, stack, player type, stake or line, and only where the play does clearly worse there.

## Proof

1. Search only the search database. Never search the holdout.
2. Write the claim down and freeze it (`hypotheses/*.toml`) before it touches the holdout.
3. Test each frozen claim once. A change of wording is a new claim.
4. Holdout hands already used by another test carry an asterisk until fresh hands confirm the claim.
5. New hands are split by whole days: odd days to the search database, even days to the holdout.
6. Mark reviews every play before it is final.
