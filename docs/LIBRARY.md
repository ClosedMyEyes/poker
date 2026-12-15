# The library: pool against GTO, spot by spot

One store that answers two questions for any spot: how does the pool differ from GTO here, and do we have enough hands to say so?

```
python -m mda.library update            # fetch new search hands, rank every spot, judge every cell again, list verdicts that changed
python -m mda.library flags             # only the lines worth reading
python -m mda.library look "T65 two-tone" --who fish
python -m mda.library bluffs --street turn  # where a bet or raise with nothing pays by itself, and where no size does
python -m mda.library value --build         # how big to bet and raise a strong hand, by player type
python -m mda.library spots --top 50    # the spots that hold the most money, and which have GTO numbers
python -m mda.library audit             # tests of the method itself
```

It reads the search database only, never the holdout. Everything it writes is in `data/library/`, which stays on this PC. A gap in
the library is a place to look, not a play: it says the pool is not at GTO, not that a certain answer makes money. A play still has
to be priced and then pass the holdout test in [METHOD.md](METHOD.md).

## Layers

| Layer | File | What it is |
|---|---|---|
| 1 | `copy.py` | A full local copy of the search hands. A second pull only fetches what is newer |
| 2 | `decisions.py`, `preflop.py` | One row per decision, named by pot family, earlier streets and what happened on this street. Nothing is averaged here |
| 3 | `rank.py` | Every decision point, ranked by how often it happens times the pot |
| 4 | `gto.py` | The GTO answer for each of the 1,755 flops, from `data/gtow/gto.db` |
| 5 | `scan.py` | The fixed scan, one of three verdicts per cell, and the short list |
| 6 | `store.py` | `library.db`: full detail per flop, every cell, every verdict and its history |

`bluffs.py` needs no GTO numbers. For every kind of heads-up spot after the flop it compares how often the pool folds to a bet or raise
with how often it has to for a bet with nothing to break even, after rake. It is measured against giving up: exact on the river, a floor
for the hand but not proof of a better play on the flop and turn, where a check can still win.

`value.py` also needs no GTO numbers. On the river the player who calls a bet is always shown, so for each group of hands the bettor
could hold (top 3% of hands on that board, 3-7%, 7-15%, 15-30%, and classes from top pair to full house) it counts how often they beat
the caller's hand, and prices every bet against checking: a fold counts as nothing, a raise as folding or calling, whichever the group does
better. Each size is compared with 3/4 pot in the same spots. A size is better only when it wins in both halves of the hands (odd and even
days) and, when bigger, wins at least 5 bb back per 100 bb of extra bet at the low end of its range. River raises are priced the same way against just calling. Flop
and turn raises and 3-bets are counted, not priced: how often the player folds to each size and how much he puts in. The hand groups take
a few minutes and are kept in data/library/value/ until the decisions change.

`chain.py` prices the same bets with nothing on the flop and turn against checking instead of giving up. Checking keeps the next street:
the hand can still bet with nothing there, so every street is worth the best of betting (and bluffing again when called and checked to)
and checking, worked back from the river. A hand with nothing never wins at showdown here. Table `bluffs_vs_check`.

`plays.py` is the playbook (`python -m mda.library plays`, and the first section of the page): plays frozen and passed on hands nobody
searched, bets with nothing that pay against the best other option in both halves, value sizes that beat 3/4 pot, and findings that
are not priced yet (data/library/gaps.toml, private). All prices follow docs/RULES.md.

`habits.py` adds player statistics (W$SD and others) as an extra way to split any decision.

## Verdicts

A cell is a group of flops x player type x bet size x stake x site. Flop groups go from all flops down to one exact flop, so a narrow
cell is always judged itself and never inherits the verdict of a broad one.

| Verdict | When |
|---|---|
| GAP | The difference is at least 5 points (less for actions GTO takes rarely) and at most 5% of the gaps at that level are expected to be luck |
| no gap | The whole 95% range is within those points. Shown with the hands it rests on |
| not enough hands | Anything else, with the number of hands that would settle it |

There is no verdict for a whole spot. Every run judges every cell again, and `history` keeps the date and the sample of each change.

Ranges count players, not hands: many hands of one player are worth less than the same number from many players. Flops whose GTO
answer was estimated carry the error of that estimate, measured by leaving out flops that were read.

## The short list

Thousands of gaps say the same thing. The short list starts with each player type over all flops, takes that out of the data, and
then looks for what is left: kinds of flop first, then texture families, then everything else. A line is only added when it says
something the lines before it do not. `reads_as` says how a line relates to the headline above it: stronger, smaller, not here or
other way.

## Adding to it

- **A spot**: put the GTO report in `gto.db` under the naming rule in `gto.py` (`srp_btn_bb_flop_x_b33`). It is judged at the next update.
  Turn and river reports are skipped for now, because their answers also depend on the later cards.
- **A preflop spot**: one chart in table `hands`, named `pre_<spot>_<raise size>`.
- **A site**: hands get a site tag on import. With two or more sites every cell is also judged per site.
- **A filter**: one line in `STATS` in `habits.py`. The hand itself is always left out of the statistic, and small samples are pulled
  to the average.

## What the checks gave (14 December 2026, 2.9 million search hands)

| Check | Result |
|---|---|
| Recount of one spot with separate code, straight from the PokerTracker rows | The same hands, answers and bet sizes on all but 6 of 65,880 |
| Made-up players who play exactly GTO, 4 rounds on each of 3 flop spots | 0 or 1 line on the short list per round, against 66 on the real hands. All gaps together: none in ten rounds, 2 and 5 in the other two |
| Leaks put in on purpose, 4 rounds | All three leaks on a group of flops flagged in 4 of 4 rounds, and on the short list in 4, 4 and 3 |
| A 20 to 25 point leak put in on one exact flop | Never flagged: with 26 to 53 hands it comes back as "not enough hands", never as "no gap" |
| Short list made from the older half of the hands | 51 of 51 gaps point the same way in the newer half. They are 90% as big after a check to the button, 79% before the flop, and 56 to 57% in the two spots facing a bet or raise |
| Half the hands, then all of them (big blind facing a bet) | 2,232 open verdicts were settled, 244 went back to open, 2 changed sides |

So: trust the direction of a line, and expect the size to shrink, most where the sample is small.

The recount found a mistake in the first version. PokerTracker's effective stack columns are sometimes the bigger of the two stacks, so about
5% of the hands had less than 40bb behind. Stacks are now worked out from what each player brought and put in before the flop.
