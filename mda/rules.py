"""The rules every thread shares, in one place, so that numbers from different spots can be compared. docs/RULES.md says the same in words.

Pricing code imports from here (and rake from mda/rake.py) instead of writing its own. tests/test_rules.py checks that the library does.
A claim that was frozen before this file existed (hypotheses/*.toml) keeps the windows it was frozen with: changing them would make it a
new claim.
"""
import numpy as np
import pandas as pd

from .players import MIN_HANDS, POOLS, pools                               # noqa: F401  (player types: one definition)
from .rake import jackpot, rake                                             # noqa: F401  (rake: one definition)

# Player types, from VPIP and PFR over every stake a player played in the search hands (mda/players.py):
#   under 300 hands      fewer than 300 hands: "unknown"
#   fish                 VPIP 40% or more
#   nits                 VPIP under 15%
#   regulars             PFR at least 60% of VPIP, VPIP under 32%
#   loose-passive        everyone else
TYPE_NAMES = {"fish": "fish", "loose_passive": "loose-passive", "unknown": "under 300 hands", "reg": "regulars", "nit": "nits"}
WEAK = ("fish", "loose_passive", "unknown")                                # "weak players"

# Bet sizes, % of the pot before the bet. Coarser tables may join neighbouring windows, never split one.
BET_EDGES = [0, 40, 60, 85, 115, 160, 250, np.inf]
BET_NAMES = ["up to 40%", "40-60%", "60-85%", "85-115%", "115-160%", "160-250%", "over 250%"]
BASE = "60-85%"                                                            # the size other sizes are compared with
# Raises, the total the raiser goes to in times the bet he faces.
RAISE_EDGES = [1, 2.6, 3.6, 5, np.inf]
RAISE_NAMES = ["under 2.6x", "2.6-3.6x", "3.6-5x", "over 5x"]
# 3-bets, the total in times the open.
THREEBET_EDGES = [0, 2.7, 3.3, 3.8, 4.4, 5.2, np.inf]
THREEBET_NAMES = ["under 2.7x", "2.7-3.3x", "3.3-3.8x", "3.8-4.4x", "4.4-5.2x", "over 5.2x"]
# Against a GTO size: postflop the nearest solver size (mda/library/gto.py size_class), preflop gto.size_window().

# Which spots count. Pricing: 4 or more players dealt in, 20bb or more behind. Comparisons with GTO Wizard (100bb solves): 3 or more
# dealt in, 40bb or more behind. Every play says which it uses.
PRICE_SEATS, PRICE_STACK = 4, 20
GTO_SEATS, GTO_STACK = 3, 40

# Swings: a bigger bet, raise or call than the base must win back at least this many bb for every 100bb of extra chips it puts in, at the
# low end of its 95% range (Mark, 2026-12-13: a 200bb check-raise that makes 1bb more is not worth it).
SWING = 5

# Ranges and samples. 95% ranges, with every decision of one player kept together. Scans of many cells use Benjamini-Hochberg at q < 0.05.
# "Both halves": odd and even days of the month. A play must point the same way in both. Rows with fewer than MIN_SHOW decisions are not
# shown; a "skip when" split needs MIN_SKIP. Too few hands means wait, never drop (Mark, 2026-12-13).
Z, Q = 1.96, 0.05
MIN_SHOW, MIN_SKIP = 200, 300


def bet_size(pct):
    """Window of a bet given as % of the pot."""
    return pd.cut(pd.Series(np.asarray(pct, float)), BET_EDGES, labels=BET_NAMES).astype(str).to_numpy()


def raise_size(times):
    return pd.cut(pd.Series(np.asarray(times, float)), RAISE_EDGES, labels=RAISE_NAMES).astype(str).to_numpy()


def threebet_size(times):
    return pd.cut(pd.Series(np.asarray(times, float)), THREEBET_EDGES, labels=THREEBET_NAMES).astype(str).to_numpy()


def half(dates):
    """'odd' or 'even' day of the month: the two halves every play is checked in."""
    return np.where(pd.to_datetime(pd.Series(dates)).dt.day.to_numpy() % 2 == 1, "odd", "even")


def pays_for_swings(low_bb, extra_bb):
    """True when an option that puts in extra_bb more than the base wins enough at the low end of its range (low_bb, in bb each time).
    An option that puts in no more than the base only has to be ahead at the low end."""
    low, extra = np.asarray(low_bb, float), np.asarray(extra_bb, float)
    return np.where(extra > 0, 100 * low / np.where(extra > 0, extra, 1) >= SWING, low > 0)


def net_won(seats, hands):
    """Each player's result for the whole hand (PT4 amt_won is net), with the walk quirk fixed. In a walk (nobody raised, no flop) at
    NL5-NL50, PT4 gives the big blind his own blind back on top: the hand then adds up to +1bb instead of 0. That gap is taken off the
    player who won most. Flop, turn and river decisions never come from walks, so only whole-hand and preflop results need this.
    seats: id_hand, id_player, amt_won. hands: id_hand, amt_rake, amt_jackpot_fee, cnt_players_f, str_aggressors_p."""
    gap = (seats.groupby("id_hand")["amt_won"].sum().rename("gap").to_frame().join(hands.set_index("id_hand")))
    walk = (gap["cnt_players_f"] == 0) & (gap["str_aggressors_p"].astype(str).str.len() <= 1)
    gap = (gap["gap"] + gap["amt_rake"] + gap["amt_jackpot_fee"]).where(walk, 0.)
    won = seats["amt_won"].astype(float).copy()
    top = seats.groupby("id_hand")["amt_won"].idxmax()                          # one row per hand: the player who won most
    won.loc[top.to_numpy()] -= gap.reindex(top.index).fillna(0.).to_numpy()
    return won
