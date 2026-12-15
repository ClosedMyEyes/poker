"""The shared rules (mda/rules.py) and the library code that must follow them."""
import numpy as np
import pandas as pd
import pytest

from mda import rake, rules


def test_rake_is_one_rule():
    from mda.library import value
    assert value.rake is not None and rules.rake is rake.rake
    # small pots: 5%; big pots: the cap; 30bb or more: plus the 1bb jackpot fee
    assert np.isclose(rules.rake(20, "NL100"), 1.0)
    assert np.isclose(rules.rake(200, "NL100"), 5.0 + 1.0)


def test_windows():
    assert list(rules.bet_size([33, 40, 50, 75, 100, 150, 200, 300])) == ["up to 40%", "up to 40%", "40-60%", "60-85%", "85-115%", "115-160%", "160-250%", "over 250%"]
    assert list(rules.raise_size([2, 3, 4, 6])) == rules.RAISE_NAMES
    assert rules.BASE in rules.BET_NAMES


def test_swings():
    # 10bb more in, 0.6bb more at the low end: 6 per 100, pays. 0.4bb: 4 per 100, does not.
    assert list(rules.pays_for_swings([0.6, 0.4, 0.1, -0.1], [10, 10, -5, -5])) == [True, False, True, False]


def test_halves():
    assert list(rules.half(["2025-01-01", "2025-01-02"])) == ["odd", "even"]


def test_library_uses_the_shared_rules():
    from mda.library import decisions, value
    assert tuple(decisions.WEAK) == rules.WEAK
    from mda.library import bluffs
    assert value.SIZES == (rules.BET_EDGES, rules.BET_NAMES) and bluffs.SIZES == (rules.BET_EDGES, rules.BET_NAMES)
    assert (bluffs.MIN_N, bluffs.MIN_STACK, bluffs.MIN_SEATS) == (rules.MIN_SHOW, rules.PRICE_STACK, rules.PRICE_SEATS)
    assert value.RAISES[1] == rules.RAISE_NAMES and value.SWING == rules.SWING and value.BASE == rules.BASE


def test_a_walk_adds_up_to_zero():
    seats = pd.DataFrame({"id_hand": [1, 1, 2, 2], "id_player": [7, 8, 7, 8], "amt_won": [-.05, .15, -.10, .095]})
    hands = pd.DataFrame({"id_hand": [1, 2], "amt_rake": [0., .005], "amt_jackpot_fee": [0., 0.], "cnt_players_f": [0, 2], "str_aggressors_p": ["", "7"]})
    won = rules.net_won(seats, hands)
    assert won.tolist() == pytest.approx([-.05, .05, -.10, .095])           # the walk is fixed, the raised hand is left alone
