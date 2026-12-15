import numpy as np
import pandas as pd
import pytest

from mda import rake
from mda.library import bluffs, value


def test_rake_is_five_percent_up_to_the_stakes_cap_plus_the_jackpot_fee():
    assert rake.rake(10) == pytest.approx(.5)
    assert rake.rake(40, "NL100") == pytest.approx(2 + 1)                  # 5% and the 1bb jackpot fee from 30bb
    assert rake.rake(300, "NL100") == pytest.approx(5 + 1)                 # $5 cap at NL100
    assert rake.rake(300, "NL50") == pytest.approx(8 + 1)                  # $4 at NL50
    assert rake.rake(300, "NL5") == pytest.approx(10 + 1)                  # $0.50 at NL5
    assert rake.rake(300) == pytest.approx(10 + 1)                         # stake unknown: the highest cap
    assert rake.rake(300, "NL25", 4) == pytest.approx(6 + 1)               # four players dealt in: three quarters of the cap
    got = rake.rake(np.array([20., 200., 400.]), pd.Series(["NL100", "NL5", "NL50"]), pd.Series([6, 6, 3]))
    assert got.tolist() == pytest.approx([1., 11., 5.])


def test_big_pots_are_charged_the_cap_not_five_percent():
    d = pd.DataFrame({"pot_bb": [300.], "street_pot_bb": [200.], "call_bb": [100.], "action": "f", "stake": "NL100", "cnt_players": 6})
    assert bluffs.price(d)["win"].iloc[0] == pytest.approx(200 - 5 - 1)
    # a called 50bb bet into 100bb at NL100 adds no rake: the cap is already reached
    assert value.bet_gain(.6, 50., 100., "NL100", 6) == pytest.approx(.6 * 50 - .4 * 50)
    assert value.bet_gain(.6, 50., 100., "NL5", 6) == pytest.approx(.6 * 45 - .4 * 50)
