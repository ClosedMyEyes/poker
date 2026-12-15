"""The library on made-up data: no hands and no GTO numbers are needed."""
import numpy as np
import pandas as pd
import pytest

from mda.library import bluffs, decisions, flops, gto, habits, scan, store


def test_flops_cover_every_flop_once():
    t = flops.table()
    assert len(t) == 1755 and t["combos"].sum() == 22100
    assert flops.name([(8, 2), (4, 2), (3, 0)]) == "T65 aab"
    row = t.set_index("flop").loc["T65 aab"]
    assert row["ranks"] == "T65 two-tone" and row["suits"] == "two-tone" and row["board"] == "jack high or lower"


def test_spot_names():
    p = gto.parse("srp_btn_bb_flop_x_b33_c_turn_x_b75")
    assert (p["family"], p["street"], p["line"], p["path"]) == ("srp_btn_bb", "turn", "xbc", "xb")
    assert p["bets"] == {"flop": 33.0, "turn": 75.0}
    assert gto.parse("pre_btn_2.5_sb_fold_bb") is None


def test_replay_takes_turns():
    steps, path = decisions.replay("XRC", "BR")                   # check, bet, raise, raise again, call
    assert path == "xbrrc"
    assert [(w, before, a) for w, before, a, _ in steps] == [(0, "", "x"), (1, "x", "b"), (0, "xb", "r"), (1, "xbr", "r"), (0, "xbrr", "c")]


def test_rare_actions_have_a_smaller_tolerance():
    assert scan.tolerance([50, 12, 4]).tolist() == [5, 3, 2]


def spot(rng, n=24000, leak=None):
    """Players who fold 40%, plus a leak on some hands."""
    t = flops.table()
    ids = rng.choice(1755, n, p=t["combos"] / t["combos"].sum())
    actor = rng.integers(0, 600, n)
    d = pd.DataFrame({"flop_id": ids, "actor": actor, "actor_type": np.where(actor % 3 == 0, "fish", "reg"), "size": "one size", "stake": "NL50",
                      "site": "here", "read": 1, "g_fold": 40.0, "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), "D")})
    p = np.full(n, 40.0)
    if leak is not None:
        p += np.where(leak(d, t.set_index("flop_id").loc[ids].reset_index(drop=True)), 25, 0)
    return d.assign(y_fold=100.0 * (rng.random(n) * 100 < p))


ERR = {"fold": (np.zeros(1755), 0.0)}


def test_nothing_is_flagged_when_there_is_nothing():
    d = spot(np.random.default_rng(3))
    t = scan.run(d, ["fold"], ERR, ("all", "board", "high", "kind"))
    assert (t["verdict"] == "GAP").sum() <= 1
    assert (t["verdict"] == "no gap").any() and (t["verdict"] == "not enough hands").any()


def test_a_leak_in_one_corner_is_found_and_not_averaged_away():
    d = spot(np.random.default_rng(4), leak=lambda d, t: (d["actor_type"] == "fish") & (t["high"] == "T high"))
    t = scan.run(d, ["fold"], ERR)
    f = scan.findings(d, t, ["fold"])
    x = scan.prepare(d)
    real = ((x["actor_type"] == "fish") & (x["L_high"] == "T high")).to_numpy()
    top = scan.in_cell(x, f.sort_values("step").iloc[0])
    assert (top & real).sum() >= .9 * top.sum() and (top & real).sum() >= .9 * real.sum()
    assert t[(t["who"] == "regulars") & (t["level"] == "all")]["verdict"].eq("no gap").all()


def test_words_on_the_short_list():
    f = pd.DataFrame([dict(who=w, level=l, group="", size=scan.ALL_SIZES, stake=scan.ALL_STAKES, site=scan.ALL_SITES, action="fold", gap=g, beyond=b, verdict=v)
                      for w, l, g, b, v in [("regulars", "all", 8, 8, "GAP"), ("regulars", "board", 14, 6, "GAP"), ("regulars", "high", 5.5, -7, "GAP"),
                                            ("regulars", "kind", 1, -7, "no gap"), ("regulars", "kind", -9, -17, "GAP"), ("fish", "kind", 9, 9, "GAP")]])
    assert store.reads_as(f).tolist() == ["headline", "stronger", "smaller", "not here", "other way", "on its own"]


def test_the_price_of_a_bet_with_nothing():
    # 10bb pot: a bet of 5, then a raise to 15 over a bet of 5, then a bet of 20 into 40, where the jackpot fee comes off as well
    d = pd.DataFrame({"pot_bb": [15., 30., 60.], "street_pot_bb": [10., 10., 40.], "call_bb": [5., 10., 20.], "action": "f"})
    p = bluffs.price(d)
    assert p["risk"].tolist() == [5, 15, 20]
    assert p["bb"].tolist() == pytest.approx([10 * .95, 15 - .05 * 20, 40 * .95 - 1])
    assert bluffs.price(d.assign(action="c"))["bb"].tolist() == [-5, -15, -20]


def test_small_samples_are_pulled_to_the_average():
    rng = np.random.default_rng(5)
    n = np.full(3000, 200)
    t = pd.DataFrame({"n": n, "hits": rng.binomial(n, np.clip(rng.normal(.5, .05, 3000), 0, 1))})
    mean, weight = habits.prior(t)
    assert mean == pytest.approx(.5, abs=.01) and weight == pytest.approx(.25 / .05 ** 2 - 1, rel=.2)


def test_the_price_of_a_value_bet():
    from mda.library import value
    assert value.rake(10) == .5 and value.rake(30) == 2.5
    # a 10 bb bet into 20 bb, called: always ahead wins the bet less the extra rake, always behind loses it
    assert value.bet_gain(1., 10., 20.) == 10 - (value.rake(40) - value.rake(20))
    assert value.bet_gain(0., 10., 20.) == -10
    # raised by 20 more: folding loses the bet and, when ahead, the pot we would have won by checking
    assert value.raised_gain(1., 10., 20., 20., False) == -10 - (20 - value.rake(20))
    assert value.raised_gain(0., 10., 20., 20., True) == -30


def test_a_bet_with_nothing_is_priced_against_checking_and_bluffing_later():
    from mda.library import chain
    key = {"pot": "srp", "you": "raised", "seat": "last", "against": "regulars"}

    def rows(n, **cols):
        return pd.DataFrame({**key, "actor": np.arange(n) % 50, **cols})
    # river after the turn was checked through: he checks 60%, a bet with nothing wins 0.4 of the pot on average
    river_bets = rows(400, line="xx/xx", size="60-85%", q=.4, z=.75, called=0.)
    river_checks = rows(500, line="xx/xx", path="", check=np.r_[np.ones(300), np.zeros(200)])
    later, _ = chain.street_value("river", river_bets, river_checks, None)
    assert later.loc[0, "v"] == pytest.approx(.6 * .4)
    # turn bet: wins 0.2 of the pot now, he calls half the time, the river after a called bet is worth nothing here
    turn_bets = rows(400, line="xx", size="60-85%", q=.2, z=.75, called=np.r_[np.ones(200), np.zeros(200)])
    turn_checks = rows(500, line="xx", path="", check=1.)
    _, b = chain.street_value("turn", turn_bets, turn_checks, later)
    assert b["check_value"].iloc[0] == pytest.approx(.24)                 # checking keeps the river bluff
    assert b["gain"].mean() == pytest.approx(.2 - .24)                     # so a bet that only makes 0.2 now loses against checking


def test_what_counts_as_holding_nothing():
    from mda.library.plays import holds_nothing
    c = lambda s: ("23456789TJQKA".index(s[0]), "cdhs".index(s[1]))
    hand = lambda a, b, board: holds_nothing(c(a), c(b), [c(x) for x in board.split()])
    assert hand("7c", "6d", "Kh Js 2c")                     # no pair, no draw, not the best high card
    assert not hand("Ac", "6d", "Kh Js 2c")                 # ace high
    assert not hand("Kc", "6d", "Kh Js 2c")                 # a pair
    assert not hand("Qc", "Td", "Kh Js 2c")                 # open-ended straight draw
    assert not hand("7h", "6h", "Kh Jh 2c")                 # flush draw
    assert hand("7c", "6d", "Kh Js 2c 9s")                  # turn: still nothing
    assert hand("7c", "6d", "Kh Js 2c 9s 3h")               # river: nothing
