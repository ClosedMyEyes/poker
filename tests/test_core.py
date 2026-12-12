import numpy as np
import pandas as pd
import pytest

from mda import db, registry
from mda.cards import classify, river_texture
from mda.modules import river
from mda.modules.river_blockers import fold_vs_air
from mda.stats import bh, look_alpha, summarise


def c(s):
    return ("23456789TJQKA".index(s[0]), "cdhs".index(s[1]))


def b(s):
    return [c(x) for x in s.split()]


@pytest.mark.parametrize("hole,board,want", [
    ("As Kd", "Ah 7c 2d 9s 3c", "top_pair"), ("7s 7d", "Ah 7c 2d 9s 3c", "set"),
    ("5s 6d", "Ah 7c 8d 9s 2c", "straight"), ("Ks Qs", "2s 7s 8d 3c 4h", "air_missed_draw"),
    ("Ks Qs", "2s 7s 8d 3s 4h", "flush"), ("Ks Qd", "7s 7d 2h 2c Ah", "air_nothing"),
    ("2s 3d", "Ah Kc 4d 5s 9c", "straight"),
])
def test_classify(hole, board, want):
    assert classify(*b(hole), b(board)) == want


def test_texture():
    assert river_texture(b("Ah 7c 2d 9s 9c")) == "board_pairing"
    assert river_texture(b("Ah 7h 2d 9s 3h")) == "flush_completing"


BOARD = dict(card_1=13, card_2=19, card_3=27, card_4=47, card_5=9)      # Ac 7d 2h 9s Tc
ACES, KINGS_UP, TRASH = (26, 25), (51, 38), (4, 16)                     # AdKd top pair, KsKh, 5c4d


def street(oop, ip):
    return {"oop": oop, "ip": ip}


def raw_hand(i, flop, turn, river_, bet=0.0, stack=5.0, oop=TRASH, ip=ACES, winner="ip", rake=0.0, aggressors="80"):
    """Two rows as the SQL returns them: big blind (position 8, acts first) against the button, 10bb pot at NL10."""
    oop_acts = river_["oop"]
    rows = []
    for who, cards, pos in (("oop", oop, 8), ("ip", ip, 0)):
        bets = river_[who].startswith("B")
        rows.append(dict(
            id_hand=i, id_player=2 * i + (who == "ip"), hero=False, amt_bb=0.1, position=pos, ip=who == "ip",
            r_open_opp=who == "oop" or oop_acts.startswith("X"), r_bet=bets, p_action="C", f_action=flop[who],
            t_action=turn[who], r_action=river_[who], f_bet_pct=0, t_bet_pct=0, r_bet_pct=100 * bet * bets,
            r_bet_amt=bet * bets, r_eff_stack=stack, pot_r=1.0, pf_aggressors=aggressors, cnt_players_f=2, cnt_players_t=2,
            showdown="F" not in river_["oop"] + river_["ip"], won=winner in (who, "tie"), amt_won=0.0,
            holecard_1=cards[0], holecard_2=cards[1], date_played=pd.Timestamp("2025-01-01"), rake=rake, hand_no=i, **BOARD))
    return rows


def players(n):
    return pd.DataFrame({"id_player": range(n), "amt_bb": 0.1, "hands": 100, "vpip_n": 25, "pfr_n": 20})


XX = street("X", "X")


def build(*hands):
    return river.build(pd.DataFrame(sum(hands, [])), players(50))


def test_line_is_named_from_heros_side():
    h = build(raw_hand(1, XX, XX, XX), raw_hand(2, street("XC", "B"), street("B", "C"), XX),
              raw_hand(3, street("XR", "BC"), XX, XX), raw_hand(4, street("XC", "C"), XX, XX))
    assert river.checked_to_ip(h)["line"].tolist() == ["xx-xx", "hero-villain", "raised-xx", "other-xx"]
    assert river.checked_to_ip(h)["pfr"].unique().tolist() == ["hero"]
    assert river.checked_to_ip(h)["matchup"].unique().tolist() == ["BTNvBB"]


def test_facing_bet_swaps_the_names():
    h = build(raw_hand(1, street("XC", "B"), XX, street("B", "C"), bet=0.5))
    v = river.facing_bet(h)
    assert v[["line", "pfr", "matchup", "villain_ip"]].iloc[0].tolist() == ["hero-xx", "hero", "BTNvBB", "OOP"]


def test_effective_size_and_fold_gain():
    bet = street("B", "C")
    h = build(raw_hand(1, XX, XX, bet, bet=3.0, stack=0.5, winner="oop", rake=0.1),      # a shove for 3x pot into half a pot
              raw_hand(2, XX, XX, bet, bet=0.5, winner="ip", rake=0.1),
              raw_hand(3, XX, XX, bet, bet=0.5, winner="tie", rake=0.1))
    assert list(h["size"]) == ["medium"] * 3 and h["bet_bb"].round(6).tolist() == [5, 5, 5]
    gain = river.PLAYS["fold_one_pair"].gains(river.facing_bet(h))["value"].round(6).tolist()
    # saves the 5bb call when beaten; gives up pot + bet - rake when ahead; half the raked pot when chopping
    assert gain == [5, -14, -4.5]


def test_bluff_gain_by_hand():
    hands = [raw_hand(i, XX, XX, street("XF" if i < 60 else "XC", "B"), bet=0.5, winner="ip" if i < 60 else "oop") for i in range(100)]
    hands += [raw_hand(100, XX, XX, XX, ip=TRASH, oop=KINGS_UP, winner="oop"), raw_hand(101, XX, XX, XX, ip=TRASH, oop=TRASH, winner="tie")]
    rows = river.PLAYS["bluff_ip_medium"].gains(river.PLAYS["bluff_ip_medium"].view(build(*hands)))
    # 60% folds at half pot: 0.6 x 10 - 0.4 x 5 = 4bb, minus what checking won (0 and half of 10bb)
    assert rows.loc[rows["is_occ"], "value"].round(6).tolist() == [4, -1]


def test_interval_covers_the_truth():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(400):
        pl = rng.integers(0, 80, 600)
        v = rng.normal(0, 5, 600) + rng.normal(0, 3, 80)[pl]     # gains correlated within a player
        s = summarise(pd.DataFrame({"id_player": pl, "value": v, "infl": v, "is_occ": True}), 10_000)
        hits += s["lo"] <= 0 <= s["hi"]
    assert 0.91 <= hits / 400 <= 0.98


def test_bluff_uncertainty_matches_resampling():
    """Covers spots priced from their own group of bets and spots that fall back to a wider group."""
    rng = np.random.default_rng(1)
    n = 4000
    v = pd.DataFrame({
        "id_player": rng.integers(0, 400, n), "bet": rng.random(n) < 0.5, "size": "medium", "hero_tier": "air",
        "pot_type": rng.choice(["SRP", "3BP"], n, p=[0.985, 0.015]), "line": "xx-xx", "texture": rng.choice(["blank", "overcard"], n),
        "pot_bb": 10.0, "bet_bb": 6.0, "rake_bb": 0.0, "response": np.where(rng.random(n) < 0.6, "F", "C"), "hero_won": rng.random(n) < 0.2})
    v["villain_won"] = ~v["hero_won"]
    s = summarise(river.bluff_instead_of_check_back(v), 100_000)
    by = [g for _, g in v.groupby("id_player")]
    boot = [river.bluff_instead_of_check_back(pd.concat([by[i] for i in rng.integers(0, len(by), len(by))]))["value"].sum()
            for _ in range(200)]
    assert s["se100"] == pytest.approx(np.std(boot) / 1000, rel=0.2)


def test_fold_rate_against_air_is_recovered():
    """Hero's value hands block villain's calls here, so folds to all bets overstate folds to a bluff."""
    rng = np.random.default_rng(2)
    n = 60_000
    hero = rng.choice(["air", "top_pair_overpair"], n, p=[0.6, 0.4])
    has_pair = rng.random(n) < np.where(hero == "air", 0.6, 0.3)
    bet = rng.random(n) < np.where(hero == "air", 0.3, 0.8)
    calls = rng.random(n) < np.where(has_pair, 0.7, 0.1)
    v = pd.DataFrame({"hero_tier": hero, "villain_class": np.where(has_pair, "top_pair", "air_nothing"), "bet": bet,
                      "size": np.where(bet, "medium", None), "response": np.where(calls, "C", "F")})
    v.loc[bet & ~calls, ["hero_tier", "villain_class"]] = None            # folded hands are never shown
    r = fold_vs_air(v)
    assert r["fold_vs_air"] == pytest.approx(1 - (0.6 * 0.7 + 0.4 * 0.1), abs=0.02)
    assert r["fold_all_bets"] > r["fold_vs_air"] + 0.05


def test_fdr_and_look_spending():
    assert bh([0.01, 0.02, 0.5]).round(3).tolist() == [0.03, 0.03, 0.5]
    assert sum(look_alpha(k) for k in range(1, 1000)) < 0.05


def test_holdout_is_locked():
    with pytest.raises(db.HoldoutLocked):
        db.load("holdout", "river")


def test_uncommitted_hypothesis_is_refused(monkeypatch):
    monkeypatch.setattr(registry, "_git", lambda *a: "")
    with pytest.raises(SystemExit, match="committed"):
        registry.frozen_commit("x")


def test_overlapping_hands_are_removed():
    h = pd.DataFrame({"hand_no": [1, 2, 3, 4], "stake": ["NL10", "NL10", "NL25", "NL25"]})
    p = pd.DataFrame({"amt_bb": [0.1, 0.25], "hands": [100, 100]})
    h, p, dup = registry.overlap_filter(h, p, pd.DataFrame({"hand_no": [2]}))
    assert dup == 1 and h["hand_no"].tolist() == [1, 3, 4] and p["hands"].tolist() == [50, 100]
