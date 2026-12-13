import numpy as np
import pandas as pd
import pytest

from mda import audit, db, matching, registry
from mda.cards import board_numbers, classify, river_texture
from mda.explore import evaluate, scan
from mda.matching import price
from mda.modules import river
from mda.modules.river_checks import bettors
from mda.players import player_hands
from mda.stats import bh, look_alpha, one_sided, summarise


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


def test_board_numbers():
    ids = lambda t: [1 + r + 13 * s for r, s in b(t)]
    x = board_numbers([ids("Ah 7h 2d 9h 7c"), ids("5s 6d 7c 8h Ks")])
    assert x["b_suit_river"].tolist() == [3, 2] and x["b_suit_flop"].tolist() == [2, 1]
    assert x["b_paired_river"].tolist() == [1, 0] and x["b_straight_turn"].tolist() == [2, 4]
    assert x["b_river_over"].tolist() == [0, 1] and x["b_rank1"].tolist() == [12, 11]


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
    gain = river.PLAYS["fold_one_pair"].score(h)["value"].round(6).tolist()
    # saves the 5bb call when beaten; gives up pot + bet - rake when ahead; half the raked pot when chopping
    assert gain == [5, -14, -4.5]


def test_bluff_gain_by_hand(monkeypatch):
    monkeypatch.setattr(river, "OWN_CARDS", 0.0)
    hands = [raw_hand(i, XX, XX, street("XF" if i % 5 < 3 else "XC", "B"), bet=0.5, winner="ip" if i % 5 < 3 else "oop") for i in range(500)]
    hands += [raw_hand(500, XX, XX, XX, ip=TRASH, oop=KINGS_UP, winner="oop"), raw_hand(501, XX, XX, XX, ip=TRASH, oop=TRASH, winner="tie"),
              raw_hand(502, XX, XX, XX, ip=TRASH, oop=KINGS_UP, winner="oop", stack=0.3)]      # no room for a 41% bet
    rows = river.PLAYS["bluff_ip_medium"].score(build(*hands))
    # 60% folds at half pot: 0.6 x 10 - 0.4 x 5 = 4bb, minus what checking won (0 and half of 10bb)
    assert rows.loc[rows["is_occ"], "value"].round(1).tolist() == [4, -1]
    # one point fewer folds costs 1% of pot + bet
    assert rows.loc[rows["is_occ"], "per_point"].round(6).tolist() == [0.15, 0.15]


def spots(n=20_000, seed=0):
    """Bets are made in small pots, where villains fold more. Checked spots are mostly big pots."""
    rng = np.random.default_rng(seed)
    v = pd.DataFrame({"villain": rng.integers(0, 2000, n), "hero": rng.integers(0, 2000, n), "pot": rng.choice([5.0, 10, 20, 40], n),
                      "line": rng.choice(["a", "b"], n)})
    fold = 0.8 - 0.01 * v["pot"] + 0.1 * (v["line"] == "a")
    bet = rng.random(n) < np.where(v["pot"] < 15, 0.7, 0.35)
    won = np.where(rng.random(n) < fold, 1.0, -0.6)
    truth = (v["pot"] * (fold - 0.6 * (1 - fold)))[~bet]
    return v, bet, won, truth


def test_untaken_bets_are_priced_from_matching_spots():
    """The plain average of the bets is far too high here. Matching brings it back, in total and by slice."""
    v, bet, won, truth = spots()
    value = price(v, ["pot", "line"], bet, won, v["pot"], np.zeros(len(v)))
    plain = won[bet].mean() * v["pot"][~bet].mean()
    assert plain > 1.1 * truth.mean()
    s = summarise(v.assign(value=value, is_occ=~bet), 100_000)
    assert s["gain_per_occ_bb"] == pytest.approx(truth.mean(), abs=2.5 * s["se_occ"]) and s["se_occ"] < 0.05 * truth.mean()
    a = v["line"] == "a"
    s = summarise(v.assign(value=value, is_occ=~bet)[a], 100_000)
    assert s["gain_per_occ_bb"] == pytest.approx(truth[a[~bet]].mean(), abs=2.5 * s["se_occ"])


def test_matched_range_is_honest(monkeypatch):
    monkeypatch.setitem(matching.SETTINGS, "max_iter", 40)
    hits = 0
    for seed in range(40):
        v, bet, won, truth = spots(4000, seed)
        s = summarise(v.assign(value=price(v, ["pot", "line"], bet, won, v["pot"], np.zeros(len(v))), is_occ=~bet), 100_000)
        hits += abs(s["gain_per_occ_bb"] - truth.mean()) < 1.96 * s["se_occ"]
    assert hits >= 34


@pytest.mark.parametrize("villains,heroes", [(80, 5000), (5000, 80), (80, 80)])
def test_interval_covers_the_truth(villains, heroes):
    """Results that move together within a villain, within a hero, or both."""
    rng, hits = np.random.default_rng(0), 0
    for _ in range(400):
        a, b = rng.integers(0, villains, 600), rng.integers(0, heroes, 600)
        v = rng.normal(0, 5, 600) + rng.normal(0, 3, villains)[a] * (villains < 1000) + rng.normal(0, 3, heroes)[b] * (heroes < 1000)
        s = summarise(pd.DataFrame({"villain": a, "hero": b, "value": v, "is_occ": True}), 10_000)
        hits += s["lo"] <= 0 <= s["hi"]
    assert 0.92 <= hits / 400 <= 0.99


def test_gain_is_measured_against_the_chosen_seat():
    rows = pd.DataFrame({"villain": range(4), "hero": [0, 0, 1, 1], "hero_pool": ["reg", "reg", "fish", "fish"], "value": [1.0, 0, 9, 9],
                         "is_occ": True, "stake_tier": "NL5-25"})
    p = pd.DataFrame({"id_player": [0, 1], "amt_bb": 0.1, "hands": [400, 400], "vpip_n": [96, 200], "pfr_n": [80, 20]})
    assert evaluate(rows, p, {}, "reg")["bb100"] == pytest.approx(0.25)
    assert evaluate(rows, p, {}, "all")["bb100"] == pytest.approx(19 / 8)


def test_scan_counts_every_slice():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"villain": rng.integers(0, 50, 800), "hero": rng.integers(0, 50, 800), "hero_pool": "reg", "value": rng.normal(0, 1, 800), "is_occ": True,
                         "stake_tier": "NL5-25", "date": pd.Timestamp("2025-01-01"), "x": rng.choice(["p", "q"], 800), "y": ["r", None] * 400})
    p = pd.DataFrame({"id_player": [0], "amt_bb": 0.1, "hands": [400], "vpip_n": [96], "pfr_n": [80]})
    play = river.Play("", None, ("x", "y"), "observed")
    t = scan(play, rows, p, min_n=50)
    assert sorted(t["slice"]) == ["ALL", "x=p", "x=p & y=r", "x=q", "x=q & y=r", "y=r"]
    assert t.set_index("slice")["n"]["x=p & y=r"] == ((rows["x"] == "p") & (rows["y"] == "r")).sum()


def test_natural_experiment_finds_what_a_bet_is_worth():
    """Bets win 0.6 pots and checks 0.3, whoever makes them. Heroes differ in how often they bet."""
    rng, n = np.random.default_rng(0), 40_000
    hero = rng.integers(0, 200, n)
    bet = rng.random(n) < np.linspace(0.2, 0.7, 200)[hero]
    won = rng.random(n) < np.where(bet, 0.7, 0.3)
    r = bettors(pd.DataFrame({
        "id_hand": range(n), "date": pd.Timestamp("2025-01-01"), "stake": "NL10", "stake_tier": "NL5-25", "pot_type": "SRP", "texture": "blank",
        "depth": "spr>1.5", "spr": 4.0, "size": None, "bet": bet, "response": np.where(bet, np.where(won, "F", "C"), ""), "pot_bb": 10.0,
        "bet_bb": 10 / 3 * bet, "rake_bb": 0.0, "actor": hero, "opp": rng.integers(0, 5000, n), "actor_pool": "reg", "opp_pool": "reg", "actor_ip": True,
        "flop": "xx", "turn": "xx", "pfr": "actor", "actor_pos": "BTN", "opp_pos": "BB", "actor_class": None, "actor_tier": None, "actor_won": won,
        "opp_class": None, "opp_tier": None, "opp_won": ~won, **{c: 0 for c in river.BOARD}}))
    assert r["worth_pots"] == pytest.approx(0.3, abs=3 * r["se"]) and r["se"] < 0.05


def test_books_balance():
    bet = street("B", "C")
    raw = pd.DataFrame(raw_hand(1, XX, XX, bet, bet=0.5, rake=0.1) + raw_hand(2, XX, XX, XX, rake=0.1))
    raw["amt_won"] = [-1.0, 0.9, -0.5, 0.4]          # 10bb pot, 5bb each before the river, 5bb bet and call
    h = river.build(raw, players(50))
    assert audit.money(h, raw)["adds_up"] == 1
    raw.loc[0, "amt_won"] = -0.5
    assert audit.money(h, raw)["adds_up"] == 0.5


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


def test_only_unopened_hands_outside_discovery_and_exam_are_used():
    t = lambda s: pd.Timestamp(s, tz="UTC")
    h = pd.DataFrame({"hand_no": [1, 2, 3, 4, 5], "stake": "NL10", "date": pd.to_datetime(["2025-02-01"] * 4 + ["2025-04-01"])})
    seen = pd.Series([t("2026-01-01"), t("2026-01-03")], index=[2, 3])
    ok = registry.usable(h, {1}, seen, since=t("2026-01-02"), exam_from="2025-03-15")
    # 1 is in discovery, 2 was opened before the claim was committed, 3 after it, 4 is unopened, 5 is kept for the exam
    assert ok.tolist() == [False, False, True, True, False]
    p = pd.DataFrame({"id_player": [1, 1, 2], "amt_bb": [0.1, 0.25, 0.1], "hands": [300, 100, 100], "vpip_n": [72, 24, 24], "pfr_n": [60, 20, 20]})
    left, p = registry.keep(h, p, ok)
    assert left["hand_no"].tolist() == [3, 4] and p["hands"].tolist() == [120, 0, 40]
    assert player_hands(p, {}, "reg") == 120                # still a regular, although fewer than 300 hands are left


def test_all_looks_count_in_the_reported_number(monkeypatch):
    look = dict(id="x", method=registry.METHOD, n=10, passed=False, alpha=0.025, p_one_sided=0.4, bb100=0.0, se100=0.1, lo=-0.2, hi=0.2, hands_dealt=100)
    again = {**look, "passed": True, "alpha": 0.05 / 6, "p_one_sided": 1e-6, "bb100": 0.4, "lo": 0.2, "hi": 0.6, "hands_dealt": 300}
    monkeypatch.setattr(registry, "log_entries", lambda: [look, again, {"id": "old", "passed": True}])
    r = registry.results()
    assert list(r) == ["x"] and r["x"]["confirmed"] and r["x"]["bb100"] == pytest.approx(0.3) and r["x"]["n"] == 20


def test_overlapping_plays_are_counted_once():
    h = build(*[raw_hand(i, XX, XX, street("B", "C"), bet=0.1 * (i % 2 + 1) * 5, ip=(26, 37), oop=KINGS_UP, winner="oop") for i in range(40)])
    p = players(200).assign(hands=400, vpip_n=96, pfr_n=80)
    h["opp_pool"] = "reg"
    one = {"play": "river.fold_one_pair", "filter": {}, "gain_per_occ_bb": 2}
    two = {"play": "river.fold_one_pair", "filter": {"size": ["large"]}, "gain_per_occ_bb": 3}
    alone = registry.together({"river": h}, p, [one])
    both = registry.together({"river": h}, p, [one, two])
    assert alone["n"] == both["n"] == 40 and alone["bb100"] == pytest.approx(both["bb100"])


def test_old_claims_must_be_registered_again():
    with pytest.raises(SystemExit, match="older way"):
        registry.confirm("river-fold-pair-overbet")
