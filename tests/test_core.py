from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mda import answers, audit, cards, db, matching, registry
from mda.answers import Answers
from mda.cards import CLASS_ORDER, board_group, board_numbers, classify, river_texture
from mda.deal import HANDS, INDEX, KIND_OF, MIX, OWN, ROOM, deal, strength
from mda.explore import evaluate, scan
from mda.matching import price
from mda.modules import river, river_checks
from mda.play import Play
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
    ("2s 3d", "Ah Kc 4d 5s 9c", "straight"), ("Ks Qd", "Ah 7c 2d 9s 3c", "high_card"), ("As 8d", "Jh 7c 2d 4s 3c", "high_card"),
    ("Ks 8d", "Jh 7c 2d 4s 3c", "air_nothing"),
])
def test_classify(hole, board, want):
    assert classify(*b(hole), b(board)) == want


def test_texture():
    assert river_texture(b("Ah 7c 2d 9s 9c")) == "board_pairing"
    assert river_texture(b("Ah 7h 2d 9s 3h")) == "flush_completing"


BOARD = dict(card_1=13, card_2=19, card_3=27, card_4=47, card_5=9)      # Ac 7d 2h 9s Tc
ACES, KINGS_UP, TRASH = (26, 25), (51, 38), (4, 16)                     # AdKd top pair, KsKh, 5c4d


def test_board_numbers():
    x = board_numbers([ids("Ah 7h 2d 9h 7c"), ids("5s 6d 7c 8h Ks")])
    assert x["b_suit_river"].tolist() == [3, 2] and x["b_suit_flop"].tolist() == [2, 1]
    assert x["b_paired_river"].tolist() == [1, 0] and x["b_straight_turn"].tolist() == [2, 4]
    assert x["b_river_over"].tolist() == [0, 1] and x["b_rank1"].tolist() == [12, 11]


def test_board_groups():
    names = lambda *cards: tuple(str(x[0]) for x in board_group(board_numbers([ids(c_) for c_ in cards])))
    assert names("Ah Kd 5c 5d 5s") == ("trips or two pair on board", "ace high")
    assert names("Qh Qd 7c 7d 2s") == ("trips or two pair on board", "king or queen high")
    assert names("9h 8d 7c 6d 2s") == ("four to a flush or straight", "jack high or lower")
    assert names("Kh Kd 9h 4h 2s") == ("paired, flush possible", "king or queen high")
    assert names("Ks Kd 9h 4h 2s") == ("paired", "king or queen high")
    assert names("Ah Jh 8h 4c 2s")[0] == "flush possible" and names("Jh 9d 8c 3c 2s")[0] == "unpaired, no flush"


def ids(t):
    return [1 + r + 13 * s for r, s in b(t)]


@pytest.mark.parametrize("board", ["Ah 7c 2d 9s 3c", "7s 7d 2h 2c Ah", "9s Ts Js Qs Ks", "2c 2d 2h Kc Ks", "Ah 7h 2h 9h 3h", "5c 6d 7h 8s 9c", "Kc Kd Kh Ks 2c"])
def test_whole_board_at_once_agrees_with_one_hand_at_a_time(board):
    table = b(board)
    score, cls = deal([ids(board)])
    live = np.flatnonzero(cls[0] >= 0)
    hands = [[(x % 13, x // 13) for x in HANDS[i].tolist()] for i in live]
    assert len(live) == 1081
    assert [CLASS_ORDER[k] for k in cls[0, live]] == [classify(*h, table).replace("missed_draw", "nothing") for h in hands]
    slow, fast = [cards.evaluate(h + table) for h in hands], score[0, live]
    place = {x: i for i, x in enumerate(sorted(set(slow)))}
    assert [place[x] for x in slow] == np.searchsorted(np.unique(fast), fast).tolist()


def test_strength_of_a_hand_and_what_it_blocks():
    s = strength([ids("Ah 7c 2d 9s 3c")] * 4, x=[ids("As Ad"), ids("5s 6d"), [0, 0], ids("Kd 8d")], y=[[0, 0]] * 4)
    assert s["x_pct"][0] > 0.98 and 0 < s["x_pct"][1] < 0.05 and np.isnan(s["x_pct"][2])
    room = [f"x_{c}" for c in ROOM]
    assert s[room].sum(axis=1).tolist() == [990, 990, 0, 990]               # 45 cards left for two
    assert s["x_room_top_pair"][0] < s["x_room_top_pair"][1] / 2            # one ace left instead of three
    assert s[MIX].sum(axis=1).round(5).tolist() == [1] * 4
    assert s["x_edge_top_pair"].tolist()[:2] == [0, 1]
    assert s["x_edge_trips_plus"][0] == pytest.approx(16 / 28)              # 16 straights are ahead of the aces, 12 smaller sets are not
    assert s["x_above_1"].tolist()[3] == 0 and s["x_above_2"].tolist()[3] == 4   # nothing beats the king, then T J Q K for the eight
    assert s[[f"y_{c}" for c in OWN]].isna().all().all()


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


def test_river_habit_comes_from_the_other_half_of_the_hands():
    """Player 1 folds every river in even hands and none in odd hands. Each half is described by the other."""
    n = 400
    i = np.arange(n)
    h = pd.DataFrame({"id_hand": i, "opp": np.where(i % 8 < 2, 1, 2 + i % 50), "bet": True, "size": "medium", "actor_ip": True, "action": "B",
                      "response": np.where(i % 8 < 2, np.where(i % 2 == 0, "F", "C"), np.where(i // 2 % 2 == 0, "F", "C"))})
    habit = river.river_habit(h)
    assert set(habit[(h["opp"] == 1) & (i % 2 == 0)]) == {"calls rivers"} and set(habit[(h["opp"] == 1) & (i % 2 == 1)]) == {"folds rivers"}
    assert set(habit[h["opp"] != 1]) == {"few rivers seen"}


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


def test_jackpot_fee_counts_once_the_pot_reaches_30bb():
    call, fold = street("B", "C"), street("B", "F")
    h = build(raw_hand(1, XX, XX, call, bet=1.0, rake=0.1), raw_hand(2, XX, XX, call, bet=0.9, rake=0.1),
              raw_hand(3, XX, XX, fold, bet=1.0, rake=0.05))
    assert h["rake_bb"].round(6).tolist() == [2, 1, 0.5]      # 10bb pot: a called 10bb bet gets it there, a folded one does not


def test_bet_gain_by_hand():
    """One board and one spot, so every guess can be checked with pen and paper. Half the time villain has a set, which
    calls every second bet, and half the time nothing, which never calls."""
    sevens, nothing = (6, 32), (3, 15)                        # 7c7h, 4c3d
    hands = [raw_hand(i, XX, XX, street("XC" if i % 4 == 0 else "XF", "B"), bet=0.5, oop=sevens, winner="oop" if i % 4 == 0 else "ip") for i in range(400)]
    for k, (ip, oop, winner) in enumerate([(TRASH, sevens, "oop"), (TRASH, nothing, "ip"), (ACES, sevens, "oop"), (ACES, nothing, "ip")]):
        hands += [raw_hand(1000 + 200 * k + i, XX, XX, XX, ip=ip, oop=oop, winner=winner) for i in range(200)]
    h = build(*hands)
    for play in ("bet_ip_medium_air", "bet_ip_medium_top_pair"):
        s = summarise(river.PLAYS[play].score(h), 1000)
        # 5bb into 10bb. Against the set: half 10bb won, half 5bb lost. Against nothing: the same 10bb as checking
        assert s["n"] == 400 and s["gain_per_occ_bb"] == pytest.approx((0.5 * 10 - 0.5 * 5) / 2, abs=0.1)


def deals(n=9000, seed=0):
    """Random cards. Tight villains call with fewer hands than loose ones, and hero bets good hands more often, above all into tight villains."""
    rng, row = np.random.default_rng(seed), np.arange(n)
    x = rng.random((n, 52)).argsort(1)[:, :9] + 1
    board, villain, hero = x[:, :5], x[:, 5:7], x[:, 7:]
    score, cls = deal(board)
    at = lambda h: (row, INDEX[h[:, 0] - 1, h[:, 1] - 1])
    won = np.select([score[at(hero)] > score[at(villain)], score[at(hero)] == score[at(villain)]], [1.0, 0.5], 0.0)
    v = strength(board, villain=villain, hero=hero)
    v[answers.CARDS], v[["hero_1", "hero_2"]] = board, hero
    v["villain"], v["hero"], v["tight"], v["pot_bb"] = rng.integers(0, 1500, n), rng.integers(0, 1500, n), rng.integers(0, 2, n), rng.choice([6.0, 12.0], n)
    v["hero_class"], v["villain_class"] = (np.array(CLASS_ORDER, object)[cls[at(h)]] for h in (hero, villain))
    odds = 0.15 + 0.35 * (cls >= CLASS_ORDER.index("top_pair")) + 0.2 * v["tight"].to_numpy()[:, None]        # how often hero bets each hand
    v["bet"] = rng.random(n) < odds[at(hero)]
    calls = np.clip(3 * (v["villain_pct"] - 0.35 - 0.3 * v["tight"]), 0, 1)
    v["response"] = np.where(~v["bet"], "", np.where(rng.random(n) < calls, "C", "F"))
    chips = v["pot_bb"] / 2
    v["if_fold"], v["if_win"], v["if_tie"], v["if_lose"] = v["pot_bb"], v["pot_bb"] + chips, v["pot_bb"] / 2, -chips
    bet_gain = (1 - calls) * v["if_fold"] + calls * np.select([won == 1, won == 0.5], [v["if_win"], v["if_tie"]], v["if_lose"]) - won * v["if_fold"]
    for k in (0, 1):
        odds[(cls < 0) | (HANDS[:, 0] + 1 == villain[:, k:k + 1]) | (HANDS[:, 1] + 1 == villain[:, k:k + 1])] = 0
    mine = score[at(villain)][:, None]
    beat, tie = ((odds * x).sum(1) / odds.sum(1) for x in (score < mine, score == mine))
    call_gain = beat * v["if_win"] + tie * v["if_tie"] + (1 - beat - tie) * v["if_lose"]                      # against everything hero bets
    folded, kind = v["response"] == "F", v["villain_class"].map(KIND_OF)
    v.loc[folded, ["hero_class", "villain_class", *(f"{who}_{c}" for who in ("hero", "villain") for c in OWN)]] = np.nan    # nobody sees those
    return v, won, bet_gain, call_gain.where(folded), kind


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(answers, "SETTINGS", {**answers.SETTINGS, "max_iter": 50})


def both_types(v):
    return v["tight"] >= 0, v["tight"] == 1, v["tight"] == 0


def test_bets_are_priced_right_for_each_kind_of_hand_and_villain(quick):
    v, won, truth, _, _ = deals()
    a = Answers(v, ["tight", "pot_bb", *MIX])
    for kind in ("air", "top_pair"):
        mine = ~v["bet"].to_numpy() & (v["hero_class"].map(KIND_OF) == kind).to_numpy()
        left = v[[f"villain_{c}" for c in ROOM if KIND_OF[c[5:]] == kind]].sum(axis=1, min_count=1)
        value, times = a.price(mine, won, np.where(mine, won * v["if_fold"], 0), np.column_stack([left, v[f"villain_edge_{kind}"]]))
        rows = v.assign(value=value, times=times, is_occ=mine)
        for group in both_types(v):
            s = summarise(rows[group], 1000)
            assert s["gain_per_occ_bb"] == pytest.approx(truth[mine & group].mean(), abs=2.6 * s["se_occ"]), (kind, s["n"])
            assert s["se_occ"] < 0.6


def test_calls_are_priced_right_for_hands_that_never_call_too(quick):
    v, won, _, truth, kinds = deals()
    a = Answers(v, ["tight", "pot_bb", *MIX])
    for kind in ("air", "weak_pair"):
        mine = (v["villain_class"].map(KIND_OF) == kind).to_numpy()
        left = v[[f"hero_{c}" for c in ROOM if KIND_OF[c[5:]] == kind]].sum(axis=1, min_count=1)
        value, times, noise = a.defend(mine, 1 - won, np.column_stack([left, v[f"hero_edge_{kind}"]]))
        rows = v.assign(value=value, times=times, noise=noise, is_occ=a.called & mine)
        for group in both_types(v):
            s, true = summarise(rows[group], 1000), truth[(kinds == kind) & group]
            assert s["gain_per_occ_bb"] == pytest.approx(true.mean(), abs=2.6 * s["se_occ"]), (kind, true.count())
            assert s["per_100"] * 10 == pytest.approx(true.count(), abs=3 * np.sqrt(true.count())) and s["se_occ"] < 1.5


def first_to_act(n=8000, seed=0):
    """The other seat. Hero acts first and bets or checks. Villain's folds stay hidden, and so does what villain holds when
    his bet after a check is not called."""
    rng, row = np.random.default_rng(seed), np.arange(n)
    x = rng.random((n, 52)).argsort(1)[:, :9] + 1
    board, hands = x[:, :5], {"hero": x[:, 5:7], "villain": x[:, 7:]}
    score, cls = deal(board)
    made = strength(board, **hands)
    at = {who: (row, INDEX[c[:, 0] - 1, c[:, 1] - 1]) for who, c in hands.items()}
    good = {who: cls[i] >= CLASS_ORDER.index("top_pair") for who, i in at.items()}
    ahead = np.select([score[at["hero"]] > score[at["villain"]], score[at["hero"]] == score[at["villain"]]], [1.0, 0.5], 0.0)
    pot = rng.choice([6.0, 12.0], n)
    paid = lambda won: np.select([won == 1, won == 0.5], [1.5 * pot, pot / 2], -pot / 2)
    calls = {who: np.clip(3 * (made[f"{who}_pct"].to_numpy() - 0.45), 0, 1) for who in hands}
    call = {who: rng.random(n) < c for who, c in calls.items()}
    bets, stabs = rng.random(n) < 0.15 + 0.4 * good["hero"], 0.2 + 0.5 * good["villain"]
    stab = ~bets & (rng.random(n) < stabs)
    v = made.assign(pot_bb=pot, villain=rng.integers(0, 1500, n), hero=rng.integers(0, 1500, n), size="medium",
                    if_fold=pot, if_win=1.5 * pot, if_tie=pot / 2, if_lose=-pot / 2)
    v[answers.CARDS] = board
    for who, c in hands.items():
        v[f"{who}_class"], v[[f"{who}_1", f"{who}_2"]] = np.array(CLASS_ORDER, object)[cls[at[who]]], c
    kinds = {who: v[f"{who}_class"].map(KIND_OF) for who in hands}
    bet_gain = (1 - calls["villain"]) * pot + calls["villain"] * paid(ahead) - (1 - stabs) * ahead * pot - stabs * calls["hero"] * paid(ahead)
    odds = 0.15 + 0.4 * (cls >= CLASS_ORDER.index("top_pair"))
    for k in (0, 1):
        odds[(cls < 0) | (HANDS[:, 0] + 1 == hands["villain"][:, k:k + 1]) | (HANDS[:, 1] + 1 == hands["villain"][:, k:k + 1])] = 0
    mine = score[at["villain"]][:, None]
    beat, tie = ((odds * q).sum(1) / odds.sum(1) for q in (score < mine, score == mine))
    call_gain = beat * 1.5 * pot + tie * pot / 2 - (1 - beat - tie) * pot / 2
    truth = {"bet": pd.Series(bet_gain).where(~bets), "call": pd.Series(call_gain).where(bets & ~call["villain"])}
    # what the hand history shows
    swap = {f"{a}_{c}": f"{b}_{c}" for a, b in (("hero", "villain"), ("villain", "hero")) for c in ("class", "1", "2", *OWN)} | {"hero": "villain", "villain": "hero"}
    after = v[~bets].rename(columns=swap).assign(bet=stab[~bets], response=np.where(stab, np.where(call["hero"], "C", "F"), "")[~bets])
    cover = ["class", *OWN]
    after.loc[after["response"] == "F", [f"{who}_{c}" for who in hands for c in cover]] = np.nan
    v["stands_for"] = pd.Series(answers.stands_for(after, ["pot_bb", *MIX]), index=after.index).reindex(v.index).fillna(1)
    v["kept"] = np.where(stab, paid(ahead), ahead * pot)
    v["kept_hand"], v["bet"], v["response"] = kinds["hero"], bets, np.where(bets, np.where(call["villain"], "C", "F"), "")
    v.loc[bets & ~call["villain"], [f"{who}_{c}" for who in hands for c in cover]] = np.nan
    v.loc[stab, [f"hero_{c}" for c in cover]] = np.nan                              # hero called with these, so they are not what hero checks
    keep = bets | ~stab | call["hero"]
    return v[keep].reset_index(drop=True), ahead[keep], kinds, truth, (after["response"] == "C").sum(), stab.sum()


def test_hands_that_stay_hidden_after_a_check(quick):
    v, ahead, kinds, truth, called, stabs = first_to_act()
    assert v["stands_for"][v["stands_for"] != 1].sum() == pytest.approx(stabs, rel=0.02)
    a = Answers(v, ["pot_bb", *MIX])
    room = lambda who, kind: np.column_stack([v[[f"{who}_{c}" for c in ROOM if KIND_OF[c[5:]] == kind]].sum(axis=1, min_count=1), v[f"{who}_edge_{kind}"]])
    for kind in ("air", "weak_pair"):
        bet = a.check & (v["hero_class"].map(KIND_OF) == kind).to_numpy()
        value, times = a.price(bet, ahead, np.where(a.check & (v["kept_hand"] == kind), v["kept"], 0), room("villain", kind))
        held = (v["villain_class"].map(KIND_OF) == kind).to_numpy()
        worth, folds, noise = a.defend(held, 1 - ahead, room("hero", kind))
        for play, who, rows in (("bet", "hero", v.assign(value=value, times=times, is_occ=bet)),
                                ("call", "villain", v.assign(value=worth, times=folds, noise=noise, is_occ=a.called & held))):
            s, true = summarise(rows, 1000), truth[play][kinds[who] == kind].dropna()
            assert s["gain_per_occ_bb"] == pytest.approx(true.mean(), abs=2.6 * s["se_occ"]), (play, kind)
            assert s["per_100"] * 10 == pytest.approx(len(true), abs=3.5 * np.sqrt(len(true))) and s["se_occ"] < 1.5, (play, kind)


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
    assert evaluate(rows, p, {}, "reg")["bb100"] == pytest.approx(50)
    everyone = evaluate(rows, p, {}, "all")
    assert everyone["bb100"] == pytest.approx(475) and everyone["dealt100"] == pytest.approx(19 / 8) and everyone["per_100"] == pytest.approx(0.5)


def test_a_rare_spot_is_not_marked_down():
    """Once in 2,000 hands, 20 bb each time."""
    rng = np.random.default_rng(0)
    s = summarise(pd.DataFrame({"villain": range(500), "hero": range(500), "value": rng.normal(20, 30, 500), "is_occ": True}), 1_000_000)
    assert s["per_100"] == pytest.approx(0.05) and abs(s["bb100"] - 2000) < 400 and s["lo"] > 1500 and s["p"] < 1e-6 and s["dealt100"] < 1.2


def test_scan_counts_every_slice():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"villain": rng.integers(0, 50, 800), "hero": rng.integers(0, 50, 800), "hero_pool": "reg", "value": rng.normal(0, 1, 800), "is_occ": True,
                         "stake_tier": "NL5-25", "date": pd.Timestamp("2025-01-01"), "x": rng.choice(["p", "q"], 800), "y": ["r", None] * 400})
    p = pd.DataFrame({"id_player": [0], "amt_bb": 0.1, "hands": [400], "vpip_n": [96], "pfr_n": [80]})
    play = river.Play("", None, ("x", "y"), "observed")
    t = scan(play, rows, p, min_n=50)
    assert sorted(t["slice"]) == ["ALL", "x=p", "x=p & y=r", "x=q", "x=q & y=r", "y=r"]
    assert t.set_index("slice")["n"]["x=p & y=r"] == ((rows["x"] == "p") & (rows["y"] == "r")).sum()


def regulars(n=60_000, seed=0):
    """Checks win 0.3 pots, smaller bets 0.5 and overbets 0.8, whoever makes them. Heroes differ in how often they make each."""
    rng = np.random.default_rng(seed)
    hero = rng.integers(0, 200, n)
    big, small = np.linspace(0.02, 0.2, 200)[hero], rng.permutation(np.linspace(0.1, 0.5, 200))[hero]
    u = rng.random(n)
    size = np.select([u < big, u < big + small], ["overbet", "small"], None)
    bet = size != None                                                           # noqa: E711, elementwise
    won = rng.random(n) < np.select([size == "overbet", bet], [0.9, 0.7], 0.3)   # a fold wins the pot, a called bet loses the bet
    return pd.DataFrame({
        "id_hand": range(n), "date": pd.Timestamp("2025-01-01"), "stake": "NL10", "stake_tier": "NL5-25", "pot_type": "SRP", "texture": "blank",
        "depth": "spr>1.5", "spr": 4.0, "size": size, "bet": bet, "response": np.where(bet, np.where(won, "F", "C"), ""), "pot_bb": 10.0,
        "bet_bb": np.select([size == "overbet", bet], [10.0, 20 / 3], 0), "rake_bb": 0.0, "actor": hero, "opp": rng.integers(0, 5000, n), "actor_pool": "reg",
        "opp_pool": "reg", "actor_ip": True, "flop": "xx", "turn": "xx", "pfr": "actor", "actor_pos": "BTN", "opp_pos": "BB", "actor_class": None, "actor_tier": None,
        "actor_won": won, "opp_class": None, "opp_tier": None, "opp_won": ~won, "opp_river": "average",
        **{c: 0 for c in (*answers.CARDS, *river.BOARD, *river.EARLY, *MIX, *(f"{who}_{c}" for who in ("actor", "opp") for c in ("1", "2", *OWN)))}}), big


def test_natural_experiment_finds_what_each_bet_is_worth():
    r = river_checks.bettors(regulars()[0]).set_index(["villain", "one_more"])
    for size, true in (("overbet", 0.5), ("smaller", 0.2)):
        x = r.loc[("everyone", size)]
        assert x["worth_pots"] == pytest.approx(true, abs=3 * x["se"]) and x["se"] < 0.07


def test_villains_who_adjust_to_a_frequent_bettor_are_noticed(monkeypatch, quick):
    monkeypatch.setattr(river_checks, "PCT", {"overbet": ""})
    h, often = regulars()
    same = river_checks.repeats(h)
    h.loc[h["bet"], "response"] = np.where(np.random.default_rng(1).random(h["bet"].sum()) < (0.95 - 2 * often)[h["bet"]], "F", "C")
    less = river_checks.repeats(h)
    drop = lambda t: t["fold"].iloc[-1] - t["fold"].iloc[0]
    assert abs(drop(same)) < 3 * np.hypot(*same["se"].iloc[[0, -1]]) and drop(less) < -0.15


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
    look = dict(id="x", method=registry.METHOD, n=10, passed=False, alpha=0.025, p_one_sided=0.4, bb100=0.0, se100=0.1, lo=-0.2, hi=0.2, hands_dealt=100, per_100=2)
    again = {**look, "passed": True, "alpha": 0.05 / 6, "p_one_sided": 1e-6, "bb100": 0.4, "lo": 0.2, "hi": 0.6, "hands_dealt": 300, "per_100": 4}
    monkeypatch.setattr(registry, "log_entries", lambda: [look, again, {"id": "old", "passed": True}])
    r = registry.results()
    assert list(r) == ["x"] and r["x"]["confirmed"] and r["x"]["bb100"] == pytest.approx(0.4 * 12 / 14) and r["x"]["n"] == 20 and r["x"]["per_100"] == pytest.approx(3.5)


def test_overlapping_plays_are_counted_once():
    h = build(*[raw_hand(i, XX, XX, street("B", "C"), bet=0.1 * (i % 2 + 1) * 5, ip=(26, 37), oop=KINGS_UP, winner="oop") for i in range(40)])
    p = players(200).assign(hands=400, vpip_n=96, pfr_n=80)
    h["opp_pool"] = "reg"
    one = {"play": "river.fold_one_pair", "filter": {}, "gain_per_occ_bb": 2}
    two = {"play": "river.fold_one_pair", "filter": {"size": ["large"]}, "gain_per_occ_bb": 3}
    alone = registry.together({"river": h}, p, [one])
    both = registry.together({"river": h}, p, [one, two])
    assert alone["n"] == both["n"] == 40 and alone["bb100"] == pytest.approx(both["bb100"])


def test_a_spot_belongs_to_the_first_claim_that_covers_it(monkeypatch):
    """Two bet sizes with the same hands are a choice, not two gains. Rows that only correct the price go with their spot."""
    rows = pd.DataFrame({"id_hand": range(20), "villain": range(20), "hero": range(20, 40), "hero_pool": "reg", "spot": ["a", "b"] * 10, "is_occ": [True] * 12 + [False] * 8})
    plays = {"x.big": Play("", lambda h: rows.assign(value=3.0), ("spot",), "modelled", ("same", "more")), "x.small": Play("", lambda h: rows.assign(value=1.0), ("spot",), "modelled", ("same",)),
             "x.other": Play("", lambda h: rows.assign(value=5.0, id_hand=rows["id_hand"] + 100), ("spot",), "modelled", ("other",))}
    monkeypatch.setattr(registry, "get_play", lambda name: (SimpleNamespace(NAME="x"), plays[name]))
    p = players(40).assign(hands=1000, vpip_n=240, pfr_n=200)
    claims = [{"play": "x.big", "filter": {"spot": ["a"]}, "gain_per_occ_bb": 3}, {"play": "x.small", "filter": {}, "gain_per_occ_bb": 1}]
    r = registry.together({"x": rows}, p, claims)
    assert r["n"] == 12 and r["dealt100"] == pytest.approx((10 * 3 + 10 * 1) / 40_000 * 100)
    r = registry.together({"x": rows}, p, [*claims, {"play": "x.other", "filter": {}, "gain_per_occ_bb": 0.5}])
    assert r["n"] == 24 and r["dealt100"] == pytest.approx((10 * 3 + 10 * 1 + 20 * 5) / 40_000 * 100)


def test_old_claims_must_be_registered_again():
    with pytest.raises(SystemExit, match="older way"):
        registry.confirm("river-fold-pair-overbet")


def test_reused_holdout_hands_never_confirm_a_claim(monkeypatch):
    """They do not count as one of the claim's looks either, so the real test on new hands is not made harder."""
    e = dict(id="x", method=registry.METHOD, reused=True, passed=True, alpha=0.025, p_one_sided=1e-9, bb100=1.0)
    monkeypatch.setattr(registry, "log_entries", lambda: [e])
    assert registry.results() == {} and list(registry.rechecked()) == ["x"]
    monkeypatch.setattr(registry, "read", lambda i: ({"method": registry.METHOD, "play": "river.fold_air"}, ""))
    monkeypatch.setattr(registry, "frozen_commit", lambda i: ("c", pd.Timestamp("2026-01-01", tz="UTC")))
    with pytest.raises(SystemExit, match="already"):
        registry.recheck("x")


def test_leading_into_a_turn_bettor_counts_every_call_as_lost():
    """30 leads of 10 bb into 20, folded to 20 times. Checking nothing wins one pot in four."""
    def spot(i, bet, response="F", won=False):
        me = dict(actor=i, opp=1000 + i % 7, actor_class="air_nothing", opp_class="top_pair", actor_won=won, opp_won=not won)
        them = dict(actor=1000 + i % 7, opp=i, actor_class="top_pair", opp_class="air_nothing", actor_won=not won, opp_won=won)
        return {"id_hand": i, "date": pd.Timestamp("2025-01-01"), "stake": "NL10", "stake_tier": "NL5-25", "actor_ip": not bet, "pot_type": "SRP", "pfr": "opp" if bet else "actor", "flop": "xx",
                "turn": "opp" if bet else "actor", "actor_pos": "BB", "opp_pos": "BTN", "bet": bet, "action": "B" if bet else "X", "response": response if bet else None, "pot_bb": 20.0,
                "bet_bb": 10.0 if bet else None, "rake_bb": 1.0, "size": "medium" if bet else None, "spr": 3.0, "depth": "x", "texture": "flush_completing", "actor_pool": "reg", "opp_pool": "reg",
                "opp_river": "average", "actor_tier": "none", "opp_tier": "none", **(me if bet else them)}
    h = pd.DataFrame([spot(i, True, "F" if i % 3 else "C") for i in range(30)] + [spot(100 + i, False, won=i % 4 == 0) for i in range(40)])
    h = h.assign(**{**{c: 0 for c in (*river.BOARD, *river.CARDS, *river.EARLY, *river.MIX, *(f"{side}_{c}" for side in ("actor", "opp") for c in ("1", "2", *river.OWN)))}, "b_suit_river": 3, "b_rank1": 12})
    r = river.lead_into_bettor(h)
    assert r["is_occ"].sum() == 30 and r["times"].sum() == 40
    assert r["value"].sum() / 40 == pytest.approx((2 / 3 * 19 - 1 / 3 * 10) - 0.25 * 19)
