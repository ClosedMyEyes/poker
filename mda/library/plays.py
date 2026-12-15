"""The playbook: every finding as a play, with its price and how far it is proven (Mark, 2026-12-15: "a gap from GTO isn't money yet").

Three kinds:
  proven    frozen before the test and passed on hands nobody searched (hypotheses/*.toml, mda/registry.py)
  priced    priced the shared way (docs/RULES.md): bb each time after rake, against the best other option in the same spot, plus in both
            halves of the hands and clear of zero at the low end. Found by searching, so the next step is a test on fresh hands.
  gap       a difference from GTO or a fold rate that is not priced yet, with what it still needs
Money is the low end of the range, times how often the spot comes up, times how often you hold nothing there, per 100 hands dealt to you.
"""
import json

import numpy as np
import pandas as pd

from .. import registry, rules
from ..cards import _had_draw, classify, decode
from . import bluffs, chain, copy, decisions, store

SPOT = ["street"] + chain.KEY + ["line", "path"]


def hands_dealt():
    """Hands dealt to all players together in the search copy: one per player and hand."""
    p = sorted(decisions.HOME.glob("preflop_*.parquet"))
    d = pd.concat([pd.read_parquet(x, columns=["id_hand", "cnt_players"]) for x in p], ignore_index=True)
    return int(d.drop_duplicates("id_hand")["cnt_players"].sum())


def chances(street):
    """How often a player could make the first bet of the street, per spot: first to act, or last after a check. Same filters as the bluffs."""
    cols = ["family", "line", "path", "call_bb", "eff_bb", "cnt_players", "villain_type"]
    d = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(decisions.HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in ("family", "line", "path", "villain_type"):
        d[c] = d[c].astype(str)
    d = d[(d["call_bb"] == 0) & d["path"].isin(["", "x"]) & (d["eff_bb"] >= bluffs.MIN_STACK) & (d["cnt_players"] >= bluffs.MIN_SEATS)
          & ~d["family"].str.startswith("hu_")]
    d = chain._who(d, (d["path"] == "").to_numpy())                                      # the player deciding here is the bettor
    d["against"] = np.where(d["villain_type"].isin(decisions.WEAK), "weak players", np.where(d["villain_type"] == "reg", "regulars", "nits"))
    d["path"] = d["path"] + "b"
    return d.groupby(chain.KEY + ["line", "path"]).size().rename("chances").reset_index().assign(street=street)


def priced(dealt, chance, air):
    """Bets with nothing that pay against the best other option: the river from bluffs (checking is giving up there), flop and turn
    from chain (against checking and bluffing later). One row per spot and kind of player: the size with the highest low end."""
    river = store.read("select * from bluffs where street = 'river' and path in ('b', 'xb')")
    early = store.read("select * from bluffs_vs_check")
    t = pd.concat([river, early], ignore_index=True)
    t = t[(t["verdict"] == "pays") & (t["n"] >= rules.MIN_SKIP)]
    t = t.sort_values("lo", ascending=False).drop_duplicates(SPOT)
    t = t.merge(chance, on=SPOT, how="left").merge(air[SPOT + ["air"]], on=SPOT, how="left")
    t["per_100"] = 100 * t["chances"] / dealt                                            # times per 100 hands dealt to you that the spot comes up
    t["money"] = t["lo"] * t["per_100"] * t["air"].fillna(0)                             # bb per 100 hands dealt, at the low end, when you bet all your nothing
    return t.sort_values("money", ascending=False)


def proven():
    """River claims frozen before the test, with their holdout results."""
    tested, again, out = registry.results(), registry.rechecked(), []
    for i in registry.all_ids():
        hyp, _ = registry.read(i)
        if hyp.get("method", 1) != registry.METHOD:
            continue
        e, star = tested.get(i), False
        if not e and i in again:
            e, star = again[i], True
        if not e:
            continue
        ok = e.get("confirmed", e.get("passed"))
        out.append({"id": i, "claim": hyp["claim"], "passed": bool(ok), "reused": star, "bb": e["bb100"] / 100, "lo": e["lo"] / 100,
                    "hi": e["hi"] / 100, "n": int(e["n"]), "per_100": e["per_100"], "money": e["lo"] * e["per_100"] / 100})
    return pd.DataFrame(out).sort_values("money", ascending=False)


BOARD = {"flop": 3, "turn": 4, "river": 5}


def holds_nothing(h1, h2, board):
    """A hand that only wins when he folds. River: no pair and worse than ace high (missed draws count). Flop and turn: no pair made with
    the hole cards, no straight or flush, no flush or straight draw, and not the best high card."""
    if len(board) == 5:
        try:
            return classify(h1, h2, board) in ("air_nothing", "air_missed_draw")
        except ValueError:
            return False
    hole, ranks = [h1, h2], {r for r, _ in board}
    if h1[0] == h2[0] or h1[0] in ranks or h2[0] in ranks or _had_draw(hole, board):
        return False
    suits = [c[1] for c in hole + board]
    if max(suits.count(x) for x in range(4)) >= 5:
        return False
    return max(h1[0], h2[0]) != max(set(range(13)) - ranks)


def _shown(street):
    """Every first-bet chance of the street (bet or check) by a player whose cards were shown or who reached showdown and mucked, with
    whether he held nothing then. Hidden hands at showdown lost: they are counted later like the shown losers."""
    cols = ["id_hand", "actor", "family", "line", "path", "action", "call_bb", "eff_bb", "cnt_players", "villain_type", "showdown", "won"]
    d = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(decisions.HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in ("family", "line", "path", "action", "villain_type"):
        d[c] = d[c].astype(str)
    d = d[(d["call_bb"] == 0) & d["path"].isin(["", "x"]) & d["action"].isin(["b", "x"]) & (d["eff_bb"] >= bluffs.MIN_STACK)
          & (d["cnt_players"] >= bluffs.MIN_SEATS) & ~d["family"].str.startswith("hu_")]
    d = chain._who(d, (d["path"] == "").to_numpy())
    d["against"] = np.where(d["villain_type"].isin(decisions.WEAK), "weak players", np.where(d["villain_type"] == "reg", "regulars", "nits"))
    d = d[d["against"] != "nits"]
    sd = d[d["showdown"]]
    seats = pd.concat([pd.read_parquet(p, columns=["id_hand", "id_player", "holecard_1", "holecard_2"]) for p in copy.files("seats")])
    hands = pd.concat([pd.read_parquet(p, columns=["id_hand"] + [f"card_{i}" for i in range(1, 6)]) for p in copy.files("hands")])
    sd = sd.merge(seats, left_on=["id_hand", "actor"], right_on=["id_hand", "id_player"], how="left").merge(hands, on="id_hand", how="left")
    seen = (sd["holecard_1"] > 0) & (sd["holecard_2"] > 0)
    n = BOARD[street]
    sd["nothing"] = np.nan
    sd.loc[seen, "nothing"] = [holds_nothing(decode(a), decode(b), [decode(x) for x in brd]) * 1.
                               for a, b, *brd in sd.loc[seen, ["holecard_1", "holecard_2"] + [f"card_{i}" for i in range(1, n + 1)]].itertuples(index=False)]
    bet = d.assign(bet=(d["action"] == "b") * 1.)[chain.KEY + ["line", "bet"]]
    return bet, sd[chain.KEY + ["line", "action", "won", "nothing"]].assign(seen=seen.to_numpy())


def air_share():
    """How often the player holds nothing at each first-bet chance: P(bet) x P(nothing | bet) + P(check) x P(nothing | check). His bet or
    check does not change what the other player does next, so the hands shown at showdown stand for each branch, except that losers may
    muck: hidden hands at showdown are counted as losers, with the share of nothing among the shown losers. When a line has fewer than 30
    shown hands in a branch, the pot type and seat over all lines stand in for it. Kept until the decisions change."""
    stamp = [p.stat().st_mtime for p in sorted(decisions.HOME.glob("*_*.parquet"))]
    f, j = copy.HOME / "air_share.parquet", copy.HOME / "air_share.json"
    if f.exists() and j.exists() and json.loads(j.read_text()) == stamp:
        return pd.read_parquet(f)
    out = []
    for street in ("flop", "turn", "river"):
        bet, sd = _shown(street)
        k = chain.KEY + ["line"]
        p = bet.groupby(k)["bet"].agg(chances="size", p_bet="mean").reset_index()

        def branch(by):
            g = sd.groupby(by + ["action"])
            x = g.agg(shown=("seen", "sum"), hidden=("seen", lambda v: (~v).sum())).reset_index()
            lost = sd[sd["seen"] & ~sd["won"]].groupby(by + ["action"])["nothing"].mean().rename("lost_nothing").reset_index()
            all_ = sd[sd["seen"]].groupby(by + ["action"])["nothing"].sum().rename("nothing").reset_index()
            x = x.merge(all_, on=by + ["action"], how="left").merge(lost, on=by + ["action"], how="left").fillna({"lost_nothing": 0, "nothing": 0})
            x["share"] = (x["nothing"] + x["hidden"] * x["lost_nothing"]) / (x["shown"] + x["hidden"])
            return x.pivot_table(index=by, columns="action", values=["share", "shown"]).reset_index()

        fine, rough = branch(k), branch(["pot", "seat"])
        fine.columns = ["_".join(c).strip("_") for c in fine.columns]
        rough.columns = ["_".join(c).strip("_") for c in rough.columns]
        t = p.merge(fine, on=k, how="left").merge(rough, on=["pot", "seat"], how="left", suffixes=("", "_rough"))
        for a in ("b", "x"):
            thin = t[f"shown_{a}"].fillna(0) < 30
            t[f"share_{a}"] = np.where(thin, t[f"share_{a}_rough"], t[f"share_{a}"])
        t["air"] = (t["p_bet"] * t["share_b"].fillna(0) + (1 - t["p_bet"]) * t["share_x"].fillna(0)).clip(0, 1)
        t["path"] = np.where(t["seat"] == "first", "b", "xb")
        out.append(t.assign(street=street)[["street"] + k + ["path", "chances", "p_bet", "share_b", "share_x", "air"]])
    t = pd.concat(out, ignore_index=True)
    t.to_parquet(f)
    j.write_text(json.dumps(stamp))
    return t


SEARCH_CUT = .57          # plays found by searching came back 57-90% as big on hands not searched (library audit): take the bottom


def covered(t):
    """River rows that a proven claim already prices: against weak players (river-air-medium-last, river-air-small-first) and first to
    act against regulars after the turn was checked through (river-small-first-reg)."""
    river = t["street"] == "river"
    return river & ((t["against"] == "weak players") | ((t["seat"] == "first") & (t["against"] == "regulars") & t["line"].str.endswith("/xx")))


def together(proven, priced):
    """What the playbook adds per 100 hands dealt, at the low end, against never making the plays. Each pot type, role, seat and opponent
    is counted once (its best row): a flop row already holds the turn and river after it, and the rows of one pot and role share hands.
    River rows a proven claim covers are left out. Plays found by searching are cut to SEARCH_CUT. Value sizes are not in it: how often
    you hold each group of hands is not measured yet."""
    ok = proven[proven["passed"]]
    p = priced[~covered(priced) & priced["money"].notna()].sort_values("money", ascending=False).drop_duplicates(chain.KEY)
    return {"proven": float(ok["money"].sum()), "priced": float(SEARCH_CUT * p["money"].sum()), "rows": int(len(p)),
            "total": float(ok["money"].sum() + SEARCH_CUT * p["money"].sum())}
