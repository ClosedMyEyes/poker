"""Which spots hold the money: every decision point, by how often it comes up times the pot at that moment.

Pot at that moment counts everything in the middle, the bet being faced included. A hand counts in every decision it
passes through, so shares are shares of all money in front of players, not of hands.
"""
import re

import numpy as np
import pandas as pd

from . import copy, decisions, gto, preflop

AFTER_FLOP = ["sb", "bb", "ep", "mp", "co", "btn"]                           # who acts first after the flop
LETTER = {"x": "check", "b": "bet", "c": "call", "r": "raise"}


def upper(spot):
    return re.sub(r"\b(btn|co|mp|ep|bb|sb)\b", lambda m: m[0].upper(), spot)


def family_words(f):
    hu = "Two-player table: " if f.startswith("hu_") else ""
    kind, a, b = f.replace("hu_", "").split("_")
    a, b = a.upper(), b.upper()
    return hu + {"srp": f"{a} raises, {b} calls", "iso": f"{a} raises a limper, {b} calls", "3bp": f"{a} 3-bets, {b} calls",
                 "4bp": f"{a} 4-bets or more, {b} calls", "limp": f"{a} and {b}, nobody raised"}[kind]


def seats(f):
    """(first to act, last to act) after the flop."""
    _, a, b = f.replace("hu_", "").split("_")
    if f.startswith("hu_"):
        return ("bb", "btn") if {a, b} == {"bb", "btn"} else (a, b)
    return tuple(sorted((a, b), key=lambda x: AFTER_FLOP.index(x) if x in AFTER_FLOP else 9)) if not f.startswith("limp") else (a, b)


def words(family, street, line, path):
    """A spot in plain words."""
    actor = seats(family)[len(path) % 2].upper()
    done = "; ".join(f"{s} {'-'.join(LETTER[x] for x in l)}" for s, l in zip(("flop", "turn"), line.split("/")) if l)
    what = {"": "first to act", "x": "after a check", "b": "facing a bet", "r": "facing a raise"}[path[-1:]]
    if path in ("br", "xbr", "brr", "xbrr"):
        what = "bet and got raised" if path in ("br", "xbr") else "raised and got raised back"
    return f"{family_words(family)}. {street.capitalize()}: {actor} {what}" + (f" ({done})" if done else "")


def _multiway():
    """Pots that three or more players saw the flop in, only in big lumps."""
    st, out = copy.state(), []
    acts = pd.Series({int(a): b for a, b in st["actions"].items()})
    limits = {int(a): b for a, b in st["limits"].items()}
    for hp in copy.files("hands"):
        h = pd.read_parquet(hp, columns=["id_hand", "id_limit", "cnt_players_f", "amt_pot_f", "amt_pot_t", "amt_pot_r", "str_aggressors_p"],
                            filters=[("cnt_players_f", ">", 2)]).set_index("id_hand")
        s = pd.read_parquet(str(hp).replace("hands_", "seats_"), filters=[("flg_f_saw", "==", True)],
                            columns=["id_hand", "flg_f_saw", "id_action_f", "id_action_t", "id_action_r", "amt_f_bet_made", "amt_t_bet_made", "amt_r_bet_made"])
        s = s.join(h, on="id_hand", how="inner")
        bb = s["id_limit"].map(limits)
        for street, x in decisions.STREETS.items():
            a = s[f"id_action_{x}"].map(acts).fillna("")
            bet = s["id_hand"].map(s.groupby("id_hand")[f"amt_{x}_bet_made"].max())
            for c, pot in (("no bet yet", s[f"amt_pot_{x}"]), ("facing a bet or raise", s[f"amt_pot_{x}"] + bet)):
                n = a.str.count("[XB]" if c == "no bet yet" else "[CRF]")
                kind = s["str_aggressors_p"].str.len().clip(upper=3).map({1: "limped", 2: "single raised", 3: "3-bet or more"})
                t = pd.DataFrame({"kind": kind, "n": n, "money": n * pot / bb}).groupby("kind").sum()
                out += [(street, f"Three or more players, {k}. {street.capitalize()}: {c}", r["n"], r["money"]) for k, r in t.iterrows()]
    return pd.DataFrame(out, columns=["street", "spot", "n", "money"]).groupby(["street", "spot"], as_index=False).sum()


def rank():
    rows = []
    p = pd.concat([pd.read_parquet(f, columns=["spot", "pot_bb"]) for f in sorted(decisions.HOME.glob("preflop_*.parquet"))])
    g = p.groupby("spot")["pot_bb"].agg(["size", "sum"]).reset_index()
    rows.append(pd.DataFrame({"street": "preflop", "family": "", "line": "", "path": "", "key": "pre: " + g["spot"],
                              "spot": "Preflop: " + g["spot"].map(upper), "n": g["size"], "money": g["sum"]}))
    del p
    for street in decisions.STREETS:
        cols = ["family", "line", "path", "pot_bb"]
        t = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(decisions.HOME.glob(f"{street}_*.parquet"))])
        g = t.groupby(["family", "line", "path"], observed=True)["pot_bb"].agg(["size", "sum"]).reset_index()
        g[["family", "line", "path"]] = g[["family", "line", "path"]].astype(str)
        odd = g["family"].str.contains("gone") | ~g["path"].str.fullmatch("x?(br*)?")             # hands PokerTracker stored oddly
        print(f"  {street}: {int(g['size'][odd].sum()):,} of {int(g['size'].sum()):,} decisions left out of the ranking")
        g = g[~odd]
        rows.append(pd.DataFrame({"street": street, "family": g["family"], "line": g["line"], "path": g["path"],
                                  "key": g["family"] + "_" + street + " " + g["line"] + ":" + g["path"],
                                  "spot": [words(a, street, b, c) for a, b, c in zip(g["family"], g["line"], g["path"])], "n": g["size"], "money": g["sum"]}))
    m = _multiway()
    rows.append(m.assign(family="multiway", line="", path="", key="multi: " + m["spot"]))
    t = pd.concat(rows, ignore_index=True)
    hands = sum(x["hands"] for x in copy.state()["pulls"])
    t["share"] = 100 * t["money"] / t["money"].sum()
    t["avg_pot_bb"], t["per_1000_hands"] = t["money"] / t["n"], 1000 * t["n"] / hands
    t["one_spot"] = (t["family"] != "multiway").astype(int)                # pots with three or more players are lumps of many spots, so they get no rank
    t = t.sort_values(["one_spot", "money"], ascending=False).reset_index(drop=True)
    t.insert(0, "rank", np.where(t["one_spot"] == 1, t.index + 1, 0))
    t["share_so_far"] = t["share"].where(t["one_spot"] == 1, 0).cumsum()
    have = {(f, s, l, p) for f, s, l, p, _ in gto.nodes()}
    t["gto"] = [int((f, s, l, p) in have) for f, s, l, p in zip(t["family"], t["street"], t["line"], t["path"])]
    t.loc[t["key"].isin(["pre: " + x[1] for x in gto.preflop_nodes()]), "gto"] = 1
    return t


def families(t):
    """The same money per pot family, all streets after the flop together."""
    f = t[~t["family"].isin(["", "multiway"])].groupby("family").agg(money=("money", "sum"), decisions=("n", "sum"), spots=("n", "size"), with_gto=("gto", "sum"))
    f["share"] = 100 * f["money"] / t["money"].sum()
    f["words"] = [family_words(x) for x in f.index]
    return f.sort_values("money", ascending=False).reset_index()
