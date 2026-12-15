"""Where a bet or raise with nothing pays by itself, for every kind of heads-up spot after the flop. Needs no GTO numbers.

Each time someone in the pool faces a bet or raise, the library knows if he folded. From that:
  need    how often he has to fold for the bet to break even when it never wins any other way
  bb      what such a bet makes each time, after rake (5% up to the stake's cap) and GGPoker's 1bb jackpot fee on pots of 30bb and
          more, as measured in the hands (mda/rake.py)
Every call and raise counts as losing the whole bet, so a real hand does better. It is measured against giving up. On the river that
is what checking with nothing is worth too. On the flop and turn a check can still win sometimes, so a small plus there is no proof.
"""
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import t as student

from .. import rules
from ..rake import rake
from . import decisions, rank, store
from .scan import bh

MIN_N, MIN_STACK, MIN_SEATS = rules.MIN_SHOW, rules.PRICE_STACK, rules.PRICE_SEATS           # the shared rules (docs/RULES.md)
SIZES = rules.BET_EDGES, rules.BET_NAMES
RAISES = rules.RAISE_EDGES, ["raise " + n for n in rules.RAISE_NAMES]
KEY = ["street", "pot", "you", "seat", "line", "path", "size", "against"]
COLS = ["actor", "date", "family", "line", "path", "action", "pot_bb", "call_bb", "street_pot_bb", "faced_pct", "eff_bb", "cnt_players", "actor_type", "stake"]


def price(d):
    """Adds risk (what the bettor put in with this bet or raise), win (what he picks up when it works, after rake) and bb (the result with nothing)."""
    matched = (d["pot_bb"] - d["street_pot_bb"] - d["call_bb"]) / 2                      # what both had in on this street before the bet or raise
    risk = matched + d["call_bb"]
    pot = d["pot_bb"] - risk                                                             # in the middle without his chips of this street
    raked = pot + matched                                                                # his unmatched chips come back without rake
    win = pot - rake(raked, d["stake"] if "stake" in d else None, d["cnt_players"] if "cnt_players" in d else None)
    fold = d["action"] == "f"
    return d.assign(risk=risk, win=win, matched=matched, fold=fold * 1., bb=np.where(fold, win, -risk))


def spots(street):
    """One row per bet or raise that someone had to answer, named from the side of the player who made it."""
    d = pd.concat([pd.read_parquet(p, columns=COLS) for p in sorted(decisions.HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in ("family", "line", "path", "action", "actor_type"):
        d[c] = d[c].astype(str)
    d = d[(d["call_bb"] > 0) & (d["eff_bb"] >= MIN_STACK) & (d["cnt_players"] >= MIN_SEATS) & ~d["family"].str.startswith("hu_")]
    d = price(d[d["path"].str.count("[br]") <= 2]).assign(street=street)                 # a bet or a first raise
    x = d["family"].str.split("_", expand=True)
    at = {s: i for i, s in enumerate(rank.AFTER_FLOP)}
    limped = (x[0] == "limp").to_numpy()
    raiser_first = limped | (x[1].map(at) < x[2].map(at)).to_numpy()
    first = (d["path"].str.len() % 2 == 1).to_numpy()                                    # the answer comes after an odd number of actions: the bettor acts first
    d["pot"], d["seat"] = x[0], np.where(first, "first", "last")
    d["you"] = np.where(limped, "", np.where(first == raiser_first, "raised", "called"))
    raised = d["path"].str.endswith("r")
    d["pct"] = np.where(raised, d["risk"] / np.maximum(d["matched"], .01), d["faced_pct"])
    d["size"] = np.where(raised, pd.cut(d["pct"], RAISES[0], labels=RAISES[1]).astype(str), pd.cut(d["pct"], SIZES[0], labels=SIZES[1]).astype(str))
    d["against"] = np.where(d["actor_type"].isin(decisions.WEAK), "weak players", np.where(d["actor_type"] == "reg", "regulars", "nits"))
    d["odd"] = rules.half(d["date"]) == "odd"
    return d[(d["size"] != "nan") & (d["against"] != "nits")]


def summary(g):
    n, miss = len(g), g["bb"] - g["bb"].mean()
    by = miss.groupby(g["actor"].to_numpy()).sum()                                       # the same player's answers hang together
    return pd.Series({"n": n, "players": len(by), "pct": g["pct"].median(), "fold": 100 * g["fold"].mean(), "need": 100 * (g["risk"] / (g["risk"] + g["win"])).mean(),
                      "bb": g["bb"].mean(), "se": (by ** 2).sum() ** .5 / n, "risk": g["risk"].mean(),
                      "odd_half": g.loc[g["odd"], "bb"].mean(), "even_half": g.loc[~g["odd"], "bb"].mean()})


def table():
    out = []
    for street in decisions.STREETS:
        d = spots(street)
        d = d[d.groupby(KEY)["bb"].transform("size") >= MIN_N]
        out.append(d.groupby(KEY)[["actor", "bb", "pct", "fold", "risk", "win", "odd"]].apply(summary).reset_index())
    t = pd.concat(out, ignore_index=True)
    wide = student.ppf(.975, np.maximum(t["players"] - 1, 1)) * t["se"]
    t["lo"], t["hi"] = t["bb"] - wide, t["bb"] + wide
    q = bh((2 * student.sf((t["bb"] / t["se"]).abs(), np.maximum(t["players"] - 1, 1))))
    same = np.sign(t["odd_half"]) == np.sign(t["even_half"])               # both halves: odd and even days
    t["verdict"] = np.select([(q < .05) & (t["bb"] > 0) & same, (q < .05) & (t["bb"] < 0) & same], ["pays", "loses"], "not clear")
    t["words"] = [words(r) for r in t.itertuples()]
    return t


def words(r):
    """The spot in plain words, told to the player who bets or raises."""
    you_first = r.seat == "first"

    def tell(letters):
        return ", ".join(("you " if (i % 2 == 0) == you_first else "he ") + {"x": "check", "b": "bet", "c": "call", "r": "raise"}[a]
                         + ("" if (i % 2 == 0) == you_first else "s") for i, a in enumerate(letters))
    pot = {"srp": "Single raised pot", "3bp": "3-bet pot", "4bp": "4-bet pot", "iso": "Raised over a limper", "limp": "Nobody raised"}[r.pot]
    role = {"raised": {"srp": "you raised", "3bp": "you 3-bet", "4bp": "you 4-bet", "iso": "you raised"}.get(r.pot, ""), "called": "you called", "": ""}[r.you]
    past = [f"{s}: {tell(x)}" for s, x in zip(("flop", "turn"), r.line.split("/")) if x]
    now = r.path[:-1]
    here = r.street + (f": {tell(now)}" if now else "") + (", you raise" if r.path.endswith("r") else ", you bet")
    return ", ".join(x for x in (pot, role, f"you act {r.seat}") if x) + ". " + "; ".join(x[0].upper() + x[1:] for x in past + [here])


def best(t, n=300):
    """One line per spot and kind of player. pays: the size with the highest low end. loses: no size pays and at least one clearly loses, the clearest one is shown."""
    t = t[t["n"] >= n]
    k = [c for c in KEY if c != "size"]
    pays = t[t["verdict"] == "pays"].sort_values("lo", ascending=False).drop_duplicates(k)
    none = t.groupby(k)["verdict"].transform(lambda v: (v != "pays").all())
    return pays, t[none & (t["verdict"] == "loses")].sort_values("hi").drop_duplicates(k)


def save():
    t = table()
    with sqlite3.connect(store.PATH) as c:
        t.to_sql("bluffs", c, index=False, if_exists="replace")
    return t
