"""A bet with nothing on the flop or turn, priced against checking instead of against giving up.

bluffs.py prices a bet with nothing against giving up. On the river that is what checking is worth too. On the flop and turn it is
not: a hand that checks still sees the next card and can bet with nothing there. So here every street is worth what the best line
with nothing makes from there on (in shares of the pot, then in bb):
  river   bet with nothing at the best size that makes money, else check and lose (0). Last to act that needs him to check first.
  turn    bet (when he calls, the river is worth the same again in the bigger pot), or check and see the river, whichever is more
  flop    the same, one street earlier
A hand with nothing never wins at showdown here, so checking is worth only the bluffs still to come. A weak hand that sometimes wins at
showdown makes checking worth a little more than this. When he raises, the bet is given up. Rake from mda/rake.py, sizes and halves
from mda/rules.py, the same filters as bluffs.py (4+ players dealt in, 20bb+ behind, heads-up after the flop).
"""
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import norm

from .. import rules
from . import bluffs, decisions, rank, store
from .scan import bh

KEY = ["pot", "you", "seat", "against"]                       # the same for both players on every street, from the bettor's side
FIRST_BETS = ("b", "xb")                                     # the first bet of a street: first to act, or last after a check
SIZE_N, POOLED_N = 100, 30                                   # bets needed to value a later street by its best size, or by all sizes


def _who(d, bettor_first):
    """pot, you, seat for the player who bets (or could bet), as bluffs.spots names them."""
    x = d["family"].str.split("_", expand=True)
    at = {s: i for i, s in enumerate(rank.AFTER_FLOP)}
    limped = (x[0] == "limp").to_numpy()
    raiser_first = limped | (x[1].map(at) < x[2].map(at)).to_numpy()
    return d.assign(pot=x[0].to_numpy(), seat=np.where(bettor_first, "first", "last"),
                    you=np.where(limped, "", np.where(bettor_first == raiser_first, "raised", "called")))


def checks(street):
    """How often he checks when nobody has bet yet: first to act (path ''), and behind a check (path 'x'). Named from the other player's side."""
    cols = ["actor", "date", "family", "line", "path", "action", "call_bb", "eff_bb", "cnt_players", "actor_type"]
    d = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(decisions.HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in ("family", "line", "path", "action", "actor_type"):
        d[c] = d[c].astype(str)
    d = d[(d["call_bb"] == 0) & d["path"].isin(["", "x"]) & (d["eff_bb"] >= bluffs.MIN_STACK) & (d["cnt_players"] >= bluffs.MIN_SEATS)
          & ~d["family"].str.startswith("hu_")]
    d = _who(d, (d["path"] == "x").to_numpy())                                           # he acts behind a check: the other player was first
    d["against"] = np.where(d["actor_type"].isin(decisions.WEAK), "weak players", np.where(d["actor_type"] == "reg", "regulars", "nits"))
    d = d[d["against"] != "nits"]
    return d.assign(check=(d["action"] == "x") * 1., half=rules.half(d["date"]))


def bets(street):
    """Every first bet of the street that someone answered, with its share of the pot (q), how big it was (z) and whether he called."""
    d = bluffs.spots(street)
    d = d[d["path"].isin(FIRST_BETS)].copy()
    base = d["pot_bb"] - d["risk"]                                                       # in the middle before the bet
    return d.assign(base=base, q=d["bb"] / base, z=d["risk"] / base, called=(d["action"] == "c") * 1., half=rules.half(d["date"]))


def _mean(d, by, col):
    """Mean of col per group with its standard error, one player's decisions kept together."""
    g = d.groupby(by, observed=True)[col]
    out = g.agg(n="size", m="mean").reset_index()
    miss = d[col] - g.transform("mean")
    per = miss.groupby([d[c] for c in by] + [d["actor"]], observed=True).sum() ** 2
    se = (per.groupby(level=list(range(len(by)))).sum() ** .5).rename("se").reset_index()
    out = out.merge(se, on=by)
    out["se"] /= out["n"]
    return out


def _lookup(table, keys, col, default=0.):
    """table[col] for each row of keys (a frame with the same key columns), default where the table has no such row."""
    k = list(keys.columns)
    return keys.merge(table[k + [col]].drop_duplicates(k), on=k, how="left")[col].fillna(default).to_numpy()


def _next_line(line, seat, street):
    """The line after this street when the bet was called (bc / xbc) or the street was checked through (xx)."""
    sep = "" if street == "flop" else "/"
    after = lambda path: line + sep + path
    return after(np.where(seat == "first", "bc", "xbc")), after("xx")


def street_value(street, b, c, later):
    """What the street is worth with nothing, per line and KEY, in shares of the pot: the best of checking and every bet size.
    b: first bets of this street, c: check rates on this street, later: the next street's value (None on the river).
    Returns (value per line, bet rows priced against checking)."""
    b = b.copy()
    if later is None:                                                                    # river: nothing left after the bet or the check
        b["after_call"], b["se_after"], b["check_value"], b["se_check"] = 0., 0., 0., 0.
    else:
        called_line, checked_line = _next_line(b["line"], b["seat"].to_numpy(), street)
        k = b[KEY].assign(line=called_line)
        b["after_call"], b["se_after"] = _lookup(later, k, "v"), _lookup(later, k, "se")
        k = b[KEY].assign(line=checked_line)
        v_checked, se_checked = _lookup(later, k, "v"), _lookup(later, k, "se")
        # first to act: he may bet behind the check, then the hand with nothing folds. Last to act: the street ends.
        behind = c[c["path"] == "x"]
        rate = _mean(behind, KEY + ["line"], "check")
        p = np.where(b["seat"] == "first", _lookup(rate.rename(columns={"m": "p"}), b[KEY + ["line"]], "p", 1.), 1.)
        b["check_value"], b["se_check"] = p * v_checked, p * se_checked
    # the bet: what it wins now, plus the next street in a pot 1 + 2z times as big when he calls
    b["gain"] = b["q"] + b["called"] * b["after_call"] * (1 + 2 * b["z"]) - b["check_value"]
    b["bet_value"] = b["q"] + b["called"] * b["after_call"] * (1 + 2 * b["z"])
    # the best size with enough bets, else all sizes together, else nothing known (0). A thin estimate shows in its range.
    sizes = _mean(b, KEY + ["line", "size"], "bet_value")
    sizes = sizes[sizes["n"] >= SIZE_N]
    best = sizes.sort_values("m", ascending=False).drop_duplicates(KEY + ["line"])[KEY + ["line", "m", "se"]]
    pooled = _mean(b, KEY + ["line"], "bet_value")
    pooled = pooled[pooled["n"] >= POOLED_N][KEY + ["line", "m", "se"]]
    best = pd.concat([best, pooled]).drop_duplicates(KEY + ["line"])
    checked = b.groupby(KEY + ["line"], observed=True)[["check_value", "se_check"]].first().reset_index()
    v = checked.merge(best, on=KEY + ["line"], how="outer").fillna({"check_value": 0., "se_check": 0.})
    bet_better = v["m"].fillna(-np.inf) > v["check_value"]
    v["v"] = np.where(bet_better, v["m"], v["check_value"]).clip(min=0)
    v["se"] = np.where(bet_better, v["se"], v["se_check"])
    # last to act he must check first for the hand to get a chance; first to act the choice is his own
    rate = _mean(c[c["path"] == ""], KEY + ["line"], "check")
    p = np.where(v["seat"] == "last", _lookup(rate.rename(columns={"m": "p"}), v[KEY + ["line"]], "p", 0.), 1.)
    v["v"], v["se"] = p * v["v"], p * v["se"]
    return v[KEY + ["line", "v", "se"]], b


def priced(half=None):
    """Flop and turn bets with nothing against checking, from the river back. half: 'odd', 'even' or None for all hands."""
    pick = (lambda d: d) if half is None else (lambda d: d[d["half"] == half])
    out, later = [], None
    for street in ("river", "turn", "flop"):
        later, b = street_value(street, pick(_bets[street]), pick(_checks[street]), later)
        if street != "river":
            b["giveup_bb"] = b["bb"]                                                     # bluffs.py's price: against giving up
            b["bb"] = b["gain"] * b["base"]
            b["extra_se"] = ((b["called"] * (1 + 2 * b["z"]) * b["se_after"]) ** 2 + b["se_check"] ** 2) ** .5 * b["base"]
            b["check_bb"] = b["check_value"] * b["base"]
            out.append(b.assign(street=street))
    return pd.concat(out, ignore_index=True)


_bets, _checks = {}, {}


def table():
    for s in ("river", "turn", "flop"):
        _bets[s], _checks[s] = bets(s), checks(s)
    d = priced()
    k = ["street"] + KEY + ["line", "path", "size"]
    t = _mean(d, k, "bb").rename(columns={"m": "bb"})
    extra = d.groupby(k, observed=True).agg(players=("actor", "nunique"), fold=("fold", "mean"), check_bb=("check_bb", "mean"),
                                            pct=("pct", "median"), extra_se=("extra_se", "mean"), giveup_bb=("giveup_bb", "mean")).reset_index()
    t = t.merge(extra, on=k)
    t = t[t["n"] >= rules.MIN_SHOW]
    t["se"] = (t["se"] ** 2 + t["extra_se"] ** 2) ** .5
    t["fold"] *= 100
    for h in ("odd", "even"):
        x = priced(h)
        t = t.merge(x.groupby(k, observed=True)["bb"].mean().rename(f"{h}_half").reset_index(), on=k, how="left")
    t["lo"], t["hi"] = t["bb"] - rules.Z * t["se"], t["bb"] + rules.Z * t["se"]
    q = bh(2 * norm.sf((t["bb"] / t["se"].where(t["se"] > 0)).abs().fillna(0)))
    same = np.sign(t["odd_half"]) == np.sign(t["even_half"])
    t["verdict"] = np.select([(q < rules.Q) & (t["bb"] > 0) & same, (q < rules.Q) & (t["bb"] < 0) & same], ["pays", "loses"], "not clear")
    t["words"] = [bluffs.words(r) for r in t.itertuples()]
    return t


def save():
    t = table()
    with sqlite3.connect(store.PATH) as c:
        t.to_sql("bluffs_vs_check", c, index=False, if_exists="replace")
    return t
