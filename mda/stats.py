"""Turn per-hand gains into bb/100 with honest uncertainty. bb/100 is per 100 times the exact spot comes up.

A play hands over one row per hand it used, with
  villain, hero  the two players (errors are clustered on both)
  value          contribution to the total gain, in bb
  is_occ         True for rows that are an occurrence of the spot
  times          only when the occurrences themselves stay hidden: how often the spot came up, estimated. is_occ then
                 marks the hands that show what it is worth
  noise          only when something behind every value was learned from these rows: how much this row moved it, in bb.
                 Counts in the range, not in the gain
  per_point      modelled plays only: bb lost if villain folded one percentage point less
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student


def _spread(x, groups):
    """Variance of sum(x) when rows sharing a villain or a hero move together, and the number of players
    it effectively rests on. One big regular can make 5,000 hands worth only a handful of players."""
    sums = [np.bincount(g, weights=x) for g in groups]
    squares = [(s ** 2).sum() for s in sums]
    var = max(sum(squares) - (x ** 2).sum(), *squares)
    eff = min((q ** 2 / (s ** 4).sum() if q > 0 else 1.0) for s, q in zip(sums, squares))
    return var, eff


def summarise(rows, player_hands, level=0.95):
    """bb100, lo, hi and se100 are per 100 times the spot comes up. A rare spot is not marked down for being rare.
    For context, per_100 is how often it comes up in 100 hands dealt, and dealt100 is the gain per 100 hands dealt."""
    value, occ = rows["value"].to_numpy(float), rows["is_occ"].to_numpy(bool)
    groups = [pd.factorize(rows[c])[0] for c in ("villain", "hero")]
    times = rows["times"].to_numpy(float) if "times" in rows else occ.astype(float)
    n, total, spots = int(occ.sum()), value.sum(), times.sum()
    noise = rows["noise"].to_numpy(float) if "noise" in rows else 0
    per_occ = total / spots if spots > 0 else np.nan
    var, eff = _spread(value + noise - times * (per_occ if spots > 0 else 0), groups)
    se, df = math.sqrt(var) / spots if spots > 0 else np.nan, max(eff - 1, 1)
    k, q = 100 / player_hands, student.ppf(0.5 + level / 2, df)
    z = per_occ / se if se > 0 else np.nan
    var, eff_all = _spread(value + noise, groups)
    wide = student.ppf(0.5 + level / 2, max(eff_all - 1, 1)) * math.sqrt(var)
    out = {"n": n, "players": int(rows["villain"].nunique()), "eff_players": eff, "gain_per_occ_bb": per_occ, "se_occ": se,
           "bb100": 100 * per_occ, "lo": 100 * (per_occ - q * se), "hi": 100 * (per_occ + q * se), "se100": 100 * se, "df": df,
           "p": 2 * student.sf(abs(z), df), "per_100": spots * k, "dealt100": total * k, "dealt_lo": (total - wide) * k, "dealt_hi": (total + wide) * k}
    if "per_point" in rows:
        out["margin_pts"] = total / rows["per_point"].sum()
    return out


def one_sided(r, sign):
    """Chance of a result this good for the claim if it were worth nothing."""
    return float(student.sf(sign * r["bb100"] / r["se100"], r["df"])) if r["se100"] > 0 else 1.0


def bh(p):
    """Benjamini-Hochberg q-values (false discovery rate)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok):
        o = ok[np.argsort(p[ok])]
        q = p[o] * len(o) / np.arange(1, len(o) + 1)
        out[o] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
    return out


def look_alpha(look, alpha=0.05):
    """The holdout keeps growing, so each claim may be tested more than once. Look k spends
    alpha / (k(k+1)); over any number of looks that adds up to alpha."""
    return alpha / (look * (look + 1))


def power(effect100, se100, n_have, n_then, alpha):
    """Chance a one-sided test passes with n_then occurrences, given the standard error at n_have."""
    if not n_then or not se100:
        return 0.0
    return float(norm.sf(norm.isf(alpha) - effect100 / (se100 * math.sqrt(n_have / n_then))))
