"""Turn per-hand gains into bb/100 with honest uncertainty.

A play hands over one row per hand it used, with
  villain, hero  the two players (errors are clustered on both)
  value          contribution to the total gain, in bb
  is_occ         True for rows that are an occurrence of the spot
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
    """bb/100 = total gain / hands dealt x 100."""
    value, occ = rows["value"].to_numpy(float), rows["is_occ"].to_numpy(bool)
    groups = [pd.factorize(rows[c])[0] for c in ("villain", "hero")]
    n, total = int(occ.sum()), value.sum()
    var, eff = _spread(value, groups)
    se, df = math.sqrt(var), max(eff - 1, 1)
    per_occ = total / n if n else np.nan
    se_occ = math.sqrt(_spread(value - np.where(occ, per_occ, 0), groups)[0]) / n if n else np.nan
    k, q = 100 / player_hands, student.ppf(0.5 + level / 2, df)
    z = total / se if se > 0 else np.nan
    out = {"n": n, "players": int(rows["villain"].nunique()), "eff_players": eff, "per_100": n * k,
           "gain_per_occ_bb": per_occ, "se_occ": se_occ, "bb100": total * k, "lo": (total - q * se) * k,
           "hi": (total + q * se) * k, "se100": se * k, "df": df, "p": 2 * student.sf(abs(z), df)}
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
