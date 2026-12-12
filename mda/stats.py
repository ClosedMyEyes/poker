"""Turn per-occurrence gains into bb/100 with honest uncertainty.

A module hands over rows with
  id_player  the population player whose habit is exploited (errors are clustered on this)
  value      contribution to the total gain, in bb
  infl       influence of the row on that total (equals value when the gain is observed directly)
  is_occ     True for rows that are an occurrence of the spot
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarise(rows, player_hands, level=0.95):
    """bb/100 = total gain / player-hands dealt x 100, with a player-clustered interval."""
    n = int(rows["is_occ"].sum())
    total = rows["value"].sum()
    per_player = rows.groupby("id_player")["infl"].sum()
    g = len(per_player)
    se = math.sqrt((per_player ** 2).sum() * g / (g - 1)) if g > 1 else np.nan
    # Share of the variance that comes from the single most influential player
    top = (per_player ** 2).max() / (per_player ** 2).sum() if se and se > 0 else np.nan
    z = total / se if se and se > 0 else np.nan
    # Error of the gain per occurrence: same idea, but the number of occurrences is taken as given
    occ = rows["is_occ"].groupby(rows["id_player"]).sum()
    se_occ = math.sqrt(((per_player - occ * total / n) ** 2).sum() * g / (g - 1)) / n if g > 1 and n else np.nan
    k, q = 100 / player_hands, norm.ppf(0.5 + level / 2)
    return {"n": n, "players": g, "per_100": n * k, "gain_per_occ_bb": total / n if n else np.nan, "se_occ": se_occ,
            "bb100": total * k, "lo": (total - q * se) * k, "hi": (total + q * se) * k,
            "se100": se * k, "z": z, "p": 2 * norm.sf(abs(z)), "top_player_share": top}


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
