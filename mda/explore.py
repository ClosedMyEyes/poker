"""Search the discovery database. Every slice tried is counted and reported."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .modules import river
from .play import seat, select
from .players import player_hands
from .stats import bh, summarise

MODULES = {"river": river}


def get_play(name):
    """'river.fold_one_pair' -> (module, Play)"""
    mod, _, play = name.partition(".")
    if mod not in MODULES or play not in MODULES[mod].PLAYS:
        known = [f"{m}.{p}" for m, x in MODULES.items() for p in x.PLAYS]
        raise SystemExit(f"Unknown play {name}. Available: {', '.join(known)}")
    return MODULES[mod], MODULES[mod].PLAYS[play]


def evaluate(rows, players, flt, who="reg"):
    """Gain of one slice of scored rows, per 100 times the spot comes up for the kind of player in hero's seat."""
    rows = seat(select(rows, flt), who)
    if rows.empty or not rows["is_occ"].any():
        return None
    return summarise(rows, player_hands(players, flt, who))


def stability(rows, sign):
    """Does the sign hold in older and newer hands, two random halves of the villains, and each stake tier?
    Cuts with under 100 occurrences are skipped."""
    old = rows["date"] <= rows["date"].median()
    half = rows["villain"] % 2 == 0
    cuts = {"older": old, "newer": ~old, "players A": half, "players B": ~half}
    tiers = sorted(rows["stake_tier"].unique())
    if len(tiers) > 1:
        cuts.update({t: rows["stake_tier"] == t for t in tiers})
    return {k: bool(np.sign(rows.loc[m, "value"].sum()) == sign)
            for k, m in cuts.items() if rows.loc[m, "is_occ"].sum() >= 100}


def slices(rows, dims, depth, min_n):
    """(filter, rows) for every combination of up to `depth` dimensions with at least min_n occurrences."""
    code = {d: rows[d].astype("category").cat for d in dims}
    occ = rows["is_occ"].to_numpy(bool)
    for k in range(depth + 1):
        for ds in combinations(dims, k):
            if not ds:
                groups = {(): np.arange(len(rows))}
            else:
                groups = rows.groupby([code[d].codes.to_numpy() for d in ds]).indices
            for key, idx in groups.items():
                key = key if isinstance(key, tuple) else (key,)
                if min(key, default=0) >= 0 and occ[idx].sum() >= min_n:
                    yield {d: [code[d].categories[c]] for d, c in zip(ds, key)}, rows.iloc[idx]


def scan(play, rows, players, who="reg", depth=2, min_n=300):
    """All slices up to `depth` dimensions deep. q is the false discovery rate over the whole scan."""
    hands, res, kept = {}, [], []
    for flt, sub in slices(seat(rows, who), play.dims, depth, min_n):
        tier = tuple(flt.get("stake_tier", ()))
        if tier not in hands:
            hands[tier] = player_hands(players, flt, who)
        res.append({"slice": " & ".join(f"{d}={v[0]}" for d, v in flt.items()) or "ALL", "filter": flt,
                    **summarise(sub, hands[tier])})
        kept.append(sub)
    t = pd.DataFrame(res)
    if t.empty:
        return t
    t["q"], t["slices_tested"] = bh(t["p"]), len(t)
    stab = [stability(sub, np.sign(b)) if q < 0.05 else {} for sub, b, q in zip(kept, t["bb100"], t["q"])]
    t["stable"] = [f"{sum(s.values())}/{len(s)}" if s else "" for s in stab]
    return t.sort_values("lo", ascending=False).reset_index(drop=True)                # by what can be counted on


def compare(rows, players, by, flt, who="reg"):
    """One row per value of `by`, and a test of whether the gain really differs between them.
    How often the spot comes up is per 100 hands dealt to that stake or hero pool. For anything else rows share one denominator."""
    rows, res = select(rows, flt), []
    for v in sorted(rows[by].dropna().unique()):
        w = v if by == "hero_pool" else who
        sub = seat(rows[rows[by] == v], w)
        if sub["is_occ"].sum() > 1:
            den = {**flt, by: [v]} if by in ("stake", "stake_tier") else flt
            res.append({by: v, **summarise(sub, player_hands(players, den, w))})
    t = pd.DataFrame(res)
    w = 1 / t["se_occ"] ** 2
    ok = np.isfinite(w)
    mean = (t["gain_per_occ_bb"] * w)[ok].sum() / w[ok].sum()
    q = ((t["gain_per_occ_bb"] - mean) ** 2 * w)[ok].sum()
    return t, float(chi2.sf(q, max(ok.sum() - 1, 1)))
