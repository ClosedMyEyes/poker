"""Search the discovery database. Every slice tried is counted and reported."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .modules import river
from .play import select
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


def evaluate(play, view, players, flt):
    rows = play.gains(select(view, flt))
    if rows.empty or not rows["is_occ"].any():
        return None
    return summarise(rows, player_hands(players, flt))


def stability(play, sub, sign):
    """Does the sign hold in older and newer hands, two random halves of the players, and each stake tier?
    Takes the rows of one slice. Cuts with under 100 occurrences are skipped."""
    old = sub["date"] <= sub["date"].median()
    half = sub["id_player"] % 2 == 0
    cuts = {"older": old, "newer": ~old, "players A": half, "players B": ~half}
    tiers = sorted(sub["stake_tier"].unique())
    if len(tiers) > 1:
        cuts.update({t: sub["stake_tier"] == t for t in tiers})
    out = {}
    for k, m in cuts.items():
        rows = play.gains(sub[m])
        if len(rows) and rows["is_occ"].sum() >= 100:
            out[k] = bool(np.sign(rows["value"].sum()) == sign)
    return out


def scan(name, h, players, depth=2, min_n=300):
    """All slices up to `depth` dimensions deep. q is the false discovery rate over the whole scan."""
    _, play = get_play(name)
    view = play.view(h)
    for d in play.dims:
        view[d] = view[d].astype("category")
    codes = {d: view[d].cat.codes.to_numpy() for d in play.dims}
    if play.rowwise:                      # gains can be computed once and cut up
        view = play.gains(view)
        codes = {d: view[d].cat.codes.to_numpy() for d in play.dims}
    hands = {(): player_hands(players, {})}
    res = []
    for k in range(depth + 1):
        for ds in combinations(play.dims, k):
            sizes = view.groupby(list(ds), observed=True).size() if ds else pd.Series({(): len(view)})
            for key in sizes.index[sizes >= min_n]:
                key = key if isinstance(key, tuple) else (key,)
                flt = {d: [v] for d, v in zip(ds, key)}
                mask = np.ones(len(view), bool)
                for d, v in zip(ds, key):
                    mask &= codes[d] == view[d].cat.categories.get_loc(v)
                sub = view[mask]
                rows = sub if play.rowwise else play.gains(sub)
                if not len(rows) or rows["is_occ"].sum() < min_n:
                    continue
                tier = tuple(flt.get("stake_tier", ()))
                if tier not in hands:
                    hands[tier] = player_hands(players, flt)
                res.append({"slice": " & ".join(f"{d}={v}" for d, v in zip(ds, key)) or "ALL", "_mask": mask,
                            **summarise(rows, hands[tier])})
    t = pd.DataFrame(res)
    if t.empty:
        return t
    t["q"], t["slices_tested"] = bh(t["p"]), len(t)
    stab = [stability(play, view[r["_mask"]], np.sign(r["bb100"])) if r["q"] < 0.05 else {} for _, r in t.iterrows()]
    t["stable"] = [f"{sum(s.values())}/{len(s)}" if s else "" for s in stab]
    return t.sort_values("bb100", ascending=False).drop(columns="_mask").reset_index(drop=True)


def compare(name, h, players, by, flt):
    """One row per value of `by`, and a test of whether the gain really differs between them.
    For stakes each row is per 100 hands at that stake. For anything else rows share one denominator."""
    _, play = get_play(name)
    view = select(play.view(h), flt)
    res = []
    for v in sorted(view[by].dropna().unique()):
        rows = play.gains(view[view[by] == v])
        if len(rows) and rows["is_occ"].any():
            den = {**flt, by: [v]} if by in ("stake", "stake_tier") else flt
            res.append({by: v, **summarise(rows, player_hands(players, den))})
    t = pd.DataFrame(res)
    w = 1 / t["se_occ"] ** 2
    ok = np.isfinite(w)
    mean = (t["gain_per_occ_bb"] * w)[ok].sum() / w[ok].sum()
    q = ((t["gain_per_occ_bb"] - mean) ** 2 * w)[ok].sum()
    return t, float(chi2.sf(q, max(ok.sum() - 1, 1)))
