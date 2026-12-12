"""Would villains fold less to the extra bluffs than to the bets the pool already makes?

The bluff_ip plays use the fold rate against every bet of that size, and many of those bets were
value hands. This re-estimates the fold rate for exactly the hands that were checked back with air:

  * a river check-back always shows both hands, so what villain holds when hero has air is known;
  * villain cannot see hero's cards, so how often a given villain hand calls does not depend on them;
  * called bets show both hands. Bets that were folded to or raised do not, so expectation
    maximisation splits those over the hands villain could have had.

    python -m mda.modules.river_blockers [medium]
"""
import sys

import numpy as np
import pandas as pd

from .. import db
from .river import checked_to_ip

VILLAIN = {"air_nothing": 0, "air_missed_draw": 1, "weak_pair": 2, "second_pair": 3, "top_pair": 4, "overpair": 4,
           "two_pair": 5}                # trips or better: 6
HERO = {"air": 0, "weak_pair": 1, "top_pair_overpair": 2, "two_pair": 3, "trips_plus": 4}
STRONG = [5, 6]                          # the hands that raise


def _codes(v):
    cls = v["villain_class"]
    return v.assign(vc=cls.map(VILLAIN).mask(cls.notna() & ~cls.isin(VILLAIN), 6), hc=v["hero_tier"].map(HERO))


def _count(rows, start=0.0):
    m = np.full((5, 7), start)
    np.add.at(m, (rows["hc"].astype(int), rows["vc"].astype(int)), 1)
    return m


def fold_vs_air(v, size="medium", steps=2000):
    """One line of play: fold rate against all bets, and against the air hands that were checked back."""
    v = _codes(v)
    known = v["hc"].notna() & v["vc"].notna()
    checks, bets = v[~v["bet"] & known], v[v["bet"] & (v["size"] == size)]
    holds = _count(checks, 0.5)
    holds /= holds.sum(1, keepdims=True)                          # P(villain hand | hero hand)
    called = _count(bets[(bets["response"] == "C") & known.reindex(bets.index)])
    n, raised = len(bets), (bets["response"] == "R").mean()
    hidden = n - called.sum()
    call, hero = np.full(7, 0.4), np.full(5, n / 5)               # P(call | villain hand), bets per hero hand
    for _ in range(steps):
        miss = hero[:, None] * holds * (1 - call)
        miss *= hidden / miss.sum()
        hero, call = called.sum(1) + miss.sum(1), called.sum(0) / (called.sum(0) + miss.sum(0))
    mix = hero @ holds / hero.sum()
    raise_air = raised * holds[0, STRONG].sum() / mix[STRONG].sum()
    air = holds[0]
    return {"bets": n, "air_checks": int((checks["hc"] == 0).sum()), "fold_all_bets": (bets["response"] == "F").mean(),
            "fold_vs_air": 1 - air @ call - raise_air, "villain_no_pair": air[0] + air[1],
            "villain_weak_or_2nd_pair": air[2] + air[3], "villain_top_pair_plus": air[4:].sum()}


def table(h, size="medium", by=("stake_tier", "line"), min_bets=500):
    out = []
    for key, g in checked_to_ip(h).groupby(list(by)):
        if (g["bet"] & (g["size"] == size)).sum() >= min_bets:
            out.append({**dict(zip(by, key)), **fold_vs_air(g, size)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(table(db.load("discovery", "river"), *(sys.argv[1:2] or ["medium"])).round(3).to_string(index=False))
