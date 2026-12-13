"""Two checks on the assumption behind the bluffing plays: that villains fold to extra bluffs as often as
they fold to the bets the pool already makes.

    python -m mda.modules.river_checks

cards     Villain cannot see hero's hand, so the only way it changes the fold rate is through the cards it
          takes out of the deck. Every possible villain hand is dealt on real boards to measure that.
bettors   Some players bet far more often than others when checked to. If extra bets really win money, those
          players win more in the same spots. Uses only money won: no cards and no fold rates.
"""
from itertools import combinations
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .. import db
from ..cards import CLASS_ORDER, classify, decode
from .river import checked_to_ip

IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
K = len(CLASS_ORDER)
HOLE = ["hero_card1", "hero_card2", "villain_card1", "villain_card2"]
DECK = [f"card_{i}" for i in range(1, 6)]


def _combos(board):
    """All 1,081 hands possible on a board, with their class."""
    cards = [x for x in range(1, 53) if x not in board]
    table = [decode(x) for x in board]
    pairs = np.array(list(combinations(cards, 2)), np.int8)
    return pairs, np.array([IDX[classify(decode(a), decode(b), table)] for a, b in pairs.tolist()], np.int8)


def _held(classes, deals, dead):
    """How often a hand of each class is held, given that the cards allow it."""
    room = sum(np.bincount(c[~np.isin(p, d).any(1)], minlength=K) for (p, c), d in zip(deals, dead))
    return np.bincount(classes.map(IDX), minlength=K) / np.maximum(room, 1)


def cards(h, raw, size="medium", n=2000, workers=3):
    """Points by which villains call more often against hero's checked-back air than against the hands the pool bets."""
    v = checked_to_ip(h)
    seen = raw.set_index(["id_hand", "id_player"])[["holecard_1", "holecard_2"]]
    for who in ("hero", "villain"):
        v[[f"{who}_card1", f"{who}_card2"]] = seen.reindex(pd.MultiIndex.from_arrays([v["id_hand"], v[who]])).to_numpy()
    v = v.merge(raw.drop_duplicates("id_hand")[["id_hand", *DECK]], on="id_hand")
    out = []
    for name, lines in {"x/x, x/x": ["xx-xx"], "hero bet, x/x": ["hero-xx"], "villain bet once or twice": ["villain-xx", "xx-villain", "villain-villain"],
                        "hero bet the turn": ["xx-hero", "hero-hero"]}.items():
        g = v[v["line"].isin(lines)]
        bets = g[g["bet"] & (g["size"] == size)]
        known = g["hero_class"].notna() & g["villain_class"].notna()
        sets = {"air": g[~g["bet"] & known & (g["hero_tier"] == "air")], "bets": bets,
                "called": bets[(bets["response"] == "C") & known.reindex(bets.index)]}
        s = {k: x.sample(min(n, len(x)), random_state=0) for k, x in sets.items()}
        with Pool(workers) as pool:
            deals = {k: pool.map(_combos, x[DECK].astype(int).to_numpy().tolist(), chunksize=50) for k, x in s.items()}
        air, called = s["air"], s["called"]
        villain = _held(air["villain_class"], deals["air"], air[HOLE[:2]].to_numpy())
        hero = _held(called["hero_class"], deals["called"], called[HOLE[2:]].to_numpy())
        behind = np.mean([x / x.sum() for x in (np.bincount(c, minlength=K) * villain for _, c in deals["bets"])], axis=0)
        called_share = np.bincount(sets["called"]["villain_class"].map(IDX), minlength=K) / len(bets)
        call = np.minimum(called_share / np.maximum(behind, 1e-9), 1)          # how often each class calls
        diff = []
        for (pairs, cls), mine in zip(deals["air"], air[HOLE[:2]].to_numpy()):
            w, wc = villain[cls], (villain * call)[cls]
            per, perc = np.zeros(53), np.zeros(53)
            for j in (0, 1):
                np.add.at(per, pairs[:, j], w)
                np.add.at(perc, pairs[:, j], wc)
            rate = ((wc.sum() - perc[pairs].sum(1) + wc) / (w.sum() - per[pairs].sum(1) + w))      # call rate against each hero hand
            me = (pairs == np.sort(mine)).all(1)
            diff.append(100 * (rate[me][0] - np.average(rate, weights=hero[cls])))
        out.append({"line": name, "air_checks": len(sets["air"]), "bets": len(bets), "calls_more_pts": np.average(diff, weights=air["pot_bb"])})
    return pd.DataFrame(out)


def bettors(h, min_spots=30):
    """What one more bet is worth, in pots, from how much money frequent and rare bettors win in the same spots."""
    v = checked_to_ip(h).reset_index(drop=True)
    pot, bet, net = v["pot_bb"], v["bet"], v["pot_bb"] - v["rake_bb"]
    ahead = v["hero_won"].astype(bool)
    chop = ahead & v["villain_won"].astype(bool)
    shown = np.where(chop, net / 2, np.where(ahead, net + v["bet_bb"], -v["bet_bb"]))
    won = np.where(~bet, np.where(chop, net / 2, np.where(ahead, net, 0)), np.where(v["response"] == "F", net, shown)) / pot
    spot = v.assign(pot_band=pd.cut(pot, [0, 4, 6, 9, 12, 17, 25, 40, 1e9], labels=False),
                    spr_band=pd.cut(v["spr"], [-1, 0.4, 0.8, 1.5, 3, 6, 1e9], labels=False)).groupby(
        ["stake", "pot_type", "line", "texture", "pot_band", "spr_band"]).ngroup()
    d = pd.DataFrame({"hero": v["hero"], "won": won, "bet": bet.astype(float), "spot": spot})
    d[["won", "bet"]] -= d.groupby("spot")[["won", "bet"]].transform("mean")             # against the average of identical spots
    n, total = (d.groupby("hero")["bet"].transform(f) for f in ("size", "sum"))
    d = d.assign(habit=(total - d["bet"]) / (n - 1 + 20))[n >= min_spots]                # hero's habit in all other spots
    d[["won", "bet", "habit"]] -= d[["won", "bet", "habit"]].mean()
    worth = (d["habit"] * d["won"]).sum() / (d["habit"] * d["bet"]).sum()
    err = (d["habit"] * (d["won"] - worth * d["bet"])).groupby(d["hero"]).sum()
    se = np.sqrt((err ** 2).sum()) / abs((d["habit"] * d["bet"]).sum())
    return {"players": d["hero"].nunique(), "spots": len(d), "worth_pots": worth, "se": se}


if __name__ == "__main__":
    h, raw = db.load("discovery", "river"), db.raw("discovery", "river")
    print(cards(h, raw).round(2).to_string(index=False))
    r = bettors(h)
    print(f"One more bet when checked to is worth {r['worth_pots']:+.3f} pots (standard error {r['se']:.3f}), "
          f"from {r['players']:,} players and {r['spots']:,} spots")
