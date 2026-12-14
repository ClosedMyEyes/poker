"""Four checks on what the betting plays assume: that in matching spots villain holds the same hands whether hero bets
or checks, so that extra bets would get the same answers as the bets the pool already makes.

    python -m mda.modules.river_checks

nuts      Nobody folds the best hands. So for those the chance to call or raise has to come out at 100%. It would not
          if players picked their bets using something the hand history does not show.
called    Bets that were made and called show both hands. With the same hand in the same spot, how often was the bettor
          ahead, and how often did the price expect it? It would differ if the price had the wrong hands calling.
bettors   Some players bet the river far more often than others. If extra bets really win money, those players win
          more in the same spots. Uses only money won: no cards and no fold rates.
repeats   Do villains fold less to players who make this bet all the time?
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import db
from ..answers import _cross, _people
from ..deal import KINDS, OWN
from ..matching import features
from .river import PCT, SPOT, _hero_terms, answers, checked_to_ip


def nuts(h, seat="ip", top=0.1):
    """How often villains go on with the best hands on the board, by the same count that prices the bets."""
    out = []
    for size in PCT:
        a = answers(h, size, seat)
        best = (a.v["villain_pct"] > 1 - top).to_numpy()
        on = np.where(best & a.known & a.bet, a.weight * a.back * (a.called + a.raised / a.seen), 0)
        for pool in ("everyone", "reg", "unknown", "loose_passive", "fish"):
            g = np.ones(len(a.v), bool) if pool == "everyone" else (a.v["villain_pool"] == pool).to_numpy()
            n, share = a.many[g & best & a.check].sum(), a.weight[g & a.bet].sum() / a.many[g & a.check].sum()
            by_villain = np.bincount(np.unique(a.v["villain"], return_inverse=True)[1], weights=on * g)
            out.append({"seat": seat, "size": size, "villain": pool, "seen_when_checked": int((g & best & a.check).sum()), "seen_going_on": int((on * g > 0).sum()),
                        "goes_on": on[g].sum() / n / share, "se": np.sqrt((by_villain ** 2).sum()) / n / share})
    return pd.DataFrame(out)


def called(h, size, seat="ip", pools=("everyone", "reg", "unknown")):
    """How often hero was ahead when a bet of this size got called: the bets that were made against what the price expects.

    Bets are made with better hands and in other spots than checks, so the checked hands are matched to the bets in two
    ways at once: by a model of who is ahead and by weights. The comparison is right if either of them is."""
    a = answers(h, size, seat)
    v, out = a.v, []
    score = np.where(v["hero_won"] & v["villain_won"], 0.5, v["hero_won"].astype(float))
    x = a.spot.join(v[[f"hero_{c}" for c in OWN]].astype(float))
    # Out of position hero's hand is only known after villain checks back. Those villain hands are weaker than all the hands
    # villain holds there, so each one also stands for hands like it that bet instead.
    back = a._chance(a.hand, a.check & v["hero_class"].notna().to_numpy(), a.check).clip(0.05, 1)
    for hand in KINDS:
        kind = (v["hero_hand"] == hand).to_numpy()
        bets, checks = kind & a.called & a.known, kind & a.check & (a.call > 0)
        rows, calls = bets | checks, np.where(bets, 1.0, a.call * a.many / back)
        price = _cross(HistGradientBoostingRegressor, x, score, checks, a.fold, a.cats, calls)
        share = _cross(HistGradientBoostingClassifier, x, bets, rows, a.fold, a.cats, calls).clip(0.01, 0.99)
        match = np.where(checks, calls * share / (1 - share), 0)
        for pool in pools:
            g = rows & (True if pool == "everyone" else (v["villain_pool"] == pool).to_numpy())
            b, c, w = g & bets, g & checks, match[g & checks]
            fix = (w * (score - price)[c]).sum() / w.sum()
            real, gap = score[b].mean(), (score - price)[b].mean() - fix
            se = np.sqrt((score - price)[b].var() / b.sum() + ((w * ((score - price)[c] - fix)) ** 2).sum() / w.sum() ** 2)
            swing = (a.call * (v["if_win"] - v["if_lose"])).to_numpy()[c].mean()
            out.append({"seat": seat, "size": size, "hand": hand, "villain": pool, "n": int(b.sum()), "price": real - gap, "real": real, "gap": gap, "se": se,
                        "price_too_high_bb": -gap * swing})
    return pd.DataFrame(out)


def decisions(h, seat="ip"):
    """Every river where hero could bet first, what hero bet, if anything, and what the river won hero in pots."""
    v, mine = checked_to_ip(h), True
    if seat == "oop":                                                            # hero bet, or checked and villain had the last word
        bets, checks = _hero_terms(h[~h["actor_ip"]], "opp"), _hero_terms(h[h["actor_ip"]], "actor")
        v, mine = pd.concat([bets, checks], ignore_index=True), np.arange(len(h)) < len(bets)
    net, bet, ahead = v["pot_bb"] - v["rake_bb"], v["bet_bb"].fillna(0), v["hero_won"].astype(bool)
    chop = ahead & v["villain_won"].astype(bool)
    quiet, called = (np.where(chop, net / 2, np.where(ahead, net + x, -x)) for x in (0, bet))
    won = np.where(~v["bet"], quiet, np.where(v["response"] == "F", np.where(mine, net, 0), called)) / v["pot_bb"]
    return v.assign(won=won, bet=v["bet"] & mine, size=v["size"].where(v["bet"] & mine)).reset_index(drop=True)


def bettors(h, seat="ip", min_spots=30):
    """What one more overbet, and one more smaller bet, is worth in pots, from how much money players win who make
    them often or rarely in the same spots."""
    v = decisions(h, seat)
    pot, bet, won = v["pot_bb"], v["bet"], v["won"]
    spot = v.assign(pot_band=pd.cut(pot, [0, 4, 6, 9, 12, 17, 25, 40, 1e9], labels=False),
                    spr_band=pd.cut(v["spr"], [-1, 0.4, 0.8, 1.5, 3, 6, 1e9], labels=False)).groupby(
        ["stake", "pot_type", "line", "texture", "pot_band", "spr_band", "villain_pool"]).ngroup()
    big = bet & v["size"].isin(["overbet", "huge"])
    kinds, out = ["overbet", "smaller"], []
    for villain, sel in (("everyone", v["spr"] > 1.2), ("reg", (v["spr"] > 1.2) & (v["villain_pool"] == "reg"))):
        d = pd.DataFrame({"hero": v["hero"], "won": won, "spot": spot, "overbet": big.astype(float), "smaller": (bet & ~big).astype(float)})[sel]
        d[["won", *kinds]] -= d.groupby("spot")[["won", *kinds]].transform("mean")       # against the average of identical spots
        n = d.groupby("hero")["won"].transform("size")
        habit = pd.DataFrame({c: (d.groupby("hero")[c].transform("sum") - d[c]) / (n - 1 + 20) for c in kinds})[n >= min_spots]       # in all other spots
        d = d[n >= min_spots]
        z, x, y = (t - t.mean(0) for t in (habit.to_numpy(), d[kinds].to_numpy(), d["won"].to_numpy()))
        inv = np.linalg.inv(z.T @ x)
        worth = inv @ (z.T @ y)
        err = pd.DataFrame(z * (y - x @ worth)[:, None]).groupby(d["hero"].to_numpy()).sum().to_numpy()
        se = np.sqrt(np.diag(inv @ (err.T @ err) @ inv.T))
        out += [{"seat": seat, "villain": villain, "one_more": c, "players": d["hero"].nunique(), "spots": len(d), "worth_pots": w, "se": s} for c, w, s in zip(kinds, worth, se)]
    return pd.DataFrame(out)


def repeats(h, seat="ip", min_spots=50):
    """Folds against regulars who make this bet rarely or often in their other hands, next to what the spot predicts."""
    v, out = decisions(h, seat), []
    half = v["id_hand"] % 2
    for size in PCT:
        act = v["bet"] & (v["size"] == size)
        other = act.groupby([v["hero"], half]).agg(["sum", "size"])
        q = v[act].assign(frac=lambda x: x["bet_bb"] / x["pot_bb"], folds=lambda x: x["response"] == "F").reset_index(drop=True)
        o = other.reindex(pd.MultiIndex.from_arrays([q["hero"], 1 - q["id_hand"] % 2])).fillna(0)
        n, rate = o["size"].to_numpy(), (o["sum"].to_numpy() + 20 * act.mean()) / (o["size"].to_numpy() + 20)
        x, cats = features(q, [c for c in SPOT if c != "hero_pool"] + ["frac"])
        usual = _cross(HistGradientBoostingClassifier, x, q["folds"].to_numpy(), np.ones(len(q), bool), _people(q.assign(villain=q["hero"])), list(x.columns[cats]))
        q = q.assign(rate=rate, gap=q["folds"] - usual)[(n >= min_spots) & (q["hero_pool"] == "reg")]
        for name, g in q.groupby(pd.qcut(q["rate"].rank(method="first"), 4, labels=["rarely", "less", "more", "often"]), observed=True):
            err = (g["gap"] - g["gap"].mean()).groupby(g["hero"]).sum()
            out.append({"seat": seat, "size": size, "bettor_does_it": name, "share": g["rate"].mean(), "players": g["hero"].nunique(), "n": len(g),
                        "fold": g["folds"].mean(), "against_expected": g["gap"].mean(), "se": np.sqrt((err ** 2).sum()) / len(g)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    h = db.load("discovery", "river")
    show = lambda t: print(t.round(3).to_string(index=False), "\n", flush=True)
    for seat in ("ip", "oop"):
        show(bettors(h, seat))
        show(repeats(h, seat))
        show(nuts(h, seat))
        show(pd.concat([called(h, size, seat) for size in PCT]))
