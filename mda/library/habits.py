"""Player statistics such as W$SD, as a filter for any spot in the library.

A statistic is (how often the player did it) / (how often they could). The hand being looked at is always left out of it, otherwise
"players with a high W$SD win more at showdown" would be true by construction. Small samples are pulled towards the average player:
with 8 showdowns a W$SD of 75% says very little, so it counts as only a little above average.

    d = habits.add(decisions.load("river", ...), "wsd", of="villain")        # adds villain_wsd (%) and villain_wsd_n
    d = habits.split(d, "wsd", of="villain")                                 # adds villain_wsd_is: low / average / high / not enough hands

Adding a statistic is one line in STATS.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import copy

# name: (what it says, when it counts as a chance, when it counts as a hit), on one row per player dealt in
STATS = {
    "vpip": ("puts money in before the flop by choice", lambda s: pd.Series(True, s.index), lambda s: s["called_or_raised"]),
    "wtsd": ("goes to showdown after seeing the flop", lambda s: s["flg_f_saw"], lambda s: s["flg_showdown"]),
    "wsd": ("wins at showdown (W$SD)", lambda s: s["flg_showdown"], lambda s: s["flg_won_hand"]),
    "wwsf": ("wins the hand after seeing the flop", lambda s: s["flg_f_saw"], lambda s: s["flg_won_hand"]),
}
MIN = {"vpip": 100, "wtsd": 50, "wsd": 30, "wwsf": 50}                       # chances needed before a player gets a label


@lru_cache(maxsize=1)
def _seats():
    """One row per player dealt in, with the flags the statistics need."""
    acts = {int(k): v for k, v in copy.state()["actions"].items()}
    paid = {k for k, v in acts.items() if "C" in v or "R" in v}
    out = []
    for f in copy.files("seats"):
        s = pd.read_parquet(f, columns=["id_hand", "id_player", "id_action_p", "flg_f_saw", "flg_showdown", "flg_won_hand"])
        s["called_or_raised"] = s.pop("id_action_p").isin(paid)
        out.append(s)
    return pd.concat(out, ignore_index=True)


def totals(stat):
    """Chances and hits per player, and the average player and how far real players spread around them."""
    path = copy.HOME / f"habits_{stat}.parquet"
    if path.exists() and path.stat().st_mtime > (copy.COPY / "state.json").stat().st_mtime:
        return pd.read_parquet(path)
    s = _seats()
    could = STATS[stat][1](s).astype(bool)
    s = s[could].assign(hit=STATS[stat][2](s[could]).astype(bool))
    t = s.groupby("id_player")["hit"].agg(n="size", hits="sum").reset_index()
    t.to_parquet(path)
    return t


def prior(t, least=30):
    """Average rate, and how many chances the average is worth: the more alike players really are, the more it weighs."""
    x = t[t["n"] >= least]
    p = x["hits"] / x["n"]
    mean = x["hits"].sum() / x["n"].sum()
    spread = max(np.average((p - mean) ** 2, weights=x["n"]) - mean * (1 - mean) * len(x) / x["n"].sum(), 1e-6)
    return float(mean), float(mean * (1 - mean) / spread - 1)


def add(d, stat, of="villain"):
    """The statistic of the actor or the villain, without the hand itself, pulled towards the average by sample."""
    t = totals(stat)
    mean, weight = prior(t)
    flags = _seats_of(d["id_hand"])
    could, hit = STATS[stat][1](flags).astype(bool), STATS[stat][2](flags).astype(bool)
    own = flags[["id_hand", "id_player"]].assign(own_n=could.astype(int), own_hits=(could & hit).astype(int))
    x = d[["id_hand", of]].rename(columns={of: "id_player"}).merge(t, on="id_player", how="left").merge(own, on=["id_hand", "id_player"], how="left").fillna(0)
    n, h = x["n"] - x["own_n"], x["hits"] - x["own_hits"]
    d = d.copy()
    d[f"{of}_{stat}"], d[f"{of}_{stat}_n"] = (100 * (h + weight * mean) / (n + weight)).to_numpy(), n.to_numpy().astype(int)
    return d


def _seats_of(ids):
    s = _seats()
    return s[s["id_hand"].isin(ids.unique())].reset_index(drop=True)


def split(d, stat, of="villain"):
    """low / average / high thirds. The cuts are set per player type, so "high W$SD" does not just mean "regular"."""
    v, n, kind = d[f"{of}_{stat}"], d[f"{of}_{stat}_n"], d[f"{of}_type"].astype(str)
    out = pd.Series("not enough hands", d.index)
    for k in kind.unique():
        m = (kind == k) & (n >= MIN[stat])
        if m.sum() < 100:
            continue
        a, b = np.nanquantile(v[m], [1 / 3, 2 / 3])
        out[m] = np.select([v[m] <= a, v[m] >= b], ["low", "high"], "average")
    return d.assign(**{f"{of}_{stat}_is": out})
