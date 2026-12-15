"""The playbook: every finding as a play, with its price and how far it is proven (Mark, 2026-12-15: "a gap from GTO isn't money yet").

Three kinds:
  proven    frozen before the test and passed on hands nobody searched (hypotheses/*.toml, mda/registry.py)
  priced    priced the shared way (docs/RULES.md): bb each time after rake, against the best other option in the same spot, plus in both
            halves of the hands and clear of zero at the low end. Found by searching, so the next step is a test on fresh hands.
  gap       a difference from GTO or a fold rate that is not priced yet, with what it still needs
Money is ranked by the low end of the range times how often the spot comes up, per 100 hands dealt to you.
"""
import sqlite3

import numpy as np
import pandas as pd

from .. import registry, rules
from . import bluffs, chain, decisions, store

SPOT = ["street"] + chain.KEY + ["line", "path"]


def hands_dealt():
    """Hands dealt to all players together in the search copy: one per player and hand."""
    p = sorted(decisions.HOME.glob("preflop_*.parquet"))
    d = pd.concat([pd.read_parquet(x, columns=["id_hand", "cnt_players"]) for x in p], ignore_index=True)
    return int(d.drop_duplicates("id_hand")["cnt_players"].sum())


def chances(street):
    """How often a player could make the first bet of the street, per spot: first to act, or last after a check. Same filters as the bluffs."""
    cols = ["family", "line", "path", "call_bb", "eff_bb", "cnt_players", "villain_type"]
    d = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(decisions.HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in ("family", "line", "path", "villain_type"):
        d[c] = d[c].astype(str)
    d = d[(d["call_bb"] == 0) & d["path"].isin(["", "x"]) & (d["eff_bb"] >= bluffs.MIN_STACK) & (d["cnt_players"] >= bluffs.MIN_SEATS)
          & ~d["family"].str.startswith("hu_")]
    d = chain._who(d, (d["path"] == "").to_numpy())                                      # the player deciding here is the bettor
    d["against"] = np.where(d["villain_type"].isin(decisions.WEAK), "weak players", np.where(d["villain_type"] == "reg", "regulars", "nits"))
    d["path"] = d["path"] + "b"
    return d.groupby(chain.KEY + ["line", "path"]).size().rename("chances").reset_index().assign(street=street)


def priced(dealt, chance):
    """Bets with nothing that pay against the best other option: the river from bluffs (checking is giving up there), flop and turn
    from chain (against checking and bluffing later). One row per spot and kind of player: the size with the highest low end."""
    river = store.read("select * from bluffs where street = 'river' and path in ('b', 'xb')")
    early = store.read("select * from bluffs_vs_check")
    t = pd.concat([river, early], ignore_index=True)
    t = t[(t["verdict"] == "pays") & (t["n"] >= rules.MIN_SKIP)]
    t = t.sort_values("lo", ascending=False).drop_duplicates(SPOT)
    t = t.merge(chance, on=SPOT, how="left")
    t["per_100"] = 100 * t["chances"] / dealt                                            # times per 100 hands dealt to you
    t["money"] = t["lo"] * t["per_100"]                                                  # bb per 100 hands dealt, at the low end
    return t.sort_values("money", ascending=False)


def proven():
    """River claims frozen before the test, with their holdout results."""
    tested, again, out = registry.results(), registry.rechecked(), []
    for i in registry.all_ids():
        hyp, _ = registry.read(i)
        if hyp.get("method", 1) != registry.METHOD:
            continue
        e, star = tested.get(i), False
        if not e and i in again:
            e, star = again[i], True
        if not e:
            continue
        ok = e.get("confirmed", e.get("passed"))
        out.append({"id": i, "claim": hyp["claim"], "passed": bool(ok), "reused": star, "bb": e["bb100"] / 100, "lo": e["lo"] / 100,
                    "hi": e["hi"] / 100, "n": int(e["n"]), "per_100": e["per_100"], "money": e["lo"] * e["per_100"] / 100})
    return pd.DataFrame(out).sort_values("money", ascending=False)
