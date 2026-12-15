"""library.db: one SQLite file with every spot, every cell and every verdict, and the history of the verdicts.

  runs      one row per run: when, how many hands
  spots     every decision point in poker the pool was in, ranked by money. gto = 1 when there is a GTO report
  families  the same money per pot family
  nodes     the decision points that are judged, with the reports behind them and how many decisions could be judged
  cells     full detail, nothing averaged: spot x flop (all 1,755) x player type x stake x bet size x site
  scan      every cell of the fixed scan at every level, with range, verdict and how many hands it still needs
  short_list  the lines worth reading: one headline per player type and action, then where it is stronger, smaller or gone
  history   a row each time the verdict of a cell changes, with the date and sample it rested on
"""
import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

from .. import rake as site
from . import copy, decisions, flops, gto, rank, scan

PATH = copy.HOME / "library.db"
KEY = ["node"] + scan.DIMS + ["action"]
MIN_STACK, MIN_SEATS = 40, 3                        # same cut as the flop work: 40bb or more behind, at least three players at the table


def node_name(key):
    family, street, line, path, fixed = key
    return f"{family}_{street}" + (f" {line}:" if line else " ") + (path or "first") + "".join(f" after b{b:g} on the {s}" for s, b in fixed)


def judged(key, reports):
    """Pool decisions at one node, with the GTO answer next to each."""
    family, street, line, path, _ = key
    d = decisions.load(street, family=family, line=line, path=path)
    d = d[(d["eff_bb"] >= MIN_STACK) & (d["cnt_players"] >= MIN_SEATS)]
    return gto.attach(d, key, reports)


def detail(name, d, actions):
    """The bottom layer: counts per flop, type, stake, size and site. Any summary can be added up from it."""
    k = ["flop_id", "actor_type", "stake", "size", "site"]
    g = d.groupby(k, observed=True)
    t = pd.concat([g.size().rename("n"), g["actor"].nunique().rename("players")] + [(g["y_" + a].sum() / 100).round().astype(int).rename("pool " + a) for a in actions]
                  + [g["g_" + a].mean().round(2).rename("gto " + a) for a in actions], axis=1).reset_index()
    long = [t[k + ["n", "players"]].assign(action=a, hits=t["pool " + a], gto=t["gto " + a]) for a in actions]
    t = pd.concat(long, ignore_index=True)
    f = flops.table().set_index("flop_id")
    t.insert(0, "node", name)
    t.insert(1, "flop", t.pop("flop_id").map(f["flop"]))
    return t


def fold_wins(d):
    """What one more fold is worth to the player who bet, in bb: the pot with the bet in it, less rake and jackpot fee (mda/rake.py, none
    before the flop).
    Times the gap this is the most a fold gap can be worth to a pure bluff (at_most_bb100)."""
    after = "flop_id" in d and d["flop_id"].nunique() > 1
    rake = site.rake(d["pot_bb"] - d["call_bb"], d["stake"] if "stake" in d else None, d["cnt_players"] if "cnt_players" in d else None) if after else 0
    return d["pot_bb"] - rake


def run_nodes(only=None, log=True):
    """Scans every node that has a GTO report. Returns (scan table, detail, node info, {name: (d, actions, err)}, short list)."""
    S, D, N, F, keep = [], [], [], [], {}
    todo = [(node_name(k), rank.words(*k[:4]), flops.LEVELS, lambda k=k, r=r: judged(k, r)) for k, r in gto.nodes().items()
            if k[1] == "flop"]                      # turn and river need their cards in the key first
    todo += [(n, "Preflop: " + rank.upper(spot) + (f" to {size:g}bb" if size else ""), ("all",), lambda s=spot, z=size, f=freq, n=n: judged_preflop(n, s, z, f))
             for n, spot, size, freq in gto.preflop_nodes()]
    for name, text, levels, get in todo:
        if only and only not in name:
            continue
        d, err, info = get()
        actions = list(err)
        if "limp" not in actions:
            d["fold_wins"] = fold_wins(d)
        t = scan.run(d, actions, err, levels)
        f = scan.findings(d, t, [a for a in actions if not (a == "fold" and "limp" in actions)])
        F.append(f.assign(node=name, steady=scan.stability(d, f, actions), reads_as=reads_as(f)))
        if levels == ("all",):
            t["group"] = F[-1]["group"] = "before the flop"
        t["avg_pot_bb"] = float(d["pot_bb"].mean())
        t.insert(0, "node", name)
        S.append(t)
        D.append(detail(name, d, actions))
        N.append({"node": name, "words": text, "avg_pot_bb": float(d["pot_bb"].mean()), **{k: v if isinstance(v, int) else ", ".join(v) for k, v in info.items()}})
        keep[name] = (d, actions, err)
        if log:
            print(f"  {name}: {info['judged']:,} of {info['decisions']:,} decisions judged, {len(t):,} cells, "
                  f"{(t['verdict'] == 'GAP').sum():,} gaps, {len(F[-1])} on the short list", flush=True)
    return pd.concat(S, ignore_index=True), pd.concat(D, ignore_index=True), pd.DataFrame(N), keep, pd.concat(F, ignore_index=True)


def reads_as(f):
    """Each line in one word, next to the headline of the same kind of player:
    headline      a player type over all flops
    stronger      same direction, and more than the lines before it say
    smaller       same direction, but less
    not here      within the tolerance, or the range includes zero: the headline does not hold here
    other way     the pool leans to the other side of GTO here
    on its own    a gap without a headline above it
    """
    f = f.assign(side=np.where(f["who"].isin(["regulars"]), "regulars", "weak players"))
    top = (f["level"] == "all") & (f["size"] == scan.ALL_SIZES) & (f["stake"] == scan.ALL_STAKES) & f["who"].isin(["regulars", "weak players"])
    head = f.merge(f[top][["side", "action", "gap"]].rename(columns={"gap": "head"}), on=["side", "action"], how="left")["head"].to_numpy()
    gap = f["gap"].to_numpy()
    none = (f["verdict"] != "GAP").to_numpy()
    more = np.sign(f["beyond"].to_numpy()) == np.sign(gap)
    return np.select([top, none, np.isnan(head), np.sign(head) != np.sign(gap), more], ["headline", "not here", "on its own", "other way", "stronger"], "smaller")


def judged_preflop(name, spot, size, freq):
    d = pd.concat([pd.read_parquet(p, filters=[("spot", "==", spot)]) for p in sorted(decisions.HOME.glob("preflop_*.parquet"))], ignore_index=True)
    d = d[(d["eff_bb"] >= MIN_STACK) & (d["cnt_players"] >= MIN_SEATS)]
    d, err, info = gto.attach_preflop(d, size, freq)
    if spot.endswith("first in"):                   # nobody has bet yet, so a call is a limp and gets read on its own, and a fold is what is left
        d = d.rename(columns={"y_call": "y_limp", "g_call": "g_limp"})
        err = {"limp" if a == "call" else a: e for a, e in err.items()}
    return d, err, {"reports": [name], **info}


def save(scan_table, cells, nodes, spots, short):
    """Writes the new state and adds verdicts that changed to the history. Returns those changes."""
    now = datetime.now().isoformat(timespec="minutes")
    c = sqlite3.connect(PATH)
    tables = {x for (x,) in c.execute("select name from sqlite_master where type='table'")}
    run = 1 + (c.execute("select max(run) from runs").fetchone()[0] or 0 if "runs" in tables else 0)
    hands = sum(x["hands"] for x in copy.state()["pulls"])
    row = pd.DataFrame([{"run": run, "at": now, "hands": hands, "gaps": int((scan_table["verdict"] == "GAP").sum()), "to_read": len(short)}])
    seen = scan_table[scan_table["n"] >= scan.MIN_N][KEY + ["n", "players", "gap", "lo", "hi", "verdict"]].copy()
    if "history" in tables:
        old = pd.read_sql("select * from history", c).sort_values("run").drop_duplicates(KEY, keep="last")
        m = seen.merge(old[KEY + ["verdict", "n", "gap", "at"]], on=KEY, how="left", suffixes=("", "_before"))
        seen = m[m["verdict"] != m["verdict_before"].fillna("")]
        changed = seen[seen["verdict_before"].notna()].copy()
    else:
        changed = seen.head(0)
    seen[KEY + ["n", "players", "gap", "lo", "hi", "verdict"]].assign(run=run, at=now, hands=hands).to_sql("history", c, index=False, if_exists="append")
    row.to_sql("runs", c, index=False, if_exists="append")
    for n, t in (("spots", spots), ("families", rank.families(spots)), ("nodes", nodes), ("cells", cells), ("scan", scan_table), ("short_list", short)):
        t.to_sql(n, c, index=False, if_exists="replace")
    c.execute("create index if not exists scan_key on scan (node, level, \"group\", who)")
    c.commit()
    c.close()
    return changed


def read(sql, params=None):
    c = sqlite3.connect(f"file:{PATH}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, c, params=params)
    finally:
        c.close()
