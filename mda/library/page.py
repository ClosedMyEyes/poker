"""The page Mark reads: the short list per spot, a flop lookup, and which GTO reports would add most. Written to data/library/page/.

The template (page.html) has no numbers in it. The filled page has GTO numbers, so it stays on this PC or goes into a private artifact only.
"""
import json
from pathlib import Path

import pandas as pd

from . import bluffs, copy, flops, scan, store

OUT = copy.HOME / "page"
WHO = ["regulars", "weak players", "fish", "loose-passive"]
CODE = {"GAP": 2, "no gap": 1, "not enough hands": 0}
ACTIONS = ("fold", "raise", "limp", "bet")


def _line(r, label):
    r = r._asdict() if hasattr(r, "_asdict") else dict(r)
    f = lambda x, d=1: None if x is None or pd.isna(x) or abs(x) == float("inf") else round(float(x), d)
    where = [] if r["level"] == "all" else [r["group"]]
    where += [r["size"]] if r["size"] != scan.ALL_SIZES else []
    where += [r["stake"]] if r["stake"] != scan.ALL_STAKES else []
    return {"who": r["who"], "where": ", ".join(where), "as": label, "n": int(r["n"]), "pool": f(r["pool"]), "gto": f(r["gto"]), "gap": f(r["gap"]),
            "lo": f(r["lo"]), "hi": f(r["hi"]), "bb": f(r["at_most_bb100"], 0)}


def _order(nodes):
    return sorted(nodes, key=lambda x: (not x.startswith("pre_"), x))


def content():
    """Everything on the page except the lookup."""
    short = store.read("select * from short_list order by node, action, step")
    nodes = store.read("select * from nodes").set_index("node")
    top = store.read("select * from scan where level = 'all' and size = ? and stake = ? and site = ? and who in ('regulars', 'weak players')",
                     [scan.ALL_SIZES, scan.ALL_STAKES, scan.ALL_SITES])
    out = []
    for node in _order(nodes.index):
        blocks = []
        for a in ACTIONS:
            t = top[(top["node"] == node) & (top["action"] == a)]
            if t.empty or (a == "fold" and node.endswith("first_in")):
                continue
            sides = []
            for who in ("regulars", "weak players"):
                head = next(t[t["who"] == who].itertuples(index=False), None)
                s = short[(short["node"] == node) & (short["action"] == a) & (short["reads_as"] != "headline")]
                s = s[(s["who"] == "regulars") == (who == "regulars")]
                sides.append({"who": who, "top": _line(head, head.verdict), "lines": [_line(r, r.reads_as) for r in s.itertuples(index=False)]})
            blocks.append({"action": a, "sides": sides})
        out.append({"node": node, "words": nodes.loc[node, "words"], "judged": int(nodes.loc[node, "judged"]), "decisions": int(nodes.loc[node, "decisions"]), "blocks": blocks})
    spots = store.read("select rank, street, spot, share, per_1000_hands, avg_pot_bb, gto from spots where one_spot = 1 order by rank limit 400")
    nxt = {k: spots[(spots["street"] == "preflop") == (k == "before") ].head(10).round(2).to_dict("records") for k in ("before", "after")}
    run = store.read("select * from runs order by run desc limit 1").iloc[0]
    h = store.read("select * from history")                                                        # a group judged for the first time is new, not changed
    changed = int((h.duplicated(store.KEY) & (h["run"] == run["run"])).sum())
    cells = store.read("select count(*) n from (select distinct node, who, size, stake, site, level, \"group\" from scan)")["n"][0]
    return {"at": run["at"], "hands": int(run["hands"]), "cells": int(cells), "changed": int(changed), "short": len(short), "spots": out, "next": nxt, "nothing": nothing()}


def nothing():
    """Bets and raises with nothing: per street the spots where they pay and where no size does, [spot, against, size, % of pot or times the bet, hands, folds, needed, bb, low, high]."""
    t = store.read("select * from bluffs")
    row = lambda r: [r.words, r.against, r.size, round(r.pct, 1), int(r.n), round(r.fold, 1), round(r.need, 1), *(round(x, 1) for x in (r.bb, r.lo, r.hi))]
    return {s: [[row(r) for r in x[x["street"] == s].itertuples()] for x in bluffs.best(t)] for s in ("river", "turn", "flop")}


def lookup():
    """One row per spot, action, player type and group of flops: [place of the node on the page, action, who, level, group, pool, gto, hands, verdict, hands needed]."""
    t = store.read("select * from scan where size = ? and stake = ? and site = ? and level in ('ranks', 'kind', 'board', 'all') and action in ('bet', 'fold', 'raise')",
                   [scan.ALL_SIZES, scan.ALL_STAKES, scan.ALL_SITES])
    t = t[t["who"].isin(WHO) & ~t["node"].str.startswith("pre_")]
    nodes = _order(t["node"].unique())
    return [[nodes.index(r.node), r.action, WHO.index(r.who), r.level, r.group, round(r.pool, 1), round(r.gto, 1), int(r.n), CODE[r.verdict],
             None if r.needs == float("inf") or pd.isna(r.needs) else int(round(r.needs, -1))] for r in t.itertuples(index=False)]


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    f = flops.table().drop_duplicates("ranks")[["ranks", "kind", "board"]]
    data = json.dumps(content(), ensure_ascii=False).replace("</", "<\\/")
    html = (Path(__file__).parent / "page.html").read_text(encoding="utf-8").replace("/*DATA*/null", data)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    rows = lookup()
    (OUT / "lookup.json").write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n]", encoding="utf-8")
    (OUT / "flops.json").write_text("[\n" + ",\n".join(json.dumps(list(r), ensure_ascii=False) for r in f.itertuples(index=False)) + "\n]", encoding="utf-8")
    print(f"{OUT}: {len(html) / 1e3:.0f} KB page, {len(rows):,} rows to look up")
