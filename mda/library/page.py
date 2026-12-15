"""The page Mark reads: the short list per spot, a flop lookup, and which GTO reports would add most. Written to data/library/page/.

The template (page.html) has no numbers in it. The filled page has GTO numbers, so it stays on this PC or goes into a private artifact only.
"""
import json
from pathlib import Path

import pandas as pd

from .. import rules
from . import bluffs, copy, flops, plays, scan, store, value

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
    return {"at": run["at"], "hands": int(run["hands"]), "cells": int(cells), "changed": int(changed), "short": len(short), "spots": out, "next": nxt, "nothing": nothing(), "value": values(), "plays": playbook()}


def playbook():
    """The playbook: plays that passed a test on hands nobody searched, plays priced the shared way that wait for fresh hands, value sizes
    that beat 3/4 pot, and findings that are not money yet (data/library/gaps.toml, private). Empty when a table is missing."""
    import tomllib
    r1 = lambda x: None if pd.isna(x) else round(float(x), 1)
    once = lambda per_100: int(round(100 / per_100, -1)) if per_100 and per_100 > 0 else None
    try:
        dealt = plays.hands_dealt()
        chance = pd.concat([plays.chances(s) for s in ("flop", "turn", "river")], ignore_index=True)
        t = plays.priced(dealt, chance, plays.air_share())
        bets, raises = store.read("select * from value_bets"), store.read("select * from value_raises")
    except Exception:
        return None
    pr = plays.proven()
    out = {"proven": [[r.claim, bool(r.passed), bool(r.reused), r1(r.bb), r1(r.lo), r1(r.hi), int(r.n), once(r.per_100)] for r in pr.itertuples()]}
    out["together"] = {k: round(v, 2) if isinstance(v, float) else v for k, v in plays.together(pr, t).items()} | {"cut": plays.SEARCH_CUT}
    out["priced"] = [[r.words, r.against, r.street, r.size, r1(r.pct), r1(r.bb), r1(r.lo), r1(r.hi), int(r.n), once(r.per_100), r1(r.check_bb) if r.street != "river" else 0.0,
                      None if pd.isna(r.air) else round(100 * float(r.air)), None if pd.isna(r.money) else round(float(r.money), 3)] for r in t.itertuples()]
    vb = value.best(bets)
    vb = vb[vb["verdict"] == "better"].assign(low=lambda x: (x["vs"] - x["pm_vs"]) * x["pot"] / 100).sort_values("low", ascending=False)
    out["value"] = [[r.who, r.seat, r.group, r.size, r1(r.vs_bb), r1(r.low), int(r.n)] for r in vb.itertuples()]
    up = raises[raises["verdict"] == "better"].assign(more=lambda x: x["gain"] * x["pot"] / 100, low=lambda x: (x["gain"] - x["pm"]) * x["pot"] / 100)
    up = up.sort_values("low", ascending=False).drop_duplicates(["who", "group"])
    out["raises"] = [[r.who, r.group, r.size, r1(r.more), r1(r.low), int(r.n)] for r in up.itertuples()]
    f = copy.HOME / "gaps.toml"
    out["gaps"] = [[g["spot"], g["what"], g["now"], g["needs"]] for g in tomllib.loads(f.read_text(encoding="utf-8")).get("gap", [])] if f.exists() else []
    return out


def nothing():
    """Bets and raises with nothing: per street the spots where they pay and where no size does, [spot, against, size, % of pot or times the bet, hands, folds, needed, bb, low, high]."""
    t = store.read("select * from bluffs")
    row = lambda r: [r.words, r.against, r.size, round(r.pct, 1), int(r.n), round(r.fold, 1), round(r.need, 1), *(round(x, 1) for x in (r.bb, r.lo, r.hi))]
    return {s: [[row(r) for r in x[x["street"] == s].itertuples()] for x in bluffs.best(t)] for s in ("river", "turn", "flop")}


def values():
    """Value sizes: the river bet to use per seat, player type and group of hands, with every size and where to skip it; river raises;
    what weak players put in when raised on the flop and turn and when 3-bet. Empty when `value` has not been saved yet."""
    try:
        bets, splits, raises = (store.read(f"select * from {t}") for t in ("value_bets", "value_splits", "value_raises"))
        before, three = store.read("select * from value_raises_before"), store.read("select * from value_3bets")
    except Exception:
        return None
    r1 = lambda x: None if pd.isna(x) else round(float(x), 1)
    sizes = lambda x: [[s.size, r1(s.vs if "vs" in x else s.gain), r1(s.pm_vs if "vs" in x else s.pm), s.verdict, int(s.n)] for s in x.itertuples() if s.n >= 150]
    out = {"bets": {}, "raises": {}}
    for seat in ("last", "first"):
        for who in ("weak players", "regulars"):
            rows = []
            for b in value.best(bets[(bets["seat"] == seat) & (bets["who"] == who)]).itertuples():
                x = bets[(bets["seat"] == seat) & (bets["who"] == who) & (bets["group"] == b.group)]
                x = x.assign(o=x["size"].map(value.SIZES[1].index)).sort_values("o")
                sk = value.skip(splits, b._asdict()) if b.verdict == "better" else splits.iloc[:0]
                rows.append([b.group, b.size, b.verdict, r1(b.vs), r1(b.pm_vs), r1(b.vs_bb), int(b.n), r1(b.extra), r1((b.vs - b.pm_vs) * b.pot / b.extra) if b.extra > 0 else None,
                             [[value.SPLITS[k.split], k.value, r1(k.vs), int(k.n)] for k in sk.itertuples()], sizes(x),
                             [s.size for s in x.itertuples() if s.verdict == "swings"]])
            out["bets"].setdefault(seat, {})[who] = rows
    for who in ("weak players", "regulars"):
        rows = []
        for g in value.GROUPS:
            x = raises[(raises["who"] == who) & (raises["group"] == g)]
            x = x.assign(o=x["size"].map(value.RAISES[1].index)).sort_values("o")
            up = x[x["verdict"] == "better"]
            b = up.loc[up["bb"].idxmax()] if len(up) else None
            top = [None] * 6 if b is None else [b["size"], r1(b["gain"]), r1(b["pm"]), r1(b["bb"]), int(b["n"]), r1((b["gain"] - b["pm"]) * b["pot"] / b["extra"])]
            rows.append([g, *top, sizes(x)])
        out["raises"][who] = rows
    types = list(value.WEAK) + ["regulars"]
    before = before[before["n"] >= 150].assign(t=lambda t: t["type"].map(types.index), o=lambda t: t["size"].map(value.RAISES[1].index)).sort_values(["street", "t", "o"])
    out["before"] = [[r.street, r.type, r.size, int(r.n), r1(r.fold), r1(r.reraise), r1(r.now), r1(r.adds), r1(r.below_top_pair) if r.shown >= 100 else None] for r in before.itertuples()]
    three = three[three["n"] >= 150].assign(t=lambda t: t["type"].map(types.index), o=lambda t: t["size"].map(rules.THREEBET_NAMES.index))
    out["three"] = [[r.where, r.type, r.size, int(r.n), r1(r.to), r1(r.fold), r1(r.call), r1(r.fourbet), r1(r.adds)] for r in three.sort_values(["where", "t", "o"]).itertuples()]
    return out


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
