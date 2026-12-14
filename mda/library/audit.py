"""Does the scan raise false flags, and does it find what is really there?

  fake     players who play exactly GTO (each with habits of their own, and with the error of the estimated flops in it), dealt the
           real spots. Every flag is then false.
  planted  the same players, with a few leaks put in on purpose. Counts how many are found.
  halves   flags from the older half of the hands, looked up again in the newer half.
"""
import numpy as np
import pandas as pd

from . import flops, scan


def fake(d, err, rng, leaks=(), habit=0.15):
    """The same decisions, taken by players who follow GTO. leaks: [(mask, action, points), ...]"""
    d = d.copy()
    acts = [a for a in ("fold", "call", "raise") if "g_" + a in d] or ["bet"]
    G = {a: d["g_" + a].to_numpy(float) for a in acts}
    t = flops.table()
    kind = pd.factorize(t["kind"])[0]
    main = acts[0]
    e, shared = err[main]                                                        # the truth is off from the estimate on flops that were not read
    off = e * (np.sqrt(shared) * rng.normal(size=kind.max() + 1)[kind] + np.sqrt(1 - shared) * rng.normal(size=len(t)))
    ids, who = d["flop_id"].to_numpy(), pd.factorize(d["actor"])[0]
    p = G[main] + np.where(d["read"] == 1, 0, off[ids])
    p = p * (1 + habit * np.clip(rng.normal(size=who.max() + 1), -3, 3)[who])
    for mask, a, pts in leaks:
        if a == main:
            p = p + np.where(mask, pts, 0)
    hit = rng.random(len(d)) < np.clip(p, 0, 100) / 100
    if main == "fold":
        r = rng.random(len(d)) < G["raise"] / np.maximum(G["raise"] + G["call"], 1e-9)
        d["y_fold"], d["y_raise"], d["y_call"] = 100. * hit, 100. * (~hit & r), 100. * (~hit & ~r)
    else:
        sizes = [c[2:] for c in d if c.startswith("g_bet ")]
        W = np.column_stack([d["g_" + s] for s in sizes]).astype(float)
        cut = (W / np.maximum(W.sum(axis=1, keepdims=True), 1e-9)).cumsum(axis=1)
        k = (rng.random(len(d))[:, None] > cut).sum(axis=1).clip(max=len(sizes) - 1)
        d["y_bet"] = 100. * hit
        for i, s in enumerate(sizes):
            d["y_" + s] = 100. * (hit & (k == i))
    return d


def false_flags(nodes, rounds=5, seed=1):
    """nodes: [(name, d, actions, err)]. Flags found when there is nothing to find."""
    rng, rows = np.random.default_rng(seed), []
    for name, d, actions, err in nodes:
        for r in range(rounds):
            x = fake(d, err, rng)
            t = scan.run(x, actions, err)
            ok = t["q"].notna()
            rows.append({"node": name, "round": r, "cells judged": int(ok.sum()), "false flags": int((t["verdict"] == "GAP").sum()),
                         "on the short list": len(scan.findings(x, t, actions)), "said no gap": int((t["verdict"] == "no gap").sum())})
    return pd.DataFrame(rows)


def planted(name, d, actions, err, leaks, rounds=5, seed=2):
    """leaks: [(label, {who, level, group, size}, action, points)]. How often each is flagged in the scan, what size it gets, and
    whether a line on the short list is mainly about it: at least 60% of the leak's hands, and at least 60% of the line's."""
    rng, rows = np.random.default_rng(seed), []
    p = scan.prepare(d)
    M = [(scan.in_cell(p, c), a, pts) for _, c, a, pts in leaks]
    for r in range(rounds):
        x = fake(d.reset_index(drop=True), err, rng, M)
        t = scan.run(x, actions, err)
        f = scan.findings(x, t, actions)
        F = [(scan.in_cell(p, c), c["action"], c["gap"]) for c in f.to_dict("records")]
        hit = np.zeros(len(F), bool)
        for (label, c, a, pts), (m, _, _) in zip(leaks, M):
            for i, (k, act, gap) in enumerate(F):
                hit[i] |= act == a and (m & k).sum() >= .6 * k.sum()
            near = [g for k, act, g in F if act == a and (m & k).sum() >= .6 * max(m.sum(), k.sum())]
            y = t[(t["who"] == c["who"]) & (t["level"] == c["level"]) & (t["group"] == c["group"]) & (t["size"] == c.get("size", scan.ALL_SIZES))
                  & (t["stake"] == scan.ALL_STAKES) & (t["site"] == scan.ALL_SITES) & (t["action"] == a)]
            if len(y):
                y = y.iloc[0]
                rows.append({"leak": label, "put in": pts, "hands": int(y["n"]), "found": round(y["gap"], 1), "in range": y["lo"] <= pts <= y["hi"],
                             "flagged": y["verdict"] == "GAP", "on the short list": bool(near), "lines": len(F), "lines not about a leak": int((~hit).sum())})
        for row in rows[-len(leaks):]:
            row["lines not about a leak"] = int((~hit).sum())
    return pd.DataFrame(rows)


def halves(name, d, actions, err, levels=flops.LEVELS):
    """The short list made from the older half of the hands, and all its gaps, looked up in the newer half.
    The GTO number is the same in both, so this tests the pool only."""
    mid = d["date"].median()
    a, b = (d[d["date"] <= mid], d[d["date"] > mid])
    s, t = (scan.run(x, actions, err, levels) for x in (a, b))
    f = scan.findings(a, s, actions)
    k = scan.DIMS + ["action"]
    out = []
    for label, x in (("short list", f), ("all gaps", s)):
        x = x[x["verdict"] == "GAP"]
        m = x[k + ["n", "gap", "gto"]].merge(t[k + ["n", "gap", "lo", "hi", "verdict"]], on=k, suffixes=("", "_new"))
        out.append(m[m["n_new"] >= scan.MIN_N].assign(node=name, part=label))
    return pd.concat(out, ignore_index=True)
