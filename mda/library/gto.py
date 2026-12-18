"""What GTO Wizard does in a spot, for every decision of the pool. Reads data/gtow/gto.db and nothing else.

A spot joins the library as soon as it is in gto.db under the naming rule: family, street, then one token per action.
  srp_btn_bb_flop_x_b33_r6.35   check, bet 33% of the pot, raise to 6.35bb. The last player then decides.
  srp_btn_bb_flop_x_b33_c_turn_x   an earlier street goes in front
Sizes in between two reports are read off a straight line in (chips to call) / (pot), which is what decides how often a bet
has to work. Sizes outside the reports have no GTO number and are not judged.
"""
import json
import re
import sqlite3
import warnings

import numpy as np
import pandas as pd

from . import flops
from .copy import DATA, HOME

DB = DATA / "gtow" / "gto.db"
CLASSES = [(0, 41.5, "up to 41% pot"), (41.5, 62, "42-62% pot"), (62, 95, "63-95% pot"), (95, np.inf, "over 95% pot")]
ROOM_LOW, ROOM_HIGH = 0.03, 0.05            # how far past the smallest and biggest report a size may be, in to-call / pot


def size_class(pct):
    """Bet or raise size in % of the pot (for a raise: of the pot after calling) -> its group."""
    pct = np.asarray(pct, float)
    return np.select([pct <= hi for _, hi, _ in CLASSES], [n for _, _, n in CLASSES], None)


def parse(spot):
    """Spot name -> family, street, line and path in letters, and the bet sizes along the way."""
    m = re.match(r"^((?:hu_)?(?:srp|3bp|4bp|limp|iso)_\w+?_\w+?)_(flop|turn|river)((?:_[\w.]+)*)$", spot)
    if not m:
        return None
    parts = re.split(r"_?(flop|turn|river)_?", spot[len(m[1]):].strip("_"))[1:]
    seq = {s: [t for t in toks.split("_") if t] for s, toks in zip(parts[::2], parts[1::2])}
    letters = {s: "".join(t[0] for t in toks) for s, toks in seq.items()}
    street = list(seq)[-1]
    bets = {s: next((float(t[1:]) for t in toks if t[0] == "b"), None) for s, toks in seq.items()}
    return {"spot": spot, "family": m[1], "street": street, "line": "/".join(letters[s] for s in list(seq)[:-1]), "path": letters[street],
            "bets": bets}


def _read(sql):
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, c)
    finally:
        c.close()


def nodes():
    """Every decision point with at least one GTO report: {(family, street, line, path): [reports, smallest faced size first]}.
    Reports that differ in an earlier size than the last one are different nodes: a check-raise after a 33% bet is not one after 75%."""
    s, out = _read("select * from spots"), {}
    for r in s.itertuples():
        p = parse(r.spot)
        if p is None:
            continue
        p.update(pot=r.pot_bb, call=r.facing_bet_bb, odds=r.facing_bet_bb / r.pot_bb, player=r.player)
        aggressions = len(re.findall("[br]", p["path"]))
        fixed = tuple((st, b) for st, b in p["bets"].items() if b and not (st == p["street"] and aggressions == 1))
        out.setdefault((p["family"], p["street"], p["line"], p["path"], fixed), []).append(p)
    return {k: sorted(v, key=lambda x: x["odds"]) for k, v in out.items()}


def frequencies(spot):
    """One row per flop (flop_id) and one column per action, in % of the player's hands. `read` = read off the screen, not estimated."""
    t = _read(f"select ranks||' '||suit_pattern flop, action, freq, read_off_screen from answers_all_flops_estimated where spot='{spot}'")
    ids = flops.table().set_index("flop")["flop_id"]
    w = t.pivot(index="flop", columns="action", values="freq")
    w["read"] = t.groupby("flop")["read_off_screen"].max()
    w.index = w.index.map(ids)
    a = [c for c in w if c != "read"]
    w[a] = w[a].mul(100 / w[a].sum(axis=1), axis=0)
    return w.sort_index().astype("float32")


def _features(t):
    """Same description of a flop as the model that filled in the flops that were not read."""
    out = []
    for f in t:
        ranks, s = f.split()
        r = [flops.R.index(x) for x in ranks]
        q = set(r) | ({-1} if 12 in r else set())
        run = [max(len(q & set(range(a, a + w))) for a in range(-1, 13)) for w in (3, 4, 5)]
        n = len(set(s))
        two = lambda i, j: float(n == 2 and s[i] == s[j])
        out.append([*r, r[0] == 12, r[0] - r[1], r[1] - r[2], 3 * (r[0] == r[1]), 3 * (r[1] == r[2]), *run, 3 * (n == 1), 3 * (n == 3),
                    two(0, 1), two(0, 2), two(1, 2), sum(x >= 8 for x in r), max(r[0] - 8, 0)])
    return np.array(out, float)


CLASS = ["one suit", "paired", "other"]


def flop_class(t):
    """Estimates are worse where few flops were read (11 with one suit), so their error is kept per class of flop."""
    return np.select([t["suits"] == "one suit", t["straight"] == "paired"], [0, 1], 2)


def left_out(spot):
    """How far an estimated flop is off, tested by leaving read flops out: {action: {"error": one per class, "shared": the part similar flops have in common}}."""
    from sklearn.gaussian_process import GaussianProcessRegressor as GP
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel as W
    from sklearn.model_selection import KFold
    warnings.filterwarnings("ignore")
    f = frequencies(spot)
    f = f[f["read"] == 1]
    t = flops.table().set_index("flop_id").loc[f.index]
    X, cl = _features(t["flop"]), flop_class(t)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    out = {}
    for a in [c for c in f if c != "read"]:
        y = f[a].to_numpy(float)
        k = GP(C(1) * RBF(np.full(X.shape[1], 4.), (0.5, 200)) + W(.1, (1e-4, 2)), normalize_y=True, random_state=0).fit(X, y).kernel_
        o = np.zeros(len(y))
        for tr, te in KFold(8, shuffle=True, random_state=1).split(X):
            o[te] = GP(k, optimizer=None, normalize_y=True).fit(X[tr], y[tr]).predict(X[te])
        e = y - o
        all_ = np.sqrt((e ** 2).mean())
        g = pd.Series(e, t["kind"].to_numpy()).groupby(level=0)
        m, v = g.size(), g.sum()
        both = (v ** 2).sum() - (e ** 2).sum()                       # products of two different flops of one family
        out[a] = {"error": [float(max(all_, np.sqrt((e[cl == c] ** 2).mean()))) if (cl == c).any() else float(2 * all_) for c in range(3)],
                  "shared": float(np.clip(both / max((m * (m - 1)).sum(), 1) / (e ** 2).mean(), 0.05, 1))}
    return out


def errors():
    """left_out for every report, kept in a file so it is only worked out once per report."""
    p = HOME / "gto_error_2.json"
    have = json.loads(p.read_text()) if p.exists() else {}
    s = _read("select spot, read_on from spots")
    for r in s.itertuples():
        k = f"{r.spot} {r.read_on}"
        if k not in have and parse(r.spot):
            have[k] = left_out(r.spot)
            print("  error of estimated flops,", r.spot, {a: [round(x, 1) for x in e["error"]] for a, e in have[k].items()}, flush=True)
            p.write_text(json.dumps(have, indent=1))
    return {k.split(" ")[0]: v for k, v in have.items()}


def _worst(es, how=np.max):
    """Combines the errors of several reports or several bet sizes: (error per flop_id, shared part)."""
    cl = flop_class(flops.table())
    return how(np.array([e["error"] for e in es]), axis=0)[cl], max(e["shared"] for e in es)


def attach(d, key, reports):
    """Adds to pool decisions at one node: y_<action> (0 or 100), g_<action> (GTO, in %), read, size. Rows without a GTO number are dropped,
    and counted. Facing a bet the actions are fold, call, raise. Otherwise check, bet and the size of the bet."""
    family, street, line, path, fixed = key
    n0 = len(d)
    for st, b in fixed:                                              # earlier bets have to be of the size in the report
        col = "bet_pct" if st == street else f"{st}_bet_pct"
        d = d[size_class(d[col]) == size_class([b])[0]]
    n1, err = len(d), errors()
    if reports[0]["call"] > 0:
        d = d[d["action"].isin(["f", "c", "r"])].copy()
        x, knots = (d["call_bb"] / d["pot_bb"]).to_numpy(float), np.array([r["odds"] for r in reports])
        d = d[(x >= knots[0] - ROOM_LOW) & (x <= knots[-1] + ROOM_HIGH)].copy()
        x = (d["call_bb"] / d["pot_bb"]).to_numpy(float)
        F = [frequencies(r["spot"]) for r in reports]
        i = np.clip(np.searchsorted(knots, x) - 1, 0, max(len(knots) - 2, 0))
        j = np.minimum(i + 1, len(knots) - 1)
        w = np.where(i == j, 0, (x - knots[i]) / np.where(i == j, 1, knots[j] - knots[i]))
        ids = d["flop_id"].to_numpy()
        for a, c in (("f", "fold"), ("c", "call"), ("r", "raise")):
            M = np.stack([f[c].reindex(range(1755)).to_numpy() for f in F])
            d["g_" + c] = np.clip(M[i, ids] * (1 - w) + M[j, ids] * w, 0, 100)
            d["y_" + c] = 100.0 * (d["action"] == a)
        d["read"], d["size"] = F[0]["read"].reindex(range(1755)).to_numpy()[ids], size_class(d["faced_pct"])
        e = {c: _worst([err[r["spot"]][c] for r in reports]) for c in ("fold", "call", "raise")}
    else:
        d = d[d["action"].isin(["x", "b"])].copy()
        f, spot = frequencies(reports[0]["spot"]), reports[0]["spot"]
        t = _read(f"select distinct action, kind, bet_pct_pot from answers where spot='{spot}'")
        ids, made, g = d["flop_id"].to_numpy(), size_class(d["made_pct"].fillna(0)), {}
        for r in t[t["kind"] == "bet"].itertuples():
            g.setdefault("bet " + size_class([r.bet_pct_pot])[0], []).append(r.action)
        g = {"bet": [x for v in g.values() for x in v], **g}
        e = {}
        for c, names in g.items():
            d["g_" + c] = f[names].sum(axis=1).reindex(range(1755)).to_numpy()[ids]
            d["y_" + c] = 100.0 * ((d["action"] == "b") & ((c == "bet") | (made == c[4:])))
            e[c] = _worst([err[spot]["check"]]) if c == "bet" else _worst([err[spot][x] for x in names], lambda v, axis: np.sqrt((v ** 2).sum(axis)))
        d["read"], d["size"] = f["read"].reindex(range(1755)).to_numpy()[ids], "no bet yet"
    info = {"reports": [r["spot"] for r in reports], "decisions": n0, "other earlier size": n0 - n1, "size without a report": n1 - len(d), "judged": len(d)}
    return d, e, info


PRE = {"pre_btn_2.5_sb_fold_bb": ("bb vs btn raise", 2.5)}            # named before the rule: pre_<spot>_<raise size>, e.g. pre_sb_vs_btn_raise_2.5
# A chart is held against pool decisions that faced a raise of about its size (Mark, 2026-12-15: "if its +/- .25 of a bb dont sweat it",
# then "you can include 2bb CO opens in there too ... the postflop is more interesting than pre"). Pool CO opens are 2.3bb only 6% of the time.
SIZE_WINDOW = .25


def size_window(size):
    """(lowest, highest) raise in bb that a chart of this size stands for. Opens: 0.25bb either way, the cutoff's 2.3bb from 2bb.
    3-bets come in whole bb in the pool: 1bb either way from 10bb up (12 takes 11 to 13), 0.5bb below (7.5 takes 7 to 8).
    4-bets (18bb and up) spread over 20 to 26bb: 3bb either way (26 takes 23 to 29), else a chart sees under 1,000 decisions."""
    if size >= 18:
        return size - 3, size + 3
    if size >= 10:
        return size - 1, size + 1
    if size >= 5:
        return size - .5, size + .5
    if abs(size - 2.3) < 1e-6:
        return 2.0, size + SIZE_WINDOW
    return size - SIZE_WINDOW, size + SIZE_WINDOW


def preflop_nodes():
    """Preflop charts in gto.db (table hands): [(name, spot as in preflop.py, raise being faced, {action: % of all hands})]."""
    out = []
    t = _read("select spot, hand, combos, in_range, action, freq from hands where spot like 'pre%'")
    for name, g in t.groupby("spot"):
        spot, size = PRE.get(name, (None, None))
        if spot is None:
            m = re.match(r"^pre_(.+?)(?:_([\d.]+))?$", name)
            spot, size = m[1].replace("_", " "), float(m[2]) if m[2] else None
        w = g["combos"] * g["in_range"].fillna(1) * g["freq"] / 100
        f = w.groupby(g["action"]).sum()
        f = 100 * f / f.sum()
        out.append((name, spot, size, {"fold": f.get("fold", 0.), "call": f.get("call", 0.), "raise": 100 - f.get("fold", 0.) - f.get("call", 0.)}))
    return out


def attach_preflop(d, size, freq):
    """Same columns as attach(). One chart has one number for all hands, so there is no flop and nothing is estimated."""
    n0 = len(d)
    if size:
        lo, hi = size_window(size)
        d = d[d["faced_to_bb"].between(lo - 1e-3, hi + 1e-3)]
    d = d[d["action"].isin(["f", "c", "r"])].copy()
    for a, c in (("f", "fold"), ("c", "call"), ("r", "raise")):
        d["g_" + c], d["y_" + c] = freq[c], 100.0 * (d["action"] == a)
    d["read"], d["flop_id"], d["size"] = 1, 0, "one size"
    zero = (np.zeros(1755), 0.)
    return d, {c: zero for c in freq}, {"decisions": n0, "other earlier size": 0, "size without a report": n0 - len(d), "judged": len(d)}
