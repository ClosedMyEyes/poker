"""The fixed scan: the same check for every cell of a spot, and one of three verdicts.

  GAP               the pool really differs from GTO here, by a useful amount
  no gap            the pool is within TOL points of GTO, shown with the sample it rests on. Never "no edge in this spot"
  not enough hands  anything else. Comes with how many hands would settle it, and is judged again at every run

A cell is one group of flops x player type x bet size x stake (x site, once there is more than one). Every group level in
flops.LEVELS is run, from all flops down to one exact flop. Broad cells are not allowed to hide narrow ones: each narrow cell
is also tested against the rest of the cell it sits in.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student

from ..stats import bh
from . import flops

TOL = 5.0                   # points. Smaller for actions GTO takes rarely, see tolerance()
MIN_N, MIN_PLAYERS = 40, 15
Q = 0.05                    # at most 5% of the flags at one level are expected to be false
EVERYONE = {"reg": "regulars", "fish": "fish", "loose_passive": "loose-passive", "unknown": "under 300 hands", "nit": "nits"}
WEAK = ("fish", "loose_passive", "unknown")
TYPE_PARENT = {"regulars": "everyone", "weak players": "everyone", "nits": "everyone", "fish": "weak players",
               "loose-passive": "weak players", "under 300 hands": "weak players"}
GROUP_PARENT = {"board": "all", "high": "all", "suits": "all", "straight": "all", "nothing": "all", "kind": "board", "ranks": "kind", "flop": "ranks"}
BROAD = ("board", "high", "suits", "straight")
ALL_SIZES, ALL_STAKES, ALL_SITES = "all sizes", "all stakes", "all sites"
DIMS = ["who", "size", "stake", "site", "level", "group"]


def tolerance(g):
    """Points that count as a useful difference: 5, or a quarter of what GTO does when it does it rarely, at least 2."""
    g = np.asarray(g, float)
    return np.clip(0.25 * np.minimum(g, 100 - g), 2.0, TOL)


def prepare(d):
    """Adds the flop groups and readable names."""
    t = flops.table()
    d = d.reset_index(drop=True)
    for l in flops.LEVELS:
        d["L_" + l] = pd.Categorical.from_codes(pd.Categorical(t[l]).codes[d["flop_id"]], pd.Categorical(t[l]).categories)
    d["type"] = d["actor_type"].map(EVERYONE)
    return d


def _cells(d, keys, actions, err):
    """One row per cell and action. Hands of one player move together; a cell can never look surer than coin flips at GTO's own rate."""
    k = d.groupby(keys, observed=True, sort=False).ngroup().to_numpy()
    n_cells, n = k.max() + 1, np.bincount(k)
    first = np.full(n_cells, -1)
    first[k[::-1]] = np.arange(len(d))[::-1]
    head = d.iloc[first][keys].reset_index(drop=True)
    who = pd.factorize(d["actor"])[0].astype(np.int64)
    u, pair = np.unique(k.astype(np.int64) * (who.max() + 1) + who, return_inverse=True)
    cell_of_pair = (u // (who.max() + 1)).astype(int)
    m = np.bincount(pair).astype(float)
    players = np.bincount(cell_of_pair, minlength=n_cells)
    eff = n ** 2 / np.bincount(cell_of_pair, weights=m ** 2, minlength=n_cells)
    # share of the cell that rests on estimated flops, and how spread out it is over them
    est = (d["read"].to_numpy() != 1).astype(float)
    uf, pf = np.unique(k.astype(np.int64) * 1755 + d["flop_id"].to_numpy(), return_inverse=True)
    wf = np.bincount(pf, weights=est)
    cf, ff = (uf // 1755).astype(int), (uf % 1755).astype(int)
    pot = np.bincount(k, weights=d["fold_wins"]) / n if "fold_wins" in d else np.full(n_cells, np.nan)
    out = []
    for a in actions:
        y, g = d["y_" + a].to_numpy(float), d["g_" + a].to_numpy(float)
        yb, gb = np.bincount(k, weights=y) / n, np.bincount(k, weights=g) / n
        gap = yb - gb
        s = np.bincount(pair, weights=y - g - gap[k])
        clustered = np.bincount(cell_of_pair, weights=s ** 2, minlength=n_cells) / n ** 2 * players / np.maximum(players - 1, 1)
        coin = np.bincount(k, weights=g * (100 - g)) / n ** 2
        e, shared = err[a]
        off = wf * e[ff]
        ref = (shared * np.bincount(cf, weights=off, minlength=n_cells) ** 2 + (1 - shared) * np.bincount(cf, weights=off ** 2, minlength=n_cells)) / n ** 2
        se = np.sqrt(np.maximum(clustered, coin) + ref)
        out.append(head.assign(action=a, n=n, players=players, eff_players=eff, pool=yb, gto=gb, gap=gap, se=se, se_gto=np.sqrt(ref),
                               at_most_bb100=gap * pot if a == "fold" else np.nan))
    return pd.concat(out, ignore_index=True)


def cells(d, actions, err, levels=flops.LEVELS):
    """Every cell of a node at every level. Stake is crossed with player type and size down to the texture family."""
    d = prepare(d)
    weak = d[d["actor_type"].isin(WEAK)].assign(type="weak players")
    whos = [d.assign(type="everyone"), d, weak]
    sized = [False] if d["size"].nunique() < 2 else [False, True]
    sited = [False] if d["site"].nunique() < 2 else [False, True]
    out = []
    for level in levels:
        for by_size in sized:
            for by_stake in ([False, True] if level not in ("ranks", "flop") else [False]):
                for by_site in (sited if level not in ("ranks", "flop") else [False]):
                    keys = ["type"] + ["size"] * by_size + ["stake"] * by_stake + ["site"] * by_site + ["L_" + level]
                    for w in whos:
                        if len(w):
                            c = _cells(w, keys, actions, err).rename(columns={"type": "who", "L_" + level: "group"})
                            out.append(c.assign(level=level, size=c["size"] if by_size else ALL_SIZES,
                                                stake=c["stake"] if by_stake else ALL_STAKES, site=c["site"] if by_site else ALL_SITES))
    t = pd.concat(out, ignore_index=True)
    for c in DIMS + ["action"]:
        t[c] = t[c].astype(str)
    return t.drop_duplicates(DIMS + ["action"]).reset_index(drop=True)


def judge(t):
    """Ranges, false discovery control per level, and the verdict."""
    t = t.copy()
    df = np.maximum(t["eff_players"] - 1, 1)
    half = student.ppf(0.975, df) * t["se"]
    t["lo"], t["hi"], t["p"] = t["gap"] - half, t["gap"] + half, 2 * student.sf(np.abs(t["gap"] / t["se"]), df)
    t["tol"] = tolerance(t["gto"])
    enough = (t["n"] >= MIN_N) & (t["players"] >= MIN_PLAYERS)
    t["q"] = np.nan
    for _, i in t[enough].groupby(["level", "stake", "site"]).groups.items():             # each family of questions pays for itself
        t.loc[i, "q"] = bh(t.loc[i, "p"])
    real = enough & (t["q"] < Q) & (t["gap"].abs() >= t["tol"])
    inside = enough & ~real & (t["lo"] > -t["tol"]) & (t["hi"] < t["tol"])
    t["verdict"] = np.select([real, inside], ["GAP", "no gap"], "not enough hands")
    t["lo"], t["hi"] = np.maximum(t["lo"], -t["gto"]), np.minimum(t["hi"], 100 - t["gto"])        # nobody folds less than never
    # hands that would show a difference of `tol` four times out of five. The error in the GTO number does not shrink with hands
    pool_sd = np.sqrt(np.maximum(t["se"] ** 2 - t["se_gto"] ** 2, 0) * t["n"])
    room = (t["tol"] / (norm.ppf(.975) + norm.ppf(.8))) ** 2 - t["se_gto"] ** 2
    coin = np.sqrt(np.clip(t["gto"] * (100 - t["gto"]), 1, None))
    t["needs"] = np.where(room > 0, np.maximum(pool_sd, coin) ** 2 / np.where(room > 0, room, 1), np.inf)
    return t


def _parents(t):
    """The cells one step broader: one dimension at a time."""
    tab = flops.table()
    up = {}
    for l, p in GROUP_PARENT.items():
        up.update({(l, str(a)): (p, str(b)) for a, b in tab[[l, p]].drop_duplicates(l).itertuples(index=False)})
    g = t[DIMS].copy()
    out = {"who": g.assign(who=g["who"].map(TYPE_PARENT)), "size": g.assign(size=np.where(g["size"] != ALL_SIZES, ALL_SIZES, None)),
           "stake": g.assign(stake=np.where(g["stake"] != ALL_STAKES, ALL_STAKES, None)), "site": g.assign(site=np.where(g["site"] != ALL_SITES, ALL_SITES, None))}
    pg = [up.get(k) for k in zip(g["level"], g["group"])]
    out["group"] = g.assign(level=[x[0] if x else None for x in pg], group=[x[1] if x else None for x in pg])
    return out


def compare(t):
    """Each cell against the rest of every broader cell it sits in. Fills
      differs   the dimensions on which it really differs from the rest ("group", "size", ...), so a broad cell cannot hide a narrow one
      diff      the biggest of those differences, in points
    """
    t = t.copy()
    v = t.set_index(DIMS + ["action"])[["n", "gap", "se"]]
    enough = ((t["n"] >= MIN_N) & (t["players"] >= MIN_PLAYERS)).to_numpy()
    differs, biggest = np.full(len(t), "", object), np.zeros(len(t))
    for dim, p in _parents(t).items():
        ok = p.notna().all(axis=1).to_numpy()
        j = v.index.get_indexer(pd.MultiIndex.from_frame(p.assign(action=t["action"]).fillna("")))
        ok &= j >= 0
        P = v.iloc[np.where(ok, j, 0)].reset_index(drop=True)
        n, m = t["n"].to_numpy(float), P["n"].to_numpy(float) - t["n"].to_numpy(float)
        ok &= m >= MIN_N                                                            # fewer: the broader cell is the same hands
        rest = np.where(ok, (P["n"] * P["gap"] - n * t["gap"]) / np.where(m > 0, m, 1), np.nan)
        se = np.sqrt(t["se"] ** 2 + P["se"] ** 2 * P["n"] / np.where(m > 0, m, 1)).to_numpy()
        diff = t["gap"].to_numpy() - rest
        pv = np.where(ok & enough, 2 * student.sf(np.abs(diff / se), np.maximum(t["eff_players"] - 1, 1)), np.nan)
        qv = np.full(len(t), np.nan)
        for _, i in t.groupby(["level", "stake", "site"]).indices.items():
            qv[i] = bh(pv[i])
        far = (qv < Q) & (np.abs(diff) >= t["tol"].to_numpy())
        differs = np.where(far, differs + dim + " ", differs)
        biggest = np.where(far & (np.abs(diff) > np.abs(biggest)), diff, biggest)
    t["differs"], t["diff"] = pd.Series(differs, t.index).str.strip(), np.where(differs != "", biggest, np.nan)
    return t


def in_cell(d, c):
    """Which decisions of a prepared node sit in cell c (a row or dict with DIMS)."""
    m = (d["L_" + c["level"]] == c["group"]).to_numpy().copy()
    m &= True if c["who"] == "everyone" else d["actor_type"].isin(WEAK).to_numpy() if c["who"] == "weak players" else (d["type"] == c["who"]).to_numpy()
    for k, a in (("size", ALL_SIZES), ("stake", ALL_STAKES), ("site", ALL_SITES)):
        if c.get(k, a) != a:
            m &= (d[k] == c[k]).to_numpy()
    return m


def run(d, actions, err, levels=flops.LEVELS):
    return compare(judge(cells(d, actions, err, levels)))


def stability(d, t, actions):
    """For the gaps on the short list: does the sign hold in older and newer hands and in two halves of the players? "4/4" is best."""
    d = prepare(d)
    old = (d["date"] <= d["date"].median()).to_numpy()
    half = (d["actor"] % 2 == 0).to_numpy()
    out = pd.Series("", t.index)
    for i, r in t[t["verdict"] == "GAP"].iterrows():
        m = in_cell(d, r)
        x = (d["y_" + r["action"]] - d["g_" + r["action"]]).to_numpy()
        cuts = [c for c in (m & old, m & ~old, m & half, m & ~half) if c.sum() >= 20]
        out[i] = f"{sum(np.sign(x[c].mean()) == np.sign(r['gap']) for c in cuts)}/{len(cuts)}"
    return out


READ_WHO = ["regulars", "weak players", "fish", "loose-passive", "under 300 hands"]       # plays are written for a type of player
READ_ACTIONS = ("fold", "raise", "bet", "limp")                                                   # the others follow from these


def findings(d, t, actions, most=60):
    """The short list. Starts with each player type over all flops. Then takes the clearest deviation that is left, says it once, takes it out of the data, and looks for what is still left.
    A cell only gets on the list when it says something the cells before it did not, so "regulars fold too much" is one line and
    not one line per flop group, and a flop group where it fails becomes a line of its own.

    beyond   what the cell adds to the lines before it, in points. A cell can be on the list because the leak is absent there
    """
    from scipy import sparse
    d = prepare(d)
    use = t[(t["n"] >= MIN_N) & (t["players"] >= MIN_PLAYERS) & t["who"].isin(READ_WHO) & (t["level"] != "nothing")]
    cells_ = use.drop_duplicates(DIMS).reset_index(drop=True)
    weak = d["actor_type"].isin(WEAK).to_numpy()
    col = {c: d[c].astype(str).to_numpy() for c in ("type", "size", "stake", "site")} | {l: d["L_" + l].astype(str).to_numpy() for l in flops.LEVELS}
    rows, cols = [], []
    for (level, sz, st, si, kind), g in cells_.assign(is_weak=cells_["who"] == "weak players").groupby(
            ["level", cells_["size"] == ALL_SIZES, cells_["stake"] == ALL_STAKES, cells_["site"] == ALL_SITES, "is_weak"]):
        take = [c for c, a in (("type", kind), ("size", sz), ("stake", st), ("site", si)) if not a] + [level]
        name = [{"type": "who"}.get(c, c) for c in take[:-1]] + ["group"]
        index = pd.MultiIndex.from_frame(g[name].astype(str)) if len(name) > 1 else pd.Index(g["group"].astype(str))
        key = pd.MultiIndex.from_arrays([col[c] for c in take]) if len(take) > 1 else pd.Index(col[take[0]])
        j = index.get_indexer(key)
        ok = (j >= 0) & (weak if kind else True)
        rows.append(g.index.to_numpy()[j[ok]])
        cols.append(np.flatnonzero(ok))
    M = sparse.csr_matrix((np.ones(sum(map(len, rows)), np.float32), (np.concatenate(rows), np.concatenate(cols))), shape=(len(cells_), len(d)))
    n, out = np.asarray(M.sum(axis=1)).ravel(), []
    assert (n == cells_["n"]).all()
    family = cells_.groupby(["level", "stake", "site"]).ngroup().to_numpy()
    # broad statements go first: regulars and weak players over all flops, then kinds of flop, then texture families, then everything
    plain = ((cells_["stake"] == ALL_STAKES) & (cells_["site"] == ALL_SITES)).to_numpy()
    whole = plain & (cells_["size"] == ALL_SIZES).to_numpy()
    big, level = cells_["who"].isin(["regulars", "weak players"]).to_numpy(), cells_["level"].to_numpy()
    turns = [whole & big & (level == "all"), whole & big & np.isin(level, BROAD), plain & np.isin(level, BROAD), whole & big & (level == "kind")]
    for a in [x for x in actions if x in READ_ACTIONS]:
        c = cells_[DIMS].merge(t[t["action"] == a], on=DIMS, how="left")
        rest, done = (d["y_" + a] - d["g_" + a]).to_numpy(float), np.zeros(len(c), bool)
        se, tol, df = c["se"].to_numpy(), c["tol"].to_numpy(), np.maximum(c["eff_players"].to_numpy() - 1, 1)
        for step in range(most):
            r = M @ rest / n
            p, q = 2 * student.sf(np.abs(r / se), df), np.ones(len(c))
            for f in np.unique(family):
                q[family == f] = bh(p[family == f])
            can = (q < Q) & (np.abs(r) >= tol)
            if not can.any():
                break
            can = next((can & m & ~done for m in turns if (can & m & ~done).any()), can)
            i = np.flatnonzero(can)[np.argmax(np.abs(r / se)[can])]
            out.append(c.iloc[[i]].assign(step=step + 1, beyond=r[i]))
            rest[M[i].indices] -= r[i]
            done[i] = True
    return pd.concat(out, ignore_index=True) if out else t.head(0).assign(step=[], beyond=[])
