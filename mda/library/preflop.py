"""Every preflop decision, named by what the player faces: "btn first in", "bb vs btn raise", "co vs btn 3-bet".

PokerTracker keeps who called and raised, in order (str_actors_p), and who raised (str_aggressors_p). Together with the seats
that is enough to replay the round. Each different pattern is replayed once, then joined to all hands that have it.
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..players import stake_name
from . import copy
from .decisions import HOME, POS, players, sites

ORDER = {p: i for i, p in enumerate([7, 6, 5, 4, 3, 2, 1, 0, 9, 8])}           # who acts first before the flop


def events(actors, aggressors):
    """[(seat, is a raise), ...]. A player can only act again after someone raised, so matching raises in order is exact."""
    raises, out = list(aggressors[1:]), []
    for a in actors:
        r = bool(raises) and raises[0] == a
        out.append((int(a), r))
        if r:
            raises.pop(0)
    return out


def _turns(ev, pos, letters):
    """How many of the events happened before each decision of this player."""
    mine = [i for i, (p, _) in enumerate(ev) if p == pos]
    me, out, acted = ORDER[pos], [], 0
    for j, a in enumerate(letters):
        if a in "CR":
            out.append(mine[acted] if acted < len(mine) else len(ev))
            acted += 1
            continue
        if j and not acted:                                              # checked a posted blind earlier, then faces a raise
            out.append(len(ev))
            continue
        # a fold or check leaves no event: walk the table until it is our turn
        i = mine[acted - 1] + 1 if acted and acted <= len(mine) else 0
        last = 0 if acted else -1
        while i < len(ev):
            o = ORDER[ev[i][0]]
            step = (o - me) % 10 if acted else o
            if step <= last or (not acted and o > me):
                break
            last, i = step, i + 1
        out.append(i)
    return out


def describe(ev, pos, n_before, two_players=False):
    """(name, raises before, chips already in by level: {seat: level}, own level). Levels: 0 nothing or a blind, -1 a limp, 1.. the raise."""
    level, k, last, callers, limpers, limp = {}, 0, None, 0, 0, None
    for p, r in ev[:n_before]:
        if r:
            k, last, callers = k + 1, p, 0
            level[p] = k
        elif k:
            callers += 1
            level[p] = k
        else:
            limpers, limp = limpers + 1, p
            level[p] = -1
    me, own = POS[pos], level.get(pos)
    if k == 0:
        name = f"{me} first in" if not limpers else f"{me} vs {POS[limp]} limp" if limpers == 1 else f"{me} vs limps"
    else:
        what = {1: "raise", 2: "3-bet", 3: "4-bet"}.get(k, "5-bet or more")
        before = {None: "" if k == 1 else "cold ", -1: "after limping ", 1: "", 2: ""}.get(own, "")
        if own == k - 1 and k >= 2:
            raised = [p for p, r in ev[:n_before] if r]
            before = "" if pos in raised else "after calling "
        name = f"{me} {before}vs {POS[last]} {what}" + (" and a call" if callers == 1 else " and calls" if callers else "")
    return ("hu " if two_players else "") + name, k, level, own


def patterns(u):
    """u: distinct (cnt_players, str_actors_p, str_aggressors_p, position, action). One row per decision of each."""
    rows = []
    for x in u.itertuples(index=False):
        ev = events(x.actors, x.aggressors)
        for j, (a, n) in enumerate(zip(x.action, _turns(ev, x.position, x.action))):
            name, k, level, own = describe(ev, x.position, n, x.cnt_players == 2)
            c = np.zeros(7)                                                       # how many players have each raise in: 1..5, limps in 0
            for p, l in level.items():
                c[0 if l == -1 else min(l, 5)] += 1
            mine = own if own is not None else 0
            rows.append((*x, j, name, a.lower(), k, mine, float(9 not in level), float(8 not in level), *c[:6]))       # blinds still lying there
    return pd.DataFrame(rows, columns=[*u.columns, "j", "spot", "act", "k", "own", "small", "big", "c0", "c1", "c2", "c3", "c4", "c5"])


def build(chunk=2_000_000):
    """Writes data/library/decisions/preflop_N.parquet. The file holds every preflop decision of every player."""
    HOME.mkdir(parents=True, exist_ok=True)
    st, types = copy.state(), players()["type"]
    acts = {int(a): b for a, b in st["actions"].items()}
    limits = {int(a): b for a, b in st["limits"].items()}
    cols = ["id_hand", "id_player", "position", "cnt_players", "id_action_p", "amt_p_raise_made", "amt_p_raise_made_2", "amt_p_effective_stack", "amt_before",
            "amt_won", "amt_bet_p"]
    for hp in copy.files("hands"):
        k = int(hp.stem.split("_")[1])
        h = pd.read_parquet(hp, columns=["id_hand", "id_limit", "id_site", "hand_no", "date_played", "str_actors_p", "str_aggressors_p"])
        h["bb"] = h.pop("id_limit").map(limits)
        h["site"] = pd.Categorical(sites(h.pop("hand_no"), h.pop("id_site")))
        h["actors"], h["aggressors"] = [h.pop(c).fillna(d).astype("category") for c, d in (("str_actors_p", ""), ("str_aggressors_p", "8"))]
        h = h.set_index("id_hand")
        f, w, n = pq.ParquetFile(copy.COPY / f"seats_{k:03d}.parquet"), None, 0
        out, rest = HOME / f"preflop_{k:03d}.parquet", None
        groups = f.num_row_groups
        for i in range(groups):
            s = f.read_row_group(i, columns=cols).to_pandas()
            s = s if rest is None else pd.concat([rest, s], ignore_index=True)
            if i < groups - 1:
                if len(s) < chunk:
                    rest = s
                    continue
                last = s["id_hand"].iloc[-1]                                       # the hand at the edge may go on in the next part
                rest, s = s[s["id_hand"] == last], s[s["id_hand"] != last]
            d = _chunk(s, h, acts, types)
            tb = pa.Table.from_pandas(d, preserve_index=False)
            w = w or pq.ParquetWriter(out, tb.schema, compression="zstd")
            w.write_table(tb)
            n += len(d)
            print(f"  preflop: {n:,} decisions", end="\r", flush=True)
        w.close()
        print(f"  preflop: {n:,} decisions", flush=True)


def _chunk(s, h, acts, types):
    s = s.drop_duplicates(["id_hand", "position"]).join(h, on="id_hand", how="inner")
    s["action"] = s.pop("id_action_p").map(acts).fillna("").str.lstrip("S")          # S = posted before the deal
    s["actors"], s["aggressors"] = s["actors"].astype(str), s["aggressors"].astype(str)
    # what every raise was made to, in bb: the raiser's own first or second raise
    size = s.set_index(["id_hand", "position"])
    hands = s.drop_duplicates("id_hand")[["id_hand", "aggressors", "bb"]].reset_index(drop=True)
    R, behind = np.full((len(hands), 6), np.nan), np.full((len(hands), 6), np.nan)          # raise sizes, and the stacks of the raisers
    for q in range(1, 6):
        has = (hands["aggressors"].str.len() > q).to_numpy()
        if not has.any():
            break
        who = hands["aggressors"][has].str[q].astype(int).to_numpy()
        again = np.array([a[1:q].count(a[q]) for a in hands["aggressors"][has]])
        x = size[["amt_p_raise_made", "amt_p_raise_made_2", "amt_before"]].reindex(pd.MultiIndex.from_arrays([hands["id_hand"][has], who])).to_numpy()
        R[has, q] = np.where(again == 0, x[:, 0], np.where(again == 1, x[:, 1], np.nan)) / hands["bb"][has]
        behind[has, q] = x[:, 2] / hands["bb"][has]
    s["row"] = s["id_hand"].map(pd.Series(np.arange(len(hands)), hands["id_hand"]))
    key = ["cnt_players", "actors", "aggressors", "position", "action"]
    d = s.merge(patterns(s[key].drop_duplicates()), on=key)
    r, k, own = R[d["row"].to_numpy()], d["k"].to_numpy(), d["own"].to_numpy()
    sb = np.where(d["bb"].round(2).isin([.05, .25]), .4, .5)                      # NL5 and NL25 have a small blind of 0.4bb
    blind = np.select([d["position"] == 9, d["position"] == 8], [sb, 1.], 0.)
    at = lambda q: np.where(q >= 1, r[np.arange(len(d)), np.clip(q, 1, 5)], np.where(q == -1, 1., blind))
    c = d[[f"c{q}" for q in range(6)]].to_numpy()
    pot = d["small"].to_numpy() * sb + d["big"].to_numpy() + c[:, 0] + np.where(c[:, 1:] > 0, c[:, 1:] * r[:, 1:], 0).sum(axis=1)
    now = np.where(k > 0, at(k), 1.)
    # facing a raise: the shorter of the two stacks. PokerTracker's effective stack can belong to someone else at the table
    stack = np.where(k > 0, np.fmin((d["amt_before"] / d["bb"]).to_numpy(), behind[d["row"].to_numpy(), np.clip(k, 1, 5)]), (d["amt_p_effective_stack"] / d["bb"]).to_numpy())
    mine = at(own)
    nxt = r[np.arange(len(d)), np.clip(k + 1, 1, 5)]
    put = np.where(own == 0, blind, mine)
    out = pd.DataFrame({"id_hand": d["id_hand"], "actor": d["id_player"], "site": d["site"], "bb": d["bb"].astype("float32"), "date": d["date_played"],
                        "cnt_players": d["cnt_players"], "spot": d["spot"], "action": d["act"], "pot_bb": pot, "call_bb": np.minimum(now, stack) - mine,
                        "faced_to_bb": np.where(k > 0, now, np.nan), "made_to_bb": np.where(d["act"] == "r", nxt, np.nan), "eff_bb": stack,
                        "net_bb": d["amt_won"] / d["bb"] + put, "stake": stake_name(d["bb"]), "actor_type": d["id_player"].map(types).fillna("unknown")})
    f32 = ["pot_bb", "call_bb", "faced_to_bb", "made_to_bb", "eff_bb", "net_bb"]
    out[f32] = out[f32].astype("float32")
    for x in ("spot", "action", "stake", "actor_type", "site"):
        out[x] = out[x].astype(str)
    return out
