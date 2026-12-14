"""Every decision in the local copy, one row each. This is the bottom layer of the library: nothing in it is averaged, so any
new filter is only a new way to group these rows.

A decision is named the same way as the spots in gto.db:
  family   pot type, last raiser, caller: srp_btn_bb, 3bp_bb_btn. limp_sb_bb = nobody raised (first to act, then the other player)
  line     the streets before this one, in letters: x check, b bet, c call, r raise ("xbc" = check, bet, call). Streets are split by /
  path     what happened on this street before the decision, same letters. Players take turns, so it also says who acts
"""
import numpy as np
import pandas as pd

from ..players import pools, stake_name
from . import copy, flops

HOME = copy.HOME / "decisions"
POS = {0: "btn", 1: "co", 2: "mp", 3: "ep", 4: "ep", 5: "ep", 6: "ep", 7: "ep", 8: "bb", 9: "sb"}
POT = {1: "limp", 2: "srp", 3: "3bp", 4: "4bp"}
WEAK = ("fish", "loose_passive", "unknown")
STREETS = {"flop": "f", "turn": "t", "river": "r"}


def players():
    """Player types, plus every stat a later filter may want. One row per player, over all stakes."""
    p = pd.read_parquet(copy.DATA / "discovery" / "players.parquet")
    t = p.groupby("id_player")[["hands", "vpip_n", "pfr_n"]].sum()
    t["type"] = pools(p)
    return t


def sites(hand_no, id_site):
    """Site label. All hands so far are GGPoker, whose hand numbers start with HD."""
    return np.where(hand_no.str.startswith("HD", na=False), "GGPoker", "site " + id_site.astype(str))


def heads_up(k):
    """Hands of pull k that were heads-up on the flop: one row per hand, columns of the player who acts first end in _0, last in _1."""
    h = pd.read_parquet(copy.COPY / f"hands_{k:03d}.parquet", filters=[("cnt_players_f", "==", 2)])
    s = pd.read_parquet(copy.COPY / f"seats_{k:03d}.parquet", filters=[("flg_f_saw", "==", True)])
    s = s[s["id_hand"].isin(h["id_hand"])].drop(columns=["cnt_players", "flg_f_saw"])
    ok = s.groupby("id_hand")["flg_f_has_position"].agg(["size", "sum"])
    ok = ok.index[(ok["size"] == 2) & (ok["sum"] == 1)]
    dropped = len(h) - len(ok)
    s = s[s["id_hand"].isin(ok)].set_index("id_hand")
    ip = s["flg_f_has_position"].astype(bool)
    d = h.merge(s[~ip].add_suffix("_0"), left_on="id_hand", right_index=True).merge(s[ip].add_suffix("_1"), left_on="id_hand", right_index=True)
    st = copy.state()
    d["bb"] = d["id_limit"].astype(str).map(st["limits"])
    act = {int(a): b for a, b in st["actions"].items()}
    for x in "pftr":
        for w in "01":
            d[f"{x}{w}"] = d.pop(f"id_action_{x}_{w}").map(act).fillna("")
    d["site"] = sites(d["hand_no"], d["id_site"])
    d["flop_id"] = flops.lookup()[d["card_1"], d["card_2"], d["card_3"]]
    ag, p0, p1 = d["str_aggressors_p"].fillna("8"), d["position_0"].map(POS), d["position_1"].map(POS)
    n, last = ag.str.len(), pd.to_numeric(ag.str[-1])
    first = np.where(last == d["position_0"], p0, np.where(last == d["position_1"], p1, "gone"))
    other = np.where(last == d["position_0"], p1, p0)
    kind = n.clip(upper=4).map(POT)
    limpers = np.where(last == d["position_0"], d["cnt_p_face_limpers_0"], d["cnt_p_face_limpers_1"])
    kind = np.where((n == 2) & (limpers > 0), "iso", kind)
    d["family"] = np.where(n == 1, "limp_" + p0 + "_" + p1, kind + "_" + pd.Series(first, d.index) + "_" + other)
    d["family"] = np.where(d["cnt_players"] == 2, "hu_", "") + d["family"]
    d["opener_0"] = (n > 1) & (last == d["position_0"])
    d["open_bb"] = np.maximum(d["amt_bet_p_0"], d["amt_bet_p_1"]) / d["bb"]
    print(f"  pull {k}: {len(d):,} heads-up flops, {dropped} left out (seats don't add up)", flush=True)
    return d


def replay(a, b):
    """The street as a list of (actor, path before, action, bets before). Players take turns, first to act starts."""
    out, path, k = [], "", 0
    seq = [x for p in zip(a.ljust(12), b.ljust(12)) for x in p]
    for i, x in enumerate(seq):
        if x == " ":
            break
        out.append((i % 2, path, x.lower(), k))
        path += x.lower()
        k += x in "BR"
    return out, path


def postflop(d, types):
    """One row per decision on every street of heads-up flops."""
    done = {"flop": pd.Series("", d.index)}
    frames = []
    base = {w: d[f"amt_bet_p_{w}"].astype(float) for w in "01"}
    for street, s in STREETS.items():
        pot0 = d[f"amt_pot_{s}"].astype(float)
        played = (d[f"{s}0"] != "") | (d[f"{s}1"] != "")
        key = d[f"{s}0"] + "|" + d[f"{s}1"]
        plans, paths = {}, {}
        for u in key[played].unique():
            plans[u], paths[u] = replay(*u.split("|"))
        plan = pd.DataFrame([(u, *r) for u, rs in plans.items() for r in rs], columns=["key", "who", "path", "action", "k"])
        # what each bet or raise on this street was made to: the bet, then the raises in turn
        bet0 = d[f"amt_{s}_bet_made_0"] > 0
        B, X = np.where(bet0, "0", "1"), np.where(bet0, "1", "0")
        pick = lambda c, w: np.where(w == "0", d[f"{c}_0"], d[f"{c}_1"]).astype(float)
        # PokerTracker's own effective stack can be the bigger of the two, so it is worked out here: what the shorter player has behind
        stack = np.minimum(d["amt_before_0"] - d["amt_bet_p_0"], d["amt_before_1"] - d["amt_bet_p_1"]).astype(float)
        stack = stack - np.maximum(base["0"] - d["amt_bet_p_0"], base["1"] - d["amt_bet_p_1"])     # left at the start of this street
        to = np.column_stack([np.zeros(len(d)), pick(f"amt_{s}_bet_made", B), pick(f"amt_{s}_raise_made", X), pick(f"amt_{s}_raise_made", B),
                              pick(f"amt_{s}_raise_made_2", X), pick(f"amt_{s}_raise_made_2", B)])
        to = np.minimum(to, np.maximum(stack.to_numpy(), 0)[:, None])
        r = pd.DataFrame({"row": np.flatnonzero(played), "key": key[played].to_numpy()}).merge(plan, on="key").sort_values("row", kind="stable")
        r = r[r["k"] < 5]
        i, k, w = r["row"].to_numpy(), r["k"].to_numpy(), r["who"].to_numpy()
        now, mine = to[i, k], np.where(k > 0, to[i, np.maximum(k - 1, 0)], 0)
        nxt = to[i, np.minimum(k + 1, 5)]
        bb, p0 = d["bb"].to_numpy()[i], pot0.to_numpy()[i]
        col = lambda c: np.where(w == 0, d[f"{c}_0"].to_numpy()[i], d[f"{c}_1"].to_numpy()[i])
        opp = lambda c: np.where(w == 1, d[f"{c}_0"].to_numpy()[i], d[f"{c}_1"].to_numpy()[i])
        agg = r["action"].isin(["b", "r"]).to_numpy()
        put = np.where(w == 0, base["0"].to_numpy()[i], base["1"].to_numpy()[i]) + mine
        f = pd.DataFrame({
            "id_hand": d["id_hand"].to_numpy()[i], "actor": col("id_player"), "villain": opp("id_player"), "site": d["site"].to_numpy()[i],
            "bb": bb, "date": d["date_played"].to_numpy()[i], "cnt_players": d["cnt_players"].to_numpy()[i], "family": d["family"].to_numpy()[i],
            "line": done["flop"].to_numpy()[i], "path": r["path"].to_numpy(), "action": r["action"].to_numpy(), "flop_id": d["flop_id"].to_numpy()[i],
            "turn": d["card_4"].to_numpy()[i], "river": d["card_5"].to_numpy()[i],
            "pot_bb": (p0 + now + mine) / bb, "call_bb": (now - mine) / bb, "street_pot_bb": p0 / bb,
            "faced_pct": np.where(k > 0, 100 * (now - mine) / (p0 + 2 * mine), np.nan),                # what must be called, as % of the pot before it
            "made_pct": np.where(agg, 100 * (nxt - now) / (p0 + 2 * now), np.nan),
            "bet_pct": np.where(k > 0, 100 * to[i, 1] / p0, np.nan),                                    # first bet of this street
            "eff_bb": stack.to_numpy()[i] / bb, "open_bb": d["open_bb"].to_numpy()[i], "net_bb": (col("amt_won") + put) / bb,
            "showdown": col("flg_showdown").astype(bool), "won": col("flg_won_hand").astype(bool),
        })
        for e, c in (("f", "flop_bet_pct"), ("t", "turn_bet_pct")):
            if street != "flop" and (e == "f" or street == "river"):
                m = np.maximum(d[f"amt_{e}_bet_made_0"], d[f"amt_{e}_bet_made_1"]).astype(float) / d[f"amt_pot_{e}"].astype(float)
                f[c] = 100 * m.to_numpy()[i]
        for c, n in (("actor", "actor_type"), ("villain", "villain_type")):
            f[n] = f[c].map(types).fillna("unknown")
        f["stake"] = stake_name(f["bb"])
        frames.append((street, f))
        done["flop"] = done["flop"] + np.where(done["flop"] != "", "/", "") + key.map(paths).fillna("")
        for x in "01":
            base[x] = base[x] + d[f"amt_bet_{s}_{x}"]
    return dict(frames)


F32 = ["pot_bb", "call_bb", "street_pot_bb", "faced_pct", "made_pct", "bet_pct", "eff_bb", "open_bb", "net_bb", "bb", "flop_bet_pct", "turn_bet_pct"]
CAT = ["site", "family", "line", "path", "action", "actor_type", "villain_type", "stake"]


def build():
    """Rebuilds the decision files from the local copy."""
    HOME.mkdir(parents=True, exist_ok=True)
    types = players()["type"]
    for p in copy.files("hands"):
        k = int(p.stem.split("_")[1])
        d = heads_up(k)
        for street, f in postflop(d, types).items():
            f = f.astype({c: "float32" for c in F32 if c in f} | {c: "category" for c in CAT})
            f.to_parquet(HOME / f"{street}_{k:03d}.parquet", index=False, compression="zstd")
            print(f"  {street}: {len(f):,} decisions", flush=True)


def load(street, **filters):
    """Decisions on a street, e.g. load("flop", family="srp_btn_bb", path="xb")."""
    flt = [(c, "==", v) if isinstance(v, str) else (c, "in", list(v)) for c, v in filters.items()]
    t = pd.concat([pd.read_parquet(p, filters=flt or None) for p in sorted(HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in CAT:
        t[c] = t[c].astype(str)
    return t
