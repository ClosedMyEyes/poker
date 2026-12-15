"""How big to bet and raise a strong hand, by player type. No GTO numbers: the pool's own answers, priced with the cards they show.

River bets. Every first river bet somebody had to answer, in pots that started with four or more players at the table. The player who
answers is shown whenever he calls, so for each group of hands the bettor could hold we know how many there are on that board and how
often they beat the hand that called (ties count half, the caller's cards are taken out). The groups are classes of hand (top pair to full
house) and how close to the nuts the hand is (the share of all other hands it beats on that board). A bet is priced against checking:
  he folds    0. Cautious: when he folds a better hand the bet won the pot.
  he calls    e x (bet - extra rake) - (1 - e) x bet, e the share of the group that beats his hand
  he raises   the better of folding and calling for the group, on the hands of the raisers who were shown
Each size is compared with three quarters of the pot in the same spots (seat, pot type, line, board, high card, stack to pot).

River raises. Every first raise of a river bet, answered by the bettor. Priced against just calling: he folds 0, he calls
e x (raise - extra rake) - (1 - e) x raise, he re-raises: the group calls or folds, whichever is better on average.

Flop and turn raises, and 3-bets before the flop: how often a player folds to each size and how much he puts in. Not priced.

Rake is 5% of the pot up to the stake's cap, plus 1 bb at 30 bb or more, as measured in the hands (mda/rake.py). A size is only "better" when it beats three quarters of the pot in both halves of the
hands (odd and even days), and when it is bigger, wins at least 5 bb back per 100 bb of extra bet at the low end of its range.
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mda.cards import CLASS_ORDER, board_group, board_numbers, classify, decode
from mda.deal import HANDS, INDEX, deal

from .. import rake as site
from .. import rules
from . import copy, decisions, store

HOME = copy.HOME / "value"
TYPE = {k: v for k, v in rules.TYPE_NAMES.items() if k != "nit"}
WEAK = tuple(rules.TYPE_NAMES[k] for k in rules.WEAK)
CLASSES = {"top pair": ["top_pair"], "overpair": ["overpair"], "two pair": ["two_pair"], "set": ["set"], "trips": ["trips"],
           "straight": ["straight"], "flush": ["flush"], "full house": ["full_house", "quads_plus"]}
NUTS = {"top 3%": (97, 101), "top 3-7%": (93, 97), "top 7-15%": (85, 93), "top 15-30%": (70, 85)}
GROUPS = list(NUTS) + list(CLASSES)
SIZES = rules.BET_EDGES, rules.BET_NAMES                    # the shared rules (docs/RULES.md)
RAISES = rules.RAISE_EDGES, rules.RAISE_NAMES
BASE = rules.BASE
STRATA = ["seat", "pot", "board", "high", "spr", "line"]
SPLITS = {"type": "player type", "deep": "stack behind", "board": "board", "stake": "stake"}
SWING = rules.SWING                                         # bb back per 100 bb of extra bet, at the low end
COLS = ["id_hand", "actor", "villain", "date", "family", "line", "path", "action", "pot_bb", "call_bb", "street_pot_bb", "faced_pct", "eff_bb",
        "cnt_players", "actor_type", "stake"]


def rake(x, stake=None, seats=None):
    return site.rake(x, stake, seats)


def bet_gain(e, bet, pot, stake=None, seats=None):
    """A called river bet against checking, in bb: e is how often our hand beats his."""
    return e * (bet - (rake(pot + 2 * bet, stake, seats) - rake(pot, stake, seats))) - (1 - e) * bet


def raised_gain(e, bet, more, pot, call, stake=None, seats=None):
    """Our bet was raised by `more`: call it, or fold and lose the bet and the pot we would have won by checking."""
    r = rake(pot, stake, seats)
    return np.where(call, e * (bet + more - (rake(pot + 2 * bet + 2 * more, stake, seats) - r)) - (1 - e) * (bet + more), -bet - e * (pot - r))


def _decisions(street, paths, extra=(), anyone=False):
    """Answers to a bet or raise in pots that started with four or more players at the table. anyone: keep nits too."""
    d = pd.concat([pd.read_parquet(p, columns=COLS + list(extra)) for p in sorted(decisions.HOME.glob(f"{street}_*.parquet"))], ignore_index=True)
    for c in ("family", "line", "path", "action", "actor_type", "stake"):
        d[c] = d[c].astype(str)
    return d[d["path"].isin(paths) & (d["call_bb"] > 0) & (d["eff_bb"] > 0) & (d["cnt_players"] >= 4) & ~d["family"].str.startswith("hu_")
             & (anyone | d["actor_type"].isin(TYPE))].reset_index(drop=True)


def _cards():
    board = pd.read_parquet(copy.files("hands")[0], columns=["id_hand", "card_1", "card_2", "card_3", "card_4", "card_5"]).set_index("id_hand")
    seats = pq.read_table(copy.files("seats")[0], columns=["id_hand", "id_player", "holecard_1", "holecard_2"], filters=[("holecard_1", ">", 0)]).to_pandas()
    return board, seats.set_index(["id_hand", "id_player"])


def groups(boards, hands, known, batch=2500):
    """For every group of hands: how many of them there are on each board (the known hand's cards taken out), and how often they beat
    the known hand. boards are PT4 ids (1-52), hands 0-51."""
    out = {f"{x}_{g}": np.full(len(boards), np.nan, np.float32) for g in GROUPS for x in ("n", "e")}
    code = {g: [CLASS_ORDER.index(c) for c in cs] for g, cs in CLASSES.items()}
    for a in range(0, len(boards), batch):
        j = slice(a, a + batch)
        score, cls = deal(boards[j])
        k, v = known[j], hands[j]
        valid = cls >= 0
        srt = np.sort(np.where(valid, score, np.iinfo(score.dtype).max), axis=1)
        cnt = valid.sum(1)
        lo = np.stack([np.searchsorted(srt[i], score[i], "left") for i in range(len(srt))])
        hi = np.stack([np.searchsorted(srt[i], score[i], "right") for i in range(len(srt))])
        pct = 100 * (lo + (hi - lo - 1) / 2) / np.maximum(cnt - 1, 1)[:, None]          # share of the other hands each hand beats
        own = score[np.arange(len(v)), np.where(k, INDEX[np.maximum(v[:, 0], 0), np.maximum(v[:, 1], 0)], 0)][:, None]
        free = valid.copy()
        for c in (0, 1):
            free &= ~((HANDS[:, c][None] == v[:, 0:1]) | (HANDS[:, c][None] == v[:, 1:2])) | ~k[:, None]
        beat = np.where(score > own, 1., np.where(score == own, .5, 0.))
        masks = {g: free & (pct >= lo_) & (pct < hi_) for g, (lo_, hi_) in NUTS.items()} | {g: free & np.isin(cls, c) for g, c in code.items()}
        for g, m in masks.items():
            n = m.sum(1)
            out[f"n_{g}"][j] = n
            out[f"e_{g}"][j] = np.where(k & (n > 0), (beat * m).sum(1) / np.maximum(n, 1), np.nan)
    return pd.DataFrame(out)


def _spots(d, boards):
    b = board_numbers(boards)
    d["board"], d["high"] = board_group(b)
    d["spr"] = pd.cut(d["eff_bb"] / d["street_pot_bb"], [0, .6, 1.2, 2.5, 1e4], labels=["under 0.6", "0.6-1.2", "1.2-2.5", "over 2.5"]).astype(str)
    d["deep"] = pd.cut(d["eff_bb"] / d["street_pot_bb"], [0, 1.5, 3, 1e4], labels=["under 1.5 pots", "1.5 to 3 pots", "over 3 pots"]).astype(str)
    d["pot"] = d["family"].str.split("_").str[0]
    d["half"] = rules.half(d["date"])
    d["type"] = d["actor_type"].map(TYPE)
    d["who"] = np.where(d["type"] == "regulars", "regulars", "weak players")
    return d


def _cached(name, make):
    """Hand groups take minutes: keep them until the decisions change."""
    stamp = [p.stat().st_mtime for p in sorted(decisions.HOME.glob("river_*.parquet"))] + [copy.files("seats")[0].stat().st_mtime]
    f, s = HOME / f"{name}.parquet", HOME / f"{name}.json"
    if f.exists() and s.exists() and json.loads(s.read_text()) == stamp:
        return pd.read_parquet(f)
    HOME.mkdir(parents=True, exist_ok=True)
    t = make()
    t.to_parquet(f)
    s.write_text(json.dumps(stamp))
    return t


def river_bets():
    """Every first river bet that was answered, with the groups of hands the bettor could hold and what the bettor's possible hands
    would have done against the caller's (and the raiser's) shown hand."""
    def make():
        d = _decisions("river", ["b", "xb"])
        board, seats = _cards()
        boards = board.loc[d["id_hand"]].to_numpy(int)
        his = seats.reindex(pd.MultiIndex.from_arrays([d["id_hand"], d["actor"]])).fillna(0).to_numpy(int) - 1
        d["known"] = (his >= 0).all(1)
        r = _decisions("river", ["br", "xbr"], anyone=True).drop_duplicates(["id_hand", "actor"]).set_index(["id_hand", "actor"])["call_bb"]
        d["raise_more"] = r.reindex(pd.MultiIndex.from_arrays([d["id_hand"], d["villain"]])).to_numpy()
        d = pd.concat([_spots(d, boards), groups(boards, his, d["known"].to_numpy())], axis=1)
        return d
    d = _cached("river_bets", make)
    d["size"] = pd.cut(d["faced_pct"], SIZES[0], labels=SIZES[1]).astype(str)
    d["seat"] = np.where(d["path"] == "xb", "last", "first")
    return d[d["size"] != "nan"]


def river_raises():
    """Every first raise of a river bet, answered by the bettor, with his groups of hands against the hand that called or re-raised."""
    def make():
        d = _decisions("river", ["br", "xbr"])
        board, seats = _cards()
        boards = board.loc[d["id_hand"]].to_numpy(int)
        his = seats.reindex(pd.MultiIndex.from_arrays([d["id_hand"], d["actor"]])).fillna(0).to_numpy(int) - 1
        d["known"] = (his >= 0).all(1)
        r = _decisions("river", ["brr", "xbrr"], anyone=True).drop_duplicates(["id_hand", "actor"]).set_index(["id_hand", "actor"])["call_bb"]
        d["reraise_more"] = r.reindex(pd.MultiIndex.from_arrays([d["id_hand"], d["villain"]])).to_numpy()
        return pd.concat([_spots(d, boards), groups(boards, his, d["known"].to_numpy())], axis=1)
    d = _cached("river_raises", make)
    d["bet"] = (d["pot_bb"] - d["street_pot_bb"] - d["call_bb"]) / 2
    d["times"] = (d["bet"] + d["call_bb"]) / d["bet"]
    d["size"] = pd.cut(d["times"], RAISES[0], labels=RAISES[1]).astype(str)
    return d[(d["size"] != "nan") & (d["bet"] > 0)]


def price_bets(d, g):
    """One row per bet for group g: weight (how many hands of the group), gain in % of the pot against checking."""
    n, e = d[f"n_{g}"].to_numpy(float), d[f"e_{g}"].to_numpy(float)
    pot, bet, more = d["street_pot_bb"].to_numpy(float), d["call_bb"].to_numpy(float), np.nan_to_num(d["raise_more"].to_numpy(float))
    called, raised = (d["action"] == "c").to_numpy(), (d["action"] == "r").to_numpy()
    shown = raised & d["known"].to_numpy()
    cell = pd.Series(np.where(shown, e, np.nan)).groupby([d["who"].to_numpy(), d["seat"].to_numpy(), d["size"].to_numpy()]).transform("mean").to_numpy()
    er = np.where(shown, e, cell)                           # raisers who were not shown: the shown raisers of the same type, seat and size
    st, seats = d["stake"].to_numpy(), d["cnt_players"].to_numpy()
    call = np.nanmean(raised_gain(er, bet, more, pot, True, st, seats)[raised]) > np.nanmean(raised_gain(er, bet, more, pot, False, st, seats)[raised])
    gain = np.where(called, bet_gain(e, bet, pot, st, seats), np.where(raised, raised_gain(er, bet, more, pot, call, st, seats), 0.))
    keep = n > 0
    return d[keep].assign(w=n[keep], gp=100 * gain[keep] / pot[keep], e=np.where(called, e, np.nan)[keep], called=called[keep], bet=bet[keep], group=g)


def price_raises(d, g):
    n, e = d[f"n_{g}"].to_numpy(float), d[f"e_{g}"].to_numpy(float)
    pot = d["street_pot_bb"].to_numpy(float) + 2 * d["bet"].to_numpy(float)
    more, again = d["call_bb"].to_numpy(float), np.nan_to_num(d["reraise_more"].to_numpy(float))
    called, raised = (d["action"] == "c").to_numpy(), (d["action"] == "r").to_numpy()
    shown = raised & d["known"].to_numpy()
    cell = pd.Series(np.where(shown, e, np.nan)).groupby(d["who"].to_numpy()).transform("mean").to_numpy()
    er = np.where(shown, e, cell)
    st, seats = d["stake"].to_numpy(), d["cnt_players"].to_numpy()
    call = np.nanmean(raised_gain(er, more, again, pot, True, st, seats)[raised]) > np.nanmean(raised_gain(er, more, again, pot, False, st, seats)[raised])
    gain = np.where(called, bet_gain(e, more, pot, st, seats), np.where(raised, raised_gain(er, more, again, pot, call, st, seats), 0.))
    keep = n > 0
    return d[keep].assign(w=n[keep], gp=100 * gain[keep] / pot[keep], e=np.where(called, e, np.nan)[keep], called=called[keep], bet=more[keep],
                          seat="any", pot_after=pot[keep], group=g)


def _clustered(v, by):
    """Weighted mean gain per group and its standard error, with each player's bets kept together."""
    v = v.assign(wg=v["w"] * v["gp"])
    t = v.groupby(by, observed=True).agg(n=("w", "size"), w=("w", "sum"), wg=("wg", "sum"))
    t["gain"] = t["wg"] / t["w"]
    a = v.groupby(by + ["actor"], observed=True).agg(w=("w", "sum"), wg=("wg", "sum")).join(t[["gain"]], on=by)
    a["u2"] = (a["wg"] - a["gain"] * a["w"]) ** 2
    t["se"] = np.sqrt(a.groupby(by, observed=True)["u2"].sum()) / t["w"]
    return t


def compare(v, by):
    """Each size against three quarters of the pot in the same spots, spots weighted by how often the size itself was used there."""
    t = _clustered(v, by + ["size"])
    x = v.assign(wg=v["w"] * v["gp"], wb=v["w"] * v["bet"], wp=v["w"] * v["street_pot_bb"], wc=v["called"] * 1.)
    more = x.groupby(by + ["size"], observed=True).agg(wb=("wb", "sum"), wp=("wp", "sum"), called=("wc", "mean"), won=("e", "mean"))
    t = t.join(more)
    t["bet"], t["pot"] = t["wb"] / t["w"], t["wp"] / t["w"]
    keys = list(dict.fromkeys(by + STRATA))
    cell = x.groupby(keys + ["size"], observed=True).agg(wg=("wg", "sum"), w=("w", "sum")).reset_index()
    cell["m"] = cell["wg"] / cell["w"]
    base = cell[cell["size"] == BASE].set_index(keys)["m"].rename("b")
    c = cell.join(base, on=keys, how="inner")
    c["d"] = (c["m"] - c["b"]) * c["w"]
    s = c.groupby(by + ["size"], observed=True).agg(d=("d", "sum"), same=("w", "sum"))
    t = t.join(s)
    t["vs"] = t["d"] / t["same"]
    t = t.reset_index()
    b = t[t["size"] == BASE].set_index(by)[["se", "bet"]].rename(columns={"se": "se_b", "bet": "bet_b"})
    t = t.join(b, on=by)
    t["pm_vs"] = 1.96 * np.hypot(t["se"], t["se_b"])
    t["pm"] = 1.96 * t["se"]
    t["called"], t["won"], t["same"] = 100 * t["called"], 100 * t["won"], 100 * t["same"] / t["w"]
    t["bb"], t["vs_bb"], t["extra"] = t["gain"] * t["pot"] / 100, t["vs"] * t["pot"] / 100, t["bet"] - t["bet_b"]
    return t.drop(columns=["wg", "wb", "wp", "d", "se", "se_b", "bet_b"])


def _halves(v, by, how):
    h = how(v, by + ["half"])
    col = "vs" if "vs" in h else "gain"
    return h.pivot_table(index=by + ["size"], columns="half", values=col, observed=True).rename(columns=lambda c: f"{c}_half")


def bet_table():
    """River bets: every group, player type and seat, each size against three quarters of the pot, with both halves."""
    d = river_bets()
    rows, splits = [], []
    for g in GROUPS:
        v = price_bets(d, g)
        by = ["who", "seat", "group"]
        t = compare(v, by).join(_halves(v, by, compare), on=by + ["size"])
        rows.append(t)
        for s in SPLITS:
            x = compare(v, by + [s]).rename(columns={s: "value"}).assign(split=s)
            splits.append(x[x["n"] >= 100])
    t = pd.concat(rows, ignore_index=True)
    t["verdict"] = _verdict(t, "vs")
    return t, pd.concat(splits, ignore_index=True)


def raise_table():
    """River raises: every group and player type, each size against just calling, with both halves."""
    d = river_raises()
    rows = []
    for g in GROUPS:
        v = price_raises(d, g)
        by = ["who", "group"]
        t = _clustered(v, by + ["size"])
        x = v.assign(wb=v["w"] * v["bet"], wp=v["w"] * v["pot_after"])
        t = t.join(x.groupby(by + ["size"], observed=True).agg(wb=("wb", "sum"), wp=("wp", "sum"), called=("called", "mean"), won=("e", "mean"),
                                                                 reraised=("action", lambda a: (a == "r").mean()), times=("times", "median")))
        t["extra"], t["pot"] = t["wb"] / t["w"], t["wp"] / t["w"]
        t["pm"], t["bb"] = 1.96 * t["se"], t["gain"] * t["pot"] / 100
        t[["called", "won", "reraised"]] *= 100
        t = t.reset_index().join(_halves(v, by, lambda z, b: _clustered(z, b + ["size"]).reset_index()), on=by + ["size"])
        rows.append(t.drop(columns=["wg", "wb", "wp", "se"]))
    t = pd.concat(rows, ignore_index=True)
    t["vs"], t["pm_vs"], t["vs_bb"] = t["gain"], t["pm"], t["bb"]
    t["verdict"] = _verdict(t, "gain", base=False)
    return t.drop(columns=["vs", "pm_vs", "vs_bb"])


def _verdict(t, col, base=True):
    """better: beats the base size (or calling) by more than the range, in both halves, and pays for its swings when bigger.
    swings: better but under 5 bb back per 100 bb of extra bet. worse: loses by more than the range. same: the rest."""
    up = (t["vs"] - t["pm_vs"] > 0) & (t["odd_half"] > 0) & (t["even_half"] > 0)
    low = (t["vs"] - t["pm_vs"]) * t["vs_bb"] / t["vs"].where(t["vs"] != 0)          # the low end of the range, in bb
    pays = (t["extra"] <= 0) | (100 * low / t["extra"].clip(lower=.01) >= SWING)
    v = np.select([up & pays, up, t["vs"] + t["pm_vs"] < 0], ["better", "swings", "worse"], "same")
    return np.where(t["size"] == BASE, "base", v) if base else v


def raises_before_river():
    """Flop and turn raises of a bet: how the bettor answers each size, how much he puts in from then on (this street and later, as % of
    the pot before the raise), and how often he calls with less than top pair when shown."""
    hands, seats = _cards()
    final = pd.read_parquet(copy.files("hands")[0], columns=["id_hand", "amt_pot"]).set_index("id_hand")["amt_pot"]
    out = []
    for street, k in (("flop", 3), ("turn", 4)):
        d = _decisions(street, ["br", "xbr"], extra=["bb"])
        d["bet"] = (d["pot_bb"] - d["street_pot_bb"] - d["call_bb"]) / 2
        d = d[(d["eff_bb"] >= 20) & (d["bet"] > 0)]
        out.append(d.assign(street=street, k=k))
    d = pd.concat(out, ignore_index=True)
    d["size"] = pd.cut((d["bet"] + d["call_bb"]) / d["bet"], RAISES[0], labels=RAISES[1]).astype(str)
    d = d[d["size"] != "nan"].reset_index(drop=True)
    before = d["street_pot_bb"] + 2 * d["bet"]                                  # the pot once the bet was matched, before the raise
    end = final.reindex(d["id_hand"]).to_numpy() / d["bb"].to_numpy()
    folded = (d["action"] == "f").to_numpy()
    d["now"] = 100 * np.where(folded, 0, d["call_bb"]) / before
    d["adds"] = 100 * np.where(folded, 0, d["call_bb"] + np.maximum(end - d["pot_bb"] - d["call_bb"], 0) / 2) / before
    cards = seats.reindex(pd.MultiIndex.from_arrays([d["id_hand"], d["actor"]]))
    shown = ((d["action"] == "c").to_numpy() & cards["holecard_1"].notna().to_numpy())
    board = hands.loc[d["id_hand"][shown]].to_numpy(int)
    h = cards[shown][["holecard_1", "holecard_2"]].to_numpy(int)
    below = np.full(len(d), np.nan)
    below[shown] = [_below_top_pair(x, b[:k]) for x, b, k in zip(h, board, d["k"][shown])]
    d["below_top_pair"] = below
    d["type"] = d["actor_type"].map(TYPE)
    g = d.groupby(["street", "type", "size"]).agg(n=("action", "size"), fold=("action", lambda a: 100 * (a == "f").mean()),
                                                   reraise=("action", lambda a: 100 * (a == "r").mean()), now=("now", "mean"), adds=("adds", "mean"),
                                                   shown=("below_top_pair", "count"), below_top_pair=("below_top_pair", "mean")).reset_index()
    g["below_top_pair"] *= 100
    return g


def _below_top_pair(hole, board):
    try:
        c = classify(decode(hole[0]), decode(hole[1]), [decode(x) for x in board])
    except ValueError:                                      # four-card boards that are two pair by themselves
        return np.nan
    return float(c in ("air_nothing", "air_missed_draw", "high_card", "weak_pair", "second_pair"))


SEAT = {"sb": 0, "bb": 1, "ep": 2, "mp": 3, "co": 4, "btn": 5}


def threebets():
    """An opener facing a 3-bet: how often he folds, calls and 4-bets by the size of the 3-bet (times his open), and what he puts in."""
    d = pd.concat([pd.read_parquet(p, columns=["id_hand", "actor", "spot", "action", "call_bb", "faced_to_bb", "eff_bb", "cnt_players", "actor_type", "date"])
                   for p in sorted(decisions.HOME.glob("preflop_*.parquet"))], ignore_index=True)
    d["spot"] = d["spot"].astype(str)
    x = d["spot"].str.extract(r"^(\w+) vs (\w+) 3-bet$")
    d = d[x[0].notna() & d["actor_type"].isin(TYPE) & (d["eff_bb"] >= 70) & (d["cnt_players"] >= 4)].copy()
    x = x.loc[d.index]
    d["open_to"] = d["faced_to_bb"] - d["call_bb"]
    d = d[d["open_to"].between(1.9, 4.1) & (d["faced_to_bb"] < 40) & x[0].isin(SEAT) & x[1].isin(SEAT)]
    x = x.loc[d.index]
    d["where"] = np.where(x[1].map(SEAT) > x[0].map(SEAT), "in position", "out of position")
    d["times"] = d["faced_to_bb"] / d["open_to"]
    d["size"] = pd.cut(d["times"], rules.THREEBET_EDGES[:-1] + [12], labels=rules.THREEBET_NAMES)            # over 12x is a jam, left out.astype(str)
    d["type"] = d["actor_type"].astype(str).map(TYPE)
    d["adds"] = np.where(d["action"] == "c", d["call_bb"], 0)
    g = d[d["size"] != "nan"].groupby(["where", "type", "size"]).agg(n=("action", "size"), to=("faced_to_bb", "median"), fold=("action", lambda a: 100 * (a == "f").mean()),
                                                                      call=("action", lambda a: 100 * (a == "c").mean()), fourbet=("action", lambda a: 100 * (a == "r").mean()),
                                                                      adds=("adds", "mean")).reset_index()
    return g


def save():
    bets, splits = bet_table()
    raises = raise_table()
    before = raises_before_river()
    three = threebets()
    with sqlite3.connect(store.PATH) as c:
        for name, t in (("value_bets", bets), ("value_splits", splits), ("value_raises", raises), ("value_raises_before", before), ("value_3bets", three)):
            t.to_sql(name, c, index=False, if_exists="replace")
    return bets, raises


def best(bets):
    """Per player type, seat and group: the size to use. The better size with the most bb, else three quarters of the pot."""
    out = []
    for key, x in bets.groupby(["who", "seat", "group"], sort=False):
        up, base = x[x["verdict"] == "better"], x[x["size"] == BASE]
        if len(up) or len(base):
            out.append(up.loc[up["vs_bb"].idxmax()] if len(up) else base.iloc[0])
    return pd.DataFrame(out)


def skip(splits, row, n=rules.MIN_SKIP):
    """Where the chosen size should not be used: splits with enough bets at that size where it does clearly worse than it does overall
    (by more than the split's own range), and no longer beats three quarters of the pot by enough to pay for its swings."""
    s = splits[(splits["who"] == row["who"]) & (splits["seat"] == row["seat"]) & (splits["group"] == row["group"]) & (splits["size"] == row["size"])
               & (splits["n"] >= n)]
    pays = np.where(s["extra"] > 0, 100 * s["vs_bb"] / s["extra"].clip(lower=.01) >= SWING, s["vs"] > 0)
    return s[~pays & (row["vs"] - s["vs"] > s["pm_vs"])].sort_values("vs")
