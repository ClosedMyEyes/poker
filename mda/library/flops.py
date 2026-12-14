"""All 1,755 different flops, and the groups each one belongs to, from coarse to exact.

Cards are PT4 ids (1 = 2c ... 52 = As). A flop's name is its ranks and which of them share a suit: "T65 aab" means the ten and
the six have the same suit. GTO tables use the same names, so any spot read from GTO Wizard joins on them.
"""
import itertools
from functools import lru_cache

import numpy as np
import pandas as pd

from .copy import HOME

R = "23456789TJQKA"
# every flop is in exactly one group of each level. The scan runs all of them.
LEVELS = {"all": "all flops", "board": "six kinds of flop", "high": "highest card", "suits": "suits", "straight": "how connected",
          "nothing": "share of callers with nothing", "kind": "texture family", "ranks": "exact ranks and suits", "flop": "exact flop"}
BROAD = ("all", "board", "high", "suits", "straight", "nothing")
DEEP = ("kind", "ranks", "flop")


def name(cards):
    """cards: three (rank 0-12, suit) pairs."""
    best = None
    for p in itertools.permutations("abcd"):
        c = {s: p[i] for i, s in enumerate(range(4))}
        k = sorted(((r, c[s]) for r, s in cards), key=lambda x: (-x[0], x[1]))
        t = "".join(x[1] for x in k)
        best = t if best is None or t < best else best
    return "".join(R[r] for r in sorted((r for r, _ in cards), reverse=True)) + " " + best


def _groups(flop):
    ranks, suit = flop.split()
    r = [R.index(x) for x in ranks]
    n = len(set(suit))
    suits = {1: "one suit", 2: "two-tone", 3: "rainbow"}[n]
    pair = len(set(r)) < 3
    low = set(r) | ({-1} if 12 in r else set())
    gaps = np.diff(sorted(low))
    straight = not pair and any(len(low & set(range(a, a + 5))) == 3 for a in range(-1, 9))
    close = not pair and min(gaps) <= 2
    conn = "paired" if pair else "straight possible" if straight else "two cards close" if close else "far apart"
    high = "9 or lower" if r[0] < 8 else R[r[0]]
    if len(set(r)) == 1:
        kind, board = "three of a kind", "pair with T or higher" if r[0] >= 8 else "low pair (9 or lower)"
    elif pair:
        p = r[1]
        board = "pair with T or higher" if r[0] >= 8 else "low pair (9 or lower)"
        kind = f"pair of {'T or higher' if p >= 8 else '9 or lower'}, {suits}"
        if p < 8:
            kind = f"pair of 9 or lower with {'a high card (T+)' if r[0] >= 8 else 'a low card'}, {suits}"
    else:
        board = "ace high" if r[0] == 12 else "king/queen high" if r[0] >= 10 else "jack high or lower"
        kind = f"{high} high, {conn}, {suits}" if high != "9 or lower" else f"9 high or lower, {conn}, {suits}"
    if n == 1:
        board = "one suit"
    return {"all": "all flops", "board": board, "high": f"{high} high" if high != "9 or lower" else high, "suits": suits, "straight": conn,
            "kind": kind, "ranks": f"{ranks} {suits}", "flop": flop}


@lru_cache
def table():
    """One row per flop: id, combos (how many of the 22,100 real flops it stands for) and its group at every level."""
    count = {}
    for x in itertools.combinations(range(52), 3):
        n = name([(c % 13, c // 13) for c in x])
        count[n] = count.get(n, 0) + 1
    t = pd.DataFrame([{"flop": n, "combos": c, **_groups(n)} for n, c in sorted(count.items())])
    t.insert(0, "flop_id", np.arange(len(t), dtype="int16"))
    t["nothing"], p = "not scored", HOME / "flop_nothing.csv"
    if p.exists():                                  # share of a normal big blind calling range without a pair or draw, see the plan doc
        s = pd.read_csv(p)
        k = [name([(R.index(a), "cdhs".index(b)) for a, b in f.split()]) for f in s["flop"]]
        cut = pd.cut(s["nothing"], [0, .3, .45, .6, .7, 1], labels=["under 30%", "30-45%", "45-60%", "60-70%", "over 70%"]).astype(str)
        t["nothing"] = t["flop"].map(dict(zip(k, "callers with nothing: " + cut)))
    return t


@lru_cache
def lookup():
    """Array [card, card, card] -> flop_id, for PT4 ids in any order."""
    t = table()
    ids = dict(zip(t["flop"], t["flop_id"]))
    a = np.full((53, 53, 53), -1, np.int16)
    for x in itertools.combinations(range(52), 3):
        f = ids[name([(c % 13, c // 13) for c in x])]
        for p in itertools.permutations(x):
            a[p[0] + 1, p[1] + 1, p[2] + 1] = f
    return a
