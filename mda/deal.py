"""Every possible hole hand on a river board, scored and named at once.

`cards.py` does the same for one hand at a time and stays the reference: the tests compare the two.
Cards are numbered 0..51 here (PT4 id minus one), ranks are bits 0 (deuce) to 12 (ace).
"""
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from .cards import CLASS_ORDER

HANDS = np.array(list(combinations(range(52), 2)), np.int16)          # the 1,326 hole hands
INDEX = np.full((52, 52), -1, np.int16)
INDEX[HANDS[:, 0], HANDS[:, 1]] = INDEX[HANDS[:, 1], HANDS[:, 0]] = np.arange(len(HANDS))
HI, LO = np.maximum(*(HANDS % 13).T), np.minimum(*(HANDS % 13).T)
C = {c: i for i, c in enumerate(CLASS_ORDER)}


def _tables():
    top = np.zeros((6, 8192), np.int32)             # top[k][m]: the k highest ranks of m
    high, count, straight = np.full(8192, -1, np.int32), np.zeros(8192, np.int32), np.full(8192, -1, np.int32)
    for m in range(1, 8192):
        ranks = [r for r in range(12, -1, -1) if m >> r & 1]
        high[m], count[m] = ranks[0], len(ranks)
        for k in range(1, 6):
            top[k][m] = sum(1 << r for r in ranks[:k])
        low = {r + 1 for r in ranks} | ({0} if 12 in ranks else set())      # ace also plays low
        straight[m] = next((h for h in range(12, 2, -1) if all(h + 1 - k in low for k in range(5))), -1)
    return top, high, count, straight


TOP, HIGH, COUNT, STRAIGHT = _tables()


def _score(m1, m2, m3, m4, flush):
    """Comparable value from the ranks held at least once, twice, three and four times, and the ranks of a
    suit held five times or more."""
    bit = lambda r: 1 << np.maximum(r, 0)
    s = TOP[5][m1]
    p = HIGH[m2]
    s = np.where(m2 > 0, 1 << 26 | np.maximum(p, 0) << 13 | TOP[3][m1 & ~bit(p)], s)
    two = TOP[2][m2]
    s = np.where(COUNT[m2] >= 2, 2 << 26 | two << 13 | TOP[1][m1 & ~two], s)
    t = HIGH[m3]
    s = np.where(m3 > 0, 3 << 26 | np.maximum(t, 0) << 13 | TOP[2][m1 & ~bit(t)], s)
    run = STRAIGHT[m1]
    s = np.where(run >= 0, 4 << 26 | np.maximum(run, 0), s)
    s = np.where(flush > 0, 5 << 26 | TOP[5][flush], s)
    full = HIGH[m2 & ~bit(t)]
    s = np.where((m3 > 0) & (full >= 0), 6 << 26 | np.maximum(t, 0) << 13 | np.maximum(full, 0), s)
    q = HIGH[m4]
    s = np.where(m4 > 0, 7 << 26 | np.maximum(q, 0) << 13 | TOP[1][m1 & ~bit(q)], s)
    run = STRAIGHT[flush]
    return np.where((flush > 0) & (run >= 0), 8 << 26 | np.maximum(run, 0), s)


def deal(boards):
    """(score, cls) for all 1,326 hands on each board (PT4 ids, one row per board). cls is an index into
    CLASS_ORDER, -1 when a card is on the board. Missed draws are not told apart from other air."""
    b = np.asarray(boards, int) - 1
    n = len(b)
    one, two, three, four = (np.zeros(n, np.int32) for _ in range(4))
    suits = np.zeros((n, 4), np.int32)
    for k in range(5):
        x = 1 << (b[:, k] % 13)
        one, two, three, four = one | x, two | one & x, three | two & x, four | three & x
        suits[np.arange(n), b[:, k] // 13] |= x
    s_best = COUNT[suits].argmax(1)                                   # only this suit can make a flush
    suited = suits[np.arange(n), s_best]
    m = [a[:, None] for a in (one, two, three, four)]
    flush = suited[:, None]
    for k in (0, 1):
        x = (1 << (HANDS[:, k] % 13))[None].astype(np.int32)
        m = [m[0] | x, m[1] | m[0] & x, m[2] | m[1] & x, m[3] | m[2] & x]
        flush = flush | np.where(HANDS[:, k][None] // 13 == s_best[:, None], x, 0)
    flush = np.where(COUNT[flush] >= 5, flush, 0)
    score = _score(*m, flush)
    table = _score(one, two, three, four, np.where(COUNT[suited] >= 5, suited, 0))[:, None]

    d0 = HIGH[one]
    d1 = HIGH[one & ~(1 << d0)]
    d0, d1 = d0[:, None], d1[:, None]
    pocket, held = HI == LO, (1 << HI | 1 << LO)

    def pair(r, is_pocket):
        return np.where(is_pocket, np.where(r > d0, C["overpair"], np.where(r > d1, C["second_pair"], C["weak_pair"])),
                        np.where(r == d0, C["top_pair"], np.where(r == d1, C["second_pair"], C["weak_pair"])))

    cat, trip, best2 = score >> 26, HIGH[m[2]], TOP[2][m[1]]
    used = best2 & held
    cls = np.select(
        [score == table, cat == 8, cat == 7, cat == 6, cat == 5, cat == 4, cat == 3, (cat == 2) & pocket, cat == 2, cat == 1],
        [0, C["quads_plus"], np.where(1 << np.maximum(HIGH[m[3]], 0) & held, C["quads_plus"], 0), C["full_house"], C["flush"],
         C["straight"], np.where(pocket & (HI == trip), C["set"], np.where(1 << np.maximum(trip, 0) & held, C["trips"], 0)),
         np.where(used > 0, pair(HI, True), 0),
         np.where(COUNT[used] == 2, C["two_pair"], np.where(COUNT[used] == 1, pair(HIGH[used], False), 0)),
         np.where(1 << np.maximum(HIGH[m[1]], 0) & held, pair(HIGH[m[1]], pocket), 0)], 0).astype(np.int8)
    best = HIGH[~one & 8191][:, None]                                 # highest card that is not on the board
    cls[(cls == 0) & (score != table) & (HI == best)] = C["high_card"]
    for k in range(5):
        cls[(HANDS[:, 0][None] == b[:, k:k + 1]) | (HANDS[:, 1][None] == b[:, k:k + 1])] = -1
    return score, cls


CLASSES = [c for c in CLASS_ORDER if c != "air_missed_draw"]                # what deal() can tell apart
KINDS = ("air", "high_card", "weak_pair", "second_pair", "top_pair", "overpair", "two_pair", "trips_plus")
KIND_OF = {c: c if c in KINDS else "air" if c.startswith("air") else "trips_plus" for c in CLASS_ORDER}
MIX, ROOM, EDGE = [f"mix_{c}" for c in CLASSES], [f"room_{c}" for c in CLASSES], [f"edge_{k}" for k in KINDS]
OWN = ["pct", "rank", "above_1", "above_2", *ROOM, *EDGE]                   # what `strength` says about a hand
WORKERS = max(1, (os.cpu_count() or 2) // 2)
PLACE = np.array([CLASSES.index(c) if c in CLASSES else 0 for c in CLASS_ORDER] + [len(CLASSES)])       # the last one for dead cards
KIND = np.array([KINDS.index(KIND_OF[c]) for c in CLASS_ORDER] + [len(KINDS)], np.int8)


def strength(boards, batch=2000, **hands):
    """What each board allows, and how strong a hand is on it. Cards are PT4 ids, 0 where unknown.

      mix_*           share of all possible hands that make each class: what sort of board this is
    and for every hand in `hands`, for example villain=cards:
      villain_pct     share of all possible hands that it beats, ties counting half
      villain_rank    the same, against hands of its own kind only
      villain_above_* how many ranks that are not on the board are higher than its high card, and than its low card
      villain_room_*  how many hands of each class the other player can still hold once these two cards are gone
      villain_edge_*  share of the other player's possible hands of each kind that beat it, ties counting half
    """
    boards = np.asarray(boards, int)
    hands = {who: np.asarray(cards, int) - 1 for who, cards in hands.items()}
    wide, columns = len(CLASSES) + 1, [*MIX, *(f"{who}_{c}" for who in hands for c in OWN)]
    out = {c: np.full(len(boards), np.nan, np.float32) for c in columns}

    def count(cls):
        cell = PLACE[cls] + np.arange(len(cls))[:, None] * wide
        return np.bincount(cell.ravel(), minlength=len(cls) * wide).reshape(len(cls), wide)[:, :-1]

    def one(a):
        table = boards[a:a + batch]
        all_score, all_cls = deal(table)
        for c, x in zip(MIX, (count(all_cls) / 1081).T):
            out[c][a:a + batch] = x
        free = np.ones((len(table), 13), int)
        for k in range(5):
            free[np.arange(len(table)), (table[:, k] - 1) % 13] = 0
        higher = free[:, ::-1].cumsum(1)[:, ::-1] - free                           # ranks above this one that are not on the board
        for who, cards in hands.items():
            v = cards[a:a + batch]
            known = np.flatnonzero((v >= 0).all(1))
            if not len(known):
                continue
            score, cls, v, at = all_score[known], all_cls[known], v[known], known + a
            put = lambda c, x: out[f"{who}_{c}"].__setitem__(at, x)
            mine = INDEX[v[:, 0], v[:, 1]]
            row = np.arange(len(known))
            own, theirs = score[row, mine][:, None], KIND[cls[row, mine]][:, None]
            beats = np.where(score < own, 1, np.where(score == own, 0.5, 0)).astype(np.float32)      # what this hand wins against each other hand
            for c, group in (("pct", cls >= 0), ("rank", KIND[cls] == theirs)):
                put(c, (beats * group).sum(1) / group.sum(1))
            put("above_1", higher[known, (v % 13).max(1)])
            put("above_2", higher[known, (v % 13).min(1)])
            for k in (0, 1):
                cls[(HANDS[:, 0] == v[:, k:k + 1]) | (HANDS[:, 1] == v[:, k:k + 1])] = -1
            for c, x in zip(ROOM, count(cls).T):
                put(c, x)
            kind = KIND[cls]
            for k, c in enumerate(EDGE):
                group = kind == k
                put(c, 1 - (beats * group).sum(1) / np.maximum(group.sum(1), 1))

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, range(0, len(boards), batch)))
    return pd.DataFrame(out, columns=columns)


def imagine(boards, cards, times=8, seed=0, batch=2000):
    """Random hands the other player could have held against these known `cards`, `times` for each board.
    Returns the row each one belongs to, its class and strength as in `strength`, and whether it beats the cards
    (`ahead`: 1, 0.5 for a tie, or 0)."""
    boards, cards, rng, out = np.asarray(boards, int), np.asarray(cards, int) - 1, np.random.default_rng(seed), []
    for a in range(0, len(boards), batch):
        table, own = boards[a:a + batch], cards[a:a + batch]
        score, cls = deal(table)
        n, row, kind = len(table), np.arange(len(table)), KIND[cls]
        dead = cls < 0
        for k in (0, 1):
            dead |= (HANDS[:, 0] == own[:, k:k + 1]) | (HANDS[:, 1] == own[:, k:k + 1])
        pick = np.where(dead, 2, rng.random(cls.shape)).argpartition(times, axis=1)[:, :times]
        target = score[row, INDEX[own[:, 0], own[:, 1]]]
        free = np.ones((n, 13), int)
        for k in range(5):
            free[row, (table[:, k] - 1) % 13] = 0
        higher = free[:, ::-1].cumsum(1)[:, ::-1] - free
        for j in range(times):
            h = pick[:, j]
            mine = score[row, h][:, None]
            beats = np.where(score < mine, 1, np.where(score == mine, 0.5, 0)).astype(np.float32)
            same = kind == kind[row, h][:, None]
            out.append(pd.DataFrame({
                "row": row + a, "class": cls[row, h], "pct": (beats * (cls >= 0)).sum(1) / (cls >= 0).sum(1), "rank": (beats * same).sum(1) / same.sum(1),
                "above_1": higher[row, HI[h]], "above_2": higher[row, LO[h]], "ahead": np.where(mine[:, 0] > target, 1, np.where(mine[:, 0] == target, 0.5, 0))}))
    return pd.concat(out, ignore_index=True)
