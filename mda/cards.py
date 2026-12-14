"""Card decoding, 7-card evaluation, hand classes and river texture (from pt4_river_exploit.py).

PT4 card ids: 1 = 2c, 2 = 3c ... 13 = Ac, 14 = 2d ... 52 = As (clubs, diamonds, hearts, spades).
Internally a card is (rank 0..12, suit 0..3).
"""
import math
from collections import Counter

import numpy as np
import pandas as pd


def decode(card_id):
    if card_id is None or (isinstance(card_id, float) and math.isnan(card_id)):
        return None
    c = int(card_id)
    if c <= 0 or c > 52:
        return None
    c -= 1
    return (c % 13, c // 13)


def _straight_high(ranks):
    rs = set(ranks)
    if 12 in rs:
        rs.add(-1)  # ace plays low in the wheel
    for hi in range(12, 2, -1):
        if all((hi - k) in rs for k in range(5)):
            return hi
    return None


def evaluate(cards):
    """Best 5-card hand from 5-7 cards. Returns a tuple that compares correctly."""
    ranks = [r for r, _ in cards]
    counts = Counter(ranks)
    suits = {}
    for r, s in cards:
        suits.setdefault(s, []).append(r)
    flush = None
    for rs in suits.values():
        if len(rs) >= 5:
            flush = sorted(rs, reverse=True)
    if flush:
        sf = _straight_high(flush)
        if sf is not None:
            return (8, sf)
    quads = [r for r, c in counts.items() if c == 4]
    if quads:
        q = max(quads)
        return (7, q, max(r for r in ranks if r != q))
    trips = sorted([r for r, c in counts.items() if c == 3], reverse=True)
    pairs = sorted([r for r, c in counts.items() if c == 2], reverse=True)
    if trips and (len(trips) > 1 or pairs):
        return (6, trips[0], max(trips[1:] + pairs))
    if flush:
        return (5,) + tuple(flush[:5])
    st = _straight_high(ranks)
    if st is not None:
        return (4, st)
    if trips:
        t = trips[0]
        return (3, t) + tuple(sorted([r for r in ranks if r != t], reverse=True)[:2])
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return (2, p1, p2, max(r for r in ranks if r not in (p1, p2)))
    if pairs:
        p = pairs[0]
        return (1, p) + tuple(sorted([r for r in ranks if r != p], reverse=True)[:3])
    return (0,) + tuple(sorted(ranks, reverse=True)[:5])


def _had_draw(hole, turn_board):
    """Flush draw or straight draw (open-ender or gutshot) on the turn that uses a hole card."""
    cards = hole + turn_board
    for s in range(4):
        if sum(1 for c in cards if c[1] == s) == 4 and any(c[1] == s for c in hole):
            return True

    def ext(rs):
        rs = set(rs)
        if 12 in rs:
            rs.add(-1)
        return rs

    all_r = ext(c[0] for c in cards)
    board_r = ext(c[0] for c in turn_board)
    for lo in range(-1, 9):
        w = set(range(lo, lo + 5))
        if len(w & all_r) >= 4 and len(w & board_r) < 4:
            return True
    return False


CLASS_ORDER = [
    "air_nothing", "air_missed_draw", "high_card", "weak_pair", "second_pair", "top_pair", "overpair",
    "two_pair", "set", "trips", "straight", "flush", "full_house", "quads_plus",
]
TIER = {
    "air_nothing": "air", "air_missed_draw": "air", "high_card": "air",
    "weak_pair": "weak_pair", "second_pair": "weak_pair",
    "top_pair": "top_pair_overpair", "overpair": "top_pair_overpair",
    "two_pair": "two_pair",
    "set": "trips_plus", "trips": "trips_plus", "straight": "trips_plus", "flush": "trips_plus",
    "full_house": "trips_plus", "quads_plus": "trips_plus",
}
TIER_ORDER = ["air", "weak_pair", "top_pair_overpair", "two_pair", "trips_plus"]


def classify(h1, h2, board):
    """What the player's own hole cards make on the river. Board-only hands count as air. "high_card" is no pair with
    the best card that is not on the board: ace high, or king high when the board has an ace."""
    hole = [h1, h2]
    v7, vb = evaluate(hole + board), evaluate(board)
    hr = sorted([h1[0], h2[0]], reverse=True)
    pocket = hr[0] == hr[1]
    distinct = sorted({r for r, _ in board}, reverse=True)

    def air():
        if v7 != vb and hr[0] == max(set(range(13)) - set(distinct)):
            return "high_card"
        return "air_missed_draw" if _had_draw(hole, board[:4]) else "air_nothing"

    def pair_class(r, is_pocket):
        if is_pocket:
            if r > distinct[0]:
                return "overpair"
            return "second_pair" if len(distinct) > 1 and r > distinct[1] else "weak_pair"
        if r == distinct[0]:
            return "top_pair"
        return "second_pair" if len(distinct) > 1 and r == distinct[1] else "weak_pair"

    if v7 == vb:
        return air()
    cat = v7[0]
    if cat == 8:
        return "quads_plus"
    if cat == 7:
        return "quads_plus" if v7[1] in hr else air()
    if cat == 6:
        return "full_house"
    if cat == 5:
        return "flush"
    if cat == 4:
        return "straight"
    if cat == 3:
        t = v7[1]
        if pocket and hr[0] == t:
            return "set"
        return "trips" if t in hr else air()
    if cat == 2:
        p1, p2 = v7[1], v7[2]
        if pocket:
            return pair_class(hr[0], True) if hr[0] in (p1, p2) else air()
        used = [p for p in (p1, p2) if p in hr]
        if len(used) == 2:
            return "two_pair"
        if len(used) == 1:
            return pair_class(used[0], False)
        return air()
    if cat == 1:
        return pair_class(v7[1], pocket) if v7[1] in hr else air()
    return air()


def river_texture(board):
    turn, river = board[:4], board[4]
    s = river[1]
    if sum(c[1] == s for c in board) >= 3 and sum(c[1] == s for c in turn) == 2:
        return "flush_completing"
    if river[0] in {c[0] for c in turn}:
        return "board_pairing"

    def straight_possible(cards):
        rs = {c[0] for c in cards}
        if 12 in rs:
            rs.add(-1)
        return any(len(set(range(lo, lo + 5)) & rs) >= 3 for lo in range(-1, 9))

    if straight_possible(board) and not straight_possible(turn):
        return "straight_completing"
    if river[0] > max(c[0] for c in turn):
        return "overcard"
    return "blank"


def board_numbers(cards):
    """Describe five-card boards in numbers, so that spots can be matched on them. `cards` is an
    array of PT4 ids with one board per row, in the order they were dealt."""
    c = np.asarray(cards, int) - 1
    rank, suit = c % 13, c // 13
    out = {}
    for street, n in (("flop", 3), ("turn", 4), ("river", 5)):
        r, s = rank[:, :n], suit[:, :n]
        has = np.zeros((len(c), 14), int)                       # column 0 is the ace playing low
        np.put_along_axis(has, r + 1, 1, axis=1)
        has[:, 0] = has[:, 13]
        out[f"b_suit_{street}"] = np.stack([(s == k).sum(1) for k in range(4)]).max(0)
        out[f"b_straight_{street}"] = np.stack([has[:, a:a + 5].sum(1) for a in range(10)]).max(0)
        out[f"b_paired_{street}"] = n - has[:, 1:].sum(1)
    out["b_turn"], out["b_river"] = rank[:, 3], rank[:, 4]
    out["b_river_over"] = (rank[:, 4] > rank[:, :4].max(1)).astype(int)
    for k, r in enumerate(-np.sort(-rank, axis=1).T, 1):
        out[f"b_rank{k}"] = r
    return pd.DataFrame(out).astype("int8")


def board_group(b):
    """What the whole board looks like on the river, and its highest card, in words. `b` as from board_numbers."""
    pairs, suit, run = (b[f"b_{c}_river"] for c in ("paired", "suit", "straight"))
    kind = np.select([pairs >= 2, (suit >= 4) | (run >= 4), (pairs == 1) & (suit == 3), pairs == 1, suit == 3],
                     ["trips or two pair on board", "four to a flush or straight", "paired, flush possible", "paired", "flush possible"], "unpaired, no flush")
    high = np.select([b["b_rank1"] == 12, b["b_rank1"] >= 10], ["ace high", "king or queen high"], "jack high or lower")
    return kind, high


BOARD = list(board_numbers([[1, 2, 3, 4, 5]]).columns)
