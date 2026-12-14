"""What a module hands to the shared tooling."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Play:
    text: str                # the adjustment, in plain words
    score: Callable          # hands -> one row per hand used, with the columns in stats.py, hero_pool and every dimension.
                             # Rows add up: the gain of any slice is the sum of its rows.
    dims: tuple              # columns it may be sliced by
    evidence: str            # "observed" or "modelled"
    hands: tuple = ()        # the decisions this play makes, one name per kind of hand. Two bet sizes with top pair share one


def select(rows, flt):
    """Rows that match {dimension: [allowed values]}."""
    for dim, vals in flt.items():
        if dim not in rows:
            raise SystemExit(f"Unknown dimension: {dim}")
        unknown = set(vals) - set(rows[dim].dropna().unique()) if len(rows) else set()
        if unknown:
            raise SystemExit(f"No hands with {dim}={', '.join(map(str, sorted(unknown)))}. "
                             f"Seen: {', '.join(sorted(map(str, rows[dim].dropna().unique())))}")
        rows = rows[rows[dim].isin(vals)]
    return rows


def seat(rows, who):
    """Rows where the player in hero's seat is of one kind. A gain is always measured against what
    somebody does now, and "reg" is the honest comparison for a player who already plays well."""
    return rows if who == "all" else rows[rows["hero_pool"] == who]
