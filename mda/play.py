"""What a module hands to the shared tooling."""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Play:
    text: str                # the adjustment, in plain words
    view: Callable           # hands -> rows this play can use, with every dimension in hero/villain terms
    gains: Callable          # view rows -> rows with id_player, value, infl, is_occ (see stats.py)
    dims: tuple              # columns of the view it may be sliced by
    evidence: str            # "observed" or "modelled"
    rowwise: bool = False    # True when a row's gain does not depend on the other rows in the slice


def select(view, flt):
    """Rows of a view that match {dimension: [allowed values]}."""
    for dim, vals in flt.items():
        if dim not in view:
            raise SystemExit(f"Unknown dimension: {dim}")
        unknown = set(vals) - set(view[dim].dropna().unique()) if len(view) else set()
        if unknown:
            raise SystemExit(f"No hands with {dim}={', '.join(map(str, sorted(unknown)))}. "
                             f"Seen: {', '.join(sorted(map(str, view[dim].dropna().unique())))}")
        view = view[view[dim].isin(vals)]
    return view
