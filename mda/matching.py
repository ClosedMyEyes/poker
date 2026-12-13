"""Price an action the pool did not take, from spots where it did.

"Bluff instead of checking back" needs the result of a bet in a spot that was checked. Bets that were
made come from different spots (bigger pots, other boards, other villains), so their average does not
carry over. Each checked spot is priced in two steps:

  1. a model predicts the result of betting from everything visible at the table;
  2. the results of real bets, weighted until they look like the checked spots, correct the prediction.

The total is right if either step is right. A player's own hands never help predict that player.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

FOLDS = 5
MIN_SHARE = 0.02      # spots where the pool takes the action less often than this have nothing to match with
SETTINGS = dict(max_iter=150, learning_rate=0.05, min_samples_leaf=200, random_state=0)


def features(view, columns):
    """Text columns become categories, numbers stay numbers."""
    text = [c for c in columns if view[c].dtype == object or isinstance(view[c].dtype, pd.CategoricalDtype)]
    x = view[list(columns)].copy()
    for c in text:
        x[c] = x[c].astype("category").cat.codes
    return x.astype(float), [columns.index(c) for c in text]


def price(view, columns, taken, result, pot, kept):
    """One value per row, in bb, NaN where nothing matches. Add them up over any slice of `columns`.

    taken   True where the pool took the action
    result  what the action won, in pots (only used where taken)
    kept    what the other action won, in bb (only used where not taken)
    """
    x, cats = features(view, columns)
    taken, pot = np.asarray(taken, bool), np.asarray(pot, float)
    result, kept = np.where(taken, result, 0.0), np.where(taken, 0.0, kept)
    fold = (view["villain"].to_numpy().astype(np.int64) * 2654435761 % 2**32) % FOLDS
    model, share = np.zeros(len(x)), np.full(len(x), taken.mean())
    for k in range(FOLDS):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        acts = train[taken[train]]
        if not len(test) or not len(acts) or len(acts) == len(train):
            continue
        kw = {**SETTINGS, "categorical_features": cats}
        model[test] = HistGradientBoostingRegressor(**kw).fit(
            x.iloc[acts], result[acts], sample_weight=pot[acts]).predict(x.iloc[test])
        share[test] = HistGradientBoostingClassifier(**kw).fit(
            x.iloc[train], taken[train]).predict_proba(x.iloc[test])[:, 1]
    weight = (1 - share) / np.maximum(share, MIN_SHARE)
    value = np.where(taken, weight * pot * (result - model), model * pot - kept)
    value[~taken & (share < MIN_SHARE)] = np.nan
    return value
