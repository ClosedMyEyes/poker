"""What a river bet nobody made would have won, worked out from the hands villains really held.

Villain does not see hero's cards and does not know what hero is about to do. So in the same spot villain holds the
same hands whether hero then bets or checks, and for every hand

    chance that it calls  =  how often it shows up as a caller  /  how often it shows up when hero checks back

When hero checks back both hands are shown. The result of a bet is then known for sure, except for what villain would
have done, and that is the only thing estimated. Each checked hand of the kind being priced gets

    the pot if villain had folded, minus what checking won
    + expected change when villain does not fold, for this spot
    + chance that villain's real hand calls or raises x (what that really costs or wins - what the hand model expects)

and the bets that were made, weighted until their spots look like the checked ones, add

    + what villain's real answer was worth - expected change for that spot

Four things are estimated: the calling chances, the hand model, the expected change per spot and the weights. An error in
one of them cancels out as long as its partner is right, in total and inside every slice. No villain's own hands are used
to predict that villain.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .cards import CLASS_ORDER
from .deal import CLASSES, ROOM, imagine
from .matching import FOLDS, features

SETTINGS = dict(max_iter=200, learning_rate=0.1, min_samples_leaf=100, l2_regularization=60, random_state=0)
HAND = [f"villain_{c}" for c in ("pct", "rank", "above_1", "above_2")]
CARDS = [f"card_{i}" for i in range(1, 6)]


RARE = 0.2              # spots where the bet is made this much less often than usual are left out: nobody knows the answer there
NUDGE = np.log(4)       # the second matching step changes a weight by at most this factor


def _cross(model, x, y, train, fold, cats, weight=None):
    """Predict every row with a model that never saw this villain."""
    out, cats = np.zeros(len(x)), [c for c in cats if c in x]
    for k in range(FOLDS):
        fit, use = np.flatnonzero(train & (fold != k)), np.flatnonzero(fold == k)
        if not len(use) or not len(fit):
            continue
        if len(np.unique(y[fit])) == 1:
            out[use] = y[fit][0]
            continue
        with threadpool_limits(1 if len(fit) < 20_000 else None, "openmp"):          # on few rows the threads only wait for each other
            m = model(**SETTINGS, categorical_features=cats).fit(x.iloc[fit], y[fit], sample_weight=None if weight is None else weight[fit])
        out[use] = m.predict_proba(x.iloc[use])[:, 1] if model is HistGradientBoostingClassifier else m.predict(x.iloc[use])
    return out


def _balance(x, cats, within, weight, many, bet, rounds=25):
    """Nudge the weights until the weighted bets have the same averages as the checks: every category, every number and
    its square, and every number again inside each player type in `within`. Looks at spots only, never at results."""
    text = [pd.get_dummies(x.iloc[:, k], prefix=x.columns[k]).astype(float) for k in cats]
    number = x.drop(columns=x.columns[cats]).fillna(0)
    parts = [*text, number, number.pow(2).add_suffix("^2")]
    for c in within:
        for level, n in x[c].value_counts().items():
            if n >= len(x) / 10:
                parts.append(number.mul(x[c] == level, axis=0).add_suffix(f"|{c}={level}"))
    z = pd.concat(parts, axis=1).to_numpy()
    sd = z[~bet].std(0)
    z = np.column_stack([np.ones(len(z)), ((z - z[~bet].mean(0)) / np.where(sd > 0, sd, 1))[:, sd > 0]]).clip(-10, 10)
    total = many[~bet].sum()
    goal, b, w, theta, ridge = many[~bet] @ z[~bet], z[bet], (weight * many)[bet], np.zeros(z.shape[1]), 0.005 * total

    def gap(t):
        now = w * np.exp((b @ t).clip(-5, 5))
        return now, now.sum() - goal @ t + ridge * (t @ t) / 2

    now, level = gap(theta)
    for _ in range(rounds):
        step = np.linalg.solve((b * now[:, None]).T @ b + ridge * np.eye(len(theta)), goal - b.T @ now - ridge * theta)
        size = 1.0
        while size > 1e-3:
            new, value = gap(theta + size * step)
            if value < level:
                break
            size /= 2
        else:
            break
        done, theta, now, level = level - value < 1e-6 * total, theta + size * step, new, value
        if done:
            break
    out = weight * np.exp((z @ theta).clip(-NUDGE, NUDGE))                      # no single bet may end up speaking for hundreds of checks
    return out * total / (out * many)[bet].sum()


def _lean(room, cls, many=None, rounds=200):
    """How much more often a player holds one class of hand than another, given how many of each the cards allow."""
    some, many = room.sum(0) > 0, np.ones(len(cls)) if many is None else many
    n, w = np.where(some, np.bincount(cls, many, room.shape[1]) + 0.5, 0), some / some.sum()
    for _ in range(rounds):
        new = n / np.where(some, (many / (room @ w)) @ room, 1)
        new /= new.sum()
        if np.abs(new - w).max() < 1e-7:
            break
        w = new
    return w


def _people(v):
    """The same villain always lands in the same part, so nobody's own hands help to predict them."""
    return (v["villain"].to_numpy().astype(np.int64) * 2654435761 % 2**32) % FOLDS


def _classes(v, who):
    return v[f"{who}_class"].replace("air_missed_draw", "air_nothing").map({c: i for i, c in enumerate(CLASSES)}).to_numpy(float)


def common(v, spot):
    """True for hands in spots where the bet is made often enough to learn from. Looks at spots only, never at results."""
    (x, cats), bet = features(v, spot), v["bet"].to_numpy(bool)
    many = v["stands_for"].to_numpy(float) if "stands_for" in v else np.ones(len(v))
    share = _cross(HistGradientBoostingClassifier, x, bet, np.ones(len(v), bool), _people(v), list(x.columns[cats]), many).clip(0.001, 0.999)
    return share / (1 - share) >= RARE * bet.sum() / many[~bet].sum()


def stands_for(v, spot):
    """A bet only shows hero's hand when it gets called. How many of hero's bets each called one stands for, so that
    together they hold what all bets hold. 1 for every other row. `v` and `spot` as in Answers, with every bet size."""
    x, cats = features(v, spot)
    bet, called = v["bet"].to_numpy(bool), (v["bet"] & (v["response"] == "C")).to_numpy()
    often = _cross(HistGradientBoostingClassifier, x, called, bet, _people(v), list(x.columns[cats]))
    cls, room = _classes(v, "villain"), v[[f"hero_{c}" for c in ROOM]].to_numpy(float)
    known = ~np.isnan(cls) & ~np.isnan(room[:, 0])
    checks = _lean(room[known & ~bet], cls[known & ~bet].astype(int))
    many = np.ones(len(v))
    for size in v.loc[called & known, "size"].unique():                         # good hands get called less, because they block callers
        same = (v["size"] == size).to_numpy()
        at = called & known & same
        blocks = (room[at] @ _lean(room[at], cls[at].astype(int))) / (room[at] @ checks)
        many[at] = 1 / (often[at] * blocks * (1 / blocks).mean()).clip(0.03, 1)
        many[at] *= (bet & same).sum() / many[at].sum()
    return many


class Answers:
    """How villains answer one bet size. `price` then says what that bet would have won with any kind of hand.

    v has one row per hand where hero either made the bet, or checked back and both hands were shown:
      villain, bet, response ("F", "C", "R"), pot_bb, the columns in `spot`
      villain_class, hero_class and what deal.strength says about both hands, empty where not shown
      if_fold, if_win, if_tie, if_lose   what the bet wins in bb when villain folds, or calls and hero wins, ties, loses
      stands_for                         optional: how many hands a checked row stands for, when some stayed hidden
    within  columns of `spot` with player types. Bets and checks are matched inside each of the large ones
    """

    def __init__(self, v, spot, within=()):
        self.v, bet, self.caller = v, v["bet"].to_numpy(bool), None
        self.bet, self.check, self.pot = bet, ~bet, v["pot_bb"].to_numpy(float)
        self.many, self.fold = v["stands_for"].to_numpy(float) if "stands_for" in v else np.ones(len(v)), _people(v)
        self.called, self.raised = (bet & (v["response"] == x).to_numpy() for x in "CR")
        order = v["villain_class"].map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy(float)
        shown = ~np.isnan(order)
        self.spot, cats = features(v, spot)
        self.hand = self.spot.join(v[HAND].astype(float)).assign(villain_class=order)
        self.cats = [*self.spot.columns[cats], "villain_class"]

        share = self._chance(self.spot, bet, np.ones(len(v), bool)).clip(0.01, 0.99)
        match = lambda weight, rows: _balance(self.spot, cats, within, weight, self.many, rows)
        self.weight = match((1 - share) / share, bet)                           # makes the bets look like the checks
        self.reverse = lambda: match(share / (1 - share), ~bet) * self.many     # makes the checks look like the bets
        self.known = shown
        taken = self._card_removal()
        q = self._chance(self.hand, self.called, self.check | (self.called & shown)).clip(1e-5, 1 - 1e-5)
        self.call = np.where(shown, (q / (1 - q) * self.weight / taken).clip(0, 1), 0)
        # Raises work the same way, except that hero can fold to them and then villain's hand stays hidden
        known = self.raised & shown
        self.seen = self._chance(self.spot, shown, self.raised).clip(0.1, 1)
        q = self._chance(self.hand, known, self.check | known).clip(1e-5, 1 - 1e-5)
        self.raises = np.where(shown, np.minimum(q / (1 - q) * self.weight / taken / self.seen, 1 - self.call), 0)
        self.back = np.where(self.raised & ~shown, (1 / taken[known]).mean() if known.any() else 1, 1 / taken)

    def _chance(self, x, yes, rows):
        """How likely `yes` is, learned from `rows`."""
        return _cross(HistGradientBoostingClassifier, x, yes, rows, self.fold, self.cats, self.many)

    def _mean(self, x, y, rows, weight=None):
        """What `y` is on average, learned from `rows`."""
        return _cross(HistGradientBoostingRegressor, x, y, rows, self.fold, self.cats, self.many if weight is None else weight * self.many)

    def _range(self, who, rows):
        """How often a player holds each class of hand in these rows, next to how many of each the cards allow."""
        other = {"hero": "villain", "villain": "hero"}[who]
        cls, room = _classes(self.v, who), self.v[[f"{other}_{c}" for c in ROOM]].to_numpy(float)
        rows = rows & ~np.isnan(cls) & ~np.isnan(room[:, 0])
        return (_lean(room[rows], cls[rows].astype(int), self.many[rows]) if rows.any() else None), room

    def _card_removal(self):
        """Hero bets good hands more often than bad ones, and those hold cards that villain then cannot have.
        How much more often each villain hand comes up when hero bets than when hero checks, in the same spot."""
        (bets, room), (checks, _) = self._range("hero", self.known & self.bet), self._range("hero", self.known & self.check)
        out = np.ones(len(self.v))
        if bets is None or checks is None:
            return out
        self.lean = dict(zip(CLASSES, bets / np.maximum(checks, 1e-9) * checks[0] / bets[0]))         # against a hand with no pair
        both = ~np.isnan(room[:, 0])
        out[both] = (room[both] @ bets) / (room[both] @ checks)
        return np.where(both, out / self._mean(self.spot, out, self.check), 1)

    def price(self, mine, score, kept, hint):
        """What betting the hands in `mine` would have won instead of checking them. Two values per row that add up over any slice:
        the gain in bb, and how many hands of the kind there were.

        mine   checked hands of the kind being priced
        score  1, 0.5 or 0: hero's hand against villain's, where both were shown
        kept   what checking hands of this kind won, in bb
        hint   given villain's cards: how many hands of this kind hero can hold, and which share of them is ahead

        A raise counts as a lost bet, whatever hero holds.
        """
        fold, win, tie, lose = (self.v[f"if_{k}"].to_numpy(float) for k in ("fold", "win", "tie", "lose"))
        seen = self.check & self.v["hero_class"].notna().to_numpy()             # checks that show what hero had
        result = np.where(score == 1, win, np.where(score == 0.5, tie, lose)) - fold
        # the hand model: how often hero has this kind of hand against villain's, and how often it is then ahead
        left, edge = np.nan_to_num(np.transpose(hint).astype(float))
        hand = self.hand.assign(left=left, edge=edge)
        has = left * self._mean(hand, mine / np.maximum(left, 1), seen, left).clip(0)          # starts from what the cards allow
        ahead = (edge + self._mean(hand, score - edge, mine)).clip(0, 1)
        model_call, model_raise = has * (ahead * (win - lose) + lose - fold), has * (lose - fold)
        hidden = self.raised & ~self.known
        if hidden.any():                                                        # raises that never showed villain's hand
            model_raise[hidden] = (self._chance(self.spot, mine, seen) * (lose - fold))[hidden]
        real = np.where(mine, self.call * result + self.raises * (lose - fold), 0)
        model = self.call * model_call + self.raises * model_raise
        answer = self.back * (self.called * model_call + self.raised * model_raise)
        expect = self._mean(self.spot, np.where(self.check, model / self.pot, 0), self.check, self.pot) * self.pot
        times = np.where(self.check, np.where(seen, mine, self.many * has), 0)
        value = np.where(self.bet, self.weight * (answer - expect), times * fold + self.many * expect + np.where(seen, real - model, 0))
        return value - kept, times

    def _caller(self, seed=0):
        """Everything about calling that does not depend on the kind of hand, so it is worked out once.

        A called bet shows what hero bet with. That does not depend on what villain holds, so it is dealt against random hands villain
        could have had instead. The result is how often a call with any hand wins here, also for hands that never call."""
        at = np.flatnonzero(self.called & self.known & self.v["hero_class"].notna())   # a few winners never show
        (calls, room), (all_, _) = self._range("villain", self.called & self.known), self._range("villain", self.check)
        often = np.ones(len(self.v))                                            # good hands of hero get called less, because they block callers
        often[at] = (room[at] @ calls) / (room[at] @ all_)
        often[at] *= (1 / often[at]).mean()
        g = imagine(self.v[CARDS].iloc[at], self.v[["hero_1", "hero_2"]].iloc[at], seed=seed)
        row = at[g["row"]]
        x = self.spot.iloc[row].assign(**{h: g[h[8:]].to_numpy(float) for h in HAND}, villain_class=g["class"].to_numpy(float))
        n, join = len(self.v), lambda a, b: np.concatenate([a, b])
        ahead = _cross(HistGradientBoostingRegressor, pd.concat([self.hand, x], ignore_index=True), join(np.zeros(n), g["ahead"]),
                       join(np.zeros(n, bool), np.ones(len(g), bool)), join(self.fold, self.fold[row]), self.cats,
                       join(np.zeros(n), (1 / often)[row]))[:n].clip(0, 1)
        bettor = self.spot.join(self.v[[f"hero_{c}" for c in ("pct", "rank", "above_1", "above_2")]].astype(float))
        return ahead, self.reverse(), self._chance(self.spot, self.called, self.bet).clip(0.02, 1) * often, bettor

    def defend(self, mine, score, hint):
        """The same bets from the other side: what villain would have won by calling with the hands he folded.

        Hands that fold are never shown. But whatever villain holds when hero bets, he also holds when hero checks back,
        and there it is shown. So this is what calling with every hand of the kind would win, minus the same for the calls
        that were made.

        mine   villain's shown hand is of the kind in question
        score  1, 0.5 or 0: villain's hand against hero's, where both were shown
        hint   given hero's cards: how many hands of this kind villain can hold, and which share of them is ahead
        Returns three values per row that add up over any slice: the gain in bb, the number of folds, and noise: how much this
        one called bet moved what we believe hero bets with. It belongs in the range, not in the gain.
        """
        if self.caller is None:
            self.caller = self._caller()
        ahead, times, often, bettor = self.caller
        win, lose = self.v["if_win"].to_numpy(float), self.v["if_lose"].to_numpy(float)
        guess = ahead * (win - lose) + lose                                     # what a call with this hand wins here
        calls, checks = self.called & self.known, self.check & mine
        stays = np.where(checks, (1 - self.raises) / self.back, 0)              # card removal, and raises are not folds
        expect = self._mean(self.spot, stays * guess / self.pot, self.check, self.pot * times / self.many) * self.pot
        value = np.where(self.check, times * (stays * guess - expect), expect - (calls & mine) * guess)
        # the same total seen from each called bet: what the folded hands would have won against it
        bettor = bettor.assign(**{f"hint{i}": c for i, c in enumerate(np.transpose(hint))})
        folds = np.where(checks, (1 - self.call - self.raises).clip(0) / self.back, 0)
        many = self._mean(bettor, folds, self.check).clip(0)
        both = (folds > 0) & self.v["hero_class"].notna().to_numpy()
        beat = self._mean(bettor, score, both, folds).clip(0, 1) if both.any() else many
        worth = np.where(calls, many * (beat * (win - lose) + lose), 0)
        usual = self._mean(self.spot, worth / self.pot, calls, self.pot / often) * self.pot
        return value, np.where(self.check, times * stays, -(calls & mine).astype(float)), np.where(calls, (worth - usual) / often, 0)
