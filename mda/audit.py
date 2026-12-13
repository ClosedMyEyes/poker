"""Try to catch the method flattering its results. Uses discovery hands only.

    python -m mda audit money        do pots, bets, rake and winnings add up, hand by hand?
    python -m mda audit fake         plant villains with a known fold rate in real spots: is the answer right?
    python -m mda audit worthless    search and confirm when every call is break-even: how many useless claims get through?
    python -m mda audit rehearse     search and confirm when the true gains are known: are the reported numbers too high?
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .cards import BOARD
from .explore import evaluate, scan
from .matching import features
from .modules import river
from .play import seat, select
from .registry import MIN_POWER, SHRINK
from .stats import look_alpha, one_sided, power

ALPHA = look_alpha(1)
PICKS = 10                  # claims taken forward from each search
# How much players really differ in how often a river bet of theirs is beaten, and how often their river
# calls win (standard deviations, after taking out stake, size, line, position and hand)
HABIT = {"villain": 0.11, "hero": 0.045}


def money(h, raw):
    """In a hand with one winner, the winner's result minus the loser's is the pot, minus rake, plus both
    river bets if called. Returns the share of hands where that is right to within 0.02bb."""
    net = raw.set_index(["id_hand", "id_player"])["amt_won"]
    net = {w: net.reindex(pd.MultiIndex.from_arrays([h["id_hand"], h[w]])).to_numpy() for w in ("actor", "opp")}
    bb = h["stake"].str[2:].astype(float) / 100
    called = h["bet"] & (h["response"] == "C") & (h["action"] == "B")
    ok = (h["actor_won"] != h["opp_won"]) & (called | (h["response"] == "F") | ~h["bet"])
    want = h["pot_bb"] - h["rake_bb"].fillna(0) + 2 * h["bet_bb"] * called
    off = (np.abs(net["actor"] - net["opp"]) / bb - want).abs()[ok]
    shown = raw[raw["showdown"].fillna(False).astype(bool)]
    return {"hands_checked": int(ok.sum()), "adds_up": float((off < 0.02).mean()),
            "cards_known_at_showdown": float((shown[["holecard_1", "holecard_2"]] > 0).all(axis=1).mean()),
            "repeated_hand_numbers": int(h["hand_no"].duplicated().sum())}


def fake(h, size="medium", repeats=20, seed=0):
    """Two made-up pools in the real spots, so the true gain of bluffing is known:
    one folds about as often as the real pool, one folds exactly often enough that a bluff gains nothing."""
    rng, frac = np.random.default_rng(seed), 0.62
    ip = h[h["actor_ip"]].reset_index(drop=True)
    v = river.checked_to_ip(ip).assign(log_pot=np.log(ip["pot_bb"]))
    bet = (v["bet"] & (v["size"] == size)).to_numpy()
    air = (~v["bet"] & (v["hero_tier"] == "air")).to_numpy()
    pot = ip["pot_bb"].to_numpy()
    won = np.where(v["hero_won"] & v["villain_won"], 0.5, np.where(v["hero_won"], 1.0, 0.0))
    x, cats = features(v, ["stake", "villain_pool", "hero_pool", "pot_type", "pfr", "line", "matchup", "texture", "log_pot", "spr", *BOARD])
    kw = dict(max_iter=300, learning_rate=0.08, min_samples_leaf=60, categorical_features=cats, random_state=1)
    folds = HistGradientBoostingClassifier(**kw).fit(x[bet], v.loc[bet, "response"] == "F").predict_proba(x)[:, 1]
    wins = HistGradientBoostingRegressor(**kw).fit(x[air], won[air]).predict(x).clip(0, 1)
    people, who = np.unique(ip["opp"], return_inverse=True)
    out = []
    for world, rate in (("folds like the real pool", folds), ("bluffing is worth nothing", (wins + frac) / (1 + frac))):
        for _ in range(repeats):
            f = ip.assign(rake_bb=0.0, bet_bb=np.where(bet, frac * pot, ip["bet_bb"]))
            habit = rng.normal(0, 0.08, len(people))[who]                         # villains differ from each other
            folded = rng.random(len(ip)) < (rate + habit).clip(0, 1)
            f["response"] = np.where(bet, np.where(folded, "F", "C"), ip["response"])
            win = won
            if world == "bluffing is worth nothing":
                win = (rng.random(len(ip)) < wins).astype(float)
                f["actor_won"], f["opp_won"] = win > 0, win == 0
            r = river.bluff_instead_of_check_back(f, size)
            r["value"] += 100 * river.OWN_CARDS * r["per_point"]                  # these villains do not react to hero's cards
            s = evaluate(r, _any_hands(), {}, "all")
            spots = air & np.isin(ip["id_hand"], r.loc[r["is_occ"], "id_hand"])
            due = wins if world == "bluffing is worth nothing" else win
            truth = (pot * (rate - (1 - rate) * frac - due))[spots].mean()
            half = (s["hi"] - s["lo"]) / 2 / s["per_100"]
            out.append({"world": world, "truth": truth, "tool": s["gain_per_occ_bb"], "covered": abs(s["gain_per_occ_bb"] - truth) < half})
    return pd.DataFrame(out).groupby("world").agg(repeats=("truth", "size"), true_gain=("truth", "mean"), tool_says=("tool", "mean"),
                                                  range_holds_truth=("covered", "mean"))


def _any_hands():
    """Gains per spot do not need hands dealt. Any fixed number will do."""
    return pd.DataFrame({"id_player": [0], "amt_bb": [0.1], "hands": [100_000], "vpip_n": [1], "pfr_n": [1]})


def rehearse(h, players, name="fold_one_pair", worth=True, repeats=40, seed=0, who="all"):
    """The whole process on real hands whose results are dealt again with known odds, so every true gain is known.

    worth=True   odds of winning a call as estimated from the real hands
    worth=False  every call is exactly break-even, so any confirmed claim is a mistake

    Each villain and each hero gets a personal edge of either sign, as large as the real differences between
    players, and keeps it in both halves, because the same regulars sit in both databases. Search one half, take
    the ten best slices, test them on the other half with the same rules as `confirm`, compare with the truth."""
    rng, play, out = np.random.default_rng(seed), river.PLAYS[name], []
    rows = play.score(h).reset_index(drop=True)
    net, bet = (rows["pot_bb"] - rows["rake_bb"]).to_numpy(), rows["bet_bb"].to_numpy()
    odds = bet / (net + 2 * bet)
    if worth:
        x, cats = features(rows.assign(frac=bet / net), [*play.dims, "stake", "hero_pool", "hero_class", "pot_bb", "frac", "spr"])
        odds = HistGradientBoostingClassifier(min_samples_leaf=100, categorical_features=cats, random_state=0).fit(
            x, rows["value"] < 0).predict_proba(x)[:, 1]
    rows["true"] = bet - odds * (net + 2 * bet)
    who_is = {c: np.unique(rows[c], return_inverse=True)[1] for c in HABIT}
    for _ in range(repeats):
        edge = sum(rng.normal(0, sd, who_is[c].max() + 1)[who_is[c]] for c, sd in HABIT.items())
        wins = rng.random(len(rows)) < (odds + edge).clip(0, 1)
        dealt = rows.assign(value=np.where(wins, -(net + bet), bet))
        first = rng.random(len(rows)) < 0.5
        a, b = dealt[first], dealt[~first]
        t = scan(play, a, players, who)
        if worth:
            t = t[(t["q"] < 0.05) & (t["bb100"] > 0)]
        for _, s in t.head(PICKS).iterrows():
            if any(not set(v) <= set(b[d].dropna().unique()) for d, v in s["filter"].items()):
                continue
            r = evaluate(b, players, s["filter"], who)
            true = seat(select(b, s["filter"]), who)["true"].sum() * r["bb100"] / (r["gain_per_occ_bb"] * r["n"])
            strong = power(SHRINK * s["bb100"], s["se100"], s["n"], r["n"], ALPHA) >= MIN_POWER
            out.append({"search": s["bb100"], "confirm": r["bb100"], "count_on": r["lo"], "true": true,
                        "passed": one_sided(r, 1) < ALPHA and (strong or not worth)})
    t = pd.DataFrame(out, columns=["search", "confirm", "count_on", "true", "passed"])
    ok = t[t["passed"].astype(bool)]
    res = {"play": name, "seat": who, "claims": len(t), "confirmed": len(ok), "confirmed_share": len(ok) / max(len(t), 1)}
    if worth and len(ok):
        res |= {"not_worth_anything": (ok["true"] <= 0).mean(), "search_vs_truth": ok["search"].sum() / ok["true"].sum(),
                "confirmed_vs_truth": ok["confirm"].sum() / ok["true"].sum(),
                "count_on_vs_truth": ok["count_on"].sum() / ok["true"].sum(), "count_on_too_high": (ok["count_on"] > ok["true"]).mean()}
    return res


def run(what, h, raw, players):
    show = lambda x: print(pd.DataFrame([x] if isinstance(x, dict) else x).round(3).to_string(index=False), flush=True)
    if what == "money":
        show(money(h, raw))
    elif what == "fake":
        print(fake(h).round(3).to_string())
    elif what in ("worthless", "rehearse"):
        for name in ("fold_one_pair", "fold_weak_pair"):
            show(rehearse(h, players, name, worth=what == "rehearse"))
