"""Try to catch the method flattering its results. Uses discovery hands only.

    python -m mda audit money        do pots, bets, rake and winnings add up, hand by hand?
    python -m mda audit fake         deal the real river cards to villains whose answers are known: is the price right?
    python -m mda audit worthless    search and confirm when every call is break-even: how many useless claims get through?
    python -m mda audit rehearse     search and confirm when the true gains are known: are the reported numbers too high?
"""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .deal import KIND_OF, OWN
from .explore import evaluate, scan
from .matching import features
from .modules import river
from .play import seat, select
from .registry import MIN_POWER, SHRINK
from .stats import look_alpha, one_sided, power, summarise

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


def fake(h, size="medium", hands=("air", "high_card", "weak_pair", "second_pair", "top_pair", "trips_plus"), repeats=2, seed=0):
    """Made-up villains on the real cards, so every true gain is known. They call by how strong their hand is on that
    board, tighter or looser by player type, on dangerous rivers and from person to person, and raise their best hands
    and now and then nothing.

    Hero's side keeps its real habits. Every hand that was checked back can also turn up as a bet, as often as the real
    pool bets such a spot, and as much more often with a good hand as the real pool does. Hands that fold stay hidden.

    Checks both sides of the bet: betting instead of checking back, and calling instead of folding. The seat that acts
    first has more hidden hands. It gets the same kind of test on random cards in tests/test_core.py."""
    rng, frac = np.random.default_rng(seed), {"small": 0.33, "medium": 0.62, "large": 0.95, "overbet": 1.6}[size]
    real = river.answers(h, size)
    lean = real.v["hero_class"].replace("air_missed_draw", "air_nothing").map(real.lean).clip(upper=40).fillna(0).to_numpy(float)
    times = (lean / real._mean(real.spot, lean, real.check).clip(0.2) / real.weight)[real.check]          # how often each checked hand is bet instead
    f = h[h["actor_ip"]].set_index("id_hand").loc[real.v["id_hand"][real.check]].reset_index()
    pot, pct, spr = (f[c].to_numpy(float) for c in ("pot_bb", "opp_pct", "spr"))
    chips, ahead = np.minimum(frac, spr) * pot, np.where(f["actor_won"] & f["opp_won"], 0.5, f["actor_won"].astype(float))
    loose = f["opp_pool"].map({"reg": -0.05, "nit": -0.08, "loose_passive": 0.04, "unknown": 0.08, "fish": 0.12}).to_numpy()
    scary = f["texture"].isin(["flush_completing", "straight_completing"]).to_numpy()
    raises = np.where(pct > 0.96, 0.25, np.where(pct < 0.15, 0.03, 0.005))
    final = pot + 2 * chips
    folded, net = pot - river.RAKE * pot - river.jackpot(pot), pot - river.RAKE * final - river.jackpot(final)
    paid = lambda win: np.where(win == 1, net + chips, np.where(win == 0.5, net / 2, -chips))
    held = f["opp_class"].map(KIND_OF).to_numpy()
    people, who = np.unique(f["opp"], return_inverse=True)
    out = []
    for k in range(repeats):
        line = 0.62 + 0.12 * (frac - 0.6) + 0.10 * scary - loose - rng.normal(0, 0.10, len(people))[who]
        calls = np.minimum(1 / (1 + np.exp(-(pct - line) / 0.10)), 1 - raises)
        folds = times * (1 - calls - raises)
        bet_gain = pd.Series((1 - calls - raises) * folded + calls * paid(ahead) + raises * -chips - ahead * folded, index=f["id_hand"])
        i = np.repeat(np.arange(len(f)), rng.poisson(times))
        u = rng.random(len(i))
        answer = np.where(u < calls[i], "C", np.where(u < (calls + raises)[i], "R", "F"))
        hidden = (answer != "C") & ~((answer == "R") & (rng.random(len(i)) < 0.5))
        bets = f.iloc[i].reset_index(drop=True).assign(id_hand=-1 - np.arange(len(i)), bet=True, size=size, bet_bb=chips[i], response=answer, action="B",
                                                       rake_bb=pot[i] - np.where(answer == "C", net[i], folded[i]))
        bets.loc[hidden, ["actor_class", "opp_class", *(f"{side}_{c}" for side in ("actor", "opp") for c in OWN)]] = np.nan
        bets.loc[hidden, [f"{side}_{c}" for side in ("actor", "opp") for c in "12"]] = 0
        g = pd.concat([f.assign(rake_bb=pot - folded), bets], ignore_index=True)
        for play, hand in product(("bet", "call"), hands):
            r = (river.bet_instead_of_check if play == "bet" else river.call_instead_of_fold)(g, size, hand)
            for pool in ("everyone", "reg", "unknown", "loose_passive", "fish"):
                part = r if pool == "everyone" else r[r["villain_pool"] == pool]
                s = summarise(part, 100_000)
                if play == "bet":
                    true = bet_gain.reindex(part.loc[part["is_occ"], "id_hand"]).mean()
                else:
                    mine = (held == hand) & (True if pool == "everyone" else (f["actor_pool"] == pool).to_numpy())
                    true = (folds * paid(1 - ahead))[mine].sum() / folds[mine].sum()
                if s["n"] >= 300:
                    out.append({"play": play, "hand": hand, "against": pool, "n": s["n"], "truth": true, "tool": s["gain_per_occ_bb"], "half": 1.96 * s["se_occ"],
                                "held": abs(s["gain_per_occ_bb"] - true) < 1.96 * s["se_occ"]})
        print(f"  round {k + 1} of {repeats} done", flush=True)
    return pd.DataFrame(out).groupby(["play", "hand", "against"], sort=False).agg(
        rounds=("n", "size"), n=("n", "mean"), true_gain=("truth", "mean"), tool_says=("tool", "mean"), give_or_take=("half", "mean"), range_holds_truth=("held", "mean"))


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
            true = 100 * seat(select(b, s["filter"]), who)["true"].mean()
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


def run(what, h, raw, players, size="medium"):
    show = lambda x: print(pd.DataFrame([x] if isinstance(x, dict) else x).round(3).to_string(index=False), flush=True)
    if what == "money":
        show(money(h, raw))
    elif what == "fake":
        print(fake(h, size).round(3).to_string())
    elif what in ("worthless", "rehearse"):
        for name in ("fold_one_pair", "fold_weak_pair"):
            show(rehearse(h, players, name, worth=what == "rehearse"))
