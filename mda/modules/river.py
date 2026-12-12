"""Heads-up river spots. One extract, several adjustments ("plays").

Hero is you in the spot. Villain is the pool player whose habit is being exploited.

Cards are only seen at showdown, so each play uses rows where that is not a bias:
  * a CALLED river bet always goes to showdown, and both hands are then known, so what folding
    instead would have saved is observed, not modelled;
  * an in-position player who checks back always shows down.

Bet sizes are EFFECTIVE sizes: min(bet, stack behind) / pot. Shoving 300% pot into a player with
half a pot left is a half-pot bet.
"""
import numpy as np
import pandas as pd

from ..cards import TIER, classify, decode, river_texture
from ..play import Play
from ..players import pools, stake_name, stake_tier

NAME = "river"
TABLES = ("cash_hand_player_statistics", "cash_hand_summary", "cash_limit", "lookup_actions")
# alias -> (table, column). Optional ones become NULL when a PT4 version lacks them.
OPTIONAL = {"rake": ("cash_hand_summary", "amt_rake"), "hand_no": ("cash_hand_summary", "hand_no")}

# Two rows per hand (one per player who saw the river). Everything about earlier streets is kept as
# PT4's action strings (X check, B bet, C call, R raise, F fold, in order), so lines can be exact.
SQL = """
SELECT chps.id_hand, chps.id_player, chps.flg_hero AS hero, cl.amt_bb, chps.position,
  chps.flg_r_has_position AS ip, chps.flg_r_open_opp AS r_open_opp, chps.flg_r_bet AS r_bet,
  lap.action AS p_action, laf.action AS f_action, lat.action AS t_action, lar.action AS r_action,
  chps.val_f_bet_made_pct AS f_bet_pct, chps.val_t_bet_made_pct AS t_bet_pct,
  chps.val_r_bet_made_pct AS r_bet_pct, chps.amt_r_bet_made AS r_bet_amt,
  chps.amt_r_effective_stack AS r_eff_stack, chs.amt_pot_r AS pot_r,
  chs.str_aggressors_p AS pf_aggressors, chs.cnt_players_f, chs.cnt_players_t,
  chps.flg_showdown AS showdown, chps.flg_won_hand AS won, chps.amt_won,
  chps.holecard_1, chps.holecard_2, chs.card_1, chs.card_2, chs.card_3, chs.card_4, chs.card_5,
  chs.date_played, {rake} AS rake, {hand_no} AS hand_no
FROM cash_hand_player_statistics chps
JOIN cash_hand_summary chs ON chs.id_hand = chps.id_hand
JOIN cash_limit cl ON cl.id_limit = chps.id_limit
LEFT JOIN lookup_actions lap ON lap.id_action = chps.id_action_p
LEFT JOIN lookup_actions laf ON laf.id_action = chps.id_action_f
LEFT JOIN lookup_actions lat ON lat.id_action = chps.id_action_t
LEFT JOIN lookup_actions lar ON lar.id_action = chps.id_action_r
WHERE chs.cnt_players_r = 2 AND chps.flg_r_saw AND cl.flg_nlpl AND cl.id_gametype = 1
"""

SIZE_BINS = [0, 40, 80, 120, np.inf]
SIZES = ["small", "medium", "large", "overbet"]
ONE_PAIR = ["weak_pair", "top_pair_overpair"]
POSITION = {0: "BTN", 1: "CO", 2: "MP", 3: "EP", 8: "BB", 9: "SB"}


def sql(have):
    t = {"cash_hand_summary": "chs", "cash_hand_player_statistics": "chps"}
    return SQL.format(**{a: (f"{t[tb]}.{c}" if c in have[tb] else "NULL") for a, (tb, c) in OPTIONAL.items()})


def _street(a, b):
    """Who bet a street: 'actor', 'opp', 'xx' (checked through), 'raised', or 'other' (a third
    player bet and both of these called)."""
    raised = a.str.contains("R|BC|CC") | b.str.contains("R|BC|CC")
    return np.select([raised, a.str.startswith("B"), b.str.startswith("B"), (a == "X") & (b == "X")],
                     ["raised", "actor", "opp", "xx"], "other")


def build(raw, players):
    """One row per hand. "actor" bet the river, or had position and checked it back."""
    d = raw.copy()
    for c in ("ip", "r_open_opp", "r_bet", "showdown", "won"):
        d[c] = d[c].fillna(False).astype(bool)
    for c in ("f_action", "t_action", "r_action", "pf_aggressors"):
        d[c] = d[c].fillna("")
    hole, board = ["holecard_1", "holecard_2"], [f"card_{i}" for i in range(1, 6)]
    d[hole + board] = d[hole + board].fillna(0).astype(int)
    d = d[(d[board] > 0).all(axis=1) & (d["pot_r"] > 0)].reset_index(drop=True)
    known = (d[hole] > 0).all(axis=1) & d["showdown"]
    d["cls"] = pd.Series(None, index=d.index, dtype=object)
    d.loc[known, "cls"] = [classify(decode(r[0]), decode(r[1]), [decode(x) for x in r[2:]])
                           for r in d.loc[known, hole + board].itertuples(index=False)]

    both = ["id_hand", "id_player", "position", "f_action", "t_action", "r_action", "r_eff_stack", "cls", "won"]
    h = d.merge(d[both], on="id_hand", suffixes=("", "_opp"))
    h = h[h["id_player"] != h["id_player_opp"]]
    h = h[h["r_bet"] | (h["ip"] & h["r_open_opp"] & (h["r_action"] == "X"))].drop_duplicates("id_hand")

    bb, pot = h["amt_bb"], h["pot_r"]
    eff = h["r_bet_amt"].clip(upper=h[["r_eff_stack", "r_eff_stack_opp"]].min(axis=1))
    last = h["pf_aggressors"].str[-1:]
    n_aggr = h["pf_aggressors"].str.len()
    out = pd.DataFrame({
        "id_hand": h["id_hand"], "hand_no": h["hand_no"], "date": h["date_played"],
        "actor": h["id_player"], "opp": h["id_player_opp"],
        "stake": stake_name(bb), "stake_tier": stake_tier(bb), "actor_ip": h["ip"],
        # the big blind counts as the first aggressor, so one aggressor means nobody raised
        "pot_type": n_aggr.map({1: "limped", 2: "SRP", 3: "3BP"}).fillna("4BP+"),
        "pfr": np.select([n_aggr <= 1, last == h["position"].astype(str), last == h["position_opp"].astype(str)],
                         ["nobody", "actor", "opp"], "other"),
        "flop": _street(h["f_action"], h["f_action_opp"]), "turn": _street(h["t_action"], h["t_action_opp"]),
        "actor_pos": h["position"].map(POSITION).fillna("other"),
        "opp_pos": h["position_opp"].map(POSITION).fillna("other"),
        "bet": h["r_bet"], "action": h["r_action"], "response": h["r_action_opp"].str.lstrip("X").str[:1],
        "pot_bb": pot / bb, "bet_bb": eff / bb, "rake_bb": h["rake"].astype(float) / bb,
        "actor_class": h["cls"], "opp_class": h["cls_opp"],
        "actor_won": h["won"], "opp_won": h["won_opp"],
        "size": pd.cut(100 * eff / pot, SIZE_BINS, labels=SIZES).astype(object).where(h["r_bet"]),
        "depth": pd.cut(h["r_eff_stack"] / pot, [-1, 0.5, 1.5, np.inf],
                        labels=["spr<0.5", "spr0.5-1.5", "spr>1.5"]).astype(object),
    })
    out["texture"] = [river_texture([decode(x) for x in r]) for r in h[board].itertuples(index=False)]
    pool = pools(players)
    for who in ("actor", "opp"):
        out[f"{who}_tier"] = out[f"{who}_class"].map(TIER)
        out[f"{who}_pool"] = out[who].map(pool).fillna("unknown")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Views: the rows a play uses, with every dimension named from hero's side
# ---------------------------------------------------------------------------

def _hero_terms(h, villain):
    hero = "opp" if villain == "actor" else "actor"
    who = {villain: "villain", hero: "hero"}
    v = h[["id_hand", "date", "stake", "stake_tier", "pot_type", "texture", "depth", "size", "bet", "response",
           "pot_bb", "bet_bb", "rake_bb"]].copy()
    v["id_player"] = h[villain]
    v["villain_pool"], v["hero_pool"] = h[f"{villain}_pool"], h[f"{hero}_pool"]
    v["villain_ip"] = np.where(h["actor_ip"] == (villain == "actor"), "IP", "OOP")
    v["line"] = h["flop"].replace(who) + "-" + h["turn"].replace(who)      # e.g. xx-hero: checked flop, hero bet turn
    v["pfr"] = h["pfr"].replace(who)
    v["matchup"] = h[f"{hero}_pos"] + "v" + h[f"{villain}_pos"]
    for side, name in ((hero, "hero"), (villain, "villain")):
        v[f"{name}_class"], v[f"{name}_tier"], v[f"{name}_won"] = h[f"{side}_class"], h[f"{side}_tier"], h[f"{side}_won"]
    v["rake_bb"] = v["rake_bb"].fillna(0)
    return v


def facing_bet(h):
    """Hero called a river bet. Cards are known on both sides."""
    return _hero_terms(h[h["bet"] & (h["action"] == "B") & (h["response"] == "C")], "actor")


def checked_to_ip(h):
    """Hero is in position and villain checked the river to hero."""
    return _hero_terms(h[h["actor_ip"]], "opp")


# ---------------------------------------------------------------------------
# Plays
# ---------------------------------------------------------------------------

def fold_instead_of_call(v, tiers):
    """Gain = what the call actually lost. Observed, because both hands are shown."""
    s = v[v["hero_tier"].isin(tiers)]
    net = s["pot_bb"] - s["rake_bb"]
    call = np.where(s["hero_won"] & s["villain_won"], net / 2, np.where(s["hero_won"], net + s["bet_bb"], -s["bet_bb"]))
    return s.assign(value=-call, infl=-call, is_occ=True)


# Fold rates are measured in the most specific of these groups that still has MIN_BETS bets
CELLS = (["pot_type", "line", "texture"], ["line", "texture"], ["line"], [])
MIN_BETS = 50


def bluff_instead_of_check_back(v, size="medium"):
    """Villain checked, hero checked back with air. Gain = EV of betting `size` minus what the check won.

    Modelled: the fold rate comes from bets hero's side of the pool did make in the same kind of
    spot, and a bluff that is not folded to is counted as losing the whole bet.
    """
    checks = v[~v["bet"] & (v["hero_tier"] == "air")].reset_index(drop=True)
    bets = v[v["bet"] & (v["size"] == size)].reset_index(drop=True)
    u = np.where(bets["response"] == "F", 1 - bets["rake_bb"] / bets["pot_bb"], -bets["bet_bb"] / bets["pot_bb"])
    ev, infl = np.full(len(checks), np.nan), np.zeros(len(bets))
    pot = checks["pot_bb"].to_numpy()
    for cell in CELLS:
        todo = np.isnan(ev)
        if not todo.any() or len(bets) < MIN_BETS:
            break
        code, k = np.zeros(len(checks) + len(bets), int), 1
        for dim in cell:
            part, seen = pd.factorize(pd.concat([checks[dim], bets[dim]], ignore_index=True))
            code, k = code * len(seen) + part, k * len(seen)
        ck, bk = code[:len(checks)], code[len(checks):]
        nb = np.bincount(bk, minlength=k)
        mean = np.bincount(bk, weights=u, minlength=k) / np.maximum(nb, 1)
        use = todo & (nb[ck] >= MIN_BETS)
        ev[use] = mean[ck[use]]
        # Each bet moves its group's fold rate, which is applied to every check there
        w = np.bincount(ck[use], weights=pot[use], minlength=k)
        infl += (u - mean[bk]) * w[bk] / np.maximum(nb[bk], 1)
    net = checks["pot_bb"] - checks["rake_bb"]
    got = np.where(checks["hero_won"] & checks["villain_won"], net / 2, np.where(checks["hero_won"], net, 0))
    checks["value"] = checks["infl"] = ev * pot - got
    checks = checks[~np.isnan(ev)]
    return pd.concat([checks.assign(is_occ=True), bets.assign(value=0.0, infl=infl, is_occ=False)], ignore_index=True)


FACING_DIMS = ("stake_tier", "villain_pool", "villain_ip", "pot_type", "pfr", "line", "matchup", "texture", "depth", "size")
CHECKED_DIMS = ("stake_tier", "villain_pool", "pot_type", "pfr", "line", "matchup", "texture", "depth")


def _fold(text, tiers):
    return Play(text, facing_bet, lambda v: fold_instead_of_call(v, tiers), FACING_DIMS, "observed", rowwise=True)


def _bluff(pct, size):
    def view(h):
        v = checked_to_ip(h)
        return v[(v["bet"] & (v["size"] == size)) | (~v["bet"] & (v["hero_tier"] == "air"))]
    return Play(f"In position, checked to on the river: bluff {pct} pot with no pair instead of checking back",
                view, lambda v: bluff_instead_of_check_back(v, size), CHECKED_DIMS, "modelled")


PLAYS = {
    "fold_one_pair": _fold("Fold one-pair hands to a river bet instead of calling", ONE_PAIR),
    "fold_weak_pair": _fold("Fold second pair or worse to a river bet instead of calling", ["weak_pair"]),
    "fold_air": _fold("Fold no-pair hands to a river bet instead of calling", ["air"]),
    "bluff_ip_small": _bluff("up to 40%", "small"),
    "bluff_ip_medium": _bluff("41-80%", "medium"),
    "bluff_ip_large": _bluff("81-120%", "large"),
    "bluff_ip_overbet": _bluff("over 120%", "overbet"),
}


# ---------------------------------------------------------------------------
# Descriptive tables
# ---------------------------------------------------------------------------

def composition(h, by=("stake_tier", "villain_ip", "size")):
    """What called river bets are made of, and the EV in pots of calling with a hand that beats only air."""
    s = facing_bet(h)
    frac, air = s["bet_bb"] / s["pot_bb"], s["villain_tier"] == "air"
    s = s.assign(air=air, balanced_air=frac / (1 + 2 * frac), trips_plus=s["villain_tier"] == "trips_plus",
                 ev_bluffcatch_pots=np.where(air, 1 + frac, -frac))
    return s.groupby(list(by), observed=True).agg(
        n=("air", "size"), air=("air", "mean"), balanced_air=("balanced_air", "mean"),
        trips_plus=("trips_plus", "mean"), ev_bluffcatch_pots=("ev_bluffcatch_pots", "mean")).round(3).reset_index()


def fold_rates(h, by=("stake_tier", "size")):
    """How often the out-of-position player folds to a river bet after checking, against the fold
    rate a bluff with no equity needs."""
    s = checked_to_ip(h)
    s = s[s["bet"]]
    frac = s["bet_bb"] / s["pot_bb"]
    s = s.assign(fold=s["response"] == "F", needed=frac / (1 + frac))
    return s.groupby(list(by), observed=True).agg(
        n=("fold", "size"), fold=("fold", "mean"), needed=("needed", "mean")).round(3).reset_index()
