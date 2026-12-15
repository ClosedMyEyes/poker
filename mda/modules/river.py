"""Heads-up river spots. One extract, several adjustments ("plays").

Hero is you in the spot. Villain is the pool player whose habit is being exploited.

Cards are only seen at showdown, so each play uses rows where that is not a bias:
  * a CALLED river bet always goes to showdown, and both hands are then known, so what folding
    instead would have saved is observed, not modelled;
  * an in-position player who checks back always shows down.

Bet sizes are EFFECTIVE sizes: min(bet, stack behind) / pot. Shoving 300% pot into a player with
half a pot left is a half-pot bet.
"""
import weakref

import numpy as np
import pandas as pd

from ..answers import CARDS, Answers, common, stands_for
from ..cards import BOARD, TIER, board_group, board_numbers, classify, decode, river_texture
from ..deal import KIND_OF, MIX, OWN, ROOM, strength
from ..play import Play
from ..players import pools, stake_name, stake_tier
from .. import rake as site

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

SIZE_BINS = [0, 40, 80, 120, 250, np.inf]
SIZES = ["small", "medium", "large", "overbet", "huge"]
ONE_PAIR = ["weak_pair", "top_pair_overpair"]
POSITION = {0: "BTN", 1: "CO", 2: "MP", 3: "EP", 8: "BB", 9: "SB"}
# The site takes 1bb for its jackpot from every pot of 30bb or more. The winner never sees it, and PT4 does
# not count it as rake. `python -m mda audit money` shows it: with the fee every stake adds up, without it none do.
JACKPOT_FROM, JACKPOT_FEE = 30, 1.0
RAKE = 0.05                                                # of the final pot, up to the stake's cap (mda/rake.py), for bets nobody made.
                                                           # Real pots use the rake PT4 saw.
EARLY = ["flop_bet", "turn_bet", "flop_players", "turn_players"]


def sql(have):
    t = {"cash_hand_summary": "chs", "cash_hand_player_statistics": "chps"}
    return SQL.format(**{a: (f"{t[tb]}.{c}" if c in have[tb] else "NULL") for a, (tb, c) in OPTIONAL.items()})


def jackpot(final):
    """In bb, from the final pot in bb."""
    return JACKPOT_FEE * (final >= JACKPOT_FROM - 1e-6)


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

    d.loc[~known, hole] = 0                          # cards count only when they were shown to everyone
    both = ["id_hand", "id_player", "position", "f_action", "t_action", "r_action", "r_eff_stack", "cls", "won", "f_bet_pct", "t_bet_pct", *hole]
    h = d.merge(d[both], on="id_hand", suffixes=("", "_opp"))
    h = h[h["id_player"] != h["id_player_opp"]]
    h = h[h["r_bet"] | (h["ip"] & h["r_open_opp"] & (h["r_action"] == "X"))].drop_duplicates("id_hand")

    bb, pot = h["amt_bb"], h["pot_r"]
    stack = h[["r_eff_stack", "r_eff_stack_opp"]].min(axis=1)
    eff = h["r_bet_amt"].clip(upper=stack)
    last = h["pf_aggressors"].str[-1:]
    n_aggr = h["pf_aggressors"].str.len()
    response = h["r_action_opp"].str.lstrip("X").str[:1]
    final = pot + 2 * eff * (h["r_bet"] & (response == "C"))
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
        "bet": h["r_bet"], "action": h["r_action"], "response": response,
        "pot_bb": pot / bb, "bet_bb": eff / bb, "rake_bb": h["rake"].astype(float) / bb + jackpot(final / bb),
        "actor_class": h["cls"], "opp_class": h["cls_opp"],
        "actor_won": h["won"], "opp_won": h["won_opp"],
        "size": pd.cut(100 * eff / pot, SIZE_BINS, labels=SIZES).astype(object).where(h["r_bet"]),
        "spr": stack / pot,
        "depth": pd.cut(stack / pot, [-1, 0.5, 1.5, np.inf],
                        labels=["spr<0.5", "spr0.5-1.5", "spr>1.5"]).astype(object),
    })
    out["texture"] = [river_texture([decode(x) for x in r]) for r in h[board].itertuples(index=False)]
    out[BOARD] = board_numbers(h[board]).to_numpy()
    for street, c in (("flop", "f"), ("turn", "t")):
        out[f"{street}_bet"] = h[[f"{c}_bet_pct", f"{c}_bet_pct_opp"]].max(axis=1).astype("float32")          # % of the pot
        out[f"{street}_players"] = h[f"cnt_players_{c}"].astype("float32")
    for who, end in (("actor", ""), ("opp", "_opp")):
        for k, c in enumerate(hole, 1):
            out[f"{who}_{k}"] = h[f"{c}{end}"].astype("int8")                      # 0 when not shown
    out[board] = h[board].astype("int8")
    made = strength(h[board], **{who: out[[f"{who}_1", f"{who}_2"]] for who in ("actor", "opp")})
    out = pd.concat([out, made.set_index(out.index)], axis=1)
    pool = pools(players)
    for who in ("actor", "opp"):
        out[f"{who}_tier"] = out[f"{who}_class"].map(TIER)
        out[f"{who}_pool"] = out[who].map(pool).fillna("unknown")
    out["opp_river"] = river_habit(out)
    return out.reset_index(drop=True)


def river_habit(h, who="opp", least=10, prior=15, edge=0.03):
    """Does this player fold rivers more than others do? Compared with everyone's answers to the same bet size in the same
    position. Taken from the other half of the hands only, so a hand never describes itself."""
    half = h["id_hand"] % 2
    faced = h[h["bet"] & h["response"].isin(["F", "C", "R"])]
    stays = (faced["response"] != "F").astype(float)
    more = stays - stays.groupby([faced["size"], faced["actor_ip"], faced["action"]]).transform("mean")
    t = more.groupby([faced["opp"], half[faced.index]]).agg(["sum", "size"])
    t = t.reindex(pd.MultiIndex.from_arrays([h[who], 1 - half])).fillna(0).set_axis(h.index)
    more, n = t["sum"] / (t["size"] + prior), t["size"]
    return pd.Series(np.select([n < least, more < -edge, more > edge], ["few rivers seen", "folds rivers", "calls rivers"], "average"), index=h.index, dtype=object)


# ---------------------------------------------------------------------------
# Views: the rows a play uses, with every dimension named from hero's side
# ---------------------------------------------------------------------------

def _hero_terms(h, villain):
    hero = "opp" if villain == "actor" else "actor"
    who = {villain: "villain", hero: "hero"}
    v = h[["id_hand", "date", "stake", "stake_tier", "pot_type", "texture", "depth", "spr", "size", "bet", "response",
           "pot_bb", "bet_bb", "rake_bb", *CARDS, *BOARD, *EARLY, *MIX]].copy()
    v["villain"], v["hero"] = h[villain], h[hero]
    v["villain_pool"], v["hero_pool"] = h[f"{villain}_pool"], h[f"{hero}_pool"]
    v["villain_ip"] = np.where(h["actor_ip"] == (villain == "actor"), "IP", "OOP")
    v["line"] = h["flop"].replace(who) + "-" + h["turn"].replace(who)      # e.g. xx-hero: checked flop, hero bet turn
    v["pfr"] = h["pfr"].replace(who)
    v["matchup"] = h[f"{hero}_pos"] + "v" + h[f"{villain}_pos"]
    for side, name in ((hero, "hero"), (villain, "villain")):
        v[f"{name}_class"], v[f"{name}_tier"], v[f"{name}_won"] = h[f"{side}_class"], h[f"{side}_tier"], h[f"{side}_won"]
        own = ["1", "2", *OWN]
        v[[f"{name}_{c}" for c in own]] = h[[f"{side}_{c}" for c in own]]
    if villain == "opp":
        v["villain_river"] = h["opp_river"]
    v["board"], v["high"] = board_group(v)
    return v.assign(rake_bb=v["rake_bb"].fillna(0), log_pot=np.log(v["pot_bb"].astype(float)))


def facing_bet(h):
    """Hero called a river bet. Cards are known on both sides."""
    return _hero_terms(h[h["bet"] & (h["action"] == "B") & (h["response"] == "C")], "actor")


def checked_to_ip(h):
    """Hero is in position and villain checked the river to hero."""
    return _hero_terms(h[h["actor_ip"]], "opp")


# ---------------------------------------------------------------------------
# Plays
# ---------------------------------------------------------------------------

FACING_DIMS = ("stake_tier", "villain_pool", "villain_ip", "pot_type", "pfr", "line", "matchup", "texture", "board", "high", "depth", "size")
CHECKED_DIMS = ("stake_tier", "villain_pool", "villain_river", "pot_type", "pfr", "line", "matchup", "texture", "board", "high", "depth", "pot_size")
POT_BINS, POT_SIZES = [0, 6, 12, 25, np.inf], ["pot<6bb", "pot6-12bb", "pot12-25bb", "pot>25bb"]

def fold_instead_of_call(h, tiers):
    """Gain = what the call actually lost. Observed, because both hands are shown."""
    s = facing_bet(h)
    s = s[s["hero_tier"].isin(tiers)]
    net = s["pot_bb"] - s["rake_bb"]
    call = np.where(s["hero_won"] & s["villain_won"], net / 2, np.where(s["hero_won"], net + s["bet_bb"], -s["bet_bb"]))
    return s.assign(value=-call, is_occ=True)


SPOT = ["stake", "villain_pool", "villain_river", "hero_pool", "pot_type", "pfr", "line", "matchup", "texture", "log_pot", "spr", *BOARD, *MIX, *EARLY]
_priced = {}


def _recall(key, h):
    """What was worked out for these same hands before, if it is still kept."""
    if key in _priced and _priced[key][0]() is h:
        _priced[key] = _priced.pop(key)                                          # last used, last to go
        return _priced[key][1]


def _keep(key, h, what, most=3):
    _priced.pop(key, None)
    while len(_priced) >= most:                                                  # they are big
        _priced.pop(next(iter(_priced)))
    _priced[key] = weakref.ref(h), what
    return what


def _kept(v):
    """What checking the river won hero in bb, and with which hand, as far as it was shown: after a check behind, or when
    hero called a bet. Check-folds win nothing."""
    net = v["pot_bb"] - v["rake_bb"]
    won = np.where(v["hero_won"] & v["villain_won"], net / 2, np.where(v["hero_won"], net + v["bet_bb"].fillna(0), -v["bet_bb"].fillna(0)))
    return v.assign(kept=won, kept_hand=v["hero_class"].map(KIND_OF))


def _act_first(h):
    """Hero is out of position and bet the river, or checked it. After a check villain's hand is shown when villain checks
    back, or bets and gets called. Each called bet stands for the bets that stayed hidden."""
    ip = checked_to_ip(h)
    many = stands_for(ip.assign(frac=np.where(ip["bet"], ip["bet_bb"] / ip["pot_bb"], 0)), [*SPOT, "frac"])
    bets = _hero_terms(h[~h["actor_ip"] & h["bet"] & h["action"].str.startswith("B")], "opp").assign(stands_for=1.0)
    after = h["actor_ip"]
    checks = _hero_terms(h[after], "actor").assign(stands_for=many, villain_river=river_habit(h, "actor")[after].to_numpy())
    called = checks["bet"] & (checks["response"] == "C")
    checks = _kept(checks[checks["villain_class"].notna() & (~checks["bet"] | called)])
    called = checks["bet"]                                                       # with these hands hero called, so they are not what hero checks in general
    checks.loc[called, ["hero_class", *(f"hero_{c}" for c in OWN)]] = np.nan
    checks.loc[called, ["hero_1", "hero_2"]] = 0
    checks.loc[called, "rake_bb"] = site.rake(checks.loc[called, "pot_bb"], checks.loc[called, "stake"])
    return pd.concat([bets, checks.assign(bet=False, response="", size=None)], ignore_index=True)


def answers(h, size, seat="ip"):
    """How villains answer a river bet of this size.

    seat  where the bettor sits: "ip" was checked to, "oop" acts first"""
    out = _recall((size, seat), h)
    if out is not None:
        return out
    if seat == "ip":
        v = _kept(checked_to_ip(h).assign(bet_bb=lambda x: x["bet_bb"].where(x["bet"], 0)))
        shown = v["villain_class"].notna() & v["hero_class"].notna()
    else:
        v = _recall("first", h)
        if v is None:
            v = _keep("first", h, _act_first(h))
        shown = v["villain_class"].notna()
    least = SIZE_BINS[SIZES.index(size)] / 100
    v = v[(v["bet"] & (v["size"] == size)) | (~v["bet"] & shown & (v["spr"] > least))].reset_index(drop=True)
    if v["bet"].any() and not v["bet"].all():
        v = v[common(v, SPOT)].reset_index(drop=True)
    pot, bet = v["pot_bb"].to_numpy(float), v["bet"].to_numpy(bool)
    frac = np.where(bet, v["bet_bb"] / pot, 0.0)
    v["frac"] = np.where(bet, frac, np.minimum(frac[bet].mean() if bet.any() else 0.0, v["spr"]))
    chips, called, folded = v["frac"] * pot, bet & (v["response"] == "C"), bet & (v["response"] == "F")
    final = pot + 2 * chips
    v["if_fold"] = pot - np.where(~bet | folded, v["rake_bb"], site.rake(pot, v["stake"]))
    net = pot - np.where(called, v["rake_bb"], site.rake(final, v["stake"]))
    v["if_win"], v["if_tie"], v["if_lose"] = net + chips, net / 2, -chips
    v["pot_size"] = pd.cut(pot, POT_BINS, labels=POT_SIZES).astype(object)
    v["hero_hand"] = v["hero_class"].map(KIND_OF)
    return _keep((size, seat), h, Answers(v, SPOT, ("villain_pool", "hero_pool"))) if bet.any() and not bet.all() else None


def bet_instead_of_check(h, size, hand, seat="ip"):
    """Hero checked the river, in position after villain checked or first to act. Gain = what betting `size` would have won
    minus what the check won.

    In position both hands are shown, so the only guess is whether villain's real hand calls (see answers.py). Out of position
    hero's hand is shown when villain checks back. What check-raises win is not counted there. Up to top pair about 1 hand in 100
    does that or fewer, but two pair or better does it too often to be priced.
    """
    a = answers(h, size, seat)
    if a is None:
        return checked_to_ip(h).assign(value=0.0, times=0.0, is_occ=False, per_point=0.0, pot_size=None).iloc[:0]
    v, kinds = a.v, TOGETHER.get(hand, (hand,))
    score = np.where(v["hero_won"] & v["villain_won"], 0.5, v["hero_won"].astype(float))
    value = times = 0
    for kind in kinds:
        left = v[[f"villain_{c}" for c in ROOM if KIND_OF[c[5:]] == kind]].sum(axis=1, min_count=1)
        kept = np.where(a.check & (v["kept_hand"] == kind), v["kept"], 0)
        more = a.price(a.check & (v["hero_hand"] == kind).to_numpy(), score, kept, np.column_stack([left, v[f"villain_edge_{kind}"]]))
        value, times = value + more[0], times + more[1]
    v = v.assign(value=value, times=times, is_occ=a.check & v["hero_hand"].isin(kinds).to_numpy())
    if hand in ("air", "high_card", "weak"):
        v["per_point"] = times * 0.01 * (1 + v["frac"]) * v["pot_bb"]             # cost of villain folding one point less
    return v


def _other_side(v):
    """The same rows with hero and villain changing names."""
    swap = lambda text: text.str.replace("villain", "#").str.replace("hero", "villain").str.replace("#", "hero")
    v = v.rename(columns={c: swap(pd.Series([c]))[0] for c in v if c.startswith(("villain", "hero"))})
    return v.assign(line=swap(v["line"]), pfr=swap(v["pfr"]), matchup=v["matchup"].str.replace(r"^(.+)v(.+)$", r"\2v\1", regex=True),
                    villain_ip=v["hero_ip"].map({"IP": "OOP", "OOP": "IP"}))


def call_instead_of_fold(h, size, hand, seat="oop"):
    """Villain bet `size` on the river and hero, in `seat`, folded. Gain = what calling would have won.

    Folded hands are never shown. Their number and strength come from the same spots when villain did not bet, and what
    a call wins comes from the calls that were made (see Answers.defend). `n` counts those calls.
    """
    a = answers(h, size, "ip" if seat == "oop" else "oop")
    if a is None:
        return _hero_terms(h[h["actor_ip"]], "actor").assign(value=0.0, times=0.0, is_occ=False, pot_size=None).iloc[:0]
    v = _other_side(a.v)
    mine = (v["hero_class"].map(KIND_OF) == hand).to_numpy()
    score = np.where(v["hero_won"] & v["villain_won"], 0.5, v["hero_won"].astype(float))
    left = v[[f"villain_{c}" for c in ROOM if KIND_OF[c[5:]] == hand]].sum(axis=1, min_count=1)
    value, times, noise = a.defend(mine, score, np.column_stack([left, v[f"villain_edge_{hand}"]]))
    return v.assign(value=value, times=times, noise=noise, is_occ=a.called & mine)


def lead_into_bettor(h, sizes=("medium", "large"), least=10):
    """You called a turn bet and act first on the river with nothing. Gain = what leading would have won minus what the check won.

    A floor: the lead counts as lost whenever villain does not fold. What it wins comes from the leads that were made, set
    against the checks with nothing in the same kind of spot (opponent, river card, board, flop action, pot, stakes). Few
    players lead here, so this compares with the leads themselves and not with bets in general. `n` counts those leads.
    """
    leads = _hero_terms(h[~h["actor_ip"] & (h["turn"] == "opp") & (h["flop"] != "raised") & h["bet"] & h["action"].str.startswith("B")
                          & h["size"].isin(sizes) & h["response"].isin(["F", "C", "R"])], "opp")
    after = _hero_terms(h[h["actor_ip"] & (h["turn"] == "actor") & (h["flop"] != "raised")], "actor")
    v = pd.concat([leads.assign(lead=True), after.assign(lead=False)], ignore_index=True)
    pot, lead = v["pot_bb"].to_numpy(float), v["lead"].to_numpy(bool)
    coarse = ["villain_pool", "texture", "board"]
    fine = v.assign(deep=pd.cut(pot, POT_BINS, labels=False))[[*coarse, "line", "deep", "stake_tier"]].astype(str).agg("|".join, axis=1)
    spot = fine.where(fine.map(fine[lead].value_counts()).fillna(0) >= least, v[coarse].astype(str).agg("|".join, axis=1)).to_numpy()
    seen = ~lead & ~v["bet"].to_numpy(bool) & (v["hero_class"].map(KIND_OF) == "air").to_numpy()
    back = pd.Series(~v["bet"][~lead].astype(bool)).groupby(spot[~lead]).mean()
    times = np.where(seen, 1 / pd.Series(spot).map(back).fillna(1).clip(0.05).to_numpy(float), 0)                  # after a check villain may bet, and then nothing folds unseen
    won = np.where(v["response"] == "F", pot - v["rake_bb"], -v["bet_bb"].astype(float))
    win = pd.Series(won[lead]).groupby(spot[lead]).mean().reindex(pd.unique(spot)).to_dict()
    mean, many, made = pd.Series(spot).map(win).to_numpy(float), pd.Series(times).groupby(spot).sum(), pd.Series(lead).groupby(spot).sum()
    weight = pd.Series(spot).map(many / made.where(made > 0)).to_numpy(float)
    ok = ~np.isnan(mean) & (pd.Series(spot).map(made).to_numpy() >= least)       # spots where almost nobody leads are left out
    kept = np.where(v["hero_won"] & v["villain_won"], 0.5, v["hero_won"].astype(float)) * (pot - v["rake_bb"])
    value = np.where(lead, weight * (won - mean), np.where(seen, times * mean - kept, 0))
    return v.assign(value=value, times=times, is_occ=lead, pot_size=pd.cut(pot, POT_BINS, labels=POT_SIZES).astype(object))[ok & (lead | seen)].reset_index(drop=True)


def _fold(text, tiers):
    return Play(text, lambda h: fold_instead_of_call(h, tiers), FACING_DIMS, "observed")


PCT = {"small": "up to 40%", "medium": "41-80%", "large": "81-120%", "overbet": "121-250%"}          # huge bets are too rare to price
# "ace high" means king high when the board has an ace, and so on
WITH = {"air": "no pair, worse than ace high", "high_card": "ace high", "weak_pair": "third pair or worse", "second_pair": "second pair",
        "top_pair": "top pair", "overpair": "an overpair", "two_pair": "two pair", "trips_plus": "trips or better"}
TOGETHER = {"weak": ("air", "high_card", "weak_pair")}                           # one play for hands that are played the same way


def _bet(size, hand, seat):
    spot, check = {"ip": ("In position, checked to on the river", "checking back"), "oop": ("Out of position on the river", "checking")}[seat]
    return Play(f"{spot}: bet {PCT[size]} pot with {WITH.get(hand, 'anything worse than second pair')} instead of {check}",
                lambda h: bet_instead_of_check(h, size, hand, seat), CHECKED_DIMS, "modelled",
                tuple(f"{seat} betting or checking {kind}" for kind in TOGETHER.get(hand, (hand,))))


def _call(size, hand, seat):
    spot = {"oop": "Out of position, you check the river and they bet", "ip": "In position, they bet the river"}[seat]
    return Play(f"{spot} {PCT[size]} pot: call with {WITH[hand]} instead of folding",
                lambda h: call_instead_of_fold(h, size, hand, seat), tuple(d for d in CHECKED_DIMS if d != "villain_river"), "modelled",
                (f"{seat} facing {size} with {hand}",))


PLAYS = {
    "lead_into_bettor": Play("Out of position, you called a turn bet: bet 41-120% pot on the river with no pair, worse than ace high instead of checking",
                             lead_into_bettor, ("stake", "stake_tier", "villain_pool", "pot_type", "pfr", "line", "matchup", "texture", "board", "high", "pot_size"), "floor"),
    "fold_one_pair": _fold("Fold one-pair hands to a river bet instead of calling", ONE_PAIR),
    "fold_weak_pair": _fold("Fold second pair or worse to a river bet instead of calling", ["weak_pair"]),
    "fold_air": _fold("Fold no-pair hands to a river bet instead of calling", ["air"]),
    **{f"call_{seat}_{size}_{hand}": _call(size, hand, seat) for seat in ("oop", "ip") for hand in WITH for size in PCT},
    **{f"bet_{seat}_{size}_{hand}": _bet(size, hand, seat) for seat in ("ip", "oop") for hand in (*TOGETHER, *WITH) for size in PCT
       if seat == "ip" or hand not in ("two_pair", "trips_plus")},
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
