"""Hands, VPIP and PFR per player and stake: gives the per-100 denominator and the player pools."""
import numpy as np

PLAYER_SQL = """
SELECT chps.id_player, cl.amt_bb, count(*) AS hands,
       sum(CASE WHEN chps.flg_vpip THEN 1 ELSE 0 END)       AS vpip_n,
       sum(CASE WHEN chps.cnt_p_raise > 0 THEN 1 ELSE 0 END) AS pfr_n
FROM cash_hand_player_statistics chps
JOIN cash_limit cl ON cl.id_limit = chps.id_limit
WHERE cl.flg_nlpl AND cl.id_gametype = 1
GROUP BY chps.id_player, cl.amt_bb
"""

MIN_HANDS = 300
POOLS = ("reg", "loose_passive", "fish", "nit", "unknown")


def stake_name(bb):
    return "NL" + (bb * 100).round().astype(int).astype(str)


def stake_tier(bb):
    return np.select([bb <= 0.25 + 1e-9, bb <= 1 + 1e-9], ["NL5-25", "NL50-100"], "NL200+")


def pools(players):
    """unknown = too few hands to label. The rest use VPIP and PFR over all stakes played."""
    t = players.groupby("id_player")[["hands", "vpip_n", "pfr_n"]].sum()
    vpip, ratio = t["vpip_n"] / t["hands"], t["pfr_n"] / t["vpip_n"].replace(0, np.nan)
    t["pool"] = np.select(
        [t["hands"] < MIN_HANDS, vpip >= 0.40, vpip < 0.15, (ratio >= 0.6) & (vpip < 0.32)],
        ["unknown", "fish", "nit", "reg"], "loose_passive")
    return t["pool"]


def player_hands(players, where, who="all"):
    """Hands dealt at the stakes a filter covers, to every player or to one pool."""
    p = players.assign(stake=stake_name(players["amt_bb"]), tier=stake_tier(players["amt_bb"]))
    if who != "all":
        p = p[(p["pool"] if "pool" in p else p["id_player"].map(pools(players))) == who]
    for dim, col in (("stake", "stake"), ("stake_tier", "tier")):
        if dim in where:
            p = p[p[col].isin(where[dim])]
    return int(p["hands"].sum())
