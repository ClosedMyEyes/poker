"""Pre-stated hypotheses and the only door to the holdout.

1. `propose` writes hypotheses/<id>.toml with the claim and its discovery numbers.
2. The file is committed. From then on the claim is frozen: `confirm` refuses an uncommitted or edited file.
3. `confirm` tests it one-sided on holdout hands that were unopened when the claim was committed, and appends
   the outcome, pass or fail, to results/holdout_log.jsonl. Nothing is ever removed from that log.
4. The newest holdout hands are reserved. `exam` opens them once, when the playbook is finished, and prices
   all confirmed plays as one strategy.

`recheck` is the exception: it tests a committed claim on holdout hands that earlier claims already used. Its results
are marked as reused in the log, never count as confirmed, and do not use up one of the claim's own looks.
"""
import hashlib
import json
import math
import re
import subprocess
import tomllib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import db
from .config import DATA, ROOT, load_config
from .explore import evaluate, get_play, stability
from .play import seat, select
from .players import player_hands, pools, stake_name
from .stats import bh, look_alpha, one_sided, power, summarise

HYP = ROOT / "hypotheses"
LOG = ROOT / "results" / "holdout_log.jsonl"
EXAM = ROOT / "results" / "exam.json"
METHOD = 3          # goes up when the way gains are measured changes. Older claims must be registered again.
SHRINK = 0.7        # a discovery effect picked by searching is usually too big; plan on 70% of it
MIN_POWER = 0.8
FDR = 0.10


def read(hid):
    raw = (HYP / f"{hid}.toml").read_bytes().replace(b"\r\n", b"\n")
    return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()[:16]


def all_ids():
    return sorted(p.stem for p in HYP.glob("*.toml"))


def log_entries():
    return [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()] if LOG.exists() else []


def by_tier(rows, players, flt, who, by="stake_tier"):
    """The same claim per stake tier, or per stake. Shown next to the result, not tested separately."""
    out = {}
    for t in sorted(select(rows, flt)[by].unique(), key=lambda t: int(t[2:].split("-")[0].rstrip("+"))):
        r = evaluate(rows, players, {**flt, by: [t]}, who)
        if r:
            out[t] = {"n": r["n"], **{k: round(float(r[k]), 4) for k in ("bb100", "lo", "hi", "per_100")}}
    return out


def propose(hid, name, flt, claim, h, players, who="reg"):
    if not re.fullmatch(r"[a-z0-9-]+", hid):
        raise SystemExit("Use lower-case letters, digits and dashes for the id.")
    path = HYP / f"{hid}.toml"
    if path.exists():
        raise SystemExit(f"{path.name} already exists. A changed idea gets a new id.")
    _, play = get_play(name)
    rows = play.score(h)
    r = evaluate(rows, players, flt, who)
    if r is None:
        raise SystemExit("No hands match that filter.")
    st = stability(seat(select(rows, flt), who), np.sign(r["bb100"]))
    everyone = evaluate(rows, players, flt, "all")
    q = lambda s: json.dumps(s, ensure_ascii=False)
    lines = [f"claim = {q(claim)}", f"play = {q(name)}", f"evidence = {q(play.evidence)}", f"method = {METHOD}", f"who = {q(who)}",
             f"direction = {q('positive' if r['bb100'] > 0 else 'negative')}", "", "[filter]"]
    lines += [f"{k} = {json.dumps(v)}" for k, v in flt.items()]
    lines += ["", "[discovery]", f"n = {r['n']}", f"players = {r['players']}"]
    lines += [f"{k} = {r[k]:.5f}" for k in ("bb100", "lo", "hi", "se100", "gain_per_occ_bb", "per_100", "dealt100", "eff_players", "margin_pts") if k in r]
    lines += [f"p = {r['p']:.3g}", f"whole_pool_bb100 = {everyone['bb100']:.5f}",
              f"rake_included = {str(bool(h['rake_bb'].notna().any())).lower()}",
              f"same_sign_cuts = {q(f'{sum(st.values())}/{len(st)}')}"]
    for t, x in by_tier(rows, players, flt, who).items():
        lines += ["", f"[discovery.tiers.{q(t)}]"] + [f"{k} = {v}" for k, v in x.items()]
    HYP.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def frozen_commit(hid):
    """(commit, time) of the only commit that touched the claim."""
    rel = f"hypotheses/{hid}.toml"
    commits = _git("log", "--format=%H %cI", "--", rel).splitlines()
    if not commits or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"{rel} must be committed before it can be tested on the holdout.")
    if len(commits) > 1:
        raise SystemExit(f"{rel} was edited after it was first committed. Register the new version under a new id.")
    commit, when = commits[0].split()
    return commit, pd.Timestamp(when).tz_convert("UTC")


# ---------------------------------------------------------------------------
# Which holdout hands a claim may use
# ---------------------------------------------------------------------------

def opened(area):
    """hand_no -> when that hand was first used to test a claim in this area."""
    p = DATA / "holdout" / f"opened_{area}.parquet"
    return pd.read_parquet(p).set_index("hand_no")["opened_at"] if p.exists() else pd.Series(dtype="datetime64[ns, UTC]")


def open_hands(area, hand_no, when):
    old = opened(area)
    new = pd.Series(pd.Timestamp(when), index=pd.Index(hand_no, name="hand_no"), name="opened_at").loc[lambda s: ~s.index.isin(old.index)]
    out = pd.concat([x for x in (old, new) if len(x)]).rename("opened_at").rename_axis("hand_no").reset_index()
    out.to_parquet(DATA / "holdout" / f"opened_{area}.parquet", index=False)
    return len(out)


def usable(h, known, seen, since, exam_from):
    """Holdout hands a claim may be tested on: not in discovery, not reserved for the exam, and either
    unopened or first opened after `since` (when the claim was committed, or its own last look)."""
    if h["hand_no"].isna().any() or not len(known):
        raise SystemExit("Hand numbers are needed to prove the two databases do not overlap. Re-run the extract.")
    when = pd.to_datetime(h["hand_no"].map(seen), utc=True)
    return ~h["hand_no"].isin(known) & (h["date"] < pd.Timestamp(exam_from)) & (when.isna() | (when > since))


def keep(h, players, ok):
    """Those hands, with the number of hands dealt at each stake shrunk by the same share. Who counts as a
    regular is decided on all their hands, before shrinking."""
    share = ok.groupby(h["stake"]).mean()
    return h[ok], players.assign(pool=players["id_player"].map(pools(players)),
                                 hands=players["hands"] * stake_name(players["amt_bb"]).map(share).fillna(0))


def exam_date():
    d = load_config()["holdout"].get("exam_from")
    if not d:
        raise SystemExit("Set exam_from under [holdout] in config.toml first. Hands from that date on stay closed until the exam.")
    return d


_last = {}


def _unopened(area, since):
    """The holdout hands a claim may be tested on, and the players. Claims with the same hands share them, so nothing is priced twice."""
    known, seen = db.load("discovery", area)["hand_no"], opened(area)
    if len(seen) < max([e.get("opened", 1) for e in log_entries() if e.get("area", "river") == area and not e.get("reused")], default=0):
        raise SystemExit(f"The log shows earlier looks that opened_{area}.parquet does not know about. Restore that file first.")
    with db.open_holdout():
        h, players = db.load("holdout", area), db.load("holdout", "players")
    ok = usable(h, set(known.dropna()), seen, since, exam_date())
    which = area, hashlib.sha256(ok.to_numpy().tobytes()).hexdigest()
    if _last.get("which") != which:
        _last.update(which=which, hands=keep(h, players, ok))
    return _last["hands"]


def _claim(hid):
    hyp, digest = read(hid)
    if hyp.get("method", 1) != METHOD:
        raise SystemExit(f"{hid} was registered under an older way of measuring gains. Register it again under a new id.")
    return hyp, digest, *frozen_commit(hid), *get_play(hyp["play"])


def _log(entry):
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def _numbers(r, p, alpha):
    return {**{k: round(float(r[k]), 5) for k in ("bb100", "lo", "hi", "se100", "gain_per_occ_bb", "per_100", "dealt100", "margin_pts") if k in r},
            "n": r["n"], "players": r["players"], "p_one_sided": p, "passed": bool(p < alpha)}


def recheck(hid):
    """Once per claim, on every holdout hand outside discovery, whether or not an earlier claim has used it."""
    hyp, digest, commit, _, mod, play = _claim(hid)
    if any(e["id"] == hid for e in log_entries()):
        raise SystemExit(f"{hid} has been tested already.")
    known = db.load("discovery", mod.NAME)["hand_no"]
    with db.open_holdout():
        h, players = db.load("holdout", mod.NAME), db.load("holdout", "players")
    if h["hand_no"].isna().any() or not len(known):
        raise SystemExit("Hand numbers are needed to prove the two databases do not overlap. Re-run the extract.")
    if "reused" not in _last:
        _last["reused"] = keep(h, players, ~h["hand_no"].isin(set(known.dropna())))
    h, players = _last["reused"]
    flt, who, now = hyp["filter"], hyp["who"], datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = play.score(h)
    r, alpha = evaluate(rows, players, flt, who), look_alpha(1)
    open_hands(mod.NAME, h["hand_no"], now)
    return _log({"id": hid, "area": mod.NAME, "method": METHOD, "reused": True, "who": who, "when": now, "commit": commit, "spec": digest, "opened": 0, "alpha": alpha,
                 **_numbers(r, one_sided(r, 1 if hyp["direction"] == "positive" else -1), alpha),
                 "tiers": by_tier(rows, players, flt, who), "stakes": by_tier(rows, players, flt, who, "stake")})


def rechecked():
    return {e["id"]: e for e in log_entries() if e.get("reused") and e.get("method", 1) == METHOD}


def confirm(hid, force=False):
    hyp, digest, commit, since, mod, play = _claim(hid)
    past = [e for e in log_entries() if e["id"] == hid and not e.get("reused")]
    look = 1 + len(past)
    alpha = look_alpha(look)
    h, players = _unopened(mod.NAME, max([since] + [pd.Timestamp(e["when"]) for e in past]))
    d, flt, who = hyp["discovery"], hyp["filter"], hyp["who"]
    # Count first. A test that is unlikely to pass even if the claim is true only burns hands.
    rows = play.score(h)
    n_now = int(seat(select(rows, flt), who)["is_occ"].sum())
    pw = power(SHRINK * abs(d["bb100"]), d["se100"], d["n"], n_now, alpha)
    if pw < MIN_POWER and not force:
        return {"id": hid, "status": "not tested", "n": n_now, "power": round(pw, 2),
                "note": "Not enough unopened holdout hands yet. Nothing was looked at except the count."}
    r = evaluate(rows, players, flt, who)
    p = one_sided(r, 1 if hyp["direction"] == "positive" else -1)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return _log({"id": hid, "area": mod.NAME, "method": METHOD, "who": who, "when": now, "commit": commit, "spec": digest,
                 "look": look, "alpha": alpha, "power": round(pw, 2), "opened": open_hands(mod.NAME, h["hand_no"], now),
                 "hands_dealt": player_hands(players, flt, who), **_numbers(r, p, alpha), "tiers": by_tier(rows, players, flt, who)})


def results():
    """Every tested claim: its latest verdict, with the numbers of all its looks put together. Quoting only the
    look that passed would flatter a claim that failed before."""
    out = {}
    for e in log_entries():
        if e.get("method", 1) == METHOD and not e.get("reused"):
            out.setdefault(e["id"], []).append(e)
    q = dict(zip(out, bh([min(1, e[-1]["p_one_sided"] * 0.05 / e[-1]["alpha"]) for e in out.values()])))
    for i, looks in out.items():
        dealt = np.array([e["hands_dealt"] for e in looks], float)
        w = dealt * [e["per_100"] for e in looks]                                # how often the spot came up in each look
        bb = (w * [e["bb100"] for e in looks]).sum() / w.sum()
        se = math.sqrt(((w * [e["se100"] for e in looks]) ** 2).sum()) / w.sum()
        last = looks[-1]
        half = (last["hi"] - last["lo"]) / 2 / last["se100"] * se
        out[i] = {**last, "bb100": bb, "se100": se, "lo": bb - half, "hi": bb + half, "n": sum(e["n"] for e in looks),
                  "per_100": w.sum() / dealt.sum(), "dealt100": bb * w.sum() / dealt.sum() / 100,
                  "confirmed": last["passed"] and q[i] < FDR}
    return out


# ---------------------------------------------------------------------------
# The exam
# ---------------------------------------------------------------------------

def together(h, players, claims, who="reg"):
    """Gain of several claims played as one strategy. A hand is only counted for the first claim that uses it,
    so overlapping plays are not added twice. Claims come in order of gain per spot."""
    parts, used, regions = [], set(), {}
    for c in sorted(claims, key=lambda c: -c["gain_per_occ_bb"]):
        mod, play = get_play(c["play"])
        rows = seat(play.score(h[mod.NAME]), who)
        covers = lambda flt: np.logical_and.reduce([np.ones(len(rows), bool), *(rows[dim].isin(vals) for dim, vals in flt.items())])
        mine, about = covers(c["filter"]), [(mod.NAME, x) for x in play.hands or (c["play"],)]
        # Modelled plays also have rows that only correct the price of a spot. The whole spot belongs to the first claim.
        for flt in [flt for x in about for flt in regions.get(x, [])]:
            mine &= ~covers(flt)
        rows = rows[mine & ~(rows["is_occ"] & rows["id_hand"].isin(used)).to_numpy()]
        used |= set(rows.loc[rows["is_occ"], "id_hand"])
        for x in about:
            regions.setdefault(x, []).append(c["filter"])
        parts.append(rows[["villain", "hero", "value", "is_occ"]].assign(
            times=rows["times"] if "times" in rows else rows["is_occ"].astype(float), noise=rows["noise"] if "noise" in rows else 0.0))
    return summarise(pd.concat(parts, ignore_index=True), player_hands(players, {}, who))


def exam():
    """One shot: the finished playbook on holdout hands that nothing has touched."""
    if EXAM.exists():
        raise SystemExit("The exam has been taken. Its hands are no longer unseen.")
    claims = []
    for i, e in results().items():
        if e["confirmed"]:
            claims.append({**e, "play": read(i)[0]["play"], "filter": read(i)[0]["filter"]})
    if not claims:
        raise SystemExit("No confirmed claims yet.")
    start, h = exam_date(), {}
    with db.open_holdout():
        players = db.load("holdout", "players")
        for name in {c["play"].split(".")[0] for c in claims}:
            x = db.load("holdout", name)
            ok = (x["date"] >= pd.Timestamp(start)) & ~x["hand_no"].isin(set(db.load("discovery", name)["hand_no"]))
            h[name], dealt = keep(x, players, ok)
    r = together(h, dealt, claims)
    out = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "from": str(start), "claims": [c["id"] for c in claims],
           "n": r["n"], **{k: round(float(r[k]), 4) for k in ("bb100", "lo", "hi", "per_100", "dealt100", "dealt_lo", "dealt_hi")}}
    EXAM.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out
