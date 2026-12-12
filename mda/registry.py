"""Pre-stated hypotheses and the only door to the holdout.

1. `propose` writes hypotheses/<id>.toml with the claim and its discovery numbers.
2. The file is committed. From then on the claim is frozen: `confirm` refuses an uncommitted or edited file.
3. `confirm` tests it one-sided on the holdout and appends the outcome, pass or fail, to
   results/holdout_log.jsonl. Nothing is ever removed from that log.
"""
import hashlib
import json
import re
import subprocess
import tomllib
from datetime import datetime, timezone

import numpy as np
from scipy.stats import norm

from . import db
from .config import ROOT
from .explore import evaluate, get_play, stability
from .play import select
from .players import stake_name
from .stats import look_alpha, power

HYP = ROOT / "hypotheses"
LOG = ROOT / "results" / "holdout_log.jsonl"
SHRINK = 0.7        # a discovery effect picked by searching is usually too big; plan on 70% of it
MIN_POWER = 0.8


def read(hid):
    raw = (HYP / f"{hid}.toml").read_bytes().replace(b"\r\n", b"\n")
    return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()[:16]


def all_ids():
    return sorted(p.stem for p in HYP.glob("*.toml"))


def log_entries():
    return [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()] if LOG.exists() else []


def by_tier(play, view, players, flt):
    """The same claim per stake tier. Shown next to the result, not tested separately."""
    out = {}
    for t in sorted(select(view, flt)["stake_tier"].unique(), key=lambda t: int(t[2:].split("-")[0].rstrip("+"))):
        r = evaluate(play, view, players, {**flt, "stake_tier": [t]})
        if r:
            out[t] = {"n": r["n"], **{k: round(float(r[k]), 4) for k in ("bb100", "lo", "hi")}}
    return out


def propose(hid, name, flt, claim, h, players):
    if not re.fullmatch(r"[a-z0-9-]+", hid):
        raise SystemExit("Use lower-case letters, digits and dashes for the id.")
    path = HYP / f"{hid}.toml"
    if path.exists():
        raise SystemExit(f"{path.name} already exists. A changed idea gets a new id.")
    _, play = get_play(name)
    view = play.view(h)
    r = evaluate(play, view, players, flt)
    if r is None:
        raise SystemExit("No hands match that filter.")
    st = stability(play, select(view, flt), np.sign(r["bb100"]))
    q = lambda s: json.dumps(s, ensure_ascii=False)
    lines = [f"claim = {q(claim)}", f"play = {q(name)}", f"evidence = {q(play.evidence)}",
             f"direction = {q('positive' if r['bb100'] > 0 else 'negative')}", "", "[filter]"]
    lines += [f"{k} = {json.dumps(v)}" for k, v in flt.items()]
    lines += ["", "[discovery]", f"n = {r['n']}", f"players = {r['players']}"]
    lines += [f"{k} = {r[k]:.5f}" for k in ("per_100", "gain_per_occ_bb", "bb100", "lo", "hi", "se100", "top_player_share")]
    lines += [f"p = {r['p']:.3g}", f"rake_included = {str(bool(h['rake_bb'].notna().any())).lower()}",
              f"same_sign_cuts = {q(f'{sum(st.values())}/{len(st)}')}"]
    for t, x in by_tier(play, view, players, flt).items():
        lines += ["", f"[discovery.tiers.{q(t)}]"] + [f"{k} = {v}" for k, v in x.items()]
    HYP.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def frozen_commit(hid):
    rel = f"hypotheses/{hid}.toml"
    commits = _git("log", "--format=%H", "--", rel).split()
    if not commits or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"{rel} must be committed before it can be tested on the holdout.")
    if len(commits) > 1:
        raise SystemExit(f"{rel} was edited after it was first committed. Register the new version under a new id.")
    return commits[0]


def overlap_filter(h, players, disc):
    """Drop holdout hands that are also in the discovery database, and shrink the number of hands
    dealt at each stake by the same share."""
    known = set(disc["hand_no"].dropna())
    if not known or h["hand_no"].isna().all():
        raise SystemExit("Hand numbers are needed to prove the two databases do not overlap. Re-run the extract.")
    dup = h["hand_no"].isin(known)
    keep = 1 - dup.groupby(h["stake"]).mean()
    players = players.assign(hands=players["hands"] * stake_name(players["amt_bb"]).map(keep).fillna(1))
    return h[~dup], players, int(dup.sum())


def confirm(hid, force=False):
    hyp, digest = read(hid)
    commit = frozen_commit(hid)
    mod, play = get_play(hyp["play"])
    look = 1 + sum(e["id"] == hid for e in log_entries())
    alpha = look_alpha(look)
    disc = db.load("discovery", mod.NAME)
    with db.open_holdout():
        h, players = db.load("holdout", mod.NAME), db.load("holdout", "players")
    h, players, dups = overlap_filter(h, players, disc)
    d = hyp["discovery"]
    # Count first. A test that is unlikely to pass even if the claim is true only burns a look.
    view = play.view(h)
    n_now = int(play.gains(select(view, hyp["filter"]))["is_occ"].sum())
    pw = power(SHRINK * abs(d["bb100"]), d["se100"], d["n"], n_now, alpha)
    if pw < MIN_POWER and not force:
        return {"id": hid, "status": "not tested", "n": n_now, "power": round(pw, 2),
                "note": "Not enough holdout hands yet. Nothing was looked at except the count."}
    r = evaluate(play, view, players, hyp["filter"])
    sign = 1 if hyp["direction"] == "positive" else -1
    p = float(norm.sf(sign * r["z"]))
    entry = {"id": hid, "when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
             "spec": digest, "look": look, "alpha": alpha, "power": round(pw, 2), "duplicates_removed": dups,
             **{k: round(float(r[k]), 5) for k in ("per_100", "gain_per_occ_bb", "bb100", "lo", "hi", "se100")},
             "n": r["n"], "players": r["players"], "p_one_sided": p, "passed": bool(p < alpha),
             "tiers": by_tier(play, view, players, hyp["filter"])}
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry
