"""python -m mda <command>

  databases                      list the PT4 databases on both servers
  check                          check the columns the modules need
  extract [--holdout]            pull and cache hands (read-only)
  rebuild [--holdout]            redo the features from the cached extract, no database needed
  describe                       river bet composition and fold rates (discovery)
  plays                          list the plays that exist
  scan PLAY [--depth 2]          search slices of a play on discovery
  compare PLAY --by line [--where pot_type=SRP]
                                 one row per value, and whether the difference is real
  propose ID PLAY --claim TEXT [--where size=large,overbet stake_tier=NL5-25]
  confirm ID [ID ...] [--force]  test committed hypotheses on unopened holdout hands
  recheck ID [ID ...]            once per claim, on holdout hands that earlier claims already used. Never counts as confirmed
  playbook                       rebuild docs/PLAYBOOK.md
  audit money|fake|worthless|rehearse [--size small|medium|large|overbet]
                                 try to catch the method flattering its results (discovery)
  exam                           once, at the end: the whole playbook on the reserved hands

bb/100 is per 100 times the exact spot comes up. per_100 is how often that is in 100 hands dealt, dealt100 the gain
per 100 hands dealt.

Gains are measured against a typical regular. Use --seat all for the whole pool, or --seat fish and so on.
"""
import argparse
import json

import pandas as pd

from . import db
from .config import ROOT
from .explore import MODULES, compare, get_play, scan
from .players import PLAYER_SQL, POOLS


def extract(role):
    conn = db.connect(role)
    db.save(role, "players", db.fetch(conn, PLAYER_SQL), "postgres")
    for name, mod in MODULES.items():
        db.save(role, f"raw_{name}", db.fetch(conn, mod.sql(db.columns(conn, mod.TABLES))), "postgres")
    conn.close()
    rebuild(role)


def rebuild(role):
    """Features from the raw extract. Prints counts only, so it is safe to run on the holdout."""
    players = db.raw_players(role)
    for name, mod in MODULES.items():
        built = mod.build(db.raw(role, name), players)
        db.save(role, name, built, f"raw_{name}")
        print(f"{role}/{name}: {len(built):,} hands, {int(players['hands'].sum()):,} player-hands dealt")


def where(a):
    return {k: v.split(",") for k, v in (w.split("=", 1) for w in a.where)}


def main():
    ap = argparse.ArgumentParser(prog="mda", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("databases", "check", "describe", "plays", "playbook", "exam"):
        sub.add_parser(c)
    s = sub.add_parser("audit")
    s.add_argument("what", choices=("money", "fake", "worthless", "rehearse"))
    s.add_argument("--size", default="medium", choices=("small", "medium", "large", "overbet"), help="bet size, for fake")
    for c in ("extract", "rebuild"):
        sub.add_parser(c).add_argument("--holdout", action="store_true")
    s = sub.add_parser("scan")
    s.add_argument("play")
    s.add_argument("--depth", type=int, default=2)
    s.add_argument("--min-n", type=int, default=300)
    s = sub.add_parser("compare")
    s.add_argument("play")
    s.add_argument("--by", required=True)
    s.add_argument("--where", nargs="*", default=[])
    p = sub.add_parser("propose")
    p.add_argument("id")
    p.add_argument("play")
    p.add_argument("--claim", required=True)
    p.add_argument("--where", nargs="*", default=[])
    for x in (sub.choices[k] for k in ("scan", "compare", "propose")):
        x.add_argument("--seat", choices=("all", *POOLS), default="reg", help="whose current play the gain is measured against")
    c = sub.add_parser("confirm")
    c.add_argument("id", nargs="+")
    c.add_argument("--force", action="store_true", help="test even when there are too few hands (uses up a look)")
    sub.add_parser("recheck").add_argument("id", nargs="+")
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70)

    if a.cmd == "databases":
        for port, name, size, error in db.list_databases():
            print(f"port {port}  " + (f"cannot connect: {error}" if error else f"{size / 1e9:8.1f} GB  {name}"))
    elif a.cmd == "check":
        conn = db.connect("discovery")
        for name, mod in MODULES.items():
            have = db.columns(conn, mod.TABLES)
            for alias, (t, col) in mod.OPTIONAL.items():
                print(f"{name}: {t}.{col} {'ok' if col in have[t] else 'MISSING, ' + alias + ' will be empty'}")
            with conn.cursor() as cur:
                cur.execute(mod.sql(have) + " LIMIT 1")
            print(f"{name}: query ok")
    elif a.cmd == "extract":
        extract("holdout" if a.holdout else "discovery")
    elif a.cmd == "rebuild":
        rebuild("holdout" if a.holdout else "discovery")
    elif a.cmd == "describe":
        from .modules import river
        h = db.load("discovery", "river")
        print(river.composition(h).to_string(), "\n\n", river.fold_rates(h).to_string())
    elif a.cmd == "plays":
        for m, mod in MODULES.items():
            for n, play in mod.PLAYS.items():
                print(f"{m}.{n}: {play.text} ({play.evidence})\n    slices: {', '.join(play.dims)}")
    elif a.cmd == "scan":
        mod, play = get_play(a.play)
        t = scan(play, play.score(db.load("discovery", mod.NAME)), db.load("discovery", "players"), a.seat, a.depth, a.min_n)
        if t.empty:
            raise SystemExit("No slice has enough hands.")
        out = ROOT / "results" / f"scan_{a.play}_{a.seat}.csv"
        out.parent.mkdir(exist_ok=True)
        t.drop(columns="filter").round(5).to_csv(out, index=False)
        cols = ["slice", "n", "players", "eff_players", "bb100", "lo", "hi", "margin_pts", "q", "stable", "per_100", "dealt100"]
        print(t[[c for c in cols if c in t]].round(3).head(40).to_string())
        print(f"\n{len(t)} slices tested, {int((t['q'] < 0.05).sum())} with q < 0.05. Full table: {out.relative_to(ROOT)}")
    elif a.cmd == "compare":
        mod, play = get_play(a.play)
        t, p = compare(play.score(db.load("discovery", mod.NAME)), db.load("discovery", "players"), a.by, where(a), a.seat)
        cols = [a.by, "n", "players", "eff_players", "bb100", "lo", "hi", "margin_pts", "per_100", "dealt100"]
        print(t[[c for c in cols if c in t]].round(3).to_string(index=False))
        print(f"Chance of differences this large in gain per spot if there were none: p = {p:.2g}")
    elif a.cmd == "propose":
        from .registry import propose
        mod, _ = get_play(a.play)
        print("Wrote", propose(a.id, a.play, where(a), a.claim, db.load("discovery", mod.NAME),
                               db.load("discovery", "players"), a.seat).relative_to(ROOT), "- commit it to freeze the claim.")
    elif a.cmd == "audit":
        from .audit import run
        run(a.what, db.load("discovery", "river"), db.raw("discovery", "river") if a.what == "money" else None, db.load("discovery", "players"), a.size)
    elif a.cmd == "exam":
        from .registry import exam
        print(json.dumps(exam(), indent=1))
    elif a.cmd == "confirm":
        from .registry import confirm, read
        for i in sorted(a.id, key=lambda i: read(i)[0]["play"]):                  # claims about the same bet share its price
            print(json.dumps(confirm(i, a.force), indent=1), flush=True)
    elif a.cmd == "recheck":
        from .registry import read, recheck
        for i in sorted(a.id, key=lambda i: read(i)[0]["play"]):
            print(json.dumps(recheck(i), indent=1), flush=True)
    elif a.cmd == "playbook":
        from .playbook import build
        print("Wrote", build().relative_to(ROOT))


if __name__ == "__main__":
    main()
