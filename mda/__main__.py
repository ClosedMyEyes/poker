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
  confirm ID [--force]           test a committed hypothesis on the holdout
  playbook                       rebuild docs/PLAYBOOK.md
"""
import argparse
import json

import pandas as pd

from . import db
from .config import ROOT
from .explore import MODULES, compare, get_play, scan
from .players import PLAYER_SQL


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
    for c in ("databases", "check", "describe", "plays", "playbook"):
        sub.add_parser(c)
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
    c = sub.add_parser("confirm")
    c.add_argument("id")
    c.add_argument("--force", action="store_true", help="test even when there are too few hands (uses up a look)")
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
        mod, _ = get_play(a.play)
        t = scan(a.play, db.load("discovery", mod.NAME), db.load("discovery", "players"), a.depth, a.min_n)
        out = ROOT / "results" / f"scan_{a.play}.csv"
        out.parent.mkdir(exist_ok=True)
        t.round(5).to_csv(out, index=False)
        cols = ["slice", "n", "players", "per_100", "gain_per_occ_bb", "bb100", "lo", "hi", "q", "stable", "top_player_share"]
        print(t[cols].round(3).head(40).to_string() if len(t) else "No slice has enough hands.")
        print(f"\n{len(t)} slices tested, {int((t['q'] < 0.05).sum()) if len(t) else 0} with q < 0.05. Full table: {out.relative_to(ROOT)}")
    elif a.cmd == "compare":
        mod, _ = get_play(a.play)
        t, p = compare(a.play, db.load("discovery", mod.NAME), db.load("discovery", "players"), a.by, where(a))
        print(t[[a.by, "n", "players", "per_100", "gain_per_occ_bb", "bb100", "lo", "hi"]].round(3).to_string(index=False))
        print(f"Chance of differences this large in gain per spot if there were none: p = {p:.2g}")
    elif a.cmd == "propose":
        from .registry import propose
        mod, _ = get_play(a.play)
        flt = where(a)
        print("Wrote", propose(a.id, a.play, flt, a.claim, db.load("discovery", mod.NAME),
                               db.load("discovery", "players")).relative_to(ROOT), "- commit it to freeze the claim.")
    elif a.cmd == "confirm":
        from .registry import confirm
        print(json.dumps(confirm(a.id, a.force), indent=1))
    elif a.cmd == "playbook":
        from .playbook import build
        print("Wrote", build().relative_to(ROOT))


if __name__ == "__main__":
    main()
