"""python -m mda.library <command>

  update [--no-pull]      fetch new search hands, rebuild, rank every spot, judge every cell again, and say which verdicts changed
  spots [--top 30]        the spots that hold the most money, and which of them have GTO numbers
  flags [--node TEXT]     only the cells worth reading
  bluffs [--street turn]  where a bet or raise with nothing pays by itself, and where no size does
  plays                   the playbook: proven plays, bets with nothing priced against checking, value sizes, what is not money yet
  value [--build]         how big to bet and raise a strong hand: river bets and raises priced with shown hands, flop and turn raises, 3-bets
  look FLOP [--who fish]  everything the library knows about one flop, e.g. look T65 or look "T65 two-tone"
  page                    write the page for Mark to data/library/page/ (short list, flop lookup, what to read next)
  audit                   false flags among players who play exactly GTO, planted leaks, and old hands against new hands

Reads the search database only, never the holdout. Everything it writes is in data/library/, which stays on this PC.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from . import audit, bluffs, chain, copy, plays, value, decisions, flops, page, preflop, rank, scan, store

SHOW = ["node", "who", "group", "size", "stake", "action", "n", "players", "pool", "gto", "gap", "lo", "hi", "verdict", "needs", "differs"]


def show(t, cols):
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 90)
    print(t[cols].round(1).to_string(index=False) if len(t) else "nothing")


def update(a):
    if not a.no_pull and copy.pull():
        decisions.build()
        preflop.build()
    spots = rank.rank()
    t, cells, nodes, _, short = store.run_nodes()
    changed = store.save(t, cells, nodes, spots, short)
    print(f"{len(spots):,} spots ranked, {len(t):,} cells judged, {int((t['verdict'] == 'GAP').sum())} gaps, {len(short)} lines on the short list, {len(changed)} verdicts changed")
    b = bluffs.save()
    print(f"{len(b)} kinds of bets and raises after the flop: {(b['verdict'] == 'pays').sum()} pay with nothing, {(b['verdict'] == 'loses').sum()} lose")
    c = chain.save()
    print(f"flop and turn bets with nothing against checking: {(c['verdict'] == 'pays').sum()} of {len(c)} pay")
    v, r = value.save()
    print(f"value sizes: {(v['verdict'] == 'better').sum()} river bet sizes beat 3/4 pot, {(r['verdict'] == 'better').sum()} river raise sizes beat calling")
    show(changed.head(60), store.KEY + ["n_before", "verdict_before", "n", "verdict", "gap"]) if len(changed) else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="mda.library", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("update").add_argument("--no-pull", action="store_true")
    s.add_parser("spots").add_argument("--top", type=int, default=30)
    s.add_parser("flags").add_argument("--node", default="")
    s.add_parser("bluffs").add_argument("--street", choices=list(decisions.STREETS))
    x = s.add_parser("look")
    x.add_argument("flop")
    x.add_argument("--who")
    x.add_argument("--sizes", action="store_true", help="also per bet size")
    s.add_parser("value").add_argument("--build", action="store_true")
    s.add_parser("page")
    s.add_parser("plays")
    s.add_parser("audit").add_argument("--rounds", type=int, default=5)
    a = p.parse_args()
    if a.cmd == "update":
        update(a)
    elif a.cmd == "spots":
        show(store.read("select * from spots where one_spot = 1 order by rank limit ?", [a.top]), ["rank", "spot", "share", "share_so_far", "per_1000_hands", "avg_pot_bb", "gto"])
    elif a.cmd == "flags":
        show(store.read("select * from short_list where node like ? order by node, action, step", [f"%{a.node}%"]), ["reads_as"] + SHOW + ["beyond", "steady"])
    elif a.cmd == "bluffs":
        t = store.read("select * from bluffs")
        for name, x in zip(("PAYS", "NO SIZE PAYS"), bluffs.best(t[t["street"] == a.street] if a.street else t)):
            print(name)
            show(x, ["words", "against", "size", "n", "players", "fold", "need", "bb", "lo", "hi", "risk", "odd_half", "even_half"])
    elif a.cmd == "value":
        bets = value.save()[0] if a.build else store.read("select * from value_bets")
        splits = store.read("select * from value_splits")
        for r in value.best(bets).itertuples():
            words = f"{r.size} {r.vs:+.1f}% of the pot over 3/4 (+-{r.pm_vs:.1f}), {r.vs_bb:+.2f} bb, {r.n:,} bets" if r.verdict == "better" else "3/4 pot, no size better"
            print(f"{r.who:13} {r.seat:6} {r.group:11} {words}")
            for k in value.skip(splits, r._asdict()).itertuples() if r.verdict == "better" else ():
                print(f"{'':33}skip: {value.SPLITS[k.split]} {k.value} {k.vs:+.1f} ({k.n:,} bets)")
    elif a.cmd == "page":
        page.write()
    elif a.cmd == "plays":
        d = page.playbook()
        print("PROVEN (frozen, then tested on hands nobody searched; * = those hands were used before)")
        for c, ok, star, bb, lo, hi, n, every in d["proven"]:
            print(f"  {'passed' if ok else 'failed'}{'*' if star else ' '} {lo:+6.2f} to {hi:+6.2f} bb, {n:,} hands, once in {every:,} hands: {c}")
        print("PRICED, WAITING FOR FRESH HANDS (bets with nothing, against checking; bb per 100 hands dealt at the low end, weighted by how often you hold nothing)")
        for w, who, st, size, pct, bb, lo, hi, n, every, chk, air, money in d["priced"][:40]:
            print(f"  {money or 0:+6.3f} bb/100  {lo:+6.2f} to {hi:+6.2f} bb  {size:9} {who:12} {n:6,} bets  once in {every or 0:,} hands, nothing {air}%: {w}")
        print("VALUE SIZES THAT BEAT 3/4 POT")
        for who, seat, g, size, more, low, n in d["value"]:
            print(f"  {who:12} {seat:5} {g:10} {size:9} {more:+5.2f} bb (low end {low:+5.2f}), {n:,} bets")
        for who, g, size, more, low, n in d["raises"]:
            print(f"  {who:12} raise {g:10} {size:9} {more:+5.2f} bb over calling (low end {low:+5.2f}), {n:,} raises")
        t = d["together"]
        print(f"TOGETHER: {t['total']:+.2f} bb per 100 hands dealt at the low end, against never making the plays: proven {t['proven']:+.2f}, priced bluffs {t['priced']:+.2f} "
              f"(cut to {t['cut']:.0%}, {t['rows']} rows, river rows the proven plays cover left out). Value sizes not counted.")
        print("NOT MONEY YET")
        for spot, what, now, needs in d["gaps"]:
            print(f"  {spot}: {what} Now: {now} Needs: {needs}")
    elif a.cmd == "look":
        f = flops.table()
        hit = f[(f["flop"] == a.flop) | (f["ranks"] == a.flop) | f["flop"].str.startswith(a.flop + " ")]
        if hit.empty:
            raise SystemExit("No such flop. Write it like T65, \"T65 two-tone\" or \"T65 aab\" (same letter = same suit)")
        for r in hit.drop_duplicates("ranks").itertuples():
            print(f"\n{r.ranks}: {r.kind}; {r.board}")
            q = "select * from scan where stake = ? and site = ? and ((level='ranks' and \"group\"=?) or (level='kind' and \"group\"=?) or (level='board' and \"group\"=?))"
            t = store.read(q + (" and who=?" if a.who else ""), [scan.ALL_STAKES, scan.ALL_SITES, r.ranks, r.kind, r.board] + ([a.who] if a.who else []))
            if not a.sizes:
                t = t[(t["size"] == scan.ALL_SIZES) & ~t["action"].str.startswith("bet ")]
            show(t.assign(o=t["level"].map({"ranks": 0, "kind": 1, "board": 2})).sort_values(["node", "action", "who", "size", "o"]), SHOW)
    else:
        _, _, _, keep, _ = store.run_nodes(log=False)
        print(audit.false_flags([(k, *v) for k, v in keep.items() if not k.startswith("pre_")], a.rounds).groupby("node").mean(numeric_only=True).round(1).to_string())
        for k, v in keep.items():
            for part, g in audit.halves(k, *v, levels=("all",) if k.startswith("pre_") else flops.LEVELS).groupby("part", sort=False):
                side = np.sign(g["gap"])
                print(f"{k}, {part}: {len(g)} gaps in the older hands, {100 * (np.sign(g['gap_new']) == side).mean():.0f}% point the same way in the newer ones, "
                      f"where they are {100 * (g['gap_new'] * side).sum() / g['gap'].abs().sum():.0f}% as big")


if __name__ == "__main__":
    main()
