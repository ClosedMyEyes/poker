"""One full local copy of the search (discovery) hands, so no later spot or filter needs PokerTracker again.

`data/library/copy/` holds one pair of files per pull: hands_N.parquet (one row per hand) and seats_N.parquet (one row per
player dealt in). A second pull only fetches hands that are newer than the last one, so the library grows with the database.
"""
import gc
import json
import time
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

from .. import db
from ..config import DATA

HOME = DATA / "library"
COPY = HOME / "copy"
I64, I32, I16, I8, F32, B, S = pa.int64(), pa.int32(), pa.int16(), pa.int8(), pa.float32(), pa.bool_(), pa.string()

SEATS = {
    "id_hand": I64, "id_player": I32, "position": I8, "cnt_players": I8, "cnt_p_face_limpers": I8,
    "id_action_p": I32, "id_action_f": I32, "id_action_t": I32, "id_action_r": I32,
    "amt_before": F32, "amt_bet_p": F32, "amt_bet_f": F32, "amt_bet_t": F32, "amt_bet_r": F32, "amt_won": F32,
    "flg_showdown": B, "flg_won_hand": B, "flg_f_saw": B, "holecard_1": I8, "holecard_2": I8,
    "amt_p_raise_made": F32, "amt_p_raise_made_2": F32, "amt_p_effective_stack": F32, "amt_f_effective_stack": F32,
    "flg_f_has_position": B, "amt_f_bet_made": F32, "amt_t_bet_made": F32, "amt_r_bet_made": F32,
    "amt_f_raise_made": F32, "amt_f_raise_made_2": F32, "amt_t_raise_made": F32, "amt_t_raise_made_2": F32,
    "amt_r_raise_made": F32, "amt_r_raise_made_2": F32,
}
HANDS = {
    "id_hand": I64, "id_site": I32, "id_limit": I32, "hand_no": S, "date_played": pa.timestamp("s"),
    "cnt_players": I8, "cnt_players_f": I8, "cnt_players_t": I8, "cnt_players_r": I8,
    "amt_pot": F32, "amt_rake": F32, "amt_jackpot_fee": F32, "amt_pot_f": F32, "amt_pot_t": F32, "amt_pot_r": F32,
    "str_actors_p": S, "str_aggressors_p": S, "card_1": I8, "card_2": I8, "card_3": I8, "card_4": I8, "card_5": I8,
}


def files(kind):
    return sorted(COPY.glob(f"{kind}_*.parquet"))


def state():
    p = COPY / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"last_id": 0, "pulls": []}


def _table(conn, table, cols, where, out):
    """COPY is read-only and streams, which is far quicker than fetching rows."""
    tmp, t = out.with_suffix(".csv"), time.time()
    sel = ", ".join("date_trunc('second', date_played) AS date_played" if c == "date_played" else c for c in cols)
    with conn.cursor() as cur, open(tmp, "wb") as fh:
        cur.execute("SET enable_seqscan = on")
        cur.copy_expert(f"COPY (SELECT {sel} FROM {table} WHERE {where}) TO STDOUT WITH (FORMAT csv, HEADER true)", fh)
    print(f"  {table}: {tmp.stat().st_size / 1e6:,.0f} MB in {time.time() - t:.0f}s", flush=True)
    opts = pc.ConvertOptions(column_types=cols, true_values=["t"], false_values=["f"], null_values=[""], strings_can_be_null=True)
    n, part = 0, out.with_suffix(".part")
    with pc.open_csv(tmp, read_options=pc.ReadOptions(block_size=64 << 20), convert_options=opts) as r, \
            pq.ParquetWriter(part, r.schema, compression="zstd") as w:
        for batch in r:
            w.write_batch(batch)
            n += batch.num_rows
    del r, batch
    gc.collect()                                     # Windows keeps the file locked until the reader is gone
    part.replace(out)
    try:
        tmp.unlink()
    except PermissionError:
        print(f"  {tmp.name} is still locked, delete it by hand")
    print(f"  {out.name}: {n:,} rows, {out.stat().st_size / 1e6:,.0f} MB, {time.time() - t:.0f}s", flush=True)
    return n


def pull():
    """Fetches hands newer than the last pull. Returns how many."""
    COPY.mkdir(parents=True, exist_ok=True)
    s, conn = state(), db.connect("discovery")
    with conn.cursor() as cur:
        cur.execute("SELECT id_limit, amt_bb FROM cash_limit WHERE flg_nlpl AND id_gametype = 1")
        limits = {str(a): float(b) for a, b in cur.fetchall()}
        cur.execute("SELECT id_action, action FROM lookup_actions")
        actions = {str(a): b for a, b in cur.fetchall()}
        cur.execute("SET enable_indexscan = on; SET enable_indexonlyscan = on; SELECT max(id_hand) FROM cash_hand_summary")
        top = cur.fetchone()[0] or 0
    if top <= s["last_id"]:
        print("No new hands in the search database.")
        return 0
    k = len(s["pulls"]) + 1
    where = f"id_hand > {s['last_id']} AND id_hand <= {top} AND id_limit IN ({', '.join(limits)})"
    hands = _table(conn, "cash_hand_summary", HANDS, where, COPY / f"hands_{k:03d}.parquet")
    seats = _table(conn, "cash_hand_player_statistics", SEATS, where, COPY / f"seats_{k:03d}.parquet")
    conn.close()
    s["last_id"], s["limits"], s["actions"] = top, limits, actions
    s["pulls"].append({"hands": hands, "seats": seats, "up_to_id": top, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    (COPY / "state.json").write_text(json.dumps(s, indent=1))
    return hands
