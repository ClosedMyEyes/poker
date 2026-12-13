"""Read-only access to the PT4 databases, with a local parquet cache and the holdout guard."""
import json
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd

from .config import DATA, PGPASS, load_config


class HoldoutLocked(RuntimeError):
    pass


_holdout_open = False


@contextmanager
def open_holdout():
    """Used only by registry.confirm and registry.exam. Nothing else may read the holdout."""
    global _holdout_open
    _holdout_open = True
    try:
        yield
    finally:
        _holdout_open = False


def guard(role):
    if role not in ("discovery", "holdout"):
        raise ValueError(role)
    if role == "holdout" and not _holdout_open:
        raise HoldoutLocked("The holdout is only read by `python -m mda confirm`, never for searching.")


def connect(role):
    import psycopg2
    import psycopg2.extensions as ext
    c = load_config()[role]
    if not c["dbname"]:
        raise SystemExit(f"Set dbname under [{role}] in config.toml (`python -m mda databases` lists them).")
    return _connect(psycopg2, ext, c, c["dbname"])


def _connect(psycopg2, ext, c, dbname):
    if not PGPASS.exists():
        raise SystemExit("No stored password yet. Run: python -m mda.setup_db")
    ext.register_type(ext.new_type(ext.DECIMAL.values, "DEC2FLOAT",
                                   lambda v, cur: float(v) if v is not None else None))
    # PT4's old servers drop GSSAPI/SSL handshakes, and neither matters on localhost.
    conn = psycopg2.connect(host=c["host"], port=c["port"], user=c["user"], dbname=dbname,
                            passfile=str(PGPASS), gssencmode="disable", sslmode="disable",
                            connect_timeout=15)
    conn.set_session(readonly=True)      # this project never writes to a PT4 database
    with conn.cursor() as cur:
        # Cursors are planned for their first 10% of rows, which here means hours of random disk reads.
        # These pulls want every row, so plan for whole-table scans.
        cur.execute("SET cursor_tuple_fraction = 1; SET enable_nestloop = off; SET enable_indexscan = off; "
                    "SET enable_bitmapscan = off; SET work_mem = '256MB'")
    conn.commit()
    return conn


def list_databases():
    """(port, name, size, error) for every database on the configured servers."""
    import psycopg2
    import psycopg2.extensions as ext
    for port, c in sorted({c["port"]: c for c in load_config().values()}.items()):
        try:
            conn = _connect(psycopg2, ext, c, "postgres")
        except psycopg2.OperationalError as e:
            yield port, None, 0, str(e).strip().splitlines()[0]
            continue
        with conn, conn.cursor() as cur:
            cur.execute("SELECT datname, pg_database_size(datname) FROM pg_database "
                        "WHERE NOT datistemplate ORDER BY 2 DESC")
            for name, size in cur.fetchall():
                yield port, name, size, None
        conn.close()


def columns(conn, tables):
    with conn.cursor() as cur:
        cur.execute("SELECT table_name, column_name FROM information_schema.columns "
                    "WHERE table_name = ANY(%s)", (list(tables),))
        out = {t: set() for t in tables}
        for t, c in cur.fetchall():
            out[t].add(c)
    return out


def fetch(conn, sql, params=None, chunk=100_000):
    frames, cols, n = [], None, 0
    with conn.cursor(name="mda_extract") as cur:
        cur.itersize = chunk
        cur.execute(sql, params)
        while True:
            rows = cur.fetchmany(chunk)
            cols = cols or [d[0] for d in cur.description]
            if not rows:
                break
            frames.append(pd.DataFrame(rows, columns=cols))
            n += len(rows)
            print(f"  {n:,} rows", end="\r", flush=True)
    print()
    conn.rollback()
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def save(role, name, df, source):
    d = DATA / role
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{name}.parquet", index=False)
    meta = {"source": source, "rows": len(df), "pulled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (d / f"{name}.json").write_text(json.dumps(meta, indent=1))


def _read(role, name):
    p = DATA / role / f"{name}.parquet"
    if not p.exists():
        raise SystemExit(f"{p.relative_to(DATA.parent)} is missing. Run: python -m mda extract")
    return pd.read_parquet(p)


def load(role, name):
    """Hands ready for analysis. The holdout is only handed out inside `confirm` and `exam`."""
    guard(role)
    return _read(role, name)


def raw(role, name):
    """The untouched extract, for rebuilding features without another trip to PostgreSQL."""
    return _read(role, f"raw_{name}")


def raw_players(role):
    return _read(role, "players")
