"""Store the PostgreSQL password in .secrets/pgpass (git-ignored). Run by a person, once.

    python -m mda.setup_db

The password is typed at a hidden prompt. It is never printed, logged or committed, and the
PostgreSQL client library reads it straight from the file.
"""
import getpass
import sys

from .config import PGPASS, load_config


def escape(s):
    return s.replace("\\", "\\\\").replace(":", "\\:")


def main():
    targets = sorted({(c["host"], c["port"], c["user"]) for c in load_config().values()})
    pw = getpass.getpass("PostgreSQL password (hidden while you type): ")
    if not pw:
        sys.exit("No password typed, nothing saved.")
    import psycopg2
    good = []
    for host, port, user in targets:
        try:
            psycopg2.connect(host=host, port=port, user=user, password=pw, dbname="postgres",
                             gssencmode="disable", sslmode="disable", connect_timeout=15).close()
            good.append((host, port, user))
            print(f"port {port}: connected")
        except psycopg2.OperationalError as e:
            print(f"port {port}: {str(e).strip().splitlines()[-1]}")
    if not good:
        sys.exit("That password did not work on any server, nothing saved. Run this again to retry.")
    PGPASS.parent.mkdir(exist_ok=True)
    PGPASS.write_text("".join(f"{h}:{p}:*:{u}:{escape(pw)}\n" for h, p, u in good), encoding="utf-8")
    print("Saved. You can close this window.")


if __name__ == "__main__":
    main()
