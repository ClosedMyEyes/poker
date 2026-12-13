import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PGPASS = ROOT / ".secrets" / "pgpass"
DATA = ROOT / "data"


def load_config():
    with open(ROOT / "config.toml", "rb") as fh:
        return tomllib.load(fh)
