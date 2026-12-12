# Poker population exploits

Finds spots where the player pool deviates, prices the adjustment in bb/100, and proves it on hands that were never used for searching.

- **[docs/PLAYBOOK.md](docs/PLAYBOOK.md)**: the running list of exploits (generated)
- **[docs/METHOD.md](docs/METHOD.md)**: how gains are measured, and what each number does not cover
- **[docs/RIVER.md](docs/RIVER.md)**: what the river module has found so far

## Setup

```
pip install -r requirements.txt
python -m mda.setup_db        # type the PostgreSQL password once; saved in .secrets/, ignored by git
python -m mda databases       # list databases; their names go in config.toml
python -m mda check
python -m mda extract         # discovery; add --holdout for the holdout, repeat as it grows
```

## Work loop

```
python -m mda plays                                             # what can be tested, and how it can be sliced
python -m mda scan river.bluff_ip_medium                        # 1. search the discovery hands
python -m mda compare river.bluff_ip_medium --by stake          #    look closer at one dimension
python -m mda propose my-idea river.bluff_ip_medium --claim "..." --where line=xx-xx
git add hypotheses/my-idea.toml && git commit                   # 2. freeze the claim
python -m mda confirm my-idea                                   # 3. test it on the holdout
python -m mda playbook                                          # 4. update the playbook
```

## Layout

| Path | What it is |
|---|---|
| `mda/modules/` | One file per area (river now; turn, c-bets, preflop later) |
| `mda/play.py` | The small interface between a module and the shared tooling |
| `mda/explore.py`, `mda/stats.py` | Slicing, clustered ranges, false discovery control |
| `mda/registry.py` | Frozen hypotheses and the only access to the holdout |
| `hypotheses/` | One file per claim, committed before testing |
| `results/` | The append-only holdout log. Scan tables also land here but stay local |
| `data/`, `.secrets/` | Hands and password, local only |
| `legacy/` | The original river script |

## Adding a module

A module is a file in `mda/modules/` with:

- `NAME`, `TABLES`, `OPTIONAL` and `sql(have)`: what to pull from PT4
- `build(raw, players)`: the pulled rows turned into one row per spot
- `PLAYS`: a dictionary of `Play` objects (see `mda/play.py`)

A `Play` has a `view`, which keeps the rows it needs and names every dimension from hero's side, and `gains`, which returns one row per occurrence with `id_player` (the villain), `value` (bb gained against what the pool does), `infl` (same as `value` unless the gain is modelled) and `is_occ`. Add the module to `MODULES` in `mda/explore.py`. Scanning, testing and the playbook then work without further changes.
