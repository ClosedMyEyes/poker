# Poker population exploits

Finds spots where the player pool deviates, prices the adjustment in bb/100 for a player who already plays like a regular, and tests it on hands that were never used for searching.

- **[docs/PLAYBOOK.md](docs/PLAYBOOK.md)**: the running list of exploits (generated)
- **[docs/METHOD.md](docs/METHOD.md)**: how gains are measured, what could make them too high, and what stops that
- **[docs/RIVER.md](docs/RIVER.md)**: what the river module has found so far

## Setup

```
pip install -r requirements.txt
python -m mda.setup_db        # type the PostgreSQL password once; saved in .secrets/, ignored by git
python -m mda databases       # list databases; their names go in config.toml
python -m mda check
python -m mda extract         # discovery; add --holdout for the holdout, repeat as it grows
```

Before the first holdout test, set `exam_from` in `config.toml`. Hands from that date on stay closed until the final exam.

## Work loop

```
python -m mda plays                                             # what can be tested, and how it can be sliced
python -m mda scan river.bluff_ip_medium                        # 1. search the discovery hands
python -m mda compare river.bluff_ip_medium --by stake          #    look closer at one dimension
python -m mda propose my-idea river.bluff_ip_medium --claim "..." --where line=xx-xx
git add hypotheses/my-idea.toml && git commit                   # 2. freeze every claim for this area
python -m mda confirm my-idea                                   # 3. test them on unopened holdout hands
python -m mda playbook                                          # 4. update the playbook
```

Gains are measured against a typical regular. Add `--seat all` to see the whole pool.

## Layout

| Path | What it is |
|---|---|
| `mda/modules/` | One file per area (river now; turn, c-bets, preflop later) |
| `mda/play.py` | The small interface between a module and the shared tooling |
| `mda/explore.py`, `mda/stats.py` | Slicing, clustered ranges, false discovery control |
| `mda/matching.py` | Prices an action the pool did not take, from matching spots where it did |
| `mda/registry.py` | Frozen hypotheses, the only access to the holdout, and the final exam |
| `mda/audit.py` | Attempts to catch the method flattering its results |
| `hypotheses/` | One file per claim, committed before testing |
| `results/` | The append-only holdout log. Scan tables also land here but stay local |
| `data/`, `.secrets/` | Hands and password, local only |
| `legacy/` | The original river script |

## Adding a module

A module is a file in `mda/modules/` with:

- `NAME`, `TABLES`, `OPTIONAL` and `sql(have)`: what to pull from PT4
- `build(raw, players)`: the pulled rows turned into one row per spot
- `PLAYS`: a dictionary of `Play` objects (see `mda/play.py`)

A `Play` has a `score`, which returns one row per hand it used, with every dimension named from hero's side plus `id_hand`, `date`, `villain`, `hero`, `hero_pool`, `value` (bb gained against what was really done) and `is_occ`. Rows must add up: the gain of a slice is the sum of its rows. Use `matching.price` when the result of the new action was not seen, and read "Streets before the river" in [METHOD.md](docs/METHOD.md) first. Add the module to `MODULES` in `mda/explore.py`. Scanning, testing and the playbook then work without further changes.
