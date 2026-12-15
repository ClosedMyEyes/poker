"""What the site takes from a pot, in bb, for pots and bets the pricing code makes up (real pots use the rake PT4 saw).

Measured from the hands themselves (PT4's amt_rake and amt_jackpot_fee), GGPoker, December 2024 to February 2025:
- 5% of the pot, once there is a flop.
- Capped per pot: $0.50 at NL5 and $1 at NL10 (10bb), $2 at NL25 and $4 at NL50 (8bb), $5 at NL100 (5bb), at tables with five or
  six players dealt in. Three quarters of that with four players, half with three, a quarter with two.
- On top: a 1bb jackpot fee from every pot of 30bb or more. PT4 keeps it apart from the rake.
`python -m mda audit money` checks that pots, rake and winnings add up hand by hand.
"""
import numpy as np
import pandas as pd

RATE = 0.05
CAP_BB = {"NL5": 10.0, "NL10": 10.0, "NL25": 8.0, "NL50": 8.0, "NL100": 5.0}
SEATS = {2: 0.25, 3: 0.5, 4: 0.75}                    # share of the full cap at short tables
JACKPOT_FROM, JACKPOT_FEE = 30, 1.0
CAUTIOUS = max(CAP_BB.values())                       # stake unknown: the highest cap, so the pot is never made to look bigger


def cap(stake=None, seats=None):
    """Rake cap in bb. stake: labels like 'NL100' (one or many), seats: players dealt in. None = unknown."""
    if stake is None:
        c = np.asarray(CAUTIOUS)
    else:
        c = pd.Series(np.atleast_1d(np.asarray(stake, dtype=object))).astype(str).map(CAP_BB).fillna(CAUTIOUS).to_numpy(float)
    if seats is not None:
        c = c * pd.Series(np.atleast_1d(np.asarray(seats))).map(SEATS).fillna(1.0).to_numpy(float)
    return c if c.size > 1 else float(c.reshape(-1)[0])


def jackpot(pot):
    """1bb from pots of 30bb or more, pot in bb."""
    return JACKPOT_FEE * (np.asarray(pot, float) >= JACKPOT_FROM - 1e-6)


def rake(pot, stake=None, seats=None):
    """Rake plus jackpot fee in bb for a pot in bb, pot as it stands when the hand ends."""
    pot = np.asarray(pot, float)
    return np.minimum(RATE * pot, cap(stake, seats)) + jackpot(pot)
