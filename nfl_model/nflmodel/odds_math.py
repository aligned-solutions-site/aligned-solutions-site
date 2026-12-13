"""Converting American odds to probabilities and payouts."""
import numpy as np


def implied_prob(american):
    """Break-even win probability for American odds, INCLUDING the bookmaker's vig.
    -110 -> 0.5238 (you must win 52.38% to break even)."""
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))
    return out if out.ndim else float(out)


def no_vig_pair(odds_a, odds_b):
    """Fair probabilities for a two-way market with the vig removed (they sum to 1)."""
    pa, pb = implied_prob(odds_a), implied_prob(odds_b)
    tot = pa + pb
    return pa / tot, pb / tot


def profit_per_unit(american):
    """Profit on a 1-unit stake if the bet wins. -110 -> 0.909, +150 -> 1.5."""
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(a < 0, 100.0 / -a, a / 100.0)
    return out if out.ndim else float(out)


def prob_to_american(p):
    p = float(p)
    if p <= 0 or p >= 1:
        return float("nan")
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p
