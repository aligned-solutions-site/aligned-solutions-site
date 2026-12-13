"""Turns a predicted margin (or total) into probabilities using REAL past results, not a bell curve.

Idea: to price a game we expect to be "home by 3.4", look at every past game the closing line
expected to be about home-by-3.4 and use how those games actually ended. That keeps the real lumps
in NFL scores: a lot of games land exactly on 3, 7, 10 (and on totals like 41, 44, 47).
Each past game is used twice (home view and flipped away view) so the shape is symmetric;
home-field advantage is already inside the line.
"""
import numpy as np
import pandas as pd

GRID_M = np.arange(-80, 81)      # possible final margins
GRID_T = np.arange(0, 131)       # possible final totals


class EmpiricalDist:
    def __init__(self, line, outcome, grid, bandwidth, mirror):
        line, outcome = np.asarray(line, float), np.asarray(outcome, float)
        if mirror:
            line, outcome = np.concatenate([line, -line]), np.concatenate([outcome, -outcome])
        self.line, self.outcome, self.grid, self.bw = line, outcome.astype(int), grid, bandwidth
        self.cache = {}

    def pmf(self, mu):
        key = round(float(mu), 1)
        if key in self.cache:
            return self.cache[key]
        w = np.exp(-0.5 * ((self.line - key) / self.bw) ** 2)
        # recentre: shift each past game by how far its line was from mu, rounded to whole points,
        # so we borrow strength from neighbouring lines but keep scores on whole numbers
        shift = np.round(key - self.line).astype(int)
        vals = np.clip(self.outcome + shift, self.grid[0], self.grid[-1])
        p = np.bincount(vals - self.grid[0], weights=w, minlength=len(self.grid))
        p = p + 1e-6
        p = p / p.sum()
        self.cache[key] = p
        return p

    def prob_over(self, mu, line):
        """P(outcome > line), P(outcome == line) (a push)."""
        p = self.pmf(mu)
        return float(p[self.grid > line].sum()), float(p[self.grid == line].sum())

    def sample(self, mu, n, rng):
        return rng.choice(self.grid, size=n, p=self.pmf(mu))


def fit_dists(schedule, before_season):
    """Build the margin and total distributions from games BEFORE a season (no leakage)."""
    h = schedule[(schedule["season"] < before_season) & schedule["result"].notna()
                 & schedule["spread_line"].notna() & schedule["total_line"].notna()]
    margin = EmpiricalDist(h["spread_line"], h["result"], GRID_M, bandwidth=1.0, mirror=True)
    total = EmpiricalDist(h["total_line"], h["total"], GRID_T, bandwidth=1.5, mirror=False)
    return margin, total
