"""Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd

from nflmodel import odds_api, odds_math as om, props as P
from nflmodel.margin_dist import EmpiricalDist, GRID_M
from nflmodel.evaluate import calibration_table, max_losing_streak


def test_odds_math():
    assert abs(om.implied_prob(-110) - 0.52381) < 1e-4
    assert abs(om.implied_prob(150) - 0.4) < 1e-9
    a, b = om.no_vig_pair(-110, -110)
    assert abs(a - 0.5) < 1e-9 and abs(a + b - 1) < 1e-9
    a, b = om.no_vig_pair(-200, 170)
    assert abs(a + b - 1) < 1e-9 and a > 0.6
    assert abs(om.profit_per_unit(-110) - 0.90909) < 1e-4 and om.profit_per_unit(200) == 2.0


def test_key_numbers_survive():
    rng = np.random.default_rng(1)
    # fake history: margins pile up on 3 and 7 like real NFL games
    m = rng.choice([3, 7, -3, 1, 10, 4, 14, -7, 6, 0], size=20000, p=[.2, .12, .1, .08, .08, .1, .07, .1, .1, .05])
    d = EmpiricalDist(np.full(len(m), 3.0), m, GRID_M, 1.0, mirror=False)
    p = d.pmf(3.0)
    assert p[GRID_M == 3][0] > p[GRID_M == 2][0] * 3   # a lump at 3, not a smooth curve
    over, push = d.prob_over(3.0, 3)
    assert push > 0.15                                   # landing exactly on 3 is common -> a push


def test_calibration_and_streak():
    df = pd.DataFrame({"model_prob": [0.52] * 120 + [0.7] * 50, "won": [1.0] * 63 + [0.0] * 57 + [1.0] * 35 + [0.0] * 15})
    c = calibration_table(df)
    assert c.loc[0, "proven"]            # 120 bets, 52% predicted vs 52.5% actual
    assert not c.loc[3, "proven"]        # only 50 bets -> not proven
    assert max_losing_streak([1, 0, 0, 0, 1, 0]) == 3


def test_parse_odds_api():
    ev = [{"id": "e1", "commence_time": "2026-12-20T18:00:00Z", "home_team": "Buffalo Bills",
           "away_team": "Chicago Bears", "bookmakers": [{"key": "draftkings", "markets": [
               {"key": "h2h", "outcomes": [{"name": "Buffalo Bills", "price": -150}, {"name": "Chicago Bears", "price": 130}]},
               {"key": "spreads", "outcomes": [{"name": "Buffalo Bills", "price": -110, "point": -3.0},
                                               {"name": "Chicago Bears", "price": -110, "point": 3.0}]},
               {"key": "totals", "outcomes": [{"name": "Over", "price": -105, "point": 47.5},
                                              {"name": "Under", "price": -115, "point": 47.5}]}]}]}]
    df = odds_api.parse_game_odds(ev, "draftkings")
    r = df.iloc[0]
    assert r.home_team == "BUF" and r.spread_line == 3.0 and r.total_line == 47.5 and r.home_moneyline == -150
    pj = {"bookmakers": [{"key": "draftkings", "markets": [
        {"key": "player_pass_yds", "outcomes": [{"name": "Over", "description": "Josh Allen", "price": -115, "point": 244.5},
                                                {"name": "Under", "description": "Josh Allen", "price": -105, "point": 244.5}]},
        {"key": "player_anytime_td", "outcomes": [{"name": "Yes", "description": "James Cook III", "price": -140}]}]}]}
    pr = odds_api.parse_props(pj, "draftkings")
    a = pr[pr.stat == "passing_yards"].iloc[0]
    assert a.line == 244.5 and a.over_odds == -115 and a.player_key == "joshallen"
    t = pr[pr.stat == "anytime_td"].iloc[0]
    assert t.player_key == "jamescook" and t.over_odds == -140


def test_parlay_uses_joint_sims():
    sims = {"qb": {"passing_yards": np.array([300, 300, 150, 150.])},
            "wr": {"receiving_yards": np.array([100, 100, 30, 30.])}}
    legs = [("qb", "passing_yards", "over", 250.5), ("wr", "receiving_yards", "over", 70.5)]
    assert P.price_parlay(sims, legs) == 0.5          # independent pricing would say 0.25
