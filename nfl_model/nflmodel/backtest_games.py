"""Walk-forward backtest for Model 1 (2019-2025): train on seasons < N, test on N."""
import numpy as np
import pandas as pd

from . import data, evaluate as E, game_model as G
from .config import BACKTEST_SEASONS, OUTPUT


def run(games=None):
    sched = data.schedules()
    if games is None:
        games = pd.read_parquet(OUTPUT.parent / "cache" / "game_table.parquet")
    oos = G.walk_forward_raw(games)
    priced = pd.concat([G.blend_and_price(oos, sched, s) for s in BACKTEST_SEASONS], ignore_index=True)
    priced = priced[priced["result"].notna() & priced["odds"].notna()]
    # one side per market per game: the side the model prefers
    sides = priced[priced["model_prob"] >= 0.5].copy()
    calib = E.calibration_table(sides)
    sides = E.apply_flags(sides, calib)
    flagged = sides[sides["flag"]]

    weights = {s: (oos_w(oos, s)) for s in BACKTEST_SEASONS}
    rng = np.random.default_rng(0)
    coin = priced.groupby(["game_id", "market"]).apply(lambda d: d.iloc[rng.integers(len(d))],
                                                        include_groups=False).reset_index()
    fav = priced[priced["fair_prob"] > 0.5]
    summary = pd.DataFrame([
        E.summarize(flagged, label="MODEL flagged bets (edge>=3, prob>=55%)"),
        E.summarize(flagged[flagged["strong"]], label="MODEL strong bets"),
        E.summarize(sides, label="MODEL every preferred side (no filter)"),
        E.summarize(fav[fav["market"] == "spread"], "fair_prob", "Market favorite ATS (every game)"),
        E.summarize(fav[fav["market"] == "moneyline"], "fair_prob", "Market favorite moneyline (every game)"),
        E.summarize(coin.assign(p=0.5), "p", "Coin flip (random side, all markets)"),
    ])
    # Brier on identical bets: model probability vs the closing market's no-vig probability
    g = sides[sides["won"].notna()]
    brier_cmp = {"model_brier": float(np.mean((g["model_prob"] - g["won"]) ** 2)),
                 "market_brier": float(np.mean((g["fair_prob"] - g["won"]) ** 2)),
                 "coin_brier": 0.25}
    by_market = pd.DataFrame([E.summarize(flagged[flagged["market"] == m], label=m) for m in ["spread", "moneyline", "total"]])
    by_season = pd.DataFrame([E.summarize(flagged[flagged["season"] == s], label=str(s)) for s in BACKTEST_SEASONS])
    gate2 = E.beat_close(flagged)
    E.calibration_chart(calib, OUTPUT / "calibration_games.png", "Game model calibration, test seasons 2019-2025")
    sides.to_csv(OUTPUT / "backtest_game_bets.csv", index=False)
    return {"summary": summary, "calibration": calib, "gate2": gate2, "brier": brier_cmp,
            "by_market": by_market, "by_season": by_season, "blend_weights": weights}


def oos_w(oos, season):
    past = oos[(oos["season"] < season) & oos["result"].notna()]
    return (round(G.fit_blend_weight(past["model_margin"], past["spread_line"], past["result"]), 3),
            round(G.fit_blend_weight(past["model_total"], past["total_line"], past["total"]), 3))
