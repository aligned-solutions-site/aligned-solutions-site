"""Run the full walk-forward validation (2019-2025). Do this once, and again each offseason.

    python run_backtest.py                     # games + props (~10 minutes)
    python run_backtest.py --games-only        # games only (~2 minutes)
    python run_backtest.py --backfill-weather  # one-time: download observed rain/snow for past games first
"""
import argparse
import json

import numpy as np
import pandas as pd

from nflmodel import backtest_games, backtest_props, data
from nflmodel.config import CACHE, OUTPUT
from nflmodel.features import build_game_table
from nflmodel.report import backtest_html


def _clean(o):
    if isinstance(o, pd.DataFrame):
        return o.replace({np.nan: None}).to_dict(orient="records")
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games-only", action="store_true")
    ap.add_argument("--backfill-weather", action="store_true")
    a = ap.parse_args()
    if a.backfill_weather:
        from nflmodel import weather
        print("Downloading observed precipitation for past outdoor games (Open-Meteo) ...")
        weather.backfill_history(data.schedules())
    print("Building the game feature table (about a minute) ...")
    games = build_game_table()
    games.to_parquet(CACHE / "game_table.parquet", index=False)
    print("Backtesting games 2019-2025 ...")
    g = backtest_games.run(games)
    res = {"games": {k: v for k, v in g.items()}}
    prev = OUTPUT / "backtest_results.json"
    if a.games_only and prev.exists():
        res["props"] = json.loads(prev.read_text())["props"]
    else:
        print("Backtesting props 2019-2025 (several minutes) ...")
        preds = pd.read_csv(OUTPUT / "backtest_game_bets.csv").drop_duplicates("game_id")
        res["props"] = backtest_props.run(preds)
    res = _clean(res)
    prev.write_text(json.dumps(res, indent=1))
    (OUTPUT / "backtest_report.html").write_text(backtest_html(res))
    s = pd.DataFrame(res["games"]["summary"])
    pd.set_option("display.width", 160)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("Gate 2:", "PASS" if res["games"]["gate2"]["edge_found"] else "NO EDGE FOUND", res["games"]["gate2"])
    print(f"Report: {OUTPUT / 'backtest_report.html'}")


if __name__ == "__main__":
    main()
